"""S21 依幾何分箱的遠環可見度（features ``covis_bin``、``covis_bin2``）。

``covis_far`` 的兩環（48–96、96–192 px；到接收點的距離）之內，每個「發射器照得到、接收點也看得到」的取樣點，再依純幾何量分箱後各自計數。
分箱只是把 ``covis_far`` 的分子拆開：每個通道 = 該環該箱內「看得到而且被照到」的面積 / 該環的總面積（分母是整環，不是箱內），
所以同一環的各箱加起來逐一等於 ``covis_far`` 的該環（浮點加總誤差內）。沒有任何權重：只計數 / 算面積比例（面積元素 d·Δd 與 covis_far 相同）；
只讀高度圖與發射器位置（經 LOS 圖）；不乘 1/d²、cos、散射係數或材料。

    covis_bin  (6 通道) = 2 環 × 3 箱；箱 = 取樣點到發射器的水平距離 < 64、64–128、≥ 128 px。通道順序：環 0 的三箱、環 1 的三箱。
    covis_bin2 (12 通道) = 2 環 × 3 距離箱 × 2 朝向箱；朝向 = 取樣點地表法向 n 與「取樣點 → 發射器」單位向量的夾角餘弦 cos_i，
        箱 = cos_i ≥ 0.1（朝向發射器）、cos_i < 0.1（擦掠或背向）。通道順序：環、距離箱、朝向箱（朝向箱變化最快）。
        n = (-∂h/∂row, -∂h/∂col, 1) / norm，梯度是 torch.gradient 的中央差分（和 ``normals`` 特徵同一個定義）後在取樣點雙線性內插；
        取樣點 → 發射器向量用發射端絕對高度 z_tx（tx_z_mode 規則）與取樣點的雙線性地表高。
        「夾角餘弦」的符號約定：原始定義是「地表法向與發射器→該點方向的夾角餘弦」；取 n 與「該點 → 發射器」（即發射器→該點反向）的餘弦，
        是一般的入射角餘弦（朝向發射器的面為正）。若逐字取發射器→該點，≥0.1 會變成「背向」的面，物理上沒有意義，所以採入射角約定。

發射器位置：箱的距離用整數像素 (tx_row, tx_col)（不套 tx_z_mode 規則 2 的次像素偏移；0.67 px 對 64／128 px 的邊界可忽略）。
演算法的其餘部分（取樣排程、環邊界、擋板、容差、LOS 的雙線性）是 ``covis._scan`` 的逐行複製，只多了箱的遮罩；不改 covis.py，既有特徵的輸出與簽章不變。
掃描核心複製而不是呼叫 ``_scan``：``_scan`` 沒有「每個取樣點的額外欄位」的介面，而改它會改變 covis／covis_far 的特徵簽章（內容雜湊）。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .covis import (COVIS_ELEMS, COVIS_N_DIR, COVIS_REACH_EDGES, COVIS_REACH_SCHEDULE, COVIS_REACH_TGT_H, COVIS_REACH_TOL, _IN_TOL, _NEG,
                    covis_dirs, covis_reach_distances)

BIN_EDGES = (64.0, 128.0)       # 取樣點到發射器的水平距離（像素）：[0, 64)、[64, 128)、[128, ∞)
N_DBIN = len(BIN_EDGES) + 1     # 3
N_RING = len(COVIS_REACH_EDGES) - 1   # 2
COS_EDGE = 0.1                  # 朝向箱的分界：cos_i >= 0.1 / < 0.1
N_CBIN = 2


@torch.no_grad()
def covis_reach_bin(hm: torch.Tensor, los: torch.Tensor, rx_h: float, px: float, tx_rc: torch.Tensor, n_dir: int = COVIS_N_DIR,
                    chunk: int = 1024, cos_bins: bool = False, z_tx: torch.Tensor = None) -> torch.Tensor:
    """hm (B,H,W) 公尺；los (B,H,W) 0/1；tx_rc (B,2) 整數 (row, col)；cos_bins=True 時還要 z_tx (B,) 發射端絕對高度（公尺）。
    回傳 float32 (B, 2·3 [·2], H, W)，每個通道 0–1，同一環各箱加總 = covis_far 的該環。"""
    if cos_bins and z_tx is None:
        raise ValueError("cos_bins 需要 z_tx（發射端絕對高度）")
    d, step, groups = covis_reach_distances(COVIS_REACH_EDGES, COVIS_REACH_SCHEDULE)
    B, H, W = hm.shape
    dev = hm.device
    hm = hm.float()
    dirs = covis_dirs(n_dir).to(dev)
    d, step = d.to(dev), step.to(dev)
    D, N = dirs.shape[0], d.numel()
    chans = [hm, los.float()]
    if cos_bins:
        gr, gc = torch.gradient(hm, spacing=px, dim=(1, 2))
        chans += [gr, gc]
    src = torch.stack(chans, dim=1)                                    # (B,2 或 4,H,W)
    hmf = hm.reshape(B, H * W)
    idx = torch.arange(H * W, device=dev)
    pr_all = (idx // W).float()
    pc_all = (idx % W).float()
    wm1, hm1 = max(W - 1, 1), max(H - 1, 1)
    wgt0 = d * step
    inv_d = 1.0 / (d * px)
    tr = tx_rc[:, 0].to(dev).float()[:, None, None, None]              # (B,1,1,1)
    tc = tx_rc[:, 1].to(dev).float()[:, None, None, None]
    if cos_bins:
        ztx = z_tx.to(dev).float()[:, None, None, None]
    n_per = N_DBIN * (N_CBIN if cos_bins else 1)
    out = torch.empty(B, N_RING * n_per, H * W, device=dev, dtype=torch.float32)
    n_pix = max(1, int(chunk) * COVIS_ELEMS // (D * N))
    for s in range(0, H * W, n_pix):
        e = min(s + n_pix, H * W)
        n = e - s
        R = pr_all[s:e, None, None] + dirs[None, :, 0, None] * d       # (n,D,N)
        C = pc_all[s:e, None, None] + dirs[None, :, 1, None] * d
        inb = ((R >= -_IN_TOL) & (R <= H - 1 + _IN_TOL) & (C >= -_IN_TOL) & (C <= W - 1 + _IN_TOL)).float()
        w = inb * wgt0
        grid = torch.stack([C / wm1 * 2 - 1, R / hm1 * 2 - 1], dim=-1).reshape(1, n, D * N, 2).expand(B, -1, -1, -1)
        smp = F.grid_sample(src, grid, mode="bilinear", padding_mode="border", align_corners=True)   # (B,K,n,D*N)
        ht = smp[:, 0].reshape(B, n, D, N)
        lit = smp[:, 1].reshape(B, n, D, N)
        z_r = (hmf[:, s:e] + rx_h)[:, :, None, None]
        blk = (ht - z_r) * inv_d
        tgt = blk + COVIS_REACH_TGT_H * inv_d
        cm = torch.cummax(blk, dim=-1).values
        prior = torch.cat([torch.full_like(cm[..., :1], _NEG), cm[..., :-1]], dim=-1)
        val = (tgt >= (prior - COVIS_REACH_TOL)).float() * lit * w     # (B,n,D,N) 和 covis._scan 的 val 逐元素相同
        dr_t = R[None] - tr                                            # (B,n,D,N) 取樣點相對發射器的位移（像素）
        dc_t = C[None] - tc
        dist = torch.sqrt(dr_t * dr_t + dc_t * dc_t)
        dbin = [dist < BIN_EDGES[0], (dist >= BIN_EDGES[0]) & (dist < BIN_EDGES[1]), dist >= BIN_EDGES[1]]
        if cos_bins:
            gr_s = smp[:, 2].reshape(B, n, D, N)
            gc_s = smp[:, 3].reshape(B, n, D, N)
            vr, vc, vz = -dr_t * px, -dc_t * px, ztx - ht              # 取樣點 → 發射器
            nv = (-gr_s * vr - gc_s * vc + vz) * torch.rsqrt(1.0 + gr_s * gr_s + gc_s * gc_s)
            cos_i = nv / torch.sqrt(vr * vr + vc * vc + vz * vz).clamp_min(1e-6)
            cbin = [cos_i >= COS_EDGE, cos_i < COS_EDGE]
        for g, sl in enumerate(groups):
            den = w[..., sl].sum((-1, -2))                             # (n,)
            dn = den.clamp_min(1e-12)
            k = g * n_per
            vsl = val[..., sl]
            for bi, bm in enumerate(dbin):
                m = bm[..., sl]
                if cos_bins:
                    for ci, cm_ in enumerate(cbin):
                        num = (vsl * (m & cm_[..., sl]).float()).sum((-1, -2))
                        out[:, k + bi * N_CBIN + ci, s:e] = torch.where(den > 0, num / dn, torch.zeros_like(num))
                else:
                    num = (vsl * m.float()).sum((-1, -2))
                    out[:, k + bi, s:e] = torch.where(den > 0, num / dn, torch.zeros_like(num))
    return out.reshape(B, N_RING * n_per, H, W)
