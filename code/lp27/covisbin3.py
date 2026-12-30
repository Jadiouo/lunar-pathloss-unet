"""S22／S23 三環依幾何分箱的遠環可見度（features ``covis_ring3bin``、``covis_ds3r``；各 18 通道）。

來源與驗證：開發筆記（未公開）（CPU 事後檢驗：NLOS 內部 MSE 相對 bin2 再降 +5.5%／+9.7%），原型 開發筆記（未公開）。
這個檔把原型的掃描核心（``gscan``，``covisbin.covis_reach_bin`` 的一般化）搬進套件，只多支援批次（B > 1）。

演算法與 ``covisbin.covis_reach_bin`` 相同（同取樣排程、環邊界、擋板、容差、LOS 雙線性）；環用 ``covis3`` 的三環排程
48–96、96–192、192–384 px（取樣點 N = 59 個／射線，bin2 的兩環排程是 47 個）。每個通道 = 該環該箱內
「發射器照得到（LOS 圖）、接收點也看得到」的面積 / 該環的總面積（分母是整環，和 ``covis_far`` 同），所以同一環各箱加總等於
``covis_far`` 的該環（三環：第三環等於 ``covis_far3`` 的第 3 通道）。

**規則紅線：全部是 0／1 門檻計數或面積比例，不乘任何權重**（沒有 1/d²、cos 值、散射係數、材料）；分箱邊界是寫死的常數。

    covis_ring3bin (18 通道) = 3 環 × 3 距離箱 × 2 發射端朝向箱（S22 報告的 C_ring3 = bin2 的 12 通道 + 第三環 6 通道）。
        距離箱：取樣點到發射器的水平距離 < 64、64–128、≥ 128 px；朝向箱：cos_tx = n · û(取樣點→發射器) ≥ 0.1、< 0.1（同 bin2）。
        通道順序：環、距離箱、朝向箱（朝向箱變化最快）；前 12 個通道等於 ``covis_bin2``（浮點加總順序不同，差 ≤ ~1e-6）。
    covis_ds3r (18 通道) = 3 環 × 3 距離箱 × 2 鏡面箱（S22 報告的 F_ds3r）。
        鏡面箱：n · ĥ ≥ 0.1、< 0.1，ĥ = 單位化(û_tx + û_rx)（半向量）；û_tx = 取樣點→發射器、û_rx = 取樣點→接收點（眼睛高度）的單位向量。
        意思是「這塊地表的法向有多接近把發射器的光鏡面反射到接收點所需的方向」。只做門檻計數。
        通道順序同上（鏡面箱 ≥ 0.1 在前）。

**關於 ds3r 的鏡面箱**：它同時用到發射端與接收端的方向（和 Torrance–Sparrow／Kirchhoff 的「鏡面小面」同一個幾何條件），只做 0/1 門檻計數，
沒有權重、沒有散射公式。不用鏡面箱的版本是 ``covis_ring3bin``。

這個檔是新增的，``features.py``／``features_extra.py``（``featcache.code_sig`` 的內容雜湊）完全沒動，既有特徵的快取鍵不受影響；
新特徵靠 ``featcache._FEATURE_FILES`` 讓這個檔的內容進它們自己的 ``feature_sig``。登錄表 ``BIN3_FEATURES`` 由 ``featureset`` 併入 ``ALL_FEATURES``，
計算由 ``featureset.compute_features`` 與 ``sharedfeat`` 轉到 ``compute_bin3_features``。

地圖外：第三環只有離地圖中心較遠的像素有圖內取樣點；沒有圖內取樣點的環值 = 0（和既有環同一個規則）。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from . import features as _bf
from .covis import (COVIS_ELEMS, COVIS_N_DIR, COVIS_REACH_TGT_H, COVIS_REACH_TOL, _IN_TOL, _NEG, covis_dirs, covis_reach_distances)
from .covis3 import COVIS3_EDGES, COVIS3_SCHEDULE
from .covisbin import BIN_EDGES, COS_EDGE
from .features import RAY_PARAMS, FeatureSpec

SPEC_EDGE = 0.10                       # 鏡面箱的分界：n·ĥ ≥ 0.1 / < 0.1（S22 在 0.05／0.10／0.15 三個裡選了 0.10，同一批資料上選的）
N_RING3 = len(COVIS3_EDGES) - 1        # 3
RINGS = tuple(range(N_RING3))
N_DBIN = len(BIN_EDGES) + 1            # 3
N_BIN2 = 2                             # 第二個分類（朝向箱／鏡面箱）的箱數
CHANNELS = N_RING3 * N_DBIN * N_BIN2   # 18

COVIS_FAR_PARAMS = ("covis_n_dir",)
# 特徵 -> 第二個分類：t2 = 發射端朝向箱，s2 = 鏡面箱
SECOND_CAT = {"covis_ring3bin": "t2", "covis_ds3r": "s2"}
BIN3_SPECS = [
    FeatureSpec("covis_ring3bin", CHANNELS, "ray", cost="ray", params=RAY_PARAMS + COVIS_FAR_PARAMS),
    FeatureSpec("covis_ds3r", CHANNELS, "ray", cost="ray", params=RAY_PARAMS + COVIS_FAR_PARAMS),
]
BIN3_FEATURES: dict = {s.name: s for s in BIN3_SPECS}
BIN3_FEATURE_NAMES = tuple(BIN3_FEATURES)


@torch.no_grad()
def covis_bin3_scan(hm: torch.Tensor, los: torch.Tensor, rx_h: float, px: float, tx_rc: torch.Tensor, z_tx: torch.Tensor,
                    names, n_dir: int = COVIS_N_DIR, chunk: int = 1024) -> dict:
    """hm (B,H,W) 公尺；los (B,H,W) 0/1；tx_rc (B,2) 整數 (row, col)；z_tx (B,) 發射端絕對高度（公尺）。
    names ⊂ BIN3_FEATURE_NAMES；回傳 {名稱: float32 (B, 18, H, W)}，每個通道 0–1。要兩個特徵時共用同一次掃描。"""
    names = list(dict.fromkeys(names))
    bad = [n for n in names if n not in SECOND_CAT]
    if bad:
        raise ValueError(f"不是 bin3 特徵：{bad}")
    need_s = any(SECOND_CAT[n] == "s2" for n in names)
    d, step, groups = covis_reach_distances(COVIS3_EDGES, COVIS3_SCHEDULE)
    B, H, W = hm.shape
    dev = hm.device
    hm = hm.float()
    dirs = covis_dirs(n_dir).to(dev)
    d, step = d.to(dev), step.to(dev)
    D, N = dirs.shape[0], d.numel()
    gr, gc = torch.gradient(hm, spacing=px, dim=(1, 2))
    src = torch.stack([hm, los.float(), gr, gc], dim=1)                # (B,4,H,W)
    hmf = hm.reshape(B, H * W)
    idx = torch.arange(H * W, device=dev)
    pr_all = (idx // W).float()
    pc_all = (idx % W).float()
    wm1, hm1 = max(W - 1, 1), max(H - 1, 1)
    wgt0 = d * step
    inv_d = 1.0 / (d * px)
    tr = tx_rc[:, 0].to(dev).float()[:, None, None, None]              # (B,1,1,1)
    tc = tx_rc[:, 1].to(dev).float()[:, None, None, None]
    ztx = z_tx.to(dev).float()[:, None, None, None]
    K = N_DBIN * N_BIN2
    outs = {n: torch.zeros(B, N_RING3 * K, H * W, device=dev, dtype=torch.float32) for n in names}
    n_pix = max(1, int(chunk) * COVIS_ELEMS // (D * N))
    for s in range(0, H * W, n_pix):
        e = min(s + n_pix, H * W)
        n = e - s
        R = pr_all[s:e, None, None] + dirs[None, :, 0, None] * d       # (n,D,N)
        C = pc_all[s:e, None, None] + dirs[None, :, 1, None] * d
        inb = ((R >= -_IN_TOL) & (R <= H - 1 + _IN_TOL) & (C >= -_IN_TOL) & (C <= W - 1 + _IN_TOL)).float()
        w = inb * wgt0
        grid = torch.stack([C / wm1 * 2 - 1, R / hm1 * 2 - 1], dim=-1).reshape(1, n, D * N, 2).expand(B, -1, -1, -1)
        smp = F.grid_sample(src, grid, mode="bilinear", padding_mode="border", align_corners=True)   # (B,4,n,D*N)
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
        d3 = (dist >= BIN_EDGES[0]).long() + (dist >= BIN_EDGES[1]).long()
        gr_s = smp[:, 2].reshape(B, n, D, N)
        gc_s = smp[:, 3].reshape(B, n, D, N)
        rin = torch.rsqrt(1.0 + gr_s * gr_s + gc_s * gc_s)
        vr, vc, vz = -dr_t * px, -dc_t * px, ztx - ht                  # 取樣點 → 發射器
        lt = torch.sqrt(vr * vr + vc * vc + vz * vz).clamp_min(1e-6)
        cos_t = (-gr_s * vr - gc_s * vc + vz) * rin / lt
        cats = {"t2": (cos_t < COS_EDGE).long()}                       # 0 = cos ≥ 0.1（朝向發射器）、1 = < 0.1
        if need_s:
            rr = -(dirs[None, :, 0, None] * d) * px                    # 取樣點 → 接收點（眼睛高度）
            rc_ = -(dirs[None, :, 1, None] * d) * px
            rz = z_r - ht
            lr = torch.sqrt(rr * rr + rc_ * rc_ + rz * rz).clamp_min(1e-6)
            hr, hc, hz = vr / lt + rr / lr, vc / lt + rc_ / lr, vz / lt + rz / lr
            hn = torch.sqrt(hr * hr + hc * hc + hz * hz).clamp_min(1e-6)
            nh = (-gr_s * hr - gc_s * hc + hz) * rin / hn
            cats["s2"] = (nh < SPEC_EDGE).long()                       # 0 = n·ĥ ≥ 0.1（鏡面箱）、1 = < 0.1
        dens = []
        for ri in RINGS:
            den0 = w[..., groups[ri]].sum((-1, -2))                    # (n,)
            dens.append((den0 > 0, den0.clamp_min(1e-12)))
        for nm in names:
            code = d3 * N_BIN2 + cats[SECOND_CAT[nm]]
            for ri, g in enumerate(RINGS):
                sl = groups[g]
                dpos, den = dens[ri]
                acc = torch.zeros(B * n, K, device=dev).scatter_add_(1, code[..., sl].reshape(B * n, -1), val[..., sl].reshape(B * n, -1))
                acc = acc.reshape(B, n, K)
                acc = torch.where(dpos[None, :, None], acc / den[None, :, None], torch.zeros_like(acc))
                outs[nm][:, ri * K:(ri + 1) * K, s:e] = acc.transpose(1, 2)
    return {nm: o.reshape(B, N_RING3 * K, H, W) for nm, o in outs.items()}


@torch.no_grad()
def covis_ring3bin(hm, los, rx_h, px, tx_rc, z_tx, n_dir: int = COVIS_N_DIR, chunk: int = 1024) -> torch.Tensor:
    return covis_bin3_scan(hm, los, rx_h, px, tx_rc, z_tx, ["covis_ring3bin"], n_dir, chunk)["covis_ring3bin"]


@torch.no_grad()
def covis_ds3r(hm, los, rx_h, px, tx_rc, z_tx, n_dir: int = COVIS_N_DIR, chunk: int = 1024) -> torch.Tensor:
    """鏡面箱版（半向量門檻計數），見模組說明。"""
    return covis_bin3_scan(hm, los, rx_h, px, tx_rc, z_tx, ["covis_ds3r"], n_dir, chunk)["covis_ds3r"]


@torch.no_grad()
def compute_bin3_features(hm, tx_rc, names, cfg=None, los=None) -> torch.Tensor:
    """names 只能是 BIN3_FEATURE_NAMES。hm (B,1,H,W) 或 (B,H,W) 公尺；tx_rc (B,2)。回傳 float32 (B, 18·len(names), H, W)，依 names 順序。
    los：選用，已經算好的 features.los（同一組 cfg）；沒給就自己算一次（和 compute_extra_features 的 covis_bin2 同一個 LOS）。
    cfg 的鍵與 covis_bin2 相同（tx_height、rx_height、pixel_size、n_samples、chunk、tx_z_mode、covis_n_dir）。"""
    names = list(names)
    for n in names:
        if n not in BIN3_FEATURES:
            raise KeyError(f"不是 bin3 特徵：{n!r}")
    hm = torch.as_tensor(hm)
    if hm.ndim == 4:
        if hm.shape[1] != 1:
            raise ValueError("hm 應為 (B,1,H,W)")
        hm = hm[:, 0]
    hm = hm.float()
    B, H, W = hm.shape
    dev = hm.device
    tx = torch.as_tensor(tx_rc, device=dev).long().reshape(B, 2)
    r0, c0 = tx[:, 0], tx[:, 1]
    if bool(((r0 < 0) | (r0 >= H) | (c0 < 0) | (c0 >= W)).any()):
        raise ValueError("tx_rc 超出圖的範圍")
    tx_h = float(_bf._get(cfg, "tx_height", _bf.TX_HEIGHT))
    rx_h = float(_bf._get(cfg, "rx_height", _bf.RX_HEIGHT))
    px = float(_bf._get(cfg, "pixel_size", _bf.PIXEL_SIZE))
    chunk = _bf._get(cfg, "chunk", None)
    chunk = int(chunk if chunk is not None else (_bf.CHUNK_CUDA if dev.type == "cuda" else _bf.CHUNK_CPU))
    if not names:
        return torch.empty(B, 0, H, W, device=dev)
    z_tx, _ = _bf.tx_origin(hm, r0, c0, cfg, tx_h)
    if los is None:
        los = _bf.compute_features(hm, tx, ["los"], cfg)[:, 0]
    lm = torch.as_tensor(los, device=dev).reshape(B, H, W)
    res = covis_bin3_scan(hm, lm, rx_h, px, tx, z_tx, names, int(_bf._get(cfg, "covis_n_dir", COVIS_N_DIR)), chunk)
    return torch.cat([res[n] for n in names], dim=1).float()
