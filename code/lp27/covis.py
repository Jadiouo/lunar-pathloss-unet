"""二階可見度（backlog 017）：每個接收像素 r 周圍「被發射器照到、而且從 r 也看得到」的地表所佔的比例。純幾何。

    covis(hm, los, rx_h, px, n_dir, near_r, far_r, chunk) -> float32 (B, 2, H, W)   [近距離比例, 中距離比例]，0–1

用途：5.8 GHz 的陰影區裡，能量主要來自「附近被發射器直接照亮的地表」散射過來；這個量描述的就是
「r 附近有多大一片地表同時滿足：(a) 發射器看得到它、(b) r 看得到它」。形式上只用高度圖與發射器位置，
不含頻率、材質、傳播公式，也不算任何功率或損耗（不是射線追蹤，也不產生 pathloss）。

定義（精確版是 O(N²)：每個 r 對每個地表點 s 各做一次沿線檢查；這裡用「輻射狀掃描」把它降到 O(N·方向·距離)）
    * 對每個 r，往 n_dir 個等間隔方位各取一條放射線，線上取距離 d_1 < d_2 < … < d_N 的取樣點 s_k
      （近環 d = 1…near_r，步長 1 像素；中環 near_r+4 … far_r，步長 4 像素；預設 near_r=16、far_r=64，共 N=28 點）。
    * (b) r 看得到 s_k：眼睛在 r 的地面高 + rx_h；中途取樣點 s_j（j<k）用「地形面」當擋板，目標 s_k 用「地面 + rx_h」
      （和 features.los 同一套：端點高出地面 rx_h、中途用地形高），比較仰角：
          視線通  <=>  tan(仰角(s_k 的目標點)) >= max_{j<k} tan(仰角(s_j 的地形面))
      一條放射線上所有取樣點的「看不看得到」只要一次累積最大值（cummax），不必對每個 s_k 各做一次沿線檢查。
    * (a) s_k 被發射器照到：直接讀現有的 LOS 圖（features.los，同樣的 tx_height / rx_height / n_samples），
      在 s_k 位置做雙線性內插（0–1 的軟值）；不另外做第二次沿線檢查。
    * 每個取樣點代表一小塊面積，權重 w_k = d_k · Δd_k（極座標面積元素；方位間隔固定，抵消）。
      輸出 = Σ_k w_k · 看得到_k · 被照到_k  /  Σ_k w_k，分母只算在圖內的取樣點（圖外的點不算，所以圖邊不會因為
      「少了一半」而偏低；平地且整張都被照到時，全圖恆為 1）。近環、中環各出一個通道，各自在自己的環內正規化。
      一個環在圖內完全沒有取樣點時值為 0（只會發生在很小的圖）。
    * 方位表：n_dir 必須是 8 的倍數；方向向量由第一象限的 float32 值經「交換、變號」得到，所以方向集合在 D4
      （旋轉、翻轉）下逐位元封閉，特徵對輸入的 D4 變換等變（d4_scalar=True，可以快取後再增強）。

近似的取捨（寫進文件、不要忘）
    * 取樣是稀疏的：細於 1 像素（近環）／4 像素（中環）的薄擋板會漏掉；方位 360/n_dir 度的間隔內不看。
    * 只看 r 周圍 far_r 像素內，更遠的不算（遠處的被照亮地表對 r 的貢獻本來就小）。
    * 照亮與否直接用 LOS 圖，沒有「地表朝向」的資訊（朝向發射器的面與背向的面一視同仁）；
      要加朝向可以用 incidence_cos（已經是另一個通道）讓網路自己組合。
    * 「被照到」的判定用 rx_h 高的點（features.los 的定義），不是貼地面；平滑地形上兩者一樣。

成本（每張 256x256、B=1）：2 通道 grid_sample 共 65536 × n_dir × N 個點（預設 29M），其後是逐元素運算與一次 cummax。
CPU/GPU 皆可（純 torch）。數字見 開發筆記（未公開）。

遠環版（P16，``covis_reach`` → feature ``covis_far``）：同一個掃描核心 ``_scan``，半徑到 192 px，輸出 [48–96, 96–192 px] 兩環；48 px 內的取樣點只當擋板。
定義差別（照事前分析用的版本，事後檢驗的證據是用這個定義量的）：目標點 = 地表本身（不是地面 + rx_h）、看得見的判定加 1e-6 容差。細節見 開發筆記（未公開）。
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

COVIS_N_DIR = 16        # 方位數（8 的倍數）
COVIS_NEAR_R = 16.0     # 近環外緣（像素），步長 COVIS_NEAR_STEP
COVIS_FAR_R = 64.0      # 中環外緣（像素），步長 COVIS_FAR_STEP
COVIS_NEAR_STEP = 1.0
COVIS_FAR_STEP = 4.0
# 遠環（feature ``covis_far``，P16）：把掃描半徑拉到 192 px，只輸出 48–96、96–192 px 兩環（事前分析版的 7 環版本的最後兩環；
# 48 px 以內的取樣點只當「擋板」，不進輸出；近環與中環在 5.8 的事後檢驗沒有訊號，見 開發筆記（未公開））。
COVIS_REACH_EDGES = (48.0, 96.0, 192.0)                                  # 輸出環的邊界（像素）：[48, 96)、[96, 192)
COVIS_REACH_SCHEDULE = ((8.0, 1.0), (32.0, 2.0), (96.0, 4.0), (192.0, 8.0))   # (到哪裡為止, 徑向步長)：d = 1..8 步長 1、10..32 步長 2、36..96 步長 4、104..192 步長 8
COVIS_REACH_TGT_H = 0.0   # 遠環的目標點高出地表幾公尺（0 = 地表本身，事前分析版的定義）
COVIS_REACH_TOL = 1e-6    # 看得見的判定容差（tan；事前分析版的 prev - 1e-6）
COVIS_ELEMS = 256       # 每塊的元素數 = chunk × COVIS_ELEMS（chunk 是射線核心的每塊像素數，K 預設 256；暫存記憶體同量級）
_IN_TOL = 1e-3          # 取樣點在圖內的容差（像素）
_NEG = -1.0e9


def covis_dirs(n_dir: int) -> torch.Tensor:
    """(n_dir, 2) float32 的單位方向 (d_row, d_col)。n_dir 為 8 的倍數；集合在 D4 下逐位元封閉。"""
    if n_dir < 8 or n_dir % 8:
        raise ValueError("covis_n_dir 必須是 8 的倍數（>= 8）")
    m = n_dir // 8
    th = [2.0 * math.pi * i / n_dir for i in range(m + 1)]            # 0 … 45 度
    base = [(float(torch.tensor(math.cos(t), dtype=torch.float64).float()),
             float(torch.tensor(math.sin(t), dtype=torch.float64).float())) for t in th]
    quad = [base[i] for i in range(m + 1)] + [(base[2 * m - i][1], base[2 * m - i][0]) for i in range(m + 1, 2 * m)]
    out = []
    for _ in range(4):                                                # 第一象限轉 0/90/180/270 度（(x,y) -> (-y,x)）
        out += quad
        quad = [(-y, x) for x, y in quad]
    return torch.tensor(out, dtype=torch.float32)


def covis_distances(near_r: float, far_r: float, near_step: float = COVIS_NEAR_STEP,
                    far_step: float = COVIS_FAR_STEP):
    """取樣距離（像素）、各點的徑向步長、屬於近環的個數 n_near。near_r >= 1；far_r >= near_r + far_step。"""
    if near_r < 1.0 or far_r < near_r + far_step:
        raise ValueError(f"covis 半徑不合理：near_r={near_r}、far_r={far_r}（需 near_r >= 1、far_r >= near_r + {far_step}）")
    near = torch.arange(1.0, near_r + 1e-6, near_step)
    far = torch.arange(near_r + far_step, far_r + 1e-6, far_step)
    d = torch.cat([near, far])
    step = torch.cat([torch.full_like(near, near_step), torch.full_like(far, far_step)])
    return d, step, int(near.numel())


def covis_reach_distances(edges=COVIS_REACH_EDGES, schedule=COVIS_REACH_SCHEDULE):
    """遠環版的取樣距離（像素）、各點的徑向步長、各輸出環在 d 裡的切片。d 從 1 開始，每段 (end, step) 取 prev_end+step … end；
    輸出環 j 收 edges[j] <= d < edges[j+1] 的取樣點（半開區間；d=192 只當擋板）。"""
    ds, ss, prev = [], [], 0.0
    for end, step in schedule:
        if step <= 0 or end <= prev:
            raise ValueError(f"covis 遠環的取樣排程不合理：{schedule}")
        x = torch.arange(prev + step, end + 1e-6, step)
        ds.append(x)
        ss.append(torch.full_like(x, step))
        prev = end
    d, step = torch.cat(ds), torch.cat(ss)
    if len(edges) < 2 or any(b <= a for a, b in zip(edges, edges[1:])):
        raise ValueError(f"covis 遠環的邊界要嚴格遞增：{edges}")
    groups = []
    for lo, hi in zip(edges, edges[1:]):
        i0, i1 = int((d < lo).sum()), int((d < hi).sum())
        groups.append(slice(i0, i1))
    return d, step, groups


@torch.no_grad()
def _scan(hm, los, rx_h, px, n_dir, d, step, groups, chunk, tgt_h=None, tol=0.0):
    """輻射狀掃描的共用核心：d、step (N,) 取樣距離與徑向步長（像素，由近到遠）；groups：輸出環的切片清單（每個切片是 d 的連續範圍，
    各環在自己的環內正規化）。回傳 float32 (B, len(groups), H, W)。``covis``（近／中環）與 ``covis_reach``（遠環）都走這裡。
    tgt_h：目標點高出該處地面幾公尺（None = rx_h：和 features.los 同一套，``covis`` 的定義）；tol：看得見的判定容差（tan 的單位；0 = 不加）。"""
    tgt_h = rx_h if tgt_h is None else tgt_h
    B, H, W = hm.shape
    dev = hm.device
    hm = hm.float()
    dirs = covis_dirs(n_dir).to(dev)                                   # (D,2)
    d, step = d.to(dev), step.to(dev)
    D, N = dirs.shape[0], d.numel()
    src = torch.stack([hm, los.float()], dim=1)                        # (B,2,H,W)
    hmf = hm.reshape(B, H * W)
    idx = torch.arange(H * W, device=dev)
    pr_all = (idx // W).float()
    pc_all = (idx % W).float()
    wm1, hm1 = max(W - 1, 1), max(H - 1, 1)
    wgt0 = (d * step)                                                  # (N,) 面積元素 ∝ d·Δd
    inv_d = 1.0 / (d * px)
    out = torch.empty(B, len(groups), H * W, device=dev, dtype=torch.float32)
    n_pix = max(1, int(chunk) * COVIS_ELEMS // (D * N))
    for s in range(0, H * W, n_pix):
        e = min(s + n_pix, H * W)
        n = e - s
        R = pr_all[s:e, None, None] + dirs[None, :, 0, None] * d       # (n,D,N)
        C = pc_all[s:e, None, None] + dirs[None, :, 1, None] * d
        inb = ((R >= -_IN_TOL) & (R <= H - 1 + _IN_TOL) & (C >= -_IN_TOL) & (C <= W - 1 + _IN_TOL)).float()
        w = inb * wgt0                                                 # (n,D,N) 圖外 = 0
        grid = torch.stack([C / wm1 * 2 - 1, R / hm1 * 2 - 1], dim=-1).reshape(1, n, D * N, 2).expand(B, -1, -1, -1)
        smp = F.grid_sample(src, grid, mode="bilinear", padding_mode="border", align_corners=True)  # (B,2,n,D*N)
        ht = smp[:, 0].reshape(B, n, D, N)
        lit = smp[:, 1].reshape(B, n, D, N)
        z_r = (hmf[:, s:e] + rx_h)[:, :, None, None]                   # 眼睛高度
        blk = (ht - z_r) * inv_d                                       # 地形面的仰角正切（擋板）
        tgt = blk + tgt_h * inv_d                                      # 目標點（地面 + tgt_h）的仰角正切
        cm = torch.cummax(blk, dim=-1).values
        prior = torch.cat([torch.full_like(cm[..., :1], _NEG), cm[..., :-1]], dim=-1)   # 排除自己：只看 j < k
        val = (tgt >= (prior if tol == 0.0 else prior - tol)).float() * lit * w   # (B,n,D,N)
        for ch, sl in enumerate(groups):
            num = val[..., sl].sum((-1, -2))                           # (B,n)
            den = w[..., sl].sum((-1, -2))                             # (n,)
            out[:, ch, s:e] = torch.where(den > 0, num / den.clamp_min(1e-12), torch.zeros_like(num))
    return out.reshape(B, len(groups), H, W)


@torch.no_grad()
def covis(hm: torch.Tensor, los: torch.Tensor, rx_h: float, px: float, n_dir: int = COVIS_N_DIR,
          near_r: float = COVIS_NEAR_R, far_r: float = COVIS_FAR_R, chunk: int = 1024) -> torch.Tensor:
    """hm (B,H,W) 公尺；los (B,H,W) 0/1（features.los，同一組 tx_height/rx_height/n_samples）。
    回傳 float32 (B,2,H,W)：[近環比例, 中環比例]，各在 [0,1]。"""
    d, step, n_near = covis_distances(near_r, far_r)
    return _scan(hm, los, rx_h, px, n_dir, d, step, [slice(0, n_near), slice(n_near, d.numel())], chunk)


@torch.no_grad()
def covis_reach(hm: torch.Tensor, los: torch.Tensor, rx_h: float, px: float, n_dir: int = COVIS_N_DIR,
                chunk: int = 1024) -> torch.Tensor:
    """遠環版（feature ``covis_far``）：掃描半徑到 192 px，輸出 [48–96 px 環, 96–192 px 環] 的比例，float32 (B,2,H,W)，0–1。
    取樣排程與環邊界見 ``COVIS_REACH_SCHEDULE``、``COVIS_REACH_EDGES``（寫死；沒有 near_r／far_r 參數）。
    和 ``covis`` 的差別（照事前分析用的版本，事後檢驗的證據是用這個定義量的）：目標點取「地表本身」（tgt_h = 0；``covis`` 是地面 + rx_h），
    看得見的判定加 1e-6 的容差；眼睛仍在接收點地面 + rx_h。遠處（d ≥ 48 px）的地表 + 1 m 會讓幾乎所有遠點「看得見」，沒有資訊。"""
    d, step, groups = covis_reach_distances()
    return _scan(hm, los, rx_h, px, n_dir, d, step, groups, chunk, tgt_h=COVIS_REACH_TGT_H, tol=COVIS_REACH_TOL)
