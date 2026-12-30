"""候選幾何特徵（backlog A、B 兩類的第二關探針用）。介面與 `lp27.features` 並列，不修改它：

    EXTRA_FEATURES                  登錄表（名稱 -> FeatureSpec，結構同 features.FEATURES）
    compute_extra_features(hm, tx_rc, names, cfg=None) -> float32 (B, C, H, W)
    compute_any(hm, tx_rc, names, cfg=None)            names 可混用既有與新增特徵，依序串接
    any_channels(names)                                 compute_any 的輸出通道數

座標、高度、取樣的約定與 features.py 完全相同（發射端 = 地面 + TX_HEIGHT、接收端 = 地面 + RX_HEIGHT、
每像素 PIXEL_SIZE 公尺；射線上等距取 K 個點、雙線性內插、離兩端各 < 1 像素的取樣點不算）。
所以這裡的「被擋」與 features.los 是同一個判定（同樣的取樣點、同樣的有效集合）。
射線核心按像素分塊；全部用 torch，CPU 與 CUDA 皆可。

方向約定（D4 等變測試用）
    azimuth  = [sin, cos]，方位角從圖的「上方」（row 減少的方向）順時針量：
               sin = Δcol / D，cos = -Δrow / D，D = 到發射器的水平距離；發射器所在像素兩者皆 0。
    normals  = [n_row, n_col, n_up] = (-∂h/∂row, -∂h/∂col, 1) / norm。
    其餘通道在 D4 下是純量（不隨方向改變）。

P16 新增（開發筆記（未公開））：``cross_angle``（6 通道：直射線穿過地表的前 6 個點的夾角 sin，1 + 0.3·log10(sin)，沒有 = 0）、
``rx_facet``（2 通道：接收點地表法向 · 直射線方向，帶號，÷0.3 與 ÷0.03）、``covis_far``（2 通道：48–96、96–192 px 兩環的二階可見度，lp27/covis.py）。
三個都是射線類（吃 tx_z_mode）、D4 純量場、不含任何傳播公式或材質係數，只用高度圖與發射器位置。

cfg 的鍵與 features.py 相同（tx_height、rx_height、pixel_size、n_samples、chunk），另有 sky_chunk。
各個正規化常數寫死在下面（不看資料統計）；數值依物理量級先定，探針之後可再調。
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from . import covis as _cv
from . import covis3 as _cv3
from . import covisbin as _cb
from . import features as _bf
from . import fresnel as _fr
from .features import FEATURES, RAY_PARAMS, FeatureSpec, compute_features, feature_channels

_get = _bf._get
TX_HEIGHT, RX_HEIGHT, PIXEL_SIZE = _bf.TX_HEIGHT, _bf.RX_HEIGHT, _bf.PIXEL_SIZE
N_SAMPLES, CHUNK_CPU, CHUNK_CUDA = _bf.N_SAMPLES, _bf.CHUNK_CPU, _bf.CHUNK_CUDA
_END_EXCL, _EPS, _BIG = _bf._END_EXCL, _bf._EPS, _bf._BIG

# ---------------------------------------------------------------- 正規化常數（寫死）
CROSS_COUNT_SCALE = 8.0  # 次（進入＋離開）；結果截斷到 [0, 2]
CROSS_COUNT_CLIP = 2.0
CROSS_SEC_SCALE = 16.0  # Σ 1/max(cosθ, COS_FLOOR)；結果截斷到 [0, 1]
COS_FLOOR = 0.1
OBST_RAW_SCALE = 4.0  # 次（只算進入）；結果截斷到 [0, 2]
OBST_RAW_CLIP = 2.0
SHADOW_SCALE = 20.0  # 公尺；結果截斷到 [0, 1]
BLOCK_DIST_SCALE = 256.0  # 公尺
SDF_MAX = 16  # 像素；結果 = 有號距離 / 16，截到 [-1, 1]
IRR_FLOOR = 1e-6  # log10(值 + IRR_FLOOR)
IRR_SPAN = 6.0  # (log10(值 + 1e-6) + 6) / 6 -> 約 [0, 1]
CURV_MS_SIGMAS = (2.0, 4.0, 8.0)  # 像素
CURV_MS_SCALES = (0.1, 0.03, 0.01)  # 1/公尺
TPI_WINDOWS = (5, 15, 45)  # 方窗邊長（像素）
TPI_SCALES = (2.0, 5.0, 10.0)  # 公尺
SKY_NAZ = 16
SKY_RANGE = 64.0  # 像素
SKY_NDIST = 24
SKY_ANG_SCALE = 0.5  # 弧度（通道 2 = 平均最大仰角 / 0.5，不截斷）
SKY_CHUNK = 8192
TOPHAT_K = 9
TOPHAT_SCALE = 3.0  # 公尺
BORDER_SCALE = 128.0  # 像素
EFF_SCALE = 20.0  # 公尺；eff_height 通道 1、2 與 profile_gap 通道 1 的尺度，截到 [-2, 2]
EFF_H_FLOOR = 0.1  # 公尺；通道 3、4 先對兩個高度取 max(·, 0.1)
EFF_PATH_SCALE = 3.0  # 通道 4 = log10(max(2 h1 h2 / D, 1e-3)) / 3 -> 約 [-1, 1]
EFF_PATH_FLOOR = 1e-3
EFF_RMS_SCALE = 10.0  # 公尺；通道 5 截到 [0, 2]
EFF_MIN_DIST = 2.0  # 像素；水平距離小於這個值的像素 eff_height 全填 0
GAP_STD_SCALE = 10.0  # 公尺；profile_gap 通道 3 截到 [0, 2]
CLEAR_FINE_SCALE = 0.5  # 公尺；clearance_fine = 最小垂直間隙 / 0.5 截到 [-1, 1]（只在間隙 ±0.5 m 內有變化）；cfg 鍵 clearance_fine_scale
CLEAR_MID_SCALE = 3.0  # 公尺；clearance_mid，同上；cfg 鍵 clearance_mid_scale
_SKY_TOL = 1e-3  # 判斷取樣點是否在圖內的容差（像素），避免浮點抖動破壞 D4 對稱
# P16：穿越夾角（cross_angle）與帶號接收面入射角（rx_facet）。公式與常數照事前分析用的版本。
CROSS_ANGLE_M = 6  # 通道數 = 取前 M 次穿越（沿發射器 -> 接收點的順序）
CROSS_SIN_FLOOR = 1e-3  # sin(夾角) 先截到 [1e-3, 1] 再取 log10（擦邊 sin < 0.02 的估計本來就不可靠）
CROSS_ANGLE_SLOPE = 0.3  # 通道值 = 1 + 0.3·log10(sin)：sin = 1e-3 -> 0.1、sin = 1 -> 1.0；沒有第 m 次穿越 = 0（固定值，和有穿越的 [0.1, 1] 分得開）
RX_FACET_COARSE = 0.3  # rx_facet 通道 0 = n·d / 0.3 截到 [-1, 1]
RX_FACET_FINE = 0.03  # rx_facet 通道 1 = n·d / 0.03 截到 [-1, 1]（擦掠像素的解析度）

COVIS_PARAMS = ("covis_n_dir", "covis_near_r", "covis_far_r")
COVIS_FAR_PARAMS = ("covis_n_dir",)   # 遠環版的環邊界與取樣排程寫死在 covis.py（簽章含 covis.py 的內容），只有方位數是參數

_SPECS = [
    FeatureSpec("cross_count", 1, "ray", cost="ray", params=RAY_PARAMS),
    FeatureSpec("cross_sec", 1, "ray", cost="ray", params=RAY_PARAMS),
    FeatureSpec("obst_count_raw", 1, "ray", cost="ray", params=RAY_PARAMS),
    FeatureSpec("shadow_height", 1, "ray", cost="ray", params=RAY_PARAMS),
    FeatureSpec("first_block_dist", 1, "ray", cost="ray", params=RAY_PARAMS),
    FeatureSpec("last_block_dist", 1, "ray", cost="ray", params=RAY_PARAMS),
    FeatureSpec("los_sdf", 1, "ray", cost="ray", params=RAY_PARAMS),
    FeatureSpec("azimuth", 2, "basic", d4_scalar=False),  # 向量場（sin, cos）：D4 下會交換並變號
    FeatureSpec("irradiance", 1, "ray", cost="ray", params=RAY_PARAMS),
    FeatureSpec("normals", 3, "terrain", d4_scalar=False),  # 法向量的水平分量是向量場
    FeatureSpec("curv_ms", 3, "terrain"),
    FeatureSpec("tpi_ms", 3, "terrain"),
    FeatureSpec("skyview", 2, "terrain", cost="ray", params=("rx_height", "pixel_size")),  # 16 方向×24 點的取樣，比射線核心還貴
    FeatureSpec("tophat", 2, "terrain"),
    FeatureSpec("border_dist", 1, "basic"),
    FeatureSpec("eff_height", 5, "ray", cost="ray", params=RAY_PARAMS),
    FeatureSpec("profile_gap", 3, "ray", cost="ray", params=RAY_PARAMS),
    # 與 features.clearance 同一個射線核心量（最小垂直間隙，被擋為負），只差尺度；D4 純量場
    FeatureSpec("clearance_fine", 1, "ray", cost="ray", params=RAY_PARAMS + ("clearance_fine_scale",)),
    FeatureSpec("clearance_mid", 1, "ray", cost="ray", params=RAY_PARAMS + ("clearance_mid_scale",)),
    # backlog 017 二階可見度（lp27/covis.py）：[近環, 中環] 被發射器照到而且從接收點看得到的地表比例（0–1）；D4 純量場。
    # 內部先算一次 LOS 圖（compute_any 同時要 los 時共用），再做 n_dir×28 點的輻射狀掃描。
    FeatureSpec("covis", 2, "ray", cost="ray", params=RAY_PARAMS + COVIS_PARAMS),
    # P16 穿越夾角：發射器 -> 接收點的直線段穿過地表的各點（前 6 次，沿線順序），每點射線與地表夾角的 sin 取 1 + 0.3·log10（沒有 = 0）；
    # 不含位置、不含任何損耗公式。ray 類：在原始方向算再 D4（夾角是純量，旋轉不變）。
    FeatureSpec("cross_angle", CROSS_ANGLE_M, "ray", cost="ray", params=RAY_PARAMS),
    # P16 帶號接收面入射角 n·d（接收點地表法向 · 直射線單位方向；< 0 = 射線從上方來）；兩個尺度（÷0.3、÷0.03，各截到 [-1, 1]）。D4 純量場。
    # 和 incidence_cos 不同：用射線幾何（tx_z_mode 的發射端高度與次像素偏移）、帶號、擦掠範圍（|n·d| < 0.03）有解析度，且不在 D4 之後現算。
    FeatureSpec("rx_facet", 2, "ray", cost="ray", params=RAY_PARAMS),
    # P16 5.8 GHz 遠環二階可見度：同 covis 的定義，掃描半徑 192 px，輸出 [48–96 px, 96–192 px] 兩環（0–1）。D4 純量場。
    FeatureSpec("covis_far", 2, "ray", cost="ray", params=RAY_PARAMS + COVIS_FAR_PARAMS),
    # S20 遠環加第三環：covis_far 的兩環 + 192–384 px 一環（lp27/covis3.py），3 通道（前兩個與 covis_far 同一個值）。D4 純量場。
    FeatureSpec("covis_far3", 3, "ray", cost="ray", params=RAY_PARAMS + COVIS_FAR_PARAMS),
    # S21 依幾何分箱的遠環可見度（lp27/covisbin.py）：covis_far 的兩環各按「取樣點到發射器的水平距離」<64／64–128／≥128 px 分三箱（6 通道，各環各箱加總 = covis_far 該環）；
    # covis_bin2 再按「取樣點地表法向與取樣點→發射器的夾角餘弦」≥0.1／<0.1 分兩箱（12 通道）。只計數／面積比例，不乘權重。D4 純量場。
    FeatureSpec("covis_bin", 6, "ray", cost="ray", params=RAY_PARAMS + COVIS_FAR_PARAMS),
    FeatureSpec("covis_bin2", 12, "ray", cost="ray", params=RAY_PARAMS + COVIS_FAR_PARAMS),
    # 菲涅耳—基爾霍夫繞射參數 ν_max（lp27/fresnel.py）：[415 MHz, 5.775 GHz]，ν/2 截到 [-2, 2]；只有幾何量 ν，沒有繞射損失；D4 純量場。
    FeatureSpec("fresnel_nu", 2, "ray", cost="ray", params=RAY_PARAMS + ("fresnel_nu_scale",)),
]
_COVIS_LIKE = ("covis", "covis_far", "covis_far3", "covis_bin", "covis_bin2")   # 需要 LOS 圖、而且共用已算好的 los 的特徵
EXTRA_FEATURES: dict[str, FeatureSpec] = {s.name: s for s in _SPECS}
EXTRA_FEATURE_NAMES = tuple(EXTRA_FEATURES)
assert not set(EXTRA_FEATURES) & set(FEATURES), "新增特徵名稱不可與既有特徵重複"

# 射線核心要算的原始量
_CORE_NEED = {
    "cross_count": {"cross_count"}, "cross_sec": {"cross_sec"}, "obst_count_raw": {"obst_count_raw"},
    "shadow_height": {"shadow_height"}, "first_block_dist": {"first_block_dist"},
    "last_block_dist": {"last_block_dist"}, "los_sdf": {"los"}, "irradiance": {"los"},
    "eff_height": {"eff_height"}, "profile_gap": {"profile_gap"},
    "clearance_fine": {"cmin"}, "clearance_mid": {"cmin"},   # cmin = 最小垂直間隙（公尺，未正規化；空集合為 _BIG）
    "cross_angle": {"cross_angle"}, "rx_facet": {"rx_facet"},
}
_MULTI_CORE = {"eff_height": 5, "profile_gap": 3, "cross_angle": CROSS_ANGLE_M, "rx_facet": 2}  # 射線核心裡有多個通道的量：(B, C, H*W)


def extra_feature_channels(names) -> int:
    return sum(_espec(n).channels for n in names)


def any_channels(names) -> int:
    return sum(_anyspec(n).channels for n in names)


def _espec(name: str) -> FeatureSpec:
    if name not in EXTRA_FEATURES:
        raise KeyError(f"未知的新增特徵 {name!r}；可用：{', '.join(EXTRA_FEATURE_NAMES)}"
                       "（混用既有特徵請用 compute_any）")
    return EXTRA_FEATURES[name]


def _anyspec(name: str) -> FeatureSpec:
    if name in EXTRA_FEATURES:
        return EXTRA_FEATURES[name]
    if name in FEATURES:
        return FEATURES[name]
    raise KeyError(f"未知特徵 {name!r}；既有：{', '.join(FEATURES)}；新增：{', '.join(EXTRA_FEATURES)}")


# ---------------------------------------------------------------- 射線核心

def _ray_extra(hm, gr, gc, r0, c0, z_tx, need, K, chunk, rx_h, px, geom=None):
    """hm、gr、gc (B,H,W)。回傳 {名稱: (B,H*W)}，只算 need 裡要的（已正規化；"los" 為 0/1；"cmin" 是未正規化的公尺）。
    geom：規則 2 的 ``features.RayGeom``（None = 原本的算法）。"""
    B, H, W = hm.shape
    dev = hm.device
    hmf = hm.reshape(B, H * W)
    src = torch.stack([hm, gr, gc], dim=1) if "cross_sec" in need else hm.unsqueeze(1)
    i_g2 = None
    if "cross_angle" in need:  # 多一個取樣通道：|∇h|²（每公尺的斜率平方），沿線雙線性內插（接在既有通道後面，既有通道的取樣不受影響）
        i_g2 = src.shape[1]
        src = torch.cat([src, (gr * gr + gc * gc).unsqueeze(1)], dim=1)
    gstack = torch.stack([gr, gc], dim=1) if "rx_facet" in need else None   # (B,2,H,W)：在接收點取一次（不沿線）
    r0f, c0f = r0.float(), c0.float()
    t = torch.linspace(0.0, 1.0, K, device=dev, dtype=torch.float32)
    idx = torch.arange(H * W, device=dev)
    pr_all = (idx // W).float()
    pc_all = (idx % W).float()
    if geom is not None:  # 規則 2：發射器與接收點都用高度圖索引座標的浮點位置
        r0f, c0f = geom.r0f, geom.c0f
        pr_all, pc_all = geom.map_rx(pr_all, pc_all)
    need_blocked = bool(need & {"cross_count", "cross_sec", "obst_count_raw", "first_block_dist",
                                "last_block_dist"})
    out = {n: (torch.empty(B, _MULTI_CORE[n], H * W, device=dev, dtype=torch.float32) if n in _MULTI_CORE
               else torch.empty(B, H * W, device=dev, dtype=torch.float32)) for n in need}
    wm1, hm1 = max(W - 1, 1), max(H - 1, 1)

    for s in range(0, H * W, chunk):
        e = min(s + chunk, H * W)
        dr = pr_all[s:e][None] - r0f[:, None]
        dc = pc_all[s:e][None] - c0f[:, None]
        D = torch.sqrt(dr * dr + dc * dc)  # 像素
        zr = (hmf[:, s:e] if geom is None else _bf.rx_ground(hm.unsqueeze(1), pr_all[s:e], pc_all[s:e], H, W)) + rx_h
        R = r0f[:, None, None] + t * dr[..., None]
        C = c0f[:, None, None] + t * dc[..., None]
        grid = torch.stack([C / wm1 * 2 - 1, R / hm1 * 2 - 1], dim=-1)
        smp = F.grid_sample(src, grid, mode="bilinear", padding_mode="border", align_corners=True)
        ht = smp[:, 0]
        zt = z_tx[:, None]
        line = zt[..., None] + t * (zr - zt)[..., None]
        gap = line - ht
        d_tx = t * D[..., None]  # 像素
        d_rx = D[..., None] - d_tx
        valid = (d_tx >= _END_EXCL - _EPS) & (d_rx >= _END_EXCL - _EPS)
        if need & {"los", "cmin"}:
            cmin = torch.where(valid, gap, torch.full_like(gap, _BIG)).amin(-1)
            if "los" in need:
                out["los"][:, s:e] = (cmin >= 0).float()
            if "cmin" in need:
                out["cmin"][:, s:e] = cmin
        if "shadow_height" in need:
            slope = (ht - zt[..., None]) / (d_tx * px).clamp_min(1e-6)
            mstar = torch.where(valid, slope, torch.full_like(slope, -_BIG)).amax(-1)
            need_h = zt + mstar * (D * px)  # 要看到發射器，接收點至少要這麼高
            sh = ((need_h - zr).clamp_min(0.0) / SHADOW_SCALE).clamp(0.0, 1.0)
            out["shadow_height"][:, s:e] = torch.where(valid.any(-1), sh, torch.zeros_like(sh))  # 無有效點 = 沒被擋
        if "eff_height" in need:
            # 沿線地形高度對水平距離 s 做最小平方直線擬合（以 s 的中心化做閉式解，數值穩定）
            Dm = D * px
            sc = d_tx * px - (Dm / 2)[..., None]
            h_mean = ht.mean(-1)
            b_fit = (sc * (ht - h_mean[..., None])).sum(-1) / (sc * sc).sum(-1).clamp_min(1e-12)
            a_tx = h_mean - b_fit * (Dm / 2)  # 平均地面線在發射端位置的高度
            a_rx = h_mean + b_fit * (Dm / 2)  # ... 在接收端位置的高度
            h1 = z_tx[:, None] - a_tx
            h2 = zr - a_rx
            resid = ht - (h_mean[..., None] + b_fit[..., None] * sc)
            rms = torch.sqrt((resid * resid).mean(-1))
            Ds = Dm.clamp_min(1e-6)
            h1c, h2c = h1.clamp_min(EFF_H_FLOOR), h2.clamp_min(EFF_H_FLOOR)
            ch = torch.stack([
                (h1 / EFF_SCALE).clamp(-2.0, 2.0),
                (h2 / EFF_SCALE).clamp(-2.0, 2.0),
                torch.atan((h1c + h2c) / Ds).clamp(0.0, 1.0),
                torch.log10((2.0 * h1c * h2c / Ds).clamp_min(EFF_PATH_FLOOR)) / EFF_PATH_SCALE,
                (rms / EFF_RMS_SCALE).clamp(0.0, 2.0)], dim=1)
            far = (D >= EFF_MIN_DIST)[:, None]
            out["eff_height"][:, :, s:e] = torch.where(far, ch, torch.zeros_like(ch))
        if "profile_gap" in need:
            gmean = gap.mean(-1)
            gstd = gap.std(-1, unbiased=False)
            gpos = gap.argmin(-1).float() / (K - 1)
            out["profile_gap"][:, :, s:e] = torch.stack([
                (gmean / EFF_SCALE).clamp(-2.0, 2.0), gpos, (gstd / GAP_STD_SCALE).clamp(0.0, 2.0)], dim=1)
        if need_blocked:
            blocked = (gap < 0) & valid
            prev = torch.cat([torch.zeros_like(blocked[..., :1]), blocked[..., :-1]], dim=-1)
            nxt = torch.cat([blocked[..., 1:], torch.zeros_like(blocked[..., :1])], dim=-1)
            enter = blocked & ~prev  # 一段被擋區間的第一個取樣點
            leave = blocked & ~nxt  # 一段被擋區間的最後一個取樣點
            if "obst_count_raw" in need:
                out["obst_count_raw"][:, s:e] = (enter.sum(-1).float() / OBST_RAW_SCALE).clamp(0.0, OBST_RAW_CLIP)
            if "cross_count" in need:
                n_cross = enter.sum(-1).float() + leave.sum(-1).float()
                out["cross_count"][:, s:e] = (n_cross / CROSS_COUNT_SCALE).clamp(0.0, CROSS_COUNT_CLIP)
            if "cross_sec" in need:
                zdiff = zr - zt
                length = torch.sqrt((D * px) ** 2 + zdiff ** 2).clamp_min(1e-6)  # 三維射線長度
                gr_s, gc_s = smp[:, 1], smp[:, 2]
                dot = (-gr_s * (dr * px / length)[..., None] - gc_s * (dc * px / length)[..., None]
                       + (zdiff / length)[..., None])
                cos = dot.abs() * torch.rsqrt(1.0 + gr_s * gr_s + gc_s * gc_s)
                secf = 1.0 / cos.clamp_min(COS_FLOOR)
                tot = (secf * (enter | leave).float()).sum(-1)
                out["cross_sec"][:, s:e] = (tot / CROSS_SEC_SCALE).clamp(0.0, 1.0)
            if "first_block_dist" in need or "last_block_dist" in need:
                anyb = blocked.any(-1)
                if "first_block_dist" in need:
                    d1 = torch.where(blocked, d_tx, torch.full_like(d_tx, _BIG)).amin(-1)
                    out["first_block_dist"][:, s:e] = torch.where(
                        anyb, d1 * px / BLOCK_DIST_SCALE, torch.zeros_like(d1))
                if "last_block_dist" in need:
                    d2 = torch.where(blocked, d_rx, torch.full_like(d_rx, _BIG)).amin(-1)
                    out["last_block_dist"][:, s:e] = torch.where(
                        anyb, d2 * px / BLOCK_DIST_SCALE, torch.zeros_like(d2))
        if need & {"cross_angle", "rx_facet"}:
            Dm = D * px                                                          # 水平距離（公尺）
            L3 = torch.sqrt(Dm * Dm + (zr - zt) ** 2).clamp_min(1e-6)            # 三維射線長度
        if "cross_angle" in need:
            # 穿越點 = 相鄰兩個取樣點「被擋／沒被擋」不同的那一格（和 cross_count 的進入／離開同一個判定，但這裡每個穿越點各留一個通道）。
            # 該點射線與地表的夾角：sin = |n·d| = |dgap/ds|·(Dm/L3)/sqrt(1 + |∇h|²)（ds = 取樣點的水平間距，公尺；∇h 在該格兩端取平均）。
            blk = (gap < 0) & valid
            tr = blk[..., 1:] != blk[..., :-1]                                   # (B,n,K-1)
            order = torch.cumsum(tr, -1, dtype=torch.int16)                  # 第幾次穿越（1 起算；K <= 32767 夠用，比 int64 省 4 倍暫存）
            ds = (Dm / (K - 1)).clamp_min(1e-6)
            dgds = (gap[..., 1:] - gap[..., :-1]) / ds[..., None]
            g2 = smp[:, i_g2]
            sin_x = dgds.abs() * (Dm / L3)[..., None] * torch.rsqrt(1.0 + 0.5 * (g2[..., 1:] + g2[..., :-1]))
            for m in range(CROSS_ANGLE_M):
                mk = tr & (order == m + 1)
                sm = (sin_x * mk).sum(-1)                                        # 第 m+1 次穿越的 sin（每個 (b,像素) 至多一格符合）
                lg = 1.0 + CROSS_ANGLE_SLOPE * torch.log10(sm.clamp(CROSS_SIN_FLOOR, 1.0))
                out["cross_angle"][:, m, s:e] = torch.where(mk.any(-1), lg, torch.zeros_like(lg))
        if "rx_facet" in need:
            # 帶號的接收面入射角 n·d：n = 接收點地表的單位法向（向上），d = 直射線的單位方向（發射器 -> 接收點）；< 0 = 射線從上方來。
            gg = F.grid_sample(gstack, torch.stack([pc_all[s:e] / wm1 * 2 - 1, pr_all[s:e] / hm1 * 2 - 1], dim=-1)
                               .reshape(1, e - s, 1, 2).expand(B, -1, -1, -1),
                               mode="bilinear", padding_mode="border", align_corners=True)[..., 0]   # (B,2,n)
            g_r, g_c = gg[:, 0], gg[:, 1]
            Ds = D.clamp_min(1e-6)
            nd = (-(g_r * (dr / Ds) + g_c * (dc / Ds)) * Dm + (zr - zt)) / L3 * torch.rsqrt(1.0 + g_r * g_r + g_c * g_c)
            rf = torch.stack([(nd / RX_FACET_COARSE).clamp(-1.0, 1.0), (nd / RX_FACET_FINE).clamp(-1.0, 1.0)], dim=1)
            out["rx_facet"][:, :, s:e] = torch.where(valid.any(-1)[:, None], rf, torch.zeros_like(rf))   # 離發射器 < 2 像素（沒有有效取樣點）= 0
    return out


def _los_sdf(los, max_d: int = SDF_MAX):
    """los (B,H,W) 0/1 -> (B,H,W) 有號距離 / max_d，LOS 區為正、陰影區為負，截到 [-1, 1]。

    用反覆的 3x3 max-pool 膨脹近似（棋盤距離）。相鄰的兩個異類像素各為 ±0.5（邊界在兩者中間）。
    整張都是同一類時沒有邊界，值為 ±1（截斷）。"""
    x = (los > 0.5).float().unsqueeze(1)

    def dist_to(mask):  # 每個像素到最近的 mask==1 像素的步數（至少 1；>max_d 以 max_d + 1 計）
        cur = mask
        reached = torch.zeros_like(mask)  # 已被膨脹覆蓋的步數累計
        for _ in range(max_d):
            cur = F.max_pool2d(cur, 3, stride=1, padding=1)
            reached = reached + (1.0 - cur)  # 還沒被覆蓋的那些步數
        return reached + 1.0

    d_to_shadow = dist_to(1.0 - x)  # 對 LOS 像素有意義
    d_to_los = dist_to(x)  # 對陰影像素有意義
    d = torch.where(x > 0.5, d_to_shadow - 0.5, -(d_to_los - 0.5))
    return (d / max_d).clamp(-1.0, 1.0)[:, 0]


# ---------------------------------------------------------------- 地形特徵

def _laplacian(h, px):
    """5 點 Laplacian，邊界一圈沿用內側值（與 features.curv 同一做法）。h (B,H,W)。"""
    if h.shape[1] < 3 or h.shape[2] < 3:
        return torch.zeros_like(h)
    lap = (h[:, :-2, 1:-1] + h[:, 2:, 1:-1] + h[:, 1:-1, :-2] + h[:, 1:-1, 2:] - 4 * h[:, 1:-1, 1:-1]) / (px * px)
    return F.pad(lap[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]


def _gauss_blur(h, sigma):
    """可分離高斯平滑（半徑 ceil(3σ)，邊界複製填補）。h (B,H,W)。"""
    rad = int(math.ceil(3.0 * sigma))
    x = torch.arange(-rad, rad + 1, device=h.device, dtype=h.dtype)
    k = torch.exp(-(x * x) / (2.0 * sigma * sigma))
    k = k / k.sum()
    y = h[:, None]
    y = F.conv2d(F.pad(y, (rad, rad, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    y = F.conv2d(F.pad(y, (0, 0, rad, rad), mode="replicate"), k.view(1, 1, -1, 1))
    return y[:, 0]


def _box_mean(h, win):
    p = win // 2
    y = F.pad(h[:, None], (p, p, p, p), mode="replicate")
    return F.avg_pool2d(y, win, stride=1)[:, 0]


def _tophat(h, k):
    """回傳 (高度 - 開運算, 閉運算 - 高度)，k x k 方形結構元素；邊界外不參與 max/min。"""
    p = k // 2
    x = h[:, None]
    ero = -F.max_pool2d(-x, k, stride=1, padding=p)
    opening = F.max_pool2d(ero, k, stride=1, padding=p)
    dil = F.max_pool2d(x, k, stride=1, padding=p)
    closing = -F.max_pool2d(-dil, k, stride=1, padding=p)
    return (x - opening)[:, 0], (closing - x)[:, 0]


def _skyview(hm, px, rx_h, chunk):
    """hm (B,H,W) -> (B,2,H,W)：[16 方向 cos²(最大仰角) 平均, 16 方向最大仰角平均 / SKY_ANG_SCALE]。

    距離 1 到 SKY_RANGE 像素之間取 SKY_NDIST 個等比間距的點（雙線性內插）；仰角 =
    atan((那點高 - (本點高 + rx_h)) / (距離 * px))，負的當 0，超出圖的點不算（當 0）。"""
    B, H, W = hm.shape
    dev = hm.device
    hmf = hm.reshape(B, H * W)
    hm4 = hm.unsqueeze(1)
    dists = torch.logspace(0.0, math.log10(SKY_RANGE), SKY_NDIST, device=dev, dtype=torch.float32)
    idx = torch.arange(H * W, device=dev)
    pr_all = (idx // W).float()
    pc_all = (idx % W).float()
    wm1, hm1 = max(W - 1, 1), max(H - 1, 1)
    az = torch.arange(SKY_NAZ, dtype=torch.float64) * (2.0 * math.pi / SKY_NAZ)
    dirs = [(float(math.cos(a)), float(math.sin(a))) for a in az]  # (row 方向, col 方向)
    out1 = torch.zeros(B, H * W, device=dev)
    out2 = torch.zeros(B, H * W, device=dev)
    for s in range(0, H * W, chunk):
        e = min(s + chunk, H * W)
        h0 = (hmf[:, s:e] + rx_h)[..., None]  # (B,n,1)
        pr, pc = pr_all[s:e][:, None], pc_all[s:e][:, None]  # (n,1)
        a1 = torch.zeros(B, e - s, device=dev)
        a2 = torch.zeros(B, e - s, device=dev)
        for dr_, dc_ in dirs:
            R = pr + dr_ * dists[None]  # (n,K)
            C = pc + dc_ * dists[None]
            inb = (R >= -_SKY_TOL) & (R <= H - 1 + _SKY_TOL) & (C >= -_SKY_TOL) & (C <= W - 1 + _SKY_TOL)
            grid = torch.stack([C / wm1 * 2 - 1, R / hm1 * 2 - 1], dim=-1)[None].expand(B, -1, -1, -1)
            ht = F.grid_sample(hm4, grid, mode="bilinear", padding_mode="border", align_corners=True)[:, 0]
            ang = torch.atan2(ht - h0, dists * px)
            ang = torch.where(inb[None], ang, torch.zeros_like(ang)).clamp_min(0.0)
            mx = ang.amax(-1)
            a1 += torch.cos(mx) ** 2
            a2 += mx
        out1[:, s:e] = a1 / SKY_NAZ
        out2[:, s:e] = a2 / SKY_NAZ / SKY_ANG_SCALE
    return torch.stack([out1.reshape(B, H, W), out2.reshape(B, H, W)], dim=1)


# ---------------------------------------------------------------- 主函式

@torch.no_grad()
def compute_extra_features(hm, tx_rc, names, cfg=None, los=None) -> torch.Tensor:
    """hm: (B,1,H,W) 或 (B,H,W)，公尺；tx_rc: (B,2) (row, col)；names 只能是 EXTRA_FEATURES 的名稱。
    回傳 float32 (B, extra_feature_channels(names), H, W)，通道依 names 順序。
    los：選用，已經算好的 features.los（(B,H,W) 或 (B,1,H,W)，同一組 cfg）；只有 covis 會用它（沒給就自己算一次）。"""
    names = list(names)
    for n in names:
        _espec(n)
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
    tx_h = float(_get(cfg, "tx_height", TX_HEIGHT))
    rx_h = float(_get(cfg, "rx_height", RX_HEIGHT))
    px = float(_get(cfg, "pixel_size", PIXEL_SIZE))
    K = int(_get(cfg, "n_samples", N_SAMPLES))
    chunk = _get(cfg, "chunk", None)
    chunk = int(chunk if chunk is not None else (CHUNK_CUDA if dev.type == "cuda" else CHUNK_CPU))
    sky_chunk = int(_get(cfg, "sky_chunk", SKY_CHUNK))
    if K < 2 or chunk < 1 or sky_chunk < 1:
        raise ValueError("n_samples 需 >= 2，chunk、sky_chunk 需 >= 1")
    if not names:
        return torch.empty(B, 0, H, W, device=dev)

    ar = torch.arange(B, device=dev)
    if "irradiance" in names and _bf.tx_z_mode(cfg) != "const":
        raise ValueError("tx_z_mode 不是 const 時不支援 irradiance（它混用射線與便宜特徵的發射端高度）")
    z_tx, geom = _bf.tx_origin(hm, r0, c0, cfg, tx_h)   # const：hm[tx] + tx_h，geom=None（與加入 tx_z_mode 之前相同）
    rr = torch.arange(H, device=dev, dtype=torch.float32)[None, :, None]
    cc = torch.arange(W, device=dev, dtype=torch.float32)[None, None, :]
    dr, dc = torch.broadcast_tensors(rr - r0.float()[:, None, None], cc - c0.float()[:, None, None])

    grads = None

    def get_grads():
        nonlocal grads
        if grads is None:
            grads = torch.gradient(hm, spacing=px, dim=(1, 2))
        return grads

    need_core = set()
    for n in names:
        need_core |= _CORE_NEED.get(n, set())
    if any(n in names for n in _COVIS_LIKE) and los is None:
        need_core.add("los")
    core = {}
    if need_core:
        gr, gc = get_grads() if need_core & {"cross_sec", "cross_angle", "rx_facet"} else (None, None)
        core = _ray_extra(hm, gr, gc, r0, c0, z_tx, need_core, K, chunk, rx_h, px, geom)

    chans = []
    for n in names:
        if n in ("cross_count", "cross_sec", "obst_count_raw", "shadow_height", "first_block_dist",
                 "last_block_dist"):
            chans.append(core[n].reshape(B, 1, H, W))
        elif n in _MULTI_CORE:
            chans.append(core[n].reshape(B, _MULTI_CORE[n], H, W))
        elif n in ("clearance_fine", "clearance_mid"):
            scale = float(_get(cfg, n + "_scale", CLEAR_FINE_SCALE if n == "clearance_fine" else CLEAR_MID_SCALE))
            if scale <= 0:
                raise ValueError(f"{n}_scale 需 > 0")
            chans.append((core["cmin"] / scale).clamp(-1.0, 1.0).reshape(B, 1, H, W))
        elif n == "los_sdf":
            chans.append(_los_sdf(core["los"].reshape(B, H, W))[:, None])
        elif n == "covis":
            lm = core["los"].reshape(B, H, W) if los is None else torch.as_tensor(los, device=dev).reshape(B, H, W)
            chans.append(_cv.covis(hm, lm, rx_h, px,
                                   int(_get(cfg, "covis_n_dir", _cv.COVIS_N_DIR)),
                                   float(_get(cfg, "covis_near_r", _cv.COVIS_NEAR_R)),
                                   float(_get(cfg, "covis_far_r", _cv.COVIS_FAR_R)), chunk))
        elif n == "covis_far":
            lm = core["los"].reshape(B, H, W) if los is None else torch.as_tensor(los, device=dev).reshape(B, H, W)
            chans.append(_cv.covis_reach(hm, lm, rx_h, px, int(_get(cfg, "covis_n_dir", _cv.COVIS_N_DIR)), chunk))
        elif n == "covis_far3":
            lm = core["los"].reshape(B, H, W) if los is None else torch.as_tensor(los, device=dev).reshape(B, H, W)
            chans.append(_cv3.covis_reach3(hm, lm, rx_h, px, int(_get(cfg, "covis_n_dir", _cv.COVIS_N_DIR)), chunk))
        elif n in ("covis_bin", "covis_bin2"):
            lm = core["los"].reshape(B, H, W) if los is None else torch.as_tensor(los, device=dev).reshape(B, H, W)
            chans.append(_cb.covis_reach_bin(hm, lm, rx_h, px, tx, int(_get(cfg, "covis_n_dir", _cv.COVIS_N_DIR)), chunk,
                                             cos_bins=(n == "covis_bin2"), z_tx=z_tx))
        elif n == "fresnel_nu":
            chans.append(_fr.fresnel_nu(hm, tx, cfg))
        elif n == "azimuth":
            D = torch.sqrt(dr * dr + dc * dc)
            ok = D > 0
            Ds = torch.where(ok, D, torch.ones_like(D))
            chans.append(torch.stack([torch.where(ok, dc / Ds, torch.zeros_like(D)),
                                      torch.where(ok, -dr / Ds, torch.zeros_like(D))], dim=1))
        elif n == "irradiance":
            aux = compute_features(hm, tx, ["incidence_cos", "logdist3d"], cfg)  # 既有特徵
            cos_i, ld = aux[:, 0], aux[:, 1]
            d3sq = 10.0 ** (2.0 * ld)  # logdist3d 已 clamp 在 >= 1 公尺
            val = core["los"].reshape(B, H, W) * cos_i.clamp_min(0.0) / d3sq
            chans.append(((torch.log10(val + IRR_FLOOR) + IRR_SPAN) / IRR_SPAN)[:, None])
        elif n == "normals":
            gr, gc = get_grads()
            nz = torch.rsqrt(1.0 + gr * gr + gc * gc)
            chans.append(torch.stack([-gr * nz, -gc * nz, nz], dim=1))
        elif n == "curv_ms":
            hd = hm.double()  # 小的二階差分除以小的尺度會放大 float32 誤差，這裡用 float64 算
            chans.append(torch.stack([(_laplacian(_gauss_blur(hd, sg), px) / sc).float()
                                      for sg, sc in zip(CURV_MS_SIGMAS, CURV_MS_SCALES)], dim=1))
        elif n == "tpi_ms":
            chans.append(torch.stack([(hm - _box_mean(hm, w)) / sc
                                      for w, sc in zip(TPI_WINDOWS, TPI_SCALES)], dim=1))
        elif n == "skyview":
            chans.append(_skyview(hm, px, rx_h, sky_chunk))
        elif n == "tophat":
            wt, bt = _tophat(hm, TOPHAT_K)
            chans.append(torch.stack([wt / TOPHAT_SCALE, bt / TOPHAT_SCALE], dim=1))
        else:  # border_dist
            d = torch.minimum(torch.minimum(rr, (H - 1) - rr), torch.minimum(cc, (W - 1) - cc))
            chans.append((d * px / BORDER_SCALE).expand(B, H, W)[:, None])
    return torch.cat(chans, dim=1).float()


@torch.no_grad()
def compute_any(hm, tx_rc, names, cfg=None, z_floor=None) -> torch.Tensor:
    """names 可混用既有（features.FEATURES）與新增（EXTRA_FEATURES）特徵；通道依 names 順序串接。
    既有與新增各自只呼叫一次（射線核心共用）。z_floor：見 ``features.compute_features``（只有既有的便宜特徵用得到）。"""
    names = list(names)
    for n in names:
        _anyspec(n)
    old = [n for n in names if n in FEATURES]
    new = [n for n in names if n in EXTRA_FEATURES]
    f_old = compute_features(hm, tx_rc, old, cfg, **({} if z_floor is None else {"z_floor": z_floor})) if old else None
    off_old, off_new, parts = {}, {}, []
    i = j = 0
    for n in old:
        off_old.setdefault(n, i)
        i += FEATURES[n].channels
    los = f_old[:, off_old["los"]] if (any(n in new for n in _COVIS_LIKE) and "los" in off_old) else None   # covis 共用已算好的 LOS 圖
    f_new = compute_extra_features(hm, tx_rc, new, cfg, los=los) if new else None
    for n in new:
        off_new.setdefault(n, j)
        j += EXTRA_FEATURES[n].channels
    for n in names:
        if n in FEATURES:
            parts.append(f_old[:, off_old[n]:off_old[n] + FEATURES[n].channels])
        else:
            parts.append(f_new[:, off_new[n]:off_new[n] + EXTRA_FEATURES[n].channels])
    return torch.cat(parts, dim=1).float()
