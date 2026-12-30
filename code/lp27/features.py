"""幾何特徵（規格 3.5）：由高度圖與發射器位置算出，只用幾何，不含任何傳播公式。

    compute_features(hm, tx_rc, names, cfg=None) -> float32 (B, C, H, W)
    feature_channels(names) -> int

座標與高度約定
    - 像素 (r, c) 的中心就在整數座標 (r, c)，高度圖在像素中心之間做雙線性內插；
      每像素 PIXEL_SIZE 公尺（水平距離用，高度本來就是公尺）。
    - 發射端高度 = 發射器所在像素的地面高 + TX_HEIGHT；接收端 = 各像素地面高 + RX_HEIGHT。
射線核心（los、clearance、horizon_margin、blocked_frac、blocked_len、obst_count）
    對每個像素 p，在線段 tx -> p 上等距取 K 個點（t = i/(K-1)），雙線性內插取地形高度 h(t)，
    與直線高度 L(t) 比較；間隙 g(t) = L(t) - h(t)，g < 0 就是被擋。
    「有效取樣點」：離兩個端點（水平距離）各 >= 1 像素的取樣點；端點附近 1 像素內的不看。
    沒有有效取樣點的像素（離發射器 < 2 像素，含發射器本身）視為沒被擋：
    los = 1，clearance 與 horizon_margin 取上限，其餘為 0。
    射線核心按像素分塊（chunk 個像素 x K 個取樣點 x B），控制記憶體；CPU/GPU 皆可。

發射端高度規則（cfg 鍵 ``tx_z_mode``、``tx_z_const``；預設 ``const`` = 上面的「地面 + tx_height」，數值與沒有這兩個鍵時逐位元相同）
    "floor_next3"：規則 1，z_tx = floor(hm[tx_row+1, tx_col]) + tx_z_const（等於官方公布的 tx_z_m，train／val 全部一致；hm 是輸入的原始陣列方向，公尺）。
    "floor_next3_reg"：規則 1 + 規則 2，另把發射器放在 (A·row + A, A·col)、接收點映射成 (1/3 + B·i, 1/3 + B·j)（見 ``tx_origin``）。
cfg 鍵 ``tx_z_cheap``（預設 False；只有 tx_z_mode ≠ const 時才能開）：便宜特徵 ``logdist3d``、``elev_angle``、``incidence_cos`` 的發射端高度
    改用規則 1 的 z_tx（= floor(hm[tx_row+1, tx_col]) + tx_z_const，不套規則 2 的次像素偏移），而不是「hm[tx] + tx_height」。
    z_tx 是每樣本的純量、對 D4 不變：``compute_features(..., z_floor=...)`` 的 z_floor = floor(hm[tx_row+1, tx_col])（``tx_floor_next``，
    在原始方向算好，``Batch.tx_zfloor`` 帶著它過 D4）；沒給時從輸入的 hm 現算（只在輸入是未旋轉的原始方向時才對）。
    只作用在射線類特徵（本檔的射線核心、features_extra 的射線核心與 fresnel_nu；covis 經由 los）。規則依賴陣列方向，所以只能對
    「未旋轉」的輸入算（訓練：快取特徵之後才做 D4；推論：k=0 算一次再旋轉），見 開發筆記（未公開）。

cfg 可為 dict 或有屬性的物件（取不到的鍵用模組預設）。可用的鍵：
    tx_height, rx_height, pixel_size, n_samples (K), chunk, gauss_sigma,
    hm_range (lo, hi)  [hm_minmax 必須提供；取自 metadata.json 的 heightmap_range_m],
    以及下面各個 *_scale。
正規化常數都是寫死的固定值（不看資料統計）；數值是依物理量級先定的，資料稽核後可再調。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------- 常數
TX_HEIGHT = 3.0  # 公尺，發射器高出地面
RX_HEIGHT = 1.0  # 公尺，接收面高出地面
PIXEL_SIZE = 1.0  # 公尺 / 像素
N_SAMPLES = 256  # 射線取樣點數 K
CHUNK = None  # 射線核心每塊的像素數（每個樣本）；None = CPU 用 CHUNK_CPU、CUDA 用 CHUNK_CUDA
CHUNK_CPU = 1024  # 量測：256x256 上 CPU 最快（快取友善），4096 慢 1.5 倍
CHUNK_CUDA = 8192
GAUSS_SIGMA = 8.0  # 像素

HM_REL_SCALE = 30.0  # 公尺
DXDY_SCALE = 256.0  # 像素（固定 256，不隨圖大小變）
DIST2D_SCALE = 256.0  # 公尺
CLEARANCE_SCALE = 20.0  # 公尺；結果截斷到 [-1, 1]
HORIZON_SCALE = 0.25  # 弧度；結果截斷到 [-1, 1]
BLOCKED_LEN_SCALE = 100.0  # 公尺
OBST_SCALE = 8.0  # 次；結果截斷到 [0, 1]
SLOPE_SCALE = 1.0  # 公尺/公尺
CURV_SCALE = 0.25  # 1/公尺
ELEV_SCALE = math.pi / 2  # 弧度

TX_Z_MODES = ("const", "floor_next3", "floor_next3_reg")   # 要和 config.TX_Z_MODES 一致（tests/test_txz.py 守住）
TX_Z_CONST = 3.0  # 公尺；規則 1 的常數（官方說的發射器高 3 m）
_RX_OFF = 1.0 / 3.0  # 規則 2：標籤格點相對高度圖的偏移（像素）

_END_EXCL = 1.0  # 端點附近排除的像素數
_EPS = 1e-3  # 剛好 1 像素的取樣點視為有效（避免浮點抖動）
_BIG = 1.0e4


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    channels: int
    kind: str  # "basic" | "terrain" | "ray"
    # D4 下的純量場：把輸入（高度圖與發射器位置）做 D4 變換再算特徵，等於先算特徵再對特徵圖做同樣的 D4 變換
    # （不需要交換通道或變號）。True 的特徵可以對未增強的資料算一次後快取，之後只對特徵圖做 D4。
    # 依據：tests/test_features.py::test_d4_scalar_flag_matches_equivariance（射線類特徵在浮點平手的像素上
    # 有 ≤1–2% 的像素差異，屬於數值雜訊，不是系統性差異）。
    d4_scalar: bool = True
    # 磁碟特徵快取（lp27/featcache.py）用的屬性：
    # cost：「ray」= 用到射線取樣核心（或同量級的大量取樣，例如 skyview），每個樣本要幾十毫秒，值得算一次存到磁碟；
    #       「cheap」= 逐元素或小卷積，每步現算比讀檔便宜。新增特徵時依實測決定（tools 裡沒有自動判斷，要自己標）。
    cost: str = "cheap"
    # binary：值只有 0／1（磁碟上存 uint8，其他存 float16；存檔時會檢查，不是 0／1 就報錯）
    binary: bool = False
    # params：影響這個特徵數值的 cfg 鍵（feature_params 的欄位名）。cost="ray" 一定要列，否則 cfg 改了會誤用舊快取；
    # 會雜湊進快取檔名。不含 chunk（只影響記憶體，不影響數值）。
    params: tuple = ()


RAY_PARAMS = ("tx_height", "rx_height", "pixel_size", "n_samples")      # 射線核心的共同參數

_SPECS = [
    FeatureSpec("hm_minmax", 1, "basic"),
    FeatureSpec("tx_onehot", 1, "basic"),
    FeatureSpec("hm_rel", 1, "basic"),
    FeatureSpec("tx_gauss", 1, "basic"),
    FeatureSpec("dxdy", 2, "basic", d4_scalar=False),  # 向量場：D4 下 (Δrow, Δcol) 會交換並變號
    FeatureSpec("dist2d", 1, "basic"),
    FeatureSpec("logdist3d", 1, "basic"),
    FeatureSpec("elev_angle", 1, "basic"),
    FeatureSpec("los", 1, "ray", cost="ray", binary=True, params=RAY_PARAMS),
    FeatureSpec("clearance", 1, "ray", cost="ray", params=RAY_PARAMS + ("clearance_scale",)),
    FeatureSpec("horizon_margin", 1, "ray", cost="ray", params=RAY_PARAMS + ("horizon_scale",)),
    FeatureSpec("blocked_frac", 1, "ray", cost="ray", params=RAY_PARAMS),
    FeatureSpec("blocked_len", 1, "ray", cost="ray", params=RAY_PARAMS + ("blocked_len_scale",)),
    FeatureSpec("obst_count", 1, "ray", cost="ray", params=RAY_PARAMS + ("obst_scale",)),
    FeatureSpec("slope", 1, "terrain"),
    FeatureSpec("curv", 1, "terrain"),
    FeatureSpec("incidence_cos", 1, "terrain"),
]
FEATURES: dict[str, FeatureSpec] = {s.name: s for s in _SPECS}
FEATURE_NAMES = tuple(FEATURES)


def d4_scalar_features(names) -> bool:
    """names 裡每個特徵都是 D4 純量場嗎（是 → 訓練時特徵可以先算再做 D4）。"""
    return all(_spec(n).d4_scalar for n in names)


def feature_channels(names) -> int:
    """names 對應的輸出通道總數。"""
    return sum(_spec(n).channels for n in names)


def _spec(name: str) -> FeatureSpec:
    if name not in FEATURES:
        raise KeyError(f"未知特徵 {name!r}；可用：{', '.join(FEATURE_NAMES)}")
    return FEATURES[name]


def _get(cfg, key, default):
    if cfg is None:
        return default
    v = cfg.get(key, None) if isinstance(cfg, dict) else getattr(cfg, key, None)
    return default if v is None else v


# ---------------------------------------------------------------- 發射端高度規則（tx_z_mode）

def tx_z_mode(cfg) -> str:
    """cfg 的 tx_z_mode（沒設 = "const"）；不認得的值報錯。"""
    m = _get(cfg, "tx_z_mode", "const")
    if m not in TX_Z_MODES:
        raise ValueError(f"tx_z_mode 只能是 {'/'.join(TX_Z_MODES)}：{m!r}")
    return m


CHEAP_Z_FEATURES = ("logdist3d", "elev_angle", "incidence_cos")   # 便宜特徵裡用發射端絕對高度 z_tx 的（tx_z_cheap 開啟時改用規則 1 的 z）


def tx_z_cheap(cfg) -> bool:
    """cfg 的 tx_z_cheap（沒設 = False）。開啟但 tx_z_mode 是 const 時報錯（沒有規則 1 的 z 可用，不能默默忽略）。"""
    v = _get(cfg, "tx_z_cheap", False)
    if not isinstance(v, bool):
        raise ValueError(f"tx_z_cheap 只能是 true/false：{v!r}")
    if v and tx_z_mode(cfg) == "const":
        raise ValueError("tx_z_cheap 只有在 tx_z_mode 不是 const 時才能開（便宜特徵要用規則 1 的 z_tx）")
    return bool(v)


def tx_floor_next(hm, tx_rc) -> torch.Tensor:
    """規則 1 的整數部分：floor(hm[min(tx_row+1, H-1), tx_col])，(B,) float32。hm (B,1,H,W) 或 (B,H,W)，必須是輸入的原始陣列方向。
    ``Batch.tx_zfloor`` 存的就是它（每樣本純量，D4 不變）；z_tx = 它 + tx_z_const（和 ``tx_origin`` 同一個運算，逐位元相同）。"""
    hm = torch.as_tensor(hm)
    if hm.ndim == 4:
        hm = hm[:, 0]
    H = hm.shape[-2]
    tx = torch.as_tensor(tx_rc, device=hm.device).long().reshape(hm.shape[0], 2)
    ar = torch.arange(hm.shape[0], device=hm.device)
    return torch.floor(hm.float()[ar, (tx[:, 0] + 1).clamp(max=H - 1), tx[:, 1]])


@dataclass(frozen=True)
class RayGeom:
    """規則 2 的射線幾何（只有 tx_z_mode = floor_next3_reg 才有；預設與規則 1 沒有，核心裡 ``geom is None`` = 原本的算法）。
    r0f、c0f：(B,) 發射器在高度圖索引座標的位置（浮點像素）；b_r、b_c：接收點映射的斜率，接收點 = 1/3 + b·(像素索引)。"""
    r0f: torch.Tensor
    c0f: torch.Tensor
    b_r: float
    b_c: float

    def map_rx(self, pr, pc):
        """標籤像素索引（pr、pc，float 張量）-> 高度圖索引座標。"""
        return _RX_OFF + self.b_r * pr, _RX_OFF + self.b_c * pc


def tx_origin(hm, r0, c0, cfg, tx_h):
    """射線核心的發射端：回傳 (z_tx (B,) 絕對高度公尺, RayGeom 或 None)。

    hm (B,H,W) float32（輸入的原始陣列方向）；r0、c0 (B,) long（同一方向的發射器像素）。
      const：z_tx = hm[r0, c0] + tx_h，geom = None（和加入 tx_z_mode 之前逐位元相同）。
      floor_next3：z_tx = floor(hm[min(r0+1, H-1), c0]) + tx_z_const，geom = None（射線仍從整數像素 (r0, c0) 出發）。
        越界時 r0+1 夾到 H-1；資料裡 tx_row 的範圍是 [8, 247]（train、val 都量過），r0+1 <= 248，不會遇到。
      floor_next3_reg：同上的 z_tx，再加規則 2：發射器在 (A_r·r0 + A_r, A_c·c0)，A = (N-1)/N；接收點 = 1/3 + B·i，
        B = (N-2+1/3)/(N-1)（N = H 或 W；256 時 A = 255/256、B = (254+1/3)/255，和 tools/verify_txrule.py 的 A_REG、B_REG 相同）。
        256 m 的格網有 256 個頂點、間距 256/255 m，發射器放在以公尺計的 (col, row)，標籤格點是質心範圍的 linspace
        （推導與證據：開發筆記（未公開））。
    這個函式讀的只有 hm 與 tx，不碰標籤。規則依賴陣列方向：只能對未旋轉的輸入算。"""
    mode = tx_z_mode(cfg)
    ar = torch.arange(hm.shape[0], device=hm.device)
    if mode == "const":
        return hm[ar, r0, c0] + tx_h, None
    H, W = hm.shape[-2:]
    r1 = (r0 + 1).clamp(max=H - 1)
    z = torch.floor(hm[ar, r1, c0]) + float(_get(cfg, "tx_z_const", TX_Z_CONST))
    if mode == "floor_next3":
        return z, None
    a_r, a_c = (H - 1) / H, (W - 1) / W
    b_r = (H - 2 + 1.0 / 3.0) / max(H - 1, 1)
    b_c = (W - 2 + 1.0 / 3.0) / max(W - 1, 1)
    r0f = (a_r * r0.double() + a_r).float()
    c0f = (a_c * c0.double()).float()
    return z, RayGeom(r0f, c0f, float(b_r), float(b_c))


def rx_ground(hm4, pr, pc, H, W):
    """hm4 (B,1,H,W)；pr、pc (n,) 接收點的高度圖索引座標（浮點）-> (B,n) 該處的地面高（雙線性）。規則 2 的接收端地面。"""
    wm1, hm1 = max(W - 1, 1), max(H - 1, 1)
    g = torch.stack([pc / wm1 * 2 - 1, pr / hm1 * 2 - 1], dim=-1).reshape(1, -1, 1, 2).expand(hm4.shape[0], -1, -1, -1)
    return F.grid_sample(hm4, g, mode="bilinear", padding_mode="border", align_corners=True)[:, 0, :, 0]


# ---------------------------------------------------------------- 射線核心

def ray_grid(r0f, c0f, pr, pc, t, H, W):
    """射線取樣的共用幾何（射線特徵、可學的射線剖面編碼器 ``learned_feats.ray_profile``、可學衰減場的 head
    ``heads_ray.transmittance`` 都用同一個）：發射器 (r0f, c0f) 到每個目標點 (pr, pc) 的線段上，取 t 對應的 K 個點。

    r0f、c0f：(B,) float，發射器的像素座標；pr、pc：(n,) float，目標點的像素座標（可以不是整數）；t：(K,) 在 [0,1]。
    回傳 (dr, dc, D, grid)：dr、dc、D 是 (B,n)（像素；D = 水平距離），grid 是 (B,n,K,2)，
    可直接給 ``F.grid_sample(x(B,C,H,W), grid, mode='bilinear', padding_mode='border', align_corners=True)``
    （x = col、y = row 的正規化座標）。這個函式不被 no_grad 包住，所以對 t、pr、pc 可微（目前沒人需要）。
    """
    wm1, hm1 = max(W - 1, 1), max(H - 1, 1)
    dr = pr[None] - r0f[:, None]  # (B,n)
    dc = pc[None] - c0f[:, None]
    D = torch.sqrt(dr * dr + dc * dc)  # 像素
    R = r0f[:, None, None] + t * dr[..., None]  # (B,n,K)
    C = c0f[:, None, None] + t * dc[..., None]
    grid = torch.stack([C / wm1 * 2 - 1, R / hm1 * 2 - 1], dim=-1)  # (B,n,K,2) (x=col, y=row)
    return dr, dc, D, grid


def _ray_features(hm, r0, c0, z_tx, need, K, chunk, rx_h, px, scales, geom=None):
    """hm (B,H,W) float32。回傳 {名稱: (B,H*W)}，只算 need 裡要的（已正規化）。geom：規則 2 的 ``RayGeom``（None = 原本的算法）。"""
    B, H, W = hm.shape
    dev = hm.device
    hmf = hm.reshape(B, H * W)
    hm4 = hm.unsqueeze(1)
    r0f, c0f = r0.float(), c0.float()
    t = torch.linspace(0.0, 1.0, K, device=dev, dtype=torch.float32)  # (K,)
    idx = torch.arange(H * W, device=dev)
    pr_all = (idx // W).float()
    pc_all = (idx % W).float()
    if geom is not None:  # 規則 2：發射器與接收點都用高度圖索引座標的浮點位置
        r0f, c0f = geom.r0f, geom.c0f
        pr_all, pc_all = geom.map_rx(pr_all, pc_all)
    need_blocked = bool(need & {"blocked_frac", "blocked_len", "obst_count"})
    need_hor = "horizon_margin" in need
    out = {n: torch.empty(B, H * W, device=dev, dtype=torch.float32) for n in need}

    for s in range(0, H * W, chunk):
        e = min(s + chunk, H * W)
        _dr, _dc, D, grid = ray_grid(r0f, c0f, pr_all[s:e], pc_all[s:e], t, H, W)  # D: (B,n) 像素
        zr = (hmf[:, s:e] if geom is None else rx_ground(hm4, pr_all[s:e], pc_all[s:e], H, W)) + rx_h  # (B,n)
        ht = F.grid_sample(hm4, grid, mode="bilinear", padding_mode="border", align_corners=True)[:, 0]
        zt = z_tx[:, None]
        line = zt[..., None] + t * (zr - zt)[..., None]
        gap = line - ht  # 直線在地形上方的垂直距離
        d_tx = t * D[..., None]
        d_rx = D[..., None] - d_tx
        valid = (d_tx >= _END_EXCL - _EPS) & (d_rx >= _END_EXCL - _EPS)
        nvalid = valid.sum(-1)
        has = nvalid > 0
        cmin = torch.where(valid, gap, torch.full_like(gap, _BIG)).amin(-1)  # 空集合時為 _BIG
        if "los" in need:
            out["los"][:, s:e] = (cmin >= 0).float()
        if "clearance" in need:
            out["clearance"][:, s:e] = (cmin / scales["clearance"]).clamp(-1.0, 1.0)
        if need_blocked:
            blocked = (gap < 0) & valid
            nb = blocked.sum(-1).float()
            if "blocked_frac" in need:
                out["blocked_frac"][:, s:e] = nb / nvalid.clamp_min(1).float()
            if "blocked_len" in need:
                zdiff = zr - zt
                length = torch.sqrt((D * px) ** 2 + zdiff ** 2)  # 3D 射線長度
                out["blocked_len"][:, s:e] = nb * length / (K - 1) / scales["blocked_len"]
            if "obst_count" in need:
                prev = torch.cat([torch.zeros_like(blocked[..., :1]), blocked[..., :-1]], dim=-1)
                n_in = (blocked & ~prev).sum(-1).float()
                out["obst_count"][:, s:e] = (n_in / scales["obst"]).clamp(0.0, 1.0)
        if need_hor:
            ang = torch.atan2(ht - zt[..., None], d_tx * px)
            amax = torch.where(valid, ang, torch.full_like(ang, -4.0)).amax(-1)
            ang_rx = torch.atan2(zr - zt, D * px)
            margin = torch.where(has, ang_rx - amax, torch.full_like(ang_rx, _BIG))
            out["horizon_margin"][:, s:e] = (margin / scales["horizon"]).clamp(-1.0, 1.0)
    return out


# ---------------------------------------------------------------- 主函式

@torch.no_grad()
def compute_features(hm, tx_rc, names, cfg=None, z_floor=None) -> torch.Tensor:
    """hm: (B,1,H,W) 或 (B,H,W)，公尺；tx_rc: (B,2) (row, col)；names: 特徵名稱清單。
    回傳 float32 (B, feature_channels(names), H, W)，通道依 names 順序排列。
    z_floor：選用 (B,) float，``tx_floor_next`` 在原始方向算好的值；只有 cfg 的 tx_z_cheap 開啟時才用（便宜特徵的 z_tx = z_floor + tx_z_const）。
    輸入 hm 被旋轉過（D4）時一定要給；沒給就從這個 hm 現算（= 假設它是原始方向）。"""
    names = list(names)
    for n in names:
        _spec(n)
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
    chunk = _get(cfg, "chunk", CHUNK)
    chunk = int(chunk if chunk is not None else (CHUNK_CUDA if dev.type == "cuda" else CHUNK_CPU))
    sigma = float(_get(cfg, "gauss_sigma", GAUSS_SIGMA))
    sc = {
        "hm_rel": float(_get(cfg, "hm_rel_scale", HM_REL_SCALE)),
        "dxdy": float(_get(cfg, "dxdy_scale", DXDY_SCALE)),
        "dist2d": float(_get(cfg, "dist2d_scale", DIST2D_SCALE)),
        "clearance": float(_get(cfg, "clearance_scale", CLEARANCE_SCALE)),
        "horizon": float(_get(cfg, "horizon_scale", HORIZON_SCALE)),
        "blocked_len": float(_get(cfg, "blocked_len_scale", BLOCKED_LEN_SCALE)),
        "obst": float(_get(cfg, "obst_scale", OBST_SCALE)),
        "slope": float(_get(cfg, "slope_scale", SLOPE_SCALE)),
        "curv": float(_get(cfg, "curv_scale", CURV_SCALE)),
        "elev": float(_get(cfg, "elev_scale", ELEV_SCALE)),
    }
    if K < 2 or chunk < 1:
        raise ValueError("n_samples 需 >= 2，chunk 需 >= 1")

    ar = torch.arange(B, device=dev)
    hm_tx = hm[ar, r0, c0]  # (B,)
    z_tx = hm_tx + tx_h   # 便宜特徵（logdist3d、elev_angle、incidence_cos）預設用這個：它們在 D4 增強之後才算
    if tx_z_cheap(cfg) and any(n in CHEAP_Z_FEATURES for n in names):
        # tx_z_cheap：改用規則 1 的 z_tx（原始方向算好的純量 z_floor，D4 不變；不套規則 2 的次像素偏移）
        zf = tx_floor_next(hm, tx) if z_floor is None else torch.as_tensor(z_floor, device=dev).float().reshape(-1)
        if zf.shape != (B,):
            raise ValueError(f"z_floor 的形狀應為 ({B},)，拿到 {tuple(zf.shape)}")
        z_tx = zf + float(_get(cfg, "tx_z_const", TX_Z_CONST))
    z_ray, geom = tx_origin(hm, r0, c0, cfg, tx_h)   # 射線類特徵的發射端（const 時 z_ray 與 z_tx 同值、geom=None）
    rr = torch.arange(H, device=dev, dtype=torch.float32)[None, :, None]
    cc = torch.arange(W, device=dev, dtype=torch.float32)[None, None, :]
    dr = rr - r0.float()[:, None, None]  # (B,H,W)
    dc = cc - c0.float()[:, None, None]
    dr, dc = torch.broadcast_tensors(dr, dc)  # 都是 (B,H,W)
    dist2 = torch.sqrt(dr * dr + dc * dc) * px  # 水平距離，公尺

    need_ray = {n for n in names if FEATURES[n].kind == "ray"}
    ray = _ray_features(hm, r0, c0, z_ray, need_ray, K, chunk, rx_h, px, sc, geom) if need_ray else {}
    grads = None

    chans = []
    for n in names:
        if n == "hm_minmax":
            rng = _get(cfg, "hm_range", None)
            if rng is None:
                raise ValueError("hm_minmax 需要 cfg['hm_range'] = (lo, hi)（metadata.json 的 heightmap_range_m）")
            lo, hi = float(rng[0]), float(rng[1])
            chans.append(((hm - lo) / (hi - lo)).clamp(0.0, 1.0)[:, None])
        elif n == "tx_onehot":
            o = torch.zeros(B, 1, H, W, device=dev)
            o[ar, 0, r0, c0] = 1.0
            chans.append(o)
        elif n == "hm_rel":
            chans.append(((hm - hm_tx[:, None, None]) / sc["hm_rel"])[:, None])
        elif n == "tx_gauss":
            chans.append(torch.exp(-(dr * dr + dc * dc) / (2.0 * sigma * sigma))[:, None])
        elif n == "dxdy":
            chans.append(torch.stack([dr, dc], dim=1) / sc["dxdy"])
        elif n == "dist2d":
            chans.append((dist2 / sc["dist2d"])[:, None])
        elif n == "logdist3d":
            dz = z_tx[:, None, None] - (hm + rx_h)
            chans.append(torch.log10(torch.sqrt(dist2 ** 2 + dz ** 2).clamp_min(1.0))[:, None])
        elif n == "elev_angle":
            dz = (hm + rx_h) - z_tx[:, None, None]
            chans.append((torch.atan2(dz, dist2) / sc["elev"])[:, None])
        elif FEATURES[n].kind == "ray":
            chans.append(ray[n].reshape(B, 1, H, W))
        else:  # terrain
            if grads is None:
                grads = torch.gradient(hm, spacing=px, dim=(1, 2))  # (d/dr, d/dc)，邊界用單邊差分
            gr, gc = grads
            if n == "slope":
                chans.append((torch.sqrt(gr * gr + gc * gc) / sc["slope"])[:, None])
            elif n == "curv":
                if H >= 3 and W >= 3:  # 內部用 5 點差分；邊界一圈沿用內側值（避免 padding 造成的假曲率）
                    lap = (hm[:, :-2, 1:-1] + hm[:, 2:, 1:-1] + hm[:, 1:-1, :-2] + hm[:, 1:-1, 2:]
                           - 4 * hm[:, 1:-1, 1:-1]) / (px * px)
                    lap = F.pad(lap[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
                else:
                    lap = torch.zeros_like(hm)
                chans.append((lap / sc["curv"])[:, None])
            else:  # incidence_cos
                nz = torch.rsqrt(1.0 + gr * gr + gc * gc)
                vr, vc = -dr * px, -dc * px  # 地表點指向發射器
                vz = z_tx[:, None, None] - hm
                vn = torch.sqrt(vr * vr + vc * vc + vz * vz).clamp_min(1e-6)
                cos = (-gr * nz * vr - gc * nz * vc + nz * vz) / vn
                chans.append(cos.clamp(-1.0, 1.0)[:, None])
    return torch.cat(chans, dim=1).float() if chans else torch.empty(B, 0, H, W, device=dev)
