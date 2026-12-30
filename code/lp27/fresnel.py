"""菲涅耳—基爾霍夫繞射參數 ν（特徵 ``fresnel_nu``）：每個接收像素、每個頻段一個純幾何量，給模型陰影邊界的資訊。

    fresnel_nu_raw(hm, r0, c0, z_tx, K, chunk, rx_h, px) -> float32 (B, H*W)   ν_max / sqrt(λ)^-1 的「頻率無關部分」
    fresnel_nu(hm, tx_rc, cfg=None)                       -> float32 (B, 2, H, W)  [415 MHz, 5.775 GHz]，已縮放與截斷

只算 ν 這個幾何量；**不算**繞射損失 J(ν) 或任何 dB 值，也不回傳任何「像 pathloss 的圖」（只作研究，提交的模型沒有用到這個特徵）。

定義（標準刀鋒繞射幾何，沿用 features.py 的射線核心的同一組取樣）
    對發射器 tx 到接收像素 p 的線段上每個取樣點 i（features.ray_grid：等距 K 點、雙線性內插取地形高）：
        h_i  = 地形高 - 視線高   （地形在視線之上為正；視線高 = 發射端 z_tx 到接收端 z_rx 的直線，
                                   z_tx = 地面 + tx_height、z_rx = 各像素地面 + rx_height；h_i = -gap_i，gap 即 clearance 用的間隙）
        d1_i = 該點到 tx 的水平距離（公尺）、d2_i = 到 rx 的水平距離（公尺）、d1 + d2 = D·pixel_size
        ν_i  = h_i · sqrt( 2 (d1 + d2) / (λ d1 d2) ),   λ = c / f
    像素的特徵 = max_i ν_i（主要障礙物）。「有效取樣點」與 features.los 相同：離兩端各 >= 1 像素的點才算；
    沒有有效取樣點的像素（離發射器 < 2 像素，含發射器本身）沒有障礙物，值取下截斷（= 最「通」）。

和既有射線核心的關係
    * 同一組 n_samples、tx_height、rx_height、pixel_size、同一個有效集合，所以 ν_max > 0 <=> 被擋 <=> features.los == 0
      （h_i > 0 <=> gap_i < 0；乘上的因子恆正，不改符號）。tests/test_fresnel.py 用它驗證兩者逐像素一致。
    * 因子 1/sqrt(λ) 與取樣點無關，所以 argmax_i 對兩個頻段是同一個點：先算一次 max_i h_i·sqrt(2(d1+d2)/(d1 d2))，
      再各除以 sqrt(λ)。兩個頻段的通道不另花一次射線核心的錢；它們在截斷前只差常數倍 sqrt(5.775e9/415e6) = 3.73。

頻率：metadata.json 的 ``bands_hz``（415e6、5775e6）。注意 5.8 GHz 的檔名其實是 5.775 GHz。

縮放與截斷：ν / NU_SCALE（預設 2.0）後截到 [-NU_CLIP, NU_CLIP] = [-2, 2]（cfg 鍵 ``fresnel_nu_scale``）。
    理由見 開發筆記（未公開）：ν >= -0.78 是繞射損失開始變大的地方，ν = 0 是剛好貼視線，ν = 1–5 是
    損失 ~ 14–25 dB 的深陰影；ν / 2 讓這段 [-0.78, 4] 落在 [-0.4, 2]，LOS 區的 ν 向負側延伸到 -4（-2）。

D4：純量場（發射器與接收像素、取樣點都隨輸入旋轉翻轉，ν 的值不變）。
CPU/GPU 皆可（純 torch；成本約等於 features.clearance 的射線核心）。
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from . import features as _bf

C_LIGHT = 299_792_458.0                  # 公尺 / 秒
FRESNEL_FREQS_HZ = (415e6, 5775e6)       # metadata.json bands_hz：[415, 58]
NU_SCALE = 2.0                           # 特徵值 = ν / NU_SCALE 後截斷
NU_CLIP = 2.0                            # 截到 [-NU_CLIP, NU_CLIP]（即 ν 在 [-4, 4]）
_BIG = 1.0e4


def fresnel_wavelengths(freqs_hz=FRESNEL_FREQS_HZ):
    return tuple(C_LIGHT / f for f in freqs_hz)


@torch.no_grad()
def fresnel_nu_raw(hm, r0, c0, z_tx, K, chunk, rx_h, px, geom=None) -> torch.Tensor:
    """hm (B,H,W) 公尺；r0、c0 (B,) 發射器像素；z_tx (B,) 發射端高（公尺）。
    回傳 (B, H*W) float32：m = max_i h_i · sqrt(2 (d1+d2) / (d1 d2))，單位 sqrt(1/公尺)·公尺；ν = m / sqrt(λ)。
    沒有有效取樣點的像素回傳 -_BIG。geom：規則 2 的 ``features.RayGeom``（None = 原本的算法）。"""
    B, H, W = hm.shape
    dev = hm.device
    hmf = hm.reshape(B, H * W)
    hm4 = hm.unsqueeze(1)
    r0f, c0f = r0.float(), c0.float()
    t = torch.linspace(0.0, 1.0, K, device=dev, dtype=torch.float32)
    idx = torch.arange(H * W, device=dev)
    pr_all = (idx // W).float()
    pc_all = (idx % W).float()
    if geom is not None:
        r0f, c0f = geom.r0f, geom.c0f
        pr_all, pc_all = geom.map_rx(pr_all, pc_all)
    out = torch.empty(B, H * W, device=dev, dtype=torch.float32)
    for s in range(0, H * W, chunk):
        e = min(s + chunk, H * W)
        _dr, _dc, D, grid = _bf.ray_grid(r0f, c0f, pr_all[s:e], pc_all[s:e], t, H, W)   # 與射線核心同一組取樣
        zr = (hmf[:, s:e] if geom is None else _bf.rx_ground(hm4, pr_all[s:e], pc_all[s:e], H, W)) + rx_h
        ht = F.grid_sample(hm4, grid, mode="bilinear", padding_mode="border", align_corners=True)[:, 0]
        zt = z_tx[:, None]
        line = zt[..., None] + t * (zr - zt)[..., None]
        h = ht - line                                          # 地形在視線之上為正（= -gap）
        d1 = t * D[..., None]                                  # 像素
        d2 = D[..., None] - d1
        valid = (d1 >= _bf._END_EXCL - _bf._EPS) & (d2 >= _bf._END_EXCL - _bf._EPS)
        d1m = (d1 * px).clamp_min(1e-6)                        # 公尺；無效點只為了避免除以 0
        d2m = (d2 * px).clamp_min(1e-6)
        fac = torch.sqrt(2.0 * (d1m + d2m) / (d1m * d2m))
        m = torch.where(valid, h * fac, torch.full_like(h, -_BIG)).amax(-1)
        out[:, s:e] = m
    return out


@torch.no_grad()
def fresnel_nu(hm, tx_rc, cfg=None) -> torch.Tensor:
    """hm: (B,1,H,W) 或 (B,H,W)，公尺；tx_rc: (B,2)。回傳 float32 (B, 2, H, W)：[415 MHz, 5.775 GHz] 的 ν_max / NU_SCALE，截到 [-2, 2]。
    cfg 的鍵：tx_height、rx_height、pixel_size、n_samples、chunk、fresnel_nu_scale（與 features.py 相同的預設）。"""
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
    g = _bf._get
    tx_h = float(g(cfg, "tx_height", _bf.TX_HEIGHT))
    rx_h = float(g(cfg, "rx_height", _bf.RX_HEIGHT))
    px = float(g(cfg, "pixel_size", _bf.PIXEL_SIZE))
    K = int(g(cfg, "n_samples", _bf.N_SAMPLES))
    chunk = g(cfg, "chunk", None)
    chunk = int(chunk if chunk is not None else (_bf.CHUNK_CUDA if dev.type == "cuda" else _bf.CHUNK_CPU))
    scale = float(g(cfg, "fresnel_nu_scale", NU_SCALE))
    if K < 2 or chunk < 1:
        raise ValueError("n_samples 需 >= 2，chunk 需 >= 1")
    if scale <= 0:
        raise ValueError("fresnel_nu_scale 需 > 0")
    z_tx, geom = _bf.tx_origin(hm, r0, c0, cfg, tx_h)          # const：hm[tx] + tx_h（與加入 tx_z_mode 之前相同）
    m = fresnel_nu_raw(hm, r0, c0, z_tx, K, chunk, rx_h, px, geom)                            # (B,H*W)
    inv_sqrt_lam = torch.tensor([1.0 / math.sqrt(l) for l in fresnel_wavelengths()], device=dev)   # (2,)
    nu = m[:, None, :] * inv_sqrt_lam[None, :, None]                                          # (B,2,H*W)
    out = (nu / scale).clamp(-NU_CLIP, NU_CLIP)
    return out.reshape(B, 2, H, W).float()
