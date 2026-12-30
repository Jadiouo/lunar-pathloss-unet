"""031 極座標骨幹 ``polar_unet``，與 066 頻段串接 ``cascade``（模型包裝；``build_model`` 依 ``model.name`` 建立）。

PolarUNet
    輸入 (B, C, H, W) 的特徵圖與發射器位置 tx_rc (B, 2)（引擎看到 ``needs_tx = True`` 就把 tx_rc 傳進來）。
    1. 以發射器為原點重採樣到極座標格 (B, C, n_r, n_theta)：列 = 半徑，行 = 角度。
       半徑 rho_i = rho_max × i/(n_r-1)（線性）或 (1+rho_max)^(i/(n_r-1)) - 1（``log=True``，log1p 間距，rho_0 = 0 就是發射器本身）；
       角度 theta_j = 2π j/n_theta，格點在 (row, col) = (r0 + rho sin(theta), c0 + rho cos(theta))。
       rho_max = sqrt((H-1)² + (W-1)²)：固定值，涵蓋任何發射器位置下最遠的角落（所以半徑格對應的實際距離
       與發射器位置無關，距離相關的物理在各個樣本間是一致的）。
    2. 落在圖外的格子（超出像素面積範圍 0.5 像素以上）填 0，另加一個「是否在圖內」的 0/1 通道（輸入共 C+1 通道）；
       圖邊緣外 0.5 像素內的取最近邊緣像素的值。
    3. 在極座標格上跑同一個 UNet（角度方向循環填補、半徑方向補 0）。
    4. 把輸出重採樣回直角座標（雙線性；角度方向用循環的包裝，所以 theta 的接縫沒有斷口）。
    ``fuse=True``：再加上一個很小的直角座標卷積分支（2 層 3x3，最後一層零初始化），補回重採樣損失的細節。
    注意事項：發射器附近（半徑 < 1~2 像素）的像素極座標格在半徑方向被過度取樣，但角度方向 n_theta 格繞一圈，
    離中心近的像素之間的資訊在極座標格上是模糊的；遠處（rho > 2π·rho/n_theta 的像素）角度方向取樣較疏。

CascadeUNet
    兩個 UNet：第一個照一般方式預測 415 MHz（正規化空間）；第二個的輸入 = 原本的特徵 + 第一個的 415 預測
    （``detach=True`` 時不讓第二個的 loss 回傳到第一個），輸出 5.8 GHz。輸出 (B, 2, H, W) = [415, 58]，
    兩個頻段的 loss 都照一般方式（所以第一個骨幹由 415 的 loss 直接訓練）。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .unet import UNet

_INSIDE_TOL = 0.5       # 圖的範圍 = 像素中心座標 [-0.5, N-0.5]（整個像素面積）；圖內但在邊緣外 0.5 以內的採樣點取最近邊緣像素的值


def polar_radii(n_r: int, rho_max: float, log: bool, device=None) -> torch.Tensor:
    i = torch.arange(n_r, device=device, dtype=torch.float32) / max(n_r - 1, 1)
    if log:
        return torch.expm1(i * math.log1p(rho_max))
    return i * rho_max


def radius_to_index(rho: torch.Tensor, n_r: int, rho_max: float, log: bool) -> torch.Tensor:
    """rho（像素）-> 極座標格的半徑索引（浮點，0..n_r-1）。"""
    if log:
        return torch.log1p(rho) / math.log1p(rho_max) * (n_r - 1)
    return rho / rho_max * (n_r - 1)


def polar_sample_grid(tx_rc: torch.Tensor, H: int, W: int, n_r: int, n_theta: int, log: bool):
    """直角 -> 極：回傳 (grid (B,n_r,n_theta,2)，供 ``grid_sample(align_corners=True)``，inside (B,1,n_r,n_theta) 0/1)。"""
    dev = tx_rc.device
    rho_max = math.hypot(H - 1, W - 1)
    rho = polar_radii(n_r, rho_max, log, dev)                                    # (n_r,)
    th = torch.arange(n_theta, device=dev, dtype=torch.float32) * (2.0 * math.pi / n_theta)
    r0 = tx_rc[:, 0].float()[:, None, None]
    c0 = tx_rc[:, 1].float()[:, None, None]
    row = r0 + rho[None, :, None] * torch.sin(th)[None, None, :]                # (B,n_r,n_theta)
    col = c0 + rho[None, :, None] * torch.cos(th)[None, None, :]
    inside = ((row >= -_INSIDE_TOL) & (row <= H - 1 + _INSIDE_TOL)
              & (col >= -_INSIDE_TOL) & (col <= W - 1 + _INSIDE_TOL)).float()[:, None]      # 解析式，不靠取樣值
    grid = torch.stack([col / max(W - 1, 1) * 2 - 1, row / max(H - 1, 1) * 2 - 1], dim=-1)
    return grid, inside


def cartesian_sample_grid(tx_rc: torch.Tensor, H: int, W: int, n_r: int, n_theta: int, log: bool) -> torch.Tensor:
    """極 -> 直角：每個像素在「角度方向已各補一欄循環包裝的」極座標格（寬 n_theta+2）上的位置 (B,H,W,2)。"""
    dev = tx_rc.device
    rho_max = math.hypot(H - 1, W - 1)
    rr = torch.arange(H, device=dev, dtype=torch.float32)[None, :, None]
    cc = torch.arange(W, device=dev, dtype=torch.float32)[None, None, :]
    dr = rr - tx_rc[:, 0].float()[:, None, None]
    dc = cc - tx_rc[:, 1].float()[:, None, None]
    rho = torch.sqrt(dr * dr + dc * dc)
    theta = torch.atan2(dr, dc) % (2.0 * math.pi)                                # [0, 2π)
    i_f = radius_to_index(rho, n_r, rho_max, log).clamp(0.0, n_r - 1)
    j_f = (theta / (2.0 * math.pi) * n_theta).clamp(0.0, n_theta - 1e-4) + 1.0   # 補了一欄之後的索引，1..n_theta
    return torch.stack([j_f / (n_theta + 1) * 2 - 1, i_f / max(n_r - 1, 1) * 2 - 1], dim=-1)


def to_polar(x: torch.Tensor, tx_rc: torch.Tensor, n_r: int, n_theta: int, log: bool):
    """(B,C,H,W) -> ((B,C,n_r,n_theta) 圖外填 0, inside (B,1,n_r,n_theta))。"""
    B, C, H, W = x.shape
    grid, inside = polar_sample_grid(tx_rc, H, W, n_r, n_theta, log)
    xp = F.grid_sample(x.float(), grid, mode="bilinear", padding_mode="border", align_corners=True)
    return xp * inside, inside                      # 圖外（inside = 0）的格子填 0


def from_polar(y: torch.Tensor, tx_rc: torch.Tensor, H: int, W: int, log: bool,
               inside: torch.Tensor | None = None) -> torch.Tensor:
    """(B,C,n_r,n_theta) -> (B,C,H,W)（雙線性；角度方向循環）。

    inside（(B,1,n_r,n_theta) 0/1，``to_polar`` 的第二個回傳值）有給時，只用圖內的格子做內插
    （權重 = 圖內格子的雙線性權重，歸一化）：圖邊緣的像素不會被圖外格子的輸出（沒有意義的值）汙染。"""
    B, C, n_r, n_theta = y.shape
    y = y.float()
    grid = cartesian_sample_grid(tx_rc, H, W, n_r, n_theta, log)
    wrap = lambda a: torch.cat([a[..., -1:], a, a[..., :1]], dim=-1)
    if inside is None:
        return F.grid_sample(wrap(y), grid, mode="bilinear", padding_mode="border", align_corners=True)
    m = inside.float()
    num = F.grid_sample(wrap(y * m), grid, mode="bilinear", padding_mode="border", align_corners=True)
    den = F.grid_sample(wrap(m), grid, mode="bilinear", padding_mode="border", align_corners=True)
    return num / den.clamp_min(1e-3)


class PolarUNet(nn.Module):
    needs_tx = True

    def __init__(self, in_channels: int, out_channels: int, n_r: int = 192, n_theta: int = 384, log: bool = False,
                 fuse: bool = False, **unet_kwargs):
        super().__init__()
        self.n_r, self.n_theta, self.log, self.fuse_on = int(n_r), int(n_theta), bool(log), bool(fuse)
        self.in_channels, self.out_channels = in_channels, out_channels
        self.unet = UNet(in_channels + 1, out_channels, circ_w=True, **unet_kwargs)
        if self.n_r % self.unet.divisor or self.n_theta % self.unet.divisor:
            raise ValueError(f"polar_n_r={self.n_r}、polar_n_theta={self.n_theta} 要能被 {self.unet.divisor} 整除")
        if fuse:
            self.fuse = nn.Sequential(nn.Conv2d(in_channels, 16, 3, padding=1), nn.ReLU(inplace=True),
                                      nn.Conv2d(16, out_channels, 3, padding=1))
            nn.init.zeros_(self.fuse[2].weight)
            nn.init.zeros_(self.fuse[2].bias)
        else:
            self.fuse = None

    def forward(self, x: torch.Tensor, tx_rc: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        tx = tx_rc.to(x.device).long().reshape(B, 2)
        xp, inside = to_polar(x, tx, self.n_r, self.n_theta, self.log)
        yp = self.unet(torch.cat([xp, inside], dim=1))
        out = from_polar(yp, tx, H, W, self.log, inside)
        if self.fuse is not None:
            out = out + self.fuse(x).to(out.dtype)
        return out


class CascadeUNet(nn.Module):
    def __init__(self, in_channels: int, widths, detach: bool = True, **unet_kwargs):
        super().__init__()
        self.detach = bool(detach)
        self.net415 = UNet(in_channels, 1, widths=widths, **unet_kwargs)
        self.net58 = UNet(in_channels + 1, 1, widths=widths, **unet_kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y1 = self.net415(x)
        z = y1.detach() if self.detach else y1
        y2 = self.net58(torch.cat([x, z.to(x.dtype)], dim=1))
        return torch.cat([y1, y2], dim=1)
