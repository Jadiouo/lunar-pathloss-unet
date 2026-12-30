"""可學的射線模組（``learned_feats.ray_profile``、``heads_ray.transmittance``）共用的小工具：粗網格、分塊、梯度檢查點。

為什麼要這些：256×256 的圖有 65,536 個像素，每個像素一條 K 點的射線，批次 16 時中間張量
（B × 像素 × K × 通道）動輒數 GB。做法是

1. **粗網格（stride）**：只在 ``coarse_axis(n, stride)`` 這組座標上算（stride 2 時約 129×129 個點，不是 128×128），
   算完用雙線性（align_corners=True）放大回 n×n。座標用 ``linspace(0, n-1, m)``，兩端剛好落在圖的邊上，
   所以整個格點集合對 D4 變換封閉（翻轉、轉 90 度後仍是同一組格點），粗網格這一步不破壞 D4 等變；
   stride = 1 時直接用整數像素中心，不做內插（與沒有粗網格完全相同）。
2. **對像素分塊**（``chunk`` 個目標點一塊）：每塊的中間張量只有 B × chunk × K × 通道。
3. **梯度檢查點**：分塊本身不減少 autograd 為反向傳播存下的東西（每一塊的啟動值都要留著），所以要訓練時
   每一塊包 ``torch.utils.checkpoint``：前向丟掉中間值、反向再算一次；留下來的只有每塊的輸出（通道數很少）。
   代價是前向多算一次（約 +30% 時間），梯度與不分塊逐位相同（同樣的運算、同樣的順序）。
"""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def coarse_axis(n: int, stride: int, device=None) -> torch.Tensor:
    """一個軸上的粗網格座標（像素中心座標）：stride=1 → 0..n-1；否則 linspace(0, n-1, ceil((n-1)/stride)+1)。"""
    if stride < 1:
        raise ValueError("stride 要 >= 1")
    if stride == 1 or n <= 2:
        return torch.arange(n, device=device, dtype=torch.float32)
    m = -(-(n - 1) // stride) + 1
    return torch.linspace(0.0, float(n - 1), m, device=device, dtype=torch.float32)


def coarse_points(H: int, W: int, stride: int, device=None):
    """粗網格的所有點（列優先）：回傳 (pr (Nc,), pc (Nc,), (Hc, Wc))。"""
    ar, ac = coarse_axis(H, stride, device), coarse_axis(W, stride, device)
    pr = ar[:, None].expand(len(ar), len(ac)).reshape(-1)
    pc = ac[None, :].expand(len(ar), len(ac)).reshape(-1)
    return pr, pc, (len(ar), len(ac))


def run_chunked(fn: Callable, pr: torch.Tensor, pc: torch.Tensor, chunk: int, use_ckpt: bool) -> torch.Tensor:
    """對目標點分塊算 ``fn(pr_chunk, pc_chunk) -> (B, C, n)``，沿最後一維接起來 -> (B, C, N)。
    use_ckpt 且正在記錄梯度時，每一塊用 checkpoint 包起來（不存中間值）。"""
    N = pr.numel()
    outs = []
    for s in range(0, N, max(int(chunk), 1)):
        e = min(s + int(chunk), N)
        if use_ckpt and torch.is_grad_enabled():
            outs.append(checkpoint(fn, pr[s:e], pc[s:e], use_reentrant=False))
        else:
            outs.append(fn(pr[s:e], pc[s:e]))
    return outs[0] if len(outs) == 1 else torch.cat(outs, dim=-1)


def upsample_to(x: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """(B,C,Hc,Wc) -> (B,C,H,W)，雙線性、align_corners=True（兩端對齊，與 coarse_axis 的座標一致）。大小相同就原樣回傳。"""
    if tuple(x.shape[-2:]) == (H, W):
        return x
    return F.interpolate(x, size=(H, W), mode="bilinear", align_corners=True)
