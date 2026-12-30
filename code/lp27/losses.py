"""Masked loss。全部在正規化空間、float32 計算。

- ``masked_mse``：和官方 ``train.py`` 的 masked loss 相同：``((pred-y)^2 * m).sum() / m.sum()``，
  一個 batch 內所有有效像素合併平均；沒有有效像素時回傳 0（仍接在計算圖上，可反傳）。
- ``pixel_weight``（可選，與 pred 同形或 (B,1,H,W) 可廣播）：加權平均 ``sum(w*m*e) / sum(w*m)``，
  所以權重全是常數時結果與沒有權重完全一樣（權重只改變像素之間的相對比重）。
- ``compute_loss``：每個頻段各自算、再依 ``cfg.loss.band_weights``（順序 [415, 58]）加權相加。
- 可疊加項（預設都是 0 = 關閉，關閉時完全不多算任何東西）：
  ``loss.l1_weight``（073：主 loss + w × masked L1）、``loss.grad_weight``（075：梯度 loss，``masked_grad_loss``，
  ``loss.grad_kind`` sobel／diff、``loss.grad_norm`` l1／l2、``loss.grad_bands`` 哪些頻段）。
  ``parts["loss415"]`` 等仍然只是主 loss（沒加權）；疊加項另記成 ``l1term415``、``grad415`` 等（同樣已 detach、沒加權）。
- 區域加權（``loss.region_boundary_weight`` / ``region_nlos_weight`` / ``region_bands``，預設 1.0 = 關閉）：
  ``region_pixel_weight`` 由 LOS 圖算出每個像素的權重，當作 ``pixel_weight`` 傳進 ``compute_loss``（所以是「加權平均」：
  ``sum(w·m·e) / sum(w·m)``，loss 的量級不會跟著權重放大）。LOS 圖與邊界寬度的來源見 ``region_pixel_weight`` 的說明。
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from .config import BANDS, Config
from .metrics import boundary_band
from .models.build import TargetNorm


def _reduce(err: torch.Tensor, mask: torch.Tensor, pixel_weight: Optional[torch.Tensor]) -> torch.Tensor:
    m = mask.to(err.dtype)
    if pixel_weight is not None:
        m = m * pixel_weight.to(err.dtype)
    num = (err * m).sum()
    denom = m.sum()
    # 全 batch 沒有有效像素：回傳 0，但仍接在計算圖上（num * 0）
    return torch.where(denom > 0, num / denom.clamp_min(1e-12), num * 0.0)


def masked_mse(pred, target, mask, pixel_weight=None):
    pred, target = pred.float(), target.float()
    return _reduce((pred - target) ** 2, mask, pixel_weight)


def masked_l1(pred, target, mask, pixel_weight=None):
    pred, target = pred.float(), target.float()
    return _reduce((pred - target).abs(), mask, pixel_weight)


def masked_huber(pred, target, mask, delta_db: float, scale_db: float, pixel_weight=None):
    """Huber（torch 的定義：|d|<=δ 時 0.5 d²，否則 δ(|d|-0.5δ)）。δ 以 dB 給定，
    內部除以 ``scale_db``（正規化空間每單位對應的 dB）換到正規化空間。"""
    pred, target = pred.float(), target.float()
    delta = float(delta_db) / float(scale_db)
    err = F.huber_loss(pred, target, delta=delta, reduction="none")
    return _reduce(err, mask, pixel_weight)


_SOBEL_X = (-1.0, 0.0, 1.0, -2.0, 0.0, 2.0, -1.0, 0.0, 1.0)


def masked_grad_loss(pred, target, mask, kind: str = "sobel", norm: str = "l1", pixel_weight=None):
    """梯度 loss（075）：對 pred 與 target 各自取空間梯度，在「該像素與它用到的鄰居全部有效」的位置上算差的 L1 或 L2。

    - ``sobel``：3x3 Sobel（核除以 8，等於每像素的梯度），不補邊，輸出 (H-2, W-2)；有效 = 3x3 鄰域全是有效像素。
    - ``diff``：前向差分（橫向與縱向各一組）；有效 = 相鄰兩個像素都有效。
    - 橫向、縱向的誤差合併後做一次加權平均（和 ``_reduce`` 一樣：總和 ÷ 有效總數；沒有有效位置時回傳 0 且仍接在圖上）。
    pred、target、mask 形狀相同 (B,C,H,W)，各通道獨立；H 或 W < 3 時回傳 0。
    """
    if kind not in ("sobel", "diff") or norm not in ("l1", "l2"):
        raise ValueError(f"grad kind/norm 不合法：{kind!r}/{norm!r}")
    pred, target = pred.float(), target.float()
    m = mask.to(pred.dtype)
    pw = None if pixel_weight is None else pixel_weight.to(pred.dtype).expand_as(pred)
    H, W = pred.shape[-2:]
    if H < 3 or W < 3:
        return pred.sum() * 0.0
    terms = []                                              # [(誤差, 有效, 權重或 None)]
    if kind == "sobel":
        C = pred.shape[1]
        kx = torch.tensor(_SOBEL_X, dtype=pred.dtype, device=pred.device).view(1, 1, 3, 3) / 8.0
        kx = kx.repeat(C, 1, 1, 1)
        ky = kx.transpose(-1, -2)
        valid = -F.max_pool2d(-m, 3, stride=1)              # 3x3 鄰域最小值：全部有效才是 1；輸出 (H-2, W-2)
        w = None if pw is None else pw[..., 1:-1, 1:-1]
        for k in (kx, ky):
            terms.append((F.conv2d(pred, k, groups=C) - F.conv2d(target, k, groups=C), valid, w))
    else:
        def sub(x, axis):                                    # x[..., 1:] - x[..., :-1]（axis = -1 橫向、-2 縱向）
            hi = x[..., 1:] if axis == -1 else x[..., 1:, :]
            lo = x[..., :-1] if axis == -1 else x[..., :-1, :]
            return hi, lo
        for axis in (-1, -2):
            (pa, pb), (ta, tb), (ma, mb) = sub(pred, axis), sub(target, axis), sub(m, axis)
            w = None
            if pw is not None:
                wa, wb = sub(pw, axis)
                w = wa * wb
            terms.append(((pa - pb) - (ta - tb), ma * mb, w))
    zero = pred.sum() * 0.0
    num, den = zero, zero
    for d, v, w in terms:
        e = d.abs() if norm == "l1" else d ** 2
        vv = v if w is None else v * w
        num = num + (e * vv).sum()
        den = den + vv.sum()
    return torch.where(den > 0, num / den.clamp_min(1e-12), num * 0.0)


def _band_keys(cfg: Config, n_ch: int):
    """每個通道的 (key, weight)。"""
    w = list(cfg.loss.band_weights)
    if n_ch == 2:
        return [(b, float(w[i])) for i, b in enumerate(BANDS)]
    if n_ch == 1 and len(cfg.bands) == 1 and not cfg.band_cond:
        b = cfg.bands[0]
        return [(b, float(w[BANDS.index(b)]))]
    if n_ch == 1:
        return [("cond", 1.0)]          # band_cond：一個 batch 項目只有一個頻段，權重 1
    raise ValueError(f"pred 的通道數必須是 1 或 2，拿到 {n_ch}")


def compute_loss(pred_norm, target_norm, mask, cfg: Config, pixel_weight=None,
                 scale_db: Optional[float] = None):
    """回傳 ``(loss, parts)``。

    ``parts`` 是 ``{"loss415": …, "loss58": …}``（沒加權的各頻段 loss，已 detach 的 0 維張量）；
    band_cond 時 pred 只有 1 通道，鍵為 ``"loss_cond"``。
    ``scale_db``：只有 huber 會用到（delta 換算）；沒給時由 ``TargetNorm.from_cfg(cfg)`` 推得。
    """
    if pred_norm.ndim != 4 or pred_norm.shape != target_norm.shape:
        raise ValueError(f"pred {tuple(pred_norm.shape)} 與 target {tuple(target_norm.shape)} 形狀必須相同，且為 (B,C,H,W)")
    n_ch = pred_norm.shape[1]
    keys = _band_keys(cfg, n_ch)
    name = cfg.loss.name
    if name == "masked_huber" and scale_db is None:
        scale_db = TargetNorm.from_cfg(cfg).scale_db

    l1_w, grad_w = float(cfg.loss.l1_weight), float(cfg.loss.grad_weight)
    pw = pixel_weight
    total = None
    parts = {}
    for c, (key, weight) in enumerate(keys):
        sl = slice(c, c + 1)
        m_c = mask[:, sl] if mask.shape[1] == n_ch else mask
        w_c = None
        if pw is not None:
            w_c = pw[:, sl] if (pw.shape[1] == n_ch and n_ch > 1) else pw
        if name == "masked_mse":
            lc = masked_mse(pred_norm[:, sl], target_norm[:, sl], m_c, w_c)
        elif name == "masked_l1":
            lc = masked_l1(pred_norm[:, sl], target_norm[:, sl], m_c, w_c)
        elif name == "masked_huber":
            lc = masked_huber(pred_norm[:, sl], target_norm[:, sl], m_c, cfg.loss.huber_delta_db, scale_db, w_c)
        else:
            raise ValueError(f"未知的 loss：{name!r}")
        tag = key if key != "cond" else "_cond"
        parts[f"loss{tag}"] = lc.detach()
        lc_all = lc
        if l1_w > 0:                                          # 073：主 loss 之外再加 L1
            l1 = masked_l1(pred_norm[:, sl], target_norm[:, sl], m_c, w_c)
            parts[f"l1term{tag}"] = l1.detach()
            lc_all = lc_all + l1_w * l1
        if grad_w > 0 and (key == "cond" or key in cfg.loss.grad_bands):       # 075：梯度 loss
            gl = masked_grad_loss(pred_norm[:, sl], target_norm[:, sl], m_c, cfg.loss.grad_kind, cfg.loss.grad_norm, w_c)
            parts[f"grad{tag}"] = gl.detach()
            lc_all = lc_all + grad_w * gl
        total = weight * lc_all if total is None else total + weight * lc_all
    return total, parts


def region_active(cfg: Config) -> bool:
    """區域加權有沒有開：兩個權重任一個不是 1.0。關閉時引擎不多算任何東西（不要 los、不建權重圖）。"""
    return float(cfg.loss.region_boundary_weight) != 1.0 or float(cfg.loss.region_nlos_weight) != 1.0


def region_pixel_weight(cfg: Config, los: torch.Tensor, bw: int, band_cond: bool = False) -> Optional[torch.Tensor]:
    """區域加權的像素權重圖，餵給 ``compute_loss(pixel_weight=...)``；沒開（``region_active`` 為 False）回傳 None。

    ``los``：(B,1,H,W) bool，**和 target 在同一個 D4 變換之後**的座標（引擎傳 ``TrainInputs.los``）。
    ``bw``：邊界帶寬度（目前解析度的像素數），必須和評估分組同一個算式（``engine.boundary_width_px``）。
    區域（和 ``engine.eval_loop`` 的 pixel_groups 一模一樣）：
      boundary = ``metrics.boundary_band(los, bw)``（LOS 邊界帶，兩側都算）、nlos = ``~los``。
    每個像素的權重 = (region_boundary_weight 若 boundary 否則 1) × (region_nlos_weight 若 nlos 否則 1)；
    邊界帶內的非 LOS 像素兩者相乘。只有 ``region_bands`` 內的頻段有權重，其餘頻段是 1.0。
    輸出形狀：一般 (B,n_bands,H,W)（通道順序 = ``cfg.bands``）；band_cond 時 (2B,1,H,W)（前 B 個是 415、後 B 個是 58，
    和 ``prepare_train`` 疊 batch 的順序相同）。
    """
    if not region_active(cfg):
        return None
    wb, wn = float(cfg.loss.region_boundary_weight), float(cfg.loss.region_nlos_weight)
    w = torch.ones(los.shape, dtype=torch.float32, device=los.device)
    if wb != 1.0:
        w = torch.where(boundary_band(los, bw), w * wb, w)
    if wn != 1.0:
        w = torch.where(~los, w * wn, w)
    one = torch.ones_like(w)
    rb = cfg.loss.region_bands
    if band_cond:                                           # 一個 batch 項目一個頻段：[415 的 B 個; 58 的 B 個]
        return torch.cat([w if "415" in rb else one, w if "58" in rb else one], 0)
    return torch.cat([w if b in rb else one for b in cfg.bands], 1)
