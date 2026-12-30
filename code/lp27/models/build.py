"""模型建構、參數量、目標正規化工具。

``build_model(cfg, in_channels)``：``in_channels`` 是模型實際吃進去的通道數，由呼叫者傳入
（特徵通道總數；若 ``band_cond`` 為真，還要再加 1 個 0/1 的頻段通道，可用
``model_in_channels(cfg, n_feature_channels)`` 算）。
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn

from ..config import BANDS, Config
from .polar import CascadeUNet, PolarUNet
from .radiownet import RadioWNetModel
from .unet import UNet


# --------------------------------------------------------------------------- #
# 通道數
# --------------------------------------------------------------------------- #
def uses_band_cond(cfg: Config) -> bool:
    return bool(cfg.band_cond) and len(cfg.bands) == 2


def n_out_channels(cfg: Config) -> int:
    """bands 兩個且 band_cond=false → 2；其餘 → 1。"""
    return 2 if (len(cfg.bands) == 2 and not cfg.band_cond) else 1


def model_in_channels(cfg: Config, n_feature_channels: int) -> int:
    """特徵通道數 + （band_cond 時）1 個頻段旗標通道。"""
    return int(n_feature_channels) + (1 if uses_band_cond(cfg) else 0)


def count_params(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only))


# --------------------------------------------------------------------------- #
# 目標正規化
# --------------------------------------------------------------------------- #
class TargetNorm:
    """dB <-> 正規化空間。

    - ``official``：``(db - lo) / (hi - lo)``，``lo, hi`` 來自 metadata 的 ``pathloss_range_db``；
      encode 與官方資料載入相同，會截到 [0, 1]（``clip=False`` 可關）。
    - ``zscore``：``(db - mu) / sigma``，不截斷。
    decode 一律不截斷（官方評分也不截斷預測值）。torch 張量與 numpy 陣列都可以。
    """

    def __init__(self, kind: str = "official", lo: Optional[float] = None, hi: Optional[float] = None,
                 mu: Optional[float] = None, sigma: Optional[float] = None, clip: Optional[bool] = None):
        if kind == "official":
            if lo is None or hi is None or not hi > lo:
                raise ValueError(f"official 需要 lo < hi：lo={lo}, hi={hi}")
            self.lo, self.hi = float(lo), float(hi)
            self.offset, self.scale_db = self.lo, self.hi - self.lo
            self.clip = True if clip is None else bool(clip)
        elif kind == "zscore":
            if mu is None or sigma is None or not sigma > 0:
                raise ValueError(f"zscore 需要 mu 與 sigma > 0：mu={mu}, sigma={sigma}")
            self.mu, self.sigma = float(mu), float(sigma)
            self.offset, self.scale_db = self.mu, self.sigma
            self.clip = False if clip is None else bool(clip)
        else:
            raise ValueError(f"未知的 kind：{kind!r}")
        self.kind = kind

    @classmethod
    def official(cls, lo: float, hi: float, clip: Optional[bool] = None) -> "TargetNorm":
        return cls("official", lo=lo, hi=hi, clip=clip)

    @classmethod
    def zscore(cls, mu: float, sigma: float) -> "TargetNorm":
        return cls("zscore", mu=mu, sigma=sigma)

    @classmethod
    def from_cfg(cls, cfg: Config, metadata: Optional[dict] = None) -> "TargetNorm":
        """``cfg.target_norm`` 為 "official" 時，範圍取 ``metadata["pathloss_range_db"]``，
        沒給 metadata 就用 ``cfg.data.pathloss_range_db``。"""
        tn = cfg.target_norm
        if isinstance(tn, dict):
            return cls.zscore(tn["mu"], tn["sigma"])
        rng = (metadata or {}).get("pathloss_range_db") or cfg.data.pathloss_range_db
        if rng is None:
            raise ValueError("target_norm=official 需要 metadata['pathloss_range_db'] 或 cfg.data.pathloss_range_db")
        return cls.official(rng[0], rng[1])

    def encode(self, db):
        if isinstance(db, torch.Tensor):
            out = (db - self.offset) / self.scale_db
            return out.clamp(0.0, 1.0) if self.clip else out
        out = (np.asarray(db) - self.offset) / self.scale_db
        return np.clip(out, 0.0, 1.0) if self.clip else out

    def decode(self, norm):
        return norm * self.scale_db + self.offset

    def to_norm(self, db):
        """dB -> 正規化空間，**不截斷**（head 的輸出用；``encode`` 是給目標用的，official 會截到 [0, 1]）。"""
        return (db - self.offset) / self.scale_db

    def to_dict(self) -> dict:
        if self.kind == "official":
            return {"kind": "official", "lo": self.lo, "hi": self.hi}
        return {"kind": "zscore", "mu": self.mu, "sigma": self.sigma}

    def __repr__(self) -> str:
        return f"TargetNorm({self.to_dict()})"


# --------------------------------------------------------------------------- #
# 殘差先驗
# --------------------------------------------------------------------------- #
class ResidualPriorModel(nn.Module):
    """``out = prior(x) + net(x)``，prior = 指定輸入通道的線性組合（正規化後的目標空間）。"""

    def __init__(self, net: nn.Module, channels: list[int], coefs: torch.Tensor, bias: torch.Tensor):
        super().__init__()
        self.net = net
        self.register_buffer("channels", torch.as_tensor(channels, dtype=torch.long))
        self.register_buffer("coefs", coefs.float())      # (n_out, k)
        self.register_buffer("bias", bias.float())        # (n_out,)

    def prior(self, x: torch.Tensor) -> torch.Tensor:
        sel = x.index_select(1, self.channels)             # (B, k, H, W)
        return torch.einsum("bkhw,ok->bohw", sel.float(), self.coefs) + self.bias.view(1, -1, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.net(x)
        return y + self.prior(x).to(y.dtype)


def _make_prior(cfg: Config, net: nn.Module, in_channels: int, n_out: int,
                channel_index: Optional[dict]) -> nn.Module:
    rp = cfg.residual_prior
    chans = []
    for c in rp.channels:
        if isinstance(c, str):
            if c.lstrip("-").isdigit():
                c = int(c)
            elif channel_index is not None and c in channel_index:
                c = int(channel_index[c])
            else:
                raise ValueError(f"residual_prior.channels 的 {c!r} 是特徵名，但 build_model 沒有 channel_index 可查")
        if not 0 <= int(c) < in_channels:
            raise ValueError(f"residual_prior 的通道 {c} 超出 in_channels={in_channels}")
        chans.append(int(c))
    k = len(chans)
    coefs = torch.as_tensor(rp.coefs if len(rp.coefs) else [1.0] * k, dtype=torch.float32)
    if coefs.ndim == 1:
        coefs = coefs.unsqueeze(0).expand(n_out, -1)
    if coefs.shape != (n_out, k):
        raise ValueError(f"residual_prior.coefs 的形狀要是 ({k},) 或 ({n_out},{k})，拿到 {tuple(coefs.shape)}")
    bias = torch.as_tensor(rp.bias, dtype=torch.float32)
    if bias.numel() == 1:
        bias = bias.expand(n_out)
    if bias.numel() != n_out:
        raise ValueError(f"residual_prior.bias 的長度要是 1 或 {n_out}")
    return ResidualPriorModel(net, chans, coefs.contiguous(), bias.contiguous())


# --------------------------------------------------------------------------- #
# build_model
# --------------------------------------------------------------------------- #
def _unet_kwargs(m) -> dict:
    return dict(widths=m.widths, blocks=m.blocks, norm=m.norm, groups=m.groups, act=m.act,
                bottleneck_dilations=m.bottleneck_dilations, upsample=m.upsample, head_act=m.head_act,
                out_act=m.out_act, out_bias_init=m.out_bias_init, out_init_std=m.out_init_std,
                bottleneck_attn=m.bottleneck_attn, attn_heads=m.attn_heads, attn_mlp_ratio=m.attn_mlp_ratio,
                attn_pos_size=m.attn_pos_size)


def _scaled_width(w: int, mult: float) -> int:
    """寬度 × mult；原本是 8 的倍數的，結果也取 8 的倍數（fp16 張量核心友善），至少 8。"""
    v = w * mult
    return max(8, 8 * int(round(v / 8))) if w % 8 == 0 else max(1, int(round(v)))


def build_model(cfg: Config, in_channels: int, channel_index: Optional[dict] = None,
                n_out: Optional[int] = None) -> nn.Module:
    """forward 輸入 (B, in_channels, H, W)，輸出 (B, n_out, H, W)。

    ``n_out`` 是骨幹的 raw 通道數（由 head 決定：``heads.raw_channels``）；不給時用 ``n_out_channels(cfg)``，
    也就是 plain head 的通道數（兩個頻段 → 2，單頻段或 band_cond → 1），輸出是正規化空間的預測。"""
    n_out = n_out_channels(cfg) if n_out is None else int(n_out)
    m = cfg.model
    if m.name == "radiownet":
        if n_out != 1:
            raise ValueError(
                "radiownet（官方模型）只輸出 1 個通道：兩個頻段請分開訓練（bands=[415] 或 [58]），"
                "或用 band_cond=true（多一個頻段旗標輸入通道）。")
        net: nn.Module = RadioWNetModel(in_channels=in_channels, phase=m.phase)
    elif m.name == "unet":
        dual_kw = {}
        if m.dual_head:                               # 預設（False）不傳任何新參數：UNet 的建構與沒有這個選項時完全相同
            dual_kw = dict(dual_head=True, dual_a_init=m.dual_a_init,
                           dual_los_channel=(channel_index or {}).get("los"))
        net = UNet(in_channels, n_out, **_unet_kwargs(m), deep_sup=m.deep_sup, **dual_kw)
    elif m.name == "polar_unet":
        net = PolarUNet(in_channels, n_out, n_r=m.polar_n_r, n_theta=m.polar_n_theta, log=m.polar_log,
                        fuse=m.polar_fuse, **_unet_kwargs(m))
    elif m.name == "cascade":
        if n_out != 2:
            raise ValueError("cascade 需要輸出 2 個通道（bands=[415, 58]、head=plain）")
        kw = _unet_kwargs(m)
        kw["widths"] = [_scaled_width(w, m.cascade_width_mult) for w in m.widths]
        net = CascadeUNet(in_channels, detach=m.cascade_detach, **kw)
    else:
        raise ValueError(f"未知的 model.name：{m.name!r}")
    if cfg.residual_prior.enabled:
        net = _make_prior(cfg, net, in_channels, n_out, channel_index)
    return net
