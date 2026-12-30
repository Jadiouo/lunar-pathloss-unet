"""可學的特徵模組（learned feature modules）：輸入 (hm, tx_rc, 它宣告需要的固定特徵)，輸出 (B, C, H, W)，
串接在固定特徵之後一起送進骨幹。參數跟著訓練（自動進 optimizer）、進 checkpoint（``"learned"``，EMA 時
``"ema_learned"``）、有 EMA。

設定::

    learned_feats:                       # 預設空清單 = 沒有可學特徵，行為與沒有這個擴充點時逐位元相同
      - name: ray_profile
        params: {K: 32, stride: 2}       # 只能用該模組 ``defaults`` 列的鍵

資料流（``engine.forward_pred``）：增強後的批次 ``batch.hm``、``batch.tx_rc``（和其他資料同一個 D4）與
``aux``（模組 ``needs`` 宣告的固定特徵圖，fp32）-> 模組 -> (B,C,H,W) -> 與固定特徵的模型輸入串接 -> 骨幹。
訓練子集的特徵快取只快取固定特徵；可學模組每個 step 都要算。評估、推論、D4 TTA、多 checkpoint 平均都走同一條路。

寫一個新模組：見 開發筆記（未公開）的最小範例。

內建：``ray_profile``（backlog 036）。
"""
from __future__ import annotations

import copy
import math
from typing import Any, ClassVar, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import features as _bf
from .rays import coarse_points, run_chunked, upsample_to

LEARNED: dict[str, type["LearnedFeat"]] = {}


def register_learned(name: str):
    """類別裝飾器：把 LearnedFeat 子類登記到 ``LEARNED``。"""
    def deco(cls):
        if name in LEARNED:
            raise ValueError(f"可學特徵模組名稱重複：{name!r}")
        cls.name = name
        LEARNED[name] = cls
        return cls
    return deco


class LearnedFeat(nn.Module):
    """可學特徵模組的基底。子類要實作 ``out_channels``（classmethod，不建立模組、不吃亂數）與 ``forward``。"""

    name: ClassVar[str] = ""
    defaults: ClassVar[dict] = {}
    needs: ClassVar[list] = []          # 需要的固定特徵（名稱同特徵登錄表）；引擎算好放進 aux[名稱]

    def __init__(self, fparams: dict | None = None, **params):
        super().__init__()
        unknown = sorted(set(params) - set(self.defaults))
        if unknown:
            raise ValueError(f"可學特徵 {self.name!r} 沒有參數 {unknown}；可用：{sorted(self.defaults) or '（無）'}")
        self.params: dict[str, Any] = {**copy.deepcopy(self.defaults), **copy.deepcopy(params)}
        fp = fparams or {}
        self.tx_height = float(fp.get("tx_height", None) or _bf.TX_HEIGHT)
        self.rx_height = float(fp.get("rx_height", None) or _bf.RX_HEIGHT)
        self.pixel_size = float(fp.get("pixel_size", None) or _bf.PIXEL_SIZE)

    @classmethod
    def out_channels(cls, params: dict) -> int:
        raise NotImplementedError

    def forward(self, hm: torch.Tensor, tx_rc: torch.Tensor, aux: dict) -> torch.Tensor:
        raise NotImplementedError


# ============================================================================ 036 射線剖面編碼器
@register_learned("ray_profile")
class RayProfileEncoder(LearnedFeat):
    """backlog 036：每個像素取「發射器到它」的線段上等距 K 個點，每點兩個量 [(地形 − 直線)/gap_scale 截到 [-1,1]，
    線上相對位置 t]，加上整段水平距離 log10(1+D 公尺)/2.5 當條件（常數通道，並接到池化後的向量），
    用共享的小型一維卷積（kernel 3 × len(channels) 層，max 與 mean 池化，線性層）編成 C 維向量 -> (B, C, H, W)。

    參數：K 取樣點數；stride 粗網格（先在每 stride 個像素取 1 個的格點上算，雙線性放大回原解析度；1 = 全解析度）；
    out_channels = C；channels 卷積各層通道；gap_scale 公尺；chunk 每塊的目標點數（每個樣本；0 = 自動，
    讓每塊約 max_seqs 條序列）；checkpoint 訓練時對每塊做梯度檢查點（省記憶體，多算一次前向）。
    射線取樣用 ``features.ray_grid``（和 los、clearance 等射線特徵同一個核心）。
    """
    defaults = {"K": 32, "stride": 2, "out_channels": 8, "channels": [16, 32, 32], "kernel": 3,
                "gap_scale": 20.0, "chunk": 0, "max_seqs": 32768, "checkpoint": True}

    @classmethod
    def out_channels(cls, params: dict) -> int:
        return int({**cls.defaults, **params}["out_channels"])

    def __init__(self, fparams: dict | None = None, **params):
        super().__init__(fparams, **params)
        p = self.params
        chs = [int(c) for c in p["channels"]]
        if not chs or min(chs) < 1:
            raise ValueError("ray_profile: channels 至少一層、每層 >= 1")
        if int(p["K"]) < 2 or int(p["stride"]) < 1 or int(p["out_channels"]) < 1:
            raise ValueError("ray_profile: K >= 2、stride >= 1、out_channels >= 1")
        if int(p["kernel"]) % 2 != 1:
            raise ValueError("ray_profile: kernel 要是奇數")
        if float(p["gap_scale"]) <= 0:
            raise ValueError("ray_profile: gap_scale 要 > 0")
        k = int(p["kernel"])
        layers, cin = [], 3                       # 輸入通道：[間隙, 相對位置, 距離條件]
        for c in chs:
            layers += [nn.Conv1d(cin, c, k, padding=k // 2), nn.SiLU()]
            cin = c
        self.convs = nn.Sequential(*layers)
        self.proj = nn.Linear(2 * cin + 1, int(p["out_channels"]))
        self.register_buffer("t", torch.linspace(0.0, 1.0, int(p["K"])), persistent=False)

    # ---- 一塊目標點的序列：(B*n, 3, K) = [負的垂直間隙（已正規化截斷）, 線上相對位置 t, 距離條件]，與 (B,n) 的距離條件
    def sequences(self, hm4, r0f, c0f, z_tx, pr, pc):
        B, _, H, W = hm4.shape
        K = int(self.params["K"])
        t = self.t
        _dr, _dc, D, grid = _bf.ray_grid(r0f, c0f, pr, pc, t, H, W)      # D: (B,n) 像素
        ht = F.grid_sample(hm4, grid, mode="bilinear", padding_mode="border", align_corners=True)[:, 0]  # (B,n,K)
        zr = ht[..., -1] + self.rx_height                                 # t=1 的取樣點就是目標點本身
        zt = z_tx[:, None]
        line = zt[..., None] + t * (zr - zt)[..., None]
        a = ((ht - line) / float(self.params["gap_scale"])).clamp(-1.0, 1.0)      # 負的垂直間隙
        n = pr.numel()
        logd = torch.log10(1.0 + D * self.pixel_size) / 2.5               # (B,n)
        seq = torch.stack([a, t.expand_as(a), logd[..., None].expand_as(a)], dim=2).reshape(B * n, 3, K)
        return seq, logd

    # ---- 一塊目標點 -> (B, C, n)
    def _encode_chunk(self, hm4, r0f, c0f, z_tx, pr, pc):
        B = hm4.shape[0]
        n = pr.numel()
        seq, logd = self.sequences(hm4, r0f, c0f, z_tx, pr, pc)
        h = self.convs(seq)                                               # (B*n, c, K)
        feat = torch.cat([h.amax(-1), h.mean(-1), logd.reshape(B * n, 1).to(h.dtype)], dim=1)
        out = self.proj(feat)                                             # (B*n, C)
        return out.view(B, n, -1).permute(0, 2, 1)

    def forward(self, hm, tx_rc, aux=None):
        if hm.ndim == 3:
            hm = hm[:, None]
        hm4 = hm.float()
        B, _, H, W = hm4.shape
        tx = tx_rc.to(hm4.device).long().reshape(B, 2)
        r0f, c0f = tx[:, 0].float(), tx[:, 1].float()
        z_tx = hm4[torch.arange(B, device=hm4.device), 0, tx[:, 0], tx[:, 1]] + self.tx_height
        pr, pc, (Hc, Wc) = coarse_points(H, W, int(self.params["stride"]), hm4.device)
        chunk = int(self.params["chunk"]) or max(256, int(self.params["max_seqs"]) // B)

        def fn(pr_, pc_):
            return self._encode_chunk(hm4, r0f, c0f, z_tx, pr_, pc_)

        use_ckpt = bool(self.params["checkpoint"]) and any(p.requires_grad for p in self.parameters())
        out = run_chunked(fn, pr, pc, chunk, use_ckpt)                    # (B, C, Hc*Wc)
        out = out.reshape(B, -1, Hc, Wc)
        return upsample_to(out, H, W)


# ============================================================================ 建構與檢查
def list_learned() -> list[dict]:
    out = []
    for n, cls in LEARNED.items():
        doc = (cls.__doc__ or "").strip().splitlines()
        out.append({"name": n, "needs": list(cls.needs), "defaults": copy.deepcopy(cls.defaults),
                    "doc": doc[0] if doc else ""})
    return out


def normalize_specs(specs: Sequence) -> list[dict]:
    """``cfg.learned_feats`` 的每一項正規化成 {name, params}；名稱與參數鍵不對就報錯。"""
    out = []
    for i, s in enumerate(specs or []):
        if not isinstance(s, dict) or "name" not in s or set(s) - {"name", "params"}:
            raise ValueError(f"learned_feats[{i}] 要是 {{name: …, params: {{…}}}}：{s!r}")
        name = str(s["name"])
        if name not in LEARNED:
            raise ValueError(f"未知的可學特徵 {name!r}；可用：{sorted(LEARNED)}")
        params = dict(s.get("params") or {})
        unknown = sorted(set(params) - set(LEARNED[name].defaults))
        if unknown:
            raise ValueError(f"可學特徵 {name!r} 沒有參數 {unknown}；可用：{sorted(LEARNED[name].defaults)}")
        out.append({"name": name, "params": params})
    return out


def learned_channels(specs: Sequence[dict]) -> int:
    return sum(LEARNED[s["name"]].out_channels(s["params"]) for s in specs)


def learned_needs(specs: Sequence[dict]) -> list[str]:
    return list(dict.fromkeys(n for s in specs for n in LEARNED[s["name"]].needs))


def build_learned(cfg, fparams: dict | None = None) -> nn.ModuleList:
    """cfg.learned_feats -> ModuleList（空清單時是空的 ModuleList，不建立任何東西、不吃亂數）。"""
    specs = normalize_specs(cfg.learned_feats)
    return nn.ModuleList([LEARNED[s["name"]](fparams, **s["params"]) for s in specs])


def validate_learned_cfg(cfg) -> None:
    """Config.validate 呼叫：名稱、參數鍵、needs 的特徵名、與 band_cond 的相容性；並把清單正規化。"""
    specs = normalize_specs(cfg.learned_feats)
    cfg.learned_feats = specs
    if not specs:
        return
    if cfg.band_cond:
        raise ValueError("learned_feats 不支援 band_cond=true")
    from .featureset import feature_spec
    for n in learned_needs(specs):
        feature_spec(n)
    for s in specs:                                  # 試建一次（不吃全域亂數）檢查參數值
        with torch.random.fork_rng(devices=[]):
            LEARNED[s["name"]](None, **s["params"])
