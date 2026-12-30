"""輸出頭（head）：骨幹網路輸出的 raw 張量 -> 正規化空間的預測。

流程（引擎 ``engine.forward_pred`` 做的事）::

    x, aux = 特徵（fp32；和模型輸入經過同樣的 D4；能用快取就用快取）
    raw    = 骨幹(x)                  (B, head.n_raw(n_bands), H, W)，fp16 autocast 內，之後轉 fp32
    pred   = head(raw, aux, tn)        (B, n_bands, H, W)，正規化空間（fp32、autocast 之外）
    之後：loss（正規化空間）、還原成 dB（tn.decode）、評估、TTA、多 checkpoint 平均，都和 head 無關。

介面（寫新 head 的人只需要知道這些）
    class Head(nn.Module)
        name        登錄名稱（``@register_head("名稱")`` 填入）
        defaults    {參數名: 預設值}；設定檔 ``head.params`` 只能用這裡列的鍵，其餘報錯
        needs       list[str]：需要哪些特徵圖（名稱同特徵登錄表 ``featureset``）。引擎會算好、以 ``aux[名稱]``
                    （(B,C,H,W) float32）傳進 forward。已經在 ``features`` 裡的就直接取用，不會重算
        n_raw(n_bands) -> int           骨幹要輸出幾個通道
        forward(raw, aux, tn) -> pred_norm
                    ``tn`` 是 ``models.build.TargetNorm``：``tn.decode(正規化)->dB``、``tn.to_norm(dB)->正規化``
                    （to_norm 不截斷；``tn.encode`` 會把 official 的目標截到 [0,1]，head 裡不要用它）
        extra_loss(raw, pred_norm, target_norm, mask, aux) -> (loss | None, {名稱: 0 維張量})
                    可選；預設 (None, {})。回傳的 loss 會直接加到主 loss 上（權重請自己乘進去）
        replaces_main_loss = False（類別屬性）
                    True = 這個 head 的 ``extra_loss`` **取代**主 loss（引擎不算 ``compute_loss``，只用 extra_loss；
                    此時 extra_loss 必須回傳 loss）。例如 ``gauss_nll``
        observe_eval(pred_db, target_db, mask) / eval_report() -> dict
                    可選；預設什麼都不做／回 {}。引擎在評估時對每個有目標的批次呼叫 ``observe_eval``
                    （dB 空間、mask 是 bool），``train.py`` 每評完一個子集呼叫 ``eval_report`` 並把結果印進 log.txt
    可學參數（nn.Parameter）自動進 optimizer、存進 checkpoint（``"head"``）、有 EMA；固定的常數請用
    ``register_buffer``（跟著存檔、不訓練）。

設定::

    head:
      name: cross_band        # 預設 plain
      params: {offset_db: 22.72, scale_db: 20.0}

``plain``（預設）是恆等：raw 就是正規化空間的預測，行為與加入 head 之前逐位元相同
（``tests/test_plain_head_golden.py``）。其他 head 不支援 ``band_cond`` 與 radiownet（設定驗證時報錯）。
"""
from __future__ import annotations

import copy
import math
from typing import Any, ClassVar, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .featureset import feature_channels, feature_spec, to_raw
from .losses import _reduce, masked_mse

HEADS: dict[str, type["Head"]] = {}


def register_head(name: str):
    """類別裝飾器：把 Head 子類登記到 ``HEADS``。"""
    def deco(cls):
        if name in HEADS:
            raise ValueError(f"head 名稱重複：{name!r}")
        cls.name = name
        HEADS[name] = cls
        return cls
    return deco


class Head(nn.Module):
    name: ClassVar[str] = ""
    defaults: ClassVar[dict] = {}
    needs: ClassVar[list] = []
    replaces_main_loss: ClassVar[bool] = False

    def __init__(self, bands: Sequence[str], **params):
        super().__init__()
        unknown = sorted(set(params) - set(self.defaults))
        if unknown:
            raise ValueError(f"head {self.name!r} 沒有參數 {unknown}；可用：{sorted(self.defaults) or '（無）'}")
        self.bands = tuple(str(b) for b in bands)
        self.params: dict[str, Any] = {**copy.deepcopy(self.defaults), **copy.deepcopy(params)}
        self.needs = list(type(self).needs)

    # ---- 子類要實作 / 可覆寫
    def n_raw(self, n_bands: int) -> int:
        raise NotImplementedError

    def forward(self, raw: torch.Tensor, aux: dict, tn) -> torch.Tensor:
        raise NotImplementedError

    def extra_loss(self, raw, pred_norm, target_norm, mask, aux) -> tuple[Optional[torch.Tensor], dict]:
        return None, {}

    def observe_eval(self, pred_db: torch.Tensor, target_db: torch.Tensor, mask: torch.Tensor) -> None:
        """評估時每個有目標的批次呼叫一次（預設不做事）。pred_db、target_db (B,n_bands,H,W) 單位 dB，mask 為 bool。"""

    def eval_report(self) -> dict:
        """回傳（並清掉）``observe_eval`` 累積的診斷值 {名稱: float}；預設 {}。"""
        return {}

    # ---- 共用小工具
    def _need_bands(self, want: Sequence[str]) -> None:
        if tuple(self.bands) != tuple(want):
            raise ValueError(f"head {self.name!r} 需要 bands={list(want)}，拿到 {list(self.bands)}")

    def _per_band(self, key: str) -> torch.Tensor:
        """把 params[key]（{頻段: 值}，鍵可以寫成 415 或 "415"）依 self.bands 排成 (1, n_bands, 1, 1)。"""
        d = {str(k): float(v) for k, v in dict(self.params[key]).items()}
        miss = [b for b in self.bands if b not in d]
        if miss:
            raise ValueError(f"head {self.name!r} 的參數 {key} 缺少頻段 {miss}（有 {sorted(d)}）")
        return torch.tensor([d[b] for b in self.bands], dtype=torch.float32).view(1, -1, 1, 1)


# ============================================================================ 內建 head
@register_head("plain")
class PlainHead(Head):
    """恆等：raw 就是正規化空間的預測（目前流程的行為）。"""

    def n_raw(self, n_bands: int) -> int:
        return n_bands

    def forward(self, raw, aux, tn):
        return raw


@register_head("cross_band")
class CrossBandHead(Head):
    """backlog 065：5.8 GHz 的預測 = 415 MHz 的預測 + 常數 + 非負的額外損耗。

    raw 2 通道。第 1 通道照一般方式當 415 的預測（正規化空間）；
    ``pred58_dB = pred415_dB + offset_db + softplus(raw[1] + softplus_shift) * scale_db``。
    ``softplus_shift`` 預設 -5：raw 初始接近 0 時額外損耗 ≈ softplus(-5) × 20 ≈ 0.13 dB。
    ``offset_db`` 預設 22.72（資料量出的兩頻段在 LOS 區差的中位數）；``learn_offset=true`` 時變成可學參數。
    只支援 bands = [415, 58]。
    """
    defaults = {"offset_db": 22.72, "scale_db": 20.0, "learn_offset": False, "softplus_shift": -5.0}

    def __init__(self, bands, **params):
        super().__init__(bands, **params)
        self._need_bands(("415", "58"))
        p = self.params
        if float(p["scale_db"]) <= 0:
            raise ValueError("cross_band: scale_db 必須 > 0")
        off = torch.tensor(float(p["offset_db"]), dtype=torch.float32)
        if bool(p["learn_offset"]):
            self.offset = nn.Parameter(off)
        else:
            self.register_buffer("offset", off)

    def n_raw(self, n_bands: int) -> int:
        return 2

    def forward(self, raw, aux, tn):
        p = self.params
        db415 = tn.decode(raw[:, :1])
        extra = F.softplus(raw[:, 1:2] + float(p["softplus_shift"])) * float(p["scale_db"])
        db58 = db415 + self.offset + extra
        return torch.cat([raw[:, :1], tn.to_norm(db58)], dim=1)


@register_head("resid_logdist")
class ResidLogDistHead(Head):
    """backlog 059：預測（dB）= 骨幹輸出 × scale_db + a_b + b_b × log10(三維距離)，每個頻段各一組 (a, b)，不可學。

    a、b 的預設是目前的暫定值（415：19.7、22.6；5.8：41.0、23.4），之後由資料重新擬合。
    log10 距離來自特徵 ``logdist3d``（經 ``featureset.to_raw`` 換成原始值，單位 log10 公尺）。
    """
    defaults = {"scale_db": 20.0, "a": {"415": 19.7, "58": 41.0}, "b": {"415": 22.6, "58": 23.4}}
    needs = ["logdist3d"]

    def __init__(self, bands, **params):
        super().__init__(bands, **params)
        if float(self.params["scale_db"]) <= 0:
            raise ValueError("resid_logdist: scale_db 必須 > 0")
        self.register_buffer("a", self._per_band("a"))
        self.register_buffer("b", self._per_band("b"))

    def n_raw(self, n_bands: int) -> int:
        return n_bands

    def forward(self, raw, aux, tn):
        logd = to_raw("logdist3d", aux["logdist3d"])
        db = raw * float(self.params["scale_db"]) + self.a + self.b * logd
        return tn.to_norm(db)


@register_head("los_dual")
class LosDualHead(Head):
    """backlog 062：LOS／非 LOS 雙頭。raw 有 2 × n_bands 個通道：前 n_bands 個是「看得到發射器」時的預測
    （依頻段順序），後 n_bands 個是「看不到」時的預測；預測 = los × 前者 + (1 − los) × 後者，
    los（0/1）來自特徵 ``los``。兩組都在正規化空間。"""
    needs = ["los"]

    def n_raw(self, n_bands: int) -> int:
        return 2 * n_bands

    def forward(self, raw, aux, tn):
        nb = raw.shape[1] // 2
        los = aux["los"].to(raw.dtype)
        return los * raw[:, :nb] + (1.0 - los) * raw[:, nb:]


# ============================================================================ 第二批 head（060、067、068、070）
def _unique(seq) -> list:
    return list(dict.fromkeys(seq))


@register_head("pixel_prior")
class PixelPriorHead(Head):
    """backlog 060：像素級先驗的殘差。head 內有一個只做 1x1 卷積的小網路，看每個像素自己的射線特徵，給出粗估；
    預測 = 粗估 + 骨幹輸出（殘差）。

    raw = n_bands 通道（殘差，骨幹最後一層的初始化不動）。粗估網路 = 1x1 conv（特徵 -> hidden）-> GELU -> 1x1 conv
    (hidden -> hidden) -> GELU -> 1x1 conv (hidden -> n_bands)；最後一層權重 std 0.01、bias = ``prior_bias_init``
    （正規化空間的目標大致平均，official 約 0.3），所以初始的粗估 ≈ 常數 0.3、整體預測 ≈ 0.3 + 骨幹的初始輸出。
    ``detach_prior``：true 時加到殘差上的粗估被 detach（主 loss 的梯度不進粗估網路，它只靠輔助 loss 訓練，
    此時 ``prior_loss_weight`` 必須 > 0）。``prior_loss_weight``：extra_loss = 權重 × 各頻段 masked MSE(粗估, 目標) 的和；0 = 不加。
    ``features``：要看的逐像素特徵（名稱同特徵登錄表；不在 ``features`` 裡的由引擎額外算）。
    """
    defaults = {"features": ["logdist3d", "los", "clearance", "obst_count_raw", "horizon_margin", "incidence_cos"],
                "hidden": 32, "prior_bias_init": 0.3, "detach_prior": False, "prior_loss_weight": 0.5}

    def __init__(self, bands, **params):
        super().__init__(bands, **params)
        p = self.params
        feats = _unique(str(f) for f in p["features"])
        if not feats:
            raise ValueError("pixel_prior: features 不可為空")
        if int(p["hidden"]) < 1:
            raise ValueError("pixel_prior: hidden 必須 >= 1")
        if float(p["prior_loss_weight"]) < 0:
            raise ValueError("pixel_prior: prior_loss_weight 必須 >= 0")
        if bool(p["detach_prior"]) and float(p["prior_loss_weight"]) <= 0:
            raise ValueError("pixel_prior: detach_prior=true 時 prior_loss_weight 必須 > 0（否則粗估網路完全沒有梯度）")
        self.needs = feats
        c_in, hid, nb = feature_channels(feats), int(p["hidden"]), len(self.bands)    # 未知特徵名在這裡報 KeyError
        self.prior = nn.Sequential(nn.Conv2d(c_in, hid, 1), nn.GELU(), nn.Conv2d(hid, hid, 1), nn.GELU(),
                                   nn.Conv2d(hid, nb, 1))
        nn.init.normal_(self.prior[-1].weight, std=0.01)
        nn.init.constant_(self.prior[-1].bias, float(p["prior_bias_init"]))
        self._stash = None                       # 訓練時 forward 算的粗估（extra_loss 取用，避免重算）

    def n_raw(self, n_bands: int) -> int:
        return n_bands

    def _prior(self, aux) -> torch.Tensor:
        return self.prior(torch.cat([aux[n].float() for n in self.needs], dim=1))

    def forward(self, raw, aux, tn):
        prior = self._prior(aux)
        self._stash = prior if (self.training and torch.is_grad_enabled()) else None
        return (prior.detach() if bool(self.params["detach_prior"]) else prior) + raw

    def extra_loss(self, raw, pred_norm, target_norm, mask, aux):
        w = float(self.params["prior_loss_weight"])
        if w <= 0:
            return None, {}
        prior = self._stash if self._stash is not None else self._prior(aux)
        self._stash = None
        loss = sum(masked_mse(prior[:, c:c + 1], target_norm[:, c:c + 1], mask[:, c:c + 1]) for c in range(prior.shape[1]))
        return w * loss, {"prior_loss": loss.detach()}


@register_head("gauss_nll")
class GaussNLLHead(Head):
    """backlog 067：預測不確定度。raw = 2 × n_bands（前 n 個是平均，後 n 個是對數變異），預測 = 平均；
    訓練 loss 改成 masked 的高斯負對數似然 0.5 × [logvar + (y − μ)² ÷ exp(logvar)]（取代主 loss，``replaces_main_loss``）。

    對數變異在正規化空間，= raw + 2·ln(sigma_init_db ÷ scale_db)（初始標準差 ≈ ``sigma_init_db`` dB），並截在
    [2·ln(sigma_min_db ÷ scale_db), 2·ln(sigma_max_db ÷ scale_db)]（用 dB 定義範圍，換目標正規化也不用重調；
    zscore σ=25 時約等於 [-7.8, 2.8]）。``mse_weight`` > 0 時在 NLL 之外再加 mse_weight × masked MSE（混合版）。
    各頻段的 NLL 直接相加（不吃 ``loss.band_weights``）。評估時另記兩個診斷值並印進 log：平均預測標準差（dB）、
    預測標準差與實際絕對誤差的相關係數（逐頻段）。
    """
    defaults = {"mse_weight": 0.0, "sigma_init_db": 30.0, "sigma_min_db": 0.5, "sigma_max_db": 60.0}
    replaces_main_loss = True

    def __init__(self, bands, **params):
        super().__init__(bands, **params)
        p = self.params
        if float(p["mse_weight"]) < 0:
            raise ValueError("gauss_nll: mse_weight 必須 >= 0")
        if not 0 < float(p["sigma_min_db"]) < float(p["sigma_max_db"]) or float(p["sigma_init_db"]) <= 0:
            raise ValueError("gauss_nll: 需要 0 < sigma_min_db < sigma_max_db 且 sigma_init_db > 0")
        self._scale_db = None                    # forward 時由 tn 填入（extra_loss 與診斷要用）
        self._std_db = None
        self._acc = None

    def n_raw(self, n_bands: int) -> int:
        return 2 * n_bands

    def _logvar(self, raw_lv: torch.Tensor) -> torch.Tensor:
        p, s = self.params, float(self._scale_db)
        lv = raw_lv + 2.0 * math.log(float(p["sigma_init_db"]) / s)
        return lv.clamp(2.0 * math.log(float(p["sigma_min_db"]) / s), 2.0 * math.log(float(p["sigma_max_db"]) / s))

    def forward(self, raw, aux, tn):
        nb = raw.shape[1] // 2
        self._scale_db = float(tn.scale_db)
        if not self.training:                    # 評估：留下每像素標準差（dB）給 observe_eval
            self._std_db = torch.exp(0.5 * self._logvar(raw[:, nb:])) * self._scale_db
        return raw[:, :nb]

    def extra_loss(self, raw, pred_norm, target_norm, mask, aux):
        nb = raw.shape[1] // 2
        if self._scale_db is None:
            raise RuntimeError("gauss_nll.extra_loss 要在 forward 之後呼叫（需要目標正規化的尺度）")
        mu, lv = pred_norm, self._logvar(raw[:, nb:])
        nll = 0.5 * (lv + (target_norm.float() - mu) ** 2 * torch.exp(-lv))
        nll_b = [_reduce(nll[:, c:c + 1], mask[:, c:c + 1], None) for c in range(nb)]
        mse_b = [masked_mse(mu[:, c:c + 1], target_norm[:, c:c + 1], mask[:, c:c + 1]) for c in range(nb)]
        loss = sum(nll_b)
        w = float(self.params["mse_weight"])
        if w > 0:
            loss = loss + w * sum(mse_b)
        parts = {"nll": sum(nll_b).detach()}
        for c, b in enumerate(self.bands):       # 平均的 MSE（沒加權、已 detach），讓訓練紀錄的 train_rmse_approx 照常有
            parts[f"loss{b}"] = mse_b[c].detach()
        return loss, parts

    @torch.no_grad()
    def observe_eval(self, pred_db, target_db, mask):
        std, self._std_db = self._std_db, None
        if std is None or std.shape != pred_db.shape:
            return
        m = mask.to(torch.float64)
        s, e = std.double(), (pred_db - target_db).abs().double()
        acc = torch.stack([m.sum((0, 2, 3)), (m * s).sum((0, 2, 3)), (m * e).sum((0, 2, 3)), (m * s * s).sum((0, 2, 3)),
                           (m * e * e).sum((0, 2, 3)), (m * s * e).sum((0, 2, 3))])      # (6, n_bands)
        self._acc = acc if self._acc is None else self._acc + acc

    def eval_report(self) -> dict:
        acc, self._acc = self._acc, None
        if acc is None:
            return {}
        out = {}
        for c, b in enumerate(self.bands):
            n, ss, se, sss, see, sse = (float(x) for x in acc[:, c])
            if n <= 0:
                continue
            ms, me = ss / n, se / n
            var_s, var_e = sss / n - ms * ms, see / n - me * me
            cov = sse / n - ms * me
            out[f"std_db_{b}"] = ms
            out[f"std_abserr_corr_{b}"] = cov / math.sqrt(var_s * var_e) if var_s > 1e-12 and var_e > 1e-12 else float("nan")
        return out


@register_head("aux_mask")
class AuxMaskHead(Head):
    """backlog 068：輔助預測 5.8 GHz 的有效 mask。raw = n_bands + 1（多的一個通道是 5.8 GHz「有效」的 logit），
    預測用前 n_bands 個通道（和 ``plain`` 相同）；extra_loss = ``mask_loss_weight`` × 二元交叉熵（logit vs 5.8 的 mask，
    全部像素都算，不套 mask）。只支援 bands = [415, 58]（需要 5.8 的 mask 通道在固定位置；單頻段與 band_cond 都報錯）。"""
    defaults = {"mask_loss_weight": 0.1}

    def __init__(self, bands, **params):
        super().__init__(bands, **params)
        self._need_bands(("415", "58"))
        if float(self.params["mask_loss_weight"]) < 0:
            raise ValueError("aux_mask: mask_loss_weight 必須 >= 0")

    def n_raw(self, n_bands: int) -> int:
        return n_bands + 1

    def forward(self, raw, aux, tn):
        return raw[:, :-1]

    def extra_loss(self, raw, pred_norm, target_norm, mask, aux):
        w = float(self.params["mask_loss_weight"])
        if w <= 0:
            return None, {}
        logit = raw[:, -1]
        tgt = mask[:, self.bands.index("58")].to(logit.dtype)
        bce = F.binary_cross_entropy_with_logits(logit, tgt)
        acc = ((logit > 0).to(tgt.dtype) == tgt).to(torch.float32).mean()
        return w * bce, {"mask_bce": bce.detach(), "mask_acc": acc.detach()}


@register_head("bins")
class BinsHead(Head):
    """backlog 070：分箱分類加期望值。每個頻段把正規化空間的 [lo, hi] 分成 k 個箱（箱中心含兩端 = linspace(lo, hi, k)），
    raw = n_bands × k（頻段為主、箱為次）；預測 = softmax 後對箱中心的期望（所以預測永遠落在 [lo, hi] 內）。
    主 loss 照常（對期望值的 MSE）；extra_loss = ``ce_weight`` × soft label 交叉熵（目標在相鄰兩箱之間線性分配；
    範圍外的目標全給最近的邊界箱）。預設 lo/hi = 0/1 對應 target_norm=official；zscore 請改成例如 [-3, 3]。
    記憶體：raw 與 softmax 各一份 (B, n_bands×k, H, W) fp32，256×256、batch 16、k 64 時每份約 0.5 GB。"""
    defaults = {"k": 64, "lo": 0.0, "hi": 1.0, "ce_weight": 0.2}

    def __init__(self, bands, **params):
        super().__init__(bands, **params)
        p = self.params
        if int(p["k"]) < 2 or not float(p["hi"]) > float(p["lo"]) or float(p["ce_weight"]) < 0:
            raise ValueError("bins: 需要 k >= 2、hi > lo、ce_weight >= 0")
        self.register_buffer("centers", torch.linspace(float(p["lo"]), float(p["hi"]), int(p["k"])))
        self._logp = None

    def n_raw(self, n_bands: int) -> int:
        return n_bands * int(self.params["k"])

    def _logp_of(self, raw) -> torch.Tensor:
        B, _, H, W = raw.shape
        return F.log_softmax(raw.view(B, len(self.bands), int(self.params["k"]), H, W), dim=2)

    def forward(self, raw, aux, tn):
        logp = self._logp_of(raw)
        self._logp = logp if (self.training and torch.is_grad_enabled()) else None
        return torch.einsum("bnkhw,k->bnhw", logp.exp(), self.centers.to(logp.dtype))

    def extra_loss(self, raw, pred_norm, target_norm, mask, aux):
        w = float(self.params["ce_weight"])
        if w <= 0:
            return None, {}
        logp = self._logp if self._logp is not None else self._logp_of(raw)
        self._logp = None
        K, lo, hi = int(self.params["k"]), float(self.params["lo"]), float(self.params["hi"])
        t = torch.nan_to_num(target_norm.float(), nan=lo)
        t = torch.where(mask, t, torch.full_like(t, lo)).clamp(lo, hi)           # 無效像素與範圍外：不產生非法索引
        pos = (t - lo) / (hi - lo) * (K - 1)
        i0 = pos.floor().clamp(0, K - 2)
        frac = pos - i0
        i0 = i0.long().unsqueeze(2)
        ce = -((1.0 - frac) * logp.gather(2, i0).squeeze(2) + frac * logp.gather(2, i0 + 1).squeeze(2))
        loss = sum(_reduce(ce[:, c:c + 1], mask[:, c:c + 1], None) for c in range(ce.shape[1]))
        return w * loss, {"ce": loss.detach()}


# ============================================================================ 建構與檢查
def list_heads() -> list[dict]:
    """文件與 tools/check_variants 用：每個 head 的名稱、needs、預設參數、說明第一行。"""
    out = []
    for n, cls in HEADS.items():
        doc = (cls.__doc__ or "").strip().splitlines()
        out.append({"name": n, "needs": list(cls.needs), "defaults": copy.deepcopy(cls.defaults),
                    "doc": doc[0] if doc else ""})
    return out


def build_head(cfg) -> Head:
    """cfg.head（name、params）+ cfg.bands -> Head 實例。"""
    name = cfg.head.name
    if name not in HEADS:
        raise ValueError(f"未知的 head.name {name!r}；可用：{sorted(HEADS)}")
    return HEADS[name](cfg.bands, **dict(cfg.head.params))


def raw_channels(cfg, head: Head) -> int:
    """骨幹要輸出幾個通道。band_cond 是一個樣本展開成兩筆、每筆 1 通道（只支援 plain）。"""
    if cfg.band_cond and len(cfg.bands) == 2:
        return 1
    return int(head.n_raw(len(cfg.bands)))


def validate_head_cfg(cfg) -> None:
    """Config.validate 呼叫：head 名稱與參數、needs 的特徵名、與 band_cond／radiownet／out_act 的相容性。"""
    h = build_head(cfg)                                    # 名稱、參數鍵、頻段需求
    for n in h.needs:
        feature_spec(n)
    if cfg.head.name != "plain":
        if cfg.band_cond:
            raise ValueError(f"band_cond=true 只支援 head.name=plain，拿到 {cfg.head.name!r}")
        if cfg.model.name == "radiownet":
            raise ValueError(f"radiownet（官方模型）只支援 head.name=plain，拿到 {cfg.head.name!r}")
        if cfg.model.out_act != "none" or cfg.model.head_act != "none":
            raise ValueError("model.out_act（與舊名 head_act）只在 head.name=plain 時有意義；"
                             f"head={cfg.head.name!r} 請把 out_act 設成 none")
        if cfg.residual_prior.enabled:
            raise ValueError("residual_prior 只支援 head.name=plain")
