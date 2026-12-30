"""推論時的特徵共用：多個 checkpoint 成員與 D4 TTA 的 8 個方向，每張輸入每個「(特徵, 影響結果的參數)」只算一次。

背景：比賽限制每張 < 500 ms（batch 1），實測特徵計算佔推論時間的 85–97%，而改動前每個成員、每個 TTA 方向都各自重算。

兩層共用（``engine.Predictor`` 使用，設定檔與 checkpoint 不用改）：

1. **成員共用**：把所有成員的特徵需求聯集，以 ``(特徵名, 解析度 factor, 參數)`` 為鍵各算一次，再依各成員的特徵清單
   （``ctx.all_features``）取通道、串接、做 ``cache_quant`` 的量化還原（與 ``engine.compute_x`` 同一個函式）。
   鍵的「參數」：``cost="ray"`` 的特徵取登錄表 ``params`` 列的那幾個（和磁碟特徵快取的檔名簽章同一個函式
   ``featcache.feature_params``）加 ``chunk``／``sky_chunk``，其餘（便宜的）特徵取完整的 ``feature_params``。
   參數不同（例如兩個成員的 ``tx_height`` 不同）就是不同的鍵、分開算，不會混用。
2. **D4 TTA 共用**：原始方向（k = 0）算一次，其他 7 個方向對「貴的 D4 純量場特徵」直接做 ``d4_apply(特徵圖, k)``，
   和訓練時磁碟快取路徑一模一樣的規則（``engine.features_from_disk``：``cached = d4_apply(cached, k)``；能快取的集合是
   ``featcache.cacheable_names(…, train=True)`` = ``cost == "ray"`` 且 ``d4_scalar``）。**不在這個集合裡的特徵每個方向用旋轉後的輸入現算**
   （訓練時也是這樣：便宜的特徵 ``compute_features(batch.hm, batch.tx_rc, cheap, …)``，向量場 ``dxdy`` ``azimuth`` ``normals``
   不是 ``d4_scalar``，訓練端沒有「換通道、變號」的規則，所以不自己發明）；這些現算的特徵在同一個方向內仍然跨成員共用。

和改動前的差別：
- 只做成員共用（沒有 D4 旋轉）：和各成員自己呼叫 ``compute_x`` **逐位元相同**（同樣的函式、同樣的輸入，少算幾次）。
- D4 旋轉：「轉特徵」與「重算特徵」不保證逐位元相同（射線取樣在旋轉後的格點上浮點平手處的運算順序不同；
  訓練時快取路徑與現算路徑也是這個差別，見 ``tests/test_cache_quant.py``），量級見 ``tests/test_infer_shared_features.py``。
"""
from __future__ import annotations

from typing import Optional

import torch

from . import featcache
from .data.batch import Batch, d4_apply
from .features import FEATURES
from .features import compute_features as _compute_old
from .covisbin3 import BIN3_FEATURES, compute_bin3_features
from .features_extra import EXTRA_FEATURES, compute_extra_features
from .featureset import ALL_FEATURES

# chunk／sky_chunk 本來只該影響記憶體，但實測 horizon_margin 在 chunk=7 時和預設差 2.4e-7（分塊改變浮點運算順序），
# 所以兩個鍵也放進特徵的鍵（成員的 chunk 不同就分開算，逐位元不變比多共用一次重要；實際的成員都是 None = 依裝置預設）。
CHUNK_PARAMS = ("chunk", "sky_chunk")


def _freeze(v):
    if isinstance(v, (list, tuple)):
        return tuple(_freeze(x) for x in v)
    if isinstance(v, dict):
        return tuple(sorted((k, _freeze(x)) for k, x in v.items()))
    return v


def params_key(fparams: dict) -> tuple:
    """完整 feature_params 的可雜湊形式。"""
    return tuple(sorted((k, _freeze(v)) for k, v in fparams.items()))


def feature_key(name: str, ctx) -> tuple:
    """(特徵名, factor, 參數)：同一個鍵 = 同一張輸入上算出同樣的值。
    cost=ray：只用登錄表列的參數（與磁碟快取簽章同一個函式）；其餘：完整 feature_params。"""
    spec = ALL_FEATURES[name]
    if spec.cost == "ray":
        p = featcache.feature_params(name, ctx.fparams)
        return (name, int(ctx.factor), "spec", _freeze(p), tuple(_freeze(ctx.fparams.get(c)) for c in CHUNK_PARAMS))
    return (name, int(ctx.factor), "all", params_key(ctx.fparams))


def rotatable(name: str) -> bool:
    """TTA 時能對旋轉前（k = 0）算好的特徵圖直接做 D4：和訓練端磁碟快取同一條規則
    （``featcache.cacheable_names(…, train=True)``：貴的而且是 D4 純量場）。"""
    return featcache.expensive(name) and ALL_FEATURES[name].d4_scalar


class SharedFeatures:
    """一組成員（用各自的 ``Ctx``）共用的特徵計算。建一次可重複用（不保存張量；每次 ``view`` 回傳新的 store）。"""

    def __init__(self, ctxs):
        self.ctxs = list(ctxs)
        self.member_keys: list = []
        self.needs: dict = {}                 # key -> (name, 第一個要它的 ctx, 該成員的特徵清單裡有沒有 los)
        for ctx in self.ctxs:
            keys = []
            has_los = "los" in ctx.all_features
            for n in ctx.all_features:
                k = feature_key(n, ctx)
                keys.append(k)
                self.needs.setdefault(k, (n, ctx, has_los))
            self.member_keys.append(keys)

    # ------------------------------------------------------------------ 計算
    @staticmethod
    def _store_group(store: dict, keys: list, out: torch.Tensor) -> None:
        o = 0
        for k in keys:
            c = ALL_FEATURES[k[0]].channels
            store[k] = out[:, o:o + c]
            o += c

    def _compute(self, bfs: dict, keys: list, store: dict) -> None:
        """算 keys（還不在 store 裡的）：依 (factor, 完整參數) 分組，每組一次 ``compute_features`` 呼叫（射線核心在組內共用）。
        covis 單獨算，並且和改動前一樣：成員的特徵清單裡有 los 時用算好的 los（``compute_any`` 的行為），沒有時自己算。"""
        groups: dict = {}
        covis_keys = []
        for k in keys:
            name, ctx, _ = self.needs[k]
            if name in ("covis", "covis_far", "covis_far3", "covis_bin", "covis_bin2") or name in BIN3_FEATURES:
                covis_keys.append(k)
                continue
            groups.setdefault((k[1], params_key(ctx.fparams)), (ctx, []))[1].append(k)
        for (factor, _), (ctx, ks) in groups.items():
            b = bfs[factor]
            old = [k for k in ks if k[0] in FEATURES]
            new = [k for k in ks if k[0] in EXTRA_FEATURES]
            with torch.autocast(device_type=b.hm.device.type, enabled=False):
                if old:
                    zkw = {} if b.tx_zfloor is None else {"z_floor": b.tx_zfloor}   # tx_z_cheap：旋轉前算好的 z_tx 整數部分
                    self._store_group(store, old, _compute_old(b.hm, b.tx_rc, [k[0] for k in old], ctx.fparams, **zkw))
                if new:
                    self._store_group(store, new,
                                      compute_extra_features(b.hm, b.tx_rc, [k[0] for k in new], ctx.fparams))
        for k in covis_keys:
            _, ctx, has_los = self.needs[k]
            b = bfs[k[1]]
            los = None
            if has_los:
                lk = feature_key("los", ctx)
                if lk not in store:
                    self._compute(bfs, [lk], store)
                los = store[lk]
            with torch.autocast(device_type=b.hm.device.type, enabled=False):
                out = (compute_bin3_features if k[0] in BIN3_FEATURES else compute_extra_features)(b.hm, b.tx_rc, [k[0]], ctx.fparams, los=los)
            self._store_group(store, [k], out)

    def view(self, bfs: dict, k: int = 0, store0: Optional[dict] = None, rotate: bool = True) -> dict:
        """一個方向（k）的特徵 store：{鍵: (B,C,H,W) float32}。
        bfs：{factor: 這個方向、這個 factor 的批次（已旋轉、已降解析度）}。
        rotate 且 k != 0 且給了 store0（k = 0 的 store）：``rotatable`` 的特徵取 ``d4_apply(store0[鍵], k)``，其餘現算。"""
        store: dict = {}
        if rotate and k != 0 and store0 is not None:
            for key in self.needs:
                if rotatable(key[0]):
                    store[key] = d4_apply(store0[key], k)
        todo = [key for key in self.needs if key not in store]
        if k != 0:   # 要用旋轉後的輸入現算的特徵裡不能有受 tx_z_mode 影響的（規則 1 的「下一列」綁原始方向，轉了就錯）
            bad = sorted({key[0] for key in todo if featcache.uses_txz(key[0], self.needs[key][1].fparams)})
            if bad:
                raise ValueError(
                    f"tx_z_mode 不是 const 時，D4 TTA 必須把 k=0 算好的特徵旋轉（不能用 --tta-recompute／rotate=False）：{bad} "
                    "會在旋轉後的輸入上重算，發射端高度規則（原始陣列方向）會用錯。")
        if k != 0:   # tx_z_cheap：旋轉後現算的便宜特徵要用原始方向的 z_tx（Batch.tx_zfloor）；批次沒帶就報錯，不默默用旋轉後的鄰居
            for key in todo:
                ctx = self.needs[key][1]
                if featcache.uses_txz_cheap(key[0], ctx.fparams) and bfs[key[1]].tx_zfloor is None:
                    raise ValueError(
                        f"tx_z_cheap 開啟時，k != 0 的方向批次要帶 tx_zfloor（旋轉前用 engine.with_zfloor 附上）：{key[0]} 會用旋轉後的鄰居高度算 z_tx。")
        self._compute(bfs, todo, store)
        return store

    def assemble(self, i: int, store: dict) -> torch.Tensor:
        """第 i 個成員的 ``full``（和 ``engine.compute_x`` 的輸出同形、同通道順序，含 cache_quant 的量化還原）。"""
        ctx = self.ctxs[i]
        parts = [store[k] for k in self.member_keys[i]]
        full = torch.cat(parts, dim=1).float()
        return featcache.roundtrip(full, ctx.all_features, ctx.cfg.data.cache_quant)

    def not_rotated(self) -> list:
        """TTA 時每個方向仍要現算的特徵名（去重）。"""
        return list(dict.fromkeys(k[0] for k in self.needs if not rotatable(k[0])))


def describe(sf: SharedFeatures) -> dict:
    """給 infer_meta／log 用：共用後各特徵算幾次（相對成員需求數）。"""
    total = sum(len(v) for v in sf.member_keys)
    return {"member_requests": total, "unique_computed": len(sf.needs),
            "recomputed_per_tta_view": sf.not_rotated()}
