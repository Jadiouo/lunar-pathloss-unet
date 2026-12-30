"""統一的特徵入口：設定檔的 ``features`` 可以混用 ``features.py`` 與 ``features_extra.py`` 兩邊的名稱。

引擎、head、訓練程式都只從這裡拿特徵，不直接呼叫兩邊的 ``compute_*``：

    compute_features(hm, tx_rc, names, cfg)   名稱可混用；通道依 names 順序串接（float32，(B,C,H,W)）
    feature_channels(names)                   names 的輸出通道總數
    feature_spec(name)                        單一特徵的 FeatureSpec（channels、kind、d4_scalar）
    d4_scalar_features(names)                 names 全部是 D4 純量場嗎（是 → 訓練特徵可以先算一次再做 D4，即「可快取」）
    feature_offsets(names)                    {名稱: 該特徵第一個通道在串接結果裡的位置}（重複的名稱取第一次）
    to_raw(name, x)                           把登錄表的特徵值換回物理量（見下）
    ALL_FEATURES / ALL_FEATURE_NAMES          合併後的登錄表

**加新特徵**：寫在 ``features_extra.py``（登錄表 ``_SPECS`` 加一列，``compute_extra_features`` 加一個分支），
不用改這個檔案；名稱不可和既有的重複（``features_extra`` 內有 assert）。
例外：``covis_ring3bin``、``covis_ds3r``（S22／S23，``covisbin3.py``）的登錄與計算放在自己的檔案、在這裡併入；原因是改 ``features_extra.py``
會改變 ``featcache.code_sig``（features.py + features_extra.py 的內容雜湊），讓所有既有特徵的磁碟快取失效並重建。

**原始值**：登錄表的特徵值是「正規化後」的（除以固定尺度、截斷），只有少數特徵的尺度是 1（等於物理量本身）。
head 需要物理量時（例如 ``resid_logdist`` 要未正規化的 log10 距離）用 ``to_raw(name, x)``，不要自己假設尺度。
目前只有 ``logdist3d`` 有定義；它的特徵值本來就是 ``log10(三維距離，公尺，至少 1)``（尺度 = 1），
``tests/test_featureset.py::test_logdist3d_is_raw_log10_distance`` 會用第一原理重算來守住這件事：
有人改了 logdist3d 的正規化，那個測試會失敗，同時要更新這裡的 ``_RAW`` 表。
"""
from __future__ import annotations

from typing import Callable

import torch

from .features import FEATURES, FeatureSpec
from .features import compute_features as _compute_old
from .covisbin3 import BIN3_FEATURES, compute_bin3_features
from .features_extra import EXTRA_FEATURES, compute_any

assert not set(BIN3_FEATURES) & (set(FEATURES) | set(EXTRA_FEATURES)), "bin3 特徵名稱不可與既有特徵重複"
ALL_FEATURES: dict[str, FeatureSpec] = {**FEATURES, **EXTRA_FEATURES, **BIN3_FEATURES}
ALL_FEATURE_NAMES = tuple(ALL_FEATURES)

# 特徵值 -> 物理量。沒列在這裡的特徵沒有「原始值」（要用就先在這裡定義）。
_RAW: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "logdist3d": lambda x: x,        # 尺度 = 1：特徵值就是 log10(三維距離，公尺)
}


def feature_spec(name: str) -> FeatureSpec:
    if name not in ALL_FEATURES:
        raise KeyError(f"未知特徵 {name!r}；既有：{', '.join(FEATURES)}；新增：{', '.join(list(EXTRA_FEATURES) + list(BIN3_FEATURES))}")
    return ALL_FEATURES[name]


def feature_channels(names) -> int:
    return sum(feature_spec(n).channels for n in names)


def d4_scalar_features(names) -> bool:
    return all(feature_spec(n).d4_scalar for n in names)


def feature_offsets(names) -> dict:
    off, out = 0, {}
    for n in names:
        out.setdefault(n, off)
        off += feature_spec(n).channels
    return out


def to_raw(name: str, x: torch.Tensor) -> torch.Tensor:
    if name not in _RAW:
        raise KeyError(f"特徵 {name!r} 沒有定義「原始值」換算（featureset._RAW 只有 {sorted(_RAW)}）")
    return _RAW[name](x)


@torch.no_grad()
def compute_features(hm, tx_rc, names, cfg=None, z_floor=None) -> torch.Tensor:
    """names 可混用既有與新增特徵。只有既有特徵時，結果和 ``features.compute_features`` 逐位元相同。
    z_floor：見 ``features.compute_features``（tx_z_cheap 用；None 時不傳下去，呼叫方式與加入它之前相同）。"""
    names = list(names)
    for n in names:
        feature_spec(n)
    kw = {} if z_floor is None else {"z_floor": z_floor}
    if any(n in BIN3_FEATURES for n in names):      # S22／S23 的 bin3 特徵：其餘照舊算，bin3 共用已算好的 los；通道依 names 順序串接
        rest = [n for n in names if n not in BIN3_FEATURES]
        b3 = [n for n in names if n in BIN3_FEATURES]
        f_rest = compute_features(hm, tx_rc, rest, cfg, **kw) if rest else None
        los = f_rest[:, feature_offsets(rest)["los"]] if "los" in rest else None
        f_b3 = compute_bin3_features(hm, tx_rc, b3, cfg, los=los)
        off_rest, off_b3, parts = feature_offsets(rest), feature_offsets(b3), []
        for n in names:
            c = ALL_FEATURES[n].channels
            parts.append(f_b3[:, off_b3[n]:off_b3[n] + c] if n in BIN3_FEATURES else f_rest[:, off_rest[n]:off_rest[n] + c])
        return torch.cat(parts, dim=1).float()
    if all(n in FEATURES for n in names):           # 全是既有特徵（含空清單）：直接走原本的函式，不多一次串接
        return _compute_old(hm, tx_rc, names, cfg, **kw)
    return compute_any(hm, tx_rc, names, cfg, **kw)
