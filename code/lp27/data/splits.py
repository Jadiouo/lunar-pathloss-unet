"""切分（規格 3.3）：只切 train，按地形（hm_row）切，依 n_tx 分層。

splits 的結構（dict，也是 JSON 檔的結構）：
    "version": 1
    "params":  產生參數（holdout_frac、proxy_n、proxy_per_terrain、seed、n_samples、n_terrains）
    "stats":   {子集名: {"n_terrains": .., "n_samples": ..}}
    "scr_holdout" / "scr_train" / "proxy_train": 該子集在 train index 的列號（升冪 int64 陣列）
官方 val 不在檔內，名稱 "official_val"，用 get_rows(splits, "official_val", store_val) 取得全部列號。
"""
from __future__ import annotations

import json
import os

import numpy as np

SPLIT_VERSION = 1
SUBSETS = ("scr_holdout", "scr_train", "proxy_train")
# 之後新增的子集（只新增、不重切；舊的切分檔可以沒有它們）。proxy_nat：從 scr_train 均勻隨機抽（自然比例）；
# proxy_nat8k：同樣方式抽、並且包含 proxy_nat 的全部樣本。
EXTRA_SUBSETS = ("proxy_nat", "proxy_nat8k")
ALL_SUBSETS = SUBSETS + EXTRA_SUBSETS
NAT_N = {"proxy_nat": 4000, "proxy_nat8k": 8000}


def _stats(hm_row: np.ndarray, rows: np.ndarray) -> dict:
    return {"n_terrains": int(np.unique(hm_row[rows]).size), "n_samples": int(rows.size)}


def make_splits(store_train, holdout_frac: float = 0.1, proxy_n: int = 4000,
                proxy_per_terrain: int = 1, seed: int = 20261123) -> dict:
    """由 train 的 index 產生切分。純函式：同樣的 index 與參數一定得到同樣的結果。

    - 以 hm_row 為地形，依該地形的 n_tx 分層，每層各抽 round(holdout_frac * 地形數) 塊進
      scr_holdout（該層地形數 >= 2 時至少 1 塊）；其餘為 scr_train。
    - proxy_train：從 scr_train 每塊地形隨機取最多 proxy_per_terrain 個樣本，再從中均勻
      隨機抽 proxy_n 個（不足就全取）。
    """
    if not 0.0 < holdout_frac < 1.0:
        raise ValueError("holdout_frac 必須在 (0, 1)")
    hm_row = np.asarray(store_train.index["hm_row"], dtype=np.int64)
    n_tx = np.asarray(store_train.index["n_tx"], dtype=np.int64)
    n = hm_row.size
    rng = np.random.default_rng(seed)

    terrains = np.unique(hm_row)  # 升冪
    # 每塊地形的 n_tx（同一地形內一致）
    t_ntx = np.empty(terrains.size, np.int64)
    first = np.searchsorted(terrains, hm_row)
    t_ntx[first] = n_tx

    holdout_t = []
    for v in np.unique(t_ntx):  # 層，升冪
        members = terrains[t_ntx == v]
        k = int(round(holdout_frac * members.size))
        if k == 0 and members.size >= 2:
            k = 1
        holdout_t.append(rng.permutation(members)[:k])
    holdout_t = np.concatenate(holdout_t) if holdout_t else np.empty(0, np.int64)

    is_holdout = np.isin(hm_row, holdout_t)
    scr_holdout = np.nonzero(is_holdout)[0].astype(np.int64)
    scr_train = np.nonzero(~is_holdout)[0].astype(np.int64)

    # proxy：每塊地形最多 proxy_per_terrain 個，再整體抽 proxy_n
    perm = rng.permutation(scr_train)  # 隨機順序
    t_of = hm_row[perm]
    order = np.argsort(t_of, kind="stable")  # 同地形內保持隨機順序
    perm, t_of = perm[order], t_of[order]
    start = np.r_[0, np.nonzero(np.diff(t_of))[0] + 1]
    rank = np.arange(perm.size) - np.repeat(start, np.diff(np.r_[start, perm.size]))
    cand = perm[rank < proxy_per_terrain]
    if cand.size > proxy_n:
        cand = rng.permutation(cand)[:proxy_n]
    proxy_train = np.sort(cand).astype(np.int64)

    out = {
        "version": SPLIT_VERSION,
        "params": {"holdout_frac": holdout_frac, "proxy_n": proxy_n,
                   "proxy_per_terrain": proxy_per_terrain, "seed": seed,
                   "n_samples": int(n), "n_terrains": int(terrains.size)},
        "scr_holdout": scr_holdout,
        "scr_train": scr_train,
        "proxy_train": proxy_train,
    }
    out["stats"] = {k: _stats(hm_row, out[k]) for k in SUBSETS}
    return out


def save_splits(splits: dict, path) -> None:
    obj = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in splits.items()}
    os.makedirs(os.path.dirname(os.fspath(path)) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, separators=(",", ":"))


def load_splits(path) -> dict:
    with open(path) as f:
        obj = json.load(f)
    if obj.get("version") != SPLIT_VERSION:
        raise ValueError(f"不支援的 splits 版本 {obj.get('version')}")
    for k in ALL_SUBSETS:
        if k in obj:
            obj[k] = np.asarray(obj[k], dtype=np.int64)
        elif k in SUBSETS:
            raise KeyError(f"切分檔缺少 {k}")
    return obj


def get_rows(splits: dict, name: str, store=None) -> np.ndarray:
    """取子集的列號。"official_val" 需要傳入 val 的 store，回傳全部列。"""
    if name == "official_val":
        if store is None:
            raise ValueError("official_val 需要 store_val")
        return np.arange(len(store), dtype=np.int64)
    if name not in ALL_SUBSETS:
        raise KeyError(f"未知子集 {name!r}，可用 {ALL_SUBSETS + ('official_val',)}")
    if name not in splits:
        raise KeyError(f"這份切分檔沒有子集 {name!r}（用 tools/make_splits.py --add-natural-proxies 新增）")
    return splits[name]


# ---------------------------------------------------------------- 只靠 index 產生切分
class IndexOnly:
    """只有 index 的假 store（本機沒有 train 的大陣列時用）。``make_splits`` 只讀 ``.index``。"""

    def __init__(self, index: dict):
        self.index = index

    def __len__(self) -> int:
        return len(self.index["hm_row"])


def read_index_csv(path) -> dict:
    """讀官方 ``{split}_index.csv``，只取切分需要的欄位（hm_row、sample_id、tx_row、tx_col、n_tx），
    與 ``ArrayStore`` 的 index 同型別（n_tx 由 hm_row 出現次數算出）。"""
    import csv

    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"{path} 是空的")
    for need in ("sample_id", "hm_row", "tx_row", "tx_col"):
        if need not in rows[0]:
            raise KeyError(f"{path} 缺欄位 {need}；實際欄位 {list(rows[0])}")
    idx = {"sample_id": np.asarray([r["sample_id"] for r in rows], dtype=str)}
    for c in ("hm_row", "tx_row", "tx_col"):
        idx[c] = np.asarray([r[c] for r in rows], dtype=np.int64)
    idx["n_tx"] = np.bincount(idx["hm_row"])[idx["hm_row"]].astype(np.int64)
    return idx


def make_splits_from_index(index: dict, **kw) -> dict:
    """``make_splits`` 的只吃 index 版本；結果與傳完整 store 時完全相同。"""
    return make_splits(IndexOnly(index), **kw)


# ---------------------------------------------------------------- 只新增子集（不重切）
def derive_seed(base: int, tag: int) -> int:
    """由基礎種子與一個整數標籤衍生出固定的新種子（寫進 params，之後只讀檔不重算）。"""
    return int(np.random.SeedSequence([int(base), int(tag)]).generate_state(1, dtype=np.uint32)[0])


def subset_sha256(rows) -> str:
    """子集內容的雜湊（int64 小端位元組），用來驗證既有子集在新增前後逐一相同。"""
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(np.asarray(rows), dtype="<i8").tobytes()).hexdigest()


def subset_stats_full(hm_row: np.ndarray, n_tx: np.ndarray, rows: np.ndarray) -> dict:
    """樣本數、地形數、51 發射器（n_tx > 1）的樣本數與比例、地形數。"""
    rows = np.asarray(rows, dtype=np.int64)
    multi = n_tx[rows] > 1
    n = int(rows.size)
    return {"n_terrains": int(np.unique(hm_row[rows]).size), "n_samples": n,
            "n_multi_samples": int(multi.sum()), "frac_multi_samples": (float(multi.mean()) if n else 0.0),
            "n_multi_terrains": int(np.unique(hm_row[rows][multi]).size)}


def add_natural_proxies(splits: dict, index: dict, n_small: int = 4000, n_big: int = 8000) -> dict:
    """在既有切分上新增 proxy_nat 與 proxy_nat8k（不改動既有的任何子集）。

    - proxy_nat：從 scr_train 的樣本中均勻隨機抽 n_small 個（不限每塊地形幾個）。
    - proxy_nat8k：proxy_nat 的全部樣本，再從 scr_train 的其餘樣本均勻隨機補到 n_big 個
      （等於從 scr_train 均勻抽 n_big 個，且包含 proxy_nat）。
    - 種子由 params["seed"] 衍生並寫進 params（proxy_nat_seed、proxy_nat8k_seed）。
    - 回傳新的 splits dict（既有子集的陣列物件原樣保留）；stats 與 params["subset_sha256"] 一併更新。
    """
    if n_big <= n_small:
        raise ValueError("n_big 必須大於 n_small")
    hm_row = np.asarray(index["hm_row"], dtype=np.int64)
    n_tx = np.asarray(index["n_tx"], dtype=np.int64)
    p = splits["params"]
    if p.get("n_samples") != hm_row.size:
        raise ValueError(f"切分檔是 {p.get('n_samples')} 個樣本，index 有 {hm_row.size} 個，對不上")
    pool = np.asarray(splits["scr_train"], dtype=np.int64)
    if n_big > pool.size:
        raise ValueError(f"scr_train 只有 {pool.size} 個樣本，不夠抽 {n_big}")
    base = int(p["seed"])
    seed_small, seed_big = derive_seed(base, 1), derive_seed(base, 2)
    nat = np.sort(np.random.default_rng(seed_small).choice(pool, size=n_small, replace=False)).astype(np.int64)
    rest = np.setdiff1d(pool, nat)
    more = np.random.default_rng(seed_big).choice(rest, size=n_big - n_small, replace=False)
    nat8k = np.sort(np.r_[nat, more]).astype(np.int64)

    out = dict(splits)
    out["proxy_nat"], out["proxy_nat8k"] = nat, nat8k
    params = dict(p)
    params.update({"proxy_nat_n": int(n_small), "proxy_nat8k_n": int(n_big), "proxy_nat_seed": seed_small,
                   "proxy_nat8k_seed": seed_big, "proxy_nat_derived_from_seed": base})
    params["subset_sha256"] = {k: subset_sha256(out[k]) for k in ALL_SUBSETS}
    out["params"] = params
    out["stats"] = {k: subset_stats_full(hm_row, n_tx, out[k]) for k in ALL_SUBSETS}
    return out
