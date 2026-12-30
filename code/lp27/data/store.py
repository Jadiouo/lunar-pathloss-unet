"""ArrayStore：用 mmap 開官方合併陣列（規格 3.2）。

支援的 layout（自動辨識，與官方 lunar_dataset.py 同名）：
    flat-arrays    root/{split}_index.csv, root/{split}_hm.npy, ...   （Kaggle）
    nested-arrays  root/{split}/index.csv, root/{split}/hm.npy, ...
    per-file       root/{split}/index.csv -> 逐檔 .npy                  （辨識但不支援，會 raise）

圖的大小從 hm 陣列的形狀推得，不寫死 256。
"""
from __future__ import annotations

import csv
import json
import os
from typing import Optional

import numpy as np

from .batch import BANDS

SPLITS = ("train", "val", "test")
_INT_COLS = ("terrain_id", "tx_index", "tx_row", "tx_col", "hm_row")


class ArrayStore:
    """一個 split 的唯讀資料倉。

    index : dict[str, np.ndarray]，欄位為 csv 所有欄位（sample_id、group 為 str 陣列，
            terrain_id、tx_index、tx_row、tx_col、hm_row 為 int64）外加 n_tx（int64，
            由 hm_row 出現次數算出）。
    """

    def __init__(self, root, split: str):
        if split not in SPLITS:
            raise ValueError(f"split 必須是 {SPLITS}，拿到 {split!r}")
        self.root = os.fspath(root)
        self.split = split
        self.layout, index_path, self._dir = self._resolve()
        if self.layout == "per-file":
            raise NotImplementedError(
                f"{self.root} 是 per-file layout；ArrayStore 只支援 flat-arrays 與 nested-arrays")
        with open(os.path.join(self.root, "metadata.json")) as f:
            self.metadata: dict = json.load(f)
        self.index = self._read_index(index_path)
        self._n = len(self.index["sample_id"])
        self._mm: dict[str, np.ndarray] = {}

        hm = self._arr("hm")
        if hm.ndim != 3:
            raise ValueError(f"hm 陣列應為 (n_terrain, H, W)，拿到 {hm.shape}")
        self.n_hm = int(hm.shape[0])
        self.hw = (int(hm.shape[1]), int(hm.shape[2]))
        if self._n and int(self.index["hm_row"].max()) >= self.n_hm:
            raise ValueError("index 的 hm_row 超出 hm 陣列範圍")

        self.has_targets = all(self._path(f"pl{b}") is not None and self._path(f"mask{b}") is not None
                               for b in BANDS) and split != "test"
        if self.has_targets:
            for b in BANDS:
                for field in (f"pl{b}", f"mask{b}"):
                    if self._arr(field).shape[0] != self._n:
                        raise ValueError(f"{field} 的列數與 index 不一致")

    # ------------------------------------------------------------ 檔案

    def _resolve(self):
        flat = os.path.join(self.root, f"{self.split}_index.csv")
        if os.path.exists(flat):
            return "flat-arrays", flat, self.root
        nested = os.path.join(self.root, self.split, "index.csv")
        if os.path.exists(nested):
            d = os.path.join(self.root, self.split)
            layout = "nested-arrays" if os.path.exists(os.path.join(d, "hm.npy")) else "per-file"
            return layout, nested, d
        raise FileNotFoundError(
            f"在 {self.root} 找不到 split={self.split!r} 的 index（找過 {self.split}_index.csv、"
            f"{self.split}/index.csv）")

    def _path(self, field: str) -> Optional[str]:
        name = f"{self.split}_{field}.npy" if self.layout == "flat-arrays" else f"{field}.npy"
        p = os.path.join(self._dir, name)
        return p if os.path.exists(p) else None

    def _arr(self, field: str) -> np.ndarray:
        if field not in self._mm:
            p = self._path(field)
            if p is None:
                raise FileNotFoundError(f"{self.split} 沒有 {field}.npy")
            self._mm[field] = np.load(p, mmap_mode="r")
        return self._mm[field]

    def _read_index(self, path: str) -> dict:
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise RuntimeError(f"{path} 是空的")
        cols = list(rows[0].keys())
        for need in ("sample_id", "hm_row", "tx_row", "tx_col"):
            if need not in cols:
                raise KeyError(f"{path} 缺欄位 {need}；實際欄位 {cols}")
        idx = {}
        for c in cols:
            vals = [r[c] for r in rows]
            idx[c] = np.asarray(vals, dtype=np.int64) if c in _INT_COLS else np.asarray(vals, dtype=str)
        hm_row = idx["hm_row"]
        idx["n_tx"] = np.bincount(hm_row)[hm_row].astype(np.int64)
        return idx

    # ------------------------------------------------------------ 介面

    def __len__(self) -> int:
        return self._n

    @property
    def hm_range(self) -> tuple[float, float]:
        lo, hi = self.metadata["heightmap_range_m"]
        return float(lo), float(hi)

    @property
    def pl_range(self) -> tuple[float, float]:
        lo, hi = self.metadata["pathloss_range_db"]
        return float(lo), float(hi)

    def get(self, rows) -> dict:
        """取一批。回傳（形狀與 Batch 一致，B = len(rows)）：

        hm (B,1,H,W) float32；tx_rc (B,2) int64；pl (B,2,H,W) float32 通道 [415,58]；
        mask (B,2,H,W) bool；hm_row / n_tx / row (B,) int64。
        測試集沒有目標，pl 與 mask 為 None。同一塊地形的 hm 只讀一次。
        """
        rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        if rows.size and (rows.min() < 0 or rows.max() >= self._n):
            raise IndexError("rows 超出範圍")
        H, W = self.hw
        hm_row = self.index["hm_row"][rows]
        uniq, inv = np.unique(hm_row, return_inverse=True)
        hm = np.asarray(self._arr("hm")[uniq], dtype=np.float32)[inv].reshape(len(rows), 1, H, W)
        out = {
            "hm": hm,
            "tx_rc": np.stack([self.index["tx_row"][rows], self.index["tx_col"][rows]], axis=1),
            "pl": None,
            "mask": None,
            "hm_row": hm_row,
            "n_tx": self.index["n_tx"][rows],
            "row": rows.copy(),
        }
        if self.has_targets:
            order = np.argsort(rows, kind="stable")  # 依序讀 mmap，再還原順序
            inv_order = np.empty_like(order)
            inv_order[order] = np.arange(len(order))
            srows = rows[order]
            pl = np.empty((len(rows), len(BANDS), H, W), np.float32)
            mask = np.empty((len(rows), len(BANDS), H, W), bool)
            for j, b in enumerate(BANDS):
                pl[:, j] = np.asarray(self._arr(f"pl{b}")[srows], dtype=np.float32)[inv_order]
                packed = np.asarray(self._arr(f"mask{b}")[srows])
                bits = np.unpackbits(packed, axis=1, count=H * W)
                mask[:, j] = bits.reshape(-1, H, W).astype(bool)[inv_order]
            out["pl"], out["mask"] = pl, mask
        return out

    def advise(self, rows) -> int:
        """對這些列需要的資料（高度圖：該列的地形；目標與遮罩：該列）下 ``posix_fadvise(WILLNEED)``（連續的列合併成一段），
        讓核心非同步預讀。只影響讀檔時機，不影響讀到的值。回傳下了幾次提示（沒有 posix_fadvise 回 0）。"""
        if not hasattr(os, "posix_fadvise"):
            return 0
        rows = np.unique(np.asarray(rows, dtype=np.int64).reshape(-1))
        if rows.size == 0:
            return 0
        fields = {"hm": np.unique(self.index["hm_row"][rows])}
        if self.has_targets:
            for b in BANDS:
                fields[f"pl{b}"] = rows
                fields[f"mask{b}"] = rows
        fds = self.__dict__.setdefault("_fd", {})
        n_calls = 0
        for field, idx in fields.items():
            mm = self._arr(field)
            rec = int(np.prod(mm.shape[1:])) * mm.dtype.itemsize
            brk = np.nonzero(np.diff(idx) > 1)[0] + 1
            starts, ends = np.concatenate([[0], brk]), np.concatenate([brk, [idx.size]])
            if field not in fds:
                fds[field] = os.open(self._path(field), os.O_RDONLY)
            for a, b_ in zip(starts, ends):
                try:
                    os.posix_fadvise(fds[field], int(mm.offset) + int(idx[a]) * rec, (int(idx[b_ - 1]) - int(idx[a]) + 1) * rec,
                                     os.POSIX_FADV_WILLNEED)
                    n_calls += 1
                except OSError:
                    return n_calls
        return n_calls

    # mmap 不能 pickle；跨程序傳遞時丟掉，用到再重開（共用 OS 頁面快取）
    def __getstate__(self):
        d = self.__dict__.copy()
        d["_mm"] = {}
        d["_fd"] = {}
        return d
