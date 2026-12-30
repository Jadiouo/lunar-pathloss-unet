"""train / evaluate / infer 共用的引擎：資料載入、降解析度、特徵與模型的前向、評估迴圈、checkpoint 讀寫。

重點約定（改這裡會同時影響三支程式，所以集中在一處）：

- 解析度：``data.resolution`` 可以是陣列的原生邊長，或原生邊長的因數分之一（256 -> 128，factor = 2）。
  降解析度在**增強與特徵之前**做：高度與目標用 factor×factor 平均，mask 用「整塊都有效才有效」，
  發射器座標整除 factor；特徵程式的 ``pixel_size`` 設成 factor 公尺。
- 順序：取批次 -> （訓練時）D4 增強 -> 特徵（fp32，不在 autocast 裡；名稱可混用 features 與 features_extra，
  走 ``featureset``）-> 骨幹（fp16 autocast，channels_last）-> head（fp32；``lp27/heads.py``）-> 正規化空間的預測。
  loss 在正規化空間算，指標先還原成 dB 再算。head 需要的特徵（``head.needs``）和模型輸入一起算（同一次射線核心、
  同樣的 D4、同一份快取），以 ``aux`` dict 傳給 head；模型輸入只取 ``features`` 那幾個通道。
- band_cond：一個樣本展開成兩筆（B -> 2B；前 B 筆是 415、旗標 0，後 B 筆是 58、旗標 1），
  前向結束後再拼回 (B,2,H,W)，所以指標與逐樣本誤差的程式不必知道有這件事。
- 資料載入模式：gpu（整份搬上 GPU）、ram（整份讀進記憶體）、mmap（背景執行緒從 mmap 組批次）。
  不使用多程序 DataLoader。
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
import os
import queue
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F

from . import featcache
from .sharedfeat import SharedFeatures
from .config import BANDS, Config, from_dict
from .data.batch import Batch, batch_from_arrays, d4_apply, d4_augment, d4_invert, d4_tx_rc
from .data.splits import ALL_SUBSETS, EXTRA_SUBSETS, SUBSETS, get_rows
from .data.store import ArrayStore
from .featcache import DiskFeatures
from .features import tx_floor_next
from .featureset import (ALL_FEATURES, compute_features, d4_scalar_features, feature_channels,
                         feature_offsets)
from .heads import Head, build_head, raw_channels
from .learned_feats import build_learned, learned_channels, learned_needs, normalize_specs
from .losses import compute_loss, region_active, region_pixel_weight
from .metrics import BandRMSE, GroupedRMSE, PerSample, boundary_band, distance_bins
from .models.build import (TargetNorm, build_model, count_params, model_in_channels, n_out_channels,
                           uses_band_cond)

DIST_EDGES_M = (25.0, 50.0, 100.0, 150.0)      # 距離分段（公尺）：<25、25-50、50-100、100-150、>=150
BOUNDARY_WIDTH_PX = 3                          # LOS 邊界帶寬度（原生像素；降解析度時換成目前像素）


def boundary_width_px(pixel_size: float) -> int:
    """LOS 邊界帶寬度（目前解析度的像素數）。評估分組（``eval_loop``）與訓練的區域加權（``loss.region_*``）共用這一個算式，
    所以兩邊的 ``los_boundary`` 區域一定相同。"""
    return max(1, int(round(BOUNDARY_WIDTH_PX / pixel_size)))
CKPT_VERSION = 1


class DataError(RuntimeError):
    """資料對不齊、切分與資料不符、記憶體放不下等，訊息要讓人看得出原因。"""


# ============================================================================ 路徑與 store
def resolve_data_root(path) -> str:
    """路徑下找不到 train/val/test 的 index 時，往下找最多 3 層（Kaggle 的掛載點在不同映像版本可能不同）。"""
    path = os.fspath(path)

    def has(d):
        return any(os.path.exists(os.path.join(d, n)) for n in
                   ("train_index.csv", "val_index.csv", "test_index.csv", "train/index.csv", "val/index.csv",
                    "test/index.csv"))

    if has(path):
        return path
    if os.path.isdir(path):
        for base, dirs, _files in os.walk(path):
            depth = base[len(path):].count(os.sep)
            if has(base):
                print(f"[data] {path} 底下沒有 index；改用 {base}", flush=True)
                return base
            if depth >= 3:
                dirs[:] = []
    raise DataError(f"在 {path} 找不到資料（要有 train_index.csv 等檔案，也找過往下 3 層）。"
                    f"目錄內容：{sorted(os.listdir(path))[:20] if os.path.isdir(path) else '（路徑不存在）'}")


# 合成訓練集（最終提交用，config.FINAL_TRAIN_SUBSETS）：名字 -> 依序接起來的各部分。scr_train + scr_holdout 剛好是官方 train 全部。
COMPOSITE_TRAIN = {"train_plus_val": ("scr_train", "scr_holdout", "official_val")}


def train_parts(name: str) -> list[str]:
    """訓練子集名稱 -> 實際要讀的子集清單（一般子集就是它自己；合成的見 ``COMPOSITE_TRAIN``）。"""
    return list(COMPOSITE_TRAIN.get(name, (name,)))


def split_of(name: str) -> str:
    """子集名稱對應到哪一個 split 的 store。"""
    if name == "official_val":
        return "val"
    if name in ALL_SUBSETS:
        return "train"
    raise KeyError(f"未知子集 {name!r}，可用 {ALL_SUBSETS + ('official_val',)}")


class Stores:
    """惰性開啟 ArrayStore（只開需要的 split）。"""

    def __init__(self, root):
        self.root = resolve_data_root(root)
        self._s: dict[str, ArrayStore] = {}

    def get(self, split: str) -> ArrayStore:
        if split not in self._s:
            self._s[split] = ArrayStore(self.root, split)
        return self._s[split]

    def any(self) -> ArrayStore:
        for sp in ("train", "val", "test"):
            try:
                return self.get(sp)
            except FileNotFoundError:
                continue
        raise DataError(f"{self.root} 沒有任何 split")


def check_splits(splits: dict, store_train: ArrayStore) -> None:
    """切分檔必須和手上的 train index 對得上；對不上就是資料版本錯了，不能默默訓練。"""
    p = splits.get("params", {})
    if p.get("n_samples") != len(store_train) or p.get("n_terrains") != int(np.unique(store_train.index["hm_row"]).size):
        raise DataError(
            f"切分檔與資料不符：切分檔是 {p.get('n_samples')} 個樣本／{p.get('n_terrains')} 塊地形，"
            f"資料是 {len(store_train)} 個樣本／{int(np.unique(store_train.index['hm_row']).size)} 塊地形")
    hm_row = store_train.index["hm_row"]
    for k in SUBSETS:
        rows = splits[k]
        if rows.size and (rows.min() < 0 or rows.max() >= len(store_train)):
            raise DataError(f"切分檔的 {k} 有超出範圍的列號")
        st = splits.get("stats", {}).get(k)
        got = {"n_terrains": int(np.unique(hm_row[rows]).size), "n_samples": int(rows.size)}
        if st is not None and {x: st.get(x) for x in got} != got:      # stats 另有 51 發射器的樣本數等欄位，只比這兩個
            raise DataError(f"切分檔的 {k} 統計 {st} 與依資料重算的 {got} 不同（index 的順序或內容變了？）")
    if set(hm_row[splits["scr_holdout"]].tolist()) & set(hm_row[splits["scr_train"]].tolist()):
        raise DataError("scr_holdout 與 scr_train 有同一塊地形（洩漏）")
    if not np.isin(splits["proxy_train"], splits["scr_train"]).all():
        raise DataError("proxy_train 不在 scr_train 內")
    for k in EXTRA_SUBSETS:                 # 新增的子集（舊切分檔可以沒有）
        if k not in splits:
            continue
        rows = splits[k]
        if rows.size and (rows.min() < 0 or rows.max() >= len(store_train)):
            raise DataError(f"切分檔的 {k} 有超出範圍的列號")
        st = splits.get("stats", {}).get(k)
        got = {"n_terrains": int(np.unique(hm_row[rows]).size), "n_samples": int(rows.size)}
        if st is not None and {x: st.get(x) for x in got} != got:
            raise DataError(f"切分檔的 {k} 統計 {st} 與依資料重算的 {got} 不同")
        if not np.isin(rows, splits["scr_train"]).all():
            raise DataError(f"{k} 不在 scr_train 內")
    if "proxy_nat" in splits and "proxy_nat8k" in splits and not np.isin(splits["proxy_nat"], splits["proxy_nat8k"]).all():
        raise DataError("proxy_nat8k 沒有包含 proxy_nat 的全部樣本")


def subset_rows(name: str, splits: Optional[dict], stores: Stores, limit: int = 0) -> tuple[ArrayStore, np.ndarray]:
    store = stores.get(split_of(name))
    if name == "official_val":
        rows = get_rows(splits or {}, name, store)
    else:
        if splits is None:
            raise DataError(f"子集 {name} 需要切分檔（--splits）")
        if name not in splits:
            raise DataError(f"切分檔沒有子集 {name}（用 tools/make_splits.py --add-natural-proxies 新增）")
        rows = splits[name]
    if limit and limit > 0:
        rows = rows[:limit]
    return store, np.asarray(rows, dtype=np.int64)


# ============================================================================ 解析度
def resolution_factor(native: int, res: int) -> int:
    if res > native or native % res != 0:
        raise DataError(f"data.resolution={res} 不適用於原生邊長 {native} 的資料：只能是 {native} 的因數"
                        f"（例如 {native}、{native // 2}）")
    return native // res


def downsample_batch(b: Batch, f: int) -> Batch:
    """高度、目標：f×f 平均；mask：f×f 全部有效才有效；發射器座標整除 f。"""
    if f == 1:
        return b
    hm = F.avg_pool2d(b.hm, f)
    pl = None if b.pl is None else F.avg_pool2d(b.pl, f)
    mask = None
    if b.mask is not None:
        mask = F.max_pool2d((~b.mask).to(torch.float32), f) == 0
    return replace(b, hm=hm, pl=pl, mask=mask, tx_rc=torch.div(b.tx_rc, f, rounding_mode="floor"))


# ============================================================================ 資料集
def _est_bytes(n_samples: int, n_terrains: int, hw: tuple[int, int], f: int, targets: bool = True) -> int:
    h, w = hw[0] // f, hw[1] // f
    per = (2 * h * w * (2 if f == 1 else 4) + 2 * h * w) if targets else 0
    return n_samples * per + n_terrains * h * w * 4


class PreloadedData:
    """整份讀進 device（gpu 模式）或記憶體（ram 模式）。高度圖每塊地形只存一份。"""

    threaded = False

    def __init__(self, store: ArrayStore, rows: np.ndarray, factor: int, device: torch.device, name: str = "",
                 chunk: int = 128):
        self.name, self.factor, self.rows = name, factor, np.asarray(rows, dtype=np.int64)
        self.n = len(self.rows)
        self.terrain_id = store.index.get("terrain_id")      # 整個 split 的陣列，用 batch.row 索引（可能沒有）
        self.store_device = device
        H, W = store.hw
        h, w = H // factor, W // factor
        self.hw = (h, w)
        hm_rows = store.index["hm_row"][self.rows]
        uniq, inv = np.unique(hm_rows, return_inverse=True)
        self.n_terrains = int(uniq.size)
        dt = torch.float16 if factor == 1 else torch.float32     # 原始目標本來就是 float16
        self.hm_u = torch.empty((uniq.size, 1, h, w), dtype=torch.float32, device=device)
        self.has_targets = store.has_targets
        if self.has_targets:
            self.pl = torch.empty((self.n, 2, h, w), dtype=dt, device=device)
            self.mask = torch.empty((self.n, 2, h, w), dtype=torch.bool, device=device)
        filled = np.zeros(uniq.size, bool)
        tx, hmr, ntx = [], [], []
        for s in range(0, self.n, chunk):
            e = min(s + chunk, self.n)
            b = downsample_batch(batch_from_arrays(store.get(self.rows[s:e])), factor)
            us = inv[s:e]
            new = ~filled[us]
            if new.any():
                uu, first = np.unique(us[new], return_index=True)
                src = np.nonzero(new)[0][first]
                self.hm_u[torch.as_tensor(uu, device=device)] = b.hm[torch.as_tensor(src)].to(device)
                filled[uu] = True
            if self.has_targets:
                self.pl[s:e] = b.pl.to(device=device, dtype=dt)
                self.mask[s:e] = b.mask.to(device)
            tx.append(b.tx_rc); hmr.append(b.hm_row); ntx.append(b.n_tx)
        self.hm_idx = torch.as_tensor(inv, dtype=torch.long, device=device)
        self.tx_rc = torch.cat(tx).to(device) if tx else torch.zeros((0, 2), dtype=torch.long, device=device)
        self.hm_row = torch.cat(hmr).to(device) if hmr else torch.zeros(0, dtype=torch.long, device=device)
        self.n_tx = torch.cat(ntx).to(device) if ntx else torch.zeros(0, dtype=torch.long, device=device)
        self.row_t = torch.as_tensor(self.rows, device=device)

    def fetch(self, pos: np.ndarray) -> Batch:
        p = torch.as_tensor(np.asarray(pos), dtype=torch.long, device=self.store_device)
        return Batch(hm=self.hm_u[self.hm_idx[p]], tx_rc=self.tx_rc[p],
                     pl=self.pl[p].float() if self.has_targets else None,
                     mask=self.mask[p] if self.has_targets else None,
                     hm_row=self.hm_row[p], n_tx=self.n_tx[p], row=self.row_t[p])

    def finish(self, b: Batch, device: torch.device) -> Batch:
        return b if b.device == device else b.to(device)


class MmapData:
    """不預載：每個 batch 從 mmap 讀（在背景執行緒），主執行緒再搬到 device 並降解析度。"""

    threaded = True

    def __init__(self, store: ArrayStore, rows: np.ndarray, factor: int, name: str = ""):
        self.store, self.rows, self.factor, self.name = store, np.asarray(rows, dtype=np.int64), factor, name
        self.n = len(self.rows)
        self.terrain_id = store.index.get("terrain_id")
        H, W = store.hw
        self.hw = (H // factor, W // factor)
        self.n_terrains = int(np.unique(store.index["hm_row"][self.rows]).size)
        self.has_targets = store.has_targets

    def fetch(self, pos: np.ndarray) -> Batch:
        return batch_from_arrays(self.store.get(self.rows[np.asarray(pos)]))

    def advise(self, pos: np.ndarray) -> int:
        """預讀提示：這些位置對應的高度圖、目標、遮罩（見 ``ArrayStore.advise``）。"""
        return self.store.advise(self.rows[np.asarray(pos)])

    def finish(self, b: Batch, device: torch.device) -> Batch:
        return downsample_batch(b.to(device), self.factor)


class ConcatData:
    """把幾個資料物件（各自一個 split 的一個子集，同一種載入模式）依序接成一個訓練集：位置 0..n-1 = 各部分依序接起來。
    介面與 ``PreloadedData`` / ``MmapData`` 相同（``fetch``、``finish``、``advise``、``n``、``hw``、``rows`` …），訓練迴圈與
    特徵快取不必知道它是拼出來的。``row``（批次裡的 split 內列號，GPU 特徵快取用它查表）與 ``hm_row`` 在不同 split 之間會撞號
    （train 的第 5 列與 val 的第 5 列是不同樣本），所以後面來的 split 的 ``row`` / ``hm_row`` 各加上前面 split 的總列數／地形數；
    同一個 split 的幾個部分互不重疊，不加偏移。``terrain_id`` 設成 None（逐樣本評估才用，合成訓練集不評估）。

    parts：[(資料物件, ArrayStore, rows)]；每個 split 只會有一個 store 物件（``Stores`` 保證）。"""

    def __init__(self, parts: list, name: str = ""):
        if not parts:
            raise ValueError("ConcatData 至少要一個部分")
        self.parts = [p for p, _, _ in parts]
        self.name = name
        d0 = self.parts[0]
        for d in self.parts[1:]:
            if d.hw != d0.hw or d.factor != d0.factor or d.threaded != d0.threaded:
                raise DataError("ConcatData 的各部分解析度或載入模式不同")
        self.factor, self.hw, self.threaded = d0.factor, d0.hw, d0.threaded
        if hasattr(d0, "store_device"):
            self.store_device = d0.store_device
        self.has_targets = all(d.has_targets for d in self.parts)
        self.terrain_id = None
        sizes = [int(d.n) for d in self.parts]
        self.bounds = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        self.n = int(self.bounds[-1])
        seen: list = []                                  # 已經出現過的 store（依序）；每個新 store 的偏移 = 前面各 store 的總和
        row_off, hm_off, row_base, hm_base = [], [], 0, 0
        for _, store, _ in parts:
            if not any(store is s for s in seen):
                if seen:
                    row_base += len(seen[-1])
                    hm_base += int(seen[-1].n_hm)
                seen.append(store)
            row_off.append(row_base)
            hm_off.append(hm_base)
        self.row_off, self.hm_off = row_off, hm_off
        self.rows = np.concatenate([np.asarray(r, dtype=np.int64) + o for (_, _, r), o in zip(parts, row_off)])
        hm_all = np.concatenate([np.asarray(s.index["hm_row"])[np.asarray(r, dtype=np.int64)] + o
                                 for (_, s, r), o in zip(parts, hm_off)])
        self.n_terrains = int(np.unique(hm_all).size)

    def _split(self, pos: np.ndarray):
        """位置 -> [(部分編號, 該部分內的位置, 在 pos 裡的索引)]（沒有用到的部分略過）。"""
        pos = np.asarray(pos, dtype=np.int64).reshape(-1)
        if pos.size and (pos.min() < 0 or pos.max() >= self.n):
            raise IndexError("位置超出範圍")
        which = np.searchsorted(self.bounds, pos, side="right") - 1
        out = []
        for i in range(len(self.parts)):
            sel = np.nonzero(which == i)[0]
            if sel.size:
                out.append((i, pos[sel] - self.bounds[i], sel))
        return out

    def fetch(self, pos: np.ndarray) -> Batch:
        groups = self._split(pos)
        bs, order = [], []
        for i, local, sel in groups:
            b = self.parts[i].fetch(local)
            if self.row_off[i] or self.hm_off[i]:
                b = replace(b, row=b.row + int(self.row_off[i]), hm_row=b.hm_row + int(self.hm_off[i]))
            bs.append(b)
            order.append(sel)
        if len(bs) == 1:
            return bs[0]
        b = Batch.cat(bs)
        inv = np.argsort(np.concatenate(order), kind="stable")          # 還原成呼叫端要的順序
        return b[torch.as_tensor(inv, dtype=torch.long, device=b.hm.device)]

    def finish(self, b: Batch, device: torch.device) -> Batch:
        return self.parts[0].finish(b, device)

    def advise(self, pos: np.ndarray) -> int:
        n = 0
        for i, local, _ in self._split(pos):
            if hasattr(self.parts[i], "advise"):
                n += self.parts[i].advise(local)
        return n


def resolve_preload(mode: str, device: torch.device, est_bytes: int) -> str:
    if mode == "off":
        return "mmap"
    if mode == "auto":
        if device.type == "cuda" and est_bytes <= 6 * 2 ** 30:
            return "gpu"
        return "ram" if est_bytes <= 3 * 2 ** 30 else "mmap"
    return mode


def build_data(store: ArrayStore, rows: np.ndarray, factor: int, mode: str, device: torch.device, name: str = ""):
    if mode == "mmap":
        return MmapData(store, rows, factor, name)
    dev = device if (mode == "gpu") else torch.device("cpu")
    return PreloadedData(store, rows, factor, dev, name)


def make_plan(n: int, batch_size: int, order: Optional[np.ndarray] = None, drop_single: bool = False) -> list[np.ndarray]:
    order = np.arange(n) if order is None else order
    plan = [order[s:s + batch_size] for s in range(0, n, batch_size)]
    if drop_single and plan and len(plan[-1]) == 1 and len(plan) > 1:
        plan = plan[:-1]          # BatchNorm 在 batch=1 的訓練模式會報錯
    return plan


def iter_batches(data, plan: list[np.ndarray], device: torch.device, prefetch: int = 3,
                 feats: Optional[DiskFeatures] = None, advise_ahead: int = 0, readers: int = 1,
                 io_stats: Optional[dict] = None):
    """依 plan 逐批產生 device 上的 Batch；mmap 模式用背景執行緒預取。
    feats（磁碟特徵快取）：背景執行緒另外從 memmap 讀出這批樣本的快取特徵（float16），附在 ``batch.cached``。
    資料本身在 GPU（非 threaded）時，背景執行緒只讀檔，批次仍由主執行緒取（GPU 操作不放在背景執行緒）。
    advise_ahead > 0：讀第 j 批之前，先對第 j+1..j+advise_ahead 批會用到的樣本（合併成連續區段）對磁碟特徵快取檔與 mmap 資料
    （高度圖、目標、遮罩；``data.advise``）下 ``posix_fadvise(WILLNEED)``，讓核心非同步預讀。
    readers > 1：用執行緒池同時讀 readers 批（依序交出，順序與內容和 readers=1 完全相同），讓磁碟的佇列深度 > 1。
    這兩者都只影響讀檔的時機，不影響讀到的值與批次順序。
    io_stats（可選的 dict）：累計 ``batches``（交出的批數）與 ``ready``（主執行緒來取時下一批已經讀好、不必等的批數）。"""
    if not data.threaded and feats is None:
        for pos in plan:
            yield data.finish(data.fetch(pos), device)
        return
    do_adv = advise_ahead > 0 and (feats is not None or (data.threaded and hasattr(data, "advise")))
    adv = {"n": 0}                                    # 已經下過預讀提示的批次數

    def advise_upto(j: int) -> None:
        if not do_adv:
            return
        hi = min(len(plan), j + 1 + advise_ahead)
        if hi > adv["n"]:
            p = np.concatenate([np.asarray(x) for x in plan[adv["n"]:hi]])
            adv["n"] = hi
            if feats is not None:
                feats.advise(p)
            if data.threaded and hasattr(data, "advise"):
                data.advise(p)

    def read_one(pos):
        return (data.fetch(pos) if data.threaded else None), (None if feats is None else feats.read(pos))

    def count(ready: bool) -> None:
        if io_stats is not None:
            io_stats["batches"] = io_stats.get("batches", 0) + 1
            io_stats["ready"] = io_stats.get("ready", 0) + int(ready)

    def emit(pos, raw, arr):
        b = data.finish(raw if data.threaded else data.fetch(pos), device)
        return b if arr is None else replace(b, cached=arr.to(device))

    if readers > 1:
        ex = ThreadPoolExecutor(max_workers=int(readers), thread_name_prefix="lp27-read")
        pending: deque = deque()
        nxt = 0
        depth = int(readers) + 2

        def submit_more() -> None:
            nonlocal nxt
            while nxt < len(plan) and len(pending) < depth:
                advise_upto(nxt)
                pending.append(ex.submit(read_one, plan[nxt]))
                nxt += 1
        try:
            submit_more()
            for pos in plan:
                fut = pending.popleft()
                count(fut.done())
                try:
                    raw, arr = fut.result()
                except BaseException as e:      # noqa: BLE001
                    raise DataError(f"背景讀資料的執行緒失敗：{e!r}") from e
                submit_more()
                yield emit(pos, raw, arr)
        finally:
            for f in pending:
                f.cancel()
            ex.shutdown(wait=True, cancel_futures=True)
        return

    q: queue.Queue = queue.Queue(maxsize=prefetch)
    stop = threading.Event()

    def put(item) -> bool:
        while not stop.is_set():
            try:
                q.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def work():
        try:
            for j, pos in enumerate(plan):
                advise_upto(j)
                item, arr = read_one(pos)
                if not put((item, arr)):
                    return
            put(None)
        except BaseException as e:      # noqa: BLE001 - 轉交給主執行緒
            put(e)

    th = threading.Thread(target=work, daemon=True)
    th.start()
    pos_iter = iter(plan)
    try:
        while True:
            ready = q.qsize() > 0
            item = q.get()
            if item is None:
                break
            if isinstance(item, BaseException):
                raise DataError(f"背景讀資料的執行緒失敗：{item!r}") from item
            raw, arr = item
            count(ready)
            yield emit(next(pos_iter), raw, arr)
    finally:
        stop.set()
        th.join(timeout=5)


# ============================================================================ 情境（cfg -> 前向所需的一切）
@dataclass
class Ctx:
    cfg: Config
    device: torch.device
    native_hw: tuple
    factor: int
    tn: TargetNorm
    fparams: dict
    n_feat: int
    in_ch: int
    band_idx: list
    los_idx: Optional[int]
    amp_on: bool
    channels_last: bool
    # --- head 擴充點（預設值 = plain head：沒有額外特徵、raw 通道 = 預測通道）
    all_features: list = dataclasses.field(default_factory=list)   # features + head.needs 裡沒有的（快取與計算的單位）
    n_cache: int = 0              # all_features 的通道數（= 特徵快取的通道數）
    feat_offsets: dict = dataclasses.field(default_factory=dict)   # 特徵名 -> 在 all_features 串接結果的起點
    head_needs: list = dataclasses.field(default_factory=list)
    n_raw: int = 0                # 骨幹的輸出通道數
    # --- 可學特徵模組的擴充點（lp27/learned_feats.py；預設值 = 沒有可學特徵）
    n_learned: int = 0            # 可學特徵模組輸出的通道總數（串在 n_feat 個固定特徵之後送進骨幹；in_ch 已包含）
    aux_names: list = dataclasses.field(default_factory=list)   # aux 要放哪些固定特徵圖：head.needs 加可學模組的 needs
    deep_sup: bool = False        # 052：訓練時骨幹多輸出各尺度的預測
    region_bw: int = 0            # 區域加權的邊界帶寬度（目前解析度的像素；= 評估分組的 bw）。只有 loss.region_*_weight != 1 才會用到

    @property
    def res(self) -> int:
        return self.native_hw[0] // self.factor


def make_ctx(cfg: Config, native_hw, device, for_train: bool = False) -> Ctx:
    """for_train=True（只有 train.py 傳）：loss.region_*_weight 有開時，把 ``los`` 補進 ``all_features``（不在 ``cfg.features`` 時
    排在最後，不進模型輸入；和 head.needs 同一次射線核心、同一份特徵快取），訓練才拿得到和評估分組同定義的 LOS 圖。
    評估、evaluate、infer 不傳（預設 False）：特徵清單與沒有這個功能時完全相同。"""
    device = torch.device(device)
    H, W = native_hw
    if H != W:
        raise DataError(f"只支援正方形的圖，拿到 {native_hw}")
    f = resolution_factor(H, cfg.data.resolution)
    fp = dataclasses.asdict(cfg.feature_params)
    fp["pixel_size"] = float(f)
    if f != 1 and (fp.get("tx_z_mode") or "const") != "const":
        raise DataError(f"feature_params.tx_z_mode={fp['tx_z_mode']!r} 只在原生解析度（factor 1）有意義（規則 1、2 是在 256 m 的原始格網上量到的），"
                        f"現在 data.resolution 讓 factor = {f}")
    n_feat = feature_channels(cfg.features)
    head = build_head(cfg)
    needs = list(head.needs)
    lspecs = normalize_specs(cfg.learned_feats)
    lneeds = learned_needs(lspecs)
    n_learned = learned_channels(lspecs)
    extra_need = ["los"] if (for_train and region_active(cfg)) else []         # 區域加權要 LOS 圖（預設 = 不多算）
    all_feats = list(cfg.features) + [n for n in dict.fromkeys(needs + lneeds + extra_need) if n not in cfg.features]
    offs = feature_offsets(all_feats)
    return Ctx(cfg=cfg, device=device, native_hw=(H, W), factor=f, tn=TargetNorm.from_cfg(cfg), fparams=fp,
               n_feat=n_feat, in_ch=model_in_channels(cfg, n_feat + n_learned),
               band_idx=[BANDS.index(b) for b in cfg.bands],
               los_idx=offs.get("los"), amp_on=bool(cfg.amp) and device.type == "cuda",
               channels_last=device.type == "cuda", all_features=all_feats, n_cache=feature_channels(all_feats),
               feat_offsets=offs, head_needs=needs, n_raw=raw_channels(cfg, head), n_learned=n_learned,
               aux_names=list(dict.fromkeys(needs + lneeds)), deep_sup=bool(cfg.model.deep_sup),
               region_bw=boundary_width_px(f))


def make_model(ctx: Ctx) -> torch.nn.Module:
    """骨幹網路（輸出 raw：ctx.n_raw 個通道）。"""
    m = build_model(ctx.cfg, ctx.in_ch, channel_index=feature_offsets(ctx.cfg.features), n_out=ctx.n_raw)
    m = m.to(ctx.device)
    if ctx.channels_last:
        m = m.to(memory_format=torch.channels_last)
    return m


class Net:
    """骨幹 + head。不是 nn.Module：骨幹的 state_dict 鍵維持原樣（checkpoint 的 ``"model"``、權重雜湊不變），
    head 另存（checkpoint 的 ``"head"``）。plain head 沒有參數，所以 optimizer 的參數清單、EMA、存檔內容都和沒有 head 時相同。"""

    def __init__(self, backbone: torch.nn.Module, head: Head, learned: Optional[torch.nn.ModuleList] = None):
        self.backbone, self.head = backbone, head
        self.learned = learned if learned is not None else torch.nn.ModuleList()      # 可學特徵模組（預設沒有）

    def parameters(self):
        yield from self.backbone.parameters()
        yield from self.head.parameters()
        yield from self.learned.parameters()

    def buffers(self):
        yield from self.backbone.buffers()
        yield from self.head.buffers()
        yield from self.learned.buffers()

    def train(self, mode: bool = True) -> "Net":
        self.backbone.train(mode)
        self.head.train(mode)
        self.learned.train(mode)
        return self

    def learned_forward(self, hm: torch.Tensor, tx_rc: torch.Tensor, aux: dict) -> torch.Tensor:
        """所有可學特徵模組的輸出沿通道串接 (B, n_learned, H, W)。"""
        return torch.cat([m(hm, tx_rc, aux) for m in self.learned], dim=1)

    def eval(self) -> "Net":
        return self.train(False)

    def n_params(self, trainable_only: bool = False) -> int:
        return sum(p.numel() for p in self.parameters() if (p.requires_grad or not trainable_only))

    def load_ckpt(self, ck: dict) -> None:
        """載入 checkpoint 的權重（有開 EMA 就用 EMA 的）。"""
        self.backbone.load_state_dict(ckpt_weights(ck))
        self.head.load_state_dict(ckpt_head_weights(ck))
        self.learned.load_state_dict(ckpt_learned_weights(ck))


def make_net(ctx: Ctx) -> Net:
    """骨幹 + head（骨幹先建，亂數流與沒有 head 時相同）。"""
    backbone = make_model(ctx)
    head = build_head(ctx.cfg).to(ctx.device)
    learned = build_learned(ctx.cfg, ctx.fparams).to(ctx.device)         # 最後才建：沒有可學特徵時不吃任何亂數
    return Net(backbone, head, learned)


def autocast(ctx: Ctx):
    return torch.autocast(device_type=ctx.device.type, dtype=torch.float16, enabled=ctx.amp_on)


@torch.no_grad()
def compute_x(ctx: Ctx, batch: Batch) -> torch.Tensor:
    """特徵（fp32，明確關掉 autocast）：``ctx.all_features`` 的串接 = 模型輸入的特徵 + head 額外需要的。
    data.cache_quant=uint8 時，可量化的特徵再做一次「量化 -> 查表還原」（``featcache.roundtrip``），讓現算路徑
    （含 evaluate／infer，設定取自 checkpoint 內的 cfg）和磁碟快取路徑看到同樣的輸入；none 時原樣回傳（逐位元不變）。"""
    with torch.autocast(device_type=ctx.device.type, enabled=False):
        full = compute_features(batch.hm, batch.tx_rc, ctx.all_features, ctx.fparams, **_zkw(batch))
    return featcache.roundtrip(full, ctx.all_features, ctx.cfg.data.cache_quant)


def _zkw(batch: Batch) -> dict:
    """``compute_features`` 的 z_floor 參數：批次帶著 tx_zfloor（tx_z_cheap 用，原始方向的純量）時才傳，否則呼叫方式與以前完全相同。"""
    return {} if batch.tx_zfloor is None else {"z_floor": batch.tx_zfloor}


def cheap_z_active(ctx) -> bool:
    """ctx 的特徵裡有受 feature_params.tx_z_cheap 影響的便宜特徵嗎。"""
    return any(featcache.uses_txz_cheap(n, ctx.fparams) for n in ctx.all_features)


def with_zfloor(batch: Batch) -> Batch:
    """把 tx_zfloor（規則 1 的整數部分，原始方向）附到批次上；已經有就原樣回傳。**必須在 D4 旋轉之前、批次還是原始方向時呼叫**
    （prepare_train、Predictor.tta_d4 都這樣做）；之後 d4_augment／TTA 的 replace 會原樣帶著它。"""
    if batch.tx_zfloor is not None:
        return batch
    return replace(batch, tx_zfloor=tx_floor_next(batch.hm, batch.tx_rc))


def txz_active(ctx: Ctx) -> bool:
    """ctx 的特徵裡有受 feature_params.tx_z_mode 影響的嗎（非 const 且有射線核心特徵）。"""
    return any(featcache.uses_txz(n, ctx.fparams) for n in ctx.all_features)


@torch.no_grad()
def compute_x_rotated(ctx: Ctx, orig: Batch, batch: Batch, k) -> torch.Tensor:
    """``compute_x`` 的「先算再轉」版（只在 tx_z_mode 不是 const、而且沒有特徵快取時用）：orig 是 D4 增強前的批次、batch 是增強後的、
    k 是每個樣本的 D4。發射端高度規則（規則 1 的「下一列」）綁原始陣列方向，所以貴的 D4 純量場特徵（和磁碟快取同一個集合：
    ``featcache.expensive`` 且 ``d4_scalar``）對 orig 算再 ``d4_apply(…, k)``；其餘（便宜的、向量場）和 ``features_from_disk`` 一樣用
    增強後的 batch 現算。通道順序與 ``compute_x`` 相同，量化還原也相同。"""
    names = list(dict.fromkeys(ctx.all_features))
    rot = [n for n in names if featcache.expensive(n) and ALL_FEATURES[n].d4_scalar]
    rest = [n for n in names if n not in rot]
    with torch.autocast(device_type=ctx.device.type, enabled=False):
        f_rot = d4_apply(compute_features(orig.hm, orig.tx_rc, rot, ctx.fparams), k) if rot else None
        if batch.tx_zfloor is None and any(featcache.uses_txz_cheap(n, ctx.fparams) for n in rest):
            raise ValueError("tx_z_cheap 開啟時，D4 增強後的批次要帶 tx_zfloor（在旋轉前用 engine.with_zfloor 附上），"
                             "否則便宜特徵會用旋轉後的鄰居高度")
        f_rest = compute_features(batch.hm, batch.tx_rc, rest, ctx.fparams, **_zkw(batch)) if rest else None
    o_rot, o_rest = feature_offsets(rot), feature_offsets(rest)
    parts = []
    for n in ctx.all_features:
        c = ALL_FEATURES[n].channels
        parts.append(f_rot[:, o_rot[n]:o_rot[n] + c] if n in o_rot else f_rest[:, o_rest[n]:o_rest[n] + c])
    full = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0].contiguous()
    return featcache.roundtrip(full, ctx.all_features, ctx.cfg.data.cache_quant)


def split_features(ctx: Ctx, full: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """``compute_x`` 的結果 -> (模型輸入的特徵 (B,n_feat,H,W), aux = {head.needs 的名稱: (B,C,H,W)})。
    沒有額外特徵時（plain head）x 就是 full 本身（不複製）。"""
    x = full if ctx.n_cache == ctx.n_feat else full[:, :ctx.n_feat].contiguous()
    aux = {n: full[:, o:o + feature_channels([n])]
           for n, o in ((n, ctx.feat_offsets[n]) for n in ctx.aux_names)}
    return x, aux


def _band_cond_inputs(x: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(x[:, :1])
    return torch.cat([torch.cat([x, z], 1), torch.cat([x, z + 1.0], 1)], 0)


def _to_input(ctx: Ctx, x: torch.Tensor) -> torch.Tensor:
    return x.contiguous(memory_format=torch.channels_last) if ctx.channels_last else x


@dataclass
class TrainInputs:
    x: torch.Tensor           # 模型輸入（band_cond 時 2B）
    y: torch.Tensor           # 正規化目標
    m: torch.Tensor           # bool mask
    batch: Batch              # 增強後的批次（原始 dB 單位）
    k: Optional[torch.Tensor] # D4 的 k
    los: Optional[torch.Tensor]
    aux: dict = dataclasses.field(default_factory=dict)   # head.needs 的特徵圖（fp32，和 x 同樣的 D4）


@torch.no_grad()
def features_from_disk(ctx: Ctx, batch: Batch, disk: DiskFeatures, k=None):
    """磁碟快取版的 ``compute_x``：回傳 (full (B,n_cache,H,W) float32, los 或 None)。
    full 的通道順序與 ``compute_x`` 相同（``ctx.all_features``）：在快取裡的特徵取自 ``batch.cached``（float16 -> float32，
    k 不是 None 時做該樣本的 D4），不在快取裡的（便宜的）用 batch（已增強）現算。los：快取裡有 los 就從快取取（評估子集
    就算 los 不在特徵清單也會多存一份）。批次沒有 cached（不是走 iter_batches 來的）時整個退回現算。"""
    if batch.cached is None:
        if k is not None and txz_active(ctx):
            raise ValueError("tx_z_mode 不是 const 時，批次沒有 cached 特徵就不能做 D4 增強（規則 1 綁原始陣列方向，"
                             "要先對未旋轉的輸入算特徵再轉）；請走 iter_batches 附 cached，或用 prepare_train 的現算路徑")
        full = compute_x(ctx, batch)
        return full, ((full[:, ctx.los_idx:ctx.los_idx + 1] > 0.5) if ctx.los_idx is not None else None)
    cached = batch.cached.to(ctx.device).float()
    if k is not None:
        cached = d4_apply(cached, k)
    cheap = [n for n in dict.fromkeys(ctx.all_features) if n not in disk.names]
    cheap_x = None
    if cheap:
        if k is not None and batch.tx_zfloor is None and any(featcache.uses_txz_cheap(n, ctx.fparams) for n in cheap):
            raise ValueError("tx_z_cheap 開啟時，D4 增強後的批次要帶 tx_zfloor（在旋轉前用 engine.with_zfloor 附上），"
                             "否則便宜特徵會用旋轉後的鄰居高度")
        with torch.autocast(device_type=ctx.device.type, enabled=False):
            cheap_x = compute_features(batch.hm, batch.tx_rc, cheap, ctx.fparams, **_zkw(batch))
    offs_cheap = feature_offsets(cheap)
    parts = []
    for n in ctx.all_features:
        c = ALL_FEATURES[n].channels
        if n in disk.names:
            parts.append(cached[:, disk.offsets[n]:disk.offsets[n] + c])
        else:
            parts.append(cheap_x[:, offs_cheap[n]:offs_cheap[n] + c])
    full = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0].contiguous()
    los = None
    if "los" in disk.names:
        o = disk.offsets["los"]
        los = cached[:, o:o + 1] > 0.5
    return full, los


@torch.no_grad()
def prepare_train(ctx: Ctx, batch: Batch, gen: Optional[torch.Generator], augment: bool, k=None,
                  cache: Optional["FeatureCache"] = None) -> TrainInputs:
    """k：每個樣本的 D4 變換（(B,) 整數；訓練迴圈由 ``epoch_stream`` 決定），沒給就用 gen 抽。
    cache：訓練子集的特徵快取（未增強的特徵）。``FeatureCache``（GPU／記憶體，所有特徵都是 D4 純量場時才會有）：特徵不重算，
    取出快取的特徵圖、對每個樣本做和 hm/目標相同的 D4。``DiskFeatures``（磁碟，只有「貴」的特徵）：貴的特徵取自
    ``batch.cached``（由 ``iter_batches`` 附上）並做 D4，其餘（便宜的）用增強後的批次現算，再依通道順序組合。"""
    if cheap_z_active(ctx):
        batch = with_zfloor(batch)         # tx_z_cheap：z_tx 的整數部分在原始方向算好，之後 d4_augment 的 replace 會帶著走
    orig = batch
    if augment:
        batch, k = d4_augment(batch, gen, return_k=True, k=k)
    else:
        k = None
    if isinstance(cache, DiskFeatures):
        full, _ = features_from_disk(ctx, batch, cache, k)
    elif cache is not None:
        full, _ = cache.get(batch.row, ctx.device)
        if k is not None:
            full = d4_apply(full, k)
    elif k is not None and txz_active(ctx):
        full = compute_x_rotated(ctx, orig, batch, k)       # tx_z_mode 非 const：貴的特徵先對未旋轉的輸入算再轉
    else:
        full = compute_x(ctx, batch)
    los = (full[:, ctx.los_idx:ctx.los_idx + 1] > 0.5) if ctx.los_idx is not None else None
    x, aux = split_features(ctx, full)
    y = ctx.tn.encode(batch.pl[:, ctx.band_idx])
    m = batch.mask[:, ctx.band_idx]
    if uses_band_cond(ctx.cfg):
        x = _band_cond_inputs(x)
        y = torch.cat([y[:, :1], y[:, 1:2]], 0)
        m = torch.cat([m[:, :1], m[:, 1:2]], 0)
    return TrainInputs(x=_to_input(ctx, x), y=y, m=m, batch=batch, k=k, los=los, aux=aux)


def _forward(ctx: Ctx, net: Net, x: torch.Tensor, aux: Optional[dict], geo, side: bool = False):
    """前向的核心：(可學特徵) -> 骨幹（autocast）-> raw（fp32）-> head（fp32）。回傳 (pred, raw, sides)。
    geo = (hm (B,1,H,W) 公尺, tx_rc (B,2))：增強後的批次內容。可學特徵模組、需要發射器位置的骨幹（``needs_tx``，
    例如 polar_unet）、需要地形的 head（``needs_geo``，例如 transmittance）才用得到；都沒有時可以不給。"""
    aux = aux or {}
    if len(net.learned):
        if geo is None:
            raise ValueError("有可學特徵模組（learned_feats）時 forward 需要 geo=(hm, tx_rc)")
        with autocast(ctx):
            lf = net.learned_forward(geo[0], geo[1], aux)
        x = _to_input(ctx, torch.cat([x, lf.to(x.dtype)], dim=1))
    bb, sides = net.backbone, []
    with autocast(ctx):
        if getattr(bb, "needs_tx", False):
            if geo is None:
                raise ValueError(f"{type(bb).__name__} 需要發射器位置：forward 要給 geo=(hm, tx_rc)")
            raw = bb(x, geo[1])
        elif side and hasattr(bb, "forward_with_aux"):
            raw, sides = bb.forward_with_aux(x)
        else:
            raw = bb(x)
    raw = raw.float()
    if getattr(net.head, "needs_geo", False):
        if geo is None:
            raise ValueError(f"head {net.head.name!r} 需要地形與發射器位置：forward 要給 geo=(hm, tx_rc)")
        aux = {**aux, "hm": geo[0], "tx_rc": geo[1], "pixel_size": float(ctx.fparams.get("pixel_size", 1.0)),
                          "tx_height": ctx.fparams.get("tx_height"), "rx_height": ctx.fparams.get("rx_height")}
    pred = net.head(raw, aux, ctx.tn)
    return pred, raw, [t.float() for t in sides]


def forward_pred(ctx: Ctx, net: Net, x: torch.Tensor, aux: Optional[dict] = None, with_raw: bool = False, geo=None):
    """骨幹（autocast）-> raw（fp32）-> head（fp32）-> 正規化空間的預測 (B, n_bands, H, W)。
    with_raw=True 時回傳 (pred, raw)（extra_loss 要用 raw）。geo：見 ``_forward``。"""
    pred, raw, _ = _forward(ctx, net, x, aux, geo)
    return (pred, raw) if with_raw else pred


def forward_norm(ctx: Ctx, net, x: torch.Tensor, aux: Optional[dict] = None) -> torch.Tensor:
    """net 是 ``Net`` 時等於 ``forward_pred``；是裸的 nn.Module（骨幹）時回傳 raw（舊介面，plain head 時就是預測）。"""
    if isinstance(net, torch.nn.Module):
        with autocast(ctx):
            out = net(x)
        return out.float()
    return forward_pred(ctx, net, x, aux)


def train_loss(ctx: Ctx, net: Net, inp: TrainInputs):
    """一個訓練 step 的前向 + loss：回傳 (loss, parts)。主 loss 在正規化空間（compute_loss），
    再加上 head.extra_loss（有的話；它的 parts 併進 parts，訓練紀錄會多出對應的 train_<名稱> 欄位）。"""
    pred, raw, sides = _forward(ctx, net, inp.x, inp.aux, (inp.batch.hm, inp.batch.tx_rc), side=ctx.deep_sup)
    if net.head.replaces_main_loss:                 # 例如 gauss_nll：head 自己的 extra_loss 取代主 loss
        loss, parts = None, {}
    else:
        pw = None
        if region_active(ctx.cfg):                  # 區域加權：權重用「和 target 同一個 D4 之後」的 LOS 圖（TrainInputs.los）
            if inp.los is None:
                raise RuntimeError("loss.region_*_weight != 1 需要 LOS 圖：make_ctx(..., for_train=True) 才會把 los 加進特徵")
            pw = region_pixel_weight(ctx.cfg, inp.los, ctx.region_bw, uses_band_cond(ctx.cfg))
        loss, parts = compute_loss(pred, inp.y, inp.m, ctx.cfg, pixel_weight=pw, scale_db=ctx.tn.scale_db)
    if sides:                                    # 052 多尺度監督：各尺度的 masked loss 依權重加到主 loss
        dl = deep_sup_loss(ctx, sides, inp.y, inp.m)
        loss = dl if loss is None else loss + dl
        parts = {**parts, "deep_sup": dl.detach()}
    extra, eparts = net.head.extra_loss(raw, pred, inp.y, inp.m, inp.aux)
    if extra is not None:
        loss = extra if loss is None else loss + extra
        parts = {**parts, **eparts}
    if loss is None:
        raise RuntimeError(f"head {net.head.name!r} 宣告 replaces_main_loss 但 extra_loss 沒回傳 loss")
    return loss, parts


def deep_sup_weights(cfg: Config, n_sides: int) -> list:
    """由粗到細；沒設定時 [2^-n, …, 2^-1]（最細的一張 0.5）。"""
    w = [float(v) for v in cfg.model.deep_sup_weights]
    return w if w else [2.0 ** -(n_sides - i) for i in range(n_sides)]


def deep_sup_loss(ctx: Ctx, sides: list, y: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """各尺度的預測（由粗到細）對「降到同尺度的目標」算 masked loss（同主 loss 的種類與頻段權重），依權重相加。
    目標降尺度 = 該區塊內有效像素的平均；mask = 該區塊至少一半的像素有效。"""
    ws = deep_sup_weights(ctx.cfg, len(sides))
    mf = m.to(y.dtype)
    total = None
    for w, s in zip(ws, sides):
        f = y.shape[-1] // s.shape[-1]
        den = F.avg_pool2d(mf, f)
        ys = F.avg_pool2d(y * mf, f) / den.clamp_min(1e-6)
        l, _ = compute_loss(s, ys, den >= 0.5, ctx.cfg, scale_db=ctx.tn.scale_db)
        total = w * l if total is None else total + w * l
    return total


def forward_db(ctx: Ctx, net: Net, batch: Batch, cache: Optional["FeatureCache"] = None,
               full: Optional[torch.Tensor] = None):
    """批次（已在模型的解析度）-> (pred_db (B,len(bands),h,w), los (B,1,h,w) bool 或 None)。
    cache：評估子集的特徵快取（未增強、每次都一樣）；有的話不重算特徵。
    full：已經算好的特徵（形狀與通道順序同 ``compute_x`` 的輸出；推論時由 ``sharedfeat`` 跨成員／跨 TTA 方向共用）；
    給了就不算特徵（也不看 cache），其餘與 full=None 時完全相同。"""
    if full is not None:
        los = (full[:, ctx.los_idx:ctx.los_idx + 1] > 0.5) if ctx.los_idx is not None else None
    elif isinstance(cache, DiskFeatures):
        full, los = features_from_disk(ctx, batch, cache)
        if los is None and ctx.los_idx is not None:
            los = full[:, ctx.los_idx:ctx.los_idx + 1] > 0.5
    elif cache is not None:
        full, los = cache.get(batch.row, ctx.device)
        if los is None and ctx.los_idx is not None:
            los = full[:, ctx.los_idx:ctx.los_idx + 1] > 0.5
    else:
        full = compute_x(ctx, batch)
        los = (full[:, ctx.los_idx:ctx.los_idx + 1] > 0.5) if ctx.los_idx is not None else None
    x, aux = split_features(ctx, full)
    B = x.shape[0]
    if uses_band_cond(ctx.cfg):
        out = forward_pred(ctx, net, _to_input(ctx, _band_cond_inputs(x)))
        out = torch.cat([out[:B], out[B:]], 1)
    else:
        out = forward_pred(ctx, net, _to_input(ctx, x), aux, geo=(batch.hm, batch.tx_rc))
    pred_db = ctx.tn.decode(out)
    if batch.pl is not None and batch.mask is not None:     # head 的評估診斷（預設不做事；gauss_nll 用）
        net.head.observe_eval(pred_db, batch.pl[:, ctx.band_idx], batch.mask[:, ctx.band_idx])
    return pred_db, los


# ============================================================================ 亂數分流（資料順序與增強 vs 模型初始化）
STREAM_ORDER, STREAM_D4, STREAM_BLOCK = 1, 2, 3


def block_order(seed: int, epoch: int, n: int, block: int, window: int) -> np.ndarray:
    """區塊洗牌的順序（見 ``data.shuffle_block``）：位置 0..n-1 切成連續的 block 個一塊（最後一塊可能較短），
    洗塊的順序，連續 window 塊（洗過後的順序）組成一個視窗，視窗內的樣本洗牌，視窗依序接起來。
    每個位置恰好出現一次；只由 (seed, epoch, n, block, window) 決定，不碰全域亂數。"""
    rng = np.random.default_rng([int(seed), int(epoch), STREAM_BLOCK])
    nb = -(-n // block)
    starts = np.arange(nb, dtype=np.int64) * block
    perm = rng.permutation(nb)
    out = []
    for w in range(0, nb, window):
        pos = np.concatenate([np.arange(starts[b], min(starts[b] + block, n), dtype=np.int64) for b in perm[w:w + window]])
        out.append(pos[rng.permutation(pos.size)])
    return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)


def epoch_stream(seed: int, epoch: int, n: int, block: int = 0, window: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """一個 epoch 的樣本順序與每個順位的 D4 變換。**只由 (seed, epoch, n) 決定**：
    不碰全域亂數（模型初始化用全域 torch 亂數，由 ``seed_everything`` 在建模型前設定），也與模型、
    輸入通道數、batch 組法無關，所以同一個 seed 的不同變體看到完全相同的資料順序與增強。
    回傳 (order, k)：order 是 0..n-1 的排列；k[i] 是 order[i] 這個樣本在這個 epoch 的 D4 變換（0..7）。"""
    if block and block > 0:
        order = block_order(seed, epoch, n, int(block), int(window))
    else:
        order = np.random.default_rng([int(seed), int(epoch), STREAM_ORDER]).permutation(n)
    k = np.random.default_rng([int(seed), int(epoch), STREAM_D4]).integers(0, 8, size=n)
    return order.astype(np.int64), k.astype(np.int64)


def stream_hash(order: np.ndarray, k: np.ndarray) -> str:
    """順序與 D4 序列的雜湊（記在 metrics.jsonl 的 data_hash）。"""
    h = hashlib.sha1()
    h.update(np.ascontiguousarray(order, dtype="<i8").tobytes())
    h.update(np.ascontiguousarray(k, dtype="<i8").tobytes())
    return h.hexdigest()[:16]


def eval_epochs(epochs: int, eval_every: int, eval_at) -> list[int]:
    """要評估的 epoch（從 1 起算，已完成的 epoch 數）。訓練結束（第 epochs 個）一定會評；
    eval_every = 0 表示只在結束時評；eval_at 的每個比例 f 對應第 ceil(f × epochs) 個 epoch。"""
    out = {int(epochs)}
    if eval_every and eval_every > 0:
        out |= set(range(int(eval_every), int(epochs) + 1, int(eval_every)))
    for f in eval_at or []:
        out.add(min(max(int(math.ceil(float(f) * epochs - 1e-9)), 1), int(epochs)))
    return sorted(out)


# ============================================================================ 特徵快取
CACHE_GPU_LIMIT = 10 * 2 ** 30     # 整份在 GPU 時：資料加快取超過這個量就自動關掉快取（T4 有 15 GB，要留給模型）
CACHE_RAM_LIMIT = 6 * 2 ** 30      # ram 模式：快取超過這個量就自動關掉


def cache_bytes(n: int, n_feat: int, hw: tuple, with_los: bool = False) -> int:
    h, w = hw
    return int(n) * h * w * (4 * int(n_feat) + (1 if with_los else 0))


class FeatureCache:
    """未增強的特徵（float32，(n,C,h,w)）與可選的 LOS（bool，(n,1,h,w)），依資料集的位置存放；
    用 batch.row（split 內的列號）查。放在資料所在的裝置（gpu 模式在 GPU，ram 模式在 CPU）。"""

    def __init__(self, rows: np.ndarray, feat: Optional[torch.Tensor], los: Optional[torch.Tensor]):
        dev = (feat if feat is not None else los).device
        self.feat, self.los = feat, los
        rows = np.asarray(rows, dtype=np.int64)
        self.lookup = torch.full((int(rows.max()) + 1 if rows.size else 1,), -1, dtype=torch.long, device=dev)
        self.lookup[torch.as_tensor(rows, device=dev)] = torch.arange(rows.size, device=dev)
        self.device = dev

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.feat, self.los) if t is not None)

    def get(self, row: torch.Tensor, device: torch.device):
        idx = self.lookup[row.to(self.device)]
        if bool((idx < 0).any()):
            raise DataError("特徵快取沒有這個樣本（快取與資料集的列號對不上）")
        x = None if self.feat is None else self.feat[idx].to(device)
        los = None if self.los is None else self.los[idx].to(device)
        return x, los


@torch.no_grad()
def build_feature_cache(ctx: Ctx, data, with_los: bool = False, chunk: int = 32) -> FeatureCache:
    """對 data（PreloadedData）的每個樣本算一次特徵（不增強）。with_los：也存 LOS 圖（評估的分組診斷要用；
    特徵清單已含 los 時可從特徵取出，不另存）。"""
    n, (h, w) = data.n, data.hw
    dev = data.store_device
    feat = torch.empty((n, ctx.n_cache, h, w), dtype=torch.float32, device=dev)
    los = None
    if with_los and ctx.los_idx is None:
        los = torch.empty((n, 1, h, w), dtype=torch.bool, device=dev)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        b = data.finish(data.fetch(np.arange(s, e)), ctx.device)
        feat[s:e] = compute_x(ctx, b).to(dev)
        if los is not None:
            with torch.autocast(device_type=ctx.device.type, enabled=False):
                los[s:e] = (compute_features(b.hm, b.tx_rc, ["los"], ctx.fparams) > 0.5).to(dev)
    return FeatureCache(data.rows, feat, los)


def plan_feature_cache(setting: str, mode: str, device_type: str, features, data_bytes: int, train_bytes: int,
                       eval_bytes: dict) -> tuple[bool, list, list]:
    """決定哪些特徵快取要開。回傳 (訓練子集要不要, 要快取的評估子集名稱清單, 訊息清單)。
    features 是要算的全部特徵（``ctx.all_features``：模型輸入加 head 額外需要的）。

    setting：auto／true／false。只在整份預載（mode 為 gpu 或 ram）時才快取。
    訓練子集：每個特徵都要是 D4 純量場，否則退回每步重算（評估子集不增強，不受影響）。
    大小守門（只對 auto；true = 作者明確要求，只印警告）：整份在 GPU 時 資料＋快取 > ``CACHE_GPU_LIMIT``，
    ram 模式時 快取 > ``CACHE_RAM_LIMIT`` 就關掉。優先順序：訓練子集先、評估子集後。"""
    msgs: list = []
    if str(setting).lower() == "false":
        return False, [], msgs
    if mode not in ("gpu", "ram"):
        msgs.append(f"[cache] data.preload={mode}：不是整份預載，特徵快取不適用")
        return False, [], msgs
    force = str(setting).lower() == "true"
    on_gpu = mode == "gpu" and device_type == "cuda"
    limit, used, label = (CACHE_GPU_LIMIT, data_bytes, "顯存") if on_gpu else (CACHE_RAM_LIMIT, 0, "記憶體")

    def take(nbytes: int, what: str) -> bool:
        nonlocal used
        if used + nbytes > limit:
            if not force:
                msgs.append(f"[cache] 警告：{what}的特徵快取需要 {nbytes / 2 ** 30:.2f} GB，會讓{label}超過約 "
                            f"{limit / 2 ** 30:.0f} GB（已用 {used / 2 ** 30:.2f} GB）→ 自動關閉這個快取")
                return False
            msgs.append(f"[cache] 警告：{what}的特徵快取 {nbytes / 2 ** 30:.2f} GB 會讓{label}超過約 "
                        f"{limit / 2 ** 30:.0f} GB，但 data.cache_features=true 要求照做")
        used += nbytes
        return True

    train_on = False
    if not d4_scalar_features(features):
        bad = [n for n in features if not ALL_FEATURES[n].d4_scalar]
        msgs.append(f"[cache] 特徵 {bad} 不是 D4 純量場 → 訓練子集每步重算特徵（評估子集仍快取）")
    else:
        train_on = take(train_bytes, "訓練子集")
    ev = [nm for nm, b in eval_bytes.items() if take(b, f"評估子集 {nm}")]
    return train_on, ev, msgs


def plan_cache_routes(setting: str, where: str, mode: str, device_type: str, features, data_bytes: int,
                      train_bytes: int, eval_bytes: dict) -> tuple[str, dict, list]:
    """每個子集的特徵快取走哪一條路。回傳 (訓練子集的路, {評估子集: 路}, 訊息清單)；路 = "gpu"（資料所在的
    GPU／記憶體，全部特徵，舊行為）、"disk"（磁碟，只有貴的特徵）或 ""（不快取）。

    setting = data.cache_features（false = 全部不快取），where = data.cache_features_where：
      off／false -> 不快取；gpu -> 只走舊的 plan_feature_cache（整份預載才有）；disk -> 全部走磁碟；
      auto -> CPU 裝置維持舊行為（不碰磁碟）；cuda 且整份在 GPU：舊的 GPU 快取放得下的照舊，放不下或因為不是
      D4 純量場而不能快取的部分改走磁碟；cuda 且 ram／mmap 預載：全部走磁碟。
    磁碟空間與有沒有貴的特徵由呼叫端（``prepare_disk_caches``）再判斷。"""
    none_eval = {nm: "" for nm in eval_bytes}
    if str(setting).lower() == "false" or where == "off":
        return "", none_eval, []
    if where == "disk":
        return "disk", {nm: "disk" for nm in eval_bytes}, []
    if where == "auto" and device_type == "cuda" and mode != "gpu":       # ram／mmap 預載：不佔顯存，快取一律放磁碟
        return "disk", {nm: "disk" for nm in eval_bytes}, []
    train_on, ev_on, msgs = plan_feature_cache(setting, mode, device_type, features, data_bytes, train_bytes, eval_bytes)
    train_r = "gpu" if train_on else ""
    eval_r = {nm: ("gpu" if nm in ev_on else "") for nm in eval_bytes}
    if where == "auto" and device_type == "cuda":
        if not train_on:
            train_r = "disk"
        for nm in eval_bytes:
            if nm not in ev_on:
                eval_r[nm] = "disk"
        if "disk" in (train_r, *eval_r.values()):
            msgs.append("[cache] auto：GPU 快取放不下／不適用的子集改用磁碟快取（只快取貴的特徵）")
    return train_r, eval_r, msgs


def _compute_adaptive(ctx: Ctx, batch: Batch, names: list) -> torch.Tensor:
    """建磁碟快取用的特徵計算（fp32，autocast 關掉）；GPU 記憶體不足時把這一批對半切開重算。"""
    try:
        with torch.autocast(device_type=ctx.device.type, enabled=False):
            return compute_features(batch.hm, batch.tx_rc, names, ctx.fparams)
    except torch.cuda.OutOfMemoryError:
        if len(batch) <= 1:
            raise
        torch.cuda.empty_cache()
        h = len(batch) // 2
        return torch.cat([_compute_adaptive(ctx, batch[:h], names), _compute_adaptive(ctx, batch[h:], names)], 0)


@torch.no_grad()
def build_disk_features(ctx: Ctx, data, split: str, names: list, cache_dir: str, label: str,
                        log: Callable = print) -> DiskFeatures:
    """對 data（一個子集）的每個樣本算一次 names 的特徵，存成磁碟快取（已存在且有效的直接用；兩個程序同時要時只建一次）。"""
    n = data.n
    probe = np.unique(np.array([0, n // 2, n - 1]))
    b = data.finish(data.fetch(probe), torch.device("cpu"))
    fp = featcache.data_fingerprint(b.hm.cpu().numpy(), b.tx_rc.cpu().numpy())
    key = featcache.subset_key(split, data.rows, ctx.res)
    bs = featcache.build_batch_size(ctx.fparams, ctx.device.type)
    return featcache.ensure_features(
        cache_dir, key, names, ctx.fparams, n, data.hw, fp,
        batches=lambda size: iter_batches(data, make_plan(n, size), ctx.device),
        compute=lambda batch, nms: _compute_adaptive(ctx, batch, nms), bs=bs, label=f"{label}（{split}/{key}）", log=log,
        quant=ctx.cfg.data.cache_quant)


def prepare_disk_caches(ctx: Ctx, requests: list, cache_dir: str, log: Callable = print) -> dict:
    """requests = [(子集名稱, data, split, 是不是訓練子集), …]（訓練子集排前面）。每個子集決定要快取哪些特徵、
    檢查磁碟空間（還沒建好的檔案的大小加 5 GB 緩衝；不夠就這個子集不快取並警告）、建檔，回傳 {(子集名稱, 是不是訓練子集): DiskFeatures}（同一個子集同時當訓練與評估時各有一份，檔案共用）。
    沒有貴的特徵（或訓練子集的貴特徵都不是 D4 純量場）的子集沒有磁碟快取。"""
    out: dict = {}
    committed = 0
    free = featcache.free_bytes(cache_dir)
    for nm, data, split, is_train in requests:
        names = featcache.cacheable_names(ctx.all_features, train=is_train)
        if names and not is_train:
            names = featcache.cacheable_names(ctx.all_features, train=False, with_los=True)   # 評估的分組診斷要 los
        bad = [x for x in dict.fromkeys(ctx.all_features) if featcache.expensive(x) and x not in names]
        if bad:
            log(f"[cache] {nm}：貴的特徵 {bad} 不是 D4 純量場 → 訓練時每步重算")
        if not names:
            log(f"[cache] {nm}：沒有需要快取的貴特徵 → 不建磁碟快取")
            continue
        if data.n < 1:
            continue
        key = featcache.subset_key(split, data.rows, ctx.res)
        # 還沒建好的檔才佔空間；用「全部都要建」的上限估計（已存在的檔會讓實際需要量更少）
        quant = ctx.cfg.data.cache_quant
        need = featcache.disk_bytes(names, data.n, data.hw, quant)
        d = os.path.join(cache_dir, key)
        if os.path.isdir(d):
            have = sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d) if f.endswith(".npy")
                       and f.split(".")[0] in names and featcache.file_matches_quant(os.path.join(d, f), quant))
            need = max(0, need - have)
        if free - committed < need + featcache.DISK_BUFFER_BYTES:
            log(f"[cache] 警告：{nm} 的磁碟快取需要約 {need / 2 ** 30:.2f} GB，{cache_dir} 剩 {(free - committed) / 2 ** 30:.2f} GB"
                f"（要多留 {featcache.DISK_BUFFER_BYTES / 2 ** 30:.0f} GB 緩衝）→ 不快取，這個子集的特徵每步重算")
            continue
        committed += need
        out[(nm, is_train)] = build_disk_features(ctx, data, split, names, cache_dir, nm, log)
    return out


def describe_routes(ctx: Ctx, cache, train: bool) -> str:
    """一個子集每個特徵最後走哪一條路（印在 log 裡）。"""
    parts = []
    for n in dict.fromkeys(ctx.all_features):
        if isinstance(cache, DiskFeatures):
            r = "磁碟" if n in cache.names else "每步現算"
        elif cache is not None:
            r = "GPU快取" if cache.device.type == "cuda" else "記憶體快取"
        else:
            r = "每步現算" if train else "每批現算"
        parts.append(f"{n}={r}")
    if isinstance(cache, DiskFeatures) and "los" in cache.names and "los" not in ctx.all_features:
        parts.append("los(分組診斷用)=磁碟")
    return " ".join(parts)


# ============================================================================ 學習率（無狀態，續跑不必還原）
def lr_at(cfg: Config, epoch: int, step_in_epoch: int, steps_per_epoch: int) -> float:
    """epoch、step_in_epoch 都從 0 起算。step_on=epoch 時 lr 整個 epoch 不變（官方 train.py 的做法）。"""
    base, sc = cfg.optimizer.lr, cfg.schedule
    spe = max(steps_per_epoch, 1)
    total_steps = cfg.epochs * spe
    gstep = epoch * spe + step_in_epoch
    if sc.name == "onecycle":      # 與 torch.optim.lr_scheduler.OneCycleLR（cos、cycle_momentum=False）逐步相同
        initial = base / sc.div_factor
        min_lr = initial / sc.final_div_factor
        e1 = float(sc.pct_start * total_steps) - 1
        e2 = float(total_steps) - 1

        def cos(a, b, pct):
            return b + (a - b) / 2.0 * (math.cos(math.pi * pct) + 1)

        if gstep <= e1 and e1 > 0:
            return cos(initial, base, gstep / e1)
        return cos(base, min_lr, (gstep - e1) / (e2 - e1) if e2 > e1 else 1.0)
    if sc.step_on == "epoch":
        t, total, warm_t = float(epoch), float(cfg.epochs), float(epoch + 1)
    else:
        t, total, warm_t = gstep / spe, float(cfg.epochs), (gstep + 1) / spe
    if sc.name == "cosine":
        lr = sc.lr_min + (base - sc.lr_min) * (1 + math.cos(math.pi * min(t / total, 1.0))) / 2
    else:   # constant
        lr = base
    if sc.warmup_epochs > 0:
        lr *= min(1.0, warm_t / sc.warmup_epochs)
    return lr


class EMA:
    """指數移動平均（參數用 EMA，BN 的 buffer 直接複製）。骨幹與 head 的可學參數一起做。"""

    def __init__(self, net: Net, decay: float):
        import copy
        self.decay = decay
        self.net = Net(copy.deepcopy(net.backbone).eval(), copy.deepcopy(net.head).eval(),
                       copy.deepcopy(net.learned).eval())
        for p in self.net.parameters():
            p.requires_grad_(False)

    @property
    def model(self) -> torch.nn.Module:      # 舊名：EMA 的骨幹
        return self.net.backbone

    @torch.no_grad()
    def update(self, net: Net) -> None:
        for e, p in zip(self.net.parameters(), net.parameters()):
            e.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
        for e, b in zip(self.net.buffers(), net.buffers()):
            e.copy_(b)


# ============================================================================ 評估
def _f(x) -> Optional[float]:
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else float(x)


@torch.no_grad()
def eval_loop(predict: Callable, data, device: torch.device, bands, batch_size: int, pixel_size: float,
              fparams: Optional[dict] = None, feats: Optional[DiskFeatures] = None) -> tuple[dict, PerSample]:
    """在 data 上逐批預測並累加指標。

    predict(batch) -> (pred_db (B,len(bands),h,w), los 或 None)。los 沒給就用 features 現算。feats：磁碟特徵快取（讀出的特徵附在批次上給 predict 用）。
    回傳 (結果 dict, PerSample)。結果：rmse415/rmse58（沒評估的頻段為 None）、n_valid415/58、
    rmse415_allpx/rmse58_allpx（含填補像素，只記錄）、groups、n_samples、n_terrains。
    """
    bands = tuple(bands)
    ch = [BANDS.index(b) for b in bands]
    acc, acc_all, gr, ps = BandRMSE(bands), BandRMSE(bands), GroupedRMSE(bands), PerSample(bands)
    fp = dict(fparams or {})
    fp["pixel_size"] = float(pixel_size)
    edges_px = [e / pixel_size for e in DIST_EDGES_M]
    bw = boundary_width_px(pixel_size)
    n_seen = 0
    for batch in iter_batches(data, make_plan(data.n, batch_size), device, feats=feats):
        pred, los = predict(batch)
        tgt, mask = batch.pl[:, ch], batch.mask[:, ch]
        if los is None:
            with torch.autocast(device_type=device.type, enabled=False):
                los = compute_features(batch.hm, batch.tx_rc, ["los"], fp) > 0.5
        H, W = batch.hm.shape[-2:]
        rr = torch.arange(H, device=device, dtype=torch.float32).view(1, 1, H, 1)
        cc = torch.arange(W, device=device, dtype=torch.float32).view(1, 1, 1, W)
        dist = torch.sqrt((rr - batch.tx_rc[:, 0].float().view(-1, 1, 1, 1)) ** 2
                          + (cc - batch.tx_rc[:, 1].float().view(-1, 1, 1, 1)) ** 2)
        acc.update(pred, tgt, mask, bands=bands)
        acc_all.update(pred, tgt, torch.ones_like(mask), bands=bands)
        gr.update(pred, tgt, mask, bands=bands,
                  pixel_groups={"los": los, "nlos": ~los, "los_boundary": boundary_band(los, bw),
                                "dist_bin": distance_bins(dist, edges_px)},
                  sample_groups={"n_tx": batch.n_tx})
        tid = None
        if getattr(data, "terrain_id", None) is not None:
            tid = np.asarray(data.terrain_id)[batch.row.detach().cpu().numpy()]
        ps.update(pred, tgt, mask, batch.row, batch.hm_row, batch.n_tx, bands=bands, terrain_id=tid)
        n_seen += len(batch)
    res = {"n_samples": int(n_seen), "n_terrains": int(getattr(data, "n_terrains", 0)),
           "resolution": int(data.hw[0]), "dist_edges_m": list(DIST_EDGES_M)}
    for b in BANDS:
        res[f"rmse{b}"] = _f(acc.compute().get(f"rmse{b}")) if b in bands else None
        res[f"n_valid{b}"] = int(acc.n[b]) if b in bands else 0
        res[f"rmse{b}_allpx"] = _f(acc_all.compute().get(f"rmse{b}")) if b in bands else None
    res["groups"] = {g: {k: (_f(v) if k.startswith("rmse") else int(v)) for k, v in row.items()}
                     for g, row in gr.compute().items()}
    return res, ps


def mean_rmse(res: dict, bands) -> float:
    """best 的判定依據：頻段 RMSE 的平均（只評一個頻段時就是那一個）。"""
    vals = [res.get(f"rmse{b}") for b in bands]
    if any(v is None for v in vals):
        return float("inf")
    return float(sum(vals) / len(vals))


# ============================================================================ checkpoint
def save_atomic(obj, path) -> None:
    tmp = f"{path}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_ckpt(path, map_location="cpu") -> dict:
    ck = torch.load(path, map_location=map_location, weights_only=True)
    if ck.get("version") != CKPT_VERSION:
        raise DataError(f"{path} 的 checkpoint 版本 {ck.get('version')} 不是 {CKPT_VERSION}")
    return ck


def ckpt_weights(ck: dict) -> dict:
    """評估與推論用的權重：有開 EMA 就用 EMA。"""
    cfg_ema = (ck.get("cfg") or {}).get("ema", {}).get("enabled", False)
    return ck["ema"] if (cfg_ema and ck.get("ema") is not None) else ck["model"]


def ckpt_head_weights(ck: dict) -> dict:
    """head 的權重（和 ``ckpt_weights`` 同樣的 EMA 規則）；舊 checkpoint 沒有 head 欄位 = plain（沒有參數）。"""
    cfg_ema = (ck.get("cfg") or {}).get("ema", {}).get("enabled", False)
    if cfg_ema and ck.get("ema_head") is not None:
        return ck["ema_head"]
    return ck.get("head") or {}


def ckpt_learned_weights(ck: dict) -> dict:
    """可學特徵模組的權重（和 ``ckpt_weights`` 同樣的 EMA 規則）；沒有這個欄位 = 沒有可學特徵。"""
    cfg_ema = (ck.get("cfg") or {}).get("ema", {}).get("enabled", False)
    if cfg_ema and ck.get("ema_learned") is not None:
        return ck["ema_learned"]
    return ck.get("learned") or {}


class Member:
    """一個 checkpoint 載入後的預測器（骨幹 + head）。"""

    def __init__(self, path, device, native_hw):
        self.path = os.fspath(path)
        ck = load_ckpt(self.path)
        self.cfg = from_dict(ck["cfg"])
        self.epoch = ck.get("epoch")
        self.ctx = make_ctx(self.cfg, native_hw, device)
        self.net = make_net(self.ctx)
        self.net.load_ckpt(ck)
        self.net.eval()
        self.model = self.net.backbone          # 舊名
        self.bands = tuple(self.cfg.bands)
        self.factor = self.ctx.factor

    @classmethod
    def random_init(cls, cfg: Config, device, native_hw, label: str = "random_init") -> "Member":
        """沒有 checkpoint 時用設定檔建同結構、隨機初始化的模型（量延遲用：延遲與權重的值無關）。cfg 的
        ``data.pathloss_range_db`` 與 ``feature_params.hm_range`` 要已經填好（train.py 從 metadata.json 填入；infer 同樣處理）。"""
        m = cls.__new__(cls)
        m.path, m.epoch = label, None
        m.cfg = cfg
        m.ctx = make_ctx(cfg, native_hw, torch.device(device))
        m.net = make_net(m.ctx)
        m.net.eval()
        m.model = m.net.backbone
        m.bands = tuple(cfg.bands)
        m.factor = m.ctx.factor
        return m

    @torch.no_grad()
    def forward_db(self, batch: Batch):
        """batch 已在這個模型的解析度。"""
        return forward_db(self.ctx, self.net, batch)

    @torch.no_grad()
    def predict_from_full(self, batch_ds: Batch, full: torch.Tensor) -> torch.Tensor:
        """``predict_native`` 的後半：batch_ds 已降到這個模型的解析度、full 是它的特徵（共用計算的結果）；回傳原生解析度的預測。"""
        pred, _ = forward_db(self.ctx, self.net, batch_ds, full=full)
        if self.factor > 1:
            pred = F.interpolate(pred, scale_factor=self.factor, mode="bilinear", align_corners=False)
        return pred

    @torch.no_grad()
    def predict_native(self, batch: Batch) -> torch.Tensor:
        """原生解析度的批次 -> 原生解析度的預測（模型是降解析度訓練的就先降、預測後雙線性放大）。"""
        b = downsample_batch(batch, self.factor)
        pred, _ = forward_db(self.ctx, self.net, b)
        if self.factor > 1:
            pred = F.interpolate(pred, scale_factor=self.factor, mode="bilinear", align_corners=False)
        return pred


@torch.no_grad()
def shared_features(sf: SharedFeatures, bfs: dict, k: int = 0, store0: Optional[dict] = None, rotate: bool = True):
    """一個方向（k）、所有成員共用的特徵計算 -> (每個成員的 full 清單, store)。推論時所有「共用後的特徵計算」都經過這裡
    （``lp27.infer.measure_latency`` 包住它量特徵時間，同 ``compute_x``）。規則見 ``lp27/sharedfeat.py``。"""
    store = sf.view(bfs, k, store0, rotate)
    return [sf.assemble(i, store) for i in range(len(sf.ctxs))], store


class Predictor:
    """一個或多個 checkpoint 的平均。每個頻段取所有涵蓋該頻段的成員的平均（所以可以把
    兩個單頻段模型——例如 B0 的 415 與 58——合成一個兩頻段預測器）。

    特徵共用（``share_features``，預設開）：多個成員時每張輸入每個「(特徵, 參數)」只算一次（逐位元與各成員自己算相同）；
    ``tta_d4`` 另外把 k = 0 算好的貴特徵旋轉到其他 7 個方向（見 ``lp27/sharedfeat.py``）。``share_features = False`` 回到
    改動前的行為（每個成員、每個方向各自呼叫 ``compute_x``），給對照量測用。"""

    share_features: bool = True
    _sf: Optional[SharedFeatures] = None

    def __init__(self, paths, device, native_hw):
        if not paths:
            raise ValueError("至少要一個 checkpoint")
        self.device = torch.device(device)
        self._set_members([Member(p, self.device, native_hw) for p in paths])

    def _set_members(self, members) -> None:
        self.members = list(members)
        self._sf = None
        self.bands = tuple(b for b in BANDS if any(b in m.bands for m in self.members))
        self.factors = sorted({m.factor for m in self.members})

    @classmethod
    def from_members(cls, members, device) -> "Predictor":
        """用現成的 ``Member``（可以混合 checkpoint 載入的與 ``Member.random_init`` 建的）組成預測器。"""
        if not members:
            raise ValueError("至少要一個 member")
        p = cls.__new__(cls)
        p.device = torch.device(device)
        p._set_members(members)
        return p

    def _combine(self, per_member: list[torch.Tensor]) -> torch.Tensor:
        outs = []
        for b in self.bands:
            parts = [p[:, m.bands.index(b)] for m, p in zip(self.members, per_member) if b in m.bands]
            outs.append(torch.stack(parts).mean(0))
        return torch.stack(outs, 1)

    def shared(self) -> SharedFeatures:
        if self._sf is None:
            self._sf = SharedFeatures([m.ctx for m in self.members])
        return self._sf

    def _use_shared(self) -> bool:
        return bool(self.share_features) and len(self.members) > 1

    def _check_one_factor(self) -> None:
        if len(self.factors) != 1:
            raise DataError(f"成員的解析度不一致（factor {self.factors}），請用 predict_native")

    def _forward_db_view(self, batch: Batch, k: int = 0, store0: Optional[dict] = None, rotate: bool = True):
        """共用特徵版的 ``forward_db``（batch 已在成員的解析度）；回傳 (預測, los, store)。"""
        fulls, store = shared_features(self.shared(), {self.factors[0]: batch}, k, store0, rotate)
        outs, los = [], None
        for m, full in zip(self.members, fulls):
            p, l = forward_db(m.ctx, m.net, batch, full=full)
            outs.append(p)
            los = los if los is not None else l
        return self._combine(outs), los, store

    def _predict_native_view(self, batch: Batch, k: int = 0, store0: Optional[dict] = None, rotate: bool = True):
        """共用特徵版的 ``predict_native``（batch 是原生解析度，已經是第 k 個方向）；回傳 (預測, store)。"""
        bfs = {f: downsample_batch(batch, f) for f in self.factors}
        fulls, store = shared_features(self.shared(), bfs, k, store0, rotate)
        return self._combine([m.predict_from_full(bfs[m.factor], full)
                              for m, full in zip(self.members, fulls)]), store

    @torch.no_grad()
    def forward_db(self, batch: Batch):
        """所有成員同一個解析度（self.factors 只有一個值）時，在該解析度上預測。"""
        self._check_one_factor()
        if self._use_shared():
            p, los, _ = self._forward_db_view(batch)
            return p, los
        outs, los = [], None
        for m in self.members:
            p, l = m.forward_db(batch)
            outs.append(p)
            los = los if los is not None else l
        return self._combine(outs), los

    @torch.no_grad()
    def predict_native(self, batch: Batch):
        if self._use_shared():
            return self._predict_native_view(batch)[0], None
        return self._combine([m.predict_native(batch) for m in self.members]), None

    @torch.no_grad()
    def tta_d4(self, batch: Batch, native: bool = True, rotate: bool = True):
        """D4 TTA（8 個方向，轉回後平均）。native=True 用 ``predict_native``（原生解析度的批次），False 用 ``forward_db``
        （批次已在成員的解析度）。共用特徵時：k = 0 算一次，其他方向把「貴的 D4 純量場特徵」旋轉過去、其餘（便宜的、向量場）
        用旋轉後的輸入現算，成員之間共用；``rotate=False`` 時每個方向都重算（仍跨成員共用）；``share_features = False`` 或
        單一成員又不旋轉時，走改動前的路徑（``tta_d4(self.predict_native | self.forward_db, batch)``）。"""
        if not native:
            self._check_one_factor()
        if any(cheap_z_active(m.ctx) for m in self.members):
            batch = with_zfloor(batch)    # tx_z_cheap：在旋轉前（原始方向）附上 z_tx 的整數部分；各方向的 replace 會帶著它，便宜特徵用它現算
        if not self.share_features or (len(self.members) == 1 and not rotate):
            for m in self.members:    # 這條路每個方向都用旋轉後的輸入重算特徵：發射端高度規則（tx_z_mode）會用錯
                if any(featcache.uses_txz(n, m.ctx.fparams) for n in m.ctx.all_features):
                    raise ValueError("tx_z_mode 不是 const 時不能走『每個 TTA 方向重算特徵』的路徑"
                                     "（--no-share-features、單一成員的 --tta-recompute）：規則 1 的「下一列」綁原始陣列方向")
            return tta_d4(self.predict_native if native else self.forward_db, batch)
        H, W = batch.hm.shape[-2:]
        acc, store0 = None, None
        for k in range(8):
            bk = replace(batch, hm=d4_apply(batch.hm, k).contiguous(), tx_rc=d4_tx_rc(batch.tx_rc, k, (H, W)),
                         pl=None, mask=None)
            if native:
                pred, store = self._predict_native_view(bk, k, store0, rotate)
            else:
                pred, _, store = self._forward_db_view(bk, k, store0, rotate)
            if k == 0 and rotate:
                store0 = store
            pred = d4_invert(pred, k)
            acc = pred if acc is None else acc + pred
        return acc / 8.0, None

    @torch.no_grad()
    def tta_d4_batched(self, batch: Batch, native: bool = True, rotate: bool = True):
        """D4 TTA 的「疊成一個 batch」版：8 個方向的特徵照 ``tta_d4`` 的規則算好（同樣的共用、旋轉與重算），之後每個成員把
        8 個方向沿 batch 維串起來（8B）只做一次前向，逆變換後（與 ``tta_d4`` 同樣的順序）加起來平均。數值上與 ``tta_d4`` 只差
        batch 大小造成的浮點運算順序（網路裡只有逐樣本的層：BatchNorm 用 eval 的統計量、GroupNorm／LayerNorm 逐樣本，沒有跨樣本的運算）。
        代價是前向的峰值記憶體約 8 倍；省下的是 7 次前向的啟動開銷（batch = 1 時 GPU 吃不滿）。"""
        if not native:
            self._check_one_factor()
        if any(cheap_z_active(m.ctx) for m in self.members):
            batch = with_zfloor(batch)
        shared = bool(self.share_features) and not (len(self.members) == 1 and not rotate)
        if not shared:
            for m in self.members:
                if any(featcache.uses_txz(n, m.ctx.fparams) for n in m.ctx.all_features):
                    raise ValueError("tx_z_mode 不是 const 時不能走『每個 TTA 方向重算特徵』的路徑"
                                     "（--no-share-features、單一成員的 --tta-recompute）：規則 1 的「下一列」綁原始陣列方向")
        H, W = batch.hm.shape[-2:]
        n_mem, B = len(self.members), len(batch)
        fulls = [[] for _ in range(n_mem)]      # [成員][方向] -> full
        bds = [[] for _ in range(n_mem)]        # [成員][方向] -> 該成員解析度的批次
        store0 = None
        for k in range(8):
            bk = replace(batch, hm=d4_apply(batch.hm, k).contiguous(), tx_rc=d4_tx_rc(batch.tx_rc, k, (H, W)),
                         pl=None, mask=None)
            if shared:
                bfs = {f: (downsample_batch(bk, f) if native else bk) for f in self.factors}
                fs, store = shared_features(self.shared(), bfs, k, store0, rotate)
                if k == 0 and rotate:
                    store0 = store
                for i, m in enumerate(self.members):
                    fulls[i].append(fs[i])
                    bds[i].append(bfs[m.factor])
            else:
                for i, m in enumerate(self.members):
                    bd = downsample_batch(bk, m.factor) if native else bk
                    fulls[i].append(compute_x(m.ctx, bd))
                    bds[i].append(bd)
        del store0
        per_member = []
        for i, m in enumerate(self.members):
            vs = bds[i]
            big = replace(vs[0], hm=torch.cat([v.hm for v in vs]), tx_rc=torch.cat([v.tx_rc for v in vs]),
                          pl=None, mask=None, hm_row=torch.cat([v.hm_row for v in vs]),
                          n_tx=torch.cat([v.n_tx for v in vs]), row=torch.cat([v.row for v in vs]),
                          cached=None, tx_zfloor=None if vs[0].tx_zfloor is None else torch.cat([v.tx_zfloor for v in vs]))
            full = torch.cat(fulls[i])
            fulls[i] = None
            p, _ = forward_db(m.ctx, m.net, big, full=full)
            if native and m.factor > 1:
                p = F.interpolate(p, scale_factor=m.factor, mode="bilinear", align_corners=False)
            per_member.append(p)
        pred = self._combine(per_member)         # (8B, bands, H, W)，方向 k 在 [kB, (k+1)B)
        acc = None
        for k in range(8):
            pk = d4_invert(pred[k * B:(k + 1) * B], k)
            acc = pk if acc is None else acc + pk
        return acc / 8.0, None


def tta_d4(fn: Callable, batch: Batch):
    """8 種 D4 變換各預測一次，轉回原方向後平均。fn(batch)->(pred, los)。"""
    H, W = batch.hm.shape[-2:]
    acc = None
    for k in range(8):
        bk = replace(batch, hm=d4_apply(batch.hm, k).contiguous(), tx_rc=d4_tx_rc(batch.tx_rc, k, (H, W)),
                     pl=None, mask=None)
        pred, _ = fn(bk)
        pred = d4_invert(pred, k)
        acc = pred if acc is None else acc + pred
    return acc / 8.0, None


def gpu_name(device) -> str:
    device = torch.device(device)
    if device.type == "cuda":
        try:
            return torch.cuda.get_device_name(device)
        except Exception:      # noqa: BLE001
            return "cuda"
    return "cpu"


def set_threads() -> int:
    n = int(os.environ.get("LP27_NUM_THREADS", min(4, os.cpu_count() or 1)))
    torch.set_num_threads(max(1, n))
    return n
