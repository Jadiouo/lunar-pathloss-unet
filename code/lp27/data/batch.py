"""Batch 結構、由 ArrayStore 組批次、GPU 上的 D4 增強（規格 3.1 與 3.4）。

D4 的約定（k = 0..7）：
    k < 4 :  T_k(x) = rot90(x, k)                （逆時針旋轉 k 次，torch.rot90 的方向）
    k >= 4:  T_k(x) = rot90(flip_w(x), k - 4)    （先左右翻轉，再旋轉）
d4_invert(d4_apply(x, k), k) == x。
rot90 一次把像素 (r, c) 搬到 (N-1-c, r)；左右翻轉把 (r, c) 搬到 (r, N-1-c)。
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Optional

import numpy as np
import torch

BANDS = ("415", "58")  # 全專案的頻段通道順序


@dataclass
class Batch:
    """規格 3.1。pl / mask 在測試集為 None。"""

    hm: torch.Tensor  # float32 (B,1,H,W) 公尺
    tx_rc: torch.Tensor  # int64 (B,2) (row, col)
    pl: Optional[torch.Tensor]  # float32 (B,2,H,W) dB，通道 [415, 58]
    mask: Optional[torch.Tensor]  # bool (B,2,H,W)
    hm_row: torch.Tensor  # int64 (B,)
    n_tx: torch.Tensor  # int64 (B,)
    row: torch.Tensor  # int64 (B,)
    # 磁碟特徵快取讀出來的特徵（float16 (B,C,H,W)，未增強；由 engine.iter_batches 附上，只有訓練與評估迴圈會用到）。
    # 其餘程式一律是 None；d4_augment 不會動它（prepare_train 另外對它做 D4）。
    cached: Optional[torch.Tensor] = None
    # tx_z_cheap 用：floor(hm[tx_row+1, tx_col])，(B,) float32，在「原始陣列方向」算好（``features.tx_floor_next``）。每樣本純量、對 D4 不變，
    # 所以 d4_augment／TTA 的 ``replace`` 原樣帶著走；便宜特徵（logdist3d 等）在旋轉後的批次上現算時用它，而不是旋轉後的鄰居。
    # 預設 None（tx_z_cheap 關閉時從不設定，所有行為與加入這個欄位之前相同）。
    tx_zfloor: Optional[torch.Tensor] = None

    def __len__(self) -> int:
        return int(self.hm.shape[0])

    @property
    def device(self) -> torch.device:
        return self.hm.device

    def to(self, device, non_blocking: bool = False) -> "Batch":
        kw = {}
        for f in fields(self):
            v = getattr(self, f.name)
            kw[f.name] = None if v is None else v.to(device, non_blocking=non_blocking)
        return Batch(**kw)

    def __getitem__(self, idx) -> "Batch":
        """用 slice / 一維索引張量 / 一維 bool 張量取子批次（保持 B 維）。"""
        if isinstance(idx, int):
            idx = slice(idx, idx + 1)
        kw = {f.name: (None if getattr(self, f.name) is None else getattr(self, f.name)[idx])
              for f in fields(self)}
        return Batch(**kw)

    @staticmethod
    def cat(batches: list["Batch"]) -> "Batch":
        kw = {}
        for f in fields(Batch):
            vals = [getattr(b, f.name) for b in batches]
            kw[f.name] = None if vals[0] is None else torch.cat(vals, dim=0)
        return Batch(**kw)


def batch_from_arrays(d: dict, device=None) -> Batch:
    """把 ArrayStore.get 的回傳（numpy dict）轉成 Batch。"""
    def t(x):
        return None if x is None else torch.from_numpy(np.ascontiguousarray(x))

    b = Batch(hm=t(d["hm"]), tx_rc=t(d["tx_rc"]), pl=t(d.get("pl")), mask=t(d.get("mask")),
              hm_row=t(d["hm_row"]), n_tx=t(d["n_tx"]), row=t(d["row"]))
    return b if device is None else b.to(device)


def make_batch(store, rows, device=None) -> Batch:
    """從 ArrayStore 取 rows 組成 Batch。"""
    return batch_from_arrays(store.get(np.asarray(rows, dtype=np.int64)), device)


# ---------------------------------------------------------------- D4

def _check_k(k: int) -> int:
    k = int(k)
    if not 0 <= k < 8:
        raise ValueError(f"D4 index must be in 0..7, got {k}")
    return k


def _apply_one(x: torch.Tensor, k: int) -> torch.Tensor:
    if k >= 4:
        x = x.flip(-1)
    r = k % 4
    if r:
        if x.shape[-1] != x.shape[-2]:
            raise ValueError("D4 旋轉需要正方形的圖")
        x = torch.rot90(x, r, dims=(-2, -1))
    return x


def _invert_one(x: torch.Tensor, k: int) -> torch.Tensor:
    r = k % 4
    if r:
        if x.shape[-1] != x.shape[-2]:
            raise ValueError("D4 旋轉需要正方形的圖")
        x = torch.rot90(x, -r, dims=(-2, -1))
    if k >= 4:
        x = x.flip(-1)
    return x


def _per_sample(fn, x: torch.Tensor, k) -> torch.Tensor:
    if not torch.is_tensor(k):
        return fn(x, _check_k(k))
    k = k.to(x.device).long()
    if k.shape != (x.shape[0],):
        raise ValueError(f"k 的形狀應為 (B,)，拿到 {tuple(k.shape)}")
    out = torch.empty_like(x)
    for v in torch.unique(k).tolist():
        sel = (k == v).nonzero(as_tuple=True)[0]
        out[sel] = fn(x[sel], _check_k(v))
    return out


def d4_apply(x: torch.Tensor, k) -> torch.Tensor:
    """對最後兩維（H,W）做 D4 變換。k 為 int（整批同一個）或 (B,) 整數張量（逐樣本）。"""
    return _per_sample(_apply_one, x, k)


def d4_invert(x: torch.Tensor, k) -> torch.Tensor:
    """d4_apply 的逆變換（TTA 把預測轉回原方向用）。"""
    return _per_sample(_invert_one, x, k)


def d4_tx_rc(tx_rc: torch.Tensor, k, size) -> torch.Tensor:
    """d4_apply 對 (row, col) 的換算。size = 圖邊長 N（int）或 (H, W)。k 為 int 或 (B,)。"""
    H, W = (size, size) if isinstance(size, int) else tuple(size)
    if not torch.is_tensor(k):
        k = torch.full((tx_rc.shape[0],), _check_k(k), dtype=torch.long, device=tx_rc.device)
    k = k.to(tx_rc.device).long()
    r, c = tx_rc[:, 0].clone(), tx_rc[:, 1].clone()
    flip = k >= 4
    c = torch.where(flip, W - 1 - c, c)
    rot = k % 4
    for _ in range(3):  # 最多旋轉 3 次；每次只動 rot 還沒用完的樣本
        act = rot > 0
        if not bool(act.any()):
            break
        nr, nc = H - 1 - c, r  # rot90 一次：(r, c) -> (N-1-c, r)
        r = torch.where(act, nr, r)
        c = torch.where(act, nc, c)
        rot = torch.where(act, rot - 1, rot)
    return torch.stack([r, c], dim=1)


def d4_augment(batch: Batch, generator: Optional[torch.Generator] = None, return_k: bool = False, k=None):
    """每個樣本獨立抽一種 D4 變換；hm、pl、mask 同步變換，tx_rc 跟著換算。

    generator 的 device 須與 batch 相同（或為 None）。特徵要在這之後才算。
    給 ``k``（(B,) 整數）時不抽籤、直接用它（訓練用：每個樣本的 k 由 ``engine.epoch_stream`` 事先決定）。
    """
    B = len(batch)
    if k is not None:
        k = torch.as_tensor(k).to(batch.device).long()
        if k.shape != (B,):
            raise ValueError(f"k 的形狀應為 ({B},)，拿到 {tuple(k.shape)}")
    else:
        dev = generator.device if generator is not None else batch.device
        k = torch.randint(0, 8, (B,), generator=generator, device=dev).to(batch.device)
    H, W = batch.hm.shape[-2:]
    out = replace(
        batch,
        hm=d4_apply(batch.hm, k),
        tx_rc=d4_tx_rc(batch.tx_rc, k, (H, W)),
        pl=None if batch.pl is None else d4_apply(batch.pl, k),
        mask=None if batch.mask is None else d4_apply(batch.mask, k),
    )
    return (out, k) if return_k else out
