"""評分指標（dB 域）。

官方評分：每個頻段各自把所有圖的有效像素合在一起，RMSE = sqrt(有效像素平方誤差總和 / 有效像素總數)。
本檔的 ``BandRMSE`` 與官方 ``metrics.MetricAccumulator`` 的 ``rmse_db_masked`` 是同一個公式（測試會對照）。

張量約定：``pred_db``、``target_db`` 為 (B,C,H,W) 的 dB 值，``mask`` 為同形的 bool／0-1；
C = 2 時通道順序為 ``BANDS = ("415", "58")``；C = 1 時要用 ``bands=`` 指定那一個通道是哪個頻段。
內部一律用 float64 累加。
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn.functional as F

from .config import BANDS


# --------------------------------------------------------------------------- #
# 共用
# --------------------------------------------------------------------------- #
def _band_names(c: int, bands: Optional[Union[str, Sequence[str]]], default: Sequence[str]) -> tuple:
    if bands is None:
        if c == 2:
            return tuple(BANDS)
        if c == 1 and len(default) == 1:
            return tuple(default)
        raise ValueError("通道數為 1 時，請用 bands= 指定這個通道是哪個頻段（'415' 或 '58'）")
    if isinstance(bands, str):
        bands = (bands,)
    bands = tuple(str(b) for b in bands)
    if len(bands) != c:
        raise ValueError(f"bands={bands} 的長度要等於通道數 {c}")
    for b in bands:
        if b not in BANDS:
            raise ValueError(f"未知的頻段 {b!r}，只能是 {BANDS}")
    return bands


def _squared_error(pred_db, target_db, mask) -> tuple[torch.Tensor, torch.Tensor]:
    """回傳 (se, valid)：se 為 float64、無效像素處為 0（即使 target 是 NaN 也不會污染）；valid 為 bool。"""
    if pred_db.shape != target_db.shape or pred_db.ndim != 4:
        raise ValueError(f"pred {tuple(pred_db.shape)} 與 target {tuple(target_db.shape)} 必須同為 (B,C,H,W)")
    valid = mask.to(torch.bool)
    if valid.shape != pred_db.shape:
        valid = valid.expand_as(pred_db)
    d = pred_db.detach().to(torch.float64) - target_db.detach().to(torch.float64)
    se = torch.where(valid, d * d, torch.zeros((), dtype=torch.float64, device=d.device))
    return se, valid


def _sse_n(se: torch.Tensor, valid: torch.Tensor) -> tuple[float, int]:
    return float(se.sum().item()), int(valid.sum().item())


def _rmse(sse: float, n: int) -> float:
    return float("nan") if n <= 0 else float((sse / n) ** 0.5)


# --------------------------------------------------------------------------- #
# BandRMSE
# --------------------------------------------------------------------------- #
class BandRMSE:
    """逐頻段的像素加權 masked RMSE（官方評分公式）。"""

    def __init__(self, bands: Sequence[str] = BANDS):
        self.default_bands = tuple(bands)
        self.reset()

    def reset(self) -> None:
        self.sse = {b: 0.0 for b in BANDS}
        self.n = {b: 0 for b in BANDS}

    @torch.no_grad()
    def update(self, pred_db, target_db, mask, bands=None) -> None:
        names = _band_names(pred_db.shape[1], bands, self.default_bands)
        se, valid = _squared_error(pred_db, target_db, mask)
        for c, b in enumerate(names):
            s, n = _sse_n(se[:, c], valid[:, c])
            self.sse[b] += s
            self.n[b] += n

    def compute(self) -> dict:
        """``{"rmse415": …, "rmse58": …}``；沒有任何有效像素的頻段回傳 nan。只含有被 update 過的頻段。"""
        return {f"rmse{b}": _rmse(self.sse[b], self.n[b]) for b in BANDS if self.n[b] > 0 or b in self.default_bands}

    def counts(self) -> dict:
        return {f"n{b}": self.n[b] for b in BANDS}


# --------------------------------------------------------------------------- #
# 分組診斷
# --------------------------------------------------------------------------- #
def boundary_band(los: torch.Tensor, width: int = 3) -> torch.Tensor:
    """LOS 邊界帶：距離 LOS／非 LOS 交界 <= ``width`` 像素（棋盤距離）的像素。

    ``los``：(B,1,H,W) bool（1 = 看得到）。用 max-pool 做膨脹（任何鄰居是 LOS）與侵蝕（沒有鄰居是非 LOS），
    邊界帶 = 膨脹 且 非侵蝕。影像邊緣不當作邊界（max-pool 的補邊是 -inf）。
    """
    if los.ndim != 4:
        raise ValueError(f"los 必須是 (B,1,H,W)，拿到 {tuple(los.shape)}")
    x = los.to(torch.float32)
    k = 2 * int(width) + 1
    dil = F.max_pool2d(x, k, stride=1, padding=int(width)) > 0.5          # 窗內有 LOS
    ero = F.max_pool2d(1.0 - x, k, stride=1, padding=int(width)) < 0.5    # 窗內沒有非 LOS
    return dil & ~ero


def distance_bins(dist: torch.Tensor, edges: Sequence[float]) -> torch.Tensor:
    """把距離圖切成整數分段標籤（0 .. len(edges)），給 ``GroupedRMSE`` 的 pixel_groups 用。"""
    return torch.bucketize(dist, torch.as_tensor(list(edges), dtype=dist.dtype, device=dist.device), right=True)


def _groups_from_spec(name: str, g: torch.Tensor):
    """bool → 一組（名稱 name）；整數標籤 → 每個值一組（名稱 name=值）。回傳 [(group_name, bool 張量)]。"""
    if g.dtype == torch.bool:
        return [(name, g)]
    if g.is_floating_point():
        raise ValueError(f"分組 {name!r} 必須是 bool 或整數標籤，拿到 {g.dtype}")
    return [(f"{name}={int(v)}", g == v) for v in torch.unique(g).tolist()]


class GroupedRMSE:
    """同一份預測依像素分組或樣本分組累加 masked RMSE。

    ``update(pred_db, target_db, mask, pixel_groups=None, sample_groups=None, bands=None)``
    - ``pixel_groups``：``{name: tensor}``，tensor 為 (B,1|C,H,W) 的 bool（一組），或整數標籤圖
      （每個值一組，組名 ``name=值``，例如 ``distance_bins`` 的輸出）。
    - ``sample_groups``：``{name: tensor}``，tensor 為 (B,) 的 bool 或整數標籤（例如 ``n_tx``，組名 ``n_tx=51``）。
    每組的有效像素 = ``mask & 該組``。``compute()`` 回傳
    ``{組名: {"rmse415":…, "rmse58":…, "n415":…, "n58":…}}``（只含有出現過的頻段）。
    """

    def __init__(self, bands: Sequence[str] = BANDS):
        self.default_bands = tuple(bands)
        self.reset()

    def reset(self) -> None:
        self.acc: dict[str, dict[str, list]] = {}      # 組名 -> 頻段 -> [sse, n]

    def _add(self, group: str, band: str, sse: float, n: int) -> None:
        slot = self.acc.setdefault(group, {}).setdefault(band, [0.0, 0])
        slot[0] += sse
        slot[1] += n

    @torch.no_grad()
    def update(self, pred_db, target_db, mask, pixel_groups: Optional[Mapping] = None,
               sample_groups: Optional[Mapping] = None, bands=None) -> None:
        names = _band_names(pred_db.shape[1], bands, self.default_bands)
        se, valid = _squared_error(pred_db, target_db, mask)
        specs = []   # (組名, 可廣播成 (B,C,H,W) 的 bool)
        for name, g in (pixel_groups or {}).items():
            if g.ndim != 4:
                raise ValueError(f"pixel_groups[{name!r}] 必須是 (B,1|C,H,W)")
            specs += _groups_from_spec(name, g)
        for name, g in (sample_groups or {}).items():
            if g.ndim != 1 or g.shape[0] != pred_db.shape[0]:
                raise ValueError(f"sample_groups[{name!r}] 必須是 ({pred_db.shape[0]},)")
            specs += [(n_, b_.view(-1, 1, 1, 1)) for n_, b_ in _groups_from_spec(name, g)]
        for gname, gm in specs:
            gm = gm.to(se.device)
            for c, b in enumerate(names):
                gc = gm[:, c] if gm.ndim == 4 and gm.shape[1] == len(names) and len(names) > 1 else gm[:, 0]
                v = valid[:, c] & gc
                s = float(torch.where(v, se[:, c], torch.zeros((), dtype=se.dtype, device=se.device)).sum().item())
                self._add(gname, b, s, int(v.sum().item()))

    def compute(self) -> dict:
        out = {}
        for gname, per_band in self.acc.items():
            row = {}
            for b in BANDS:
                if b in per_band:
                    row[f"rmse{b}"] = _rmse(*per_band[b])
                    row[f"n{b}"] = per_band[b][1]
            out[gname] = row
        return out


# --------------------------------------------------------------------------- #
# 逐樣本誤差與成對 bootstrap
# --------------------------------------------------------------------------- #
class PerSample:
    """累加每個樣本、每個頻段的平方誤差總和與有效像素數；``save`` 存成 npz。

    npz 欄位：``row``（N,）、``hm_row``（N,）、``n_tx``（N,）、``sse``（N,2，float64）、``n``（N,2，int64）、
    ``bands``（["415","58"]）；update 有給 ``terrain_id`` 時另有 ``terrain_id``（N,，官方 index 的 terrain_id，
    字串或整數；母圖分群的誤差棒要用）。``sse``／``n`` 的兩欄依 ``BANDS`` 順序；沒評估的頻段為 0。
    同一個 ``row`` 若分多次 update（例如 band_cond 把一個樣本拆成兩筆），``save`` 時會合併成一列。
    """

    def __init__(self, bands: Sequence[str] = BANDS):
        self.default_bands = tuple(bands)
        self.reset()

    def reset(self) -> None:
        self._row, self._hm_row, self._n_tx, self._sse, self._n = [], [], [], [], []
        self._tid = []

    @torch.no_grad()
    def update(self, pred_db, target_db, mask, row, hm_row, n_tx, bands=None, terrain_id=None) -> None:
        b_ = pred_db.shape[0]
        names = _band_names(pred_db.shape[1], bands, self.default_bands)
        se, valid = _squared_error(pred_db, target_db, mask)
        sse = np.zeros((b_, 2), np.float64)
        n = np.zeros((b_, 2), np.int64)
        for c, b in enumerate(names):
            j = BANDS.index(b)
            sse[:, j] = se[:, c].sum(dim=(1, 2)).cpu().numpy()
            n[:, j] = valid[:, c].sum(dim=(1, 2)).cpu().numpy()
        for arr, dst in ((row, self._row), (hm_row, self._hm_row), (n_tx, self._n_tx)):
            a = arr.detach().cpu().numpy() if isinstance(arr, torch.Tensor) else np.asarray(arr)
            if a.shape != (b_,):
                raise ValueError(f"row/hm_row/n_tx 的形狀必須是 ({b_},)，拿到 {a.shape}")
            dst.append(a.astype(np.int64))
        self._sse.append(sse)
        self._n.append(n)
        if terrain_id is not None:
            t = np.asarray(terrain_id)
            if t.shape != (b_,):
                raise ValueError(f"terrain_id 的形狀必須是 ({b_},)，拿到 {t.shape}")
            self._tid.append(t)

    def arrays(self) -> dict:
        if not self._row:
            return {"row": np.zeros(0, np.int64), "hm_row": np.zeros(0, np.int64), "n_tx": np.zeros(0, np.int64),
                    "sse": np.zeros((0, 2)), "n": np.zeros((0, 2), np.int64), "bands": np.array(BANDS)}
        row = np.concatenate(self._row)
        hm = np.concatenate(self._hm_row)
        ntx = np.concatenate(self._n_tx)
        sse = np.concatenate(self._sse)
        n = np.concatenate(self._n)
        uniq, first, inv = np.unique(row, return_index=True, return_inverse=True)
        sse_m = np.zeros((len(uniq), 2), np.float64)
        n_m = np.zeros((len(uniq), 2), np.int64)
        np.add.at(sse_m, inv, sse)
        np.add.at(n_m, inv, n)
        out = {"row": uniq, "hm_row": hm[first], "n_tx": ntx[first], "sse": sse_m, "n": n_m,
               "bands": np.array(BANDS)}
        if self._tid and len(self._tid) == len(self._row):
            out["terrain_id"] = np.concatenate(self._tid)[first]
        return out

    def save(self, path: Union[str, Path]) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, **self.arrays())

    def rmse(self) -> dict:
        a = self.arrays()
        return {f"rmse{b}": _rmse(float(a["sse"][:, j].sum()), int(a["n"][:, j].sum())) for j, b in enumerate(BANDS)}


def _load_per_sample(x) -> dict:
    if isinstance(x, (str, Path)):
        with np.load(x) as z:
            return {k: z[k] for k in z.files}
    if hasattr(x, "files"):                      # NpzFile
        return {k: x[k] for k in x.files}
    return dict(x)


def _align_pair(A: dict, B: dict, group_key=None):
    """用 row 對齊兩份 per_sample，回傳 (rows, ia, ib, tinv, g)。group_key 為 None 時按地形（hm_row）分群，
    否則用 A（也要和 B 一致，如果 B 有）的該欄位當分群標籤（例如母圖編號）。"""
    rows = np.intersect1d(A["row"], B["row"])
    if len(rows) == 0:
        raise ValueError("兩份 per_sample 沒有共同的 row")
    ia = np.searchsorted(A["row"], rows) if np.all(np.diff(A["row"]) > 0) else _index_of(A["row"], rows)
    ib = np.searchsorted(B["row"], rows) if np.all(np.diff(B["row"]) > 0) else _index_of(B["row"], rows)
    if not np.array_equal(A["hm_row"][ia], B["hm_row"][ib]):
        raise ValueError("兩份 per_sample 的 hm_row 對不上（不是同一個切分？）")
    key = "hm_row" if group_key is None else group_key
    if key not in A:
        raise ValueError(f"per_sample 沒有分群欄位 {key!r}（可用：{sorted(A)}）")
    if key in B and not np.array_equal(np.asarray(A[key])[ia], np.asarray(B[key])[ib]):
        raise ValueError(f"兩份 per_sample 的 {key} 對不上")
    _, tinv = np.unique(np.asarray(A[key])[ia], return_inverse=True)
    return rows, ia, ib, tinv.reshape(-1), int(tinv.max()) + 1


def _group_sums(A, B, ia, ib, tinv, g, j):
    sa = np.bincount(tinv, weights=A["sse"][ia, j], minlength=g)
    sb = np.bincount(tinv, weights=B["sse"][ib, j], minlength=g)
    na = np.bincount(tinv, weights=A["n"][ia, j].astype(np.float64), minlength=g)
    nb = np.bincount(tinv, weights=B["n"][ib, j].astype(np.float64), minlength=g)
    return sa, sb, na, nb


def _ci(x: np.ndarray) -> tuple[float, float, float]:
    x = x[np.isfinite(x)]
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def paired_bootstrap(npz_a, npz_b, n_boot: int = 2000, seed: int = 0, group_key=None) -> dict:
    """按群重抽的成對 bootstrap。預設按地形（``hm_row``）；``group_key`` 可指定 npz 內的另一個欄位
    （例如把地形對到母圖分量後的編號，見 tools/compare_runs.py）。

    ``npz_a``、``npz_b``：``PerSample.save`` 的 npz 路徑（或已載入的 dict／NpzFile）。兩邊用 ``row`` 對齊
    （取交集）。每次重抽：把群有放回地抽 G 次（G = 群數），兩個 run 用同一組抽樣，重算各自的
    pooled masked RMSE。差 = RMSE_a − RMSE_b（正值表示 a 比較差、b 比較好）。

    回傳 ``{"415": {...}, "58": {...}, "n_samples": …, "n_terrains": …, "n_groups": …, "combined": {...}}``，
    每個頻段含 ``rmse_a``、``rmse_b``、``diff_obs``（全資料的差）、``diff_mean``（bootstrap 平均）、
    ``ci_low``、``ci_high``（95% 百分位區間）。``combined``（兩個頻段都有資料時）= 以 b 為基準時 a 的兩頻段
    RMSE 比值的平均（0.5 × (a415/b415 + a58/b58)，小於 1 表示 a 比較好），含 ``obs``、``mean``、``ci_low``、``ci_high``。
    ``n_terrains`` 是不同 hm_row 的數量；``n_groups`` 是實際用來重抽的群數。
    """
    return _paired_bootstrap(_load_per_sample(npz_a), _load_per_sample(npz_b), n_boot, seed, group_key)


def _paired_bootstrap(A: dict, B: dict, n_boot: int, seed: int, group_key) -> dict:
    rows, ia, ib, tinv, g = _align_pair(A, B, group_key)
    rng = np.random.default_rng(seed)
    idx_all = rng.integers(0, g, size=(n_boot, g))     # 兩個頻段共用同一組抽樣

    out = {"n_samples": int(len(rows)), "n_terrains": int(np.unique(A["hm_row"][ia]).size), "n_groups": int(g)}
    ratio_obs, ratio_boot = [], []
    for j, band in enumerate(BANDS):
        sa, sb, na, nb = _group_sums(A, B, ia, ib, tinv, g, j)
        if na.sum() == 0 or nb.sum() == 0:
            continue
        ra, rb = _rmse(sa.sum(), na.sum()), _rmse(sb.sum(), nb.sum())
        da_all = np.empty(n_boot)
        db_all = np.empty(n_boot)
        for s in range(0, n_boot, 256):
            ix = idx_all[s:s + 256]
            with np.errstate(invalid="ignore", divide="ignore"):
                da_all[s:s + 256] = np.sqrt(sa[ix].sum(1) / na[ix].sum(1))
                db_all[s:s + 256] = np.sqrt(sb[ix].sum(1) / nb[ix].sum(1))
        diffs = da_all - db_all
        mean, lo, hi = _ci(diffs)
        out[band] = {"rmse_a": ra, "rmse_b": rb, "diff_obs": ra - rb, "diff_mean": mean,
                     "ci_low": lo, "ci_high": hi}
        ratio_obs.append(ra / rb)
        ratio_boot.append(da_all / db_all)
    if len(ratio_obs) == 2:
        comb = 0.5 * (ratio_boot[0] + ratio_boot[1])
        mean, lo, hi = _ci(comb)
        out["combined"] = {"obs": 0.5 * (ratio_obs[0] + ratio_obs[1]), "mean": mean, "ci_low": lo, "ci_high": hi}
    return out


def paired_bootstrap_multi(npz_as, npz_bs, n_boot: int = 2000, seed: int = 0, group_key=None) -> dict:
    """多個 seed：``npz_as[i]`` 與 ``npz_bs[i]`` 配成一對（同一個 seed）。每一對各自做 ``paired_bootstrap``
    （同樣的 seed 參數，所以所有對用同一組群的重抽）；另外回報各頻段與 combined 的「各對平均」與「對之間的標準差
    （ddof=1，只有一對時為 None）」，以及 seed 平均後的差的 bootstrap 區間（各對共用重抽，只反映地形／母圖抽樣的
    不確定性，量不到 seed 之間的訓練隨機性，後者看 sd_across_seeds）。"""
    As = [_load_per_sample(x) for x in npz_as]
    Bs = [_load_per_sample(x) for x in npz_bs]
    if len(As) != len(Bs) or not As:
        raise ValueError("npz_as 與 npz_bs 要一樣多、至少一個")
    pairs = [_paired_bootstrap(a, b, n_boot, seed, group_key) for a, b in zip(As, Bs)]
    # 各對共用同一組重抽 → 平均差的區間
    aligned = [_align_pair(a, b, group_key) for a, b in zip(As, Bs)]
    g0 = aligned[0][4]
    if any(al[4] != g0 for al in aligned) or any(len(al[0]) != len(aligned[0][0]) for al in aligned):
        raise ValueError("各對的樣本或群數不一致")
    idx_all = np.random.default_rng(seed).integers(0, g0, size=(n_boot, g0))
    summary: dict = {}
    per_band_boot = {}
    for j, band in enumerate(BANDS):
        if not all(band in p for p in pairs):
            continue
        diffs_obs = np.array([p[band]["diff_obs"] for p in pairs])
        boot = np.zeros(n_boot)
        for (rows, ia, ib, tinv, g), a, b in zip(aligned, As, Bs):
            sa, sb, na, nb = _group_sums(a, b, ia, ib, tinv, g, j)
            with np.errstate(invalid="ignore", divide="ignore"):
                boot += np.sqrt(sa[idx_all].sum(1) / na[idx_all].sum(1)) - np.sqrt(sb[idx_all].sum(1) / nb[idx_all].sum(1))
        boot /= len(pairs)
        per_band_boot[band] = boot
        m, lo, hi = _ci(boot)
        summary[band] = {"diff_mean_over_seeds": float(diffs_obs.mean()),
                         "sd_across_seeds": float(diffs_obs.std(ddof=1)) if len(pairs) > 1 else None,
                         "rmse_a_mean": float(np.mean([p[band]["rmse_a"] for p in pairs])),
                         "rmse_b_mean": float(np.mean([p[band]["rmse_b"] for p in pairs])),
                         "ci_low": lo, "ci_high": hi}
    if all("combined" in p for p in pairs):
        obs = np.array([p["combined"]["obs"] for p in pairs])
        boot = np.zeros(n_boot)
        for (rows, ia, ib, tinv, g), a, b in zip(aligned, As, Bs):
            r = []
            for j in range(2):
                sa, sb, na, nb = _group_sums(a, b, ia, ib, tinv, g, j)
                with np.errstate(invalid="ignore", divide="ignore"):
                    r.append(np.sqrt(sa[idx_all].sum(1) / na[idx_all].sum(1)) / np.sqrt(sb[idx_all].sum(1) / nb[idx_all].sum(1)))
            boot += 0.5 * (r[0] + r[1])
        boot /= len(pairs)
        m, lo, hi = _ci(boot)
        summary["combined"] = {"mean_over_seeds": float(obs.mean()),
                               "sd_across_seeds": float(obs.std(ddof=1)) if len(pairs) > 1 else None,
                               "ci_low": lo, "ci_high": hi}
    return {"pairs": pairs, "summary": summary, "n_pairs": len(pairs)}


def _index_of(arr: np.ndarray, rows: np.ndarray) -> np.ndarray:
    order = np.argsort(arr, kind="stable")
    return order[np.searchsorted(arr[order], rows)]


def combined_score(rmse415: float, rmse58: float, base415: float, base58: float) -> float:
    """綜合分數 = 兩個頻段「RMSE ÷ baseline RMSE」的平均（越低越好）。"""
    return 0.5 * (rmse415 / base415 + rmse58 / base58)
