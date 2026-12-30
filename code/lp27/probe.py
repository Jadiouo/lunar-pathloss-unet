"""像素級探針（screening-protocol 第二關 (b)）：不花 GPU，量每個候選特徵「在單一像素上」能多解釋多少 pathloss。

    python -m lp27.probe --data-root <dir> --splits <splits_v1.json> --out <dir> [--n-samples 600] [--pixels 3000] [--seed 0]

流程
    1. 從 scr_train 抽樣本（一半來自多發射器地形、每塊地形最多 2 個發射器；一半來自單發射器地形），
       按「地形」分成擬合用（約 2/3）與評估用（約 1/3），兩層（多／單）各自切，同一塊地形一定在同一側。
    2. 每個樣本算全部特徵（既有 + 新增），每個頻段各自隨機取 --pixels 個有效（mask = 1）像素。
       所有特徵組用同一批像素（只是取不同的欄），所以比較是公平的。
    3. 每個頻段、每個特徵組各擬合一個 HistGradientBoostingRegressor（固定 300 次迭代、不提早停止）與一個 Ridge
       （純 numpy 實作，標準化後 alpha = 1）；目標是 pathloss（dB）。評估指標是評估集上的 RMSE，分全部／LOS／非 LOS。
    4. 特徵組：base、raw、base+X（每個候選一次）、all；對 all 算 permutation importance。
    5. 輸出 <out>/probe_results.json（每擬合完一組就更新一次，被中斷也保留已完成的部分）。

沒有 sklearn 時只跑 Ridge 路徑（印警告）。打包工具會傳進來但用不到的參數（--config、--set、--device、--run-id）
會被接受並忽略；--max-minutes 當作整支的硬上限（超過 85% 就不再開新的特徵組，輸出已完成的部分）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from .data.batch import BANDS
from .data.splits import load_splits
from .data.store import ArrayStore
from .features import DIST2D_SCALE, FEATURE_NAMES, FEATURES
from .features_extra import EXTRA_FEATURE_NAMES, EXTRA_FEATURES, compute_any

BASE = ("logdist3d", "los", "clearance", "hm_rel")
RAW = ("dist2d", "hm_rel")
EXISTING_CANDIDATES = ("dist2d", "elev_angle", "horizon_margin", "blocked_frac", "blocked_len", "obst_count",
                       "slope", "curv", "incidence_cos", "dxdy")
CANDIDATES = EXISTING_CANDIDATES + tuple(EXTRA_FEATURE_NAMES)
ALL_NAMES = tuple(FEATURE_NAMES) + tuple(EXTRA_FEATURE_NAMES)
# 卷積自己算得出來的局部特徵：探針會高估，晉級門檻較高（screening-protocol 第二關 (b)）
LOCAL_FEATURES = ("slope", "curv", "normals", "curv_ms", "tpi_ms", "tophat")
PROMOTE_DELTA = 0.05  # dB
PROMOTE_DELTA_LOCAL = 0.10  # dB
PROMOTE_TOP_K = 6
RIDGE_ALPHA = 1.0
HGB_PARAMS = dict(max_iter=300, learning_rate=0.1, max_leaf_nodes=63, random_state=0, early_stopping=False)
SUBSETS = ("all", "los", "nolos")

# backlog 編號 -> 特徵（只用於輸出表）
BACKLOG = {
    "obst_count": "004", "obst_count_raw": "004", "cross_count": "004", "blocked_len": "005", "cross_sec": "006",
    "horizon_margin": "007", "blocked_frac": "008", "shadow_height": "009", "first_block_dist": "010",
    "last_block_dist": "010", "los_sdf": "011", "incidence_cos": "014", "elev_angle": "015", "azimuth": "015",
    "irradiance": "016", "slope": "021", "normals": "021", "curv": "022", "curv_ms": "022", "tpi_ms": "023",
    "skyview": "024", "tophat": "027", "dxdy": "029", "border_dist": "029",
    "eff_height": "101", "profile_gap": "102",
    "clearance_fine": "103", "clearance_mid": "103", "covis": "017", "fresnel_nu": "B",
    "cross_angle": "P16", "rx_facet": "P16", "covis_far": "P16", "covis_far3": "S20", "covis_bin": "S21", "covis_bin2": "S21",
    "covis_ring3bin": "S22", "covis_ds3r": "S22",
}
# LOS 像素的距離分段表（公尺，水平距離 = dist2d）：衝著「LOS 區、遠距離」誤差來的 eff_height、profile_gap 用
DIST_BIN_EDGES = (0.0, 20.0, 50.0, 100.0, 150.0, float("inf"))
DIST_BIN_LABELS = ("0-20", "20-50", "50-100", "100-150", "150+")
DIST_TABLE_GROUPS = ("base", "base+eff_height", "base+profile_gap", "all")


def log(msg: str, t0: float | None = None) -> None:
    pre = f"[{time.time() - t0:7.1f}s] " if t0 is not None else ""
    print(pre + msg, flush=True)


# ---------------------------------------------------------------- 欄位與特徵組

def channel_layout(names=ALL_NAMES):
    """回傳 (欄位名稱清單, {特徵名稱: [欄位索引]})。多通道特徵的欄名為 name[i]。"""
    cols, cmap = [], {}
    for n in names:
        spec = FEATURES.get(n) or EXTRA_FEATURES[n]
        idx = []
        for i in range(spec.channels):
            idx.append(len(cols))
            cols.append(n if spec.channels == 1 else f"{n}[{i}]")
        cmap[n] = idx
    return cols, cmap


def make_groups():
    """特徵組：名稱 -> 特徵名稱清單（依評估順序）。"""
    g = {"base": list(BASE), "raw": list(RAW), "all": list(ALL_NAMES)}
    for x in CANDIDATES:
        g[f"base+{x}"] = list(BASE) + [x]
    return g


# ---------------------------------------------------------------- 模型

def rmse(y, p) -> float:
    d = np.asarray(y, np.float64) - np.asarray(p, np.float64)
    return float(np.sqrt(np.mean(d * d))) if d.size else float("nan")


def rmse_subsets(y, p, los) -> dict:
    los = los.astype(bool)
    return {"all": rmse(y, p), "los": rmse(y[los], p[los]), "nolos": rmse(y[~los], p[~los])}


def rmse_los_by_distance(y, p, los, dist_m) -> dict:
    """只看 LOS 像素，按水平距離（公尺）分段的 RMSE；{標籤: {"rmse", "n"}}。"""
    los = los.astype(bool)
    out = {}
    for lab, lo, hi in zip(DIST_BIN_LABELS, DIST_BIN_EDGES[:-1], DIST_BIN_EDGES[1:]):
        m = los & (dist_m >= lo) & (dist_m < hi)
        out[lab] = {"rmse": rmse(y[m], p[m]), "n": int(m.sum())}
    return out


class Ridge:
    """標準化後的 Ridge（含截距，截距不懲罰）。純 numpy，分塊累加，不複製整個 float64 矩陣。"""

    def __init__(self, alpha=RIDGE_ALPHA):
        self.alpha = alpha

    def fit(self, X, y, chunk=200_000):
        n, c = X.shape
        self.mean = X.mean(0, dtype=np.float64)
        sd = X.std(0, dtype=np.float64)
        self.std = np.where(sd > 1e-12, sd, 1.0)
        ym = float(np.mean(y, dtype=np.float64))
        A = np.zeros((c, c))
        b = np.zeros(c)
        for s in range(0, n, chunk):
            Z = (X[s:s + chunk].astype(np.float64) - self.mean) / self.std
            A += Z.T @ Z
            b += Z.T @ (y[s:s + chunk].astype(np.float64) - ym)
        self.w = np.linalg.solve(A + self.alpha * np.eye(c), b)
        self.b = ym
        return self

    def predict(self, X, chunk=200_000):
        out = np.empty(len(X))
        for s in range(0, len(X), chunk):
            out[s:s + chunk] = ((X[s:s + chunk].astype(np.float64) - self.mean) / self.std) @ self.w + self.b
        return out

    def coef_raw(self):
        """原始尺度的係數與截距：pl = sum(coef_raw * x) + intercept_raw。"""
        coef = self.w / self.std
        return coef, float(self.b - np.sum(coef * self.mean))


def have_sklearn() -> bool:
    try:
        import sklearn  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def make_hgb(max_iter=None):
    from sklearn.ensemble import HistGradientBoostingRegressor  # 本機沒有 sklearn（Kaggle 映像有），所以在函式內才 import
    p = dict(HGB_PARAMS)
    if max_iter is not None:
        p["max_iter"] = int(max_iter)
    return HistGradientBoostingRegressor(**p)


# ---------------------------------------------------------------- 取樣

def choose_samples(store, rows, n_samples, rng, max_tx_per_terrain=2):
    """從 rows（train 的列號）抽 n_samples 個，回傳 (列號, 地形編號, 層 0=單/1=多)。

    一半來自多發射器地形（每塊地形最多 max_tx_per_terrain 個），一半來自單發射器地形（每塊 1 個）；
    某一層的地形不夠時，用另一層補不足的名額。"""
    rows = np.asarray(rows, np.int64)
    hm_row = store.index["hm_row"][rows]
    n_tx = store.index["n_tx"][rows]
    n_multi_want = n_samples // 2
    multi_rows, single_rows = rows[n_tx > 1], rows[n_tx <= 1]

    def pick(pool, want, per):
        if want <= 0 or pool.size == 0:
            return np.empty(0, np.int64)
        terr = np.unique(store.index["hm_row"][pool])
        rng.shuffle(terr)
        out = []
        for t in terr:
            r = pool[store.index["hm_row"][pool] == t]
            out.append(rng.permutation(r)[:per])
            if sum(len(o) for o in out) >= want:
                break
        return np.concatenate(out)[:want]

    m = pick(multi_rows, n_multi_want, max_tx_per_terrain)
    s = pick(single_rows, n_samples - len(m), 1)
    if len(s) < n_samples - len(m):  # 單發射器地形不夠，用多發射器補
        extra = pick(np.setdiff1d(multi_rows, m), n_samples - len(m) - len(s), max_tx_per_terrain)
        m = np.concatenate([m, extra])
    sel = np.concatenate([m, s]).astype(np.int64)
    layer = np.concatenate([np.ones(len(m), int), np.zeros(len(s), int)])
    return sel, store.index["hm_row"][sel], layer


def split_by_terrain(terr, layer, rng, fit_frac=2 / 3):
    """依地形切：每一層各自洗牌地形，前 fit_frac 進擬合集。回傳 bool 陣列 is_fit。"""
    is_fit = np.zeros(len(terr), bool)
    for ly in (0, 1):
        ts = np.unique(terr[layer == ly])
        rng.shuffle(ts)
        k = int(round(len(ts) * fit_frac))
        if len(ts) >= 2:
            k = min(max(k, 1), len(ts) - 1)
        is_fit |= np.isin(terr, ts[:k]) & (layer == ly)
    return is_fit


def fallback_rows(store, rng, holdout_frac=0.1):
    """沒有 splits 檔：用 index 自己按地形切，留 holdout_frac 的地形不用（等同 scr_holdout）。"""
    terr = np.unique(store.index["hm_row"])
    rng.shuffle(terr)
    hold = terr[:max(1, int(round(len(terr) * holdout_frac)))] if len(terr) > 1 else terr[:0]
    return np.nonzero(~np.isin(store.index["hm_row"], hold))[0].astype(np.int64)


# ---------------------------------------------------------------- 特徵與像素

def time_features(store, rows, cfg, names, n_time, t0):
    """每個特徵單獨計算的時間（毫秒/樣本，CPU，單一樣本一批）。先暖機一次。"""
    b = store.get(rows[:n_time])
    hm = torch.from_numpy(b["hm"])
    tx = torch.from_numpy(b["tx_rc"])
    compute_any(hm[:1], tx[:1], list(names), cfg)  # 暖機
    out = {}
    for n in names:
        t = time.perf_counter()
        for i in range(len(hm)):
            compute_any(hm[i:i + 1], tx[i:i + 1], [n], cfg)
        out[n] = (time.perf_counter() - t) / len(hm) * 1000.0
    t = time.perf_counter()
    for i in range(len(hm)):
        compute_any(hm[i:i + 1], tx[i:i + 1], list(names), cfg)
    out["__all_together__"] = (time.perf_counter() - t) / len(hm) * 1000.0
    return out


def extract_pixels(store, sel, pixels, cfg, rng, t0, log_every=50):
    """每個樣本算全部特徵，每個頻段各取 pixels 個有效像素。回傳 {band: (X, y, sample_idx)}。"""
    names = list(ALL_NAMES)
    C = sum((FEATURES.get(n) or EXTRA_FEATURES[n]).channels for n in names)
    Xs = {b: [] for b in BANDS}
    ys = {b: [] for b in BANDS}
    ids = {b: [] for b in BANDS}
    for i, row in enumerate(sel):
        d = store.get(np.array([row]))
        f = compute_any(torch.from_numpy(d["hm"]), torch.from_numpy(d["tx_rc"]), names, cfg)[0]  # (C,H,W)
        flat = f.reshape(C, -1).numpy()
        for j, b in enumerate(BANDS):
            valid = np.nonzero(d["mask"][0, j].reshape(-1))[0]
            if valid.size == 0:
                continue
            pick = rng.choice(valid, size=min(pixels, valid.size), replace=False)
            Xs[b].append(np.ascontiguousarray(flat[:, pick].T, dtype=np.float32))
            ys[b].append(d["pl"][0, j].reshape(-1)[pick].astype(np.float32))
            ids[b].append(np.full(pick.size, i, np.int32))
        if (i + 1) % log_every == 0 or i + 1 == len(sel):
            log(f"特徵與像素：{i + 1}/{len(sel)} 個樣本", t0)
    return {b: (np.concatenate(Xs[b]), np.concatenate(ys[b]), np.concatenate(ids[b])) for b in BANDS}


# ---------------------------------------------------------------- 晉級判定

def compute_promotion(results) -> dict:
    """依 開發筆記（未公開） 第二關 (b)：單獨加到 base 讓任一頻段 RMSE 降 >= 0.05 dB
    （局部特徵 >= 0.10 dB），或在 all 的 permutation importance 排前六（任一頻段）。
    比較用 HGB 的「全部像素」RMSE；沒有 HGB 時用 Ridge。多通道特徵看整組一起加的結果。"""
    key = "hgb" if results.get("models", {}).get("hgb") else "ridge"
    base = results["groups"].get("base", {}).get(key)
    out = {}
    if not base:
        return out
    perm = results.get("perm_importance", {})
    for x in CANDIDATES:
        g = results["groups"].get(f"base+{x}", {}).get(key)
        if not g:
            continue
        thr = PROMOTE_DELTA_LOCAL if x in LOCAL_FEATURES else PROMOTE_DELTA
        delta = {b: g[b]["all"] - base[b]["all"] for b in BANDS}
        by_delta = any(delta[b] <= -thr + 1e-9 for b in BANDS)  # 1e-9：容許浮點誤差
        ranks = {b: perm.get(b, {}).get("rank", {}).get(x) for b in BANDS}
        by_imp = any(r is not None and r <= PROMOTE_TOP_K for r in ranks.values())
        out[x] = {"model": key, "threshold_db": thr, "local": x in LOCAL_FEATURES,
                  "delta_all": delta, "perm_rank": ranks, "by_delta": bool(by_delta),
                  "by_importance": bool(by_imp), "promote": bool(by_delta or by_imp)}
    return out


# ---------------------------------------------------------------- 主流程

def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def estimate_seconds(n_samples, pixels, feat_ms, hgb_cal, groups, cmap, fit_frac=2 / 3):
    """粗估總時間（秒）：特徵 + 每個組每個頻段一次 HGB 擬合（對列數與欄數線性縮放）+ permutation importance。"""
    t_feat = n_samples * feat_ms / 1000.0
    rows = n_samples * pixels * fit_frac
    t_fit = 0.0
    if hgb_cal:
        cal_s, cal_rows, cal_cols = hgb_cal
        for g, names in groups.items():
            ncol = sum(len(cmap[n]) for n in names)
            t_fit += 2 * cal_s * (rows / cal_rows) * (max(ncol, 2) / cal_cols) ** 0.8
        t_fit *= 0.26  # 經驗校正：v1 在 Kaggle CPU 上實測，模型階段只有線性縮放估計的 0.22 倍；0.26 略保守（含 permutation importance）
    return t_feat, t_fit


def calibrate_hgb(max_iter):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50_000, 5)).astype(np.float32)
    y = (X[:, 0] * 3 + np.sin(X[:, 1]) + rng.standard_normal(50_000) * 0.3).astype(np.float32)
    t = time.perf_counter()
    make_hgb(max_iter).fit(X, y)
    return time.perf_counter() - t, 50_000, 5


def run(args) -> dict:
    t0 = time.time()
    torch.set_num_threads(max(1, args.threads))
    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "probe_results.json")
    rng = np.random.default_rng(args.seed)
    store = ArrayStore(args.data_root, "train")
    cfg = {"hm_range": store.hm_range}
    use_hgb = "hgb" in args.models and have_sklearn()
    if "hgb" in args.models and not use_hgb:
        log("警告：沒有 sklearn，只跑 Ridge 路徑（HGB 略過）", t0)
    cols, cmap = channel_layout()
    groups = make_groups()

    # ---- 列號
    if args.splits and os.path.isfile(args.splits):
        sp = load_splits(args.splits)
        rows = sp["scr_train"]
        splits_used = os.path.basename(args.splits)
        log(f"使用 splits {splits_used}：scr_train {len(rows)} 個樣本", t0)
    else:
        rows = fallback_rows(store, rng)
        splits_used = None
        log(f"警告：沒有 splits 檔（--splits={args.splits!r}），改用 index 自己按地形切（留 10% 地形不用）；"
            f"可用樣本 {len(rows)}", t0)

    # ---- 計時與估計，必要時降低樣本數
    n_samples = min(args.n_samples, len(rows))
    cal_rows = rows[rng.permutation(len(rows))[:args.time_samples]]
    ms = time_features(store, cal_rows, cfg, ALL_NAMES, len(cal_rows), t0)
    log("每個特徵的單獨計算時間（ms/樣本）：" + ", ".join(f"{k}={v:.0f}" for k, v in ms.items() if k != "__all_together__"), t0)
    log(f"全部特徵一起算：{ms['__all_together__']:.0f} ms/樣本", t0)
    hgb_cal = calibrate_hgb(args.hgb_iter) if use_hgb else None
    t_feat, t_fit = estimate_seconds(n_samples, args.pixels, ms["__all_together__"], hgb_cal, groups, cmap)
    est = t_feat + t_fit
    budget = args.budget_minutes * 60.0
    n_requested = n_samples
    log(f"估計：特徵 {t_feat / 60:.1f} 分 + 模型 {t_fit / 60:.1f} 分 = {est / 60:.1f} 分鐘（預算 {args.budget_minutes} 分鐘，"
        f"n_samples={n_samples}、pixels={args.pixels}）", t0)
    if est > budget:
        n_samples = max(60, int(n_samples * budget / est))
        n_samples = min(n_samples, len(rows))
        log(f"估計超過預算，把 n_samples 從 {n_requested} 降到 {n_samples}", t0)

    # ---- 抽樣、切分、算特徵
    sel, terr, layer = choose_samples(store, rows, n_samples, rng)
    is_fit = split_by_terrain(terr, layer, rng)
    log(f"樣本 {len(sel)}：多發射器地形 {int((layer == 1).sum())}、單發射器 {int((layer == 0).sum())}；"
        f"擬合 {int(is_fit.sum())}／評估 {int((~is_fit).sum())}（地形：擬合 {np.unique(terr[is_fit]).size}、"
        f"評估 {np.unique(terr[~is_fit]).size}，無重疊）", t0)
    assert not set(terr[is_fit]) & set(terr[~is_fit])
    t_f = time.time()
    data = extract_pixels(store, sel, args.pixels, cfg, rng, t0)
    t_feat_real = time.time() - t_f

    li = cmap["los"][0]
    fit_m = {b: is_fit[data[b][2]] for b in BANDS}
    n_pix = {b: {"fit": int(fit_m[b].sum()), "eval": int((~fit_m[b]).sum())} for b in BANDS}
    log(f"像素：{n_pix}", t0)

    results = {
        "meta": {"seed": args.seed, "n_samples_requested": n_requested, "n_samples": int(len(sel)),
                 "pixels_per_sample_band": args.pixels, "splits": splits_used, "models_run": sorted(
                     (["hgb"] if use_hgb else []) + ["ridge"]),
                 "hgb_params": dict(HGB_PARAMS, max_iter=args.hgb_iter), "ridge_alpha": RIDGE_ALPHA,
                 "n_fit_samples": int(is_fit.sum()), "n_eval_samples": int((~is_fit).sum()),
                 "n_fit_terrains": int(np.unique(terr[is_fit]).size),
                 "n_eval_terrains": int(np.unique(terr[~is_fit]).size),
                 "n_multi_samples": int((layer == 1).sum()), "n_single_samples": int((layer == 0).sum()),
                 "feature_seconds": round(t_feat_real, 1), "estimate_minutes": round(est / 60, 1),
                 "columns": cols, "timed_out": False},
        "models": {"hgb": use_hgb, "ridge": True},
        "counts": {"pixels": n_pix},
        "timing_ms_per_sample": {k: round(v, 2) for k, v in ms.items()},
        "groups": {}, "perm_importance": {}, "ridge_coefs": {}, "corr_pairs": [], "promotion": {}, "los_dist_table": {},
    }
    _write_json(out_path, results)

    # ---- 相關係數（擬合集的一個子樣本）
    Xc = data[BANDS[0]][0][fit_m[BANDS[0]]]
    Xc = Xc[rng.permutation(len(Xc))[:200_000]].astype(np.float64)
    sd = Xc.std(0)
    keep = sd > 1e-9
    corr = np.full((len(cols), len(cols)), np.nan)
    kk = np.nonzero(keep)[0]
    corr[np.ix_(kk, kk)] = np.corrcoef(Xc[:, kk], rowvar=False)
    owner = {c: n for n, idx in cmap.items() for c in idx}
    pairs = []
    for a in range(len(cols)):
        for b in range(a + 1, len(cols)):
            r = corr[a, b]
            if np.isfinite(r) and abs(r) > 0.95:
                pairs.append({"a": cols[a], "b": cols[b], "r": round(float(r), 4),
                              "same_feature": owner[a] == owner[b]})
    pairs.sort(key=lambda p: -abs(p["r"]))
    results["corr_pairs"] = pairs
    results["constant_columns"] = [cols[i] for i in np.nonzero(~keep)[0]]
    results["corr_matrix"] = np.round(np.nan_to_num(corr, nan=0.0), 3).tolist()
    log(f"相關係數：|r|>0.95 的配對 {len(pairs)} 組", t0)

    hard_limit = args.max_minutes * 60 * 0.85 if args.max_minutes else None
    split_data = {}
    for b in BANDS:
        X, y, _ = data[b]
        fm = fit_m[b]
        split_data[b] = (X[fm], y[fm], X[~fm], y[~fm], X[~fm][:, li] > 0.5,
                         X[~fm][:, cmap["dist2d"][0]].astype(np.float64) * DIST2D_SCALE)

    def cols_of(names):
        return [c for n in names for c in cmap[n]]

    def fit_group(gname, names, models):
        ci = cols_of(names)
        res = {"features": list(names), "n_channels": len(ci)}
        for mname in models:
            res[mname] = {}
            for b in BANDS:
                Xf, yf, Xe, ye, los_e, dist_e = split_data[b]
                t = time.perf_counter()
                if mname == "ridge":
                    mdl = Ridge().fit(Xf[:, ci], yf)
                else:
                    mdl = make_hgb(args.hgb_iter).fit(Xf[:, ci], yf)
                pe = mdl.predict(Xe[:, ci])
                res[mname][b] = rmse_subsets(ye, pe, los_e)
                res[mname][b]["los_by_dist"] = rmse_los_by_distance(ye, pe, los_e, dist_e)
                res[mname][b]["fit_seconds"] = round(time.perf_counter() - t, 2)
                if mname == "ridge" and gname in ("base", "all"):
                    coef, icpt = mdl.coef_raw()
                    results["ridge_coefs"].setdefault(gname, {})[b] = {
                        "intercept": icpt, "coef_raw": {cols[c]: float(v) for c, v in zip(ci, coef)},
                        "coef_standardized": {cols[c]: float(v) for c, v in zip(ci, mdl.w)}}
                if mname == "hgb" and gname == "all":
                    results["_hgb_all"][b] = mdl
        return res

    results["_hgb_all"] = {}
    models = (["hgb"] if use_hgb else []) + ["ridge"]
    order = ["base", "raw", "all"] + [f"base+{x}" for x in CANDIDATES]
    for k, gname in enumerate(order):
        if hard_limit and time.time() - t0 > hard_limit:
            results["meta"]["timed_out"] = True
            log(f"超過硬上限（{args.max_minutes} 分鐘的 85%），略過剩下的 {len(order) - k} 組", t0)
            break
        res = fit_group(gname, groups[gname], models)
        results["groups"][gname] = res
        msg = []
        for m in models:
            msg.append(f"{m}: " + " ".join(f"{b}={res[m][b]['all']:.3f}" for b in BANDS))
        base = results["groups"].get("base")
        if base and gname != "base":
            m = models[0]
            msg.append("Δ" + m + "(vs base) " + " ".join(f"{b}={res[m][b]['all'] - base[m][b]['all']:+.3f}" for b in BANDS))
        log(f"[{k + 1}/{len(order)}] 組 {gname}（{res['n_channels']} 欄）  " + "  |  ".join(msg), t0)
        if gname == "all" and use_hgb:
            perm_importance(results, split_data, cols_of, cmap, args, rng, t0)
        results["promotion"] = compute_promotion(results)
        results["los_dist_table"] = build_dist_table(results)
        _write_json(out_path, {k2: v for k2, v in results.items() if k2 != "_hgb_all"})
    results.pop("_hgb_all", None)

    results["meta"]["total_minutes"] = round((time.time() - t0) / 60, 2)
    results["promotion"] = compute_promotion(results)
    results["los_dist_table"] = build_dist_table(results)
    _write_json(out_path, results)
    for g in ("base", "raw", "all"):
        if g in results["groups"]:
            m = "hgb" if use_hgb else "ridge"
            r = results["groups"][g][m]
            log(f"{g} ({m}): 415={r['415']['all']:.3f} 58={r['58']['all']:.3f}", t0)
    log(f"完成，輸出 {out_path}", t0)
    return results


def perm_importance(results, split_data, cols_of, cmap, args, rng, t0):
    """對 all 的 HGB：每個特徵（多通道者整組）在評估集上打亂後 RMSE 增加多少（dB，全部像素）。"""
    out = {}
    for b in BANDS:
        Xf, yf, Xe, ye, los_e, _ = split_data[b]
        mdl = results["_hgb_all"][b]
        ci_all = cols_of(ALL_NAMES)
        n = len(Xe)
        sub = rng.permutation(n)[:args.perm_rows] if n > args.perm_rows else np.arange(n)
        Xs, ys = Xe[sub][:, ci_all].copy(), ye[sub]
        base = rmse(ys, mdl.predict(Xs))
        perm = rng.permutation(len(Xs))
        deltas = {}
        for name in ALL_NAMES:
            cc = cmap[name]
            saved = Xs[:, cc].copy()
            Xs[:, cc] = saved[perm]
            deltas[name] = rmse(ys, mdl.predict(Xs)) - base
            Xs[:, cc] = saved
        ranked = sorted(deltas, key=lambda k: -deltas[k])
        out[b] = {"rmse_unpermuted": base, "n_rows": int(len(Xs)), "delta_rmse": deltas,
                  "rank": {k: i + 1 for i, k in enumerate(ranked)}}
        log(f"permutation importance {b}：前六 " + ", ".join(f"{k}({deltas[k]:+.2f})" for k in ranked[:6]), t0)
    results["perm_importance"] = out


# ---------------------------------------------------------------- 輸出表（Markdown）

def build_dist_table(results) -> dict:
    """LOS 像素、五個距離分段的 RMSE：{模型: {頻段: {"rmse": {組: {分段: x}}, "n": {分段: 像素數}}}}。"""
    out = {}
    for m in ("hgb", "ridge"):
        for b in BANDS:
            rm, n = {}, {}
            for g in DIST_TABLE_GROUPS:
                r = results["groups"].get(g, {}).get(m, {}).get(b)
                if r:
                    rm[g] = {lab: v["rmse"] for lab, v in r["los_by_dist"].items()}
                    n = {lab: v["n"] for lab, v in r["los_by_dist"].items()}
            if rm:
                out.setdefault(m, {})[b] = {"rmse": rm, "n": n}
    return out


def render_rows(results) -> list[dict]:
    """每個候選一列：backlog、ΔRMSE（兩頻段 x 三種像素）、importance 排名、毫秒/樣本、是否晉級。"""
    key = "hgb" if results.get("models", {}).get("hgb") else "ridge"
    base = results["groups"]["base"][key]
    promo = results.get("promotion") or compute_promotion(results)
    rows = []
    for x in CANDIDATES:
        g = results["groups"].get(f"base+{x}")
        if not g:
            continue
        d = {b: {s: g[key][b][s] - base[b][s] for s in SUBSETS} for b in BANDS}
        rows.append({"feature": x, "backlog": BACKLOG.get(x, ""), "delta": d,
                     "rank": {b: results.get("perm_importance", {}).get(b, {}).get("rank", {}).get(x) for b in BANDS},
                     "ms": results["timing_ms_per_sample"].get(x), "promo": promo.get(x),
                     "model": key})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="像素級探針（第二關 (b)）")
    ap.add_argument("--data-root", required=False)
    ap.add_argument("--splits", default=None)
    ap.add_argument("--out", required=False)
    ap.add_argument("--n-samples", type=int, default=600)
    ap.add_argument("--pixels", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", default="hgb,ridge", help="逗號分隔：hgb、ridge（ridge 一律會跑）")
    ap.add_argument("--hgb-iter", type=int, default=300)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--budget-minutes", type=float, default=60.0, help="估計超過就降低 n_samples")
    ap.add_argument("--perm-rows", type=int, default=300_000)
    ap.add_argument("--time-samples", type=int, default=3)
    ap.add_argument("--max-minutes", type=float, default=None)
    # 打包工具會傳、探針用不到的參數：接受並忽略
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--device", default=None)
    args, unknown = ap.parse_known_args(argv)
    if unknown:
        print(f"忽略未知參數：{unknown}", flush=True)
    if not args.data_root or not args.out:
        ap.error("--data-root 與 --out 必填")
    args.models = [m.strip() for m in args.models.split(",") if m.strip()]
    t0 = time.time()
    res = run(args)
    m = "hgb" if res["models"]["hgb"] else "ridge"
    g = res["groups"]
    f = lambda grp, b: g[grp][m][b]["all"] if grp in g else float("nan")  # noqa: E731
    print(f"RESULT run_id={args.run_id or 'probe'} model={m} n_samples={res['meta']['n_samples']} "
          f"rmse415_base={f('base', '415'):.4f} rmse58_base={f('base', '58'):.4f} "
          f"rmse415_all={f('all', '415'):.4f} rmse58_all={f('all', '58'):.4f} "
          f"minutes={(time.time() - t0) / 60:.2f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
