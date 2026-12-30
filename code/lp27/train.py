"""訓練：``python -m lp27.train --config <yaml> [--set a.b=c ...] --run-id <id> --out <dir> ...``（規格 3.8）。

輸出（都在 --out 底下）：config.yaml（解析後的完整設定）、cmd.txt、base_commit.txt、code.patch、log.txt、
metrics.jsonl（每個 epoch 一列）、metrics.json（每個 epoch 都會更新；結束時是最終版）、per_sample.npz、
ckpt_best.pt、ckpt_last.pt；失敗時多一個 failure.json（錯誤、traceback、進度）。

metrics.json 的 ``eval`` 是 **最後一個 epoch** 的結果（對應 ckpt_last.pt；所有比較、RESULT 行、kaggle_fetch、
make_leaderboard 讀的都是它）；``eval_best``（附 ``best_epoch``）是做過評估的 epoch 之中最好的（以 primary_eval 的
頻段 RMSE 平均判定，對應 ckpt_best.pt），只供參考。per_sample*.npz 存最後一個 epoch 的。
epoch 一律從 1 起算（= 已訓練完的 epoch 數）。評估時機由 ``eval_every``（0 = 只在結束時）與 ``eval_at``（比例清單）
決定，訓練結束一定會評；沒評估的 epoch，metrics.jsonl 仍有 train loss、lr、時間與 data_hash。
結尾印一行 ``RESULT run_id=… rmse415=… rmse58=… minutes=…``（最後一個 epoch 的 primary_eval；沒訓練的頻段是 nan）。

續跑（``--resume``）：``ckpt_last.pt`` 只在 **epoch 結束時** 寫（模型、head、可學特徵、EMA、優化器、GradScaler、全域亂數、epoch 編號、
訓練狀態）；``--resume`` 從下一個 epoch 開始，結果和不中斷跑完逐位元相同（CPU；GPU 的 cudnn.benchmark 不保證）。撞到時間上限
（``--max-minutes``，續跑時是「本次執行」的上限）停在 epoch 中途時，ckpt_last.pt 不更新（維持上一個 epoch 結束的狀態），
做到一半的權重只存到 ``ckpt_timeout.pt``（不能續跑）。

訓練集加驗證集（最終提交用）：``data.train_subset=train_plus_val`` 且 ``data.eval_subsets=[]``：訓練集 = scr_train + scr_holdout
（= 官方 train 全部）+ official_val，沒有任何留出集，所以不評估：metrics.json 的 ``eval`` 是 null、標 ``no_eval``，結尾的 RESULT 行
沒有 rmse（改印最後一個 epoch 的 train_loss）；訓練結束另存只有權重的 ``ckpt_final.pt``。這個子集絕不能出現在任何設定檔預設。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import yaml

from . import engine as E
from . import featcache
from .config import BANDS, Config, from_dict, load_config
from .data.splits import load_splits
from .panels import save_panels

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class TrainingError(RuntimeError):
    pass


class Tee:
    """同時寫 stdout 與 log.txt。"""

    def __init__(self, path: Path | None):
        self.f = open(path, "a", encoding="utf-8") if path else None

    def __call__(self, *a):
        msg = " ".join(str(x) for x in a)
        print(msg, flush=True)
        if self.f:
            self.f.write(msg + "\n")
            self.f.flush()

    def close(self):
        if self.f:
            self.f.close()


# ----------------------------------------------------------------------------- 小工具
def _git(*args) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(PROJECT_ROOT), *args], capture_output=True, text=True, timeout=30)
        return r.stdout if r.returncode == 0 else None
    except Exception:      # noqa: BLE001
        return None


def write_provenance(out: Path, argv: list[str]) -> None:
    (out / "cmd.txt").write_text(shlex.join([sys.executable, "-m", "lp27.train", *argv]) + "\n", encoding="utf-8")
    if not (out / "base_commit.txt").exists():            # Kaggle 的 runner 已經先蓋過章，就不覆寫
        head = _git("rev-parse", "--short", "HEAD")
        dirty = bool((_git("status", "--porcelain", "--", "src", "configs") or "").strip())
        (out / "base_commit.txt").write_text(f"{(head or 'unknown').strip()}\ndirty: {str(dirty).lower()}\n",
                                             encoding="utf-8")
    if not (out / "code.patch").exists():
        patch = _git("diff", "HEAD", "--", "src", "configs") or ""
        (out / "code.patch").write_text(patch[:200_000], encoding="utf-8")


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


def clean(o):
    """NaN/Inf 轉成 None（嚴格 JSON 沒有 NaN）。"""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(float(o)) else None
    return o


def write_json(path: Path, obj) -> None:
    tmp = Path(f"{path}.tmp")
    tmp.write_text(json.dumps(clean(obj), indent=1, ensure_ascii=False, default=_json_default, allow_nan=False),
                   encoding="utf-8")
    os.replace(tmp, path)


def _fmt(v, nd=3) -> str:
    return "nan" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{nd}f}"


def sync(device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class TimedIter:
    """包住批次迭代器，累計主執行緒在 ``next()`` 裡等資料的秒數（讀檔、組批次、搬到 device 都算）。不改變產生的批次。"""

    def __init__(self, it):
        self._it = iter(it)
        self.wait_s = 0.0

    def __iter__(self):
        return self

    def __next__(self):
        t = time.perf_counter()
        try:
            return next(self._it)
        finally:
            self.wait_s += time.perf_counter() - t


def disk_cache_report(label: str, caches: dict, log) -> None:
    """磁碟快取就緒後印：各子集的快取檔總大小（實際檔案大小）。"""
    tot = 0
    for nm, c in caches.items():
        b = c.file_bytes()
        tot += b
        log(f"[mem] 快取檔 {label}{nm}：{len(c.names)} 個檔 {b / 2 ** 30:.2f} GiB（cache_quant={c.quant}）")
    log(f"[mem] 快取檔總大小 {tot / 2 ** 30:.2f} GiB")


def seed_everything(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state() -> dict:
    """全域亂數狀態（python、numpy、torch CPU、每張 CUDA 卡）。只含 ``torch.load(weights_only=True)`` 讀得回來的型別
    （list、int、float、str、None、tensor），續跑檔（ckpt_last.pt 的 ``rng``）用。"""
    import random
    py = random.getstate()
    npy = np.random.get_state()
    d = {"python": [py[0], list(py[1]), py[2]],
         "numpy": [npy[0], npy[1].tolist(), int(npy[2]), int(npy[3]), float(npy[4])],
         "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        d["cuda"] = list(torch.cuda.get_rng_state_all())
    return d


def set_rng_state(d: dict) -> None:
    import random
    py = d["python"]
    random.setstate((py[0], tuple(py[1]), py[2]))
    npy = d["numpy"]
    np.random.set_state((npy[0], np.asarray(npy[1], dtype=np.uint32), npy[2], npy[3], npy[4]))
    torch.set_rng_state(d["torch"])
    if d.get("cuda") is not None and torch.cuda.is_available() and len(d["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(d["cuda"])


# ----------------------------------------------------------------------------- 資料前置檢查
def feature_cache_doc(train_cache, eval_caches: dict) -> dict:
    """metrics.json 的 feature_cache：train／eval = 有沒有（任何一種）快取；bytes = GPU／記憶體快取的位元組數；
    用了磁碟快取才多一個 disk 欄位（各子集快取了哪些特徵、檔案總大小）。"""
    isd = lambda c: isinstance(c, featcache.DiskFeatures)      # noqa: E731
    mem = [c for c in ([train_cache] if train_cache is not None else []) + list(eval_caches.values()) if not isd(c)]
    doc = {"train": train_cache is not None, "eval": list(eval_caches), "bytes": sum(c.nbytes for c in mem)}
    dk = {"train": (train_cache.names if isd(train_cache) else None),
          "eval": {nm: c.names for nm, c in eval_caches.items() if isd(c)},
          "bytes": sum(c.nbytes for c in ([train_cache] if isd(train_cache) else []) + [c for c in eval_caches.values() if isd(c)])}
    if dk["train"] is not None or dk["eval"]:
        doc["disk"] = dk
    return doc


def preflight(ctx: E.Ctx, data, log) -> dict:
    """訓練前先看一批（不增強）：形狀、有限值、各通道範圍、目標與發射器的位置是否對得上。"""
    n = min(16, data.n)
    batch = data.finish(data.fetch(np.arange(n)), ctx.device)
    H, W = batch.hm.shape[-2:]
    for name, t in (("hm", batch.hm), ("pl", batch.pl)):
        if not bool(torch.isfinite(t).all()):
            raise DataErrorX(f"第一批資料的 {name} 有 NaN/Inf")
    if int(batch.tx_rc.min()) < 0 or int(batch.tx_rc.max()) >= H:
        raise DataErrorX(f"發射器座標超出圖的範圍 [0,{H})：{batch.tx_rc.min().item()}..{batch.tx_rc.max().item()}")
    if int(batch.mask.sum()) == 0:
        raise DataErrorX("第一批資料沒有任何有效像素（mask 全 0）")
    x = E.compute_x(ctx, batch)
    if not bool(torch.isfinite(x).all()):
        raise DataErrorX("特徵有 NaN/Inf（檢查 feature_params.hm_range 與高度圖）")
    off, stats = 0, []
    for name in ctx.all_features:
        c = E.feature_channels([name])
        xs = x[:, off:off + c]
        stats.append(f"{name}[{xs.min().item():.3g},{xs.max().item():.3g},mean {xs.mean().item():.3g}]")
        off += c
    log(f"[preflight] 解析度 {H}x{W} 特徵 {' '.join(stats)}")
    # 對齊檢查：發射器 5x5 附近的有效目標均值，應低於整張圖的有效目標均值（路徑損耗在發射器旁最小）
    pl, m = batch.pl[:, 0], batch.mask[:, 0].float()
    r, c = batch.tx_rc[:, 0], batch.tx_rc[:, 1]
    ok, used = 0, 0
    for i in range(n):
        near = torch.zeros(H, W, device=pl.device)
        near[max(int(r[i]) - 2, 0):int(r[i]) + 3, max(int(c[i]) - 2, 0):int(c[i]) + 3] = 1
        mn, ma = (near * m[i]).sum(), m[i].sum()
        if mn < 3 or ma < 10:
            continue
        used += 1
        ok += int(((pl[i] * near * m[i]).sum() / mn) < ((pl[i] * m[i]).sum() / ma))
    frac = ok / used if used else float("nan")
    log(f"[preflight] 對齊檢查：發射器附近的 415MHz 目標低於全圖均值的樣本比例 {ok}/{used}")
    if used >= 8 and frac < 0.5:
        raise DataErrorX(f"目標圖與發射器位置對不齊（{ok}/{used} 的樣本在發射器附近的 pathloss 低於全圖均值，"
                         f"預期幾乎全部）。檢查 tx_row/tx_col 與目標圖的軸向（row/col 或上下翻轉）")
    return {"align_ok": ok, "align_used": used}


class DataErrorX(E.DataError):
    pass


# ----------------------------------------------------------------------------- 主程式
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="覆寫設定，可重複")
    p.add_argument("--run-id", default=None)
    p.add_argument("--out", default=None, help="預設 runs/<run-id>")
    p.add_argument("--data-root", default=os.environ.get("LP27_DATA_ROOT", str(PROJECT_ROOT / "data" / "raw")))
    p.add_argument("--splits", default=None, help="預設 data/interim/splits_v1.json（存在的話）")
    p.add_argument("--device", default=None)
    p.add_argument("--max-minutes", type=float, default=0,
                   help="本次執行的時間上限（分鐘；--resume 續跑時從 0 算起）。到時先存檔再正常結束（metrics.json 標 timed_out）；"
                        "停在 epoch 中途時 ckpt_last.pt 不更新（續跑檔只在 epoch 結束時寫）")
    p.add_argument("--resume", action="store_true",
                   help="從 <out>/ckpt_last.pt 接續（它是某個 epoch 結束時的狀態：模型、優化器、排程、EMA、亂數；接著跑下一個 epoch）")
    p.add_argument("--init-from", default=None, help="用這個 checkpoint 的權重起手（只載權重，optimizer 與 schedule 重新開始）；"
                                                     "radiownet 的 secondU 用它載入 firstU")
    p.add_argument("--save-panels", type=int, default=0, metavar="N",
                   help="訓練結束後對主要評估子集固定的 N 個樣本各存一張範例圖到 <out>/panels/（需要 matplotlib，缺就略過）")
    p.add_argument("--stop-after-epochs", type=int, default=0, help="訓練到第 N 個 epoch 就停（不算完成，可 --resume；測試用）")
    return p


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    run_id = args.run_id or f"{Path(args.config).stem}-{time.strftime('%Y%m%d-%H%M%S')}"
    out = Path(args.out) if args.out else PROJECT_ROOT / "runs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    log = Tee(out / "log.txt")
    prog = {"epoch": 0, "step": 0, "stage": "setup"}
    try:
        res = run(args, argv, run_id, out, log, prog)
        return 0 if res is not None else 1
    except BaseException as e:        # noqa: BLE001 - 失敗要留下原因再丟出去
        tb = traceback.format_exc()
        log(tb)
        extra = {}
        if torch.cuda.is_available():
            try:
                extra["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
            except Exception:      # noqa: BLE001
                pass
        hint = ""
        if "out of memory" in str(e).lower():
            hint = "GPU 記憶體不足：降低 batch_size（或 data.preload 改 ram/mmap、data.resolution 改 128）"
        write_json(out / "failure.json", {"run_id": run_id, "error": repr(e), "type": type(e).__name__, "hint": hint,
                                          "progress": prog, "traceback": tb, **extra})
        log(f"FAILED run_id={run_id} stage={prog['stage']} epoch={prog['epoch']} step={prog['step']} "
            f"error={type(e).__name__}: {str(e)[:300]} {hint}")
        raise
    finally:
        log.close()


def run(args, argv, run_id: str, out: Path, log: Tee, prog: dict) -> dict:
    t_start = time.time()
    cfg = load_config(args.config, args.set)
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    n_threads = E.set_threads()
    seed_everything(cfg.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True       # 輸入形狀固定；代價是 GPU 上不保證逐位元可重現
        torch.zeros(1, device=device)               # 先讓 CUDA 在這張卡上初始化（cuda:1 等指定裝置，否則下一行會 RuntimeError）
        torch.cuda.reset_peak_memory_stats(device)
    log(f"[run] {run_id} device={device} ({E.gpu_name(device)}) threads={n_threads} torch={torch.__version__} "
        f"amp={'fp16' if (cfg.amp and device.type == 'cuda') else 'off'}")

    # ---------------- 資料
    stores = E.Stores(args.data_root)
    meta = stores.any().metadata
    if cfg.data.pathloss_range_db is None:
        cfg.data.pathloss_range_db = [float(v) for v in meta["pathloss_range_db"]]
    if cfg.feature_params.hm_range is None:
        cfg.feature_params.hm_range = [float(v) for v in meta["heightmap_range_m"]]
    cfg.validate()
    splits = None
    splits_path = args.splits or (str(PROJECT_ROOT / "data/interim/splits_v1.json")
                                  if (PROJECT_ROOT / "data/interim/splits_v1.json").exists() else None)
    parts_names = E.train_parts(cfg.data.train_subset)          # 一般子集 = [自己]；train_plus_val = scr_train、scr_holdout、official_val
    composite = cfg.data.train_subset in E.COMPOSITE_TRAIN
    names = parts_names + list(cfg.data.eval_subsets)
    if not cfg.data.eval_subsets and not composite:
        raise ValueError("data.eval_subsets 不可為空（best 與 RESULT 都需要 primary_eval）")
    if composite:
        log(f"[final] data.train_subset={cfg.data.train_subset}：訓練集 = {' + '.join(parts_names)}（官方 train 全部加官方驗證集）；"
            f"沒有留出集，不評估，只存權重。這個 run 的任何成績都不能當 val 成績報（開發筆記（未公開））")
    if any(E.split_of(n) == "train" for n in names):
        if not splits_path:
            raise E.DataError("需要切分檔：請給 --splits，或先跑 tools/make_splits.py")
        splits = load_splits(splits_path)
        E.check_splits(splits, stores.get("train"))
        log(f"[data] 切分檔 {splits_path}：{splits['stats']}")
    native_hw = stores.any().hw
    ctx = E.make_ctx(cfg, native_hw, device, for_train=True)
    log(f"[data] 原生 {native_hw[0]}x{native_hw[1]}，訓練解析度 {ctx.res}（factor {ctx.factor}，特徵 pixel_size={ctx.factor} m）"
        f"，特徵 {cfg.features}（{ctx.n_feat} 通道），bands={cfg.bands} band_cond={cfg.band_cond}"
        f"，head={cfg.head.name}（raw {ctx.n_raw} 通道，額外特徵 {[n for n in ctx.all_features[len(cfg.features):]] or '無'}）")

    sets = {}
    for nm in dict.fromkeys(names):
        lim = cfg.data.train_limit if nm in parts_names else cfg.data.eval_limit       # 合成訓練集：train_limit 套在每個部分
        sets[nm] = E.subset_rows(nm, splits, stores, lim)
    if composite and not cfg.data.train_limit:
        st_tr = stores.get("train")
        got = np.sort(np.concatenate([sets["scr_train"][1], sets["scr_holdout"][1]]))
        if got.size != len(st_tr) or not np.array_equal(got, np.arange(len(st_tr))):
            raise E.DataError("scr_train + scr_holdout 不是官方 train 的全部樣本（切分檔與資料對不上）")
    est = sum(E._est_bytes(len(r), int(np.unique(s.index["hm_row"][r]).size), native_hw, ctx.factor)
              for s, r in sets.values())
    mode = E.resolve_preload(cfg.data.preload, device, est)
    if mode == "gpu" and device.type == "cuda":
        free = torch.cuda.mem_get_info(device)[0]
        if est > 0.8 * free:
            raise E.DataError(f"data.preload=gpu 需要約 {est / 2 ** 30:.1f} GB，GPU 只剩 {free / 2 ** 30:.1f} GB；"
                              f"改用 data.preload=ram 或 mmap，或降低 data.resolution／減少子集")
    log(f"[data] preload={mode}（{cfg.data.preload}），預估佔用 {est / 2 ** 30:.2f} GB")
    t0 = time.time()
    datas = {nm: E.build_data(s, r, ctx.factor, mode, device, nm) for nm, (s, r) in sets.items()}
    if composite:
        train_data = E.ConcatData([(datas[nm], *sets[nm]) for nm in parts_names], name=cfg.data.train_subset)
    else:
        train_data = datas[cfg.data.train_subset]
    eval_names = list(cfg.data.eval_subsets)
    for nm, d in datas.items():
        log(f"[data] {nm:12s} 樣本 {d.n:6d} 地形 {d.n_terrains:5d}")
    if composite:
        log(f"[data] {cfg.data.train_subset:12s} 樣本 {train_data.n:6d} 地形 {train_data.n_terrains:5d}（上面各部分依序接起來）")
    log(f"[data] 載入 {time.time() - t0:.1f} 秒")
    overlap = []
    tr_store, tr_rows = sets[cfg.data.train_subset] if not composite else (None, None)
    for nm in eval_names:
        s, r = sets[nm]
        if s is tr_store and np.intersect1d(s.index["hm_row"][tr_rows], s.index["hm_row"][r]).size:
            overlap.append(nm)
            log(f"[data] 警告：評估子集 {nm} 與訓練子集有共同的地形（這個 run 的 {nm} 數字不能當泛化成績）")
    if train_data.n < 1:
        raise E.DataError("訓練子集是空的")
    # ---------------- 特徵快取（data.cache_features、data.cache_features_where）
    log(featcache.mem_line("資料載入後、建快取前"))
    train_cache, eval_caches = None, {}
    where = cfg.data.cache_features_where
    if cfg.data.cache_features != "false" and where != "off":
        tr_bytes = E.cache_bytes(train_data.n, ctx.n_cache, train_data.hw)
        ev_bytes = {nm: E.cache_bytes(datas[nm].n, ctx.n_cache, datas[nm].hw, with_los=True) for nm in eval_names}
        tr_route, ev_routes, msgs = E.plan_cache_routes(cfg.data.cache_features, where, mode, device.type,
                                                        ctx.all_features, int(est), tr_bytes, ev_bytes)
        for m_ in msgs:
            log(m_)
        t0 = time.time()
        if tr_route == "gpu":
            train_cache = E.build_feature_cache(ctx, train_data)
        for nm, r in ev_routes.items():
            if r == "gpu":
                eval_caches[nm] = E.build_feature_cache(ctx, datas[nm], with_los=True)
        total_b = sum(c.nbytes for c in ([train_cache] if train_cache else []) + list(eval_caches.values()))
        if train_cache is not None or eval_caches:
            log(f"[cache] cache_features={cfg.data.cache_features}：訓練子集 {'快取' if train_cache else '不快取（每步重算）'}，"
                f"評估子集快取 {list(eval_caches) or '無'}；快取共 {total_b / 2 ** 30:.2f} GB"
                f"（在 {'GPU' if (mode == 'gpu' and device.type == 'cuda') else '記憶體'}），建立 {time.time() - t0:.1f} 秒")
        reqs = ([(nm, datas[nm], E.split_of(nm), True) for nm in parts_names] if tr_route == "disk" else [])
        reqs += [(nm, datas[nm], E.split_of(nm), False) for nm, r in ev_routes.items() if r == "disk"]
        if reqs:
            cache_dir = featcache.resolve_cache_dir(cfg.data.cache_dir)
            log(f"[cache] 磁碟特徵快取：{cache_dir}（cache_features_where={where}）")
            t0 = time.time()
            disk = E.prepare_disk_caches(ctx, reqs, cache_dir, log)
            if all((nm, True) in disk for nm in parts_names):
                dparts = [disk[(nm, True)] for nm in parts_names]
                train_cache = dparts[0] if not composite else featcache.ConcatDiskFeatures(dparts)
            elif composite and any((nm, True) in disk for nm in parts_names):
                log("[cache] 警告：合成訓練集只有部分子集建得起磁碟快取（空間不足？）→ 訓練特徵每步重算")
            for nm in eval_names:
                if (nm, False) in disk:
                    eval_caches[nm] = disk[(nm, False)]
            log(f"[cache] 磁碟快取就緒：{len(disk)} 個子集，共 {sum(c.nbytes for c in disk.values()) / 2 ** 30:.2f} GB，"
                f"花了 {time.time() - t0:.1f} 秒（cache_quant={cfg.data.cache_quant}）")
            disk_cache_report("", {nm_: c for (nm_, _), c in disk.items()}, log)
            if cfg.data.cache_prewarm and isinstance(train_cache, featcache.DiskFeatures):
                for nm_, pc in zip(parts_names, getattr(train_cache, "parts", [train_cache])):    # 只預熱訓練子集（每個 epoch 整份讀一遍）
                    featcache.prewarm(pc, log, label=nm_)
            log(featcache.mem_line("快取就緒後"))
        if not (train_cache is not None or eval_caches or reqs):
            log(f"[cache] cache_features={cfg.data.cache_features} cache_features_where={where}："
                f"沒有任何子集用快取（見上面的原因）")
        log("[cache] 各子集每個特徵的來源：")
        log(f"[cache]   {cfg.data.train_subset}（訓練）：{E.describe_routes(ctx, train_cache, True)}")
        for nm in eval_names:
            log(f"[cache]   {nm}（評估）：{E.describe_routes(ctx, eval_caches.get(nm), False)}")
    else:
        log("[cache] 不快取特徵（data.cache_features=false 或 cache_features_where=off）")
    prog["stage"] = "preflight"
    pre = preflight(ctx, train_data, log)

    # ---------------- 模型與優化器
    seed_everything(cfg.seed)
    net = E.make_net(ctx)                    # 骨幹（輸出 raw）+ head（raw -> 正規化空間的預測）
    model = net.backbone
    n_params, n_train_params = net.n_params(), net.n_params(trainable_only=True)
    log(f"[model] {cfg.model.name}{'/' + cfg.model.phase if cfg.model.name == 'radiownet' else ''} "
        f"參數 {n_params:,}（可訓練 {n_train_params:,}）輸入 {ctx.in_ch} 通道"
        f"{'' if cfg.head.name == 'plain' else f'，head {cfg.head.name}（參數 {sum(p.numel() for p in net.head.parameters()):,}）'}"
        f"{'' if not len(net.learned) else f'，可學特徵 {[m.name for m in net.learned]}（參數 {sum(p.numel() for p in net.learned.parameters()):,}，+{ctx.n_learned} 通道）'}")
    if args.init_from and not args.resume:
        ck0 = E.load_ckpt(args.init_from)
        c0 = from_dict(ck0["cfg"])
        for k in ("bands", "features", "band_cond"):
            if getattr(c0, k) != getattr(cfg, k):
                raise ValueError(f"--init-from 的 {k}={getattr(c0, k)} 與這次的 {getattr(cfg, k)} 不同")
        if c0.model.name != cfg.model.name:
            raise ValueError(f"--init-from 是 {c0.model.name}，這次是 {cfg.model.name}")
        if c0.head.name != cfg.head.name:
            raise ValueError(f"--init-from 的 head {c0.head.name} 與這次的 {cfg.head.name} 不同")
        net.load_ckpt(ck0)
        log(f"[model] 從 {args.init_from} 載入權重（phase {c0.model.phase} -> {cfg.model.phase}，epoch {ck0.get('epoch')}）；"
            f"optimizer 與 schedule 重新開始")
    elif cfg.model.name == "radiownet" and cfg.model.phase == "secondU" and not args.resume:
        log("[model] 警告：secondU 沒有 --init-from，凍結的第一個 U-Net 是未訓練的隨機權重，輸出是雜訊")
    params = [p for p in net.parameters() if p.requires_grad]     # 骨幹，再加 head 的可學參數
    okw = dict(lr=cfg.optimizer.lr, weight_decay=cfg.optimizer.weight_decay, betas=tuple(cfg.optimizer.betas))
    if device.type == "cuda":
        okw["fused"] = True
    opt = (torch.optim.AdamW if cfg.optimizer.name == "adamw" else torch.optim.Adam)(params, **okw)
    scaler = torch.amp.GradScaler("cuda", enabled=ctx.amp_on)
    ema = E.EMA(net, cfg.ema.decay) if cfg.ema.enabled else None

    # ---------------- 續跑
    state = {"best_score": float("inf"), "best_epoch": 0, "best_eval": None, "last_eval": None, "last_eval_epoch": 0,
             "train_seconds": 0.0, "train_samples": 0, "prior_minutes": 0.0, "timing": None}
    start_epoch = 0
    ck_path = out / "ckpt_last.pt"
    jsonl = out / "metrics.jsonl"
    if args.resume:
        if not ck_path.exists():
            raise FileNotFoundError(f"--resume 找不到 {ck_path}")
        ck = E.load_ckpt(ck_path)
        _check_resume(cfg, from_dict(ck["cfg"]), log)
        model.load_state_dict(ck["model"])
        net.head.load_state_dict(ck.get("head") or {})
        net.learned.load_state_dict(ck.get("learned") or {})
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        if ema is not None and ck.get("ema") is not None:
            ema.net.backbone.load_state_dict(ck["ema"])
            ema.net.head.load_state_dict(ck.get("ema_head") or {})
            ema.net.learned.load_state_dict(ck.get("ema_learned") or {})
        start_epoch = int(ck["epoch_next"])
        state.update({k: ck["state"][k] for k in state if k in ck["state"]})
        if ck.get("rng") is not None:           # 舊的續跑檔沒有這個欄位（亂數流維持剛建完模型的狀態）
            set_rng_state(ck["rng"])
        if jsonl.exists():                               # 丟掉 ckpt 之後留下的列（例如 crash 前多寫的）
            keep = [l for l in jsonl.read_text(encoding="utf-8").splitlines()
                    if l.strip() and json.loads(l)["epoch"] <= start_epoch]
            jsonl.write_text("".join(l + "\n" for l in keep), encoding="utf-8")
        log(f"[resume] 從 {ck_path} 接續：已完成 {start_epoch} 個 epoch，best epoch {state['best_epoch']}")
    else:
        if ck_path.exists() or (out / "metrics.json").exists():
            log(f"[run] 警告：{out} 已有舊的輸出，會被覆寫（要接續請加 --resume）")
        jsonl.write_text("", encoding="utf-8")
        cfg.save(out / "config.yaml")
        write_provenance(out, argv)
    if args.resume:
        cfg.save(out / "config.yaml")

    # ---------------- 輔助
    n = train_data.n
    bs = cfg.batch_size
    eval_bs = cfg.data.eval_batch_size or bs
    spe = len(E.make_plan(n, bs, drop_single=True))
    eval_net = (ema.net if ema is not None else net)
    limits = [m for m in (args.max_minutes, cfg.max_minutes) if m and m > 0]
    max_s = min(limits) * 60 if limits else 0
    max_min_txt = f"{min(limits):g}" if limits else ""
    primary = eval_names[0] if eval_names else None          # None = 沒有評估子集（只有 train_plus_val）
    eval_sched = E.eval_epochs(cfg.epochs, cfg.eval_every, cfg.eval_at) if eval_names else []

    def run_eval():
        eval_net.eval()
        results, pers = {}, {}
        for nm in eval_names:
            d = datas[nm]
            cache = eval_caches.get(nm)
            r, ps = E.eval_loop(lambda b, cache=cache: E.forward_db(ctx, eval_net, b, cache=cache), d, device,
                                cfg.bands, eval_bs, ctx.factor, ctx.fparams,
                                feats=cache if isinstance(cache, featcache.DiskFeatures) else None)
            results[nm], pers[nm] = r, ps
            diag = eval_net.head.eval_report()          # head 的評估診斷（預設 {}；gauss_nll 有）
            if diag:
                log(f"[eval:{nm}] head 診斷 " + " ".join(f"{k}={_fmt(v)}" for k, v in diag.items()))
        net.train()
        return results, pers

    def minutes_now():
        return state["prior_minutes"] + (time.time() - t_start) / 60.0

    def metrics_doc(final: bool, timed_out: bool, epochs_done: int, stopped: bool) -> dict:
        sps = state["train_samples"] / state["train_seconds"] if state["train_seconds"] > 0 else None
        doc = {
            "run_id": run_id, "metrics_version": 2,
            "eval": state["last_eval"], "eval_epoch": state["last_eval_epoch"],     # 最後一個 epoch：報告與比較用的數字
            "eval_best": state["best_eval"], "best_epoch": state["best_epoch"],      # 只供參考
            "eval_schedule": eval_sched, "primary_eval": primary,
            "minutes": minutes_now(), "samples_per_sec": sps, "gpu": E.gpu_name(device), "params": n_params,
            "trainable_params": n_train_params, "timed_out": bool(timed_out), "epochs_done": epochs_done,
            "epochs_planned": cfg.epochs, "finished": bool(final and not stopped),
            "resolution": ctx.res, "preload": mode, "device": str(device), "amp": ctx.amp_on,
            "head": cfg.head.name, "seed": cfg.seed, "train_subset": cfg.data.train_subset, "n_train": n, "bands": cfg.bands,
            "eval_overlaps_train": overlap, "timing": state["timing"], "preflight": pre,
            **({"no_eval": True, "trained_on": parts_names, "contains_official_val": "official_val" in parts_names,
                "train_loss_last": state.get("train_loss_last")} if composite else {}),
            "feature_cache": feature_cache_doc(train_cache, eval_caches),
            "peak_mem_mb": (torch.cuda.max_memory_allocated(device) / 2 ** 20) if device.type == "cuda" else None,
        }
        return doc

    def ckpt_obj(epoch_next: int, with_opt: bool) -> dict:
        o = {"version": E.CKPT_VERSION, "cfg": cfg.to_dict(), "target_norm": ctx.tn.to_dict(),
             "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
             "head": {k: v.detach().cpu() for k, v in net.head.state_dict().items()},
             "learned": {k: v.detach().cpu() for k, v in net.learned.state_dict().items()},
             "ema": ({k: v.detach().cpu() for k, v in ema.net.backbone.state_dict().items()} if ema else None),
             "ema_head": ({k: v.detach().cpu() for k, v in ema.net.head.state_dict().items()} if ema else None),
             "ema_learned": ({k: v.detach().cpu() for k, v in ema.net.learned.state_dict().items()} if ema else None),
             "epoch": epoch_next, "epoch_next": epoch_next,
             "state": {**state, "prior_minutes": minutes_now()}}
        if with_opt:
            o["opt"], o["scaler"] = opt.state_dict(), scaler.state_dict()
            o["rng"] = rng_state()          # 續跑檔：epoch 結束時的全域亂數狀態，續跑時還原（資料順序與 D4 另有獨立亂數流，不靠它）
        return o

    # ---------------- 訓練迴圈
    prog["stage"] = "train"
    probe = {"feat_ms": None, "t0": None, "n": 0}
    timed_out, stopped = False, False
    epochs_done = start_epoch
    epoch = start_epoch - 1
    log(f"[train] {cfg.epochs} epochs × {spe} steps，batch {bs}，lr {cfg.optimizer.lr:g}（{cfg.schedule.name}/{cfg.schedule.step_on}）"
        f"，loss {cfg.loss.name}，EMA {'開' if ema else '關'}，增強 D4 {'開' if cfg.augment.d4 else '關'}")
    # 區塊洗牌時，背景執行緒提前一個視窗（K×W 個樣本）對快取檔下預讀提示
    blk = int(cfg.data.shuffle_block)
    advise_ahead = max(-(-blk * int(cfg.data.shuffle_window) // bs) if blk > 0 else 0, int(cfg.data.cache_prefetch))
    n_readers = int(cfg.data.cache_readers)
    if cfg.data.cache_prefetch > 0 or n_readers > 1:
        log(f"[train] 讀檔：cache_prefetch={cfg.data.cache_prefetch}（預讀提前 {advise_ahead} 批）、cache_readers={n_readers}（並行讀檔執行緒數）")
    if blk > 0:
        log(f"[train] 區塊洗牌：shuffle_block={blk}、shuffle_window={cfg.data.shuffle_window}（視窗 {blk * cfg.data.shuffle_window} 個樣本），"
            f"預讀提前 {advise_ahead} 批")
    net.train()
    for epoch in range(start_epoch, cfg.epochs):
        prog["epoch"] = epoch + 1
        order, k_all = E.epoch_stream(cfg.seed, epoch, n, cfg.data.shuffle_block, cfg.data.shuffle_window)          # 資料順序與 D4：與模型無關的獨立亂數流
        data_hash = E.stream_hash(order, k_all)
        plan = E.make_plan(n, bs, order, drop_single=True)
        kplan = E.make_plan(n, bs, k_all, drop_single=True)
        sync(device)
        t_ep = time.time()
        loss_sum = torch.zeros((), dtype=torch.float64, device=device)
        part_sum: dict[str, torch.Tensor] = {}
        n_seen, lr_used = 0, 0.0
        io0 = dict(train_cache.stats) if isinstance(train_cache, featcache.DiskFeatures) else None
        io_stats: dict = {}
        batch_iter = TimedIter(E.iter_batches(train_data, plan, device,
                                              feats=train_cache if isinstance(train_cache, featcache.DiskFeatures) else None,
                                              advise_ahead=advise_ahead, readers=n_readers, io_stats=io_stats))
        for bi, batch in enumerate(batch_iter):
            prog["step"] = bi + 1
            lr_used = E.lr_at(cfg, epoch, bi, spe)
            for g in opt.param_groups:
                g["lr"] = lr_used
            inp = E.prepare_train(ctx, batch, None, cfg.augment.d4, k=kplan[bi], cache=train_cache)
            if probe["feat_ms"] is None and epoch == start_epoch and bi == min(1, len(plan) - 1):
                ts = []
                for _ in range(3):
                    sync(device); t = time.perf_counter()
                    E.compute_x(ctx, inp.batch)
                    sync(device); ts.append((time.perf_counter() - t) * 1000)
                probe["feat_ms"] = float(np.median(ts))
            if probe["t0"] is None and epoch == start_epoch and bi == 2 and len(plan) >= 5:
                sync(device); probe["t0"] = time.perf_counter()
            loss, parts = E.train_loss(ctx, net, inp)      # 骨幹 -> head -> loss（含 head.extra_loss）
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if cfg.optimizer.grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, cfg.optimizer.grad_clip)
            scaler.step(opt)
            scaler.update()
            if ema is not None:
                ema.update(net)
            b_n = len(batch)
            loss_sum += loss.detach().double() * b_n
            for k, v in parts.items():
                part_sum[k] = part_sum.get(k, 0.0) + v.double() * b_n
            n_seen += b_n
            if probe["t0"] is not None and probe["n"] == 0 and bi == min(len(plan) - 1, 6):
                sync(device)
                probe["step_ms"] = (time.perf_counter() - probe["t0"]) * 1000 / (bi - 2 + 1)
                probe["n"] = 1
                st = probe["step_ms"]
                state["timing"] = {"feature_ms": probe["feat_ms"], "step_ms": st, "feature_frac": probe["feat_ms"] / st,
                                   "batch_size": bs, "steps_measured": bi - 2 + 1, "train_cache": train_cache is not None}
                log(f"[timing] 特徵計算 {probe['feat_ms']:.1f} ms／step，整個 step {st:.1f} ms（batch {bs}）"
                    f"→ 特徵佔 {100 * probe['feat_ms'] / st:.0f}%"
                    f"{'（訓練特徵已快取，實際每步不重算；這個數字是未快取時的估計）' if train_cache is not None else ''}")
            if (bi + 1) % 20 == 0 and not bool(torch.isfinite(loss_sum)):
                _raise_nonfinite(ctx, inp, epoch, bi, lr_used)
            if max_s and (time.time() - t_start) > max_s:       # 本次執行（session）的上限：續跑時從 0 算起；metrics 的 minutes 仍是累計
                timed_out = True
                log(f"[train] 達到時間上限 {max_min_txt} 分鐘，在 epoch {epoch + 1} 第 {bi + 1}/{len(plan)} 步停止")
                break
        sync(device)
        if probe["feat_ms"] is not None and state["timing"] is None and probe["n"] == 0:
            state["timing"] = {"feature_ms": probe["feat_ms"], "step_ms": None, "feature_frac": None, "batch_size": bs,
                           "train_cache": train_cache is not None}
            log(f"[timing] 特徵計算 {probe['feat_ms']:.1f} ms／step（step 數太少，沒量整個 step）")
            probe["n"] = 1
        ep_seconds = time.time() - t_ep
        wait_s = batch_iter.wait_s
        compute_s = max(ep_seconds - wait_s, 0.0)
        io_txt = ""
        if io0 is not None:
            st = train_cache.stats
            rd_s, rd_b, rd_n = st["seconds"] - io0["seconds"], st["bytes"] - io0["bytes"], st["samples"] - io0["samples"]
            io_txt = (f"；讀檔執行緒 read() 共 {rd_s:.1f} 秒、{rd_b / 2 ** 30:.2f} GiB（{rd_b / 2 ** 20 / max(rd_s, 1e-9):.0f} MiB/s，"
                      f"{rd_n / max(rd_s, 1e-9):.0f} samples/s）")
            calls = st["calls"] - io0["calls"]
            pn, ph = st["probe_n"] - io0["probe_n"], st["probe_hit"] - io0["probe_hit"]
            io_txt += (f"；每批 read() 平均 {1000 * rd_s / max(calls, 1):.0f} ms"
                       + (f"；讀之前已在 page cache 的比例（預讀命中率）{100 * ph / pn:.0f}%" if pn else ""))
        if io_stats.get("batches"):
            io_txt += f"；主執行緒來取時下一批已讀好的比例（佇列填滿率）{100 * io_stats['ready'] / io_stats['batches']:.0f}%"
        log(f"[io] epoch {epoch + 1}：等資料 {wait_s:.1f} 秒（{100 * wait_s / max(ep_seconds, 1e-9):.0f}%）／計算 {compute_s:.1f} 秒"
            f"（{100 * compute_s / max(ep_seconds, 1e-9):.0f}%）；整體 {n_seen / max(ep_seconds, 1e-9):.1f} samples/s，"
            f"只算計算 {n_seen / max(compute_s, 1e-9):.1f} samples/s{io_txt}")
        log(featcache.mem_line(f"epoch {epoch + 1} 訓練結束"))
        train_loss = float(loss_sum.item() / max(n_seen, 1))
        if not math.isfinite(train_loss):
            _raise_nonfinite(ctx, inp, epoch, bi, lr_used)
        state["train_seconds"] += ep_seconds
        state["train_samples"] += n_seen
        sps = n_seen / ep_seconds if ep_seconds > 0 else float("nan")
        partial = timed_out and n_seen < sum(len(p) for p in plan)
        epochs_done = epoch if partial else epoch + 1
        stopped = bool(args.stop_after_epochs) and epoch + 1 >= args.stop_after_epochs and epoch + 1 < cfg.epochs
        last = epoch + 1 == cfg.epochs

        # ---- 評估
        prog["stage"] = "eval"
        row = {"epoch": epoch + 1, "train_loss": train_loss, "lr": lr_used, "samples_per_sec": sps,
               "train_seconds": ep_seconds, "wait_seconds": wait_s, "compute_seconds": compute_s,
               "partial": bool(partial), "data_hash": data_hash}
        for k, v in part_sum.items():
            row[f"train_{k}"] = float(v.item() / max(n_seen, 1))
        if cfg.loss.name == "masked_mse":      # 近似的訓練 RMSE（dB）：sqrt(各 batch 的 mse 平均) × 目標範圍
            for b in cfg.bands:
                key = f"train_loss{b}" if not cfg.band_cond else "train_loss_cond"
                if key in row:
                    row[f"train_rmse{b}_approx"] = math.sqrt(max(row[key], 0.0)) * ctx.tn.scale_db
        do_eval = bool(eval_names) and ((epoch + 1) in eval_sched or last or timed_out or stopped)
        if composite:
            state["train_loss_last"] = train_loss
        if do_eval:
            results, pers = run_eval()
            state["last_eval"], state["last_eval_epoch"] = results, epoch + 1
            for nm, ps in pers.items():            # 逐樣本誤差一律存「最後一次評估」的（每次評估都覆寫，結束時就是最後一個 epoch）
                ps.save(out / ("per_sample.npz" if nm == primary else f"per_sample_{nm}.npz"))
            row["eval"] = {nm: {"rmse415": r["rmse415"], "rmse58": r["rmse58"]} for nm, r in results.items()}
            score = E.mean_rmse(results[primary], cfg.bands)
            if state["best_eval"] is None or score < state["best_score"]:
                state.update(best_score=score, best_epoch=epoch + 1, best_eval=results)
                if cfg.save_ckpt:
                    E.save_atomic(ckpt_obj(epoch + 1, with_opt=False), out / "ckpt_best.pt")
                row["new_best"] = True
        row["minutes"] = minutes_now()
        with open(jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(clean(row), default=_json_default, allow_nan=False) + "\n")
        ev = " | ".join(f"{nm} 415={_fmt(r['rmse415'])} 58={_fmt(r['rmse58'])}"
                        for nm, r in (state["last_eval"] or {}).items()) if do_eval else (
            "（沒有評估子集，不評估）" if not eval_names else "（本 epoch 未評估）")
        log(f"epoch {epoch + 1}/{cfg.epochs} train_loss {train_loss:.5f} | {ev} | lr {lr_used:.2e} | "
            f"{row['minutes']:.2f} min | {sps:.0f} samples/s{' *best*' if row.get('new_best') else ''}"
            f"{' (partial)' if partial else ''}")
        if cfg.save_ckpt:
            if partial:
                # 續跑檔只在 epoch 結束時寫：ckpt_last.pt 維持上一個 epoch 結束時的狀態，--resume 從那個 epoch 之後接著跑；
                # 這個 epoch 做到一半的權重另存（只有權重，不能續跑，也不覆蓋 ckpt_last.pt）
                E.save_atomic(ckpt_obj(epoch, with_opt=False), out / "ckpt_timeout.pt")
                log(f"[ckpt] 時間上限停在 epoch {epoch + 1} 中途：ckpt_last.pt 維持第 {epoch} 個 epoch 結束時的狀態"
                    f"{'' if ck_path.exists() else '（還沒有，這次不能 --resume）'}，這個 epoch 做到一半的權重另存 ckpt_timeout.pt（不能續跑）；"
                    f"--resume 會把第 {epoch + 1} 個 epoch 從頭重做（本次已花 {ep_seconds / 60:.1f} 分鐘不會算進累計）")
            else:
                E.save_atomic(ckpt_obj(epoch + 1, with_opt=True), ck_path)
        write_json(out / "metrics.json", metrics_doc(False, timed_out, epochs_done, stopped))
        prog["stage"] = "train"
        if timed_out or stopped:
            break

    # ---------------- 收尾
    if state["last_eval"] is None and eval_names:
        raise TrainingError("沒有任何評估結果")
    if args.save_panels > 0 and not eval_names:
        log("[panels] 沒有評估子集，略過 --save-panels")
    elif args.save_panels > 0:
        eval_net.eval()
        pcache = eval_caches.get(primary)       # 範例圖只有幾張：磁碟快取的批次不是走 iter_batches 來的，直接現算
        save_panels(lambda b: E.forward_db(ctx, eval_net, b, cache=None if isinstance(pcache, featcache.DiskFeatures) else pcache),
                    datas[primary], device,
                    cfg.bands, args.save_panels, out, ctx.fparams, log)
    doc = metrics_doc(True, timed_out, epochs_done, stopped)
    write_json(out / "metrics.json", doc)
    if composite:
        if cfg.save_ckpt and not timed_out and not stopped:
            E.save_atomic(ckpt_obj(epochs_done, with_opt=False), out / "ckpt_final.pt")      # 只有權重（提交用）
        tl = state.get("train_loss_last")
        log(f"[done] {cfg.data.train_subset}（{' + '.join(parts_names)}）訓練完成，{epochs_done}/{cfg.epochs} 個 epoch，"
            f"最後一個 epoch 的 train_loss {_fmt(tl, 5)}；沒有評估。{doc['minutes']:.2f} 分鐘，{(doc['samples_per_sec'] or 0):.0f} samples/s"
            f"{'，timed_out' if timed_out else ''}{'，(--stop-after-epochs，未完成)' if stopped else ''}"
            f"{'；權重在 ckpt_final.pt' if (cfg.save_ckpt and not timed_out and not stopped) else ''}")
        print(f"RESULT run_id={run_id} no_eval=1 trained_on={cfg.data.train_subset} epochs={epochs_done} "
              f"train_loss={_fmt(tl, 5)} minutes={doc['minutes']:.2f}", flush=True)
        return doc
    be = state["last_eval"][primary]
    bb = state["best_eval"][primary]
    log(f"[done] 最後一個 epoch（{state['last_eval_epoch']}）{primary}: 415={_fmt(be['rmse415'], 4)} 58={_fmt(be['rmse58'], 4)}"
        f"（參考：best epoch {state['best_epoch']} 為 415={_fmt(bb['rmse415'], 4)} 58={_fmt(bb['rmse58'], 4)}）"
        f"，{doc['minutes']:.2f} 分鐘，{(doc['samples_per_sec'] or 0):.0f} samples/s"
        f"{'，timed_out' if timed_out else ''}{'，(--stop-after-epochs，未完成)' if stopped else ''}")
    print(f"RESULT run_id={run_id} rmse415={_fmt(be['rmse415'], 4)} rmse58={_fmt(be['rmse58'], 4)} "
          f"minutes={doc['minutes']:.2f}", flush=True)
    return doc


def _check_resume(cfg: Config, old: Config, log) -> None:
    a, b = cfg.to_dict(), old.to_dict()
    ignore = {"epochs", "eval_every", "eval_at", "save_ckpt"}
    ignore_data = {"eval_subsets", "eval_limit", "eval_batch_size", "preload", "cache_features",
                   "cache_features_where", "cache_dir", "cache_prewarm", "cache_prefetch", "cache_readers"}
    diffs = [k for k in a if k not in ignore and k != "data" and a[k] != b.get(k)]
    diffs += [f"data.{k}" for k in a["data"] if k not in ignore_data and a["data"][k] != b["data"].get(k)]
    if diffs:
        raise ValueError(f"--resume 的設定與 checkpoint 內的不同：{diffs}（只有 epochs、eval 相關欄位可以改）")
    if cfg.epochs != old.epochs:
        log(f"[resume] 警告：epochs 從 {old.epochs} 改成 {cfg.epochs}，學習率曲線會跟原本的不同")


def _raise_nonfinite(ctx: E.Ctx, inp: E.TrainInputs, epoch: int, step: int, lr: float) -> None:
    x_ok = bool(torch.isfinite(inp.x).all())
    y_ok = bool(torch.isfinite(inp.y).all())
    raise TrainingError(
        f"訓練 loss 變成 NaN/Inf（epoch {epoch + 1} step {step + 1}，lr {lr:.3g}）。這一批的特徵是否有限：{x_ok}，"
        f"目標是否有限：{y_ok}。若輸入都正常，多半是 lr 太大或 fp16 溢位：降低 optimizer.lr、設 optimizer.grad_clip，"
        f"或把 amp 關掉重現。")


if __name__ == "__main__":
    sys.exit(main())
