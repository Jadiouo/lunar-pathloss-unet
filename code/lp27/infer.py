"""推論：``python -m lp27.infer --ckpt <ckpt> [--ckpt <ckpt2>] --split test --out <dir> [--tta d4]``（規格 3.9）。

每個樣本每個頻段各寫一個 ``pl415_<sample_id>.npy``、``pl58_<sample_id>.npy``（H×W，float32，dB；官方是 256×256），
另寫 ``infer_meta.json`` 與 ``latency.json``。測試集沒有目標與 mask 也能跑。不需要網路。

- 多個 ``--ckpt``：每個頻段取所有涵蓋該頻段的 checkpoint 的平均；兩個頻段都要有人涵蓋
  （例如 B0 的 415 與 58 各一個 checkpoint）。
- 降解析度（128）訓練的模型：輸入先降、預測後雙線性放大回原生解析度。
- ``--tta d4``：8 種 D4 變換各預測一次，轉回後平均（網路前向約 8 倍；特徵見下一條）。預設仍是不做 TTA（none）。
- ``--tta d4b``：同一個 D4 TTA，但 8 個方向的特徵疊成 batch = 8B，每個成員只做一次前向（``Predictor.tta_d4_batched``）。
  只在同一張圖的 8 個視角之間疊 batch，不跨測試樣本（每張圖仍是獨立的一次呼叫）；數值與 ``d4`` 只差 batch 大小造成的浮點運算順序
  （網路沒有跨樣本的層）。代價是前向峰值記憶體約 8 倍。特徵共用、``--tta-recompute``、``--no-share-features`` 與 d4 一樣照用。
- 特徵共用（預設開，``lp27/sharedfeat.py``）：每張輸入每個「(特徵, 參數)」只算一次，所有成員共用（逐位元與各自重算相同）；
  D4 TTA 在原始方向算一次貴的特徵（射線類，D4 純量場），其他 7 個方向旋轉過去，規則與訓練時對快取特徵做 D4 相同
  （其餘便宜特徵每個方向用旋轉後的輸入現算，成員之間共用）。``--no-share-features`` 關掉（每個成員、每個方向各自重算，
  改動前的行為）；``--tta-recompute`` 只關掉旋轉（D4 每個方向重算特徵，仍跨成員共用）。對照量測用。
- latency.json：batch = 1，含特徵計算、host→device 搬運、模型前向、（TTA 的 8 次）與結果搬回 host，
  前面先暖機；單位毫秒；``--latency-n`` 筆樣本的平均、p50、p95、最大值與裝置。除了總時間（``mean_ms`` 等，量測時不插入任何
  額外的同步），另外分開記：``total_ms``（同上，mean／p50／p95／max／min）、``features_ms``（特徵計算；共用後是共用的那一次計算，含 TTA 的旋轉與組裝）、
  ``forward_ms``（網路前向＋head＋還原成 dB＋放大，= 前向段總時間 − 特徵）、``transfer_ms``（host→device 與 device→host）。
  後三項在另一輪量（每個特徵計算前後各做一次 ``cuda.synchronize``，才分得開），所以三項相加會略大於 total_ms。
  GPU 上每次計時前後都 ``torch.cuda.synchronize``。

只量延遲（Kaggle T4 上用；``kind: latency`` 的 job 跑的就是這個）::

    python -m lp27.infer --latency-only --split val --limit 64 --latency-n 100 --warmup 10 --latency-tta both --out <dir> \\
        --random-member configs/variants/f2_pixprior_pf.yaml --member-set bands=[415] \\
        --random-member configs/variants/f2_pixprior_pf.yaml

- ``--latency-only``：不寫任何預測檔，只量延遲；``--latency-tta both`` 一次量沒有 TTA 與 d4 TTA（8 次）兩種，latency.json 變成
  ``{"none": {…}, "d4": {…}, "members": […]}``（TTA 8 次的總時間就是 ``d4.total_ms``）。
- ``--random-member <config>``（可重複；其後的 ``--member-set k=v`` 屬於它）：沒有 checkpoint 時用該設定建同結構、隨機初始化的
  模型來量（延遲與權重的值無關；``--ckpt`` 與它可以混用，成員就是全部加起來）。只能和 ``--latency-only`` 一起用。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import engine as E
from .config import load_config
from .data.splits import load_splits
from .train import PROJECT_ROOT, seed_everything, write_json


class _MemberSet(argparse.Action):
    """``--member-set k=v``：加到最近一個 ``--random-member`` 的覆寫清單。"""

    def __call__(self, parser, ns, values, option_string=None):
        if not ns.random_member:
            parser.error("--member-set 要放在對應的 --random-member 後面")
        ns.member_sets[-1].append(values)


class _RandomMember(argparse.Action):
    def __call__(self, parser, ns, values, option_string=None):
        ns.random_member = list(ns.random_member or []) + [values]
        ns.member_sets = list(ns.member_sets or []) + [[]]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", action="append", default=[], help="可重複；取平均（沒有 --random-member 時至少要一個）")
    p.add_argument("--random-member", action=_RandomMember, default=None, metavar="CONFIG",
                   help="只量延遲用：用這個設定檔建隨機初始化的同結構模型當成員（可重複；要搭配 --latency-only）")
    p.add_argument("--member-set", action=_MemberSet, default=None, metavar="KEY=VALUE",
                   help="覆寫最近一個 --random-member 的設定（可重複）")
    p.set_defaults(member_sets=[])
    p.add_argument("--latency-only", action="store_true", help="不寫預測檔，只量延遲（寫 latency.json）")
    p.add_argument("--latency-tta", choices=["none", "d4", "d4b", "both", "all"], default=None,
                   help="延遲要量哪種 TTA；預設跟 --tta。both = 沒有 TTA 與 d4（8 次）各量一次；all = none、d4、d4b（疊成 batch）三種都量")
    p.add_argument("--run-id", default=None, help="只用於印在 RESULT 行（kind=latency）")
    p.add_argument("--split", default="test", help="test（預設）、val／official_val、train，或 scr_holdout 等子集名稱")
    p.add_argument("--out", required=True)
    p.add_argument("--data-root", default=os.environ.get("LP27_DATA_ROOT", str(PROJECT_ROOT / "data" / "raw")))
    p.add_argument("--splits", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--tta", choices=["none", "d4", "d4b"], default="none",
                   help="none（預設）｜d4（8 個視角各前向一次）｜d4b（同樣的 8 個視角疊成一個 batch 前向一次）")
    p.add_argument("--no-share-features", action="store_true",
                   help="關掉特徵共用：每個成員、每個 TTA 方向各自重算特徵（改動前的行為，對照量測用）")
    p.add_argument("--tta-recompute", action="store_true",
                   help="D4 TTA 的每個方向都重算特徵（不旋轉 k=0 的特徵；仍跨成員共用）")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help=">0：只推前 N 筆（煙霧測試用）")
    p.add_argument("--latency-n", type=int, default=50, help="量延遲用幾筆樣本（0 = 不量）")
    p.add_argument("--warmup", type=int, default=5)
    return p


def pick_rows(split: str, splits_path, stores: E.Stores, limit: int):
    if split in ("test", "val", "train"):
        store = stores.get(split)
        rows = np.arange(len(store), dtype=np.int64)
        return store, (rows[:limit] if limit > 0 else rows)
    splits = None
    if E.split_of(split) == "train":
        splits = load_splits(splits_path or str(PROJECT_ROOT / "data/interim/splits_v1.json"))
        E.check_splits(splits, stores.get("train"))
    return E.subset_rows(split, splits, stores, limit)


def make_predict(pred: E.Predictor, tta: str, rotate: bool = True):
    """predict(batch) -> (pred, los)：tta = none｜d4｜d4b。d4 走 ``Predictor.tta_d4``（依 ``pred.share_features`` 共用特徵），
    d4b 走 ``Predictor.tta_d4_batched``（同樣的視角與特徵規則，8 個視角疊成一個 batch 前向）。"""
    if tta == "d4":
        return lambda b: pred.tta_d4(b, native=True, rotate=rotate)
    if tta == "d4b":
        return lambda b: pred.tta_d4_batched(b, native=True, rotate=rotate)
    if tta != "none":
        raise ValueError(f"tta 只能是 none｜d4｜d4b：{tta!r}")
    return pred.predict_native


def _stats(ts) -> dict:
    ts = np.asarray(ts, dtype=np.float64)
    return {"mean": float(ts.mean()), "p50": float(np.percentile(ts, 50)), "p95": float(np.percentile(ts, 95)),
            "max": float(ts.max()), "min": float(ts.min())}


def measure_latency(predict, data: E.MmapData, device: torch.device, n: int, warmup: int, tta: str) -> dict:
    """batch = 1 的單張延遲。第一輪只量總時間（host→device、特徵、前向、（TTA 8 次）、device→host，量測時不插額外同步，
    就是實際跑起來的時間）；第二輪另外量分項：把 ``E.compute_x``（各成員自己算特徵）與 ``E.shared_features``（特徵共用時的計算：所有成員、
    TTA 每個方向各一次；含旋轉與組裝）包起來，前後各 synchronize，特徵時間 = 這些呼叫的時間總和，前向 = 前向段總時間 − 特徵，傳輸 = 兩次搬運。"""
    n = min(n, data.n)
    n_w = min(warmup, data.n)
    cuda = device.type == "cuda"

    def sync() -> None:
        if cuda:
            torch.cuda.synchronize(device)

    def one(i: int) -> float:
        cpu_b = data.fetch(np.array([i]))                 # 讀檔不計時
        sync()
        t = time.perf_counter()
        b = cpu_b.to(device)
        pred, _ = predict(b)
        pred.float().cpu()                                # 取回結果（也會同步）
        return (time.perf_counter() - t) * 1000.0

    for i in range(n_w):
        one(i)
    ts = np.array([one(i % data.n) for i in range(n)])

    acc = {"feat": 0.0, "calls": 0}
    orig, orig_shared = E.compute_x, E.shared_features

    def timed(fn):
        def wrapped(*args, **kwargs):
            sync()
            t = time.perf_counter()
            out = fn(*args, **kwargs)
            sync()
            acc["feat"] += (time.perf_counter() - t) * 1000.0
            acc["calls"] += 1
            return out
        return wrapped

    feat, fwd, xfer, tot2 = [], [], [], []
    E.compute_x, E.shared_features = timed(orig), timed(orig_shared)
    try:
        for i in range(n_w + n):
            cpu_b = data.fetch(np.array([i % data.n]))
            sync()
            t0 = time.perf_counter()
            b = cpu_b.to(device)
            sync()
            t1 = time.perf_counter()
            acc["feat"], acc["calls"] = 0.0, 0
            pred, _ = predict(b)
            sync()
            t2 = time.perf_counter()
            pred.float().cpu()
            t3 = time.perf_counter()
            if i >= n_w:
                predict_ms = (t2 - t1) * 1000.0
                feat.append(acc["feat"])
                fwd.append(max(predict_ms - acc["feat"], 0.0))
                xfer.append((t1 - t0 + t3 - t2) * 1000.0)
                tot2.append((t3 - t0) * 1000.0)
    finally:
        E.compute_x, E.shared_features = orig, orig_shared
    st = _stats(ts)
    return {"mean_ms": st["mean"], "p50_ms": st["p50"], "p95_ms": float(np.percentile(ts, 95)),
            "max_ms": st["max"], "min_ms": st["min"], "n": int(n), "warmup": int(n_w),
            "device": str(device), "gpu": E.gpu_name(device), "tta": tta, "batch_size": 1,
            "total_ms": st, "features_ms": _stats(feat), "forward_ms": _stats(fwd), "transfer_ms": _stats(xfer),
            "total_ms_breakdown_pass": _stats(tot2), "compute_x_calls_per_sample": int(acc["calls"]),
            "includes": ["host_to_device", "features", "model_forward", {"d4": "tta_x8", "d4b": "tta_x8_batched"}.get(tta, "no_tta"),
                         "device_to_host"],
            "threads": torch.get_num_threads()}


def member_info(m) -> dict:
    return {"source": m.path, "random_init": m.epoch is None, "model": m.cfg.model.name, "head": m.cfg.head.name,
            "bands": list(m.bands), "features": list(m.cfg.features), "n_feat": m.ctx.n_feat, "in_ch": m.ctx.in_ch,
            "factor": m.factor, "params": m.net.n_params(), "amp": m.ctx.amp_on}


RUNTIME_LIMIT_MS = 500.0   # 官方每張的上限（batch 1，含特徵；官方說明：NVIDIA L40 或更快）


def gpu_compute_apps(device) -> list | None:
    """量測當下 GPU 上有哪些計算程序（``nvidia-smi --query-compute-apps``，不含自己）；非 CUDA 或查不到回 None。
    只用來在 runtime.json 標明「量的時候 GPU 是不是共用」（共用時延遲可能高一倍），不影響任何計算。"""
    import subprocess
    if not str(device).startswith("cuda"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    res = []
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 3 and parts[0].isdigit() and int(parts[0]) != os.getpid():
            res.append({"pid": int(parts[0]), "process": parts[1], "used_mib": parts[2]})
    return res


def runtime_report(lat: dict, members: list, gpu_apps: dict | None = None) -> dict:
    """由 latency.json 的一組量測（單一 TTA）整理出人看得懂的 runtime.json。只重新整理已量到的數字，不碰任何計算。
    ``gpu_apps``：{"before": [...], "after": [...]}（量測前後 GPU 上別的計算程序，見 gpu_compute_apps）；有給就寫進 ``gpu_other_processes``。

    欄位 ``seconds_per_map``、``device``、``notes`` 是官方 ``score_submission.py`` 說明的 runtime.json 格式；其餘是補充。"""
    per_band = {b: sum(1 for m in members if b in m["bands"]) for b in E.BANDS}
    tta = lat["tta"]
    cpu = str(lat["device"]).startswith("cpu")
    notes = (f"batch size 1; per-map time includes feature computation, host-to-device copy, model forward"
             f"{' (8 D4 TTA passes)' if tta == 'd4' else ' (8 D4 TTA views stacked into one batch of 8, one forward pass per member; the views are of the same map, nothing is shared across maps)' if tta == 'd4b' else ' (no TTA)'}, and device-to-host copy; "
             f"data loading from disk is not timed. Ensemble members per band: "
             + ", ".join(f"{b} MHz x{n}" if b == "415" else f"5.8 GHz x{n}" for b, n in per_band.items())
             + f". Timed on {lat['n']} maps after {lat['warmup']} warm-up maps.")
    if cpu:
        notes += " WARNING: measured on CPU only; this is not the GPU latency."
    rep = {"seconds_per_map": lat["mean_ms"] / 1000.0, "device": lat["gpu"], "notes": notes,
            "batch_size": int(lat["batch_size"]), "tta": tta, "n_members_total": len(members),
            "members_per_band": per_band, "n_maps_timed": int(lat["n"]), "n_warmup": int(lat["warmup"]),
            "mean_ms": lat["mean_ms"], "p50_ms": lat["p50_ms"], "p95_ms": lat["p95_ms"], "max_ms": lat["max_ms"],
            "breakdown_mean_ms": {"features": lat["features_ms"]["mean"], "forward": lat["forward_ms"]["mean"],
                                  "transfer": lat["transfer_ms"]["mean"]},
            "includes": list(lat["includes"]), "limit_ms": RUNTIME_LIMIT_MS,
            "mean_under_limit": bool(lat["mean_ms"] < RUNTIME_LIMIT_MS),
            "p95_under_limit": bool(lat["p95_ms"] < RUNTIME_LIMIT_MS),
            "max_under_limit": bool(lat["max_ms"] < RUNTIME_LIMIT_MS),
            "measured_on_cpu": bool(cpu)}
    if gpu_apps is not None:
        b, a_ = gpu_apps.get("before"), gpu_apps.get("after")
        rep["gpu_other_processes"] = gpu_apps
        rep["gpu_shared_during_measurement"] = (None if b is None or a_ is None else bool(b or a_))
    return rep


def build_predictor(a, device, native_hw, meta: dict) -> E.Predictor:
    """--ckpt 的 checkpoint 加 --random-member 的隨機初始化成員（後者只給 --latency-only 用）。"""
    members = [E.Member(c, device, native_hw) for c in a.ckpt]
    for cfgp, sets in zip(a.random_member or [], a.member_sets):
        cfg = load_config(cfgp, list(sets))
        if cfg.data.pathloss_range_db is None:
            cfg.data.pathloss_range_db = [float(v) for v in meta["pathloss_range_db"]]
        if cfg.feature_params.hm_range is None:
            cfg.feature_params.hm_range = [float(v) for v in meta["heightmap_range_m"]]
        cfg.validate()
        seed_everything(cfg.seed)
        members.append(E.Member.random_init(cfg, device, native_hw, label=f"random_init:{Path(cfgp).name}"
                                            + (f"[{','.join(sets)}]" if sets else "")))
    return E.Predictor.from_members(members, device)


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if not a.ckpt and not a.random_member:
        raise SystemExit("需要至少一個 --ckpt（或只量延遲時用 --random-member <設定檔>）")
    if a.random_member and not a.latency_only:
        raise SystemExit("--random-member 是隨機權重，只能搭配 --latency-only 量延遲，不能用來產生預測")
    device = torch.device(a.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    E.set_threads()
    stores = E.Stores(a.data_root)
    store, rows = pick_rows(a.split, a.splits, stores, a.limit)
    H, W = store.hw
    pred = build_predictor(a, device, (H, W), stores.any().metadata)
    if pred.bands != tuple(E.BANDS):
        raise E.DataError(f"checkpoint 只涵蓋頻段 {pred.bands}；要輸出兩個頻段，請再給涵蓋另一個頻段的 --ckpt")
    pred.share_features = not a.no_share_features
    predict = make_predict(pred, a.tta, not a.tta_recompute)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = store.index["sample_id"][rows]
    data = E.MmapData(store, rows, 1, a.split)
    done, secs = 0, 0.0
    if not a.latency_only:
        print(f"[infer] {a.split}: {data.n} 個樣本 → {out}（{H}x{W}，bands {pred.bands}，tta={a.tta}，device={device}，"
              f"ckpt factor {pred.factors}）", flush=True)
        t0 = time.time()
        with torch.no_grad():
            for pos_i, batch in zip(range(0, data.n, a.batch_size),
                                    E.iter_batches(data, E.make_plan(data.n, a.batch_size), device)):
                p, _ = predict(batch)
                arr = p.float().cpu().numpy()                 # (B,2,H,W)，通道順序 [415, 58]
                for j in range(arr.shape[0]):
                    sid = ids[pos_i + j]
                    for c, b in enumerate(E.BANDS):
                        np.save(out / f"pl{b}_{sid}.npy", np.ascontiguousarray(arr[j, c], dtype=np.float32))
                done += arr.shape[0]
        secs = time.time() - t0
        print(f"[infer] 寫出 {done * 2} 個檔案，{secs:.1f} 秒（{done / max(secs, 1e-9):.1f} 樣本/秒）", flush=True)
    lat = None
    if a.latency_n > 0 and data.n > 0:
        gpu_before = gpu_compute_apps(device)
        ttas = {"both": ["none", "d4"], "all": ["none", "d4", "d4b"]}.get(a.latency_tta) or [a.latency_tta or a.tta]
        res = {}
        for t in ttas:
            pf = make_predict(pred, t, not a.tta_recompute)
            res[t] = measure_latency(pf, data, device, a.latency_n, a.warmup, t)
            r = res[t]
            print(f"[infer] 延遲（batch=1，含特徵，tta={t}，{len(pred.members)} 個模型）：總 mean {r['mean_ms']:.1f} ms，p50 {r['p50_ms']:.1f}，"
                  f"p95 {r['p95_ms']:.1f}，max {r['max_ms']:.1f}（{r['n']} 筆，{r['gpu']}）；分項 mean：特徵 {r['features_ms']['mean']:.1f}、"
                  f"前向 {r['forward_ms']['mean']:.1f}、搬運 {r['transfer_ms']['mean']:.1f} ms", flush=True)
        gpu_after = gpu_compute_apps(device)
        members = [member_info(m) for m in pred.members]
        lat = res[ttas[0]] if len(ttas) == 1 else {**res, "device": str(device), "gpu": E.gpu_name(device)}
        lat["members"], lat["n_members"] = members, len(members)
        write_json(out / "latency.json", lat)
        write_json(out / "runtime.json", runtime_report(res.get(a.tta, res[ttas[0]]), members,
                                                                {"before": gpu_before, "after": gpu_after}))
        first = res[ttas[0]]
        d4, d4b = res.get("d4"), res.get("d4b")
        print("RESULT run_id=%s kind=latency n_members=%d total_ms=%.2f features_ms=%.2f forward_ms=%.2f transfer_ms=%.2f%s" % (
            a.run_id or out.name, len(members), first["mean_ms"], first["features_ms"]["mean"], first["forward_ms"]["mean"],
            first["transfer_ms"]["mean"], (" tta8_total_ms=%.2f" % d4["mean_ms"]) if d4 is not None else "") +
            ((" tta8b_total_ms=%.2f" % d4b["mean_ms"]) if d4b is not None else ""), flush=True)
    write_json(out / "infer_meta.json", {"split": a.split, "n_samples": int(done), "shape": [int(H), int(W)],
                                         "dtype": "float32", "bands": list(E.BANDS), "ckpts": [os.fspath(c) for c in a.ckpt],
                                         "tta": a.tta, "seconds": secs, "device": str(device),
                                         "latency_only": bool(a.latency_only),
                                         "share_features": bool(pred.share_features),
                                         "tta_rotate_features": bool(pred.share_features and not a.tta_recompute),
                                         "random_members": list(a.random_member or []),
                                         "files": "pl{415,58}_<sample_id>.npy"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
