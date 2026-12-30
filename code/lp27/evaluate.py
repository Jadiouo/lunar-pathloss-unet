"""評估：``python -m lp27.evaluate --ckpt <ckpt> [--ckpt <ckpt2> ...] --split official_val [--split scr_holdout]``（規格 3.9）。

輸出（--out，預設 <第一個 ckpt 的資料夾>/eval_<split>）：``metrics.json``（格式與 train.py 相同：
``{"eval": {split: {...}}, "primary_eval": 第一個 split, ...}``）與 ``per_sample.npz``（第一個 split；其餘是
``per_sample_<split>.npz``）。

- 預設在 checkpoint 訓練時的解析度上評估，數字與訓練結束時相同（同一個 checkpoint、同一份資料）。
  ``--native`` 改在原生解析度（256）評估：降解析度訓練的模型會先降、預測後雙線性放大，這個數字才能和 256 的模型比。
- 預設評 **最後一個 epoch** 的權重（``ckpt_last.pt``）：``--run <訓練輸出資料夾>``，或 ``--ckpt`` 給資料夾，都會用該資料夾的
  ``ckpt_last.pt``；``--ckpt`` 明確給檔案路徑（例如 ckpt_best.pt）時照給的。
- ``--save-panels N``：對第一個 split 固定的 N 個樣本各存一張範例圖到 ``<out>/panels/``（需要 matplotlib，缺就略過）。
- 多個 ``--ckpt`` 取平均；單頻段模型（例如 B0 的 415 與 58 各一個）可以合成一個兩頻段的預測器。
- ``--tta d4``：8 種 D4 變換各預測一次，轉回後平均。``--tta d4b``：同樣的 D4 TTA，8 個視角疊成一個 batch 前向（數值與 d4 只差浮點運算順序）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import engine as E
from .data.splits import load_splits
from .train import PROJECT_ROOT, clean, write_json


def build_parser(prog_doc=__doc__) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=prog_doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", action="append", default=None,
                   help="可重複；多個取平均。給檔案就用該檔；給資料夾就用資料夾內的 ckpt_last.pt")
    p.add_argument("--run", default=None, help="訓練輸出資料夾；等於 --ckpt <資料夾>/ckpt_last.pt（預設評最後一個 epoch）")
    p.add_argument("--split", action="append", default=None,
                   help="必填，可重複：scr_holdout、scr_train、proxy_train、official_val。沒有預設值："
                        "official_val 是昂貴的尺，只評基準與通過全量確認的候選（開發筆記（未公開）），要評一定要自己寫出來")
    p.add_argument("--out", default=None)
    p.add_argument("--data-root", default=os.environ.get("LP27_DATA_ROOT", str(PROJECT_ROOT / "data" / "raw")))
    p.add_argument("--splits", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=0, help="0 = 用 checkpoint 設定裡的 eval batch size")
    p.add_argument("--limit", type=int, default=0, help=">0：每個 split 只取前 N 筆")
    p.add_argument("--native", action="store_true", help="在原生解析度評估")
    p.add_argument("--tta", choices=["none", "d4", "d4b"], default="none")
    p.add_argument("--no-share-features", action="store_true",
                   help="關掉特徵共用（每個成員、每個 TTA 方向各自重算；見 lp27/sharedfeat.py）")
    p.add_argument("--save-panels", type=int, default=0, metavar="N", help="存 N 張範例圖到 <out>/panels/（需要 matplotlib）")
    p.add_argument("--preload", choices=["auto", "gpu", "ram", "mmap"], default="auto")
    return p


def resolve_ckpts(ckpts, run) -> list[str]:
    """--ckpt（檔案或資料夾）與 --run 解析成 checkpoint 檔案路徑；資料夾一律對應 ckpt_last.pt。"""
    paths = list(ckpts or [])
    if run:
        paths.append(run)
    if not paths:
        raise SystemExit("需要 --ckpt <檔案> 或 --run <訓練輸出資料夾>")
    out = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            p = p / "ckpt_last.pt"
        if not p.is_file():
            raise SystemExit(f"找不到 checkpoint：{p}")
        out.append(os.fspath(p))
    return out


def main(argv=None) -> int:
    parser = build_parser()
    a = parser.parse_args(argv)
    if not a.split:
        parser.error("一定要寫 --split（例如 --split scr_holdout）。沒有預設值：official_val 只評基準與通過全量確認的候選，"
                     "要評它請明確寫 --split official_val 並記進 開發筆記（未公開）")
    a.ckpt = resolve_ckpts(a.ckpt, a.run)
    t0 = time.time()
    device = torch.device(a.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    E.set_threads()
    splits_names = a.split
    stores = E.Stores(a.data_root)
    native_hw = stores.any().hw
    pred = E.Predictor(a.ckpt, device, native_hw)
    cfg0 = pred.members[0].cfg
    bs = a.batch_size or cfg0.data.eval_batch_size or cfg0.batch_size
    native = a.native or len(pred.factors) != 1
    f_data = 1 if native else pred.factors[0]
    base = pred.predict_native if native else pred.forward_db
    pred.share_features = not a.no_share_features
    predict = {"d4": lambda b: pred.tta_d4(b, native=native),
               "d4b": lambda b: pred.tta_d4_batched(b, native=native)}.get(a.tta, base)
    splits = None
    if any(E.split_of(s) == "train" for s in splits_names):
        sp = a.splits or str(PROJECT_ROOT / "data/interim/splits_v1.json")
        splits = load_splits(sp)
        E.check_splits(splits, stores.get("train"))
    out = Path(a.out) if a.out else Path(a.ckpt[0]).resolve().parent / ("eval_" + "+".join(splits_names))
    out.mkdir(parents=True, exist_ok=True)
    print(f"[evaluate] ckpt={a.ckpt} bands={pred.bands} 解析度 factor={f_data}（{'原生' if native else '訓練時'}）"
          f" tta={a.tta} device={device} splits={splits_names}", flush=True)

    results, n_seen, panel_data = {}, 0, None
    for i, nm in enumerate(splits_names):
        store, rows = E.subset_rows(nm, splits, stores, a.limit)
        est = E._est_bytes(len(rows), int(np.unique(store.index["hm_row"][rows]).size), native_hw, f_data)
        mode = E.resolve_preload(a.preload, device, est)
        data = E.build_data(store, rows, f_data, mode, device, nm)
        r, ps = E.eval_loop(predict, data, device, pred.bands, bs, float(f_data), pred.members[0].ctx.fparams)
        results[nm] = r
        n_seen += data.n
        if i == 0:
            panel_data = data
        ps.save(out / ("per_sample.npz" if i == 0 else f"per_sample_{nm}.npz"))
        print(f"[evaluate] {nm}: rmse415={r['rmse415']} rmse58={r['rmse58']}（{data.n} 個樣本）", flush=True)
    n_panels = 0
    if a.save_panels > 0 and panel_data is not None:
        from .panels import save_panels
        fp = dict(pred.members[0].ctx.fparams, pixel_size=float(f_data))
        n_panels = save_panels(predict, panel_data, device, pred.bands, a.save_panels, out, fp, lambda m: print(m, flush=True))
    minutes = (time.time() - t0) / 60
    doc = {"eval": results, "primary_eval": splits_names[0], "minutes": minutes,
           "samples_per_sec": n_seen / max(time.time() - t0, 1e-9), "gpu": E.gpu_name(device),
           "params": sum(m.net.n_params() for m in pred.members),
           "timed_out": False, "epochs_done": pred.members[0].epoch, "best_epoch": pred.members[0].epoch,
           "ckpts": [os.fspath(p) for p in a.ckpt], "tta": a.tta, "native": native, "resolution": native_hw[0] // f_data, "panels": n_panels}
    write_json(out / "metrics.json", doc)
    r0 = results[splits_names[0]]
    fmt = lambda v: "nan" if v is None else f"{v:.4f}"
    print(f"RESULT run_id={out.name} rmse415={fmt(r0['rmse415'])} rmse58={fmt(r0['rmse58'])} minutes={minutes:.2f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
