"""範例圖：對主要評估子集固定的 N 個樣本各存一張 PNG（``<out>/panels/``）。

每張 2×4：左欄 高度圖（紅星 = 發射器）與 LOS 圖；右邊每個頻段一列：目標、預測、誤差（預測 − 目標，
固定色階 ±15 dB；無效像素塗灰）。

- 樣本挑法：依列號（row）排序後等距取 N 個（``panel_positions``），固定不變、同時涵蓋 51 發射器與單發射器的地形。
- 資料準備（``collect_panel_data``）與畫圖（``render_panels``）分開；matplotlib 只在畫圖函式內 import，
  缺套件時印一行訊息後略過（回傳 0），不會讓訓練或評估失敗。
- 每張圖控制在 ``MAX_KB``（300 KB）以內：依序降低 dpi 重存，直到夠小。
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import torch

MAX_KB = 300
ERR_RANGE_DB = 15.0
DPI_STEPS = (80, 64, 52, 42, 34)


def panel_positions(rows: np.ndarray, k: int) -> np.ndarray:
    """rows：資料集的列號（每個位置一個）。依列號排序後等距取 k 個，回傳它們在 rows 裡的位置（升冪、不重複）。
    k >= 樣本數時取全部。"""
    rows = np.asarray(rows)
    n = rows.size
    if k <= 0 or n == 0:
        return np.zeros(0, np.int64)
    order = np.argsort(rows, kind="stable")
    k = min(int(k), n)
    sel = np.unique(np.round(np.linspace(0, n - 1, k)).astype(np.int64))
    return order[sel]


@torch.no_grad()
def collect_panel_data(predict: Callable, data, device: torch.device, bands: Sequence[str],
                       positions: np.ndarray, fparams: Optional[dict] = None) -> list[dict]:
    """逐一預測這些樣本（batch = 1），回傳畫圖需要的 numpy 資料。

    predict(batch) -> (pred_db (1,len(bands),h,w), los 或 None)；los 沒給就用 features 現算（fparams 要含 pixel_size）。
    """
    from .config import BANDS
    from .features import compute_features

    ch = [BANDS.index(b) for b in bands]
    items = []
    for pos in np.asarray(positions, dtype=np.int64):
        b = data.finish(data.fetch(np.array([pos])), device)
        pred, los = predict(b)
        if los is None:
            with torch.autocast(device_type=device.type, enabled=False):
                los = compute_features(b.hm, b.tx_rc, ["los"], fparams or {}) > 0.5
        tid = None
        if getattr(data, "terrain_id", None) is not None:
            tid = int(np.asarray(data.terrain_id)[int(b.row[0])])
        items.append({
            "row": int(b.row[0]), "terrain_id": tid, "hm_row": int(b.hm_row[0]), "n_tx": int(b.n_tx[0]),
            "tx_rc": b.tx_rc[0].cpu().numpy().astype(int), "bands": list(bands),
            "hm": b.hm[0, 0].cpu().numpy(), "los": los[0, 0].cpu().numpy().astype(bool),
            "target": b.pl[0, ch].cpu().numpy().astype(np.float32),
            "pred": pred[0].float().cpu().numpy().astype(np.float32),
            "mask": b.mask[0, ch].cpu().numpy().astype(bool),
        })
    return items


def item_rmse(it: dict) -> list:
    """每個頻段在這個樣本上的 masked RMSE（沒有有效像素時為 nan）。"""
    out = []
    for j in range(len(it["bands"])):
        m = it["mask"][j]
        out.append(float(np.sqrt(((it["pred"][j] - it["target"][j])[m] ** 2).mean())) if m.any() else float("nan"))
    return out


def panel_name(it: dict) -> str:
    tid = it["terrain_id"] if it["terrain_id"] is not None else f"h{it['hm_row']}"
    return f"panel_row{it['row']:05d}_terrain{tid}_ntx{it['n_tx']}.png"


def render_panels(items: list[dict], out_dir, max_kb: int = MAX_KB) -> int:
    """畫圖並存檔，回傳寫了幾張。沒有 matplotlib 時印一行訊息、回傳 0。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:      # noqa: BLE001 - 缺套件（或後端壞掉）都只略過
        print("[panels] 沒有 matplotlib，略過範例圖", flush=True)
        return 0
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_written = 0
    for it in items:
        fig, axes = plt.subplots(2, 4, figsize=(12, 6.2))
        for ax in axes.ravel():
            ax.set_xticks([])
            ax.set_yticks([])
        r, c = it["tx_rc"]
        axes[0, 0].imshow(it["hm"], cmap="terrain")
        axes[0, 0].plot([c], [r], marker="*", color="red", markersize=11, markeredgecolor="white")
        axes[0, 0].set_title(f"height (m) {it['hm'].min():.0f}..{it['hm'].max():.0f}", fontsize=8)
        axes[1, 0].imshow(it["los"], cmap="gray", vmin=0, vmax=1)
        axes[1, 0].plot([c], [r], marker="*", color="red", markersize=8, markeredgecolor="white")
        axes[1, 0].set_title("LOS (white = visible)", fontsize=8)
        rm = item_rmse(it)
        for j, band in enumerate(it["bands"][:2]):
            m = it["mask"][j]
            ma = lambda a: np.ma.masked_where(~m, a)           # noqa: E731
            cm = plt.get_cmap("magma").copy()
            cm.set_bad("0.6")
            ce = plt.get_cmap("RdBu_r").copy()
            ce.set_bad("0.6")
            if m.any():
                vmin, vmax = np.percentile(it["target"][j][m], [1, 99])
            else:
                vmin, vmax = 0.0, 1.0
            axes[j, 1].imshow(ma(it["target"][j]), cmap=cm, vmin=vmin, vmax=vmax)
            axes[j, 1].set_title(f"{band} MHz target (dB) {vmin:.0f}..{vmax:.0f}", fontsize=8)
            axes[j, 2].imshow(ma(it["pred"][j]), cmap=cm, vmin=vmin, vmax=vmax)
            axes[j, 2].set_title(f"{band} MHz prediction", fontsize=8)
            axes[j, 3].imshow(ma(it["pred"][j] - it["target"][j]), cmap=ce, vmin=-ERR_RANGE_DB, vmax=ERR_RANGE_DB)
            axes[j, 3].set_title(f"error (pred-target) ±{ERR_RANGE_DB:.0f} dB, RMSE {rm[j]:.2f}", fontsize=8)
        for j in range(len(it["bands"]), 2):
            for k in (1, 2, 3):
                axes[j, k].axis("off")
        fig.suptitle(f"row {it['row']}  terrain {it['terrain_id']}  n_tx {it['n_tx']}  tx (r,c)=({r},{c})", fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        path = out_dir / panel_name(it)
        for dpi in DPI_STEPS:
            fig.savefig(path, dpi=dpi, format="png")
            if path.stat().st_size <= max_kb * 1024:
                break
        plt.close(fig)
        n_written += 1
    return n_written


def save_panels(predict: Callable, data, device: torch.device, bands: Sequence[str], n: int, out_dir,
                fparams: Optional[dict] = None, log: Callable = print) -> int:
    """挑樣本、預測、畫圖。任何失敗只記一行訊息並回傳 0（不影響訓練或評估）。"""
    if n <= 0:
        return 0
    try:
        pos = panel_positions(data.rows, n)
        items = collect_panel_data(predict, data, device, bands, pos, fparams)
        k = render_panels(items, Path(out_dir) / "panels")
        if k:
            log(f"[panels] 已存 {k} 張範例圖到 {Path(out_dir) / 'panels'}")
        return k
    except Exception as e:      # noqa: BLE001
        log(f"[panels] 失敗（不影響訓練結果）：{e!r}")
        return 0
