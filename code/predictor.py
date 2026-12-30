"""predictor.py for run_submission.py (First Lunar Pathloss Radio Map Prediction Challenge, final submission).

    class Predictor:
        __init__(metadata, device, **options)   # loads every checkpoint (not timed)
        predict(sample, band)                    # one 256x256 pathloss map in dB (timed)

Method in one paragraph: one ensemble per band (415 MHz: independently trained U-Nets; 5.8 GHz: the same, with an extra
terrain-visibility feature set). Inputs are computed inside predict() from the height map and the transmitter pixel only
(distance, line of sight, clearance, ... see README.md). Output = mean over the band's ensemble members, averaged over the
8 D4 views (4 rotations x mirror) of the same map. The numerical path is the one of `python -m lp27.infer` (package `lp27`,
shipped next to this file); nothing here changes a number.

Nothing is kept between predict() calls except the loaded networks and the (terrain independent) ensemble structure. Every call recomputes all features from `sample`; there is no cache of any kind on the
terrain, the sample id or the transmitter position.

Transmitter height: the model's inputs use the rule  z_tx = floor(heightmap[min(row + 1, H - 1), col]) + 3.0  (this reproduces the
official tx_z_m for 100 % of the train and val samples). It is computed from the height map, as in training. `sample["tx_z_m"]` is
only compared with it: a mismatch prints a warning on stderr. It does not change the prediction and does not stop the run.

Options (all passed as strings with --opt key=value; an unknown key is an error):
    tta=d4b|d4|none   test-time augmentation. d4b (default) = the 8 D4 views of the same map stacked into one batch of 8 per member
                      (one forward pass per member). d4 = same 8 views, one forward pass each (same result up to float rounding,
                      slower on GPU). none = no augmentation.
    n415=<int>        use the first N members of 415 MHz (default: every 415_s*.pt in the weights folder)
    n58=<int>         use the first N members of 5.8 GHz (default: every 58_*_s*.pt in the weights folder)
    weights_dir=<dir> default: ../weights relative to this file; a relative value is taken relative to this file as well.
"""
from __future__ import annotations

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# lp27 lives next to this file in the submission package. Fallback for the development tree (<repo>/submission/official/code).
if os.path.isdir(os.path.join(HERE, "lp27")):
    _LIB = HERE
else:
    _LIB = os.path.abspath(os.path.join(HERE, "..", "..", "..", "src"))
if _LIB not in sys.path:
    sys.path.insert(0, _LIB)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from lp27 import engine as E  # noqa: E402
from lp27.data.batch import Batch  # noqa: E402

BANDS = ("415", "58")
OPTIONS = ("tta", "n415", "n58", "weights_dir")
TTAS = ("d4b", "d4", "none")
DB_LIMITS = (0.0, 300.0)       # run_submission.py stops the whole run for a map outside this range; clamping never touches real values (20-228 dB)
TX_Z_TOL = 1e-3                # metres
FALLBACK_DB = 130.0            # only for a non-finite network output (never seen on val); a NaN would stop the whole run


def _natural(name: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def _find_members(weights_dir: str, band: str, n):
    """Checkpoints of one band: files named `415_*.pt` / `58_*.pt` (415_s0.pt, 58_ds3r_s0.pt, ...), in natural order."""
    if not os.path.isdir(weights_dir):
        raise FileNotFoundError(f"weights folder not found: {weights_dir}")
    files = sorted((f for f in os.listdir(weights_dir) if f.endswith(".pt") and f.startswith(band + "_")), key=_natural)
    if not files:
        raise FileNotFoundError(f"no {band}_*.pt checkpoint in {weights_dir}")
    if n is not None:
        if not 1 <= n <= len(files):
            raise ValueError(f"n{band}={n}: the weights folder has {len(files)} checkpoints for band {band} ({', '.join(files)})")
        files = files[:n]
    return [os.path.join(weights_dir, f) for f in files]


def _int_option(options: dict, key: str):
    if key not in options:
        return None
    try:
        return int(options[key])
    except (TypeError, ValueError):
        raise ValueError(f"option {key}={options[key]!r}: expected an integer") from None


class Predictor:
    def __init__(self, metadata, device, **options):
        unknown = sorted(set(options) - set(OPTIONS))
        if unknown:
            raise ValueError(f"unknown option(s) {unknown}; valid options: {list(OPTIONS)}")
        self.tta = str(options.get("tta", "d4b"))
        if self.tta not in TTAS:
            raise ValueError(f"tta={self.tta!r}; expected one of {list(TTAS)}")
        wd = options.get("weights_dir", os.path.join("..", "weights"))
        self.weights_dir = os.path.normpath(wd if os.path.isabs(wd) else os.path.join(HERE, wd))
        n = {"415": _int_option(options, "n415"), "58": _int_option(options, "n58")}

        self.device = torch.device(device)
        grid = metadata.get("grid") or [256, 256]
        self.native_hw = (int(grid[0]), int(grid[1]))

        # one engine.Predictor per band: predict() computes only the features and runs only the members of the requested band
        self.members, self.engines = {}, {}
        for band in BANDS:
            paths = _find_members(self.weights_dir, band, n[band])
            members = [E.Member(p, self.device, self.native_hw) for p in paths]
            for p, m in zip(paths, members):
                if tuple(m.bands) != (band,):
                    raise ValueError(f"{p} was trained for bands {m.bands}, expected only ({band},)")
                if m.factor != 1:
                    raise ValueError(f"{p}: resolution factor {m.factor}; only native resolution is supported")
            self.members[band] = [os.path.basename(p) for p in paths]
            eng = E.Predictor.from_members(members, self.device)
            eng.share_features = True
            self.engines[band] = eng
        fp = self.engines["415"].members[0].ctx.fparams
        self.tx_z_const = float(fp.get("tx_z_const", 3.0))   # the +3.0 m of the rule above (checkpoint config)
        print(f"[predictor] weights {self.weights_dir}; tta={self.tta}; members "
              + "; ".join(f"{b}: {len(v)} ({', '.join(v)})" for b, v in self.members.items()), file=sys.stderr, flush=True)

    # ------------------------------------------------------------------ helpers
    def _check_tx_z(self, hm: np.ndarray, row: int, col: int, tx_z_m) -> None:
        if tx_z_m is None:
            return
        rule = float(np.floor(hm[min(row + 1, hm.shape[0] - 1), col])) + self.tx_z_const
        if abs(rule - float(tx_z_m)) > TX_Z_TOL:
            print(f"[predictor] WARNING: tx_z_m={float(tx_z_m):.3f} differs from the height-map rule {rule:.3f} "
                  f"(row {row}, col {col}); the model keeps using the rule.", file=sys.stderr, flush=True)

    def _run(self, eng, batch: Batch):
        if self.tta == "d4b":
            return eng.tta_d4_batched(batch, native=True, rotate=True)[0]
        if self.tta == "d4":
            return eng.tta_d4(batch, native=True, rotate=True)[0]
        return eng.predict_native(batch)[0]

    # ------------------------------------------------------------------ predict
    @torch.no_grad()
    def predict(self, sample, band):
        band = str(band)
        if band not in self.engines:
            raise ValueError(f"band must be one of {list(BANDS)}, got {band!r}")
        hm = np.ascontiguousarray(sample["heightmap"], dtype=np.float32)
        if hm.shape != self.native_hw:
            raise ValueError(f"heightmap has shape {hm.shape}, expected {self.native_hw}")
        row, col = int(sample["tx_row"]), int(sample["tx_col"])
        self._check_tx_z(hm, row, col, sample.get("tx_z_m"))

        H, W = hm.shape
        batch = Batch(hm=torch.from_numpy(hm).reshape(1, 1, H, W), tx_rc=torch.tensor([[row, col]], dtype=torch.int64),
                      pl=None, mask=None, hm_row=torch.zeros(1, dtype=torch.int64), n_tx=torch.ones(1, dtype=torch.int64),
                      row=torch.zeros(1, dtype=torch.int64)).to(self.device)
        pred = self._run(self.engines[band], batch)          # (1, 1, H, W) dB, only this band's channel
        pred = pred[0, 0].float()
        if not bool(torch.isfinite(pred).all()):
            print(f"[predictor] WARNING: non-finite output (row {row}, col {col}, band {band}); those pixels are set to {FALLBACK_DB} dB",
                  file=sys.stderr, flush=True)
            pred = torch.where(torch.isfinite(pred), pred, torch.full_like(pred, FALLBACK_DB))
        return torch.clamp(pred, *DB_LIMITS)
