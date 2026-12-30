"""Smoke test on synthetic terrain with randomly initialised networks. Needs neither the dataset nor the trained weights.

Run: python tests/test_smoke.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))

from lp27 import engine as E  # noqa: E402
from lp27.config import load_config  # noqa: E402
from lp27.data.batch import Batch  # noqa: E402

RECIPES = {"415": "f2g_sep415w_txzreg_cross.yaml", "58": "f2g_sep58_txzreg_ds3r.yaml"}


def _batch(row=100, col=120):
    yy, xx = np.mgrid[0:256, 0:256]
    hm = 8 * np.sin(xx / 25) + 6 * np.cos(yy / 31) + np.random.default_rng(0).normal(0, 0.05, (256, 256))
    hm = torch.from_numpy((hm - hm.min()).astype(np.float32))[None, None]
    one = torch.ones(1, dtype=torch.int64)
    return Batch(hm=hm, tx_rc=torch.tensor([[row, col]]), pl=None, mask=None, hm_row=0 * one, n_tx=one, row=0 * one)


def test_both_recipes_give_finite_maps():
    for band, name in RECIPES.items():
        cfg = load_config(CODE / "configs" / "variants" / name)
        cfg.data.pathloss_range_db = [20.0, 230.0]
        cfg.feature_params.hm_range = [0.0, 60.0]
        torch.manual_seed(0)
        member = E.Member.random_init(cfg, "cpu", (256, 256))
        out = member.predict_native(_batch())
        assert out.shape == (1, 1, 256, 256) and bool(torch.isfinite(out).all()), band
        print(f"{band}: ok")


if __name__ == "__main__":
    test_both_recipes_give_finite_maps()
