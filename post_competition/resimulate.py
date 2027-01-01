"""Recompute validation maps with Sionna RT 1.1.0 and compare them with the official labels. POST-COMPETITION research.

Running a ray tracer was forbidden during the competition (rule 2.6.d). Nothing here was used for the entry.

    python post_competition/resimulate.py --data-root <data dir> --out <work dir> [--set test|dev] [--reps 16]

Needs an NVIDIA GPU. The simulation settings are the ones published in the dataset's metadata.json. The mesh (Delatin, 1 cm), the
coordinate origin (map centre) and the averaging (mean of dB over seeds) are our reconstruction, chosen on the 4 "dev" samples. Finished simulations in <work dir> are reused: take a new folder when changing --reps or --rays.
"""
import argparse
import csv
import json
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay

from meshgeo import dmesh

# row numbers in val_index.csv; "test" was drawn with a fixed seed before the first run, one sample per terrain
IDS = {"dev": [221, 1627, 1420, 2034],
       "test": [1232, 2016, 1726, 1520, 1312, 379, 724, 1069, 1205, 1407, 1476, 623, 1857, 1366, 1683, 1340, 504, 912, 629, 1864]}
OFF = np.array([-128., -128., 0.])
BANDS = {"415": (415e6, 0.0003562), "58": (5.775e9, 0.009324)}      # frequency, conductivity


def write_ply(fn, P, T):
    f = np.empty(len(T), dtype=[("n", "u1"), ("v", "<i4", 3)])
    f["n"], f["v"] = 3, T
    with open(fn, "wb") as h:
        h.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\nproperty float z\n"
                 f"element face {len(T)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
        h.write(P.astype("<f4").tobytes())
        h.write(f.tobytes())


def simulate(P, T, tx, band, ply, reps, n_rays):
    """Path gain per receiving triangle, shape (reps, triangles)."""
    import mitsuba as mi
    mi.set_variant("cuda_ad_mono_polarized")
    from sionna.rt import PlanarArray, RadioMapSolver, RadioMaterial, SceneObject, Transmitter, load_scene, transform_mesh
    freq, sigma = BANDS[band]
    write_ply(ply, P + OFF, T)
    sc = load_scene()
    sc.frequency = freq
    mat = RadioMaterial("regolith", thickness=10.0, relative_permittivity=3.411, conductivity=sigma, scattering_coefficient=0.632,
                        xpd_coefficient=0.1, scattering_pattern="lambertian")
    sc.edit(add=SceneObject(fname=str(ply), name="terrain", radio_material=mat))
    sc.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    sc.add(Transmitter("tx", position=[float(v) for v in tx + OFF]))
    rx = sc.objects["terrain"].clone(as_mesh=True)
    transform_mesh(rx, translation=[0, 0, 1.0])
    out = []
    for seed in range(reps):
        rm = RadioMapSolver()(sc, measurement_surface=rx, samples_per_tx=n_rays, max_depth=100, los=True, specular_reflection=True,
                              diffuse_reflection=True, refraction=True, seed=seed)
        out.append(rm.path_gain.numpy().ravel())
    cc = np.stack([np.array(x) for x in rm.cell_centers]).T      # the solver must keep our triangle order
    assert np.abs(cc[:, :2] - (P + OFF)[T].mean(1)[:, :2]).max() < 1e-2
    return np.stack(out).astype("f4")


def to_maps(P, T, gain):
    """Pathloss in dB on the 256 x 256 grid, one map per seed."""
    C = P[T].mean(1)[:, :2]
    D = Delaunay(C)
    X, Y = np.meshgrid(*[np.linspace(C[:, k].min(), C[:, k].max(), 256) for k in (0, 1)])
    g = gain.astype("f8")
    db = -10 * np.log10(np.where(g > 0, g, np.nan))
    return np.stack([LinearNDInterpolator(D, v)(X, Y)[::-1] for v in db])


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data-root", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--set", choices=list(IDS), default="test")
    a.add_argument("--reps", type=int, default=16)
    a.add_argument("--rays", type=int, default=4_000_000_000)
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    idx = list(csv.DictReader(open(a.data_root / "val_index.csv")))
    txh = list(csv.DictReader(open(a.data_root / "val_tx_heights.csv")))
    hms = np.load(a.data_root / "val_hm.npy", mmap_mode="r")
    warnings.filterwarnings("ignore", message="Mean of empty slice")
    rms = lambda e: float(np.sqrt(np.mean(np.square(e))))
    for band in BANDS:
        pl = np.load(a.data_root / f"val_pl{band}.npy", mmap_mode="r")
        mk = np.load(a.data_root / f"val_mask{band}.npy", mmap_mode="r")
        err, half, n_valid = [], [], 0
        for i in IDS[a.set]:
            assert txh[i]["sample_id"] == idx[i]["sample_id"]
            P, T = dmesh(hms[int(idx[i]["hm_row"])])
            tx = np.array([float(idx[i]["tx_col"]), 255. - int(idx[i]["tx_row"]), float(txh[i]["tx_z_m"])])
            fn = a.out / f"{i}_{band}.npy"
            if not fn.exists():
                t = time.time()
                np.save(fn, simulate(P, T, tx, band, a.out / "mesh.ply", a.reps, a.rays))
                print(f"sample {i} band {band}: {time.time() - t:.0f} s", flush=True)
            M = to_maps(P, T, np.load(fn))
            y = np.array(pl[i], "f4")
            m = np.unpackbits(mk[i]).reshape(256, 256).astype(bool)
            e = np.nanmean(M, 0) - y
            n_valid += m.sum()
            err.append(e[m & np.isfinite(e)])
            h = len(M) // 2
            if h:
                d = np.nanmean(M[:h], 0) - np.nanmean(M[h:], 0)
                half.append(d[m & np.isfinite(d)])
        e = np.concatenate(err)
        s = np.sort(e ** 2)[::-1]
        k = len(s) // 20
        print(f"{band}: RMSE {rms(e):.3f} dB, median |error| {np.median(abs(e)):.3f}, coverage {len(e) / n_valid:.3f}, "
              f"worst 5% of pixels hold {100 * s[:k].sum() / s.sum():.0f}% of the squared error, the rest {np.sqrt(s[k:].mean()):.3f} dB"
              + (f", half of the seeds vs the other half {rms(np.concatenate(half)):.3f} dB" if half else ""), flush=True)


if __name__ == "__main__":
    main()
