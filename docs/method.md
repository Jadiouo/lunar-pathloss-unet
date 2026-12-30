# Method details

This is the README sent with the final submission, lightly edited for this repository.

## Method

Two models, one per band. Each is an average of independently trained U-Nets (Ronneberger et al., 2015; our own implementation; 11.0 M parameters each, widths 48-96-192-384-768, batch
norm, ReLU, bilinear upsampling) that predict the 256x256 pathloss map from hand-built geometric channels. The channels are computed in
`predict()` from the height map and the transmitter pixel only (no ray tracer, no simulator, no material or frequency-dependent
formula, no external data, no pretrained weights): normalised relative height, a Gaussian blob at the transmitter, log 3-D distance, line of sight, minimum
clearance and horizon margin along the straight transmitter-receiver line, number of terrain crossings, a few more line-profile summaries,
five effective-height channels (h1, h2 = TX and RX height above a straight line fitted to the terrain profile between them, atan((h1+h2)/D),
log10(2 h1 h2 / D), and the RMS of the fit residual; geometry only, no reflection coefficient),
local incidence angle, and (415 MHz only) the grazing angle at each terrain crossing and a signed receiver-facet angle. The 5.8 GHz model has one more channel
group (`covis_ds3r`, 18 channels): for three rings of ground points around the receiver (48-96, 96-192, 192-384 px), the fraction
of the ring that is visible from both the transmitter and the receiver (plain line-of-sight tests), split by the point's distance to
the transmitter (3 bins) and by a fixed-threshold orientation test of the local slope (2 bins). The orientation test compares the
slope normal with the direction halfway between the transmitter and receiver directions (a specular-type test). The visibility channels are thresholds,
counts or area fractions with fixed bin edges. A small per-pixel head (three 1x1 convolutions on a few of the channels) gives a coarse estimate that the U-Net output corrects (residual).

Members: 415 MHz = 5 U-Nets (seeds 0-4, 70 epochs); 5.8 GHz = 5 U-Nets (seeds 0-2, 40 epochs; seeds 3-4, 70 epochs). Final map = mean of
a band's members, averaged over the 8 D4 views (4 rotations x mirror) of the same input (`tta=d4b`: the 8 views are one batch of 8 per
member; nothing is batched across maps). Expensive channels are computed once per map in the original orientation and rotated to the
other 7 views, as in training. Everything is recomputed on every `predict()` call; there is no cache and no state kept between calls
(only the loaded networks and constant lookup tables that do not depend on the terrain).

Transmitter height: the model derives z_tx from the height map, `floor(heightmap[min(row+1, H-1), col]) + 3`, which equals the official
`tx_z_m` for all train, val and test samples (the height map is the same frame). `predict()` compares it with `sample["tx_z_m"]` and prints a
warning to stderr if they ever differ (it still uses the rule). The line-profile and visibility channels use this z_tx together with a
fixed sub-pixel registration between pixel indices and positions; the 3-D distance and incidence channels use heightmap[tx] + 2.6 m.

Options (`--opt key=value`, all optional): `tta=d4b|d4|none` (default `d4b`; `d4` = same 8 views, one forward each), `n415=<int>`,
`n58=<int>` (use the first N members; default all in `weights/`), `weights_dir=<dir>` (default `../weights` relative to `predictor.py`).

## Input channels

| Channels | Number | Band | Meaning |
| --- | --- | --- | --- |
| `hm_rel` | 1 | both | normalised relative height |
| `tx_gauss` | 1 | both | Gaussian blob at the transmitter |
| `logdist3d` | 1 | both | log 3-D distance |
| `los` | 1 | both | line of sight |
| `clearance`, `clearance_fine` | 2 | both | minimum clearance of the straight ray over the terrain, at two scalings |
| `horizon_margin` | 1 | both | clearance as an angle |
| `incidence_cos` | 1 | both | local incidence angle |
| `obst_count_raw` | 1 | both | number of times the ray enters terrain |
| `profile_gap` | 3 | both | three statistics of the gap between ray and terrain |
| `eff_height` | 5 | both | `h1`, `h2` (end heights above a line fitted to the terrain profile), `atan((h1+h2)/D)`, `log10(2 h1 h2 / D)`, fit residual |
| `cross_angle` | 6 | 415 MHz | grazing angles of the first six terrain crossings |
| `rx_facet` | 2 | 415 MHz | signed orientation of the receiving surface relative to the ray, at two scalings |
| `covis_ds3r` | 18 | 5.8 GHz | share of surrounding ground seen by both ends: 3 rings x 3 distance bins x 2 orientation bins |

That is 25 channels at 415 MHz and 35 at 5.8 GHz.

## Training recipe

- Data: train + val of the challenge release (28,050 samples, no extra data, no pretrained weights). No held-out set in the final runs;
  the recipe was chosen beforehand on terrain-disjoint splits (terrains in validation never appear in training).
- AdamW (lr 1e-3, weight decay 1e-4), one-cycle schedule, batch 16, mixed precision, D4 augmentation, masked MSE on valid pixels
  plus the same loss on the per-pixel head's coarse estimate (weight 0.5), no EMA.
  415 MHz: 70 epochs; 5.8 GHz: 40 epochs (seeds 0-2) and 70 epochs (seeds 3-4). Different seeds differ only in initialisation and data order.
- Hardware and time: one 12 GB virtual slice (GRID RTX8000-12Q) of a Quadro RTX 8000. About 4.5 h per 415 MHz run, 2.7 h per 5.8 GHz 40-epoch
  run and 4.8 h per 5.8 GHz 70-epoch run; about 45 h for the 10 runs, including building the 5.8 GHz channel cache once (about 2.2 h);
  one 5.8 GHz 40-epoch run took 5.1 h because the GPU was shared.
- Disk: the channel caches need about 101 GiB for both bands (5.8 GHz alone 74 GiB, 415 MHz alone 70 GiB) plus 5 GiB of headroom. With less
  space training still runs but recomputes the channels in every step, which is roughly 19x slower.
- Reproduce (all 10 runs, from the original data; `<data dir>` is the Kaggle layout folder):

```bash
bash code/train.sh --data-root <data dir> --out-dir <work dir>      # writes <work dir>/weights/415_s0.pt, 58_ds3r_s0.pt, ...
```

  `--only 415|58` and `--members "58:3:70 ..."` select runs; `--dry-run` prints the commands. Retrained weights give close, not
  bit-identical, predictions (GPU nondeterminism).

## Environment

Python 3.13 (3.12 or newer is needed by the pinned numpy), CUDA 13.0 (torch 2.11.0+cu130; if the driver cannot run CUDA 13.0, install
torch 2.11.0 from a CUDA 12.x wheel index), `pip install -r code/requirements.txt` (torch 2.11.0, numpy 2.5.5, PyYAML 6.0.4). Linux, NVIDIA GPU for the reported runtime
(it also runs on CPU, slowly). `tta=d4b` needs about 8x the activation memory of one view (one map at a time); use `tta=d4`
if memory is ever a problem. No network access is needed.

## Inference

```bash
python run_submission.py --split test --data-root <data dir> \
    --predictor code/predictor.py --out outputs/test
```

`lp27/` (our package) sits next to `predictor.py`; weights are read from `weights/`. Nothing else is read, and no environment variable is needed.

- Hardware used for the reported runtime and `seconds_per_map`: GRID RTX8000-12Q (12 GB virtual slice of a Quadro RTX 8000); 0.233 s mean, 0.248 s median,
  0.337 s max per map over the 4,650 timed val maps. We had no L40 to test on.

## Validation result

Masked RMSE per band on val, from `run_submission.py --split val`. The submitted weights were trained on **train + val**, so these
numbers are not held-out numbers. The last column is a held-out reference: the same recipes trained on 85% of the
train split (21,852 of 25,720 samples; the other train terrains were our own model-selection set) and no val terrain, with 2 members for 415 MHz (seeds 0-1, 70 epochs) and 4 for 5.8 GHz (2 x 40 epochs + 2 x 70 epochs), same D4 averaging. That column was
computed with our own evaluation script (same pooled masked RMSE), not with `run_submission.py`.

| band | rmse_db_masked (submitted weights, train + val) | held-out reference (85% of train) |
| ------- | -------------- | -------------- |
| 415 MHz | 2.162 | 2.201 |
| 5.8 GHz | 2.506 | 2.536 |
