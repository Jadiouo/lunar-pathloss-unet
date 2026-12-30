#!/usr/bin/env bash
# Retrain every ensemble member of the submission from the original challenge data (train + val), one run per member.
# Paths are relative to this file; nothing outside the package is read except --data-root.
#
#   code/train.sh --data-root <challenge data dir> [--out-dir <dir>] [--device cuda:0] [--only 415|58]
#                 [--members "415:0:70 415:1:70 ..."] [--no-cache-warm] [--dry-run]
#                 [--splits <file>] [--set key=value]...
#
# <challenge data dir> is the folder with metadata.json, train_index.csv, train_hm.npy, train_pl415.npy, train_mask415.npy, ...,
# and val_*.npy (the Kaggle layout). It is read only. TX heights are not needed: the model derives z_tx from the height map.
#
# --members: space separated "<band>:<seed>:<epochs>" (band 415 or 58). Default = the submitted weights:
#     415 MHz : seeds 0, 1, 2 (FINAL6), 3, 4 (FINAL8), 70 epochs   config configs/variants/f2g_sep415w_txzreg_cross.yaml
#     5.8 GHz : seeds 0, 1, 2, 40 epochs (FINAL5), seeds 3, 4, 70 epochs (FINAL7)
#               config configs/variants/f2g_sep58_txzreg_ds3r.yaml with model.widths=[48,96,192,384,768]
#   All runs: data.train_subset=train_plus_val (train + val, 28,050 samples), no held-out evaluation, native 256x256.
#   Optimiser and schedule come from the configs: AdamW (lr 1e-3, weight decay 1e-4), one-cycle, batch 16, mixed precision, D4
#   augmentation, no EMA. No time limit. A run writes <out-dir>/runs/<name>/ckpt_final.pt only when all of its epochs are done; the script then
#   copies it to <out-dir>/weights/<name>.pt (415_s0.pt, 58_ds3r_s3.pt, ...), the file names predictor.py looks for.
#   Different seeds are independent runs; their order does not matter. Training is deterministic only up to GPU nondeterminism,
#   so retrained weights give close, not bit-identical, predictions.
#
# Feature cache (5.8 GHz): the covis_ds3r features are expensive ray computations; training builds an on-disk cache of them
# (LP27_CACHE_DIR, default <out-dir>/featcache). Free disk needed: 5.8 GHz alone about 74 GiB, 415 MHz alone about 70 GiB, both bands
# about 101 GiB (some files are shared), plus 5 GiB of headroom. With less space training still runs, but it recomputes the features in
# every step and is roughly 19x slower (the log then has no line with the cache size). With the default chunk size, building that cache for the first time needs about 11 GB of GPU memory.
# On a card with less memory it runs out of memory, so before the first 5.8 GHz run this script runs ONE throw-away 1-epoch run with
# feature_params.chunk=2048 (smaller chunks, identical numbers: the chunk size is not part of the cache signature and is not
# changed in the real runs) which only builds the cache; the real runs then read the cache with the default chunk (so the checkpoints
# keep the default chunk and inference speed is unaffected). On a large card (24 GB or more) it is not needed: --no-cache-warm.
# --splits <file>: split file to use instead of code/data/splits_v1.json (it is checked against the data by lp27.train: sample and terrain
#   counts must match train_index.csv). --set key=value (repeatable): extra config overrides appended to EVERY run (including the cache
#   warm-up), e.g. batch_size=2 for a smoke test on a small machine. Neither is needed for the full retraining.
# Time: about 4.5 h per 415 MHz run (70 epochs) and about 2.7 h per 5.8 GHz run (40 epochs) and 4.8 h per 5.8 GHz
# run with 70 epochs, on a 12 GB virtual slice of a Quadro RTX 8000; the 5.8 GHz cache build (about 2.2 h) comes on top, once.
set -euo pipefail
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT=""; OUT_DIR="$PWD/lp27_retrain"; DEVICE=cuda:0; ONLY=""; DRY=0; WARM=1; EXTRA=(); SPLITS_ARG=""
MEMBERS="415:0:70 415:1:70 415:2:70 415:3:70 415:4:70 58:0:40 58:1:40 58:2:40 58:3:70 58:4:70"
while [ $# -gt 0 ]; do
  case "$1" in
    --data-root) DATA_ROOT="$2"; shift 2;;
    --out-dir) OUT_DIR="$2"; shift 2;;
    --device) DEVICE="$2"; shift 2;;
    --only) ONLY="$2"; shift 2;;
    --members) MEMBERS="$2"; shift 2;;
    --splits) SPLITS_ARG="$2"; shift 2;;
    --set) EXTRA+=(--set "$2"); shift 2;;
    --no-cache-warm) WARM=0; shift;;
    --dry-run) DRY=1; shift;;
    -h|--help) sed -n '2,34p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0;;
    *) echo "unknown argument: $1" >&2; exit 2;;
  esac
done
[ -n "$DATA_ROOT" ] || { echo "--data-root is required" >&2; exit 2; }
[ "$DRY" = 1 ] || [ -f "$DATA_ROOT/metadata.json" ] || { echo "$DATA_ROOT/metadata.json not found" >&2; exit 2; }
SPLITS="${SPLITS_ARG:-$CODE/data/splits_v1.json}"
[ -f "$SPLITS" ] || { echo "splits file not found: $SPLITS" >&2; exit 2; }
case "$ONLY" in ""|415|58) ;; *) echo "--only must be 415 or 58" >&2; exit 2;; esac
PY="${PYTHON:-python3}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$CODE${PYTHONPATH:+:$PYTHONPATH}"
export LP27_CACHE_DIR="${LP27_CACHE_DIR:-$OUT_DIR/featcache}"
CFG415="$CODE/configs/variants/f2g_sep415w_txzreg_cross.yaml"
CFG58="$CODE/configs/variants/f2g_sep58_txzreg_ds3r.yaml"
WIDE='model.widths=[48,96,192,384,768]'
FINAL=(--set data.train_subset=train_plus_val --set 'data.eval_subsets=[]' --set data.resolution=256 --set data.preload=mmap)
mkdir -p "$OUT_DIR/runs" "$OUT_DIR/weights"

run_train() {  # <run_id> <config> <seed> <epochs> [extra train args...]
  local rid=$1 cfg=$2 seed=$3 epochs=$4; shift 4
  local cmd=("$PY" -m lp27.train --config "$cfg" "${FINAL[@]}" --set "epochs=$epochs" --set "seed=$seed" "$@" ${EXTRA[@]+"${EXTRA[@]}"}
             --run-id "$rid" --out "$OUT_DIR/runs/$rid" --data-root "$DATA_ROOT" --splits "$SPLITS" --device "$DEVICE")
  if [ "$DRY" = 1 ]; then printf '%q ' "${cmd[@]}"; echo; return 0; fi
  echo "[train] $rid start $(date -Is)"
  "${cmd[@]}" 2>&1 | tee "$OUT_DIR/runs/$rid.log"
  [ -f "$OUT_DIR/runs/$rid/ckpt_final.pt" ] || { echo "[train] FAIL: $OUT_DIR/runs/$rid/ckpt_final.pt missing (the run did not finish)" >&2; exit 1; }
}

cache_warm() {  # throw-away 1-epoch run with a small feature chunk; it only builds the on-disk feature cache
  local rid=_cachebuild-ds3r
  local cmd=("$PY" -m lp27.train --config "$CFG58" "${FINAL[@]}" --set epochs=40 --set seed=0 --set "$WIDE" --set feature_params.chunk=2048 ${EXTRA[@]+"${EXTRA[@]}"}
             --stop-after-epochs 1 --run-id "$rid" --out "$OUT_DIR/runs/$rid" --data-root "$DATA_ROOT" --splits "$SPLITS" --device "$DEVICE")
  if [ "$DRY" = 1 ]; then printf '%q ' "${cmd[@]}"; echo; return 0; fi
  echo "[train] $rid (cache build, 1 epoch, chunk=2048, result discarded) start $(date -Is)"
  "${cmd[@]}" 2>&1 | tee "$OUT_DIR/runs/$rid.log"
  rm -rf "${OUT_DIR:?}/runs/$rid"
}

want_58=0
for m in $MEMBERS; do [ "${m%%:*}" = 58 ] && [ "$ONLY" != 415 ] && want_58=1; done
[ "$want_58" = 0 ] || [ "$WARM" = 0 ] || cache_warm

for m in $MEMBERS; do
  IFS=: read -r band seed epochs <<<"$m"
  [ -n "${epochs:-}" ] || { echo "bad member '$m' (expected <band>:<seed>:<epochs>)" >&2; exit 2; }
  [ -z "$ONLY" ] || [ "$ONLY" = "$band" ] || continue
  case "$band" in
    415) name="415_s$seed"; run_train "$name" "$CFG415" "$seed" "$epochs";;
    58)  name="58_ds3r_s$seed"; run_train "$name" "$CFG58" "$seed" "$epochs" --set "$WIDE";;
    *) echo "bad band in '$m'" >&2; exit 2;;
  esac
  [ "$DRY" = 1 ] || { cp "$OUT_DIR/runs/$name/ckpt_final.pt" "$OUT_DIR/weights/$name.pt"; echo "[train] $name done -> $OUT_DIR/weights/$name.pt"; }
done
echo "[train] all done. Weights: $OUT_DIR/weights (copy them into ../weights to use them with predictor.py)."
