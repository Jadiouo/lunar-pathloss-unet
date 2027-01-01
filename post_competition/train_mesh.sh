#!/usr/bin/env bash
# POST-COMPETITION research, not part of the entry. Trains one 415 MHz network with the mesh features and scores it on the validation set.
#
#   bash post_competition/train_mesh.sh <data dir> <work dir> [mesh2_sep415|mesh1_sep415] [extra lp27.train args...]
#
# Works on a patched copy of code/ inside <work dir>; the submitted code is not touched. Trains on the scr_train subset (21,852
# samples; validation terrains excluded), 70 epochs, seed 0. Needs a C compiler and post_competition/requirements.txt.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ $# -ge 2 ] || { sed -n '4p' "${BASH_SOURCE[0]}"; exit 2; }
DATA="$(realpath "$1")"; mkdir -p "$2"; WORK="$(realpath "$2")"; NAME="${3:-mesh2_sep415}"; shift $(( $# > 3 ? 3 : $# ))
PY="${PYTHON:-python3}"
if [ ! -d "$WORK/code" ]; then
  rm -rf "$WORK/code.tmp"
  cp -r "$HERE/../code" "$WORK/code.tmp"
  (cd "$WORK/code.tmp" && patch -s -p2 < "$HERE/lp27_mesh.patch")
  cp "$HERE"/{meshgeo.py,meshleak.py,leakstep.c} "$WORK/code.tmp/lp27/"
  cp "$HERE"/configs/*.yaml "$WORK/code.tmp/configs/variants/"
  "${CC:-cc}" -O2 -ffp-contract=off -shared -fPIC "$WORK/code.tmp/lp27/leakstep.c" -o "$WORK/code.tmp/lp27/leakstep.so" -lm
  mv "$WORK/code.tmp" "$WORK/code"
fi
cd "$WORK"
export PYTHONPATH="$WORK/code${PYTHONPATH:+:$PYTHONPATH}" LP27_CACHE_DIR="${LP27_CACHE_DIR:-$WORK/featcache}" PYTHONUNBUFFERED=1
SPLITS="$WORK/code/data/splits_v1.json"
"$PY" -m lp27.train --config "code/configs/variants/$NAME.yaml" --set data.train_subset=scr_train --set data.resolution=256 \
  --set data.cache_quant=uint8_sel --set epochs=70 --set seed=0 --run-id "$NAME" --out "runs/$NAME" --data-root "$DATA" --splits "$SPLITS" "$@"
"$PY" -m lp27.evaluate --ckpt "runs/$NAME/ckpt_best.pt" --split official_val --data-root "$DATA" --splits "$SPLITS" --out "runs/$NAME/eval_official_val"
