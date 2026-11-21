#!/bin/bash
# After training: FID curve over the EMA snapshots (1000 DDIM-100 samples each), the final model with full DDPM
# sampling and with DDIM-100 (as many images as real ones). Resumable; finished parts are skipped.
cd "$(dirname "$0")"
PY=${PYTHON:-python}
while ps -ww -eo args | grep -q "[t]rain.py --run base"; do sleep 60; done
$PY evaluate.py --run base --all --n 1000 --ddim 100
$PY evaluate.py --run base --ddim 100
$PY evaluate.py --run base
echo "== POST DONE"
