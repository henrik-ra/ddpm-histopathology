#!/bin/bash
# After training: FID curve over the EMA snapshots (1000 DDIM-100 samples each), the final model with DDIM-100
# (as many images as real ones) and with full 1000-step DDPM sampling (1000 images). Resumable.
cd "$(dirname "$0")"
PY=${PYTHON:-python}
while ps -ww -eo args | grep -q "[t]rain.py --run base"; do sleep 60; done
$PY evaluate.py --run base --all --n 1000 --ddim 100
$PY evaluate.py --run base --ddim 100
$PY evaluate.py --run base --n 1000
echo "== POST DONE"
