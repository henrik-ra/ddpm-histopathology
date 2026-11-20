#!/bin/bash
# Resumable: rerun after an interruption; finished steps are kept (runs/<run>/ckpt.pt).
cd "$(dirname "$0")"
PY=${PYTHON:-python}
$PY train.py --run base "$@"
