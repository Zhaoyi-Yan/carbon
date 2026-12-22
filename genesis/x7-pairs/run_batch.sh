#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")"
: "${PYTHON:=python3}" "${K:?}" "${WORK:?}" "${SPARSE:?}" "${CHECK:?}"
mkdir -p "$WORK" evidence
"$PYTHON" plan.py
if [ ! -e "$WORK/train.npz" ] || [ ! -e "$WORK/validation.npz" ]; then
    "$PYTHON" behavior.py "$K" "$WORK" "$SPARSE" "$CHECK"
fi
"$PYTHON" adapt.py "$WORK"
"$PYTHON" simulate.py "$K" "$SPARSE" "$CHECK"
"$PYTHON" paired.py
"$PYTHON" diagnostics.py
"$PYTHON" view.py
