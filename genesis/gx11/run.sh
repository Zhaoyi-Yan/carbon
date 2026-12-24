#!/bin/sh
set -eu
cd "$(dirname "$0")"
: "${R:?set R to the frozen X10 local directory}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
P="${P:-python3}"
if [ -e evidence/screen-results.json ]; then
    echo "Use series11.py --verify to replay the archived experiment."
    exit 1
fi
"$P" plan11.py
"$P" collect11.py
"$P" series11.py
