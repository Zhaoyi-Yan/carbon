#!/bin/sh
set -eu
cd "$(dirname "$0")"
: "${R:?Set R to an absolute local directory with the frozen ppo373.py}"
if [ -f evidence/fit.json ] || [ -f evidence/actor.npz ]; then
  echo "Use verify.py to replay the frozen experiment, or start in a fresh copy with an empty evidence directory." >&2
  exit 1
fi
mkdir -p evidence
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
P="${P:-python3}"
"$P" core.py
"$P" rollout.py
"$P" train.py
"$P" build.py --check
"$P" arena10.py
"$P" audit.py
