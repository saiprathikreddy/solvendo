#!/bin/sh
set -eu

if [ "$#" -ne 3 ]; then
    echo "Usage: $0 register_a.csv register_b.csv matches.csv" >&2
    exit 2
fi

ROOT=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
if [ -n "${PYTHON:-}" ]; then
    runner=$PYTHON
elif [ -x "$ROOT/.venv/bin/python" ]; then
    runner=$ROOT/.venv/bin/python
else
    runner=python3
fi

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
exec "$runner" "$ROOT/match.py" "$@"
