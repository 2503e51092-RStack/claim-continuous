#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="full"
WORK_DIR=""

for arg in "$@"; do
  case "$arg" in
    --fast) MODE="fast" ;;
    --full) MODE="full" ;;
    *) WORK_DIR="$arg" ;;
  esac
done

WORK_DIR="${WORK_DIR:-$(mktemp -d)}"
mkdir -p "$WORK_DIR"

if [[ "$MODE" == "fast" ]]; then
  REPS=200
  N_BOOT=200
  CHECK_EXPECTED=0
else
  REPS=5000
  N_BOOT=1000
  CHECK_EXPECTED=1
fi

python "$ROOT_DIR/repro/table1_are.py" --out "$WORK_DIR/table1_are.csv"
python "$ROOT_DIR/repro/table2_gating_power.py" --out "$WORK_DIR/table2_gating_power.csv" --reps "$REPS" --n-boot "$N_BOOT"
python "$ROOT_DIR/repro/table3_dispositions.py" --out "$WORK_DIR/table3_dispositions.csv" --meta "$WORK_DIR/metadata.json" --reps "$REPS"

if [[ "$CHECK_EXPECTED" == "1" ]]; then
  python - "$ROOT_DIR/repro/expected" "$WORK_DIR" <<'PY'
import pathlib, sys
import numpy as np
import pandas as pd

exp_dir = pathlib.Path(sys.argv[1])
got_dir = pathlib.Path(sys.argv[2])
tol = 1e-6

for name in ("table1_are.csv", "table2_gating_power.csv", "table3_dispositions.csv"):
    e = pd.read_csv(exp_dir / name)
    g = pd.read_csv(got_dir / name)
    assert list(e.columns) == list(g.columns), f"{name}: column mismatch {e.columns} vs {g.columns}"
    assert len(e) == len(g), f"{name}: row count mismatch {len(e)} vs {len(g)}"
    for col in e.columns:
        if pd.api.types.is_numeric_dtype(e[col]):
            diff = float(np.max(np.abs(e[col].to_numpy(float) - g[col].to_numpy(float))))
            assert diff <= tol, f"{name}.{col}: max diff {diff} > {tol}"
        else:
            assert (e[col].astype(str) == g[col].astype(str)).all(), f"{name}.{col}: string mismatch"
    print(f"[OK] {name} matches expected within {tol}")
PY
else
  echo "[OK] --fast smoke run finished (reps=$REPS, n_boot=$N_BOOT) in $WORK_DIR"
fi
