#!/usr/bin/env bash
# Run every baseline on the Village scene, each in its own conda environment,
# then evaluate all outputs in the evaluation environment.
#
#   bash experiments/village/run_all.sh [method ...]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

METHODS=("${@:-bm3d ppb sarbm3d fans gnlm gbf sar2sar merlin speckle2void tbog tbog_sar tbog_fallback tbog_sar_fallback}")
for method in ${METHODS[@]}; do
  echo "=== $method"
  env="despeckling_${method%%_*}"   # tbog variants run in despeckling_tbog
  conda run --no-capture-output -n "$env" \
    python "$ROOT/experiments/village/run_method.py" "$method" 2>&1 | grep -E "RESULT|Error|error" || true
done

conda run --no-capture-output -n despeckling_eval python "$ROOT/experiments/village/evaluate.py"
