#!/usr/bin/env bash
# Run every method on a scene, each in its own conda environment, then evaluate.
#
#   bash experiments/run_all.sh [village|village_s1] [method ...]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORM_NAME="${JAX_PLATFORM_NAME:-gpu}"

SCENE="${1:-village}"
shift || true
case "$SCENE" in
  village)    DEFAULT="bm3d ppb sarbm3d fans gnlm gbf sar2sar merlin speckle2void tbog tbog_sar tbog_fallback tbog_sar_fallback tbog_nomubf_sar tbog_pw tbog_pw_sar_only aef aef_sar" ;;
  village_s1) DEFAULT="bm3d ppb sarbm3d fans gnlm gbf tbog tbog_sar tbog_fallback tbog_sar_fallback tbog_nomubf_sar tbog_tuned tbog_pw tbog_pw_sar_only aef aef_sar" ;;
  *) echo "unknown scene $SCENE"; exit 1 ;;
esac
METHODS="${*:-$DEFAULT}"

for method in $METHODS; do
  echo "=== $SCENE / $method"
  base="${method%%_*}"
  case "$base" in tbog|aef) env=despeckling_tbog ;; *) env="despeckling_${base}" ;; esac
  conda run --no-capture-output -n "$env" \
    python "$ROOT/experiments/run_method.py" "$method" --scene "$SCENE" 2>&1 | grep -E "RESULT|Error|error" || true
done

conda run --no-capture-output -n despeckling_eval python "$ROOT/experiments/evaluate.py" --scene "$SCENE"
