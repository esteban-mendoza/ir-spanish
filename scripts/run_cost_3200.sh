#!/usr/bin/env bash
# Rehace las mediciones de costo dependientes de la muestra de 3200 consultas.
# La segunda etapa se puede reanudar: omite los trabajadores cuyo resumen ya existe.
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-$HOME/miniconda3/envs/proyecto/bin/python}"
LOGDIR="$PWD/logs"
mkdir -p "$LOGDIR"

run_stage() {
  name="$1"
  shift
  printf '[%s] Inicio %s: %s\n' "$(date --iso-8601=seconds)" "$name" "$*"
  "$@" >> "$LOGDIR/cost_3200_${name}.log" 2>&1
  printf '[%s] Fin %s\n' "$(date --iso-8601=seconds)" "$name"
}

run_stage regenerate "$PYTHON" -m evaluation.efficiency --mode regenerate
for model in e5 bge jina; do
  run_stage "first_stage_${model}" "$PYTHON" -m evaluation.first_stage --model "$model"
done
run_stage first_stage_aggregate "$PYTHON" -m evaluation.first_stage --aggregate
run_stage search_2000000 "$PYTHON" -m evaluation.search_latency --n 2000000
run_stage search_4000000 "$PYTHON" -m evaluation.search_latency --n 4000000
run_stage search_aggregate "$PYTHON" -m evaluation.search_latency --aggregate
run_stage second_stage "$PYTHON" -m evaluation.efficiency --mode run --reps 3 --batch 1,32
run_stage second_stage_aggregate "$PYTHON" -m evaluation.efficiency --mode aggregate
