#!/usr/bin/env bash
# Rehace las mediciones de costo dependientes de la muestra de 3200 consultas.
# La segunda etapa se puede reanudar: omite los trabajadores cuyo resumen ya existe.
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-$HOME/miniconda3/envs/proyecto/bin/python}"

run() {
  printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*"
  "$@"
}

run "$PYTHON" -m evaluation.efficiency --mode regenerate
for model in e5 bge jina; do
  run "$PYTHON" -m evaluation.first_stage --model "$model"
done
run "$PYTHON" -m evaluation.first_stage --aggregate
run "$PYTHON" -m evaluation.search_latency --n 2000000
run "$PYTHON" -m evaluation.search_latency --n 4000000
run "$PYTHON" -m evaluation.search_latency --aggregate
run "$PYTHON" -m evaluation.efficiency --mode run --reps 3 --batch 1,32
run "$PYTHON" -m evaluation.efficiency --mode aggregate
