#!/usr/bin/env bash
# Mide el ensamblado de listas y recompone el costo de extremo a extremo.
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-$HOME/miniconda3/envs/proyecto/bin/python}"
LOGDIR="$PWD/logs"
MASTER="$LOGDIR/run_cost_assembly_master.log"
mkdir -p "$LOGDIR"

run_stage() {
  name="$1"
  shift
  printf '[%s] Inicio %s: %s\n' "$(date --iso-8601=seconds)" "$name" "$*" | tee -a "$MASTER"
  "$@" >> "$LOGDIR/cost_3200_${name}.log" 2>&1
  printf '[%s] Fin %s\n' "$(date --iso-8601=seconds)" "$name" | tee -a "$MASTER"
}

run_stage assembly_2000000 "$PYTHON" -m evaluation.assembly_latency --n 2000000
run_stage assembly_4000000 "$PYTHON" -m evaluation.assembly_latency --n 4000000
run_stage assembly_aggregate "$PYTHON" -m evaluation.assembly_latency --aggregate
run_stage cost_composition "$PYTHON" -m evaluation.cost_composition --bootstrap 10000
