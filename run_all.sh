#!/usr/bin/env bash
# Reproduce the CA-PDBPR paper experiments.
#
#   ./run_all.sh                 # all paper experiments
#   ./run_all.sh fig4 fig5       # only some steps
#
# San Francisco needs ~3 GB of RAM (n x m x k tensor), the other cities < 1 GB.
set -u
cd "$(dirname "$0")"
if [ -z "${PY:-}" ]; then
  if [ -x .venv/Scripts/python.exe ]; then
    PY=.venv/Scripts/python.exe
  else
    PY=.venv/bin/python
  fi
fi
mkdir -p results/logs

run() {
  local name=$1; shift
  echo "== $(date +%H:%M:%S) $name"
  "$PY" -m "$@" > "results/logs/$name.log" 2>&1 || echo "!! $name failed (see results/logs/$name.log)"
}

step() {
  case "$1" in
    fig4)          run fig4 experiments.run_param_sweep --preset fig4 --models CA-PDBPR --seeds 0 1 2 3 4 --jobs 3 ;;
    fig5)          run fig5 experiments.run_param_sweep --preset fig5 --models CA-PDBPR --seeds 0 1 2 3 4 --jobs 3 ;;
    table5_small)  run table5_small experiments.run_table5 --models CA-PDBPR PDBPR --cities Solna Atlanta Vegas Chicago --jobs 2 --out results/table5_small.json ;;
    table5_sf)     run table5_sf experiments.run_table5 --models CA-PDBPR PDBPR --cities SanFrancisco --out results/table5_sf.json ;;
    fig6)          run fig6 experiments.run_convergence --models CA-PDBPR ;;
    fig7)          run fig7 experiments.run_training_time --models CA-PDBPR ;;
    report)        "$PY" -m experiments.make_report ;;
    *) echo "unknown step $1"; exit 1 ;;
  esac
}

if [ $# -eq 0 ]; then
  set -- fig4 fig5 table5_small table5_sf fig6 fig7 report
fi
for s in "$@"; do step "$s"; done
echo "== $(date +%H:%M:%S) done"
