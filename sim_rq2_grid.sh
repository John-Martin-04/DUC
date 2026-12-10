#!/usr/bin/env bash
# Simulator pilot grid: every data split x every client count, at 120 rounds, five seeds, validation.
#   splits         household (real homes), IID, Dirichlet 1.0, Dirichlet 0.1, unequal volumes
#   client counts  28, 20, 10, 5
#                  household: the K homes in results/tuning/client_subsets.json train (as the harness
#                  client-count runs); synthetic: all 28 homes' training windows shared out over K clients
#   rounds         120. Round 61 of each run is exactly the final model of a 60-round run (every round
#                  re-seeds from seed + round), so one run gives both the 60- and the 120-round answer.
# Selected settings otherwise: client lr 0.05, 5 local epochs, mu 0, batch 128; household fine-tunes
# at the end (5 epochs, lr / 3), synthetic clients do not (DECISIONS.md, 9 Dec).
# Order: all 28-client runs first, then 20, 10, 5, so the most important results come first.
# Runs: results/sim/sim_grid_<split>_k<K>_s<seed>; logs: results/sim/logs. Finished runs are skipped,
# so it can be stopped (Ctrl+C) and restarted. Validation only: simulator/sim_grid_report.py.
#   bash sim_rq2_grid.sh            # 100 runs, about 35 hours in total
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
DS="$ROOT/data/processed/cap60_noother_ctx"
LOGS="$ROOT/results/sim/logs"
ROUNDS=120
export TF_CPP_MIN_LOG_LEVEL=2
mkdir -p "$LOGS"
trap 'echo "ERROR: stopped at line $LINENO: $BASH_COMMAND" >&2' ERR
cd "$ROOT/simulator"

run() {   # run <name> <sim.py arguments...>
  local NAME="$1"; shift
  if python -c "import pandas as pd,sys; sys.exit(0 if pd.read_csv(sys.argv[1])['round'].max() >= $((ROUNDS + 1)) else 1)" \
       "$ROOT/results/sim/$NAME/metrics.csv" 2>/dev/null; then echo "skip $NAME (done)"; return; fi
  echo "--- $NAME  $(date '+%a %T')"
  python sim.py --data "$DS" --name "$NAME" --rounds "$ROUNDS" "$@" > "$LOGS/$NAME.log" 2>&1
  tail -n 1 "$LOGS/$NAME.log"
}

for K in 28 20 10 5; do
  for SEED in 0 1 2 3 4; do
    if [ "$K" = 28 ]; then HOMES=(); else HOMES=(--homes-from "$K"); fi
    run "sim_grid_household_k${K}_s$SEED" --partition household ${HOMES[@]+"${HOMES[@]}"} --seed "$SEED"
    run "sim_grid_iid_k${K}_s$SEED"       --partition iid --clients "$K" --seed "$SEED"
    run "sim_grid_dir1_k${K}_s$SEED"      --partition dirichlet --alpha 1.0 --clients "$K" --seed "$SEED"
    run "sim_grid_dir0.1_k${K}_s$SEED"    --partition dirichlet --alpha 0.1 --clients "$K" --seed "$SEED"
    run "sim_grid_unequal_k${K}_s$SEED"   --partition unequal --clients "$K" --seed "$SEED"
  done
done

python sim_grid_report.py | tee "$ROOT/results/sim/grid_report.txt"
