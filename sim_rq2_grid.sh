#!/usr/bin/env bash
# Simulator grid: every data split x every client count, at 120 rounds, five seeds. Two uses:
#   validation pilot (default, PREFIX=sim_grid): the 10 Dec pilot; report: simulator/sim_grid_report.py
#   RQ2 main runs on test (PREFIX=rq2_sim): the same 100 runs from the commit tagged rq2-test. The script
#     stops before any run if HEAD is not that commit or tracked files have uncommitted changes, and it
#     prints no scores: test scores are read once, by the RQ2 test report, after every RQ2 main run.
#   splits         household (real homes), IID, Dirichlet 1.0, Dirichlet 0.1, unequal volumes
#   client counts  28, 20, 10, 5
#                  household: the K homes in results/tuning/client_subsets.json train (as the harness
#                  client-count runs); synthetic: all 28 homes' training windows shared out over K clients
#   rounds         120. Round 61 of each run is exactly the final model of a 60-round run (every round
#                  re-seeds from seed + round), so one run gives both the 60- and the 120-round answer.
# Selected settings otherwise: client lr 0.05, 5 local epochs, mu 0, batch 128; household fine-tunes
# at the end (5 epochs, lr / 3), synthetic clients do not (DECISIONS.md, 9 Dec).
# Runs JOBS simulator runs at once (default 4; each uses about 1.5 cores and 1.5 GB), in this order:
# all 28-client runs first, then 20, 10, 5. Each run writes its own folder, results/sim/<PREFIX>_<split>
# _k<K>_s<seed>, and log, results/sim/logs. Finished runs are skipped, so it can be stopped (Ctrl+C
# stops every run) and restarted; an unfinished run starts again from round 1. Only one copy of this
# script can run at a time. The pilot's validation report: simulator/sim_grid_report.py.
#   JOBS=5 bash sim_rq2_grid.sh                    # validation pilot (100 runs)
#   PREFIX=rq2_sim JOBS=5 bash sim_rq2_grid.sh     # RQ2 main runs on test, from the tag rq2-test
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
DS="$ROOT/data/processed/cap60_noother_ctx"
LOGS="$ROOT/results/sim/logs"
ROUNDS=120
JOBS="${JOBS:-4}"
PREFIX="${PREFIX:-sim_grid}"
TAG=rq2-test
export TF_CPP_MIN_LOG_LEVEL=2
mkdir -p "$LOGS"
if [ "$PREFIX" != sim_grid ]; then
  echo "RQ2 main runs on test: checking the commit (runs named ${PREFIX}_*; no scores are printed)"
  python "$ROOT/simulator/tag_check.py" "$TAG" || { echo "Stopped before any run. Fix the FAIL lines and start again."; exit 1; }
fi
exec 9>"$ROOT/results/sim/grid.lock"
flock -n 9 || { echo "another sim_rq2_grid.sh is already running: stop it first"; exit 1; }
cd "$ROOT/simulator"

finished() { python -c "import pandas as pd,sys; sys.exit(0 if pd.read_csv(sys.argv[1])['round'].max() >= $((ROUNDS + 1)) else 1)" \
               "$ROOT/results/sim/$1/metrics.csv" 2>/dev/null; }

QUEUE=()   # "<name> <sim.py arguments>", in priority order
for K in 28 20 10 5; do
  if [ "$K" = 28 ]; then HOMES=""; else HOMES="--homes-from $K"; fi
  for SEED in 0 1 2 3 4; do
    QUEUE+=("${PREFIX}_household_k${K}_s$SEED --partition household $HOMES --seed $SEED")
    QUEUE+=("${PREFIX}_iid_k${K}_s$SEED --partition iid --clients $K --seed $SEED")
    QUEUE+=("${PREFIX}_dir1_k${K}_s$SEED --partition dirichlet --alpha 1.0 --clients $K --seed $SEED")
    QUEUE+=("${PREFIX}_dir0.1_k${K}_s$SEED --partition dirichlet --alpha 0.1 --clients $K --seed $SEED")
    QUEUE+=("${PREFIX}_unequal_k${K}_s$SEED --partition unequal --clients $K --seed $SEED")
  done
done

RUNNING=0
FAILED=0
reap() { if wait -n; then :; else FAILED=$((FAILED + 1)); echo "a run failed: see $LOGS"; fi; RUNNING=$((RUNNING - 1)); }
for ENTRY in "${QUEUE[@]}"; do
  read -r NAME ARGS <<< "$ENTRY"
  if finished "$NAME"; then echo "skip $NAME (done)"; continue; fi
  while [ "$RUNNING" -ge "$JOBS" ]; do reap; done
  echo "--- $NAME  $(date '+%a %T')"
  # shellcheck disable=SC2086   # ARGS holds several arguments on purpose
  ( python sim.py --data "$DS" --name "$NAME" --rounds "$ROUNDS" $ARGS > "$LOGS/$NAME.log" 2>&1 \
      && tail -n 1 "$LOGS/$NAME.log" ) &
  RUNNING=$((RUNNING + 1))
done
while [ "$RUNNING" -gt 0 ]; do reap; done
echo "All runs done $(date '+%a %T'); failed: $FAILED"

if [ "$PREFIX" = sim_grid ]; then
  python sim_grid_report.py | tee "$ROOT/results/sim/grid_report.txt"
else
  echo "Test scores are not printed here: the RQ2 test report reads them once, after every RQ2 main run."
fi
