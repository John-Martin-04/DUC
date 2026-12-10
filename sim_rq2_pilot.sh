#!/usr/bin/env bash
# Simulator step 2, pilot: the RQ2 data-distribution levels on validation, five seeds each.
#   IID                 all training windows pooled and dealt into 28 equal clients
#   Dirichlet 1.0, 0.1  label skew: each class split across 28 clients by Dirichlet(alpha) shares
#   Unequal volumes     IID labels, 28 client sizes from Dirichlet(0.5), at least 100 windows each
# The natural household split is the equivalence-check runs (results/sim/sim_household_s*), same settings.
# Selected settings: client lr 0.05, 5 local epochs, mu 0, batch 128, 60 rounds; synthetic clients get
# no fine-tuning (DECISIONS.md, 9 Dec). This is a pilot: it checks that every level runs and converges
# and how long it takes. The RQ2 main runs come after the 16 Dec freeze, from a tagged commit, on test.
# Runs: results/sim/sim_pilot_<level>_s<seed>; logs: results/sim/logs. Finished runs are skipped.
# The report (simulator/sim_report.py) reads validation only.
#   bash sim_rq2_pilot.sh            # about 12 minutes per run, 20 runs: about 4 hours
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
DS="$ROOT/data/processed/cap60_noother_ctx"
LOGS="$ROOT/results/sim/logs"
export TF_CPP_MIN_LOG_LEVEL=2
mkdir -p "$LOGS"
trap 'echo "ERROR: stopped at line $LINENO: $BASH_COMMAND" >&2' ERR
cd "$ROOT/simulator"

run() {   # run <name> <sim.py arguments...>
  local NAME="$1"; shift
  if python -c "import pandas as pd,sys; sys.exit(0 if pd.read_csv(sys.argv[1])['round'].max() >= 61 else 1)" \
       "$ROOT/results/sim/$NAME/metrics.csv" 2>/dev/null; then echo "skip $NAME (done)"; return; fi
  echo "--- $NAME  $(date +%T)"
  python sim.py --data "$DS" --name "$NAME" "$@" > "$LOGS/$NAME.log" 2>&1
  tail -n 1 "$LOGS/$NAME.log"
}

for SEED in 0 1 2 3 4; do
  run "sim_pilot_iid_s$SEED"       --partition iid --seed "$SEED"
  run "sim_pilot_dir1_s$SEED"      --partition dirichlet --alpha 1.0 --seed "$SEED"
  run "sim_pilot_dir0.1_s$SEED"    --partition dirichlet --alpha 0.1 --seed "$SEED"
  run "sim_pilot_unequal_s$SEED"   --partition unequal --seed "$SEED"
done

python sim_report.py | tee "$ROOT/results/sim/pilot_report.txt"
