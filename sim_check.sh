#!/usr/bin/env bash
# Simulator step 1: the household split (one client per home, as the harness) for seeds 0 to 4,
# at the selected settings (client lr 0.05, 5 local epochs, mu 0, batch 128, 60 rounds, fine-tuning
# 5 epochs at lr / 3), then the equivalence check against the harness runs ft_ep5_div3_s0..4.
# The simulator is used for RQ2 only if the check passes (PROTOCOL.md, Environments).
# Runs go to results/sim/sim_household_s<seed>, logs to results/sim/logs; finished seeds are skipped.
# No brokers or gateways needed. Validation scores only are printed.
#   bash sim_check.sh            # about 20 minutes per seed
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
DS="$ROOT/data/processed/cap60_noother_ctx"
LOGS="$ROOT/results/sim/logs"
export TF_CPP_MIN_LOG_LEVEL=2
mkdir -p "$LOGS"
trap 'echo "ERROR: stopped at line $LINENO: $BASH_COMMAND" >&2' ERR
cd "$ROOT/simulator"

for SEED in 0 1 2 3 4; do
  NAME="sim_household_s$SEED"
  if python -c "import pandas as pd,sys; sys.exit(0 if pd.read_csv(sys.argv[1])['round'].max() >= 62 else 1)" \
       "$ROOT/results/sim/$NAME/metrics.csv" 2>/dev/null; then echo "skip $NAME (done)"; continue; fi
  echo "--- $NAME  $(date +%T)"
  python sim.py --data "$DS" --partition household --seed "$SEED" > "$LOGS/$NAME.log" 2>&1
  tail -n 1 "$LOGS/$NAME.log"
done

python sim_check.py | tee "$ROOT/results/sim/check.txt"
