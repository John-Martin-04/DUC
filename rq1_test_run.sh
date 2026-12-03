#!/usr/bin/env bash
# RQ1 test run: the five systems at their selected settings, seeds 0 to 4, scored once on test.
#
#   FedAvg, FedAvg + fine-tuning            the MQTT harness, trained from scratch: client lr 0.05,
#                                           5 local epochs, mu 0, batch 128, 60 rounds. Round 61 scores the
#                                           final shared model, round 62 each home's fine-tuned copy
#                                           (5 epochs, lr 0.05 / 3). Runs: results/harness/rq1_test_s<seed>
#   Local, central, central + fine-tuning   pipelinev2/baselines.py (Adam, lr 0.001, batch 128; fine-tuning
#                                           at 0.001 / 3) via test_run_baselines.py. Results:
#                                           results/test_run/s<seed>/
#
# Run once, from the commit tagged rq1-test (PROTOCOL.md). The first step prints the settings and stops
# before any training if HEAD is not tagged or tracked files have uncommitted changes. Tuning results
# are not touched. Training logs, which include test scores, stay in results/test_run/logs; the
# console shows progress only. The last step prints the report (harnessv2/rq1_test.py report): a
# validation reproduction check first, then the test scores. Report: results/test_run/report.txt
# Stopped part-way? Run it again: finished seeds are skipped.
#   bash rq1_test_run.sh            # about 2 hours
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
DS="$ROOT/data/processed/cap60_noother_ctx"
RES="$ROOT/results/harness"
OUT="$ROOT/results/test_run"
LOGS="$OUT/logs"
export TF_CPP_MIN_LOG_LEVEL=2
mkdir -p "$LOGS"
trap 'echo "ERROR: stopped at line $LINENO: $BASH_COMMAND" >&2' ERR

cd "$ROOT/harnessv2"
echo "=== 1. Settings and checks  $(date '+%F %T')"
python rq1_test.py preflight --data "$DS" | tee "$OUT/preflight.txt"

homes_of() { python -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['homes']))" "$1/schema.json"; }
fed_done() { python -c "import pandas as pd,sys; sys.exit(0 if pd.read_csv(sys.argv[1])['round'].max() >= 62 else 1)" \
               "$RES/rq1_test_s$1/metrics.csv" 2>/dev/null; }
base_done() { [ -f "$OUT/s$1/baselines/cap60_noother_ctx_lr0.001_bs128/results.csv" ]; }
cleanup() {
  pkill -f gateway.py 2>/dev/null || true
  pkill -f recorder.py 2>/dev/null || true
  python "$ROOT/harnessv2/brokers.py" stop >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "=== 2. FedAvg and FedAvg + fine-tuning (harness)  $(date +%T)"
TODO=""
for SEED in 0 1 2 3 4; do fed_done "$SEED" || TODO="$TODO $SEED"; done
if [ -z "$TODO" ]; then
  echo "all five seeds done: skipped"
else
  HOMES="$(homes_of "$DS")"
  cleanup
  python brokers.py start --homes $HOMES > "$LOGS/brokers.log" 2>&1
  python gateway.py --dataset "$DS" --homes $HOMES --keep-store > "$LOGS/gateways.log" 2>&1 &
  sleep 15
  if python verify_windows.py --dataset "$DS" --homes $HOMES > "$LOGS/verify_kept.log" 2>&1; then
    echo "gateway stores already hold $(basename "$DS"): replay skipped"
  else
    echo "gateway stores don't match $(basename "$DS"): replaying  $(date +%T)"
    pkill -f gateway.py 2>/dev/null || true
    python gateway.py --dataset "$DS" --homes $HOMES > "$LOGS/gateways.log" 2>&1 &
    sleep 15
    python replay.py --homes $HOMES --speed 0 --max-rate "${MAX_RATE:-10000}" > "$LOGS/replay.log" 2>&1
    python verify_windows.py --dataset "$DS" --homes $HOMES --wait > "$LOGS/verify.log" 2>&1 || true
    tail -n 3 "$LOGS/verify.log"
    if grep -q FAIL "$LOGS/verify.log"; then echo "verification failed: see $LOGS/verify.log"; exit 1; fi
  fi
  for SEED in $TODO; do
    NAME="rq1_test_s$SEED"
    rm -rf "${RES:?}/$NAME"
    python rq1_test.py scenario --seed "$SEED" --out "$OUT/$NAME.json"
    echo "--- FedAvg seed $SEED  $(date +%T)"
    python recorder.py --run "$NAME" > "$LOGS/recorder_$NAME.log" 2>&1 &
    REC=$!
    python coordinator.py --dataset "$DS" --scenario "$OUT/$NAME.json" > "$LOGS/coord_$NAME.log" 2>&1
    kill "$REC" 2>/dev/null || true
    wait "$REC" 2>/dev/null || true
    fed_done "$SEED" || { echo "$NAME did not reach round 62: see $LOGS/coord_$NAME.log"; exit 1; }
    echo "    finished $(date +%T)"
  done
  cleanup
fi

echo "=== 3. Local, central, central + fine-tuning  $(date +%T)"
cd "$ROOT/pipelinev2"
for SEED in 0 1 2 3 4; do
  if base_done "$SEED"; then echo "seed $SEED done: skipped"; continue; fi
  echo "--- baselines seed $SEED  $(date +%T)"
  python test_run_baselines.py --data "$DS" --seed "$SEED" > "$LOGS/baselines_s$SEED.log" 2>&1
  grep -E "^seed [0-9]+ " "$LOGS/baselines_s$SEED.log" | sed 's/^/    /' || true
done

echo "=== 4. Report  $(date +%T)"
cd "$ROOT/harnessv2"
python rq1_test.py report --data "$DS" | tee "$OUT/report.txt"
echo "Done $(date '+%F %T'). Report: $OUT/report.txt  Logs: $LOGS"
