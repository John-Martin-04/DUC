#!/usr/bin/env bash
# Validation grid for per-home fine-tuning after FedAvg (the "federated + fine-tuning" system).
# Settings: fine-tuning epochs 1 or 5, fine-tuning learning rate = client rate (0.05) divided by 1 or 3.
# Five seeds each. Scores are validation macro-F1 only; nothing here reads test scores.
#
# It does not retrain FedAvg. Each run starts from the finished default FedAvg run of the same seed
# (results/harness/tune_fed_lr0.05_ep5_mu0.0_s<seed>: lr 0.05, 5 epochs, mu 0, batch 128, 60 rounds):
# the folder is copied, the coordinator resumes after round 60, scores the shared model (round 61),
# then each home fine-tunes it on its own training windows and reports scores (round 62).
# If the gateway stores already hold the default context dataset, the replay is skipped.
#   bash tune_finetune.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
DS="$ROOT/data/processed/cap60_noother_ctx"
RES="$ROOT/results/harness"
export TF_CPP_MIN_LOG_LEVEL=2
OUT="$ROOT/results/run_configs/tune_ft_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
cd "$ROOT/harnessv2"
trap 'echo "ERROR: stopped at line $LINENO: $BASH_COMMAND" >&2' ERR

homes_of() { python -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['homes']))" "$1/schema.json"; }
cleanup() {
  pkill -f gateway.py 2>/dev/null || true
  pkill -f recorder.py 2>/dev/null || true
  python brokers.py stop >/dev/null 2>&1 || true
}
trap cleanup EXIT

# The five source runs must be finished (round 60 trained, state saved).
for SEED in 0 1 2 3 4; do
  SRC="$RES/tune_fed_lr0.05_ep5_mu0.0_s$SEED"
  python -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['next_round'] == 61 else 1)" \
    "$SRC/state.json" 2>/dev/null || { echo "missing or unfinished source run: $SRC"; exit 1; }
done

HOMES="$(homes_of "$DS")"
cleanup
python brokers.py start --homes $HOMES 2>&1 | tee "$OUT/brokers.log"
python gateway.py --dataset "$DS" --homes $HOMES --keep-store > "$OUT/gateways.log" 2>&1 &
sleep 15
if python verify_windows.py --dataset "$DS" --homes $HOMES > "$OUT/verify_kept.log" 2>&1; then
  echo "gateway stores already hold $(basename "$DS"): replay skipped"
else
  echo "gateway stores don't match $(basename "$DS"): replaying  $(date +%T)"
  pkill -f gateway.py 2>/dev/null || true
  python gateway.py --dataset "$DS" --homes $HOMES > "$OUT/gateways.log" 2>&1 &
  sleep 15
  python replay.py --homes $HOMES --speed 0 --max-rate "${MAX_RATE:-10000}" 2>&1 | tail -n 3 | tee "$OUT/replay.log"
  python verify_windows.py --dataset "$DS" --homes $HOMES --wait 2>&1 | tee "$OUT/verify.log" | tail -n 3
  if grep -q FAIL "$OUT/verify.log"; then echo "verification failed: see $OUT/verify.log"; exit 1; fi
fi

for EP in 1 5; do
  for DIV in 1 3; do
    for SEED in 0 1 2 3 4; do
      NAME="ft_ep${EP}_div${DIV}_s${SEED}"
      if python -c "import pandas as pd,sys; sys.exit(0 if pd.read_csv(sys.argv[1])['round'].max() >= 62 else 1)" \
           "$RES/$NAME/metrics.csv" 2>/dev/null; then echo "skip $NAME (done)"; continue; fi
      SRC="$RES/tune_fed_lr0.05_ep5_mu0.0_s$SEED"
      rm -rf "${RES:?}/$NAME"
      cp -r "$SRC" "$RES/$NAME"
      SC="$OUT/$NAME.json"
      python - "$SRC/scenario.json" "$SC" "$NAME" "$EP" "$DIV" <<'PY'
import json, sys
src, dst, name, ep, div = sys.argv[1:6]
d = json.load(open(src))
d.update(name=name, personalise_epochs=int(ep), personalise_div=float(div))
json.dump(d, open(dst, "w"), indent=1)
PY
      echo "--- $NAME  $(date +%T)"
      python recorder.py --run "$NAME" > "$OUT/recorder_$NAME.log" 2>&1 &
      REC=$!
      python coordinator.py --dataset "$DS" --scenario "$SC" --resume > "$OUT/coord_$NAME.log" 2>&1
      echo "    finished $(date +%T)"   # coordinator output (which includes test scores) stays in the log
      kill "$REC" 2>/dev/null || true
      wait "$REC" 2>/dev/null || true
    done
  done
done

python validation_report.py | tee "$OUT/report.txt"
echo "Done $(date +%T). Logs: $OUT"
