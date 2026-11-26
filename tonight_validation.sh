#!/usr/bin/env bash
# Validation runs for the two open choices on slide 6. Validation scores only; nothing here
# selects on test scores.
#   ctx    federated, context 5 min and 15 min, at the selected settings (lr 0.05, 5 epochs, mu 0)
#   batch  federated, batch 64 and 32 on the default context dataset (batch 128 already exists)
#   base   local, central and fine-tuned on context 5 and 15 min, at their selected settings
# Five seeds each. Runs that already have metrics are skipped, so a restart carries on.
# Afterwards: python harnessv2/validation_report.py (this script runs it at the end).
#   bash tonight_validation.sh                 # all three parts
#   PARTS="base" bash tonight_validation.sh    # one part only
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PROC="$ROOT/data/processed"
PARTS="${PARTS:-ctx batch base}"
export TF_CPP_MIN_LOG_LEVEL=2
OUT="$ROOT/results/run_configs/validation_$(date +%Y%m%d_%H%M%S)"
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

home_side() {   # start brokers and gateways for a dataset, replay it, check the windows
  local DS="$1" TAG="$2" HOMES
  HOMES="$(homes_of "$DS")"
  echo "=== home side for $(basename "$DS")  $(date +%T)"
  cleanup
  python brokers.py start --homes $HOMES 2>&1 | tee "$OUT/brokers_$TAG.log"
  python gateway.py --dataset "$DS" --homes $HOMES > "$OUT/gateways_$TAG.log" 2>&1 &
  sleep 15
  python replay.py --homes $HOMES --speed 0 --max-rate "${MAX_RATE:-10000}" 2>&1 | tail -n 3 | tee "$OUT/replay_$TAG.log"
  python verify_windows.py --dataset "$DS" --homes $HOMES --wait 2>&1 | tee "$OUT/verify_$TAG.log" | tail -n 3
  if grep -q FAIL "$OUT/verify_$TAG.log"; then echo "verification failed: see $OUT/verify_$TAG.log"; exit 1; fi
}

fed_run() {     # fed_run DATASET NAME SEED BATCH
  local DS="$1" NAME="$2" SEED="$3" BS="$4" SC
  # Skip a run only when its final model was scored (round 61); an interrupted run resumes.
  if python -c "import pandas as pd,sys; sys.exit(0 if pd.read_csv(sys.argv[1])['round'].max() >= 61 else 1)" \
       "$ROOT/results/harness/$NAME/metrics.csv" 2>/dev/null; then echo "skip $NAME (done)"; return; fi
  SC="$OUT/$NAME.json"
  python - "scenarios/all28_ctx.json" "$SC" "$NAME" "$SEED" "$BS" <<'PY'
import json, sys
src, dst, name, seed, bs = sys.argv[1:6]
d = json.load(open(src))
d.update(name=name, seed=int(seed), client_lr=0.05, local_epochs=5, mu=0.0,
         batch_size=int(bs), personalise_epochs=0)
json.dump(d, open(dst, "w"), indent=1)
PY
  echo "--- $NAME  $(date +%T)"
  python recorder.py --run "$NAME" > "$OUT/recorder_$NAME.log" 2>&1 &
  local REC=$!
  python coordinator.py --dataset "$DS" --scenario "$SC" > "$OUT/coord_$NAME.log" 2>&1
  echo "    finished $(date +%T)"   # coordinator output (which includes test scores) stays in the log
  kill "$REC" 2>/dev/null || true
  wait "$REC" 2>/dev/null || true
}

if [[ " $PARTS " == *" ctx "* ]]; then
  for TAG in ctx5 ctx15; do
    DS="$PROC/cap60_noother_$TAG"
    home_side "$DS" "$TAG"
    for SEED in 0 1 2 3 4; do fed_run "$DS" "val_${TAG}_s${SEED}" "$SEED" 128; done
  done
fi

if [[ " $PARTS " == *" batch "* ]]; then
  DS="$PROC/cap60_noother_ctx"
  home_side "$DS" ctx
  for BS in 64 32; do
    for SEED in 0 1 2 3 4; do fed_run "$DS" "tune_fedbs_bs${BS}_s${SEED}" "$SEED" "$BS"; done
  done
fi
cleanup

if [[ " $PARTS " == *" base "* ]]; then
  cd "$ROOT/pipelinev2"
  for TAG in ctx5 ctx15; do
    DS="$PROC/cap60_noother_$TAG"
    echo "=== baselines on $TAG  $(date +%T)"
    python baselines.py --data "$DS" --setups local finetune --lr 0.001 --batch-size 64 > "$OUT/baselines_${TAG}_bs64.log" 2>&1
    python baselines.py --data "$DS" --setups central --lr 0.001 --batch-size 128 > "$OUT/baselines_${TAG}_bs128.log" 2>&1
  done
  cd "$ROOT/harnessv2"
fi

python validation_report.py | tee "$OUT/report.txt"
echo "Done $(date +%T). Logs: $OUT"
