#!/usr/bin/env bash
# Overnight runs on the harness, default context dataset, selected settings (lr 0.05, 5 epochs, mu 0, batch 128).
# Validation scores only are printed; test scores stay in the logs.
#   edge   FedAvg at client learning rate 0.1, five seeds: is 0.05 (top of the grid) really best?
#          Named tune_fed_lr0.1_ep5_mu0.0_s<seed>, so select_best.py includes it.
#   avail  RQ2 availability pilot, five seeds each, with per-home fine-tuning at the end
#          (5 epochs, lr / 3): 50% participation; 20% and 40% dropout.
#          Dropout runs use a 20 s round deadline: a home that drops sends nothing, so the
#          coordinator waits until the deadline (normal rounds take about 3 s).
# Runs that already finished are skipped. If the gateway stores already hold the dataset, no replay.
#   bash tonight_rq2_pilot.sh                  # both parts
#   PARTS="avail" bash tonight_rq2_pilot.sh    # one part
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
DS="$ROOT/data/processed/cap60_noother_ctx"
RES="$ROOT/results/harness"
PARTS="${PARTS:-edge avail}"
export TF_CPP_MIN_LOG_LEVEL=2
OUT="$ROOT/results/run_configs/rq2_pilot_$(date +%Y%m%d_%H%M%S)"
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

HOMES="$(homes_of "$DS")"
cleanup
python brokers.py start --homes $HOMES 2>&1 | tee "$OUT/brokers.log"
python gateway.py --dataset "$DS" --homes $HOMES --keep-store > "$OUT/gateways.log" 2>&1 &
sleep 15
if python verify_windows.py --dataset "$DS" --homes $HOMES > "$OUT/verify_kept.log" 2>&1; then
  echo "gateway stores already hold $(basename "$DS"): replay skipped"
else
  echo "gateway stores don't match: replaying  $(date +%T)"
  pkill -f gateway.py 2>/dev/null || true
  python gateway.py --dataset "$DS" --homes $HOMES > "$OUT/gateways.log" 2>&1 &
  sleep 15
  python replay.py --homes $HOMES --speed 0 --max-rate "${MAX_RATE:-10000}" 2>&1 | tail -n 3 | tee "$OUT/replay.log"
  python verify_windows.py --dataset "$DS" --homes $HOMES --wait 2>&1 | tee "$OUT/verify.log" | tail -n 3
  if grep -q FAIL "$OUT/verify.log"; then echo "verification failed: see $OUT/verify.log"; exit 1; fi
fi

# run NAME SEED key=value ...   (on top of scenarios/all28_ctx.json)
run() {
  local NAME="$1" SEED="$2"; shift 2
  local WANT=61
  [[ " $* " == *" personalise_epochs="* ]] && WANT=62
  if python -c "import pandas as pd,sys; sys.exit(0 if pd.read_csv(sys.argv[1])['round'].max() >= int(sys.argv[2]) else 1)" \
       "$RES/$NAME/metrics.csv" "$WANT" 2>/dev/null; then echo "skip $NAME (done)"; return; fi
  local SC="$OUT/$NAME.json"
  python - "scenarios/all28_ctx.json" "$SC" "$NAME" "$SEED" "$@" <<'PY'
import json, sys
src, dst, name, seed, *kv = sys.argv[1:]
d = json.load(open(src))
d.update(name=name, seed=int(seed), client_lr=0.05, local_epochs=5, mu=0.0, batch_size=128, personalise_epochs=0)
for item in kv:
    k, v = item.split("=", 1)
    d[k] = float(v) if "." in v else int(v)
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

if [[ " $PARTS " == *" edge "* ]]; then
  for SEED in 0 1 2 3 4; do run "tune_fed_lr0.1_ep5_mu0.0_s$SEED" "$SEED" client_lr=0.1; done
fi

if [[ " $PARTS " == *" avail "* ]]; then
  FT="personalise_epochs=5 personalise_div=3.0"
  for SEED in 0 1 2 3 4; do run "pilot_part50_s$SEED" "$SEED" fraction=0.5 $FT; done
  for SEED in 0 1 2 3 4; do run "pilot_drop20_s$SEED" "$SEED" dropout_p=0.2 deadline_s=20 $FT; done
  for SEED in 0 1 2 3 4; do run "pilot_drop40_s$SEED" "$SEED" dropout_p=0.4 deadline_s=20 $FT; done
fi
cleanup

python select_best.py | tee "$OUT/select_best.txt"
python pilot_report.py | tee "$OUT/pilot_report.txt"
echo "Done $(date +%T). Logs: $OUT"
