#!/usr/bin/env bash
# RQ2, persistent non-participation: 3, 7 or 14 of the 28 homes never train, but run a gateway,
# receive and score the shared model every round, and fine-tune it at the end. They stand for homes
# that join after the federation has trained (a new resident). Selected settings (lr 0.05, 5 local
# epochs, mu 0, batch 128, 60 rounds), per-home fine-tuning at the end (5 epochs, lr / 3), five seeds.
# The held-out sets are nested (3 in 7 in 14), drawn once with a fixed seed and written to
# results/tuning/holdout_sets.json. 0 held out = the existing ft_ep5_div3 runs.
# Runs are named rq2_holdout<k>_s<seed>, about 6 minutes each. Validation scores only are printed;
# test scores stay in the logs. Finished runs are skipped, so it can be restarted after a stop.
#   bash tonight_rq2_holdout.sh            # about 1.5 hours
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
DS="$ROOT/data/processed/cap60_noother_ctx"
RES="$ROOT/results/harness"
export TF_CPP_MIN_LOG_LEVEL=2
OUT="$ROOT/results/run_configs/rq2_holdout_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT" "$ROOT/results/tuning"
cd "$ROOT/harnessv2"
trap 'echo "ERROR: stopped at line $LINENO: $BASH_COMMAND" >&2' ERR

homes_of() { python -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['homes']))" "$1/schema.json"; }
cleanup() {
  pkill -f gateway.py 2>/dev/null || true
  pkill -f recorder.py 2>/dev/null || true
  python brokers.py stop >/dev/null 2>&1 || true
}
trap cleanup EXIT

ALL="$(homes_of "$DS")"
SETS="$ROOT/results/tuning/holdout_sets.json"
# Nested held-out sets, drawn once. Kept if the file exists, so every rerun holds out the same homes.
python - "$SETS" $ALL <<'PY'
import json, random, sys
from pathlib import Path
path, homes = Path(sys.argv[1]), sorted(sys.argv[2:])
if path.exists():
    sys.exit(0)
order = homes[:]
random.Random(2027).shuffle(order)
json.dump({"seed": 2027, "order": order, **{str(k): sorted(order[:k]) for k in (3, 7, 14)}},
          open(path, "w"), indent=1)
print(f"held-out sets written to {path}")
PY
held() { python -c "import json,sys; print(','.join(json.load(open(sys.argv[1]))[sys.argv[2]]))" "$SETS" "$1"; }
for K in 3 7 14; do echo "held out at $K: $(held "$K")"; done

cleanup
python brokers.py start --homes $ALL > "$OUT/brokers.log" 2>&1
python gateway.py --dataset "$DS" --homes $ALL --keep-store > "$OUT/gateways.log" 2>&1 &
sleep 15
if python verify_windows.py --dataset "$DS" --homes $ALL > "$OUT/verify_kept.log" 2>&1; then
  echo "gateway stores already hold $(basename "$DS"): replay skipped"
else
  echo "gateway stores don't match $(basename "$DS"): replaying  $(date +%T)"
  pkill -f gateway.py 2>/dev/null || true
  python gateway.py --dataset "$DS" --homes $ALL > "$OUT/gateways.log" 2>&1 &
  sleep 15
  python replay.py --homes $ALL --speed 0 --max-rate "${MAX_RATE:-10000}" > "$OUT/replay.log" 2>&1
  python verify_windows.py --dataset "$DS" --homes $ALL --wait > "$OUT/verify.log" 2>&1 || true
  tail -n 3 "$OUT/verify.log"
  if grep -q FAIL "$OUT/verify.log"; then echo "verification failed: see $OUT/verify.log"; exit 1; fi
fi

for K in 3 7 14; do
  HOLD="$(held "$K")"
  for SEED in 0 1 2 3 4; do
    NAME="rq2_holdout${K}_s$SEED"
    if python -c "import pandas as pd,sys; sys.exit(0 if pd.read_csv(sys.argv[1])['round'].max() >= 62 else 1)" \
         "$RES/$NAME/metrics.csv" 2>/dev/null; then echo "skip $NAME (done)"; continue; fi
    rm -rf "${RES:?}/$NAME"
    SC="$OUT/$NAME.json"
    python - "scenarios/all28_ctx.json" "$SC" "$NAME" "$SEED" "$HOLD" <<'PY'
import json, sys
src, dst, name, seed, hold = sys.argv[1:6]
d = json.load(open(src))
d.pop("homes", None)
d.update(name=name, seed=int(seed), rounds=60, fraction=1.0, client_lr=0.05, local_epochs=5, mu=0.0,
         batch_size=128, dropout_p=0.0, personalise_epochs=5, personalise_div=3.0, holdout=hold.split(","))
json.dump(d, open(dst, "w"), indent=1)
PY
    echo "--- $NAME  $(date +%T)"
    python recorder.py --run "$NAME" > "$OUT/recorder_$NAME.log" 2>&1 &
    REC=$!
    python coordinator.py --dataset "$DS" --scenario "$SC" > "$OUT/coord_$NAME.log" 2>&1
    kill "$REC" 2>/dev/null || true
    wait "$REC" 2>/dev/null || true
    echo "    finished $(date +%T)"   # coordinator output (which includes test scores) stays in the log
  done
done
cleanup

python holdout_report.py | tee "$OUT/holdout_report.txt"
echo "Done $(date +%T). Report: $OUT/holdout_report.txt"
