#!/usr/bin/env bash
# RQ2 pilot runs on the harness, default context dataset, selected settings
# (lr 0.05, 5 local epochs, mu 0, batch 128), five seeds, per-home fine-tuning at the end (5 epochs, lr / 3).
# Validation scores only are printed; test scores stay in the logs.
#   clients  client count: 5, 10 and 20 homes. The subsets are nested (5 in 10 in 20 in 28), drawn once
#            with a fixed seed and written to results/tuning/client_subsets.json. Only the homes in the
#            subset run a gateway, so each run trains and is scored on its own homes. 28 homes = the
#            existing ft_ep5_div3 runs. Runs are named rq2_clients<k>_s<seed>. About 2 to 4 minutes each.
#   drop     higher dropout, 60% and 80% (20 s round deadline), all 28 homes. Optional: 40% showed no
#            effect yet. Named pilot_drop60/80_s<seed>. About 20 to 25 minutes each.
# Runs that already finished are skipped, so it can be restarted after a stop. No replay if the
# gateway stores already hold the dataset.
#   bash tonight_rq2_clients.sh                   # both parts, clients first (about 4 to 5 hours)
#   PARTS="clients" bash tonight_rq2_clients.sh   # client counts only (about 1 hour)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
DS="$ROOT/data/processed/cap60_noother_ctx"
RES="$ROOT/results/harness"
PARTS="${PARTS:-clients drop}"
export TF_CPP_MIN_LOG_LEVEL=2
OUT="$ROOT/results/run_configs/rq2_clients_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT" "$ROOT/results/tuning"
cd "$ROOT/harnessv2"
trap 'echo "ERROR: stopped at line $LINENO: $BASH_COMMAND" >&2' ERR

homes_of() { python -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['homes']))" "$1/schema.json"; }
stop_gateways() {
  pkill -f gateway.py 2>/dev/null || true
  sleep 3
}
cleanup() {
  stop_gateways
  pkill -f recorder.py 2>/dev/null || true
  python brokers.py stop >/dev/null 2>&1 || true
}
trap cleanup EXIT

ALL="$(homes_of "$DS")"
SUBSETS="$ROOT/results/tuning/client_subsets.json"
# Nested subsets, drawn once. Kept if the file exists, so every rerun uses the same homes.
python - "$SUBSETS" $ALL <<'PY'
import json, random, sys
from pathlib import Path
path, homes = Path(sys.argv[1]), sorted(sys.argv[2:])
if path.exists():
    sys.exit(0)
order = homes[:]
random.Random(2026).shuffle(order)
json.dump({"seed": 2026, "order": order, **{str(k): sorted(order[:k]) for k in (5, 10, 20)}},
          open(path, "w"), indent=1)
print(f"client subsets written to {path}")
PY
subset() { python -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))[sys.argv[2]]))" "$SUBSETS" "$1"; }

cleanup
python brokers.py start --homes $ALL 2>&1 | tee "$OUT/brokers.log"

# start_gateways HOMES...: gateways for these homes, keeping their stores; replay only if they don't match.
start_gateways() {
  stop_gateways
  python gateway.py --dataset "$DS" --homes "$@" --keep-store > "$OUT/gateways.log" 2>&1 &
  sleep 15
  if python verify_windows.py --dataset "$DS" --homes "$@" > "$OUT/verify_kept.log" 2>&1; then
    echo "gateway stores hold $(basename "$DS") for $# homes: replay skipped"
  else
    echo "gateway stores don't match: replaying $# homes  $(date +%T)"
    stop_gateways
    python gateway.py --dataset "$DS" --homes "$@" > "$OUT/gateways.log" 2>&1 &
    sleep 15
    python replay.py --homes "$@" --speed 0 --max-rate "${MAX_RATE:-10000}" 2>&1 | tail -n 3 | tee "$OUT/replay.log"
    python verify_windows.py --dataset "$DS" --homes "$@" --wait 2>&1 | tee "$OUT/verify.log" | tail -n 3
    if grep -q FAIL "$OUT/verify.log"; then echo "verification failed: see $OUT/verify.log"; exit 1; fi
  fi
}

# run NAME SEED key=value ...   (on top of scenarios/all28_ctx.json; homes=a,b,c sets the subset)
run() {
  local NAME="$1" SEED="$2"; shift 2
  if python -c "import pandas as pd,sys; sys.exit(0 if pd.read_csv(sys.argv[1])['round'].max() >= 62 else 1)" \
       "$RES/$NAME/metrics.csv" 2>/dev/null; then echo "skip $NAME (done)"; return; fi
  local SC="$OUT/$NAME.json"
  python - "scenarios/all28_ctx.json" "$SC" "$NAME" "$SEED" "$@" <<'PY'
import json, sys
src, dst, name, seed, *kv = sys.argv[1:]
d = json.load(open(src))
d.update(name=name, seed=int(seed), client_lr=0.05, local_epochs=5, mu=0.0, batch_size=128,
         personalise_epochs=5, personalise_div=3.0)
for item in kv:
    k, v = item.split("=", 1)
    d[k] = v.split(",") if k == "homes" else (float(v) if "." in v else int(v))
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

if [[ " $PARTS " == *" clients "* ]]; then
  for K in 5 10 20; do
    HS="$(subset "$K")"
    start_gateways $HS
    for SEED in 0 1 2 3 4; do run "rq2_clients${K}_s$SEED" "$SEED" "homes=${HS// /,}"; done
  done
fi

if [[ " $PARTS " == *" drop "* ]]; then
  start_gateways $ALL
  for P in 60 80; do
    for SEED in 0 1 2 3 4; do run "pilot_drop${P}_s$SEED" "$SEED" "dropout_p=0.$P" deadline_s=20; done
  done
fi
cleanup

[[ " $PARTS " == *" clients "* ]] && python clients_report.py | tee "$OUT/clients_report.txt"
[[ " $PARTS " == *" drop "* ]] && python pilot_report.py --target 0.597 | tee "$OUT/pilot_report.txt"
echo "Done $(date +%T). Logs: $OUT"
