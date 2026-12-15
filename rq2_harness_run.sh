#!/usr/bin/env bash
# RQ2 main runs on the harness, scored on test (PROTOCOL.md, "RQ2 main runs"). Selected settings: client
# lr 0.05, 5 local epochs, mu 0, batch 128, 120 rounds, then per-home fine-tuning (5 epochs, lr / 3).
# Seeds 0 to 4. Runs are named rq2test_<level>_s<seed> (results/harness/), apart from the pilots.
#
#   ref      all 28 homes, the reference                                   5 runs, about 1 hour
#   clients  5, 10, 20 homes: nested subsets, results/tuning/client_subsets.json; only those homes run a
#            gateway, so each federation trains and is scored on its own homes  15 runs, about 1.5 hours
#   epochs   1 local epoch                                                 5 runs, about 30 minutes
#   part     50% of the homes selected each round                          5 runs, about 40 minutes
#   holdout  3, 7, 14 homes held out: results/tuning/holdout_sets.json; they score the shared model every
#            round and fine-tune it at the end, but never train it          15 runs, about 3 hours
#   curve    new-resident curve on test from the holdout runs (pipelinev2/new_resident_curve.py --split test;
#            1, 3, 7, 14 labelled days, local against fine-tuned)          about 40 minutes
#   drop     20%, 40%, 60%, 80% dropout, 20 s round deadline as in the pilots   20 runs, about 15 hours
# The constrained network and the Raspberry Pi are added once their setup is fixed (PROTOCOL.md, Open items).
#
# Made from the commit tagged rq2-test-harness-2: the first step stops before any training if HEAD is not that
# commit or tracked files have uncommitted changes. It also stops if a simulator run is going (harness timing
# is a result) or a network slowdown (netem) is left on loopback. Finished runs are skipped, so it can be
# stopped and started again; an unfinished run starts again from round 1. The console shows progress only.
# The logs in results/rq2_test/logs hold test scores: they are read only by the RQ2 test report.
#
# Every time the gateways start, a 2-round warm-up run (not counted, deleted afterwards) runs before the first
# counted run, so no run pays TensorFlow's first-training set-up in its round 1. After each run, a check that
# reads only round numbers, home names and times: a training round longer than 10 x the run's median round + 60 s means
# the machine was paused (sleep); the run is moved to results/rq2_test/excluded and run again, once. If the
# final or fine-tuned round lacks a home, the script stops. Its settings and the machine are written to
# results/rq2_test/machine.txt.
#   bash rq2_harness_run.sh                          # every part above, in this order (about 22 hours)
#   PARTS="ref clients epochs part" bash rq2_harness_run.sh
set -Eeuo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
DS="$ROOT/data/processed/cap60_noother_ctx"
RES="$ROOT/results/harness"
OUT="$ROOT/results/rq2_test"
LOGS="$OUT/logs"
TAG=rq2-test-harness-2
PREFIX=rq2test
ROUNDS=120
PARTS="${PARTS:-ref clients epochs part holdout curve drop}"
export TF_CPP_MIN_LOG_LEVEL=2
mkdir -p "$LOGS" "$OUT/scenarios"
trap 'echo "ERROR: stopped at line $LINENO: $BASH_COMMAND" >&2' ERR

for P in $PARTS; do
  case "$P" in ref|clients|epochs|part|holdout|curve|drop) ;; *) echo "unknown part: $P"; exit 1 ;; esac
done

echo "=== RQ2 main runs on the harness (test)  $(date '+%F %T')"
echo "parts: $PARTS"
python "$ROOT/simulator/tag_check.py" "$TAG" || { echo "Stopped before any run. Fix the FAIL lines and start again."; exit 1; }
{ echo "$(date '+%F %T')  parts: $PARTS"
  echo "cpu: $(lscpu 2>/dev/null | sed -n 's/^Model name: *//p' | head -n 1); cores visible to WSL: $(nproc)"
  echo "memory: $(free -g | awk '/^Mem:/ {print $2 " GB"}')"; } | tee -a "$OUT/machine.txt"

guards() {
  if pgrep -f 'sim\.py' >/dev/null 2>&1; then
    echo "a simulator run is going: harness timing is a result, so wait until it has finished"; exit 1
  fi
  local Q=""
  command -v tc >/dev/null 2>&1 && Q="$(tc qdisc show dev lo 2>/dev/null || true)"
  if [[ "$Q" == *netem* ]]; then
    echo "a network slowdown (netem) is still on loopback. Remove it:  tc qdisc del dev lo root"; exit 1
  fi
}
guards

SUBSETS="$ROOT/results/tuning/client_subsets.json"
SETS="$ROOT/results/tuning/holdout_sets.json"
for F in "$SUBSETS" "$SETS"; do
  [ -f "$F" ] || { echo "missing $F: the pilots wrote it; the main runs use the same homes"; exit 1; }
done
homes_of() { python -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['homes']))" "$1/schema.json"; }
pick() { python -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))[sys.argv[2]]))" "$1" "$2"; }
ALL="$(homes_of "$DS")"

cd "$ROOT/harnessv2"
stop_gateways() { pkill -f gateway.py 2>/dev/null || true; sleep 3; }
cleanup() {
  pkill -f coordinator.py 2>/dev/null || true
  stop_gateways
  pkill -f recorder.py 2>/dev/null || true
  python brokers.py stop >/dev/null 2>&1 || true
}
on_exit() { trap '' INT TERM PIPE; cleanup; }   # after Ctrl+C too: finishes even if interrupted again
trap on_exit EXIT

# gateways HOMES...: gateways for exactly these homes, keeping their stores; replay only if they don't match.
GW=""
NH=0
WARM=""
gateways() {
  [ "$GW" = "$*" ] && return
  stop_gateways
  python gateway.py --dataset "$DS" --homes "$@" --keep-store > "$LOGS/gateways.log" 2>&1 &
  sleep 15
  if python verify_windows.py --dataset "$DS" --homes "$@" > "$LOGS/verify_kept.log" 2>&1; then
    echo "gateway stores hold $(basename "$DS") for $# homes: replay skipped"
  else
    echo "gateway stores don't match: replaying $# homes  $(date +%T)"
    stop_gateways
    python gateway.py --dataset "$DS" --homes "$@" > "$LOGS/gateways.log" 2>&1 &
    sleep 15
    python replay.py --homes "$@" --speed 0 --max-rate "${MAX_RATE:-10000}" > "$LOGS/replay.log" 2>&1
    python verify_windows.py --dataset "$DS" --homes "$@" --wait > "$LOGS/verify.log" 2>&1 || true
    tail -n 3 "$LOGS/verify.log"
    if grep -q FAIL "$LOGS/verify.log"; then echo "verification failed: see $LOGS/verify.log"; exit 1; fi
  fi
  GW="$*"
  NH=$#
  WARM=""
}

# scenario DST NAME SEED ROUNDS key=value ...: scenarios/all28_ctx.json at the selected settings, plus changes
# (homes=a,b,c and holdout=a,b,c are lists)
scenario() {
  python - "scenarios/all28_ctx.json" "$@" <<'PY'
import json, sys
src, dst, name, seed, rounds, *kv = sys.argv[1:]
d = json.load(open(src))
d.update(name=name, seed=int(seed), rounds=int(rounds), fraction=1.0, client_lr=0.05, local_epochs=5, mu=0.0,
         batch_size=128, dropout_p=0.0, personalise_epochs=5, personalise_div=3.0)
for item in kv:
    k, v = item.split("=", 1)
    d[k] = v.split(",") if k in ("homes", "holdout") else (float(v) if "." in v else int(v))
json.dump(d, open(dst, "w"), indent=1)
PY
}

# warmup HOMES...: 2 rounds on the gateways just started, not counted; its folder is deleted afterwards
warmup() {
  local W="${PREFIX}_warmup" SC="$OUT/scenarios/${PREFIX}_warmup.json"
  local -a EXTRA=()
  [ "$*" != "$ALL" ] && EXTRA=("homes=$(echo "$@" | tr ' ' ',')")
  rm -rf "${RES:?}/$W"
  scenario "$SC" "$W" 0 2 "${EXTRA[@]}"
  echo "    warm-up: 2 rounds, not counted  $(date +%T)"
  if ! python coordinator.py --dataset "$DS" --scenario "$SC" > "$LOGS/warmup.log" 2>&1; then
    echo "warm-up failed. Its log holds scores of the warm-up model only:  grep -n -i -A5 'error\|traceback' $LOGS/warmup.log"
    exit 1
  fi
  rm -rf "${RES:?}/$W"
}

# check_run NAME N_HOMES: ok, paused or incomplete. Reads only round numbers, home names and times.
check_run() {
  python - "$RES/$1" "$ROUNDS" "$2" <<'PY'
import sys
import pandas as pd
d, rounds, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
r = pd.read_csv(f"{d}/rounds.csv", usecols=["round", "seconds"])
r = r[r["round"] <= rounds]
s = pd.to_numeric(r["seconds"], errors="coerce")
limit = 10 * s.median() + 60
slow = s[s > limit]
m = pd.read_csv(f"{d}/metrics.csv", usecols=["round", "home"])
got = [m.loc[m["round"] == k, "home"].nunique() for k in (rounds + 1, rounds + 2)]
if len(slow):
    print(f"paused: round {int(r.loc[slow.index[0], 'round'])} took {slow.iloc[0]:.0f} s (limit {limit:.0f} s)")
elif min(got) < n:
    print(f"incomplete: {got[0]} homes in the final round and {got[1]} in the fine-tuned round, of {n}")
else:
    print("ok")
PY
}

done_run() {   # finished = the fine-tuned round (rounds + 2) is in metrics.csv
  python -c "import pandas as pd,sys; sys.exit(0 if pd.read_csv(sys.argv[1])['round'].max() >= int(sys.argv[2]) else 1)" \
    "$RES/$1/metrics.csv" "$((ROUNDS + 2))" 2>/dev/null
}

# run NAME SEED key=value ...   (on top of scenarios/all28_ctx.json; homes=a,b,c and holdout=a,b,c are lists)
run() {
  local NAME="$1" SEED="$2"; shift 2
  if done_run "$NAME"; then echo "skip $NAME (done)"; return; fi
  if [ "$WARM" != "$GW" ]; then                   # first counted run on these gateways: warm them up first
    # shellcheck disable=SC2086
    warmup $GW
    WARM="$GW"
  fi
  local SC="$OUT/scenarios/$NAME.json" TRY STATUS X REC RC
  scenario "$SC" "$NAME" "$SEED" "$ROUNDS" "$@"
  for TRY in 1 2; do
    guards
    rm -rf "${RES:?}/$NAME"                      # an unfinished run starts again from round 1
    echo "--- $NAME  $(date '+%a %T')"
    python recorder.py --run "$NAME" > "$LOGS/recorder_$NAME.log" 2>&1 &
    REC=$!
    RC=0
    python coordinator.py --dataset "$DS" --scenario "$SC" > "$LOGS/coord_$NAME.log" 2>&1 || RC=$?
    kill "$REC" 2>/dev/null || true
    wait "$REC" 2>/dev/null || true
    if [ "$RC" != 0 ] || ! done_run "$NAME"; then
      echo "$NAME stopped before round $((ROUNDS + 2)) (exit $RC). After Ctrl+C that is expected: start again and it is"
      echo "redone. Otherwise look only at the error, since its log holds test scores:"
      echo "  grep -n -i -A5 'error\|traceback' $LOGS/coord_$NAME.log"
      exit 1
    fi
    STATUS="$(check_run "$NAME" "$NH")"
    case "$STATUS" in
      ok)
        echo "    finished $(date +%T)"; return ;;
      paused*)
        X="$OUT/excluded/${NAME}_$(date +%m%d_%H%M%S)"
        mkdir -p "$X"
        mv "$RES/$NAME" "$X/run"
        mv "$LOGS/coord_$NAME.log" "$X/"
        echo "    $STATUS: the machine was paused (try $TRY of 2). Set aside in $X" ;;
      *)
        echo "    $NAME $STATUS: stopping. Its log holds test scores; look only for errors in $LOGS/coord_$NAME.log"
        exit 1 ;;
    esac
  done
  echo "$NAME was paused twice: keep the laptop awake (powercfg) and start again"; exit 1
}

has() { [[ " $PARTS " == *" $1 "* ]]; }
SEEDS="0 1 2 3 4"
NEED_BROKERS=0
for P in ref clients epochs part holdout drop; do has "$P" && NEED_BROKERS=1; done
if [ "$NEED_BROKERS" = 1 ]; then
  cleanup
  python brokers.py start --homes $ALL > "$LOGS/brokers.log" 2>&1
fi

if has ref; then
  gateways $ALL
  for S in $SEEDS; do run "${PREFIX}_all28_s$S" "$S"; done
fi
if has clients; then
  for K in 5 10 20; do
    HS="$(pick "$SUBSETS" "$K")"
    gateways $HS
    for S in $SEEDS; do run "${PREFIX}_clients${K}_s$S" "$S" "homes=${HS// /,}"; done
  done
fi
if has epochs; then
  gateways $ALL
  for S in $SEEDS; do run "${PREFIX}_ep1_s$S" "$S" local_epochs=1; done
fi
if has part; then
  gateways $ALL
  for S in $SEEDS; do run "${PREFIX}_part50_s$S" "$S" fraction=0.5; done
fi
if has holdout; then
  gateways $ALL
  for K in 3 7 14; do
    HOLD="$(pick "$SETS" "$K")"
    for S in $SEEDS; do run "${PREFIX}_holdout${K}_s$S" "$S" "holdout=${HOLD// /,}"; done
  done
fi
if has curve; then
  CURVE_DONE="$OUT/new_resident_curve_test.done"
  if [ -f "$CURVE_DONE" ]; then
    echo "skip new-resident curve (done)"
  else
    for K in 3 7 14; do for S in $SEEDS; do
      done_run "${PREFIX}_holdout${K}_s$S" || { echo "new-resident curve needs ${PREFIX}_holdout${K}_s$S first (part holdout)"; exit 1; }
    done; done
    stop_gateways; GW=""                          # nothing else runs while the curve trains
    echo "--- new-resident curve on test  $(date '+%a %T')"
    (cd "$ROOT/pipelinev2" && python new_resident_curve.py --data "$DS" --split test --prefix "${PREFIX}_holdout") \
      > "$LOGS/new_resident_curve_test.log" 2>&1
    tail -n 1 "$LOGS/new_resident_curve_test.log"
    touch "$CURVE_DONE"
  fi
fi
if has drop; then
  gateways $ALL
  for P in 20 40 60 80; do
    for S in $SEEDS; do run "${PREFIX}_drop${P}_s$S" "$S" "dropout_p=0.$P" deadline_s=20; done
  done
fi
cleanup
echo "Done $(date '+%a %T'). Test scores are not printed here: the RQ2 test report reads them once, after every RQ2 main run."
