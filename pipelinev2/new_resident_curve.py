"""Clean new-resident curve on validation: homes that never trained the shared model.

Uses the persistent non-participation runs (tonight_rq2_holdout.sh). For k = 3, 7 and 14 held-out homes
(results/tuning/holdout_sets.json), the final shared model of rq2_holdout<k>_s<seed> was trained without
them. Each held-out home keeps only its first N labelled days (N = 1, 3, 7, 14), and
  local       trains a model from scratch on them, as the local baseline
              (Adam, lr 0.001, batch 128, early stopping on validation loss, up to 30 epochs)
  fine-tuned  fine-tunes that shared model on them, as the gateways do (SGD, lr 0.05 / 3, 5 epochs, batch 128)
N = 0 is the shared model alone. It should match round 61 of those runs for the held-out homes
(holdout_report.py), which also checks that the checkpoints loaded. The local arm does not depend on k,
so it is trained once per home, day count and seed. For comparison, the report adds the optimistic
curve (shared model the same homes helped train) from results/tuning/labels_curve.csv, if present.

Validation windows are the home's full validation period throughout; only training labels are limited.
Default: scores validation only; test windows are not used.
Writes results/tuning/new_resident_curve.csv after every block, so a stopped run keeps what it finished.
Usage (from DUC/pipelinev2): python new_resident_curve.py --data ../data/processed/cap60_noother_ctx   # about 40 minutes

RQ2 main run (--split test --prefix rq2test_holdout, called by rq2_harness_run.sh): the same curve from the
120-round main runs, scored on each home's test windows. Training is unchanged (the local arm still stops
early on validation loss). Writes results/rq2_test/new_resident_curve_test.csv and prints progress only:
the RQ2 test report reads the scores.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import settings as S
import baselines as B
from common import build_model, compile_model, load_dataset, set_seed, xy
from labels_curve import CLIENT_LR, FED_BATCH, FT_DIV, FT_EPOCHS, FT_ROUND, LOCAL_BATCH, first_days, score

RUNS = S.RESULTS_DIR / "harness"
TUNING = S.RESULTS_DIR / "tuning"


def load_global(k: int, seed: int, prefix: str = "rq2_holdout") -> list[np.ndarray]:
    with np.load(RUNS / f"{prefix}{k}_s{seed}" / "checkpoint.npz") as z:
        return [z[f"w{i}"] for i in range(len(z.files))]


def cell(s: pd.Series) -> str:
    s = s.dropna()
    if s.empty:
        return "—"
    return f"{s.mean():.3f}" + (f" ± {s.std(ddof=1):.3f}" if len(s) > 1 else "")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--levels", nargs="+", type=int, default=[3, 7, 14])
    ap.add_argument("--days", nargs="+", type=int, default=[1, 3, 7, 14])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--split", choices=["val", "test"], default="val", help="windows to score (training is the same)")
    ap.add_argument("--prefix", default="rq2_holdout", help="runs whose final shared models are loaded")
    args = ap.parse_args()
    test = args.split == "test"

    import tensorflow as tf
    schema, data = load_dataset(args.data)
    sets = json.loads((TUNING / "holdout_sets.json").read_text())
    held = {k: sets[str(k)] for k in args.levels}
    homes = sorted(set().union(*held.values()))
    n_classes = len(schema["classes"])
    out = S.RESULTS_DIR / "rq2_test" / "new_resident_curve_test.csv" if test else TUNING / "new_resident_curve.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    col = f"{args.split}_macro_f1"
    train = {h: data[h][data[h]["split"] == "train"] for h in homes}
    val = {h: xy(data[h][data[h]["split"] == "val"], schema) for h in homes}
    ev = {h: xy(data[h][data[h]["split"] == args.split], schema) for h in homes}   # the windows scored
    n_inputs = next(iter(val.values()))[0].shape[1]
    S.BATCH_SIZE = LOCAL_BATCH
    rows = []

    def save():
        pd.DataFrame(rows).round(4).to_csv(out, index=False)

    for seed in args.seeds:
        t0 = time.time()
        shared = {k: load_global(k, seed, args.prefix) for k in args.levels}
        for k in args.levels:                         # N = 0: the shared model the home never trained
            for h in held[k]:
                x_ev, y_ev = ev[h]
                if not len(y_ev):
                    continue
                m = build_model(n_inputs, n_classes)
                m.set_weights(shared[k])
                rows.append({"system": "fine-tuned", "holdout": k, "days": 0, "seed": seed, "home": h,
                             "n_train": 0, col: score(m, x_ev, y_ev)})
        for n in args.days:
            for h in homes:
                x_va, y_va = val[h]
                x_ev, y_ev = ev[h]
                x_tr, y_tr = xy(first_days(train[h], n), schema)
                if not len(y_va) or not len(y_ev) or not len(y_tr):
                    continue
                set_seed(seed)                        # local: as the local baseline
                loc = build_model(n_inputs, n_classes)
                compile_model(loc)
                B.fit(loc, x_tr, y_tr, x_va, y_va, S.MAX_EPOCHS, 0)
                rows.append({"system": "local", "holdout": 0, "days": n, "seed": seed, "home": h,
                             "n_train": len(y_tr), col: score(loc, x_ev, y_ev)})
                for k in args.levels:                 # fine-tuned: as the gateways' personalisation step
                    if h not in held[k]:
                        continue
                    ft = build_model(n_inputs, n_classes)
                    ft.compile(optimizer=tf.keras.optimizers.SGD(CLIENT_LR), loss="sparse_categorical_crossentropy")
                    ft.set_weights(shared[k])
                    set_seed(seed + FT_ROUND)
                    ft.optimizer.learning_rate.assign(CLIENT_LR / FT_DIV)
                    ft.fit(x_tr, y_tr, epochs=FT_EPOCHS, batch_size=FED_BATCH, verbose=0)
                    rows.append({"system": "fine-tuned", "holdout": k, "days": n, "seed": seed, "home": h,
                                 "n_train": len(y_tr), col: score(ft, x_ev, y_ev)})
            save()
            print(f"seed {seed}, {n} days done ({time.time() - t0:.0f} s so far)", flush=True)
        save()

    if test:                                          # test scores are read only by the RQ2 test report
        print(f"Written to {out} ({len(rows)} rows). Test scores are not printed.")
        return
    res = pd.DataFrame(rows)
    opt = pd.DataFrame()
    if (TUNING / "labels_curve.csv").exists():
        opt = pd.read_csv(TUNING / "labels_curve.csv")
        opt = opt[opt["system"] == "fine-tuned"]
    print("\nNew-resident curve: validation macro-F1 of the held-out homes, mean over homes, mean ± sd over seeds")
    for k in args.levels:
        hk = held[k]
        loc = res[(res["system"] == "local") & res["home"].isin(hk)]
        ft = res[(res["system"] == "fine-tuned") & (res["holdout"] == k)]
        per = lambda d: d.groupby(["days", "seed"])["val_macro_f1"].mean().groupby("days")
        days = sorted(set(ft["days"]))
        tab = pd.DataFrame(index=pd.Index(days, name="days"))
        tab["local"] = [cell(per(loc).get_group(d)) if d in set(loc["days"]) else "—" for d in days]
        tab["fine-tuned, never trained it"] = [cell(per(ft).get_group(d)) for d in days]
        if not opt.empty:
            o = opt[opt["home"].isin(hk)]
            tab["fine-tuned, helped train it (optimistic)"] = [cell(per(o).get_group(d)) if d in set(o["days"]) else "—"
                                                               for d in days]
        print(f"\n{k} held out: {', '.join(hk)}\n")
        print(tab.to_string())
    print("\nDays = 0 is the shared model alone. The optimistic column uses the shared model of ft_ep5_div3, "
          "which these homes helped train (labels_curve.py).")
    print(f"Written to {out}")


if __name__ == "__main__":
    main()
