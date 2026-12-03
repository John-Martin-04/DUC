"""Labelled-days curve on validation: how many labelled days does a home need?

Each home keeps only the first N labelled days of its training period (N = 1, 3, 7, 14 by default;
the full training period is about 42 days). Two ways of using those days:

  local       a model trained from scratch on them, exactly as the local baseline
              (Adam, lr 0.001, batch 128, early stopping on validation loss, up to 30 epochs)
  fine-tuned  the final shared FedAvg model (results/harness/ft_ep5_div3_s<seed>/checkpoint.npz),
              fine-tuned on them exactly as the gateways do (SGD, lr 0.05 / 3, 5 epochs, batch 128)

N = 0 for fine-tuned is the shared model alone, with no labels from the home. It should match round 61
of those runs (about 0.609), which also checks that the checkpoints loaded. It is not the new-resident
case: every home here also trained the shared model on its full training period, so the fine-tuned arm
is optimistic. A clean new-resident curve needs a shared model trained without the scored homes.

The validation windows are the home's full validation period in every case; only the training
labels are limited. Scores validation only; test windows are not used.
Writes results/tuning/labels_curve.csv after every block, so a stopped run keeps what it finished.

Usage (from DUC/pipelinev2)
  python labels_curve.py --data ../data/processed/cap60_noother_ctx                 # about 1 hour
  python labels_curve.py --data ../data/processed/cap60_noother_ctx --seeds 0 --days 1 7   # quick check
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import settings as S
import baselines as B
from common import build_model, compile_model, load_dataset, macro_f1, set_seed, xy

FED_RUNS = S.RESULTS_DIR / "harness"
FED_PREFIX = "ft_ep5_div3"
CLIENT_LR, FT_DIV, FT_EPOCHS, FED_BATCH, FT_ROUND = 0.05, 3.0, 5, 128, 62
LOCAL_BATCH = 128                                   # local baseline's selected batch (PROTOCOL.md)


def first_days(train: pd.DataFrame, n: int) -> pd.DataFrame:
    days = pd.to_datetime(train["window_start"]).dt.normalize()
    keep = sorted(days.unique())[:n]
    return train[days.isin(keep)]


def score(model, x, y) -> float:
    return macro_f1(y, model.predict(x, batch_size=4096, verbose=0).argmax(axis=1))


def load_global(seed: int) -> list[np.ndarray]:
    f = FED_RUNS / f"{FED_PREFIX}_s{seed}" / "checkpoint.npz"
    with np.load(f) as z:
        return [z[f"w{i}"] for i in range(len(z.files))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--days", nargs="+", type=int, default=[1, 3, 7, 14])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = ap.parse_args()

    import tensorflow as tf
    schema, data = load_dataset(args.data)
    n_classes = len(schema["classes"])
    out = S.RESULTS_DIR / "tuning" / "labels_curve.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    train = {h: df[df.split == "train"] for h, df in data.items()}
    val = {h: xy(df[df.split == "val"], schema) for h, df in data.items()}
    n_inputs = next(iter(val.values()))[0].shape[1]
    S.BATCH_SIZE = LOCAL_BATCH                       # lr stays 0.001
    rows = []

    def save():
        pd.DataFrame(rows).round(4).to_csv(out, index=False)

    for seed in args.seeds:
        t0 = time.time()
        shared = load_global(seed)
        for h in data:                                # N = 0: the shared model alone
            x_va, y_va = val[h]
            if not len(y_va):
                continue
            m = build_model(n_inputs, n_classes)
            m.set_weights(shared)
            rows.append(dict(system="fine-tuned", days=0, seed=seed, home=h, n_train=0, val_macro_f1=score(m, x_va, y_va)))
        for n in args.days:
            for h in data:
                x_va, y_va = val[h]
                tr = first_days(train[h], n)
                x_tr, y_tr = xy(tr, schema)
                if not len(y_va) or not len(y_tr):
                    continue
                # Local: as the local baseline.
                set_seed(seed)
                loc = build_model(n_inputs, n_classes)
                compile_model(loc)
                B.fit(loc, x_tr, y_tr, x_va, y_va, S.MAX_EPOCHS, 0)
                rows.append(dict(system="local", days=n, seed=seed, home=h, n_train=len(y_tr),
                                 val_macro_f1=score(loc, x_va, y_va)))
                # Fine-tuned: as the gateways' personalisation step.
                ft = build_model(n_inputs, n_classes)
                ft.compile(optimizer=tf.keras.optimizers.SGD(CLIENT_LR), loss="sparse_categorical_crossentropy")
                ft.set_weights(shared)
                set_seed(seed + FT_ROUND)
                ft.optimizer.learning_rate.assign(CLIENT_LR / FT_DIV)
                ft.fit(x_tr, y_tr, epochs=FT_EPOCHS, batch_size=FED_BATCH, verbose=0)
                rows.append(dict(system="fine-tuned", days=n, seed=seed, home=h, n_train=len(y_tr),
                                 val_macro_f1=score(ft, x_va, y_va)))
            save()
            print(f"seed {seed}, {n} days done ({time.time() - t0:.0f} s so far)", flush=True)
        save()

    res = pd.DataFrame(rows)
    per_seed = res.groupby(["system", "days", "seed"])["val_macro_f1"].mean().reset_index()
    tab = per_seed.groupby(["days", "system"])["val_macro_f1"].agg(["mean", "std"]).unstack("system")
    cell = lambda s: tab.apply(lambda r: "—" if pd.isna(r[("mean", s)]) else
                               f"{r[('mean', s)]:.3f}" + ("" if pd.isna(r[("std", s)]) else f" ± {r[('std', s)]:.3f}"), axis=1)
    show = pd.DataFrame({"local": cell("local"), "fine-tuned from the shared model": cell("fine-tuned")})
    windows = res[res["system"] == "local"].groupby("days")["n_train"].mean().round(0)
    show.insert(0, "training windows per home", windows.reindex(show.index).fillna(0).astype(int))
    print("\nLabelled-days curve: validation macro-F1, mean over homes, mean ± sd over seeds\n")
    print(show.to_string())
    print("\nFor reference, the full training period (about 42 days): local 0.673, "
          "FedAvg + fine-tuning 0.691 (PROTOCOL.md). Days = 0 is the shared model with no labels from the home.")
    print(f"Written to {out}")


if __name__ == "__main__":
    main()
