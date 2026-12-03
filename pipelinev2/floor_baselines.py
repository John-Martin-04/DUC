"""Floor baselines on validation: how much do the sensors add?

  majority      always predict the most common training activity
  time_of_day   predict the most common training activity for that hour of the day and
                weekday/weekend, falling back to the majority for an hour never seen in training

Neither uses any sensor counts. Each is fitted per home on its own training windows (local) and
on all homes' training windows pooled (central). They are deterministic, so there are no seeds.

Scores validation windows only. Test windows are not scored here; they are scored once, in the
final test run. Macro-F1 per home over the classes in its validation period (common.macro_f1),
then the mean over homes: the same metric as every other result.

Writes results/baselines/floors_<dataset>/results.csv (one row per floor, fit and home) and prints
the comparison with the trained systems' validation scores.
Usage (from DUC/pipelinev2): python floor_baselines.py --data ../data/processed/cap60_noother_ctx
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

import settings as S
from common import load_dataset, macro_f1

KEYS = {"majority": [], "time_of_day": ["hour", "weekend"]}


def mode(y: pd.Series) -> int:
    """Most common class; ties go to the lowest class index, so the result is deterministic."""
    vc = y.value_counts()
    return int(vc[vc == vc.max()].index.min())


def fit(train: pd.DataFrame, keys: list[str]) -> tuple[dict, int]:
    fallback = mode(train["y"])
    if not keys:
        return {}, fallback
    return {k if isinstance(k, tuple) else (k,): mode(g["y"]) for k, g in train.groupby(keys)}, fallback


def predict(table: dict, fallback: int, rows: pd.DataFrame, keys: list[str]) -> np.ndarray:
    if not keys:
        return np.full(len(rows), fallback)
    return np.array([table.get(tuple(k), fallback) for k in rows[keys].itertuples(index=False, name=None)])


def trained_systems(dataset: str) -> dict[str, float]:
    """Validation macro-F1 of the trained systems at their selected settings (mean over homes, then seeds)."""
    out, base = {}, S.RESULTS_DIR / "baselines"
    for name, folder, setup in [("local", "_lr0.001_bs128", "local"), ("central", "_lr0.001_bs128", "central"),
                                ("central fine-tuned", "_lr0.001_bs128", "finetune")]:
        f = base / f"{dataset}{folder}" / "results.csv"
        if f.exists():
            d = pd.read_csv(f, usecols=["setup", "seed", "home", "val_macro_f1"])
            d = d[d["setup"] == setup]
            if len(d):
                out[name] = d.groupby("seed")["val_macro_f1"].mean().mean()
    for name, rnd in [("FedAvg", 61), ("FedAvg + fine-tuning", 62)]:
        vals = []
        for p in sorted((S.RESULTS_DIR / "harness").glob("ft_ep5_div3_s*/metrics.csv")):
            if not re.fullmatch(r"ft_ep5_div3_s\d+", p.parent.name):
                continue
            m = pd.read_csv(p, usecols=["round", "home", "val_macro_f1"])
            if m["round"].max() >= 62:
                vals.append(m.loc[m["round"] == rnd, "val_macro_f1"].mean())
        if vals:
            out[name] = float(np.mean(vals))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="a folder made by build_dataset.py")
    args = ap.parse_args()

    schema, data = load_dataset(args.data)
    for df in data.values():
        df["hour"] = pd.to_datetime(df["window_start"]).dt.hour
    train = {h: df[df["split"] == "train"] for h, df in data.items()}
    val = {h: df[df["split"] == "val"] for h, df in data.items()}
    pooled = pd.concat(train.values(), ignore_index=True)

    rows = []
    for floor, keys in KEYS.items():
        central = fit(pooled, keys)
        for h in data:
            y = val[h]["y"].to_numpy()
            if not len(y):
                continue
            for fit_on, model in [("local", fit(train[h], keys)), ("central", central)]:
                pred = predict(*model, val[h], keys)
                rows.append(dict(floor=floor, fit=fit_on, home=h, n_train=len(train[h]), n_val=len(y),
                                 val_macro_f1=macro_f1(y, pred), val_accuracy=float(np.mean(pred == y))))
    res = pd.DataFrame(rows)
    out = S.RESULTS_DIR / "baselines" / f"floors_{schema['name']}"
    out.mkdir(parents=True, exist_ok=True)
    res.round(4).to_csv(out / "results.csv", index=False)

    summary = (res.groupby(["floor", "fit"])
               .agg(val_macro_f1=("val_macro_f1", "mean"), worst_home=("val_macro_f1", "min"),
                    val_accuracy=("val_accuracy", "mean")).round(3))
    print(f"Floor baselines on {schema['name']}: validation, mean over {res['home'].nunique()} homes\n")
    print(summary.to_string())

    trained = trained_systems(schema["name"])
    if trained:
        tod = summary.loc[("time_of_day", "local"), "val_macro_f1"]
        print("\nTrained systems at their selected settings (validation, mean over homes and seeds):\n")
        for name, v in trained.items():
            print(f"  {name:<22} {v:.3f}   ({v - tod:+.3f} over the local time-of-day floor)")
    print("\nAccuracy is shown because a floor can look good on it while macro-F1 stays low: "
          "predicting the common activity is often right but misses every rare one.")
    print(f"Written to {out / 'results.csv'}")


if __name__ == "__main__":
    main()
