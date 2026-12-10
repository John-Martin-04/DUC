"""Simulator pilot grid: data split x client count, after 60 and after 120 rounds.

Runs: results/sim/sim_grid_<split>_k<K>_s<seed> (sim_rq2_grid.sh). Each run has 120 rounds; its
round 61 is the final model of a 60-round run, so every table shows both horizons.

Scores: the final shared model's validation macro-F1 on all 28 real homes (mean over homes, mean ±
sd over seeds), comparable across splits. For household runs with fewer than 28 homes training, the
homes that did not train are new residents, so the table also gives the score on the training homes
("own homes") and after their fine-tuning. Rounds to 95% use the 3-round moving average against the
run's own final at that horizon (PROTOCOL.md). 'Still rising' = the last 10 rounds average more than
0.005 above the 10 before.

Also checks determinism: the 60-round view of the 28-client runs against the earlier 60-round runs
(sim_household_s*, sim_pilot_*_s*), which should match exactly.

Reads only validation columns. Writes results/sim/grid_summary.csv.
Run from DUC/simulator: python sim_grid_report.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent.parent / "results" / "sim"
SPLITS = [("household", "Household (real homes)"), ("iid", "IID"), ("dir1", "Dirichlet 1.0"),
          ("dir0.1", "Dirichlet 0.1"), ("unequal", "Unequal volumes")]
KS = [28, 20, 10, 5]
EARLIER = {"household": "sim_household", "iid": "sim_pilot_iid", "dir1": "sim_pilot_dir1",
           "dir0.1": "sim_pilot_dir0.1", "unequal": "sim_pilot_unequal"}
SHARE, MA, W = 0.95, 3, 10


def horizon(curve: pd.Series, final: int) -> dict:
    c = curve[curve.index <= final]
    target = SHARE * c.loc[final]
    hit = c.rolling(MA).mean()
    hit = hit[hit >= target]
    return dict(final=c.loc[final], rounds_to=int(hit.index[0]) - 1 if len(hit) else np.nan,
                rising=bool(c.iloc[-W:].mean() - c.iloc[-2 * W:-W].mean() > 0.005))


def one(d: Path, split: str, k: int, seed: int) -> dict | None:
    sc = json.loads((d / "scenario.json").read_text())
    rounds = int(sc["rounds"])
    m = pd.read_csv(d / "metrics.csv", usecols=["round", "home", "val_macro_f1"])
    if m["round"].max() < rounds + 1:
        return None
    curve = m.groupby("round")["val_macro_f1"].mean()
    row = dict(split=split, k=k, seed=seed, rounds=rounds)
    for tag, final in (("60", 61), (str(rounds), rounds + 1)):
        if final <= rounds + 1 and final > 2 * W:
            for key, v in horizon(curve, final).items():
                row[f"{key}_{tag}"] = v
    own = sc.get("homes")
    if split == "household" and own:
        mo = m[m["home"].isin(own)]
        oc = mo.groupby("round")["val_macro_f1"].mean()
        row[f"own_{rounds}"] = oc.loc[rounds + 1]
        if rounds >= 60:
            row["own_60"] = oc.loc[61]
    ft = m[m["round"] == rounds + 2]["val_macro_f1"]
    row["ft_end"] = ft.mean() if len(ft) else np.nan
    return row


def cell(df: pd.DataFrame, split: str, k: int, col: str, nd: int = 3) -> str:
    v = df[(df["split"] == split) & (df["k"] == k)][col].dropna() if col in df else pd.Series(dtype=float)
    if v.empty:
        return "—"
    return f"{v.mean():.{nd}f}" + (f" ± {v.std(ddof=1):.{nd}f}" if len(v) > 1 else "")


def table(df: pd.DataFrame, col: str, nd: int = 3, splits=SPLITS) -> pd.DataFrame:
    return pd.DataFrame({f"{k} clients": [cell(df, s, k, col, nd) for s, _ in splits] for k in KS},
                        index=[label for _, label in splits])


def main() -> None:
    rows = []
    for d in sorted(RESULTS.glob("sim_grid_*_k*_s*")):
        m = re.fullmatch(r"sim_grid_(.+)_k(\d+)_s(\d+)", d.name)
        if m and (d / "metrics.csv").exists():
            r = one(d, m.group(1), int(m.group(2)), int(m.group(3)))
            if r:
                rows.append(r)
    if not rows:
        raise SystemExit("no finished sim_grid runs found")
    df = pd.DataFrame(rows)
    long = str(int(df["rounds"].max()))
    print(f"Simulator grid: validation macro-F1 of the final shared model on all 28 real homes "
          f"(mean ± sd over seeds; {df.groupby(['split', 'k']).size().min()}–"
          f"{df.groupby(['split', 'k']).size().max()} seeds per cell)\n")
    for tag in ("60", long):
        print(f"After {tag} rounds\n")
        print(table(df, f"final_{tag}").to_string())
        print()
    for tag in ("60", long):
        print(f"Rounds to 95% of the run's own final, {tag}-round horizon\n")
        print(table(df, f"rounds_to_{tag}", 1).to_string())
        rising = df.groupby(["split", "k"])[f"rising_{tag}"].sum() if f"rising_{tag}" in df else pd.Series(dtype=float)
        if rising.any():
            print("still rising at the end: " + ", ".join(f"{s} k{k}: {int(n)}" for (s, k), n in rising.items() if n))
        print()
    hh = df[df["split"] == "household"]
    if len(hh):
        print("Household: the homes that trained (own homes), and after their fine-tuning\n")
        own = [("own_60", "own homes, 60 rounds"), (f"own_{long}", f"own homes, {long} rounds"),
               ("ft_end", f"after fine-tuning ({long} rounds)")]
        out = pd.DataFrame({f"{k} homes": [cell(hh, "household", k, c) if not (k == 28 and c.startswith("own")) else
                                           cell(hh, "household", k, c.replace("own", "final")) for c, _ in own]
                            for k in KS}, index=[label for _, label in own])
        print(out.to_string())
        print("\nWith fewer than 28 homes training, the all-28 score includes homes that never trained.\n")

    diffs = []
    for s, prefix in EARLIER.items():
        for seed in range(5):
            e, g = RESULTS / f"{prefix}_s{seed}" / "metrics.csv", RESULTS / f"sim_grid_{s}_k28_s{seed}" / "metrics.csv"
            if e.exists() and g.exists():
                a = pd.read_csv(e, usecols=["round", "val_macro_f1"]).query("round == 61")["val_macro_f1"].mean()
                b = pd.read_csv(g, usecols=["round", "val_macro_f1"]).query("round == 61")["val_macro_f1"].mean()
                diffs.append(abs(a - b))
    if diffs:
        print(f"Determinism: the 60-round view of {len(diffs)} 28-client runs against the earlier 60-round runs, "
              f"largest difference {max(diffs):.4f}")
    df.round(4).to_csv(RESULTS / "grid_summary.csv", index=False)
    print(f"Written to {RESULTS / 'grid_summary.csv'}")


if __name__ == "__main__":
    main()
