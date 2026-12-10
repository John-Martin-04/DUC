"""RQ2 data-distribution pilot: how the way data is split across clients changes FedAvg.

Levels (results/sim/<prefix>_<level>_s<seed>), against the natural household split
(results/sim/sim_household_s<seed>, the equivalence-check runs at the same settings):
  household  one client per real home
  iid        pooled and dealt evenly        dir1 / dir0.1  Dirichlet label skew, alpha 1.0 / 0.1
  unequal    IID labels, unequal sizes

For each level: the final shared model's validation macro-F1 on the 28 real homes (mean over homes,
mean ± sd over seeds), its worst home, rounds to 95% of the run's own final score (3-round moving
average, as in PROTOCOL.md), whether it is still rising at the end, and what the clients look like
(size range, classes per client, share of the largest class). Household also shows fine-tuning.

Reads only validation columns. Test scores are for the RQ2 main runs after the freeze.
Writes results/sim/pilot_summary.csv. Run from DUC/simulator: python sim_report.py
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent.parent / "results" / "sim"
SHARE, MA = 0.95, 3
LEVELS = [("household (natural)", "sim_household"), ("IID", "{p}_iid"), ("Dirichlet 1.0", "{p}_dir1"),
          ("Dirichlet 0.1", "{p}_dir0.1"), ("Unequal volumes", "{p}_unequal")]


def runs(prefix: str) -> list[Path]:
    return [d for d in sorted(RESULTS.glob(f"{prefix}_s*"))
            if re.fullmatch(rf"{re.escape(prefix)}_s\d+", d.name) and (d / "metrics.csv").exists()]


def one(d: Path) -> dict | None:
    sc = json.loads((d / "scenario.json").read_text())
    final = int(sc["rounds"]) + 1
    m = pd.read_csv(d / "metrics.csv", usecols=["round", "home", "val_macro_f1"])
    if m["round"].max() < final:
        return None
    curve = m[m["round"] <= final].groupby("round")["val_macro_f1"].mean()
    hit = curve.rolling(MA).mean()
    hit = hit[hit >= SHARE * curve.loc[final]]
    last = m[m["round"] == final]
    ft = m[m["round"] == final + 1]["val_macro_f1"]
    c = pd.read_csv(d / "clients.csv")
    window = max(1, int(sc["rounds"]) // 6)
    return dict(final=curve.loc[final], worst=last["val_macro_f1"].min(),
                ft=ft.mean() if len(ft) else np.nan,
                rounds_to=int(hit.index[0]) - 1 if len(hit) else np.nan,
                rising=bool(curve.iloc[-window:].mean() - curve.iloc[-2 * window:-window].mean() > 0.005),
                size_min=c["n_train"].min(), size_max=c["n_train"].max(),
                classes=c["classes_present"].mean(), top=c["largest_class_share"].mean())


def fmt(v: pd.Series, nd: int = 3) -> str:
    v = v.dropna()
    if v.empty:
        return "—"
    return f"{v.mean():.{nd}f}" + (f" ± {v.std(ddof=1):.{nd}f}" if len(v) > 1 else "")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", default="sim_pilot")
    args = ap.parse_args()
    rows, raw = [], []
    for label, pattern in LEVELS:
        res = [r for r in (one(d) for d in runs(pattern.format(p=args.prefix))) if r]
        if not res:
            continue
        df = pd.DataFrame(res)
        raw += [dict(level=label, **r) for r in res]
        rows.append({"level": label, "seeds": len(df), "final shared model": fmt(df["final"]),
                     "worst home": fmt(df["worst"]), "+ fine-tuning": fmt(df["ft"]),
                     "rounds to 95%": fmt(df["rounds_to"], 1),
                     "still rising": f"{int(df['rising'].sum())} of {len(df)}" if df["rising"].any() else "no",
                     "client size": f"{int(df['size_min'].min())}–{int(df['size_max'].max())}",
                     "classes per client": f"{df['classes'].mean():.1f}",
                     "largest class share": f"{df['top'].mean():.2f}"})
    if not rows:
        raise SystemExit("no finished simulator runs found")
    print("RQ2 data distribution, simulator pilot: validation macro-F1 on the 28 real homes "
          "(mean over homes, mean ± sd over seeds)\n")
    show = pd.DataFrame(rows)
    print(show[["level", "seeds", "final shared model", "worst home", "+ fine-tuning", "rounds to 95%",
                "still rising"]].to_string(index=False))
    print("\nWhat the clients look like (28 clients; mean over seeds)\n")
    print(show[["level", "client size", "classes per client", "largest class share"]].to_string(index=False))
    print("\nSynthetic clients mix homes, so they get no fine-tuning (DECISIONS.md, 9 Dec). 'Still rising' = "
          "the last sixth of rounds averages more than 0.005 above the sixth before.")
    pd.DataFrame(raw).round(4).to_csv(RESULTS / "pilot_summary.csv", index=False)
    print(f"Written to {RESULTS / 'pilot_summary.csv'}")


if __name__ == "__main__":
    main()
