"""Equivalence check: does the simulator compute what the harness computes?

Compares the simulator's household runs (results/sim/sim_household_s<seed>) with harness runs at the
same settings (results/harness/ft_ep5_div3_s<seed> by default), seed by seed.

Pass rule (PROTOCOL.md, Environments): the five-seed mean validation macro-F1 of the final shared
model (round rounds + 1) agrees within 0.005. Also shown, for information: after fine-tuning (round
rounds + 2) and the largest gap between the two mean learning curves.

Reads only validation columns (val_macro_f1). Exit code 0 on pass, 1 otherwise.
Run from DUC/simulator after sim_check.sh has made the runs: python sim_check.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parent.parent / "results"
TOL = 0.005
SETTINGS = ("client_lr", "local_epochs", "mu", "batch_size", "rounds", "personalise_epochs", "personalise_div")


def load(run: Path) -> tuple[pd.DataFrame, dict] | None:
    if not (run / "metrics.csv").exists():
        return None
    m = pd.read_csv(run / "metrics.csv", usecols=["round", "home", "val_macro_f1"])
    sc = json.loads((run / "scenario.json").read_text()) if (run / "scenario.json").exists() else {}
    return m, sc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", default="ft_ep5_div3", help="harness run prefix to compare with")
    ap.add_argument("--sim", default="sim_household", help="simulator run prefix")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = ap.parse_args()

    rows, curves, notes = [], [], []
    for s in args.seeds:
        h, m = load(RESULTS / "harness" / f"{args.ref}_s{s}"), load(RESULTS / "sim" / f"{args.sim}_s{s}")
        if h is None or m is None:
            notes.append(f"seed {s}: missing {'harness' if h is None else 'simulator'} run")
            continue
        (hm, hsc), (sm, ssc) = h, m
        for k in SETTINGS:
            if k in hsc and k in ssc and hsc[k] != ssc[k]:
                notes.append(f"seed {s}: {k} differs (harness {hsc[k]!r}, simulator {ssc[k]!r})")
        final = int(ssc.get("rounds", 60)) + 1
        mean = lambda d, r: d.loc[d["round"] == r, "val_macro_f1"].mean()
        rows.append({"seed": s, "harness final": mean(hm, final), "simulator final": mean(sm, final),
                     "harness + FT": mean(hm, final + 1), "simulator + FT": mean(sm, final + 1)})
        hc = hm[hm["round"] <= final].groupby("round")["val_macro_f1"].mean()
        sc_ = sm[sm["round"] <= final].groupby("round")["val_macro_f1"].mean()
        curves.append((sc_ - hc).dropna())

    if not rows:
        print("\n".join(notes) or "no runs found")
        sys.exit(1)
    t = pd.DataFrame(rows).set_index("seed")
    print("Simulator against harness: validation macro-F1, mean over homes\n")
    print(t.round(4).to_string())
    d_final = t["simulator final"].mean() - t["harness final"].mean()
    d_ft = t["simulator + FT"].mean() - t["harness + FT"].mean()
    gap = pd.concat(curves, axis=1).mean(axis=1).abs().max() if curves else float("nan")
    print(f"\nMean over {len(t)} seeds: harness {t['harness final'].mean():.4f}, simulator "
          f"{t['simulator final'].mean():.4f}, difference {d_final:+.4f} (tolerance {TOL})")
    print(f"After fine-tuning: harness {t['harness + FT'].mean():.4f}, simulator {t['simulator + FT'].mean():.4f}, "
          f"difference {d_ft:+.4f}")
    print(f"Largest gap between the mean learning curves, any round: {gap:.4f}")
    for n in notes:
        print(f"NOTE: {n}")
    ok = abs(d_final) <= TOL and len(t) == len(args.seeds)
    print("\nPASS: the simulator can be used for RQ2." if ok else
          "\nFAIL: the simulator is not yet trusted (difference above tolerance or seeds missing).")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
