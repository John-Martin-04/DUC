"""RQ2, persistent non-participation: how well the federation serves homes that never trained.

For 3, 7 and 14 held-out homes (results/tuning/holdout_sets.json; runs rq2_holdout<k>_s<seed>):
  held-out homes   the shared model they never trained (round 61, a new resident with no labels), and
                   after fine-tuning it on their own training period (round 62); compared with the
                   same homes when they do train (ft_ep5_div3, same seed) and with their local models
  training homes   whether losing k homes changes the shared and fine-tuned scores of the rest

Reads only validation columns (val_macro_f1). Test scores are never read here.
Means over homes, then over seeds (± sd over seeds). Paired differences are by seed.
Writes results/tuning/holdout_summary.csv and results/tuning/holdout_perhome.csv.
Run after tonight_rq2_holdout.sh (it calls this at the end): python holdout_report.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parent.parent / "results"
OUT = RESULTS / "tuning"
REF = "ft_ep5_div3"
LOCAL = RESULTS / "baselines" / "cap60_noother_ctx_lr0.001_bs128" / "results.csv"


def runs(prefix: str) -> dict[int, pd.DataFrame]:
    out = {}
    for d in sorted(RESULTS.glob(f"harness/{prefix}_s*")):
        m = re.fullmatch(rf"{re.escape(prefix)}_s(\d+)", d.name)
        if m and (d / "metrics.csv").exists():
            df = pd.read_csv(d / "metrics.csv", usecols=["round", "home", "val_macro_f1"])
            if df["round"].max() >= 62:
                out[int(m.group(1))] = df
    return out


def at(df: pd.DataFrame, rnd: int, homes: list[str]) -> pd.Series:
    """Per-home validation macro-F1 at a round, for these homes."""
    d = df[(df["round"] == rnd) & df["home"].isin(homes)]
    return d.set_index("home")["val_macro_f1"]


def fmt(s: pd.Series, nd: int = 3, sign: bool = False) -> str:
    s = s.dropna()
    if s.empty:
        return "—"
    m = f"{s.mean():+.{nd}f}" if sign else f"{s.mean():.{nd}f}"
    return m + (f" ± {s.std(ddof=1):.{nd}f}" if len(s) > 1 else "")


def main() -> None:
    sets = json.loads((OUT / "holdout_sets.json").read_text())
    every = sorted(sets["order"])
    ref = runs(REF)
    local = pd.Series(dtype=float)
    if LOCAL.exists():
        d = pd.read_csv(LOCAL, usecols=["setup", "seed", "home", "val_macro_f1"])
        local = d[d["setup"] == "local"].groupby("home")["val_macro_f1"].mean()
    held_rows, train_rows, paired_rows, perhome = [], [], [], []
    for k in (3, 7, 14):
        held = sets[str(k)]
        trained = [h for h in every if h not in held]
        res = runs(f"rq2_holdout{k}")
        seeds = sorted(set(res) & set(ref))
        if not seeds:
            continue
        per_seed = pd.DataFrame([{
            "seed": s,
            "held_shared": at(res[s], 61, held).mean(), "held_ft": at(res[s], 62, held).mean(),
            "part_shared": at(ref[s], 61, held).mean(), "part_ft": at(ref[s], 62, held).mean(),
            "tr_shared": at(res[s], 61, trained).mean(), "tr_ft": at(res[s], 62, trained).mean(),
            "ref_shared": at(ref[s], 61, trained).mean(), "ref_ft": at(ref[s], 62, trained).mean(),
            "n_held_scored": at(res[s], 62, held).size} for s in seeds])
        loc = local.reindex(held).mean() if len(local) else float("nan")
        held_rows.append({"held out": k, "seeds": len(seeds),
                          "shared model, never trained": fmt(per_seed["held_shared"]),
                          "+ fine-tuning": fmt(per_seed["held_ft"]),
                          "same homes training: shared": fmt(per_seed["part_shared"]),
                          "+ fine-tuning ": fmt(per_seed["part_ft"]),
                          "local": "—" if pd.isna(loc) else f"{loc:.3f}"})
        train_rows.append({"held out": k, "training homes": len(trained),
                           "shared": fmt(per_seed["tr_shared"]), "+ fine-tuning": fmt(per_seed["tr_ft"]),
                           "with all 28 training: shared": fmt(per_seed["ref_shared"]),
                           "+ fine-tuning ": fmt(per_seed["ref_ft"])})
        paired_rows.append({"held out": k,
                            "held-out, shared: never trained − training": fmt(per_seed["held_shared"] - per_seed["part_shared"], sign=True),
                            "held-out, fine-tuned: never trained − training": fmt(per_seed["held_ft"] - per_seed["part_ft"], sign=True),
                            "held-out, fine-tuned − local": "—" if pd.isna(loc) else fmt(per_seed["held_ft"] - loc, sign=True),
                            "training homes, fine-tuned − reference": fmt(per_seed["tr_ft"] - per_seed["ref_ft"], sign=True)})
        if (per_seed["n_held_scored"] < len(held)).any():
            print(f"note: {k} held out: some held-out homes did not report after fine-tuning in some seeds")
        for h in held:
            row = {"held_out_level": k, "home": h}
            for name, src, rnd in [("held_shared", res, 61), ("held_ft", res, 62),
                                   ("part_shared", ref, 61), ("part_ft", ref, 62)]:
                row[name] = pd.Series([at(src[s], rnd, [h]).mean() for s in seeds]).mean()
            row["local"] = local.get(h, float("nan"))
            perhome.append(row)

    if not held_rows:
        raise SystemExit("no finished rq2_holdout runs with matching ft_ep5_div3 seeds found")
    print("Persistent non-participation: validation macro-F1, mean over homes, mean ± sd over seeds\n")
    print("Held-out homes (never train; scored with the shared model, then after fine-tuning on their own data)\n")
    print(pd.DataFrame(held_rows).to_string(index=False))
    print("\nTraining homes (does losing k homes change the rest?)\n")
    print(pd.DataFrame(train_rows).to_string(index=False))
    print("\nPaired by seed\n")
    print(pd.DataFrame(paired_rows).to_string(index=False))
    ph = pd.DataFrame(perhome).round(4)
    print("\nPer held-out home (mean over seeds)\n")
    print(ph.to_string(index=False))
    print("\n'Never trained' at round 61 is the new-resident case with no labels; round 62 adds the home's "
          "whole training period. Fewer labelled days: labels_curve.py on these runs' checkpoints.")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(held_rows).merge(pd.DataFrame(train_rows), on="held out").to_csv(OUT / "holdout_summary.csv", index=False)
    ph.to_csv(OUT / "holdout_perhome.csv", index=False)
    print(f"Written to {OUT}: holdout_summary.csv, holdout_perhome.csv")


if __name__ == "__main__":
    main()
