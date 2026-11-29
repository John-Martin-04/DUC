"""RQ2 availability pilot: validation macro-F1 and rounds to a validation target, per level.

Reads only validation columns (val_macro_f1). Test scores are never read here.
Every home scores the shared model it receives at the start of each round, selected or not,
so round r shows the model after r - 1 training rounds; round 61 is the final model after 60,
and round 62 is after per-home fine-tuning.
The target (default 0.58) is provisional until the protocol fixes it: --target 0.58
Run after tonight_rq2_pilot.sh (it calls this at the end): python pilot_report.py
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent.parent / "results"
OUT = RESULTS / "tuning"
LEVELS = [("100% participation, 0% dropout (reference)", "ft_ep5_div3"),
          ("50% participation", "pilot_part50"),
          ("20% dropout (20 s deadline)", "pilot_drop20"),
          ("40% dropout (20 s deadline)", "pilot_drop40"),
          ("60% dropout (20 s deadline)", "pilot_drop60"),
          ("80% dropout (20 s deadline)", "pilot_drop80")]


def runs(prefix: str) -> list[Path]:
    return [d for d in sorted(RESULTS.glob(f"harness/{prefix}_s*"))
            if re.fullmatch(rf"{re.escape(prefix)}_s\d+", d.name) and (d / "metrics.csv").exists()]


def one_run(d: Path, target: float) -> dict | None:
    m = pd.read_csv(d / "metrics.csv")
    if m["round"].max() < 62:                       # needs the final model and the fine-tuning round
        return None
    curve = m[m["round"] <= 61].groupby("round")["val_macro_f1"].mean()
    hit = curve[curve >= target]
    r = pd.read_csv(d / "rounds.csv")
    r = r[r["round"] <= 60]
    rounds_to = int(hit.index[0]) - 1 if len(hit) else np.nan    # training rounds done before that score
    secs_to = float(r.loc[r["round"] <= rounds_to, "seconds"].sum()) if len(hit) else np.nan
    return dict(final=curve.loc[61], finetuned=m.loc[m["round"] == 62, "val_macro_f1"].mean(),
                rounds_to=rounds_to, secs_to=secs_to,
                updates=(r["updates"] / r["selected"]).mean(), round_s=r["seconds"].mean())


def fmt(vals: list[float], nd: int = 3) -> str:
    v = pd.Series(vals, dtype=float).dropna()
    if v.empty:
        return "—"
    sd = f" ± {v.std(ddof=1):.{nd}f}" if len(v) > 1 else ""
    return f"{v.mean():.{nd}f}{sd}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, default=0.58)
    args = ap.parse_args()
    rows, raw = [], []
    for label, prefix in LEVELS:
        res = [x for x in (one_run(d, args.target) for d in runs(prefix)) if x]
        col = lambda k: [x[k] for x in res]
        missed = sum(np.isnan(x["rounds_to"]) for x in res)
        rows.append({"level": label, "seeds": len(res),
                     "final model": fmt(col("final")), "fine-tuned": fmt(col("finetuned")),
                     f"rounds to {args.target}": fmt(col("rounds_to"), 1) + (f" ({missed} never)" if missed else ""),
                     "seconds to target": fmt(col("secs_to"), 0),
                     "updates received": fmt([100 * u for u in col("updates")], 0) + "%",
                     "s per round": fmt(col("round_s"), 1)})
        raw += [{"level": label, "run": i, **x} for i, x in enumerate(res)]
    print(f"RQ2 availability pilot: validation macro-F1, mean ± sd over seeds (target {args.target}, provisional)\n")
    print(pd.DataFrame(rows).to_string(index=False))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(raw).round(4).to_csv(OUT / "pilot_availability.csv", index=False)
    print(f"\nWritten to {OUT / 'pilot_availability.csv'}")
    print("Seconds depend on the 20 s deadline in the dropout runs: a dropped home makes the round wait for it.")


if __name__ == "__main__":
    main()
