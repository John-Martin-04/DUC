"""RQ2 client-count pilot: validation macro-F1, convergence and traffic for 5, 10, 20 and 28 homes.

Reads only validation columns (val_macro_f1). Test scores are never read here.
Round 61 is the final shared model after 60 rounds, round 62 is after per-home fine-tuning.
Each run is scored on its own homes, so the levels differ in which homes they average over too.
Two columns remove that: "vs local" compares with local models on the same homes, and "core 5"
scores only the 5 homes that every level contains (the subsets are nested).
28 homes = the existing ft_ep5_div3 runs. Subsets: results/tuning/client_subsets.json.
Run after tonight_rq2_clients.sh (it calls this at the end): python clients_report.py
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent.parent / "results"
OUT = RESULTS / "tuning"
LOCAL = RESULTS / "baselines" / "cap60_noother_ctx_lr0.001_bs64" / "results.csv"   # selected local setting


def runs(prefix: str) -> list[Path]:
    return [d for d in sorted(RESULTS.glob(f"harness/{prefix}_s*"))
            if re.fullmatch(rf"{re.escape(prefix)}_s\d+", d.name) and (d / "metrics.csv").exists()]


def one_run(d: Path, homes: list[str], core: list[str], target: float) -> dict | None:
    m = pd.read_csv(d / "metrics.csv")
    if m["round"].max() < 62:
        return None
    m = m[m["home"].isin(homes)]
    curve = m[m["round"] <= 61].groupby("round")["val_macro_f1"].mean()
    hit = curve[curve >= target]
    at = lambda rnd, hs: m.loc[(m["round"] == rnd) & m["home"].isin(hs), "val_macro_f1"].mean()
    r = pd.read_csv(d / "rounds.csv")
    r = r[r["round"] <= 60]
    return dict(homes=m.loc[m["round"] == 61, "home"].nunique(),
                final=at(61, homes), finetuned=at(62, homes),
                core_final=at(61, core), core_finetuned=at(62, core),
                rounds_to=int(hit.index[0]) - 1 if len(hit) else np.nan,
                mb_round=((r["down_bytes"] + r["up_bytes"]) / 1e6).mean(), round_s=r["seconds"].mean())


def local_scores(homes: list[str]) -> float:
    """Local models on the same homes: mean over homes per seed, then over seeds."""
    if not LOCAL.exists():
        return np.nan
    d = pd.read_csv(LOCAL)
    d = d[(d["setup"] == "local") & d["home"].isin(homes)]
    if d.empty:
        return np.nan
    return d.groupby("seed")["val_macro_f1"].mean().mean()


def fmt(vals: list[float], nd: int = 3) -> str:
    v = pd.Series(vals, dtype=float).dropna()
    if v.empty:
        return "—"
    sd = f" ± {v.std(ddof=1):.{nd}f}" if len(v) > 1 else ""
    return f"{v.mean():.{nd}f}{sd}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, default=0.597, help="rounds to this validation score (provisional)")
    args = ap.parse_args()
    sub = json.loads((OUT / "client_subsets.json").read_text())
    all_homes = sorted(sub["order"])
    core = sub["5"]
    levels = [(5, "rq2_clients5", sub["5"]), (10, "rq2_clients10", sub["10"]),
              (20, "rq2_clients20", sub["20"]), (28, "ft_ep5_div3", all_homes)]
    if LOCAL.exists() and "local" not in set(pd.read_csv(LOCAL, usecols=["setup"])["setup"]):
        print(f"note: no 'local' setup in {LOCAL}; the vs-local column stays empty")
    rows, raw = [], []
    for k, prefix, homes in levels:
        res = [x for x in (one_run(d, homes, core, args.target) for d in runs(prefix)) if x]
        col = lambda key: [x[key] for x in res]
        loc = local_scores(homes)
        missed = sum(np.isnan(x["rounds_to"]) for x in res)
        rows.append({"homes": k, "seeds": len(res),
                     "final": fmt(col("final")), "fine-tuned": fmt(col("finetuned")),
                     "local, same homes": "—" if np.isnan(loc) else f"{loc:.3f}",
                     "fine-tuned vs local": fmt([f - loc for f in col("finetuned")]),
                     "core 5: final": fmt(col("core_final")), "core 5: fine-tuned": fmt(col("core_finetuned")),
                     f"rounds to {args.target}": fmt(col("rounds_to"), 1) + (f" ({missed} never)" if missed else ""),
                     "MB per round": fmt(col("mb_round"), 2), "s per round": fmt(col("round_s"), 1)})
        raw += [{"homes": k, "run": i, "local_same_homes": loc, **x} for i, x in enumerate(res)]
    print("RQ2 client-count pilot: validation macro-F1, mean ± sd over seeds "
          f"(target {args.target}, provisional)\n")
    print(pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame(raw).round(4).to_csv(OUT / "pilot_clients.csv", index=False)
    print(f"\nCore 5 homes: {' '.join(core)}")
    print(f"Written to {OUT / 'pilot_clients.csv'}")


if __name__ == "__main__":
    main()
