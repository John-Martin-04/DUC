"""Pick the setting per system by mean validation macro-F1, with the protocol's tie rule, and write
results/tuning/best.json.

Tie rule (PROTOCOL.md): a gap smaller than the standard deviation across seeds is a tie, and a tie
keeps the default. Here the gap between the best setting and the default is compared with the larger
of the two seed sds. Defaults: for the baselines, the code defaults (pipelinev2/settings.py: learning
rate 0.001, batch 128); for federated, the setting chosen from the first grid (client lr 0.05,
5 local epochs, mu 0), which the later lr 0.1 edge check was run against.

The result is compared with the selected settings recorded in PROTOCOL.md, and any difference is
printed as a warning to resolve before the test run.

Reads only validation columns (val_macro_f1). Test scores are never used here.
Run after tune_baselines.sh and tune_fed.sh: python select_best.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parent.parent / "results"
OUT = RESULTS / "tuning"
DEFAULTS = {"local": "lr0.001_bs128", "central": "lr0.001_bs128", "finetune": "lr0.001_bs128",
            "federated": "lr0.05_ep5_mu0.0"}
PROTOCOL = {"local": "lr0.001_bs128", "central": "lr0.001_bs128", "finetune": "lr0.001_bs128",
            "federated": "lr0.05_ep5_mu0.0"}           # selected settings table in PROTOCOL.md


def baseline_rows() -> list[dict]:
    rows = []
    for f in RESULTS.glob("baselines/cap60_noother_ctx_lr*_bs*/results.csv"):
        cfg = f.parent.name.split("_lr", 1)[1]              # e.g. 0.001_bs128
        d = pd.read_csv(f)
        if "val_macro_f1" not in d:
            continue
        per_seed = d.groupby(["setup", "seed"])["val_macro_f1"].mean().reset_index()
        for setup, g in per_seed.groupby("setup"):
            rows.append(dict(system=setup, config=f"lr{cfg}", val=g["val_macro_f1"].mean(),
                             sd=g["val_macro_f1"].std(ddof=1), seeds=len(g)))
    return rows


def federated_rows() -> list[dict]:
    rows = []
    for f in RESULTS.glob("harness/tune_fed_*_s*/metrics.csv"):
        name = f.parent.name
        cfg = re.sub(r"_s\d+$", "", name)[len("tune_fed_"):]
        m = pd.read_csv(f, usecols=["round", "home", "val_macro_f1"])
        last = m[m["round"] == m["round"].max()]            # the final model, after all rounds
        v = last["val_macro_f1"].dropna()
        if not v.empty:
            rows.append(dict(config=cfg, val=v.mean()))
    if not rows:
        return []
    fed = pd.DataFrame(rows).groupby("config")["val"].agg(val="mean", sd=lambda s: s.std(ddof=1),
                                                          seeds="count").reset_index()
    fed.insert(0, "system", "federated")
    return fed.to_dict("records")


def choose(g: pd.DataFrame, system: str) -> dict:
    g = g.sort_values("val", ascending=False)
    top = g.iloc[0]
    out = dict(config=top["config"], val_mean_f1=float(top["val"]), sd=float(top["sd"]),
               seeds=int(top["seeds"]), raw_best=top["config"], tie_kept_default=False)
    ref = DEFAULTS.get(system)
    if ref in set(g["config"]) and ref != top["config"]:
        d = g[g["config"] == ref].iloc[0]
        if top["val"] - d["val"] < max(top["sd"], d["sd"]):
            out.update(config=ref, val_mean_f1=float(d["val"]), sd=float(d["sd"]), seeds=int(d["seeds"]),
                       tie_kept_default=True)
    return out


def main() -> None:
    rows = baseline_rows() + federated_rows()
    table = pd.DataFrame(rows)
    if table.empty:
        raise SystemExit("no validation results found: run tune_baselines.sh and tune_fed.sh first")
    table = table.sort_values(["system", "val"], ascending=[True, False]).round(4)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "validation_summary.csv", index=False)
    print(table.to_string(index=False))

    best = {system: choose(g, system) for system, g in table.groupby("system")}
    (OUT / "best.json").write_text(json.dumps(best, indent=2))
    print(f"\nselected per system (tie rule applied), written to {OUT / 'best.json'}")
    for system, b in best.items():
        note = f" (tie with {b['raw_best']}: default kept)" if b["tie_kept_default"] else ""
        print(f"  {system:<10} {b['config']:<20} {b['val_mean_f1']:.4f} ± {b['sd']:.4f}{note}")
        if b["seeds"] < 5:
            print(f"  warning: {system} {b['config']} has {b['seeds']} seed(s), expected 5")
        if system in PROTOCOL and b["config"] != PROTOCOL[system]:
            print(f"  WARNING: {system} differs from PROTOCOL.md ({PROTOCOL[system]}): resolve before the test run")


if __name__ == "__main__":
    main()
