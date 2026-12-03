"""Experiment 9: per-home breakdown of federated + fine-tuning against local, on validation.

Reads only validation columns (val_macro_f1). Test scores are never read here.

For each home: validation macro-F1 of local, central, central fine-tuned, FedAvg (round 61, the
final shared model) and FedAvg + fine-tuning (round 62), each averaged over its five seeds, next to
the home's number of training windows. The plan expects homes with little data to gain most.

A home's gain counts as a tie when it is smaller than the larger of the two seed spreads
(sd over seeds of local and of FedAvg + fine-tuning): the protocol's tie rule, applied per home.

Writes results/tuning/perhome_breakdown.csv and, if matplotlib is installed, perhome_gain.png.
Run from harnessv2: python perhome_report.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
OUT = RESULTS / "tuning"
SCHEMA = REPO / "data" / "processed" / "cap60_noother_ctx" / "schema.json"
BASE = RESULTS / "baselines"
# Selected settings (PROTOCOL.md): learning rate 0.001, batch 128 for local, central and fine-tuned
# (batch 64 tied for local and fine-tuned, so the tie rule kept the default 128; 3 Dec).
BASELINES = {"local": ("cap60_noother_ctx_lr0.001_bs128", "local"),
             "central": ("cap60_noother_ctx_lr0.001_bs128", "central"),
             "central_ft": ("cap60_noother_ctx_lr0.001_bs128", "finetune")}
FED_PREFIX = "ft_ep5_div3"            # FedAvg at the selected settings, then 5 epochs per home at lr / 3
COLS = ["round", "home", "val_macro_f1"]


def baseline(folder: str, setup: str) -> pd.DataFrame:
    """Home x seed table of validation macro-F1 for one baseline system."""
    f = BASE / folder / "results.csv"
    if not f.exists():
        print(f"missing: {f}")
        return pd.DataFrame()
    d = pd.read_csv(f, usecols=["setup", "seed", "home", "val_macro_f1"])
    d = d[d["setup"] == setup]
    return d.pivot_table(index="home", columns="seed", values="val_macro_f1")


def federated(rnd: int) -> pd.DataFrame:
    """Home x seed table for the FedAvg + fine-tuning runs at round 61 (shared) or 62 (fine-tuned)."""
    cols = {}
    for d in sorted(RESULTS.glob(f"harness/{FED_PREFIX}_s*")):
        if not re.fullmatch(rf"{re.escape(FED_PREFIX)}_s\d+", d.name) or not (d / "metrics.csv").exists():
            continue
        m = pd.read_csv(d / "metrics.csv", usecols=COLS)
        if m["round"].max() < 62:                       # not finished
            continue
        cols[int(d.name.rsplit("_s", 1)[1])] = m[m["round"] == rnd].set_index("home")["val_macro_f1"]
    return pd.DataFrame(cols)


def spearman(a: pd.Series, b: pd.Series) -> float:
    ok = a.notna() & b.notna()
    return float(np.corrcoef(a[ok].rank(), b[ok].rank())[0, 1]) if ok.sum() > 2 else float("nan")


def main() -> None:
    schema = json.loads(SCHEMA.read_text())
    tables = {name: baseline(*src) for name, src in BASELINES.items()}
    tables["fedavg"] = federated(61)
    tables["fed_ft"] = federated(62)
    seeds = {k: v.shape[1] for k, v in tables.items()}
    if not len(tables["local"]) or not len(tables["fed_ft"]):
        raise SystemExit("need the local baseline and the ft_ep5_div3 runs; see the paths above")

    homes = sorted(schema["homes"])
    df = pd.DataFrame(index=pd.Index(homes, name="home"))
    df["train_windows"] = [schema["windows"][h]["train"] for h in homes]
    df["val_windows"] = [schema["windows"][h]["val"] for h in homes]
    for name, t in tables.items():
        df[name] = t.mean(axis=1).reindex(homes)
        df[f"{name}_sd"] = t.std(axis=1, ddof=1).reindex(homes)
    df["gain_vs_local"] = df["fed_ft"] - df["local"]
    df["gain_vs_central_ft"] = df["fed_ft"] - df["central_ft"]
    tie = df[["local_sd", "fed_ft_sd"]].max(axis=1)
    df["verdict"] = np.where(df["gain_vs_local"].abs() < tie, "tie",
                             np.where(df["gain_vs_local"] > 0, "gains", "loses"))
    df = df.sort_values("train_windows")

    OUT.mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(OUT / "perhome_breakdown.csv")

    show = df[["train_windows", "local", "fedavg", "fed_ft", "gain_vs_local", "verdict", "central_ft"]].copy()
    show.columns = ["train windows", "local", "FedAvg", "FedAvg + FT", "gain vs local", "verdict", "central FT"]
    print("Experiment 9: validation macro-F1 per home, mean over seeds, sorted by training windows\n")
    print(show.round(3).to_string())

    n = df["verdict"].value_counts()
    print(f"\nSeeds found: {seeds}")
    print(f"Means over homes (should match PROTOCOL.md): local {df['local'].mean():.3f}, "
          f"FedAvg {df['fedavg'].mean():.3f}, FedAvg + FT {df['fed_ft'].mean():.3f}, "
          f"central {df['central'].mean():.3f}, central FT {df['central_ft'].mean():.3f}")
    print(f"FedAvg + FT against local: {n.get('gains', 0)} homes gain, {n.get('tie', 0)} tie, "
          f"{n.get('loses', 0)} lose (tie = gap smaller than the larger seed sd)")
    med = df["train_windows"].median()
    small, large = df[df["train_windows"] <= med], df[df["train_windows"] > med]
    print(f"Smaller half (<= {med:.0f} training windows): mean gain {small['gain_vs_local'].mean():+.3f}, "
          f"{(small['verdict'] == 'gains').sum()} of {len(small)} gain")
    print(f"Larger half: mean gain {large['gain_vs_local'].mean():+.3f}, "
          f"{(large['verdict'] == 'gains').sum()} of {len(large)} gain")
    print(f"Spearman correlation, training windows vs gain: {spearman(df['train_windows'], df['gain_vs_local']):+.2f} "
          "(negative = smaller homes gain more, as the plan expects)")
    print(f"Spearman correlation, local score vs gain: {spearman(df['local'], df['gain_vs_local']):+.2f} "
          "(negative = homes with weak local models gain more)")
    worst = {k: f"{df[k].idxmin()} {df[k].min():.3f}" for k in ["local", "fedavg", "fed_ft", "central_ft"]}
    print("Worst home per system: " + ", ".join(f"{k} {v}" for k, v in worst.items()))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"\nWritten to {OUT / 'perhome_breakdown.csv'} (matplotlib not installed, no plot)")
        return
    colour = {"gains": "#2a7f62", "tie": "#8a8a8a", "loses": "#b5462f"}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for v, g in df.groupby("verdict"):
        ax.errorbar(g["train_windows"], g["gain_vs_local"], yerr=g[["local_sd", "fed_ft_sd"]].max(axis=1),
                    fmt="o", color=colour[v], label=f"{v} ({len(g)})", capsize=2, ms=5)
    for h, r in df.iterrows():
        ax.annotate(h, (r["train_windows"], r["gain_vs_local"]), fontsize=6, xytext=(3, 3),
                    textcoords="offset points", color="#444444")
    ax.axhline(0, color="#444444", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("training windows in the home (log scale)")
    ax.set_ylabel("FedAvg + FT minus local (validation macro-F1)")
    ax.set_title("Per-home gain from federated + fine-tuning over local training")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "perhome_gain.png", dpi=200)
    print(f"\nWritten to {OUT}: perhome_breakdown.csv, perhome_gain.png")


if __name__ == "__main__":
    main()
