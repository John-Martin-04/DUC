"""Validation tables for the two open choices: context length, and federated batch size.

Reads only validation columns (val_macro_f1). Test scores are never read here.
Each cell is the mean over seeds of the per-seed mean across homes, with the
standard deviation across seeds and the number of seeds found.
Writes results/tuning/validation_context.csv and validation_batch.csv.
Run after tonight_validation.sh (it calls this at the end): python validation_report.py
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parent.parent / "results"
OUT = RESULTS / "tuning"

# Selected settings per baseline system (results/tuning/best.json): learning rate 0.001,
# batch 64 for local and fine-tuned, batch 128 for central.
BASE_BS = {"local": 64, "finetune": 64, "central": 128}
CONTEXTS = [("5 min", "cap60_noother_ctx5", "val_ctx5"),
            ("15 min", "cap60_noother_ctx15", "val_ctx15"),
            ("5 + 15 min (default)", "cap60_noother_ctx", "tune_fed_lr0.05_ep5_mu0.0")]


def cell(per_seed: pd.Series) -> dict:
    return dict(mean=per_seed.mean(), std=per_seed.std(ddof=1) if len(per_seed) > 1 else float("nan"),
                seeds=len(per_seed))


def federated(prefix: str, last_round: int = 61) -> dict:
    """Validation macro-F1 of the runs results/harness/<prefix>_s<seed>/ at their last round:
    61 = the final shared model, 62 = after per-home fine-tuning."""
    vals = []
    for f in sorted(RESULTS.glob(f"harness/{prefix}_s*/metrics.csv")):
        if not re.fullmatch(rf"{re.escape(prefix)}_s\d+", f.parent.name):
            continue
        m = pd.read_csv(f)
        if m["round"].max() < last_round:  # not finished
            continue
        v = m.loc[m["round"] == m["round"].max(), "val_macro_f1"].dropna()
        if len(v):
            vals.append(v.mean())
    return cell(pd.Series(vals, dtype=float))


def baseline(dataset: str, system: str) -> dict:
    f = RESULTS / "baselines" / f"{dataset}_lr0.001_bs{BASE_BS[system]}" / "results.csv"
    if not f.exists():
        return cell(pd.Series([], dtype=float))
    d = pd.read_csv(f)
    d = d[d["setup"] == system]
    if d.empty or "val_macro_f1" not in d:
        return cell(pd.Series([], dtype=float))
    return cell(d.groupby("seed")["val_macro_f1"].mean())


def fmt(c: dict) -> str:
    if not c["seeds"]:
        return "missing"
    sd = "" if pd.isna(c["std"]) else f" ± {c['std']:.3f}"
    warn = "" if c["seeds"] == 5 else f" ({c['seeds']} seeds)"
    return f"{c['mean']:.3f}{sd}{warn}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    systems = ["federated", "local", "central", "finetune"]

    rows, raw = [], []
    for label, ds, fed_prefix in CONTEXTS:
        cells = {"federated": federated(fed_prefix)}
        cells.update({s: baseline(ds, s) for s in systems[1:]})
        rows.append({"context": label, **{s: fmt(cells[s]) for s in systems}})
        raw += [{"context": label, "system": s, **cells[s]} for s in systems]
    ctx = pd.DataFrame(rows)
    pd.DataFrame(raw).round(4).to_csv(OUT / "validation_context.csv", index=False)
    print("Context length: validation macro-F1, mean ± sd over seeds\n")
    print(ctx.to_string(index=False))

    brows, braw = [], []
    for bs, prefix in [(32, "tune_fedbs_bs32"), (64, "tune_fedbs_bs64"), (128, "tune_fed_lr0.05_ep5_mu0.0")]:
        c = federated(prefix)
        brows.append({"batch": bs, "federated": fmt(c)})
        braw.append({"batch": bs, **c})
    print("\nFederated batch size (lr 0.05, 5 local epochs, mu 0, default context): validation macro-F1\n")
    print(pd.DataFrame(brows).to_string(index=False))
    pd.DataFrame(braw).round(4).to_csv(OUT / "validation_batch.csv", index=False)

    frows, fraw = [], []
    ft = [("none (plain FedAvg)", "-", "tune_fed_lr0.05_ep5_mu0.0", 61)]
    ft += [(f"{ep}", f"{div:g}", f"ft_ep{ep}_div{div}", 62) for ep in (1, 5) for div in (1, 3)]
    for ep, div, prefix, last in ft:
        c = federated(prefix, last)
        frows.append({"fine-tune epochs": ep, "lr divided by": div, "validation": fmt(c)})
        fraw.append({"epochs": ep, "lr_div": div, **c})
    if any(r["seeds"] for r in fraw[1:]):
        print("\nFederated + per-home fine-tuning (from the default FedAvg runs): validation macro-F1\n")
        print(pd.DataFrame(frows).to_string(index=False))
        pd.DataFrame(fraw).round(4).to_csv(OUT / "validation_finetune.csv", index=False)
        print("For comparison: fine-tuned baseline (central model, then each home; lr 0.001, batch 64) "
              f"{fmt(baseline('cap60_noother_ctx', 'finetune'))}, local {fmt(baseline('cap60_noother_ctx', 'local'))}")
    print(f"\nWritten to {OUT}: validation_context.csv, validation_batch.csv"
          + (", validation_finetune.csv" if any(r["seeds"] for r in fraw[1:]) else ""))
    print("Pick the highest mean per column; a gap smaller than the sd is a tie (keep the default).")


if __name__ == "__main__":
    main()
