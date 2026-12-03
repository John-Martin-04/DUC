"""Convergence and communication from existing harness runs (no new runs).

Reads only validation columns (val_macro_f1) and the traffic counters in rounds.csv.
Test scores are never read here.

Convergence (proposed measure, still provisional until written into PROTOCOL.md):
  rounds until a 3-round trailing moving average of mean validation macro-F1 reaches 95% of the
  run's own final score (round 61, the final shared model). Round r shows the model after r - 1
  training rounds, so the count is r - 1. Comparable across levels with different home sets.

Communication (proposed boundary, provisional):
  federated  model bytes down (to every online home) and up (updates received), training rounds only;
             score messages and MQTT/TCP overhead are not counted. Given for all 60 rounds and up to
             the convergence round.
  central    one upload of the same homes' training and validation windows (what central training
             uses), as float32 model inputs plus a 2-byte label, and as the compressed parquet share.

Writes results/tuning/convergence.csv and results/tuning/communication.csv.
Run from harnessv2: python convergence_comm_report.py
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
DATA = REPO / "data" / "processed" / "cap60_noother_ctx"
SHARE, MA = 0.95, 3
SUBSETS = OUT / "client_subsets.json"


def levels() -> list[tuple[str, str, list[str] | None]]:
    lv = [("28 homes, all available (reference)", "ft_ep5_div3", None),
          ("50% participation", "pilot_part50", None),
          ("20% dropout", "pilot_drop20", None), ("40% dropout", "pilot_drop40", None),
          ("60% dropout", "pilot_drop60", None), ("80% dropout", "pilot_drop80", None)]
    if SUBSETS.exists():
        sub = json.loads(SUBSETS.read_text())
        lv += [(f"{k} homes", f"rq2_clients{k}", sub[str(k)]) for k in (5, 10, 20)]
    return lv


def runs(prefix: str) -> list[Path]:
    return [d for d in sorted(RESULTS.glob(f"harness/{prefix}_s*"))
            if re.fullmatch(rf"{re.escape(prefix)}_s\d+", d.name)
            and (d / "metrics.csv").exists() and (d / "rounds.csv").exists()]


def one_run(d: Path, homes: list[str] | None) -> dict | None:
    m = pd.read_csv(d / "metrics.csv", usecols=["round", "home", "val_macro_f1"])
    if m["round"].max() < 61:
        return None
    if homes:
        m = m[m["home"].isin(homes)]
    curve = m[m["round"] <= 61].groupby("round")["val_macro_f1"].mean()
    final = float(curve.loc[61])
    smooth = curve.rolling(MA).mean()
    hit = smooth[smooth >= SHARE * final]
    rounds_to = int(hit.index[0]) - 1 if len(hit) else np.nan
    r = pd.read_csv(d / "rounds.csv")
    r = r[pd.to_numeric(r["round"], errors="coerce") <= 60].copy()
    r["mb"] = (r["down_bytes"] + r["up_bytes"]) / 1e6
    secs = pd.to_numeric(r["seconds"], errors="coerce")
    upto = r["round"] <= rounds_to if not np.isnan(rounds_to) else r["round"] < 0
    return dict(homes=m.loc[m["round"] == 61, "home"].nunique(), final=final, target=SHARE * final,
                rounds_to=rounds_to, seconds_to=float(secs[upto].sum()) if upto.any() else np.nan,
                mb_round=float(r["mb"].mean()), mb_60=float(r["mb"].sum()),
                mb_to=float(r.loc[upto, "mb"].sum()) if upto.any() else np.nan,
                still_rising=bool(curve.loc[52:61].mean() - curve.loc[42:51].mean() > 0.005))


def central_upload(homes: list[str]) -> tuple[float, float]:
    """MB for one upload of these homes' train + validation windows: float32 inputs, and parquet share."""
    schema = json.loads((DATA / "schema.json").read_text())
    n_inputs = len(schema["features"]) + len(schema["time_features"])
    raw = comp = 0.0
    for h in homes:
        w = schema["windows"][h]
        used, total = w["train"] + w["val"], w["train"] + w["val"] + w["test"]
        raw += used * (4 * n_inputs + 2)
        f = DATA / f"{h}.parquet"
        if f.exists() and total:
            comp += f.stat().st_size * used / total
    return raw / 1e6, comp / 1e6


def fmt(v: list[float], nd: int = 1) -> str:
    s = pd.Series(v, dtype=float).dropna()
    if s.empty:
        return "—"
    return f"{s.mean():.{nd}f}" + (f" ± {s.std(ddof=1):.{nd}f}" if len(s) > 1 else "")


def main() -> None:
    schema = json.loads((DATA / "schema.json").read_text())
    rows, comm, raw = [], [], []
    for label, prefix, homes in levels():
        res = [x for x in (one_run(d, homes) for d in runs(prefix)) if x]
        if not res:
            continue
        col = lambda k: [x[k] for x in res]
        never = sum(np.isnan(x["rounds_to"]) for x in res)
        rising = sum(x["still_rising"] for x in res)
        rows.append({"level": label, "seeds": len(res), "final": fmt(col("final"), 3),
                     "rounds to 95% of final": fmt(col("rounds_to")) + (f" ({never} never)" if never else ""),
                     "seconds to it": fmt(col("seconds_to"), 0),
                     "still rising at 60": f"{rising} of {len(res)}" if rising else "no"})
        up_raw, up_comp = central_upload(homes or schema["homes"])
        comm.append({"level": label, "MB per round": fmt(col("mb_round"), 2),
                     "MB to 95%": fmt(col("mb_to"), 0), "MB for 60 rounds": fmt(col("mb_60"), 0),
                     "central upload, float32": f"{up_raw:.0f}", "central upload, parquet": f"{up_comp:.0f}"})
        raw += [{"level": label, "run": i, **x, "central_mb_float32": up_raw, "central_mb_parquet": up_comp}
                for i, x in enumerate(res)]

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(raw).round(4).to_csv(OUT / "convergence.csv", index=False)
    pd.DataFrame(comm).to_csv(OUT / "communication.csv", index=False)
    print(f"Convergence: rounds until the {MA}-round moving average of validation macro-F1 reaches "
          f"{SHARE:.0%} of the run's own final score (mean ± sd over seeds)\n")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n'still rising' = last 10 rounds average more than 0.005 above the 10 before; "
          "then the run's final is understated and so is its count.")
    print("\nCommunication: federated model traffic (down + up, training rounds only) against one central "
          "upload of the same homes' training and validation windows (MB)\n")
    print(pd.DataFrame(comm).to_string(index=False))
    print("\nProvisional boundary: score messages and protocol overhead are not counted; the final model's "
          "delivery to each home adds one more download.")
    print(f"Written to {OUT}: convergence.csv, communication.csv")


if __name__ == "__main__":
    main()
