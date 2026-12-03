"""RQ1 test run: settings, checks and the report. Called by rq1_test_run.sh (repo root).

  python rq1_test.py preflight --data DS        print the settings; check the tag, uncommitted changes
                                                and the dataset; write results/test_run/manifest.json.
                                                Reads no scores.
  python rq1_test.py scenario --seed N --out F  write the federated scenario for seed N
  python rq1_test.py report --data DS           settings check, validation reproduction check, then the
                                                test scores. The only place in the repo that reads them.

The five systems, at the settings selected on validation (PROTOCOL.md):
  Local                  Adam, lr 0.001, batch 128, early stopping on validation loss
  Central                the same, on all homes' training windows pooled
  Central + fine-tuning  the central model, then per home at lr 0.001 / 3, early stopping
  FedAvg                 harness, 28 homes: client SGD lr 0.05, 5 local epochs, mu 0, batch 128, 60 rounds;
                         scored at round 61 (the final shared model)
  FedAvg + fine-tuning   the final FedAvg model, then per home: SGD lr 0.05 / 3, 5 epochs, batch 128;
                         scored at round 62
Seeds 0 to 4. Each system is retrained with the same seeds as in tuning.

Report (PROTOCOL.md, "Seeds and reporting"): mean ± sd over seeds, median and worst home, paired
differences by seed, the per-home distribution, and the acceptance target fixed before the test run.
Writes results/test_run/rq1_test_{summary,seeds,paired,perhome}.csv.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zlib
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import hconfig as H

S = H.S                                               # pipelinev2/settings.py
REPO = Path(__file__).resolve().parent.parent
RESULTS = S.RESULTS_DIR
OUT = RESULTS / "test_run"
FED_RUNS = H.RESULTS_DIR                              # results/harness

TAG = "rq1-test"
SEEDS = [0, 1, 2, 3, 4]
DATASET = "cap60_noother_ctx"
BASE_LR, BASE_BATCH, BASE_FT_DIV = 0.001, 128, 3.0
BASE_FOLDER = f"{DATASET}_lr{BASE_LR:g}_bs{BASE_BATCH}"   # as baselines.py names it
FED = dict(rounds=60, fraction=1.0, local_epochs=5, batch_size=128, client_lr=0.05, mu=0.0,
           dropout_p=0.0, class_weight=False, personalise_epochs=5, personalise_div=3.0)
FED_PREFIX = "rq1_test"
SYSTEMS = {"local": "Local", "central": "Central", "central_ft": "Central + fine-tuning",
           "fedavg": "FedAvg", "fedavg_ft": "FedAvg + fine-tuning"}
SETUP_TO_SYSTEM = {"local": "local", "central": "central", "finetune": "central_ft"}
# Validation macro-F1 at selection (PROTOCOL.md), used when the tuning results are not on disk.
SELECTED_VAL = {"local": 0.673, "central": 0.656, "central_ft": 0.6925, "fedavg": 0.6085, "fedavg_ft": 0.691}
TUNING_FED = "ft_ep5_div3"                            # the tuning runs of FedAvg + fine-tuning
COMPARISONS = [("fedavg_ft", "local"), ("fedavg_ft", "central"), ("fedavg_ft", "central_ft"),
               ("fedavg", "local"), ("fedavg", "central")]
TARGET_GAP = 0.05                                     # at most 5 points below central (PROTOCOL.md)
REPRO_TOL = 0.01                                      # larger than any seed sd in the validation grids


# ---------------------------------------------------------------- settings
def describe() -> str:
    p, e = S.PATIENCE, S.MAX_EPOCHS
    lines = [
        "RQ1 test run: settings (PROTOCOL.md, selected on validation only)", "",
        f"  Local                   Adam, lr {BASE_LR:g}, batch {BASE_BATCH}, early stopping on validation loss "
        f"(patience {p}, at most {e} epochs)",
        "  Central                 the same, on all homes' training windows pooled",
        f"  Central + fine-tuning   the central model, then per home: lr {BASE_LR:g} / {BASE_FT_DIV:g}, "
        f"batch {BASE_BATCH}, early stopping",
        f"  FedAvg                  harness, all homes available: client SGD lr {FED['client_lr']:g}, "
        f"{FED['local_epochs']} local epochs, mu {FED['mu']:g}, batch {FED['batch_size']}, "
        f"{FED['rounds']} rounds; scored at round {FED['rounds'] + 1}",
        f"  FedAvg + fine-tuning    the final FedAvg model, then per home: SGD lr {FED['client_lr']:g} / "
        f"{FED['personalise_div']:g}, {FED['personalise_epochs']} epochs, batch {FED['batch_size']}; "
        f"scored at round {FED['rounds'] + 2}", "",
        f"  Seeds {SEEDS[0]} to {SEEDS[-1]}. Dataset {DATASET}. Macro-F1 per home on its own test windows, "
        "mean over homes, then over seeds.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------- git, without needing git in WSL
def git_dir() -> Path | None:
    g = REPO / ".git"
    if g.is_file():                                   # worktree: "gitdir: <path>"
        g = (REPO / g.read_text().split(":", 1)[1].strip()).resolve()
    return g if g.is_dir() else None


def packed_refs(g: Path) -> dict[str, list[str]]:
    out, last = {}, None
    f = g / "packed-refs"
    if f.exists():
        for line in f.read_text().splitlines():
            if line.startswith("#") or not line.strip():
                continue
            if line.startswith("^") and last:         # peeled commit of the annotated tag above
                out[last].append(line[1:].strip())
                continue
            sha, ref = line.split(" ", 1)
            out[ref.strip()] = [sha]
            last = ref.strip()
    return out


def resolve(g: Path, ref: str) -> list[str]:
    loose = g / ref
    if loose.is_file():
        return [loose.read_text().strip()]
    return packed_refs(g).get(ref, [])


def peel(g: Path, sha: str) -> str | None:
    """The commit an annotated tag object points to, if the object is stored loose."""
    f = g / "objects" / sha[:2] / sha[2:]
    if not f.exists():
        return None
    raw = zlib.decompress(f.read_bytes())
    if raw.startswith(b"tag "):
        body = raw.split(b"\0", 1)[1].decode(errors="replace")
        for line in body.splitlines():
            if line.startswith("object "):
                return line.split()[1]
    return None


def run_git(*args: str) -> str | None:
    try:
        r = subprocess.run(["git", "--no-optional-locks", "-c", "safe.directory=*", "-c", "core.filemode=false",
                            "-C", str(REPO), *args], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout if r.returncode == 0 else None


def git_state() -> dict:
    g = git_dir()
    if g is None:
        return {"commit": None, "tagged": False, "dirty": None}
    head = (g / "HEAD").read_text().strip()
    commit = resolve(g, head[5:])[0] if head.startswith("ref: ") and resolve(g, head[5:]) else head
    cands = set(resolve(g, f"refs/tags/{TAG}"))
    cands |= {p for p in (peel(g, c) for c in list(cands)) if p}
    rev = run_git("rev-parse", f"{TAG}^{{commit}}")
    if rev:
        cands.add(rev.strip())
    status = run_git("status", "--porcelain", "--untracked-files=no")
    dirty = None if status is None else [l for l in status.splitlines() if l.strip()]
    return {"commit": commit, "tagged": commit in cands, "tag_exists": bool(cands), "dirty": dirty}


# ---------------------------------------------------------------- preflight and scenario
def fed_done(seed: int) -> bool:
    f = FED_RUNS / f"{FED_PREFIX}_s{seed}" / "metrics.csv"
    try:
        return pd.read_csv(f, usecols=["round"])["round"].max() >= FED["rounds"] + 2
    except (OSError, ValueError, KeyError):
        return False


def base_file(seed: int) -> Path:
    return OUT / f"s{seed}" / "baselines" / BASE_FOLDER / "results.csv"


def preflight(data: Path) -> int:
    print(describe())
    print("\nChecks")
    ok = True
    schema_f = data / "schema.json"
    if not schema_f.exists():
        print(f"  dataset        FAIL: {schema_f} not found (run_from_scratch.sh builds it)")
        return 1
    schema = json.loads(schema_f.read_text())
    if schema.get("name") != DATASET:
        print(f"  dataset        FAIL: {schema.get('name')} is not {DATASET}")
        ok = False
    else:
        print(f"  dataset        OK: {DATASET}, {len(schema['homes'])} homes, {len(schema['classes'])} classes")
    g = git_state()
    if g["commit"] is None:
        print("  commit         FAIL: no .git folder found next to harnessv2/")
        ok = False
    else:
        print(f"  commit         {g['commit'][:7]}")
        if g["tagged"]:
            print(f"  tag {TAG}   OK: points to this commit")
        else:
            if g.get("tag_exists"):
                print(f"  tag {TAG}   FAIL: points to another commit. If no test run started from it, move it "
                      f"in PowerShell:  git tag -f {TAG}  then  git push -f origin {TAG}")
            else:
                print(f"  tag {TAG}   FAIL: not found. In PowerShell, after committing:  git tag {TAG}  then  "
                      f"git push origin {TAG}")
            ok = False
    if g["dirty"] is None:
        print("  uncommitted    not checked (git not usable here); make sure GitHub Desktop shows no changes")
    elif g["dirty"]:
        print("  uncommitted    FAIL: tracked files differ from the commit:")
        for line in g["dirty"][:15]:
            print(f"                   {line}")
        ok = False
    else:
        print("  uncommitted    OK: no changes to tracked files")
    fed_todo = [s for s in SEEDS if not fed_done(s)]
    base_todo = [s for s in SEEDS if not base_file(s).exists()]
    print(f"  outputs        baselines: {OUT.relative_to(REPO)}/s<seed>/   federated: "
          f"{FED_RUNS.relative_to(REPO)}/{FED_PREFIX}_s<seed>/   (tuning results are not touched)")
    print(f"\nTo do: FedAvg seeds {fed_todo or 'none'}, baseline seeds {base_todo or 'none'}")
    if not ok:
        print("\nStopped before any training. Fix the FAIL lines and run again.")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    man = OUT / "manifest.json"
    prev = json.loads(man.read_text()) if man.exists() else {}
    if prev.get("commit") and prev["commit"] != g["commit"]:
        print(f"\nFAIL: earlier parts of this test run came from commit {prev['commit'][:7]}, not "
              f"{g['commit'][:7]}. Move results/test_run and results/harness/{FED_PREFIX}_s* aside to start over.")
        return 1
    man.write_text(json.dumps({"tag": TAG, "commit": g["commit"], "started": prev.get("started") or
                               datetime.now().isoformat(timespec="seconds"), "dataset": DATASET,
                               "seeds": SEEDS, "baselines": {"lr": BASE_LR, "batch": BASE_BATCH,
                                                             "ft_div": BASE_FT_DIV},
                               "federated": FED}, indent=2))
    return 0


def scenario(seed: int, out: Path) -> int:
    base = json.loads((Path(__file__).resolve().parent / "scenarios" / "all28_ctx.json").read_text())
    base.pop("homes", None)                           # every home in the dataset
    base.update(name=f"{FED_PREFIX}_s{seed}", seed=seed, **FED)
    out.write_text(json.dumps(base, indent=1))
    return 0


# ---------------------------------------------------------------- report
def fmt(m: float, sd: float | None = None, nd: int = 3) -> str:
    if pd.isna(m):
        return "—"
    return f"{m:.{nd}f}" + ("" if sd is None or pd.isna(sd) else f" ± {sd:.{nd}f}")


def load_runs() -> tuple[pd.DataFrame, list[str]]:
    """One row per system, seed and home: test and validation scores of this test run."""
    frames, notes = [], []
    for s in SEEDS:
        f = base_file(s)
        if not f.exists():
            notes.append(f"missing baselines for seed {s}: {f.relative_to(REPO)}")
            continue
        d = pd.read_csv(f)
        d = d[d["seed"] == s].copy()
        d["system"] = d["setup"].map(SETUP_TO_SYSTEM)
        frames.append(d[["system", "seed", "home", "n_test", "macro_f1", "accuracy", "val_macro_f1"]])
    for s in SEEDS:
        run = FED_RUNS / f"{FED_PREFIX}_s{s}"
        if not fed_done(s):
            notes.append(f"missing or unfinished federated run for seed {s}: {run.relative_to(REPO)}")
            continue
        m = pd.read_csv(run / "metrics.csv")
        for rnd, system in ((FED["rounds"] + 1, "fedavg"), (FED["rounds"] + 2, "fedavg_ft")):
            d = m[m["round"] == rnd].copy()
            d["system"], d["seed"] = system, s
            frames.append(d[["system", "seed", "home", "n_test", "macro_f1", "accuracy", "val_macro_f1"]])
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    for c in ("macro_f1", "accuracy", "val_macro_f1"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df, notes


def settings_check() -> list[str]:
    """Each federated run used the declared settings and trained every home in every round."""
    issues = []
    for s in SEEDS:
        run = FED_RUNS / f"{FED_PREFIX}_s{s}"
        if not (run / "scenario.json").exists():
            continue
        sc = json.loads((run / "scenario.json").read_text())
        for k, v in {**FED, "seed": s, "dataset": DATASET}.items():
            if sc.get(k) != v:
                issues.append(f"seed {s}: scenario {k} = {sc.get(k)!r}, expected {v!r}")
        if sc.get("homes"):
            issues.append(f"seed {s}: scenario restricts homes")
        r = pd.read_csv(run / "rounds.csv")
        r = r[pd.to_numeric(r["round"], errors="coerce") <= FED["rounds"]]
        short = r[r["updates"] < r["selected"]]
        if len(r) != FED["rounds"]:
            issues.append(f"seed {s}: {len(r)} training rounds recorded, expected {FED['rounds']}")
        if len(short):
            issues.append(f"seed {s}: {len(short)} round(s) with fewer updates than selected homes")
        if (r["attempts"] > 1).any():
            issues.append(f"seed {s}: {(r['attempts'] > 1).sum()} round(s) needed a retry")
    return issues


def reference_val() -> tuple[dict, str]:
    """Validation scores of the tuning runs at the selected settings (mean over homes, then seeds)."""
    ref, src = {}, []
    f = RESULTS / "baselines" / BASE_FOLDER / "results.csv"
    if f.exists():
        d = pd.read_csv(f, usecols=["setup", "seed", "home", "val_macro_f1"])
        for setup, system in SETUP_TO_SYSTEM.items():
            g = d[d["setup"] == setup]
            if len(g):
                ref[system] = g.groupby("seed")["val_macro_f1"].mean().mean()
        src.append(str(f.relative_to(REPO)))
    vals = {61: [], 62: []}
    for s in SEEDS:
        m_f = FED_RUNS / f"{TUNING_FED}_s{s}" / "metrics.csv"
        if m_f.exists():
            m = pd.read_csv(m_f, usecols=["round", "home", "val_macro_f1"])
            for rnd in vals:
                if (m["round"] == rnd).any():
                    vals[rnd].append(m.loc[m["round"] == rnd, "val_macro_f1"].mean())
    if vals[61]:
        ref["fedavg"], ref["fedavg_ft"] = float(np.mean(vals[61])), float(np.mean(vals[62]))
        src.append(f"results/harness/{TUNING_FED}_s*")
    for k, v in SELECTED_VAL.items():
        ref.setdefault(k, v)
    return ref, (", ".join(src) if src else "PROTOCOL.md")


def report(data: Path) -> int:
    man_f = OUT / "manifest.json"
    man = json.loads(man_f.read_text()) if man_f.exists() else {}
    print(describe())
    print(f"\n  Tag {man.get('tag', '?')}, commit {str(man.get('commit', '?'))[:7]}, started {man.get('started', '?')}; "
          f"report {datetime.now().isoformat(timespec='seconds')}")

    df, notes = load_runs()
    if df.empty:
        print("\nNo test-run results found.")
        return 1
    present = [s for s in SYSTEMS if s in set(df["system"])
               and df.loc[df["system"] == s, "seed"].nunique() == len(SEEDS)]
    for s in SYSTEMS:
        if s not in present:
            notes.append(f"{SYSTEMS[s]}: fewer than {len(SEEDS)} seeds, left out of the report")
    df = df[df["system"].isin(present)]
    # Compare on the same homes: those scored by every system in every seed.
    cover = df.drop_duplicates(["home", "system", "seed"]).groupby("home").size()
    homes = sorted(cover[cover == len(present) * len(SEEDS)].index)
    dropped = sorted(set(df["home"]) - set(homes))
    if dropped:
        notes.append(f"homes not scored by every system and seed, left out: {', '.join(dropped)}")
    df = df[df["home"].isin(homes)]

    print("\n1. Checks (no test scores)")
    issues = settings_check()
    print("   settings: " + ("every federated run used the declared settings; every home trained in every round"
                             if not issues else "ISSUES"))
    for i in issues:
        print(f"     - {i}")
    print(f"   homes: {len(homes)}; seeds: {len(SEEDS)}")
    for n in notes:
        print(f"   NOTE: {n}")
    ref, src = reference_val()
    val = df.groupby(["system", "seed"])["val_macro_f1"].mean().groupby("system").agg(["mean", "std"])
    print(f"\n   Validation reproduction: this run against the tuning runs at the same settings ({src})")
    off = []
    rows = []
    for s in present:
        d = val.loc[s, "mean"] - ref[s]
        flag = abs(d) > REPRO_TOL
        off += [s] if flag else []
        rows.append({"system": SYSTEMS[s], "this run": fmt(val.loc[s, "mean"], val.loc[s, "std"]),
                     "tuning": fmt(ref[s]), "difference": f"{d:+.3f}" + ("  CHECK" if flag else "")})
    print("\n" + pd.DataFrame(rows).to_string(index=False))
    print(f"\n   {'Reproduced: every system within ' + str(REPRO_TOL) + ' of its tuning score.' if not off else 'CHECK: ' + ', '.join(SYSTEMS[s] for s in off) + ' differ by more than ' + str(REPRO_TOL) + '; report it with the results.'}")

    # ---- test scores from here on
    per_seed = (df.groupby(["system", "seed"])
                .agg(mean=("macro_f1", "mean"), median=("macro_f1", "median"), worst=("macro_f1", "min"),
                     accuracy=("accuracy", "mean")).reset_index())
    summ = per_seed.groupby("system").agg(mean=("mean", "mean"), sd=("mean", "std"), median=("median", "mean"),
                                          worst=("worst", "mean"), accuracy=("accuracy", "mean"))
    summ = summ.reindex(present)
    print("\n2. Test macro-F1 (mean over homes; mean ± sd over seeds; median and worst home averaged over seeds)\n")
    show = pd.DataFrame({"system": [SYSTEMS[s] for s in present],
                         "macro-F1": [fmt(summ.loc[s, "mean"], summ.loc[s, "sd"]) for s in present],
                         "median home": [fmt(summ.loc[s, "median"]) for s in present],
                         "worst home": [fmt(summ.loc[s, "worst"]) for s in present],
                         "accuracy": [fmt(summ.loc[s, "accuracy"]) for s in present]})
    print(show.to_string(index=False))

    wide = per_seed.pivot(index="seed", columns="system", values="mean")
    print("\n3. Paired differences by seed (test macro-F1, first system minus second)\n")
    prow = []
    for a, b in COMPARISONS:
        if a not in wide or b not in wide:
            continue
        d = wide[a] - wide[b]
        prow.append({"comparison": f"{SYSTEMS[a]} − {SYSTEMS[b]}",
                     **{f"s{s}": f"{d.loc[s]:+.3f}" for s in d.index},
                     "mean ± sd": f"{d.mean():+.3f} ± {d.std(ddof=1):.3f}",
                     "seeds above 0": f"{int((d > 0).sum())} of {len(d)}"})
    paired = pd.DataFrame(prow)
    print(paired.to_string(index=False))

    print("\n4. Acceptance target (fixed before the test run): above local, and at most "
          f"{TARGET_GAP * 100:.0f} points below central\n")
    for s in ("fedavg_ft", "fedavg"):
        if s not in wide or "local" not in wide or "central" not in wide:
            continue
        over = (wide[s] - wide["local"]).mean()
        gap = (wide["central"] - wide[s]).mean()
        a, b = over > 0, gap <= TARGET_GAP
        verdict = "MET" if a and b else "MISSED"
        print(f"   {SYSTEMS[s]:<22} minus local {over:+.3f} ({'above' if a else 'not above'});  "
              f"central minus it {gap:+.3f} ({'within' if b else 'more than'} {TARGET_GAP:.2f})  ->  {verdict}")
    print("   An engineering target, not statistical proof; five-seed intervals are exploratory (PROTOCOL.md).")

    ph = df.groupby(["home", "system"])["macro_f1"].agg(["mean", "std"]).unstack("system")
    tab = ph["mean"][present].copy()
    tab.insert(0, "test windows", df[df["system"] == present[0]].groupby("home")["n_test"].first())
    if {"fedavg_ft", "local"} <= set(present):
        gain = ph["mean"]["fedavg_ft"] - ph["mean"]["local"]
        tie = np.maximum(ph["std"]["fedavg_ft"], ph["std"]["local"])
        tab["gain vs local"] = gain
        tab["verdict"] = np.where(gain.abs() < tie, "tie", np.where(gain > 0, "gain", "loss"))
        tab = tab.sort_values("gain vs local", ascending=False)
        c = tab["verdict"].value_counts()
        print(f"\n5. Per home (test macro-F1, mean over seeds). FedAvg + fine-tuning against local: "
              f"{c.get('gain', 0)} gain, {c.get('tie', 0)} tie, {c.get('loss', 0)} loss "
              f"(a gap smaller than the larger seed sd is a tie); median gain {gain.median():+.3f}\n")
    else:
        print("\n5. Per home (test macro-F1, mean over seeds)\n")
    shown = tab.rename(columns=SYSTEMS)
    shown.columns.name = None
    print(shown.to_string(float_format=lambda v: f"{v:.3f}"))
    worst = ph["mean"][present].idxmin()
    print("\n   Worst home (mean over seeds): " + "; ".join(
        f"{SYSTEMS[s]} {worst[s]} {ph['mean'].loc[worst[s], s]:.3f}" for s in present))

    OUT.mkdir(parents=True, exist_ok=True)
    summ.rename(index=SYSTEMS).round(4).to_csv(OUT / "rq1_test_summary.csv", index_label="system")
    per_seed.assign(system=per_seed["system"].map(SYSTEMS)).round(4).to_csv(OUT / "rq1_test_seeds.csv", index=False)
    paired.to_csv(OUT / "rq1_test_paired.csv", index=False)
    shown.round(4).to_csv(OUT / "rq1_test_perhome.csv", index_label="home")
    print(f"\nWritten to {OUT.relative_to(REPO)}: rq1_test_summary.csv, rq1_test_seeds.csv, "
          "rq1_test_paired.csv, rq1_test_perhome.csv")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preflight")
    p.add_argument("--data", required=True, type=Path)
    p = sub.add_parser("scenario")
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--out", required=True, type=Path)
    p = sub.add_parser("report")
    p.add_argument("--data", type=Path)
    args = ap.parse_args()
    if args.cmd == "preflight":
        sys.exit(preflight(args.data))
    if args.cmd == "scenario":
        sys.exit(scenario(args.seed, args.out))
    sys.exit(report(args.data))


if __name__ == "__main__":
    main()
