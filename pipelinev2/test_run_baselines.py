"""RQ1 test run, baselines part: local, central and central + fine-tuning at the selected settings
(Adam, learning rate 0.001, batch 128; fine-tuning at 0.001 / 3), for one seed.

Runs baselines.py unchanged; only its results folder moves to results/test_run/s<seed>/, so the
tuning results in results/baselines/ are not overwritten. Called by rq1_test_run.sh, which keeps this
output (it includes test scores) in a log; the scores are reported by harnessv2/rq1_test.py report.

Usage (from DUC/pipelinev2): python test_run_baselines.py --data ../data/processed/cap60_noother_ctx --seed 0
"""
from __future__ import annotations

import argparse
import sys

import settings as S

LR, BATCH = 0.001, 128                     # PROTOCOL.md, selected settings; fine-tuning divides LR by 3


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--seed", required=True, type=int)
    args = ap.parse_args()

    S.RESULTS_DIR = S.RESULTS_DIR / "test_run" / f"s{args.seed}"
    import baselines                       # reads S.RESULTS_DIR when it writes, so the move above applies
    sys.argv = ["baselines.py", "--data", args.data, "--setups", "local", "central", "finetune",
                "--lr", f"{LR:g}", "--batch-size", str(BATCH), "--seeds", str(args.seed)]
    print(f"baselines.py {' '.join(sys.argv[1:])}  ->  {S.RESULTS_DIR}", flush=True)
    baselines.main()


if __name__ == "__main__":
    main()
