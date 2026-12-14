# Results register

Every number that is presented gets a row here first. **Split** says which data the score comes from; a test score chosen by looking at test data is marked exploratory. **Status**: *current* (use it), *reference* (default settings, before tuning), *exploratory* (not for claims), *superseded*.

All macro-F1 values are the mean over homes, then over seeds.

## Final test results

RQ1 test run, 3 Dec 2026: `rq1_test_run.sh` from the tag `rq1-test` (commit a739fdc), seeds 0 to 4, every system retrained at the selected settings. The settings check passed (every home trained in every round), and every system's validation score reproduced its tuning score within 0.001. Report: `results/test_run/report.txt`.

| ID | Result | Value | Seeds | Source | Status |
|---|---|---|---|---|---|
| F-rq1 | Test macro-F1: local | 0.649 ± 0.003 | 5 | `results/test_run/rq1_test_summary.csv` | current |
| F-rq1 | Test macro-F1: central | 0.647 ± 0.003 | 5 | same | current |
| F-rq1 | Test macro-F1: central + fine-tuning | 0.678 ± 0.005 | 5 | same | current |
| F-rq1 | Test macro-F1: FedAvg | 0.602 ± 0.002 | 5 | same | current |
| F-rq1 | Test macro-F1: FedAvg + fine-tuning | 0.673 ± 0.002 | 5 | same | current |
| F-rq1 | Paired by seed, FedAvg + fine-tuning minus local / central / central + fine-tuning | +0.024 ± 0.004 (5 of 5 seeds above) / +0.026 ± 0.004 (5 of 5) / −0.006 ± 0.004 (0 of 5) | 5 | `results/test_run/rq1_test_paired.csv` | current |
| F-rq1 | Paired by seed, FedAvg minus local / central | −0.047 ± 0.003 / −0.045 ± 0.003 (0 of 5 each) | 5 | same | current |
| F-rq1 | Acceptance target (above local, at most 5 points below central) | FedAvg + fine-tuning: met. FedAvg: missed (below local) | 5 | `results/test_run/report.txt` | current |
| F-rq1 | Per home, FedAvg + fine-tuning against local (tie rule) | 12 gain, 10 tie, 6 loss; median gain +0.006; above local in 17 of 28 homes | 5 | `results/test_run/rq1_test_perhome.csv` | current |
| F-rq1 | Worst home | csh111 for every system, 0.329 to 0.368 | 5 | same | current |
| F-rq1 | Accuracy: local / central / central + fine-tuning / FedAvg / FedAvg + fine-tuning | 0.769 / 0.745 / 0.779 / 0.685 / 0.777 | 5 | `results/test_run/rq1_test_summary.csv` | current |
| F-rq1-x | Per home, not in the protocol: mean gain over local without csh104 (+0.276 alone) | +0.014; 95% bootstrap interval over homes +0.005 to +0.048 with csh104, +0.001 to +0.029 without; Wilcoxon signed-rank over 28 homes p = 0.10 | 5 | computed from `rq1_test_perhome.csv` | exploratory |

The seed standard deviations measure training randomness only; the spread over homes is much larger. These test scores match those seen before the protocol (T-base; T-fed; T-ft for seed 0), as PROTOCOL.md discloses.

## RQ2 main runs (test)

Protocol frozen 13 Dec 2026 (PROTOCOL.md, RQ2 main runs). Runs from the commit tagged `rq2-test`: simulator `rq2_sim_*` (`PREFIX=rq2_sim bash sim_rq2_grid.sh`), then the harness. Rows are added from the RQ2 test report, run once after every main run has finished.

## Validation results (used for selection)

| ID | Result | Value | Seeds | Source | Status |
|---|---|---|---|---|---|
| V-tune-b | Baseline grid: best central (lr 0.001, batch 128) | 0.656 | 5 | `results/tuning/validation_summary.csv` | current |
| V-tune-b | Baseline grid: fine-tuned, selected (lr 0.001, batch 128; tie with batch 64, default kept) | 0.6925 | 5 | same | current |
| V-tune-b | Baseline grid: local, selected (lr 0.001, batch 128; tie with batch 64, default kept) | 0.673 | 5 | same | current |
| V-tune-b | Baseline grid: raw best fine-tuned / local (lr 0.001, batch 64), not selected | 0.693 / 0.675 | 5 | same | current |
| V-tune-f | Federated grid: best (lr 0.05, 5 epochs, mu 0) | 0.609 (0.6085) | 5 | same | current |
| V-tune-f | Federated: mu 0.01 at the same setting | 0.608 | 5 | same | current |
| V-tune-f | Federated: lr 0.01 or 1 epoch | 0.508 to 0.589 | 5 | same | current |
| V-ctx | Context 5 min: federated / local / central / fine-tuned | 0.593 / 0.669 / 0.628 / 0.686 | 5 | `results/tuning/validation_context.csv` | current |
| V-ctx | Context 15 min: same order | 0.601 / 0.673 / 0.655 / 0.691 | 5 | same | current |
| V-ctx | Context 5 + 15 min (default): same order | 0.609 / 0.675 / 0.656 / 0.693 | 5 | same | current |
| V-bs | Federated batch 32 / 64 / 128 | 0.610 / 0.609 / 0.609 | 5 | `results/tuning/validation_batch.csv` | current |
| V-ft | Federated + fine-tuning: 1 epoch, lr ÷1 / ÷3 | 0.682 / 0.679 | 5 | `results/tuning/validation_finetune.csv` | current |
| V-ft | Federated + fine-tuning: 5 epochs, lr ÷1 / ÷3 (selected: ÷3, tie) | 0.691 / 0.691 | 5 | same | current |
| V-ft | For comparison, same report: plain FedAvg / fine-tuned baseline / local | 0.609 / 0.693 / 0.675 | 5 | same | current |

| V-floor | Floors without sensor features: majority class / most common activity for the hour of day, fitted per home | 0.046 / 0.204 | — (deterministic) | `pipelinev2/floor_baselines.py`, `results/baselines/floors_cap60_noother_ctx/` | current |

Standard deviations across seeds: V-ctx and V-bs 0.001 to 0.008; V-ft 0.001 to 0.003 (see the CSV files).

On validation, federated + fine-tuning (0.691) is 1.8 points above local (0.673) and 3.5 points above central (0.656), so it meets the acceptance target; it ties the fine-tuned baseline (0.6925), which needs pooled data. The test run gives the final numbers.

## RQ2 pilots (validation)

Persistent non-participation, 3 Dec 2026 (`tonight_rq2_holdout.sh`): 3, 7 or 14 homes never train but receive, score and fine-tune the shared model. Nested held-out sets drawn once (seed 2027), in `results/tuning/holdout_sets.json`. Values for 3 / 7 / 14 held out; "training" = the same homes in `ft_ep5_div3` (all 28 train), same seed.

| ID | Result | Value | Seeds | Source | Status |
|---|---|---|---|---|---|
| V-hold | Held-out homes, shared model they never trained (round 61) | 0.519 / 0.539 / 0.528 | 5 | `results/tuning/holdout_summary.csv` | current |
| V-hold | Same homes when they train (round 61) | 0.598 / 0.606 / 0.601 | 5 | same | current |
| V-hold | Held-out homes after fine-tuning on their whole training period (round 62) | 0.666 / 0.680 / 0.663 | 5 | same | current |
| V-hold | Same homes when they train, after fine-tuning (round 62) | 0.677 / 0.695 / 0.687 | 5 | same | current |
| V-hold | Paired by seed, never trained minus training: shared / fine-tuned | −0.079 / −0.068 / −0.073; −0.012 / −0.015 / −0.024 | 5 | `results/run_configs/rq2_holdout_20261203_225317/holdout_report.txt` | current |
| V-hold | Held-out homes, fine-tuned minus their local models | +0.007 / −0.031 / −0.017 | 5 | same | current |
| V-hold | Training homes, fine-tuned, minus the same homes with all 28 training | −0.002 / −0.005 / −0.004 | 5 | same | current |

The 7-home set includes three homes with strong local models (csh107, csh128, csh130), where FedAvg + fine-tuning already trails local when they train; that explains most of its −0.031 against local.

New-resident curve, 4 Dec 2026 (`pipelinev2/new_resident_curve.py`): the held-out homes keep only their first 1, 3, 7 or 14 labelled days; local trains on them from scratch, "new home" fine-tunes the shared model they never trained. Values for the 14-home set; the 0-day point matches round 61 above.

| ID | Result | Value | Seeds | Source | Status |
|---|---|---|---|---|---|
| V-newres | Local: 1 / 3 / 7 / 14 days | 0.274 / 0.460 / 0.571 / 0.632 | 5 | `results/tuning/new_resident_curve.csv` | current |
| V-newres | New home (fine-tuned, never trained it): 0 / 1 / 3 / 7 / 14 days | 0.528 / 0.568 / 0.595 / 0.624 / 0.649 | 5 | same | current |
| V-newres | Optimistic (same homes helped train the shared model): 0 / 1 / 3 / 7 / 14 days | 0.601 / 0.628 / 0.645 / 0.660 / 0.674 | 5 | same, from `labels_curve.csv` | current |
| V-newres | Full training period, local / new home | 0.681 / 0.663 | 5 | `holdout_summary.csv` | current |
| V-newres | 3- and 7-home sets, 1 day: local / new home | 0.245 / 0.568; 0.267 / 0.588 | 5 | `new_resident_curve.csv` | current |

A new home gains most in its first days: +0.29 at one day, +0.05 at a week, +0.02 at two weeks; with the full period (about six weeks) local is ahead. The earlier labelled-days curve overstated the fine-tuned line by 0.025 to 0.073.

Availability (`tonight_rq2_pilot.sh`; 60% and 80% from `tonight_rq2_clients.sh`, part drop): all 28 homes, 60 rounds, fine-tuning at the end; dropout runs use a 20 s round deadline. Values for all 28 (`ft_ep5_div3`) / 50% participation / 20% / 40% / 60% / 80% dropout.

| ID | Result | Value | Seeds | Source | Status |
|---|---|---|---|---|---|
| V-avail | Final shared model | 0.609 / 0.604 / 0.608 / 0.609 / 0.602 / 0.604 | 5 | `results/tuning/pilot_availability.csv`, `results/run_configs/rq2_pilot_*/pilot_report.txt`, `rq2_clients_*/pilot_report.txt` | current |
| V-avail | After fine-tuning | 0.691 / 0.687 / 0.690 / 0.688 / 0.688 / 0.689 | 5 | same | current |
| V-avail | Rounds to 95% | 13.8 / 13.4 / 14.4 / 14.6 / 14.6 / 19.2 | 5 | same | current |
| V-avail | Time to 95% | 51 / 34 / 297 / 301 / 301 / 397 s | 5 | same | current |

Dropout costs waiting time, not accuracy: a different set of homes misses each round, and each round waits up to the 20 s deadline for them.

Communication, harness, all 28 homes, 60 rounds (`harnessv2/convergence_comm_report.py`):

| ID | Result | Value | Seeds | Source | Status |
|---|---|---|---|---|---|
| V-comm | Model bytes per round, down and up | 4.7 MB | 5 | `results/tuning/communication.csv` | current |
| V-comm | Model bytes, 60 rounds / up to 95% | 281 MB / 65 MB | 5 | same | current |
| V-comm | One central upload of the same homes' training and validation windows: float32 / parquet | 89 MB / 8 MB | — | same | current |

Client counts (`tonight_rq2_clients.sh`, part clients): 5, 10, 20 homes, nested subsets (seed 2026, `results/tuning/client_subsets.json`), 60 rounds, each federation trained and scored on its own homes. "All 28" = the same homes in the `ft_ep5_div3` runs. Values for 5 / 10 / 20 homes.

| ID | Result | Value | Seeds | Source | Status |
|---|---|---|---|---|---|
| V-clients | Own federation: shared model → after fine-tuning | 0.648 → 0.701 / 0.604 → 0.658 / 0.604 → 0.679 | 5 | `results/tuning/pilot_clients.csv`, `rq2_clients_*/clients_report.txt` | current |
| V-clients | Same homes when all 28 train: shared → fine-tuned | 0.617 → 0.698 / 0.602 → 0.667 / 0.610 → 0.686 | 5 | same | current |
| V-clients | Rounds to 95%, own homes | 15.4 / 12.4 / 11.0 | 5 | same | current |

The 5-home gain before fine-tuning rests on one draw of five homes; after fine-tuning every size is within about 1 point of all 28.

## Simulator equivalence check (validation)

10 Dec 2026, `sim_check.sh`: the simulator's household split (one client per home) against the harness runs `ft_ep5_div3`, same settings, five seeds. The simulator may be used for RQ2 (PROTOCOL.md: within 0.005).

| ID | Result | Value | Seeds | Source | Status |
|---|---|---|---|---|---|
| V-sim | Final shared model: harness / simulator | 0.6085 / 0.6084 (difference −0.0001) | 5 | `results/sim/check.txt` | current |
| V-sim | After fine-tuning: harness / simulator | 0.6910 / 0.6890 (difference −0.0020) | 5 | same | current |
| V-sim | Largest gap between the mean learning curves, any round | 0.0014 | 5 | same | current |
| V-sim | Run time per simulator run (60 rounds, 28 clients, one process) | about 11.5 minutes | 5 | `results/sim_check_console.txt` | current |

Seed 0 matches the harness to four decimals; the small differences in other seeds and after fine-tuning are within seed noise.

## Simulator pilot: data distribution (validation)

10 Dec 2026, `sim_rq2_pilot.sh`: 28 clients built from the homes' training windows, five seeds per level, selected settings (60 rounds). The final shared model is scored on the 28 real homes; synthetic clients get no fine-tuning. Household = the equivalence-check runs.

| ID | Result | Value | Seeds | Source | Status |
|---|---|---|---|---|---|
| V-simdist | Final shared model: household / IID / Dirichlet 1.0 / Dirichlet 0.1 / unequal volumes | 0.608 / 0.640 / 0.640 / 0.582 / 0.651 | 5 | `results/sim/pilot_report.txt` | current |
| V-simdist | Seed sd of the same | 0.003 / 0.003 / 0.007 / 0.027 / 0.005 | 5 | same | current |
| V-simdist | Worst home | 0.492 / 0.522 / 0.522 / 0.433 / 0.523 | 5 | same | current |
| V-simdist | Rounds to 95% of final (still rising at round 60) | 14.2 (0 of 5) / 14.8 (1) / 16.0 (1) / 24.2 ± 8.6 (2) / 11.2 (0) | 5 | same | current |
| V-simdist | Clients: largest class share, mean / classes per client | 0.29 / 0.22 / 0.36 / 0.69 / 0.22; 10 / 10 / 10 / 6 / 9.9 | 5 | same | current |
| V-simdist | Household after fine-tuning | 0.689 | 5 | same | current |

Synthetic clients mix all homes, so they vary label and quantity skew but remove the homes' own feature differences (layouts, routines); the household split keeps them. Dirichlet 0.1 is not converged at 60 rounds in 2 of 5 seeds, so its final and its round count are understated.

## Simulator grid (validation)

10 to 11 Dec 2026, `sim_rq2_grid.sh` (finished 11 Dec 01:20, 100 runs, none failed): every split × 28, 20, 10, 5 clients, 120 rounds, five seeds; round 61 is the 60-round model. Household with fewer than 28 clients trains the nested harness subsets. Final shared model scored on all 28 real homes; values for 28 / 20 / 10 / 5 clients.

| ID | Result | Value | Seeds | Source | Status |
|---|---|---|---|---|---|
| V-simgrid | Household, 60 / 120 rounds | 0.608 / 0.593 / 0.569 / 0.540; 0.612 / 0.597 / 0.573 / 0.535 | 5 | `results/sim/grid_report.txt`, `results/sim/grid_summary.csv` | current |
| V-simgrid | IID, 60 / 120 rounds | 0.640 / 0.645 / 0.653 / 0.660; 0.651 / 0.653 / 0.660 / 0.663 | 5 | same | current |
| V-simgrid | Dirichlet 1.0, 60 / 120 rounds | 0.640 / 0.637 / 0.651 / 0.660; 0.653 / 0.647 / 0.656 / 0.660 | 5 | same | current |
| V-simgrid | Dirichlet 0.1, 60 / 120 rounds (seed sd 0.015 to 0.033) | 0.582 / 0.586 / 0.573 / 0.551; 0.592 / 0.596 / 0.577 / 0.560 | 5 | same | current |
| V-simgrid | Unequal volumes, 60 / 120 rounds | 0.651 / 0.656 / 0.659 / 0.659; 0.657 / 0.660 / 0.663 / 0.664 | 5 | same | current |
| V-simgrid | Household, own homes only, 60 / 120 rounds / after fine-tuning at 120 | 0.608 / 0.604 / 0.600 / 0.647; 0.612 / 0.610 / 0.608 / 0.652; 0.693 / 0.684 / 0.660 / 0.704 | 5 | same | current |
| V-simgrid | Rounds to 95%, 120-round horizon: household / IID / Dirichlet 1.0 / Dirichlet 0.1 / unequal | 17.0 / 12.0 / 10.8 / 6.8; 22.0 / 19.2 / 14.2 / 9.4; 25.6 / 21.2 / 14.6 / 9.4; 29.4 / 25.2 / 20.4 / 25.0; 14.0 / 11.2 / 7.8 / 6.4 | 5 | same | current |
| V-simgrid | Still rising at the end (of 100 runs) | 9 at round 60, none at round 120 | 5 | same | current |
| V-simgrid | Determinism: 60-round view of the 28-client runs against the earlier 60-round runs | largest difference 0.0000 (25 runs) | 5 | same | current |
| V-repro-sim | RQ2 simulator main runs (`rq2_sim_*`, 13 Dec, from `rq2-test`) against their pilots (`sim_grid_*`): validation macro-F1 per home and round | 100 runs, same rows, largest difference 0.0000 | 5 | validation-only comparison run 14 Dec | current |
| V-sim2 | Second simulator check: household own homes at 60 rounds against the harness client-count pilot (V-clients), 5 / 10 / 20 homes | 0.647 / 0.600 / 0.604 against 0.648 / 0.604 / 0.604; within 0.004 | 5 | same | current |

With fewer homes training, the all-28 household score includes homes that never trained, so it falls; on their own homes the smaller federations hold up. These pilots set 120 rounds for the RQ2 main runs (DECISIONS 13 Dec).

## Test results so far (default settings, before the protocol)

Useful as reference and for the progress seminars. Not the final results.

| ID | Result | Value | Seeds | Source | Status |
|---|---|---|---|---|---|
| T-base | Original input: local / central / fine-tuned | 0.541 / 0.490 / 0.558 | 5 | `results/baselines/cap60_noother/` | reference |
| T-base | Default context: local / central / fine-tuned | 0.649 / 0.647 / 0.678 | 5 | `results/baselines/cap60_noother_ctx/` | reference |
| T-base | Context 5 min: same order | 0.635 / 0.611 / 0.662 | 5 | `results/baselines/cap60_noother_ctx5/` | reference |
| T-base | Context 15 min: same order | 0.643 / 0.644 / 0.677 | 5 | `results/baselines/cap60_noother_ctx15/` | reference |
| T-base | Full dataset: same order | 0.547 / 0.489 / 0.563 | 5 | `results/baselines/full_noother/` | reference |
| T-base | "Other" kept: same order | 0.489 / 0.441 / 0.504 | 5 | `results/baselines/cap60_other/` | reference |
| T-fed | FedAvg, default context, 60 rounds | 0.602 (range 0.599 to 0.604) | 5 | `results/harness/all28_ctx_s0..s4` | reference |
| T-fed | FedAvg, default context, 150 rounds | 0.608 | **[check]** | `results/harness/` | reference |
| T-fed | FedAvg, 5-min / 15-min context | 0.587 / 0.597 | 5 | `results/harness/all28_ctx5_*`, `all28_ctx15_*` | reference |
| T-fed | FedAvg, original input | 0.475 | **[check: 1 or 5]** | `results/harness/` | reference |
| T-fed | FedProx mu 0.1, original input | 0.467 | 1 (seed 0) | `results/harness/` | exploratory |
| T-ft | FedAvg + per-home fine-tuning, default context | 0.676 | 1 (seed 0) | `results/harness/` | exploratory |
| T-sweep | Seed-0 sweep: class weighting / mu 0.01 / 10 epochs / 1 epoch / lr 0.01 | 0.602 / 0.601 / 0.596 / 0.574 / 0.572 (default 0.600) | 1 | `results/harness/sweep_*` | exploratory (test-based) |

## System results

| ID | Result | Value | Source | Status |
|---|---|---|---|---|
| P-1 | Raspberry Pi 5 pilot, 26 Nov: updates received | 5/5 in all 20 rounds (csh101 on the Pi, 4 homes on the laptop) | `results/harness/pilot_pi5_20261126` | current |
| P-1 | Model payload per round, 5 homes | 0.49 MB | same | current |
| P-1 | Model payload, whole run: down / up / scores | ≈5.1 MB (21 × 49 KB to 5 homes) / 4.86 MB / 0.03 MB; ≈10 MB in total | `traffic_summary.md` | current |
| P-1 | Raw events replayed for the same 5 homes | ≈227 MB | replay logs | current |
| P-1 | Final macro-F1 (test), pilot: 5 homes, original input, 20 rounds, still rising | 0.446 | same | exploratory |
| P-1 | Pi verification | 20,316 rows identical, 0 duplicates, 0 late | `pi_run.sh` output | current |
| R-time | Harness run time per 60-round run: batch 128 / 64 / 32 | ≈5.5 / 8 / 12 minutes | `results/run_configs/validation_20261126_174539` | current |
| R-time | Replay and check, 28 homes | ≈10 to 12 minutes per dataset | same | current |
