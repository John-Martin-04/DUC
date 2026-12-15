# Evaluation protocol

**Status: frozen 13 December 2026**, before any RQ2 test score was printed or read (planned for 16 December; brought forward so the simulator main runs could start). Supervisor sign-off is not required. After the freeze, changes go into DECISIONS.md with a reason, and earlier results stay as they were. A detail fixed after the freeze but before the RQ2 test report (see Open items) cannot depend on a test score, because none is printed until every RQ2 main run has finished.

## Data

- 28 CASAS homes, chosen by the feasibility audit.
- Default dataset `cap60_noother_ctx`: 60-second windows, 10 activity classes, 5- and 15-minute context features.
- Per-home split by time: 70% train, 10% validation, 20% test. Windows crossing a split boundary are dropped. The split is the same for every system.

## Metrics

- **Primary**: macro-F1 per home, then the mean over homes. Also the worst home.
- **Secondary**: accuracy; per-class recall and F1 on test, pooled over homes, with each class's number of test windows (support) printed beside it. No class is dropped for low support. Computed after the RQ2 test report from saved outputs: the baselines' `per_class.csv`, and for federated runs the saved final shared model (`checkpoint.npz`) scored on test. Fine-tuned per-home models are not saved, so FedAvg + fine-tuning has no per-class breakdown; this is stated with the results.
- **Efficiency (convergence)**: rounds until the 3-round trailing moving average of mean validation macro-F1 reaches 95% of the run's own final score (the final shared model: round 61 in 60-round runs, round 121 in the 120-round RQ2 main runs), minus 1, since round r scores the model after r − 1 training rounds. Also the elapsed time and model bytes up to that round. A share of each run's own final rather than a common absolute target, because RQ2 levels differ in home sets and ceilings. A run whose last 10 rounds average more than 0.005 above the 10 before is flagged as still rising. Measured on validation only, in the RQ2 main runs too: test gives the final score, validation the learning curve. Fixed 3 Dec 2026, before the test run (`harnessv2/convergence_comm_report.py`).
- **Communication**: federated = model payload bytes down (to every online home) and up (updates received) in training rounds 1 to 60 (1 to 120 in the RQ2 main runs), as counted by the coordinator (`rounds.csv`), in total and up to the convergence round. Score messages and MQTT/TCP overhead are not counted (broker counters, if reported, are reported separately); delivering the final model adds one download per home. Central = one upload of the same homes' training and validation windows, as float32 model inputs plus a 2-byte label, and as the compressed parquet share. Federated learning is not assumed to use fewer bytes. Fixed 3 Dec 2026.

## Seeds and reporting

- Seeds 0 to 4 for every comparison.
- Report the mean ± standard deviation over seeds, paired differences by seed, and the per-home distribution. Five-seed intervals are exploratory.
- Federated runs are scored at their final round. Baselines use early stopping on validation loss.

## Selection rule

- Settings are chosen on **validation scores only**: the highest mean validation macro-F1 over five seeds.
- A gap smaller than the standard deviation across seeds is a tie, and a tie keeps the default.
- The test set is used once, after every setting is fixed. Only the test-run script prints test scores. The commit it runs from is tagged (see Test run).

## Tuning budgets

| System | Searched | Settings |
|---|---|---|
| Local, central, fine-tuned | Learning rate 0.001 or 0.0003 × batch 64 or 128 | 4 |
| Federated | Client learning rate 0.01 or 0.05 × local epochs 1 or 5 × FedProx mu 0 or 0.01 | 8 |
| Federated | Batch 32, 64, 128 at the selected setting | 3 |
| All four | Context 5, 15, or 5 + 15 minutes at the selected setting | 3 |
| Federated + fine-tuning | Fine-tuning epochs 1 or 5 × learning rate divided by 1 or 3 | 4 |

The budgets are not identical: the federated system searched more settings. This is stated, not hidden.

## Selected settings (validation)

| System | Setting | Validation macro-F1 |
|---|---|---|
| Central | Learning rate 0.001, batch 128 | 0.656 |
| Fine-tuned | Learning rate 0.001, batch 128 | 0.6925 |
| Local | Learning rate 0.001, batch 128 | 0.673 |
| Federated (FedAvg) | Client learning rate 0.05, 5 local epochs, mu 0, batch 128 | 0.609 |
| Context, all systems | 5 + 15 minutes (default) | — |
| Federated + fine-tuning | FedAvg as above, then 5 epochs per home at learning rate 0.05 ÷ 3 | 0.691 |

Local and fine-tuned: batch 64 scored 0.6750 ± 0.0039 and 0.6930 ± 0.0029, batch 128 scored 0.6730 ± 0.0025 and 0.6925 ± 0.0045. Both gaps are smaller than the seed standard deviation, so the selection rule keeps the default batch 128 (3 Dec 2026; this table listed the raw best, batch 64, before).

## Test run (RQ1)

- `rq1_test_run.sh`, run once from the commit tagged `rq1-test`. It stops before any training if HEAD is not tagged or tracked files have uncommitted changes.
- Five systems: local, central, central + fine-tuning, FedAvg, FedAvg + fine-tuning, at the selected settings above. Seeds 0 to 4. Every system is retrained with the same seeds as in tuning; the tuning runs' results are not reused.
- Before any test score, the report checks that each federated run used the declared settings, and compares each system's validation score with its tuning score (a difference above 0.01 is reported with the results).
- Reported: mean ± sd over seeds, median and worst home, paired differences by seed, the per-home distribution (gain, tie or loss against local by the tie rule), and the acceptance target. Outputs in `results/test_run/`.

## Acceptance target (from the proposal)

Fixed before test evaluation: a positive macro-F1 improvement over local-only training, and no more than a 5-percentage-point gap to centralised training. An engineering target, not statistical proof; missing it is still a result.

Outcome (RQ1 test run, 3 Dec): met by FedAvg + fine-tuning, missed by plain FedAvg (below local). RQ1 is answered for the personalised system; plain FedAvg is reported as the reason personalisation is needed.

## Environments

- **Harness**: RQ1 results, measured communication, the Raspberry Pi, the constrained-network test, and RQ2 levels it can express (client counts via `homes`, participation via `fraction`, dropout via `dropout_p`).
- **Simulator**: RQ2 levels that need synthetic clients (IID, Dirichlet α = 1.0 and 0.1, unequal volumes). Used only after it matches the harness on `all28_ctx` within 0.005 mean macro-F1 over five seeds.
- Synthetic clients come from the 28 homes' training windows only: 28 clients; IID; Dirichlet label skew (α = 1.0, 0.1); unequal volumes (sizes from Dirichlet(0.5), at least 100 windows each). The final shared model is scored on every real home; synthetic clients get no fine-tuning.
- Every reported number states which environment produced it.

## RQ2 design

One-factor comparisons around the selected configuration, not the full Cartesian product (as the proposal states):

| Factor | Levels |
|---|---|
| Clients | 5, 10, 20 (28 = reference) |
| Local epochs | 1 (5 = reference) |
| Data distribution | IID, natural household split, Dirichlet α = 1.0 and 0.1 |
| Data volume | Balanced, unequal |
| Participation | 50%, 100% |
| Dropout | 0%, 20%, 40%; 60% and 80% added after the pilot showed no effect at 40% |
| Persistent non-participation | 0, 3, 7, 14 of 28 homes never train; they are scored with the shared model (no labels) and after fine-tuning |
| Network | Normal; constrained (1 Mbit/s, 100 ms) |

RQ2 main runs report test macro-F1, mean over homes and five seeds, like RQ1: nothing is selected in RQ2, so each level is scored once. The pilots are validation (9 Dec).

## RQ2 main runs (frozen 13 Dec)

All at the selected settings, seeds 0 to 4, **120 rounds**. The shared model at round 61 (the 60-round view) is reported alongside; convergence and bytes are counted over rounds 1 to 120. Simulator runs are made from the commit tagged `rq2-test` (497df19), harness runs from the commit tagged `rq2-test-harness-2`, which adds only the harness run script and a test mode for the new-resident curve (a first attempt from `rq2-test-harness` was discarded unread: DECISIONS 15 Dec). The scripts stop before any training if HEAD is not the tagged commit or tracked files have uncommitted changes. The pilot and tuning folders also hold test columns (`sim_grid_*`, `pilot_*`, `rq2_clients*`, `rq2_holdout*`, `tune_*`, `ft_*`); they are never read.

**Simulator** (`PREFIX=rq2_sim bash sim_rq2_grid.sh`): the 100-run grid of the pilot, every split (household, IID, Dirichlet 1.0 and 0.1, unequal volumes) × 28, 20, 10 and 5 clients, named `rq2_sim_<split>_k<K>_s<seed>`. Household with fewer than 28 clients trains the nested home subsets (seed 2026) and is also scored on its own homes and after their fine-tuning; synthetic clients get no fine-tuning. Five runs at a time share the CPU, so simulator run times are not results.

**Harness** (`rq2_harness_run.sh`, runs named `rq2test_<level>_s<seed>`; harness and simulator runs never at the same time, because harness timing is a result). Rules for every harness main run, fixed 15 Dec before any RQ2 test score was read:
- All on one machine configuration, written to `results/rq2_test/machine.txt` at each start.
- Each time the gateways start, a 2-round warm-up run that is not counted comes before the first counted run, so no run pays TensorFlow's first-training set-up in its round 1.
- A run with a training round longer than 10 × its median round + 60 s (the machine was paused, e.g. by sleep) is set aside in `results/rq2_test/excluded` and run again. The RQ2 test report checks every run against this rule.
- The final and fine-tuned rounds must include every home of the run; otherwise the script stops.

Levels:
- All 28 homes (the reference), with fine-tuning at the end.
- Clients: 5, 10, 20 homes, the nested subsets (seed 2026), each trained and scored on its own homes and also scored as part of the all-28 reference.
- Local epochs: 1.
- Participation: 50% per round.
- Dropout: 20%, 40%, 60%, 80%, with a 20 s round deadline as in the pilots (time under dropout mostly measures this deadline).
- Persistent non-participation: 3, 7, 14 homes held out (seed 2027), scored with the shared model and after fine-tuning; the new-resident curve (1, 3, 7, 14 labelled days, local against fine-tuned) for the same sets, from these runs' final shared models (`new_resident_curve.py --split test`).
- Constrained network: all 28 homes, 1 Mbit/s and 100 ms delay on the federation broker's port (`tc netem`, which works in WSL), the 600 s round deadline of the other runs so no update is lost; the result is time per round and time to 95%.
- Raspberry Pi: one home on a Pi 5 in a 28-home run, as a feasibility check (system result, not an RQ2 level).

**RQ2 test report**: one read-only script, run once after every main run has finished; until then no script prints an RQ2 test score (the progress script `simulator/grid_status.py` prints rounds and times only). Before any test score it checks that each main run's validation score reproduces its pilot (a difference above 0.001 is reported). Reported per level: test macro-F1 mean ± sd over seeds (shared model; household and real-home levels also after fine-tuning), worst home, paired difference by seed against the reference (household 28 clients in the simulator, all 28 homes on the harness), rounds and time to 95% on validation, and bytes. A gap smaller than the seed standard deviation is reported as no difference.

## Exploratory results

The seed-0 sweep of federated settings was scored on test data. It is exploratory: it informed which settings the validation grid searched, and is not used for selection. This is disclosed in the method.

The baselines' test scores at the default settings (learning rate 0.001, batch 128) were also seen before this protocol (RESULTS.md, T-base). Those are now the selected settings for all three baselines: the tie rule chose batch 128 mechanically from validation scores, but the settings' test scores were not unseen. The same holds for FedAvg at the selected settings (T-fed, five seeds) and for FedAvg + fine-tuning at seed 0 (T-ft). The test run reproduced all of these. This is disclosed in the method.

## Open items

- [x] Rounds-to-target threshold: 95% of the run's own final validation score, 3-round moving average (3 Dec)
- [x] Communication accounting boundary for the central-upload comparison (3 Dec)
- [x] Fine-tuning settings: 5 epochs, learning rate ÷ 3 (26 Nov)
- [x] Whether to extend the federated learning-rate grid above 0.05: lr 0.1 checked on validation; 0.05 kept under the selection rule
- [x] Supervisor: not required; the simulator stands in place of TensorFlow Federated (13 Dec)
- [x] Per-class reporting: recall and F1 with support, no minimum, from saved outputs after the RQ2 test report (13 Dec)
- [x] Rounds for the RQ2 main runs: 120, round 61 alongside, from the simulator grid (13 Dec)
- [ ] Constrained network: one shared 1 Mbit/s link for all homes, or one per home. Fixed here before that run; it changes timing, not the learning
- [x] Harness RQ2 main-run script and a test mode for `new_resident_curve.py` (14 Dec); the constrained network and the Pi are added to it once fixed
- [ ] Raspberry Pi: in the main runs or not
- [ ] RQ2 test report: design shown before code
