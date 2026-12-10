# Evaluation protocol

**Status: draft.** To be frozen on 16 December 2026 and signed off by the supervisor. After the freeze, changes go into DECISIONS.md with a reason, and earlier results stay as they were.

## Data

- 28 CASAS homes, chosen by the feasibility audit.
- Default dataset `cap60_noother_ctx`: 60-second windows, 10 activity classes, 5- and 15-minute context features.
- Per-home split by time: 70% train, 10% validation, 20% test. Windows crossing a split boundary are dropped. The split is the same for every system.

## Metrics

- **Primary**: macro-F1 per home, then the mean over homes. Also the worst home.
- **Secondary**: accuracy; per-class recall and per-class test support **[to add]**.
- **Efficiency (convergence)**: rounds until the 3-round trailing moving average of mean validation macro-F1 reaches 95% of the run's own final score (round 61, the final shared model), minus 1, since round r scores the model after r − 1 training rounds. Also the elapsed time and model bytes up to that round. A share of each run's own final rather than a common absolute target, because RQ2 levels differ in home sets and ceilings. A run whose last 10 rounds average more than 0.005 above the 10 before is flagged as still rising. Measured on validation only. Fixed 3 Dec 2026, before the test run (`harnessv2/convergence_comm_report.py`).
- **Communication**: federated = model payload bytes down (to every online home) and up (updates received) in training rounds 1 to 60, as counted by the coordinator (`rounds.csv`), in total and up to the convergence round. Score messages and MQTT/TCP overhead are not counted (broker counters, if reported, are reported separately); delivering the final model adds one download per home. Central = one upload of the same homes' training and validation windows, as float32 model inputs plus a 2-byte label, and as the compressed parquet share. Federated learning is not assumed to use fewer bytes. Fixed 3 Dec 2026.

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

## Environments

- **Harness**: RQ1 results, measured communication, the Raspberry Pi, the constrained-network test, and RQ2 levels it can express (client counts via `homes`, participation via `fraction`, dropout via `dropout_p`).
- **Simulator**: RQ2 levels that need synthetic clients (IID, Dirichlet α = 1.0 and 0.1, unequal volumes). Used only after it matches the harness on `all28_ctx` within 0.005 mean macro-F1 over five seeds.
- Synthetic clients come from the 28 homes' training windows only: 28 clients; IID; Dirichlet label skew (α = 1.0, 0.1); unequal volumes (sizes from Dirichlet(0.5), at least 100 windows each). The final shared model is scored on every real home; synthetic clients get no fine-tuning.
- Every reported number states which environment produced it.

## RQ2 design

One-factor comparisons around the selected configuration, not the full Cartesian product (as the proposal states):

| Factor | Levels |
|---|---|
| Clients | 5, 10, 20 |
| Data distribution | IID, natural household split, Dirichlet α = 1.0 and 0.1 |
| Data volume | Balanced, unequal |
| Participation | 50%, 100% |
| Dropout | 0%, 20%, 40% |
| Persistent non-participation | 0, 3, 7, 14 of 28 homes never train; they are scored with the shared model (no labels) and after fine-tuning |
| Network | Normal; constrained (1 Mbit/s, 100 ms) |

RQ2 main runs report test macro-F1, mean over homes and five seeds, like RQ1: nothing is selected in RQ2, so each level is scored once. The pilots are validation (9 Dec).

## Exploratory results

The seed-0 sweep of federated settings was scored on test data. It is exploratory: it informed which settings the validation grid searched, and is not used for selection. This is disclosed in the method.

The baselines' test scores at the default settings (learning rate 0.001, batch 128) were also seen before this protocol (RESULTS.md, T-base). Those are now the selected settings for all three baselines: the tie rule chose batch 128 mechanically from validation scores, but the settings' test scores were not unseen. The same holds for FedAvg at the selected settings (T-fed, five seeds) and for FedAvg + fine-tuning at seed 0 (T-ft). The test run reproduced all of these. This is disclosed in the method.

## Open before the freeze

- [x] Rounds-to-target threshold: 95% of the run's own final validation score, 3-round moving average (3 Dec)
- [x] Communication accounting boundary for the central-upload comparison (3 Dec)
- [x] Fine-tuning settings: 5 epochs, learning rate ÷ 3 (26 Nov)
- [x] Whether to extend the federated learning-rate grid above 0.05: lr 0.1 checked on validation; 0.05 kept under the selection rule
- [ ] Supervisor: simulator in place of TensorFlow Federated
- [ ] Per-class reporting and minimum test support per class
- [ ] Rounds for the RQ2 main runs (60 or 120), from the simulator grid pilot
