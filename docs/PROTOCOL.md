# Evaluation protocol

**Status: draft.** To be frozen on 16 December 2026 and signed off by the supervisor. After the freeze, changes go into DECISIONS.md with a reason, and earlier results stay as they were.

## Data

- 28 CASAS homes, chosen by the feasibility audit.
- Default dataset `cap60_noother_ctx`: 60-second windows, 10 activity classes, 5- and 15-minute context features.
- Per-home split by time: 70% train, 10% validation, 20% test. Windows crossing a split boundary are dropped. The split is the same for every system.

## Metrics

- **Primary**: macro-F1 per home, then the mean over homes. Also the worst home.
- **Secondary**: accuracy; per-class recall and per-class test support **[to add]**.
- **Efficiency**: rounds and elapsed time to a common validation target. Target: **[open; for example 0.58 validation macro-F1, fixed before the test run]**.
- **Communication**: uplink and downlink payload bytes from the recorder; protocol bytes from the broker counters, reported separately. Compared with a one-time central upload under the same accounting boundary **[boundary to define]**. Federated learning is not assumed to use fewer bytes.

## Seeds and reporting

- Seeds 0 to 4 for every comparison.
- Report the mean ± standard deviation over seeds, paired differences by seed, and the per-home distribution. Five-seed intervals are exploratory.
- Federated runs are scored at their final round. Baselines use early stopping on validation loss.

## Selection rule

- Settings are chosen on **validation scores only**: the highest mean validation macro-F1 over five seeds.
- A gap smaller than the standard deviation across seeds is a tie, and a tie keeps the default.
- The test set is used once, after every setting is fixed. Only the test-run script prints test scores. The commit it runs from is tagged.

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
| Fine-tuned | Learning rate 0.001, batch 64 | 0.693 |
| Local | Learning rate 0.001, batch 64 | 0.675 |
| Federated (FedAvg) | Client learning rate 0.05, 5 local epochs, mu 0, batch 128 | 0.609 |
| Context, all systems | 5 + 15 minutes (default) | — |
| Federated + fine-tuning | FedAvg as above, then 5 epochs per home at learning rate 0.05 ÷ 3 | 0.691 |

## Acceptance target (from the proposal)

Fixed before test evaluation: a positive macro-F1 improvement over local-only training, and no more than a 5-percentage-point gap to centralised training. An engineering target, not statistical proof; missing it is still a result.

## Environments

- **Harness**: RQ1 results, measured communication, the Raspberry Pi, the constrained-network test, and RQ2 levels it can express (client counts via `homes`, participation via `fraction`, dropout via `dropout_p`).
- **Simulator**: RQ2 levels that need synthetic clients (IID, Dirichlet α = 1.0 and 0.1, unequal volumes). Used only after it matches the harness on `all28_ctx` within 0.005 mean macro-F1 over five seeds.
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
| Network | Normal; constrained (1 Mbit/s, 100 ms) |

## Exploratory results

The seed-0 sweep of federated settings was scored on test data. It is exploratory: it informed which settings the validation grid searched, and is not used for selection. This is disclosed in the method.

## Open before the freeze

- [ ] Rounds-to-target threshold
- [ ] Communication accounting boundary for the central-upload comparison
- [x] Fine-tuning settings: 5 epochs, learning rate ÷ 3 (26 Nov)
- [ ] Whether to extend the federated learning-rate grid above 0.05
- [ ] Supervisor: simulator in place of TensorFlow Federated
- [ ] Per-class reporting and minimum test support per class
