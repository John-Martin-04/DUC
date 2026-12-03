# Decision log

Newest first. One row per decision: what was decided, why, and where it shows in the repo. Dates marked "week of" are approximate.

| Date | Decision | Reason | Evidence |
|---|---|---|---|
| 3 Dec 2026 | Persistent non-participation: scenario `holdout` lists homes that receive and score the shared model every round and fine-tune it at the end, but never train. Nested sets of 3, 7 and 14 homes, drawn once (seed 2027) | Stands for homes that join after training (a new resident); same nested design as the client counts. Held-out homes still receive the model, so they count in the download bytes. No effect on runs without `holdout` | `harnessv2/coordinator.py`, `tonight_rq2_holdout.sh`, `harnessv2/holdout_report.py` |
| 3 Dec 2026 | RQ1 test run: retrain all five systems from the commit tagged `rq1-test`, seeds 0 to 4, instead of reading the tuning runs' test columns | One script, one commit, one reading of test; a validation reproduction check shows the retrain matches tuning before any test score is printed | `rq1_test_run.sh`, `harnessv2/rq1_test.py`, `pipelinev2/test_run_baselines.py` |
| 3 Dec 2026 | Report five systems in RQ1: local, central, central + fine-tuning, FedAvg, FedAvg + fine-tuning; no per-home choice between local and fine-tuned | Keeps RQ1 to the systems tuned and named in the protocol; a per-home choice would add another selection step | PROTOCOL.md, Test run |
| 3 Dec 2026 | Local and central fine-tuned at batch 128, not 64 | Batch 64 and 128 tie under the protocol's tie rule (0.6750 ± 0.0039 against 0.6730 ± 0.0025; 0.6930 ± 0.0029 against 0.6925 ± 0.0045), and a tie keeps the default. PROTOCOL.md had listed the raw best | `select_best.py` (tie rule), PROTOCOL.md |
| 3 Dec 2026 | Convergence: rounds until the 3-round moving average of validation macro-F1 reaches 95% of the run's own final score | Comparable across RQ2 levels with different home sets and ceilings; the protocol requires it fixed before the test run | `harnessv2/convergence_comm_report.py` |
| 3 Dec 2026 | Communication boundary: model bytes down and up in training rounds; central = one upload of the same homes' training and validation windows (float32 and parquet) | Same data on both sides; protocol overhead excluded and stated | `harnessv2/convergence_comm_report.py` |
| 26 Nov 2026 | Per-home fine-tuning after FedAvg: 5 epochs, learning rate divided by 3 | 5 epochs beat 1 (0.691 against 0.682 and 0.679); dividing by 1 or 3 ties (0.691 both), so the earlier setting stays | `tune_finetune.sh`, RESULTS.md V-ft |
| 26 Nov 2026 | Report federated + fine-tuning as a system alongside plain FedAvg | On validation it meets the acceptance target (above local and central) and ties the fine-tuned baseline without pooling data | RESULTS.md V-ft |
| 26 Nov 2026 | Run RQ2 levels that need synthetic clients (IID, Dirichlet, unequal volumes) in a new learning simulator; run client counts, participation and dropout on the harness | The harness has one gateway per real home and builds windows from continuous event streams, so mixed or label-selected clients break its windows. The proposal itself pairs a learning simulator with the MQTT harness | This doc set |
| 26 Nov 2026 | Build the simulator from the project's own model, training step and FedAvg, not TensorFlow Federated | Same logic as the harness by design; no second FedAvg implementation to reconcile; avoids TFF version pins. **Supervisor to confirm** | — |
| 26 Nov 2026 | Simulator keeps its own copy of the training step until the final RQ1 test run; shared module afterwards | Avoids touching the harness right before the test run | — |
| 26 Nov 2026 | Simulator trusted only if its five-seed mean is within 0.005 of the harness on `all28_ctx` | 0.005 is the seed-to-seed spread of the default runs (0.599 to 0.604) | — |
| 26 Nov 2026 | Synthetic clients built from training windows only; scored on their own held-out windows and on the 28 homes' test sets | No leakage across the time split; keeps RQ2 comparable with RQ1 | — |
| 26 Nov 2026 | Validate per-home fine-tuning settings (epochs 1 or 5 × learning rate divided by 1 or 3), resuming the finished FedAvg runs | Fine-tuning is the likely route to the acceptance target, and its settings were never chosen on validation | `tune_finetune.sh`, 03f89cd |
| 26 Nov 2026 | Keep the default context (5 + 15 minutes) for all systems | Best for federated (0.609 against 0.601 and 0.593); tied-best for local, central, fine-tuned | `tonight_validation.sh`, d5738f5; RESULTS.md V-ctx |
| 26 Nov 2026 | Keep federated batch 128 | Batch 32, 64, 128 tie (0.610, 0.609, 0.609); 128 is fastest (about 5.5 against 12 minutes per run) | RESULTS.md V-bs |
| 26 Nov 2026 | Stop tracking generated tuning scenarios; ignore Pi bundles | Outputs, not source | a35debb |
| 26 Nov 2026 | Find Mosquitto in `/usr/sbin`; check the federation broker is reachable before a split run | Raspberry Pi OS users don't have `/usr/sbin` on PATH; fail fast instead of hanging | ac052dc |
| 26 Nov 2026 | First run with one home on a Raspberry Pi 5 | Real-device check of the harness | RESULTS.md P-1 |
| 26 Nov 2026 | Restrict the baseline selection glob to the context dataset | A one-seed check on another dataset leaked into the baseline table | 7d5cf13 |
| 19 Nov 2026 | Settings per system fixed from the validation grids (see PROTOCOL.md) | Selection on validation only | `results/tuning/best.json` |
| 18 Nov 2026 | Choose settings on validation scores only; test reported once | The first federated sweep compared settings on test scores, which makes test results optimistic | Validation columns in `baselines.py`, `gateway.py`, `coordinator.py`; `tune_baselines.sh`, `tune_fed.sh`, `select_best.py` |
| 18 Nov 2026 | Raise the replay rate to 10,000 events per second per home | Replays dominated run time | 3d2bb1e |
| Week of 16 Nov | Run script: error trap, resume from a previous run, brokers always restarted; brokers stopped by config path | A run stopped silently; leftover brokers blocked the next run | `run_from_scratch.sh`, `brokers.py` |
| Week of 9 Nov | Add 5- and 15-minute context features | Local macro-F1 rose from 0.541 to 0.649 | `windows.py` |
| Week of 9 Nov | Per-home fine-tuning after FedAvg as an optional final step | Personalisation for heterogeneous homes | `add_personalisation.py`, `gateway.py` |
| Week of 2 Nov | Use the MQTT harness as the execution environment, with the project's own sample-weighted FedAvg | Real message traffic and a path to real devices; TFF only simulates in one process | `harnessv2/`, `aggregation.py` |
| Week of 2 Nov | Keep 28 of 30 CASAS homes; 60-day cap; exclude "other" in the default dataset; 10 classes | Feasibility audit **[check: exact reasons per home]** | `audit/reports/` |
| 23 Oct 2026 | Project 2, federated learning for smart-home IoT; the course covers RQ1 and RQ2 of the thesis proposal | Course scope; the rest stays for the thesis | Project plan |
