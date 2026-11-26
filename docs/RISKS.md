# Risks and open concerns

Highest impact first within each group. Close a row by moving it to "Closed" with the date and how it was resolved.

## Method and results

| ID | Concern | Impact | Mitigation | Status |
|---|---|---|---|---|
| M1 | Plain FedAvg is below local-only training (validation 0.609 against 0.675) | Plain FedAvg misses the acceptance target | Federated + fine-tuning meets it on validation (0.691 against 0.675 local, 0.656 central); report both systems; confirm on test | Mitigated on validation; test pending |
| M2 | RQ2's IID and Dirichlet levels need synthetic clients, which the harness can't express | RQ2 incomplete | Learning simulator, checked against the harness | Planned |
| M3 | Simulator and harness could compute different things | RQ2 results not trustworthy | Five-seed equivalence check, mean within 0.005; repeat after code changes | Open |
| M4 | The seed-0 sweep was scored on test data and informed the validation grid | Mild optimism in the reported test results | Disclose in the method; final selection on validation only | Mitigated, to disclose |
| M5 | Tuning budgets differ: federated searched more settings than the baselines | Unequal comparison | State the budgets in the protocol; batch search added for federated | Mitigated, to state |
| M6 | Selected federated learning rate (0.05) is the top of its grid | A better setting may exist above it | Optional check at 0.1, or state as a limitation | Open |
| M7 | Baselines use Adam with early stopping; federated clients use SGD scored at the final round | Systems not trained identically | State in the method; it reflects how each system is normally run | To state |
| M9 | Rounds-to-target threshold and the communication accounting boundary are not defined | Efficiency and RQ1 cost answers missing | Define before the freeze; compute from existing logs | Open |
| M10 | Rare classes may have little or no test support in some homes | Unstable per-class results | Report per-class support; minimum test windows per class (10) | Open |
| M11 | The plan names TensorFlow Federated; no pipeline code uses it | Method differs from the plan | Simulator fills its role; supervisor to confirm | Asked |
| M12 | Earlier slide said 386,546 training windows; the built dataset has 211,322 | Wrong number in the thesis data section | Recount from the dataset and audit reports | Open **[check]** |

## Engineering

| ID | Concern | Impact | Mitigation | Status |
|---|---|---|---|---|
| E1 | Harness runs are slow: 5.5 to 12 minutes per run, 10 to 12 minutes per replay | Fewer runs fit before deadlines | Thread limit per gateway; skip replay when stores match; simulator for grids | Open |
| E2 | TensorFlow is not pinned for the laptop environment | Results can't be rebuilt exactly | Pinned root `requirements.txt` | Open |
| E3 | Results folders don't record the commit that produced them | Numbers can't be traced to code | Write the git hash into every results folder; tag the test-run commit | Open |
| E4 | Repeated broker and gateway start-up code across four scripts; `pkill` by name | Fragile, easy to break one copy | One `lib.sh`; readiness check instead of `sleep` | Open |
| E5 | `harnessv2/duc.env` left behind after a Pi run points every run at the Pi | Runs fail or hang | `server_run.sh` reachability check; delete after Pi runs | Mitigated |
| E6 | Pi tested only with 5 homes for 20 rounds | Real-device claim limited | 28-home run with one home on the Pi | Open |
| E7 | READMEs out of date (tuning, protocol, context variants, TFF check) | Others can't reproduce | Update after the freeze; these docs in the meantime | Open |
| E8 | `add_personalisation.py`, `archive/`, `audit/env/check_tff.py` are leftovers | Clutter | Remove or tag after the test run | Open |

## Schedule

| ID | Concern | Impact | Mitigation | Status |
|---|---|---|---|---|
| S1 | The protocol freeze on 16 December needs the simulator built and checked, and the RQ2 grid scripted, in under three weeks | Main experiments start late | Simulator first step this week; harness covers client counts, participation and dropout without it | Open |
| S2 | Supervisor decisions (TFF, Pi scope) pending | Rework after the freeze | Asked at the 27 November seminar | Asked |

## Closed

| ID | Concern | Resolution | Date |
|---|---|---|---|
| C1 | Settings chosen on test scores | Validation-only selection | 18 Nov 2026 |
| C2 | Stray result in the baseline selection table | Glob restricted (7d5cf13) | 26 Nov 2026 |
| C3 | Context length and federated batch size not chosen on validation | Validation runs: keep both defaults | 26 Nov 2026 |
| C4 | Mosquitto not found on Raspberry Pi OS | `brokers.py` checks `/usr/sbin` (ac052dc) | 26 Nov 2026 |
| C6 | Fine-tuned federated result rested on one seed | Five-seed fine-tuning grid on validation (0.691 ± 0.002) | 26 Nov 2026 |
| C5 | "Client availability not built" | It is built: `fraction` and `dropout_p` in the scenario files; never run yet | 26 Nov 2026 |
