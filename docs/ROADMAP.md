# Roadmap

Milestones from the project plan's seminar dates. Tick items as they finish; move anything that slips to the next week with a note.

| Seminar | Plan milestone | Status |
|---|---|---|
| 23 Oct | Plan presented | Done |
| 6 Nov | Dataset audit; TFF environment tested | Done |
| 13 Nov | Replay harness over MQTT; time splits and windows | Done |
| 19 Nov | Local-only and centralised baselines | Done |
| 27 Nov | Baseline results; tuning budget declared | Done |
| 4 Dec | FedAvg on household partitions; bytes per round | Done early |
| 11 Dec | Pilot tuning; scenario settings drafted | Tuning done early; RQ2 scenarios open |
| 16 Dec | Protocol frozen; first main-experiment runs | Next |
| 14 Jan | Presentation: results for RQ1 and RQ2 | Planned |

## Week of 23 November

- [x] Validation runs: context length (all systems) and federated batch size → keep defaults
- [x] First run with one home on a Raspberry Pi 5
- [x] Pi fixes, repository clean-up
- [x] Progress deck for 27 November
- [x] Fine-tuning grid on validation → 5 epochs, learning rate ÷ 3; meets the acceptance target on validation
- [x] Commit these docs

## Week of 30 November

- [ ] Rounds-to-target script from existing logs; fix the threshold
- [ ] Speed-ups: thread limit per gateway; skip replay when stores match
- [ ] Test-run script: each system once at its selected setting, five seeds, federated + fine-tuning included
- [ ] Final RQ1 test run, commit tagged
- [x] Simulator, step 1: household split; equivalence check against the harness (five seeds, within 0.005). Passed 10 Dec: difference −0.0001
- [ ] Pinned root `requirements.txt`; commit hash in every results folder
- [ ] Supervisor answers: simulator in place of TFF; Pi scope

## Week of 7 December

- [ ] Simulator, step 2: synthetic clients (IID, Dirichlet α = 1.0 and 0.1, unequal volumes, client counts). 60-round pilot done 10 Dec (`sim_rq2_pilot.sh`); full grid at 120 rounds, all client counts (`sim_rq2_grid.sh`)
- [ ] RQ2 scenario list: one-factor comparisons; which run on the harness, which in the simulator
- [ ] Harness: participation (`fraction` 0.5) and dropout (`dropout_p` 0.2, 0.4) pilot runs (already implemented)
- [ ] Define the communication accounting boundary; central-upload size
- [ ] PROTOCOL.md completed

## 14 to 16 December

- [ ] Protocol frozen and signed off
- [ ] RQ2 grid scripted, ready to run unattended from 17 December

## 17 December to 13 January

- [ ] RQ2 main experiments (simulator and harness)
- [ ] Spot checks on the harness for a client count and a dropout level
- [ ] Constrained network test: 1 Mbit/s, 100 ms
- [ ] 28-home run with one home on the Pi
- [ ] Results, figures, report draft, presentation slides

## Later ideas (not committed)

- Vectorised simulator (all clients in one batched computation) if the RQ2 grid doesn't fit the time
- Extend the federated learning-rate grid above 0.05
- Larger FedProx mu values under strong label skew
- Per-class and worst-home analysis
- Thesis scope beyond the course: local LLM assistance, TLS and authenticated clients, update leakage and differential privacy (from the proposal)
