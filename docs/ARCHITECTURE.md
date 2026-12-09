# Architecture

DUC trains an activity-recognition model across smart homes without moving raw sensor data. It has one data pipeline and two execution environments: the **harness**, which runs federated learning as real MQTT traffic between processes (and devices), and the **simulator**, which runs the same learning in one process for experiments the harness cannot express.

## 1. Data pipeline

```
CASAS raw files ──► audit/ ──► data/interim/events/<home>.parquet ──► pipelinev2/build_dataset.py ──► data/processed/<dataset>/
                   parse, profile,          (cleaned events per home)          windows, splits, features            schema.json + one parquet per home
                   inventory, feasibility
```

- **Audit** (`audit/scripts/`): `parse_casas.py`, `profile_homes.py`, `inventory.py`, `feasibility.py`. Output: cleaned event tables, a common sensor schema, a label mapping, and the feasibility reports that chose 28 of the 30 homes.
- **Windows** (`pipelinev2/windows.py`): 60-second windows (`audit/config.py`, `WINDOW_SECONDS`). Each window holds per-sensor event counts and time-of-day features.
- **Context features** (optional): counts per sensor over the previous 5 and/or 15 minutes, added as extra columns. They use earlier windows only, so a live gateway can compute them.
- **Splits**: per home, by time: 70% train, 10% validation, 20% test (`audit/config.py`, `SPLITS`). Windows that cross a split boundary are dropped.
- **Datasets** (`data/processed/`):

| Dataset | Content |
|---|---|
| `cap60_noother` | Original input: 60-day cap, "other" activity excluded |
| `cap60_noother_ctx` | **Default.** Same, plus 5- and 15-minute context |
| `cap60_noother_ctx5` | Plus 5-minute context only |
| `cap60_noother_ctx15` | Plus 15-minute context only |
| `cap60_other` | "Other" activity kept |
| `full_noother` | No 60-day cap **[check: meaning of the cap]** |

## 2. Model and baselines

- **Model** (`pipelinev2/common.py`, `settings.py`): MLP, Dense 128 → Dropout 0.2 → Dense 64 → Dropout 0.2 → softmax over 10 classes.
- **Baselines** (`pipelinev2/baselines.py`), Adam optimiser, up to 30 epochs, early stopping on validation loss (patience 5):
  - *Local*: one model per home, trained on that home only.
  - *Central*: one model on all homes' pooled training data. A reference only; not a privacy-preserving system.
  - *Fine-tuned*: the central model, then trained briefly on each home (learning rate divided by `FT_DIV`).
- Output: `results/baselines/<dataset><tag>/results.csv`, one row per setup, seed and home, with test and validation macro-F1.

## 3. Harness (`harnessv2/`)

### Components

| Component | Role |
|---|---|
| `brokers.py` | Starts two Mosquitto brokers with per-home accounts and access rules. **Home broker** on 127.0.0.1:18830 (sensor traffic stays on the device). **Federation broker** on :18840 (model traffic). |
| `replay.py` | Plays each home's recorded events and labels onto the home broker, standing in for real sensors |
| `gateway.py` | One per home. Builds windows from the stream into a local SQLite store (`data/gateways/<home>.sqlite`), trains locally (SGD, FedProx term), can drop its update (`dropout_p`), can fine-tune (`personalise`), reports validation and test scores |
| `verify_windows.py` | Checks each gateway's store against the offline dataset, row for row. Must pass before training |
| `check_access.py` | Checks that a home cannot publish as, or read, another home |
| `coordinator.py` | Selects clients each round (`fraction`), publishes the global model, waits until `deadline_s`, retries, averages with FedAvg (`aggregation.py`, sample-weighted), saves a checkpoint, scores the final model, optionally runs fine-tuning |
| `recorder.py` | Logs every federation message and its size: the communication measurement |
| `messages.py` | Message format (version 1): JSON header plus weight arrays |

### Topics

| Broker | Topic | Content |
|---|---|---|
| Home | `home/{home}/events` | Sensor events |
| Home | `home/{home}/labels` | Activity annotations (separate from sensors) |
| Home | `home/{home}/predictions`, `home/{home}/status` | Gateway predictions; retained "ready" |
| Federation | `fl/global` | Retained: the current round's model and settings |
| Federation | `fl/round/{round}/update/{home}` | A home's weights and sample count |
| Federation | `fl/round/{round}/metrics/{home}` | A home's scores (validation and test) |
| Federation | `fl/status/{home}` | Retained status; "offline" as last will |

Only model weights, sample counts and scores cross the federation broker. Events, windows and labels never leave the home broker.

### One round

1. The coordinator publishes the global model with the round settings: selected homes, client learning rate, local epochs, batch size, FedProx mu, dropout probability, deadline.
2. Each selected gateway trains on its training windows and publishes its weights and sample count, unless it drops out.
3. Each gateway scores the model on its own validation and test windows and publishes only the scores.
4. The coordinator averages the updates it received, weighting each home by its sample count, and starts the next round.
5. After the last round, the final model is scored on every home (round `rounds + 1`). With `personalise_epochs > 0`, each home then fine-tunes a copy and reports scores (round `rounds + 2`); those weights are never sent.

### Scenario file (`harnessv2/scenarios/*.json`)

| Key | Default | Meaning |
|---|---|---|
| `rounds` | 20 | Training rounds |
| `fraction` | 1.0 | Share of available homes selected per round |
| `local_epochs` | 1 | Epochs per round on each home |
| `batch_size` | 128 | Local batch size |
| `client_lr` | 0.05 | Client SGD learning rate |
| `mu` | 0.0 | FedProx proximal term; 0 is FedAvg |
| `dropout_p` | 0.0 | Chance a selected home drops its update |
| `deadline_s`, `min_clients`, `max_retries` | 120, 2, 2 | Round timing and retry rules |
| `homes` | all | Subset of homes, for client-count experiments |
| `personalise_epochs`, `personalise_div` | 0, 3.0 | Per-home fine-tuning after training; learning rate = `client_lr / personalise_div` |
| `class_weight` | false | Class-weighted loss |
| `seed` | 0 | Seed for initial weights, selection and dropout |

`all28_ctx.json` is the default: 60 rounds, 5 local epochs, batch 128, client learning rate 0.05, mu 0.

### Run outputs (`results/harness/<run>/`)

`rounds.csv` (per round: selected, updates, mean and worst test F1, bytes down and up, seconds), `metrics.csv` (per round and home: test and validation macro-F1 and accuracy), `checkpoint.npz` and `state.json` (resume), `scenario.json`, `traffic.csv` and `traffic_summary.md` (recorder).

### Deployment

- **One machine** (default): every broker and gateway on the laptop (WSL).
- **One home on a Raspberry Pi 5**: `pi_bundle.py` packs one home's code and data and writes `duc.env`. The Pi runs that home and the federation broker (`pi_setup.sh`, `pi_run.sh`); the laptop runs the coordinator, recorder and other homes (`server_run.sh`), connecting out to the Pi. Delete `harnessv2/duc.env` afterwards. First run: 26 November 2026, 5 homes (see RESULTS.md).

## 4. Simulator

One Python process that reads the same processed dataset, builds clients, trains them with the same model, training step and FedAvg as the harness, and writes the same output files into `results/sim/<run>/`, so the selection and report scripts work on both.

- **Client builder**: one client per home (reproduces the harness), IID (windows pooled and dealt at random), Dirichlet label skew (α = 1.0, 0.1), unequal volumes, any client count. Synthetic clients use the homes' training windows only; each home's test windows stay untouched.
- **Scoring**: every round, the shared model on each real home's validation and test windows, as the harness does; household runs also fine-tune per home (round 62). Synthetic clients get no fine-tuning.
- **Communication**: payload bytes computed from model size, clients and rounds; never presented as measured traffic.
- **Trust**: before use, harness and simulator run `all28_ctx` with five seeds; mean macro-F1 must agree within 0.005. Repeated whenever the training code changes.
- The simulator keeps its own copy of the training step through the RQ2 main runs, so the harness stays untouched (DECISIONS.md, 9 Dec). Code: `simulator/sim.py`; check: `sim_check.sh` and `simulator/sim_check.py`.

## 5. Orchestration and analysis scripts

| Script | Purpose |
|---|---|
| `run_from_scratch.sh` | Full pipeline from raw data, 35 stages, resumable (`RESUME_DIR`) |
| `run_ctx_variants.sh`, `harnessv2/run_ctx_batch.sh` | Federated runs on the context variants (overlap; to merge) |
| `tune_baselines.sh` | Baseline grid on validation |
| `tune_fed.sh` | Federated grid on validation |
| `tonight_validation.sh` | Context length (all systems) and federated batch size, validation |
| `tune_finetune.sh` | Per-home fine-tuning grid, resuming the finished FedAvg runs |
| `harnessv2/select_best.py` | Best setting per system → `results/tuning/best.json` |
| `harnessv2/validation_report.py` | Context, batch and fine-tuning tables → `results/tuning/` |
| `harnessv2/summarize_runs.py`, `collect_results.py`, `plot_results.py` | Summaries and charts (overlap; to consolidate) |
| `harnessv2/run_sample.sh`, `pipelinev2/run_sample.sh` | Smoke tests on generated sample data |
