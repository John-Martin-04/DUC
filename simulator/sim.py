"""Learning simulator: FedAvg in one process, for the RQ2 levels the harness cannot express.

Same data, model, training step and FedAvg as the harness, without brokers or gateways:
  data        the processed dataset (pipelinev2/build_dataset.py), read with common.load_dataset / xy
  model       common.build_model, SGD at the client learning rate, the FedProx term as in gateway.py
  training    a copy of gateway.py's training step (DECISIONS.md, 26 Nov: own copy, harness untouched):
              each round every client starts from the global model, set_seed(seed + round), trains
              local_epochs on its windows in batches of batch_size, and sends weights and its window count
  FedAvg      harnessv2/aggregation.fedavg (sample-weighted), the same function the coordinator uses

Clients (--partition), always built from the 28 homes' training windows only; validation and test
windows are never moved:
  household   one client per home: reproduces the harness, used for the equivalence check;
              --homes-from K trains only the K homes in results/tuning/client_subsets.json (as the
              harness client-count runs) while every real home is still scored
  iid         all training windows pooled, shuffled and dealt into --clients equal parts
  dirichlet   label skew: each class's windows split across clients by Dirichlet(--alpha) shares
  unequal     IID labels, client sizes drawn from Dirichlet(0.5), each at least --min-size windows
The partition is drawn with --partition-seed (default: the run seed), so seeds vary it too.
Synthetic clients always share out all 28 homes' training windows, so --clients changes how many
clients split the same data, not how much data there is.

Scoring, as in the harness: every round the global model is scored on each real home's validation
and test windows before training, so round r shows the model after r - 1 rounds and round
rounds + 1 is the final shared model. With --partition household and --personalise-epochs > 0,
round rounds + 2 fine-tunes the final model per home (lr / --personalise-div), as gateway.py does.
Synthetic clients are not homes, so they get no fine-tuning (DECISIONS.md, 9 Dec).

Writes results/sim/<name>/: scenario.json, clients.csv, metrics.csv and rounds.csv in the harness's
columns (so the report scripts read both), and checkpoint.npz (the final shared model). Bytes in
rounds.csv are computed from the model messages the harness would send (messages.pack), not measured.

Usage (from DUC/simulator)
  python sim.py --data ../data/processed/cap60_noother_ctx --partition household --seed 0
  python sim.py --data ../data/processed/cap60_noother_ctx --partition dirichlet --alpha 0.1 --seed 0
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harnessv2"))
sys.path.insert(0, str(ROOT / "pipelinev2"))

import settings as S                                   # noqa: E402
from aggregation import fedavg                         # noqa: E402
from common import build_model, load_dataset, macro_f1, set_seed, xy   # noqa: E402
import messages as M                                   # noqa: E402

PARTITIONS = ("household", "iid", "dirichlet", "unequal")
UNEQUAL_CONCENTRATION = 0.5


# ---------------------------------------------------------------- clients
def build_clients(train: dict[str, tuple[np.ndarray, np.ndarray]], partition: str, n_clients: int,
                  alpha: float, min_size: int, seed: int, members: list[str] | None = None) -> tuple[list[str], list[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """Returns client names, each client's row indices into the pooled arrays, and the pooled X, y, home."""
    homes = list(train)
    x = np.concatenate([train[h][0] for h in homes])
    y = np.concatenate([train[h][1] for h in homes])
    home = np.concatenate([np.full(len(train[h][1]), h) for h in homes])
    if partition == "household":
        starts = np.cumsum([0] + [len(train[h][1]) for h in homes])
        keep = [i for i, h in enumerate(homes) if not members or h in members]
        return [homes[i] for i in keep], [np.arange(starts[i], starts[i + 1]) for i in keep], x, y, home
    rng = np.random.default_rng(seed)
    n = len(y)
    names = [f"c{i:02d}" for i in range(n_clients)]
    if partition == "iid":
        return names, [np.sort(p) for p in np.array_split(rng.permutation(n), n_clients)], x, y, home
    if partition == "unequal":
        if n < n_clients * min_size:
            raise SystemExit(f"{n} windows cannot give {n_clients} clients at least {min_size} each")
        share = rng.dirichlet([UNEQUAL_CONCENTRATION] * n_clients)
        sizes = min_size + np.floor(share * (n - n_clients * min_size)).astype(int)
        sizes[np.argmax(sizes)] += n - sizes.sum()
        cuts = np.cumsum(sizes)[:-1]
        return names, [np.sort(p) for p in np.split(rng.permutation(n), cuts)], x, y, home
    # dirichlet: per class, split its windows across clients by Dirichlet(alpha) shares
    for attempt in range(1000):
        parts = [[] for _ in range(n_clients)]
        for c in np.unique(y):
            idx = rng.permutation(np.flatnonzero(y == c))
            cuts = (np.cumsum(rng.dirichlet([alpha] * n_clients)) * len(idx)).astype(int)[:-1]
            for i, chunk in enumerate(np.split(idx, cuts)):
                parts[i].append(chunk)
        parts = [np.sort(np.concatenate(p)) for p in parts]
        if min(len(p) for p in parts) >= min_size:
            return names, parts, x, y, home
    raise SystemExit(f"no Dirichlet({alpha}) draw in 1000 gave every client at least {min_size} windows")


def describe_clients(names, parts, y, home, n_classes) -> pd.DataFrame:
    rows = []
    for name, p in zip(names, parts):
        counts = np.bincount(y[p], minlength=n_classes)
        rows.append(dict(client=name, n_train=len(p), classes_present=int((counts > 0).sum()),
                         largest_class_share=round(float(counts.max() / max(len(p), 1)), 3),
                         homes_present=int(len(np.unique(home[p])))))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- run
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--partition", choices=PARTITIONS, default="household")
    ap.add_argument("--clients", type=int, default=28, help="number of synthetic clients (not for household)")
    ap.add_argument("--homes-from", type=int, default=None,
                    help="household only: train only this subset size from results/tuning/client_subsets.json")
    ap.add_argument("--alpha", type=float, default=1.0, help="Dirichlet concentration (dirichlet only)")
    ap.add_argument("--min-size", type=int, default=100, help="fewest windows per synthetic client")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--partition-seed", type=int, default=None, help="default: the run seed")
    ap.add_argument("--rounds", type=int, default=60)
    ap.add_argument("--client-lr", type=float, default=0.05)
    ap.add_argument("--local-epochs", type=int, default=5)
    ap.add_argument("--mu", type=float, default=0.0)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--personalise-epochs", type=int, default=5)
    ap.add_argument("--personalise-div", type=float, default=3.0)
    ap.add_argument("--name", default=None, help="default: sim_<partition>[_a<alpha>]_s<seed>")
    args = ap.parse_args()

    import tensorflow as tf
    schema, data = load_dataset(args.data)
    homes, n_classes = schema["homes"], len(schema["classes"])
    split = lambda h, s: xy(data[h][data[h]["split"] == s], schema)
    train = {h: split(h, "train") for h in homes}
    evals = {h: (split(h, "val"), split(h, "test")) for h in homes}
    pseed = args.seed if args.partition_seed is None else args.partition_seed
    members = None
    if args.homes_from:
        if args.partition != "household":
            raise SystemExit("--homes-from is for the household partition; use --clients for synthetic clients")
        members = json.loads((S.RESULTS_DIR / "tuning" / "client_subsets.json").read_text())[str(args.homes_from)]
    tag = args.partition + (f"_a{args.alpha:g}" if args.partition == "dirichlet" else "") + \
        ("" if args.partition == "household" or args.clients == 28 else f"_k{args.clients}") + \
        (f"_k{args.homes_from}" if members else "")
    name = args.name or f"sim_{tag}_s{args.seed}"
    out = S.RESULTS_DIR / "sim" / name
    out.mkdir(parents=True, exist_ok=True)
    for f in ("metrics.csv", "rounds.csv"):
        (out / f).unlink(missing_ok=True)

    names, parts, x_all, y_all, home_all = build_clients(train, args.partition, args.clients, args.alpha,
                                                         args.min_size, pseed, members)
    describe_clients(names, parts, y_all, home_all, n_classes).to_csv(out / "clients.csv", index=False)
    personalise = args.personalise_epochs if args.partition == "household" else 0
    scenario = {"name": name, "environment": "simulator", "dataset": schema["name"], "partition": args.partition,
                "clients": len(names), "homes": members, "alpha": args.alpha if args.partition == "dirichlet" else None,
                "min_size": args.min_size, "seed": args.seed, "partition_seed": pseed, "rounds": args.rounds,
                "fraction": 1.0, "client_lr": args.client_lr, "local_epochs": args.local_epochs, "mu": args.mu,
                "batch_size": args.batch_size, "dropout_p": 0.0, "class_weight": False,
                "personalise_epochs": personalise, "personalise_div": args.personalise_div}
    (out / "scenario.json").write_text(json.dumps(scenario, indent=1))

    # All homes' validation and test windows in one array each, so one predict call scores every home.
    order = [(h, s) for h in homes for s in (0, 1)]
    x_eval = np.concatenate([evals[h][s][0] for h, s in order])
    bounds = np.cumsum([0] + [len(evals[h][s][1]) for h, s in order])

    # Model, optimizer and FedProx term exactly as gateway.py builds them.
    set_seed(args.seed)
    model = build_model(x_all.shape[1], n_classes)
    weights = model.get_weights()                    # the coordinator's initial model: set_seed(seed), build
    # FedProx term, added only when mu > 0: with mu = 0 (the selected setting) it is exactly zero, and
    # leaving it out keeps the simulator running on Keras versions that refuse a callable add_loss.
    prox_mu = tf.Variable(0.0, trainable=False)
    prox_ref = [tf.Variable(w, trainable=False) for w in model.trainable_weights]
    if args.mu > 0:
        model.add_loss(lambda: 0.5 * prox_mu * tf.add_n(
            [tf.reduce_sum(tf.square(w - g)) for w, g in zip(model.trainable_weights, prox_ref)]))
    model.compile(optimizer=tf.keras.optimizers.SGD(args.client_lr), loss="sparse_categorical_crossentropy")

    def append(fname: str, row: dict) -> None:
        new = not (out / fname).exists()
        with open(out / fname, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

    def score(rnd: int, only: list[str] | None = None, preds: np.ndarray | None = None) -> None:
        if preds is None:
            preds = model.predict(x_eval, batch_size=4096, verbose=0).argmax(axis=1)
        for i, (h, s) in enumerate(order):
            if s == 1 or (only and h not in only):
                continue
            (x_va, y_va), (x_te, y_te) = evals[h]
            pv, pt = preds[bounds[i]:bounds[i + 1]], preds[bounds[i + 1]:bounds[i + 2]]
            row = {"round": rnd, "home": h, "n_test": int(len(y_te)), "classes_in_test": int(len(np.unique(y_te))),
                   "macro_f1": macro_f1(y_te, pt) if len(y_te) else "",
                   "accuracy": float(np.mean(pt == y_te)) if len(y_te) else "",
                   "val_macro_f1": macro_f1(y_va, pv) if len(y_va) else "",
                   "val_accuracy": float(np.mean(pv == y_va)) if len(y_va) else ""}
            append("metrics.csv", row)

    def message_bytes(header: dict, arrays) -> int:
        return len(M.pack(header, arrays))

    t_run = time.time()
    for rnd in range(1, args.rounds + 1):
        t0 = time.time()
        model.set_weights(weights)
        score(rnd)
        down = message_bytes({"run": name, "round": rnd, "attempt": 0, "phase": "train", "selected": names,
                              "seed": args.seed, "client_lr": args.client_lr, "local_epochs": args.local_epochs,
                              "batch_size": args.batch_size, "mu": args.mu}, weights) * len(names)
        updates, up = [], 0
        for cname, p in zip(names, parts):
            model.set_weights(weights)
            for ref, w in zip(prox_ref, model.trainable_weights):
                ref.assign(w)
            prox_mu.assign(args.mu)
            set_seed(args.seed + rnd)
            model.optimizer.learning_rate.assign(args.client_lr)
            model.fit(x_all[p], y_all[p], epochs=args.local_epochs, batch_size=args.batch_size, verbose=0)
            arrays = model.get_weights()
            updates.append((len(p), arrays))
            up += message_bytes({"run": name, "round": rnd, "attempt": 0, "home": cname, "n_train": len(p)}, arrays)
        weights = fedavg(updates)
        np.savez(out / "checkpoint.npz", **{f"w{i}": a for i, a in enumerate(weights)})
        append("rounds.csv", {"round": rnd, "attempts": 1, "selected": len(names), "updates": len(updates),
                              "ignored_messages": 0, "down_bytes": down, "up_bytes": up,
                              "seconds": round(time.time() - t0, 2)})
        print(f"{name}: round {rnd}/{args.rounds} done ({time.time() - t0:.0f} s)", flush=True)

    final = args.rounds + 1                         # the final shared model
    model.set_weights(weights)
    score(final)
    append("rounds.csv", {"round": final, "attempts": 1, "selected": 0, "updates": 0, "ignored_messages": 0,
                          "down_bytes": message_bytes({"run": name, "round": final, "phase": "eval"}, weights) * len(names),
                          "up_bytes": 0, "seconds": ""})
    if personalise > 0:                             # household only: fine-tune per home, as gateway.py does
        rnd = args.rounds + 2
        x_tr_rows = dict(zip(names, parts))
        for h in names:                             # the homes that took part
            model.set_weights(weights)
            prox_mu.assign(0.0)
            p = x_tr_rows[h]
            set_seed(args.seed + rnd)
            model.optimizer.learning_rate.assign(args.client_lr / args.personalise_div)
            model.fit(x_all[p], y_all[p], epochs=personalise, batch_size=args.batch_size, verbose=0)
            i = order.index((h, 0))
            x_h = x_eval[bounds[i]:bounds[i + 2]]
            preds = np.zeros(len(x_eval), dtype=int)
            preds[bounds[i]:bounds[i + 2]] = model.predict(x_h, batch_size=4096, verbose=0).argmax(axis=1)
            score(rnd, only=[h], preds=preds)
    print(f"{name}: finished in {(time.time() - t_run) / 60:.1f} min -> {out}", flush=True)


if __name__ == "__main__":
    main()
