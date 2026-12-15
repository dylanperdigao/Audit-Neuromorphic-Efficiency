"""Reproducible Bayesian optimization (TPE) of the CSNN.

Main properties:
- Training/validation from splits/<DATASET>.json (modules/data.py), with the N-Caltech101 crop fixed.
- Training and validation frames computed once (disk cache, int16) and kept in memory.
- Validation on the full set (no drop_last): the batch_size of the IAFSqueeze layers is adjusted for the last batch.
- Fixed budget: exactly --trials finished trials (complete or pruned) per study; failed or interrupted trials do not
  count. One study per SQLite database; it can be interrupted and resumed with the same command.
  Different studies can run in parallel (same GPU or not). A study runs in a single process: if it is already
  running in another one (lock or recent Optuna heartbeat), this process skips it. When a study is resumed, the TPE
  sampler gets the seed seed + number of existing trials (recorded in "resumes"), so that parameters are not repeated.
- Fixed seeds (TPE sampler, initialization and batch order of each trial); deterministic cuDNN.
- Compact checkpoint (convolution weights + hyperparameters) of EVERY complete trial; the model is selected later by
  select-models.py with a single rule (best validation accuracy; tie -> oldest trial).
- Versions, GPU and split hash are recorded in the study.
- Frozen trials: if no weight changes during a full epoch (zero gradients, e.g. a network that emits no spikes), the
  network can no longer change and every remaining epoch would give the same validation accuracy. The remaining
  epochs are not trained; the same accuracy is reported for each of them, so the pruner and the sampler see exactly
  what a full run would give. The trial records "frozen_after_epoch".
- --no-pruning: every trial trains for all its epochs. The pruner is recorded in the study ("pruner") and a study cannot be resumed with a different one.
- A file <results-dir>/<study>.remote (with the name of the other server) marks a study that runs on another server:
  this process skips it. Once that server finishes, its database and checkpoints are copied here.
- --worker K: several processes (K = 0, 1, ...) run the same study at once, each one trial at a time. Each worker has
  its own TPE seed (seed + existing trials + 1000003 * (K + 1)) and the TPE "constant liar", so concurrent workers do
  not propose the same parameters; the per-trial seed (seed + trial number) does not change. The order of the trials
  then depends on timing, so the search is no longer reproducible as a sequence (each trial still is), and the study
  can end with up to (workers - 1) trials above the budget. Recorded in "resumes_worker<K>". A worker does not run
  while a single-process run holds the study, and vice versa.
"""
import os

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import platform
import random
import sys
import time

import numpy as np
import optuna
import sinabs
import sinabs.layers as sl
import torch
import torch.nn as nn
from optuna.pruners import MedianPruner, NopPruner
from optuna.samplers import TPESampler
from optuna.storages import RetryFailedTrialCallback
from optuna.study import MaxTrialsCallback
from optuna.trial import TrialState

PATH = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PATH)

from modules.data import CONFIG, SplitDataset, input_size, load_splits, split_hash  # noqa: E402
from modules.SpeckNet import SpeckNet  # noqa: E402
from modules.progress import Bar  # noqa: E402

TRAIN_BATCH = {"NMNIST": 1024, "DVSGesture": 64, "NCALTECH101": 64, "POKERDVS": 1}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def environment(device):
    info = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "sinabs": sinabs.__version__, "optuna": optuna.__version__,
            "numpy": np.__version__, "host": platform.node(), "device": str(device)}
    try:
        import tonic
        info["tonic"] = tonic.__version__
    except ImportError:
        pass
    try:
        import sinabs.exodus as exodus
        info["sinabs_exodus"] = getattr(exodus, "__version__", "installed")
    except ImportError:
        pass
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
    return info


def cached_frames(dataset, split_name, data_path, cache_dir):
    """Frames (N, T, P, H, W) and labels of a split, saved to disk as int16 (event counts)."""
    split = load_splits(dataset)
    path = f"{cache_dir}/{dataset}-{split_name}-T{CONFIG[dataset]['time_bins']}-{split_hash(split)}.pt"
    if os.path.isfile(path):
        cached = torch.load(path, weights_only=False)
    else:
        ds = SplitDataset(dataset, split_name, data_path, framed=True)
        frames = []
        with Bar(len(ds), f"{dataset} {split_name} frames", unit="sample", quiet=True, tty=False) as bar:
            for i in range(len(ds)):
                frames.append(torch.from_numpy(ds[i][0]))
                bar.update()
        frames = torch.stack(frames)
        assert frames.max() <= torch.iinfo(torch.int16).max, "Counts above int16"
        cached = {"frames": frames.to(torch.int16), "labels": ds.labels}
        os.makedirs(cache_dir, exist_ok=True)
        tmp = f"{path}.tmp-{os.getpid()}"
        torch.save(cached, tmp)
        os.replace(tmp, path)  # atomic: another process never reads a half-written cache
    return cached["frames"], cached["labels"]


def set_batch_size(model, batch_size):
    for module in model.modules():
        if "batch_size" in vars(module):
            module.batch_size = batch_size


def evaluate(model, frames, labels, batch_size, device):
    model.eval()
    correct = 0
    with torch.no_grad():
        for start in range(0, len(frames), batch_size):
            x = frames[start:start + batch_size].to(device, dtype=torch.float32)
            set_batch_size(model, x.shape[0])
            sinabs.reset_states(model)
            pred = model(x).sum(1).argmax(1).cpu()
            correct += int((pred == labels[start:start + batch_size]).sum())
    set_batch_size(model, batch_size)
    return correct / len(frames)


def running_snapshot(db):
    """(trial_id, heartbeat) of the study's RUNNING trials, read directly from the SQLite database (read-only)."""
    import sqlite3

    if not os.path.isfile(db):
        return ()
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=30)
    try:
        return tuple(con.execute(
            "SELECT t.trial_id, h.heartbeat FROM trials t LEFT JOIN trial_heartbeats h ON h.trial_id = t.trial_id "
            "WHERE t.state = 'RUNNING' ORDER BY t.trial_id").fetchall())
    except sqlite3.OperationalError:
        return ()
    finally:
        con.close()


def claim_study(results_dir, study_name, busy_wait, worker=None):
    """Makes sure the study runs only in this process. Returns the lock (to keep until the end) or None if another
    process is running it: an exclusive lock for processes with this code; for processes without the lock (earlier
    versions), a RUNNING trial whose heartbeat (updated every 60 s) or state changes within busy_wait seconds.
    With worker=K, a shared lock on the study (other workers may run it, a single-process run may not) and an
    exclusive lock for that worker number."""
    import fcntl

    os.makedirs(results_dir, exist_ok=True)
    handle = open(f"{results_dir}/{study_name}.lock", "w")
    try:
        fcntl.flock(handle, (fcntl.LOCK_EX if worker is None else fcntl.LOCK_SH) | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    if worker is not None:
        own = open(f"{results_dir}/{study_name}.worker{worker}.lock", "w")
        try:
            fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            own.close()
            return None
        return handle, own
    db = f"{results_dir}/{study_name}.db"
    first = running_snapshot(db)
    if first:
        print(f"{study_name}: there are RUNNING trials; checking for {busy_wait:.0f} s whether another process is running them...")
        t0 = time.time()
        while time.time() - t0 < busy_wait:
            time.sleep(10)
            if running_snapshot(db) != first:
                handle.close()
                return None
        print(f"{study_name}: RUNNING trials without activity (process ended); resuming.")
    return handle


def objective(trial, args, data, device, backend, study_name):
    seed = args.seed + trial.number
    seed_everything(seed)
    learning_rate = trial.suggest_float("lr", 1e-5, 1e-2, log=True) if args.learnlr else 1e-3
    thresholds = [trial.suggest_float(f"threshold_{i}", 0.1, 10.0, step=0.1) for i in range(1, 6)]
    batch_size = TRAIN_BATCH[args.dataset]
    (x_train, y_train), (x_val, y_val) = data["train"], data["val"]

    model = SpeckNet(thresholds=thresholds, input_size=input_size(args.dataset)[0], num_classes=CONFIG[args.dataset]["num_classes"],
                     batch_size=batch_size, backend=backend, device=device).model
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    generator = torch.Generator().manual_seed(seed)
    curve = []
    frozen = False
    epoch_samples = len(x_train) // batch_size * batch_size
    bar = Bar(args.epochs * epoch_samples, f"{study_name} trial {trial.number}", unit="sample", quiet=True, tty=False)
    for epoch in range(args.epochs):
        if not frozen:
            before = [p.detach().clone() for p in model.parameters()]
            model.train()
            order = torch.randperm(len(x_train), generator=generator)
            n_batches = len(order) // batch_size  # drop_last in training (fixed batch in IAFSqueeze)
            losses = []
            for b in range(n_batches):
                idx = order[b * batch_size:(b + 1) * batch_size]
                x = x_train[idx].to(device, dtype=torch.float32, non_blocking=True)
                y = y_train[idx].to(device)
                sinabs.reset_states(model)
                optimizer.zero_grad()
                loss = nn.functional.cross_entropy(model(x).sum(1), y)
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
                bar.update(batch_size, epoch=f"{epoch + 1}/{args.epochs}")
            acc = evaluate(model, x_val, y_val, batch_size, device)
            curve.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "val_acc": acc})
            # No weight changed in a full epoch: the remaining epochs would repeat this accuracy (see the docstring).
            if all(torch.equal(p, q) for p, q in zip(model.parameters(), before)):
                frozen = True
                trial.set_user_attr("frozen_after_epoch", epoch + 1)
        else:
            bar.update(epoch_samples, epoch=f"{epoch + 1}/{args.epochs} (frozen)")  # not trained (see the docstring)
        trial.report(acc, step=epoch)
        bar.update(0, val_acc=f"{acc:.4f}")
        if trial.should_prune():
            bar.close()
            trial.set_user_attr("curve", curve)
            raise optuna.TrialPruned()

    bar.close()
    trial.set_user_attr("curve", curve)
    trial.set_user_attr("seed", seed)
    os.makedirs(f"{args.checkpoint_dir}/{study_name}", exist_ok=True)
    torch.save({
        "conv_weights": {k: v.detach().cpu() for k, v in model.state_dict().items() if k.endswith("weight")},
        "thresholds": thresholds, "lr": learning_rate, "epochs": args.epochs, "val_acc": acc, "seed": seed,
        "dataset": args.dataset, "batch_size": batch_size, "trial": trial.number, "study": study_name,
    }, f"{args.checkpoint_dir}/{study_name}/t{trial.number:05d}.pt")
    return acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=list(CONFIG))
    parser.add_argument("--epochs", type=int, required=True, choices=[10, 100])
    parser.add_argument("--learnlr", action="store_true", help="Also optimizes the learning rate (LR+THR)")
    parser.add_argument("--trials", type=int, default=1000, help="Total trial budget of the study")
    parser.add_argument("--no-pruning", action="store_true", help="Train every trial for all its epochs (no MedianPruner)")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-path", type=str, default=f"{PATH}/../../data/")
    parser.add_argument("--cache-dir", type=str, default=f"{PATH}/../../data/frames-cache-train")
    parser.add_argument("--results-dir", type=str, default=f"{PATH}/results/optuna")
    parser.add_argument("--checkpoint-dir", type=str, default=f"{PATH}/checkpoints")
    parser.add_argument("--prepare-only", action="store_true", help="Only creates the training/validation frame caches and exits")
    parser.add_argument("--busy-wait", type=float, default=150.0, help="Seconds to watch RUNNING trials before resuming (> 60)")
    parser.add_argument("--worker", type=int, default=None, help="Parallel worker number (0, 1, ...): several workers run the same study at once")
    args = parser.parse_args()

    device = torch.device(args.device)
    backend = sl
    if device.type == "cuda":
        import sinabs.exodus.layers as sel
        backend = sel
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    study_name = f"{args.dataset}-E{args.epochs}-{'THRLR' if args.learnlr else 'THR'}"
    remote = f"{args.results_dir}/{study_name}.remote"
    if not args.prepare_only and os.path.isfile(remote):
        with open(remote) as f:
            print(f"{study_name}: runs on another server ({f.read().strip()}); skipping. Delete {remote} to run it here.")
        sys.exit(0)
    if not args.prepare_only:
        study_lock = claim_study(args.results_dir, study_name, args.busy_wait, args.worker)
        if study_lock is None:
            print(f"{study_name}: already running in another process; skipping.")
            sys.exit(0)
    if args.prepare_only:
        for name in ("train", "val"):
            frames, _ = cached_frames(args.dataset, name, args.data_path, args.cache_dir)
            print(f"{args.dataset} {name}: {tuple(frames.shape)}")
        sys.exit(0)

    os.makedirs(args.results_dir, exist_ok=True)
    storage = optuna.storages.RDBStorage(
        url=f"sqlite:///{args.results_dir}/{study_name}.db", heartbeat_interval=60, grace_period=120,
        failed_trial_callback=RetryFailedTrialCallback(max_retry=3),
    )
    pruner_name = "none" if args.no_pruning else "median(n_startup_trials=5, n_warmup_steps=2)"
    study = optuna.create_study(
        study_name=study_name, storage=storage, load_if_exists=True, direction="maximize",
        sampler=TPESampler(multivariate=True, seed=args.seed),
        pruner=NopPruner() if args.no_pruning else MedianPruner(n_startup_trials=5, n_warmup_steps=2),
    )
    if study.user_attrs.get("pruner", pruner_name) != pruner_name:
        sys.exit(f"{study_name}: the study was created with pruner '{study.user_attrs['pruner']}', not '{pruner_name}' "
                 f"(check --no-pruning and --results-dir)")
    finished = (TrialState.COMPLETE, TrialState.PRUNED)
    if sum(t.state in finished for t in study.trials) >= args.trials:
        print(f"{study_name}: already has {args.trials} finished trials; nothing to do.")
        sys.exit(0)
    t0 = time.perf_counter()
    data = {name: cached_frames(args.dataset, name, args.data_path, args.cache_dir) for name in ("train", "val")}
    print(f"{study_name}: train {tuple(data['train'][0].shape)}, val {tuple(data['val'][0].shape)} ({time.perf_counter() - t0:.0f} s)")
    study.set_user_attr("pruner", pruner_name)
    study.set_user_attr("environment", environment(device))
    study.set_user_attr("split_hash", split_hash(load_splits(args.dataset)))
    study.set_user_attr("budget", args.trials)
    study.set_user_attr("seed", args.seed)
    n_existing = len(study.trials)
    if args.worker is not None:
        sampler_seed = args.seed + n_existing + 1000003 * (args.worker + 1)
        study.sampler = TPESampler(multivariate=True, seed=sampler_seed, constant_liar=True)
        key = f"resumes_worker{args.worker}"
        study.set_user_attr(key, study.user_attrs.get(key, []) + [{"at_trials": n_existing, "sampler_seed": sampler_seed, "constant_liar": True}])
    elif n_existing and sum(t.state in finished for t in study.trials) < args.trials:
        # Resume: new deterministic seed (the sequence of a study without interruptions does not change)
        study.sampler = TPESampler(multivariate=True, seed=args.seed + n_existing)
        study.set_user_attr("resumes", study.user_attrs.get("resumes", []) + [{"at_trials": n_existing, "sampler_seed": args.seed + n_existing}])
    remaining = args.trials - sum(t.state in finished for t in study.trials)
    if remaining > 0:
        study.optimize(
            lambda trial: objective(trial, args, data, device, backend, study_name),
            n_trials=remaining,
            callbacks=[MaxTrialsCallback(args.trials, states=finished)],
            n_jobs=1,
        )
    print(f"{study_name}: {len(study.trials)} trials, best val {study.best_value:.4f} (trial {study.best_trial.number})")
