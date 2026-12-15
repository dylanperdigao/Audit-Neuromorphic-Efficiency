"""Selects one model per study with a single rule and exports it to models/.

Rule: best validation accuracy among the study's COMPLETE trials (all with the same budget); on a tie, the oldest
trial. The model is rebuilt with sinabs layers (CPU, batch 1) from the checkpoint and saved as
models/<DATASET>-E<epochs>-<THR|THRLR>.pth, the format read by test-gpu.py and test-speck.py.
Writes models/selection.csv with the budget, the number of trials per state and the selected hyperparameters.
Only exports studies that have reached their budget (the selected model is final); --include-incomplete also exports
the others, with the best provisional model. With --status it only shows the training progress and exports nothing.
"""
import argparse
import csv
import glob
import hashlib
import os
import sys

import optuna
import sinabs.layers as sl
import torch
from optuna.trial import TrialState

PATH = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PATH)

from modules.data import CONFIG, input_size  # noqa: E402
from modules.SpeckNet import SpeckNet  # noqa: E402


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def select(study):
    complete = [t for t in study.trials if t.state == TrialState.COMPLETE]
    best_value = max(t.value for t in complete)
    return min((t for t in complete if t.value == best_value), key=lambda t: t.number)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default=f"{PATH}/results/optuna")
    parser.add_argument("--checkpoint-dir", type=str, default=f"{PATH}/checkpoints")
    parser.add_argument("--models-dir", type=str, default=f"{PATH}/models")
    parser.add_argument("--status", action="store_true", help="Only shows the progress of the studies")
    parser.add_argument("--include-incomplete", action="store_true", help="Also exports studies that have not reached their budget yet")
    args = parser.parse_args()

    os.makedirs(args.models_dir, exist_ok=True)
    rows = []
    for db in sorted(glob.glob(f"{args.results_dir}/*.db")):
        study_name = os.path.basename(db).replace(".db", "")
        study = optuna.load_study(study_name=study_name, storage=f"sqlite:///{db}")
        dataset = study_name.split("-")[0]
        budget = study.user_attrs.get("budget")
        states = {s.name: sum(t.state == s for t in study.trials) for s in (TrialState.COMPLETE, TrialState.PRUNED, TrialState.FAIL, TrialState.RUNNING)}
        if args.status:
            complete = [t for t in study.trials if t.state == TrialState.COMPLETE]
            best = f"{max(t.value for t in complete):.4f}" if complete else "-"
            finished = states["COMPLETE"] + states["PRUNED"]
            print(f"{study_name:24s} {finished:5d}/{budget} finished | complete {states['COMPLETE']:4d} | "
                  f"pruned {states['PRUNED']:4d} | running {states['RUNNING']:2d} | failed/interrupted {states['FAIL']:3d} | best val {best}")
            continue
        if states["COMPLETE"] + states["PRUNED"] < (budget or 0):
            if not args.include_incomplete:
                print(f"{study_name}: {states['COMPLETE'] + states['PRUNED']}/{budget} trials finished; not exported yet.")
                continue
            print(f"Warning: {study_name} has {states['COMPLETE'] + states['PRUNED']}/{budget} trials finished (provisional model).")
        best = select(study)
        ckpt_path = f"{args.checkpoint_dir}/{study_name}/t{best.number:05d}.pt"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = SpeckNet(thresholds=ckpt["thresholds"], input_size=input_size(dataset)[0], num_classes=CONFIG[dataset]["num_classes"],
                         batch_size=1, backend=sl, device=torch.device("cpu")).model
        missing, unexpected = model.load_state_dict(ckpt["conv_weights"], strict=False)
        assert not unexpected and not [k for k in missing if k.endswith("weight")], (missing, unexpected)
        out = f"{args.models_dir}/{study_name}.pth"
        torch.save(model, out)
        rows.append({
            "model": study_name, "dataset": dataset, "budget": budget, "trials": len(study.trials),
            "complete": states["COMPLETE"], "pruned": states["PRUNED"], "failed": states["FAIL"],
            "selected_trial": best.number, "val_acc": best.value,
            "ties_at_best": sum(t.state == TrialState.COMPLETE and t.value == best.value for t in study.trials),
            "lr": ckpt["lr"], **{f"threshold_{i + 1}": v for i, v in enumerate(ckpt["thresholds"])},
            "seed": ckpt["seed"], "split_hash": study.user_attrs.get("split_hash"),
            "gpu": study.user_attrs.get("environment", {}).get("gpu"), "checkpoint_sha256": sha256(ckpt_path),
        })
        print(f"{study_name}: trial {best.number} (val {best.value:.4f}) -> {os.path.relpath(out, PATH)}")
    if args.status or not rows:
        sys.exit(0)
    with open(f"{args.models_dir}/selection.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
