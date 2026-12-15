"""Reproducible data for training and evaluation (GPU and Speck).

- Samples are identified by the file's relative path, in a SORTED list: tonic uses os.walk, whose order depends on
  the file system (Mac vs. Linux), so index-based splits were not reproducible.
- The splits (train/val/test) are generated once by make-splits.py and saved to splits/<DATASET>.json, with a
  fingerprint of the dataset files (path + size) that is checked every time the split is loaded.
- Validation: N-MNIST stratified 10% of the training set; Poker-DVS 3 samples per class from the training set;
  DVSGesture 3 subjects of the training set (no subject shared between training and validation); N-Caltech101 (no
  official partition) 80/10/10 stratified per class. The test set is the official partition when there is one.
- Preprocessing: N-Caltech101 with a central 180x180 crop of the 240x180 (W x H) sensor and downsampling to 32x32;
  DVSGesture downsampled from 128x128 to 32x32; N-MNIST (34x34) and Poker-DVS (35x35) at native resolution.
"""
import hashlib
import json
import os
import random

import numpy as np
import torch
from numpy.lib import recfunctions
from torch.utils.data import Dataset

SPLITS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "splits")

CONFIG = {
    "NMNIST": {"sensor_size": (34, 34, 2), "crop": None, "target_size": None, "time_bins": 30, "num_classes": 10},
    "POKERDVS": {"sensor_size": (35, 35, 2), "crop": None, "target_size": None, "time_bins": 20, "num_classes": 4},
    "DVSGesture": {"sensor_size": (128, 128, 2), "crop": None, "target_size": (32, 32), "time_bins": 100, "num_classes": 11},
    "NCALTECH101": {"sensor_size": (240, 180, 2), "crop": (180, 180), "target_size": (32, 32), "time_bins": 40, "num_classes": 101},
}
VAL_STRATEGY = {
    "NMNIST": "official test; validation = stratified 10% of the official training set",
    "POKERDVS": "official test; validation = 3 samples per class from the official training set",
    "DVSGesture": "official test; validation = 3 held-out subjects of the official training set",
    "NCALTECH101": "no official split; stratified 80/10/10 (train/val/test) per class",
}


def input_size(dataset):
    cfg = CONFIG[dataset]
    if cfg["target_size"]:
        return (*cfg["target_size"], 2)
    if cfg["crop"]:
        return (*cfg["crop"], 2)
    return cfg["sensor_size"]


def event_transform(dataset):
    """Event transforms, the same on the GPU (before ToFrame) and on the Speck."""
    from tonic import transforms

    cfg = CONFIG[dataset]
    steps, size = [], cfg["sensor_size"]
    if cfg["crop"]:
        steps.append(transforms.CenterCrop(sensor_size=size, size=cfg["crop"]))
        size = (*cfg["crop"], 2)
    if cfg["target_size"]:
        steps.append(transforms.Downsample(sensor_size=size, target_size=cfg["target_size"]))
    return transforms.Compose(steps)


def frame_transform(dataset, time_bins=None):
    from tonic import transforms

    to_frame = transforms.ToFrame(sensor_size=input_size(dataset), n_time_bins=time_bins or CONFIG[dataset]["time_bins"], include_incomplete=True)
    return lambda events: to_frame(events).astype(np.float32)


################
# SOURCE FILES
################
class _Source:
    """Reads events by relative path, with the file list sorted."""

    def __init__(self, dataset, data_path):
        from tonic import datasets

        self.dataset, self.root = dataset, os.path.abspath(data_path)
        self.entries = {}  # relpath -> (loader, label, partition)
        if dataset in ("NMNIST", "DVSGesture"):
            cls = getattr(datasets, dataset)
            for partition in ("train", "test"):
                ds = cls(save_to=self.root, train=partition == "train")
                for i, (path, label) in enumerate(zip(ds.data, ds.targets)):
                    self.entries[self._rel(path)] = ((ds, i), int(label), partition)
        elif dataset == "NCALTECH101":
            ds = datasets.NCALTECH101(save_to=self.root)
            self.label_names = sorted(set(ds.targets))
            names = {name: k for k, name in enumerate(self.label_names)}
            for i, (path, label) in enumerate(zip(ds.data, ds.targets)):
                self.entries[self._rel(path)] = ((ds, i), names[label], "all")
        elif dataset == "POKERDVS":
            # tonic loads the .npy files into memory and does not keep the names: own listing, as tonic does
            for partition in ("train", "test"):
                ds = datasets.POKERDVS(save_to=self.root, train=partition == "train")
                folder = os.path.join(ds.location_on_system, ds.folder_name)
                for path, dirs, files in os.walk(folder):
                    for file in files:
                        if file.endswith("npy"):
                            full = os.path.join(path, file)
                            self.entries[self._rel(full)] = ((ds, full), int(ds.int_classes[path[-2:]]), partition)
        else:
            raise ValueError(f"Dataset {dataset} not recognized.")
        self.keys = sorted(self.entries)

    def _rel(self, path):
        return os.path.relpath(path, self.root).replace(os.sep, "/")

    def events(self, key):
        (ds, ref), _, _ = self.entries[key]
        if self.dataset == "POKERDVS":
            return recfunctions.unstructured_to_structured(np.load(ref), ds.dtype)
        return ds[ref][0]

    def fingerprint(self):
        h = hashlib.sha256()
        for key in self.keys:
            h.update(f"{key}:{os.path.getsize(os.path.join(self.root, key))}\n".encode())
        return h.hexdigest()


########
# SPLITS
########
def _stratified(keys_labels, fraction=None, per_class=None, seed=0):
    """Picks, per class and reproducibly, a fraction (or a fixed number) of the keys."""
    rng = random.Random(seed)
    picked = []
    for label in sorted({lab for _, lab in keys_labels}):
        keys = sorted(k for k, lab in keys_labels if lab == label)
        rng.shuffle(keys)
        k = per_class if per_class is not None else max(1, round(fraction * len(keys)))
        picked += keys[:k]
    return set(picked)


def build_splits(dataset, data_path, seed=42):
    import tonic

    src = _Source(dataset, data_path)
    items = [(k, src.entries[k][1], src.entries[k][2]) for k in src.keys]
    if dataset == "NCALTECH101":
        kl = [(k, lab) for k, lab, _ in items]
        test = _stratified(kl, fraction=0.1, seed=seed)
        rest = [(k, lab) for k, lab in kl if k not in test]
        # 10% of the total for validation, per class, taken from the remainder
        val = set()
        rng = random.Random(seed + 1)
        for label in sorted({lab for _, lab in rest}):
            keys = sorted(k for k, lab in rest if lab == label)
            n_total = sum(1 for _, lab in kl if lab == label)
            rng.shuffle(keys)
            val.update(keys[:max(1, round(0.1 * n_total))])
        train = {k for k, _ in rest if k not in val}
    else:
        train_items = [(k, lab) for k, lab, part in items if part == "train"]
        test = {k for k, _, part in items if part == "test"}
        if dataset == "NMNIST":
            val = _stratified(train_items, fraction=0.1, seed=seed)
        elif dataset == "POKERDVS":
            val = _stratified(train_items, per_class=3, seed=seed)
        elif dataset == "DVSGesture":
            subjects = sorted({k.split("/")[-2].split("_")[0] for k, _ in train_items})
            held_out = sorted(random.Random(seed).sample(subjects, 3))
            val = {k for k, _ in train_items if k.split("/")[-2].split("_")[0] in held_out}
        train = {k for k, _ in train_items if k not in val}
    labels = {k: lab for k, lab, _ in items}
    split = {
        "dataset": dataset, "seed": seed, "strategy": VAL_STRATEGY[dataset], "tonic_version": tonic.__version__,
        "preprocessing": {**CONFIG[dataset], "input_size": input_size(dataset)},
        "n_files": len(src.keys), "fingerprint": src.fingerprint(),
        "splits": {name: [[k, labels[k]] for k in sorted(keys)] for name, keys in (("train", train), ("val", val), ("test", test))},
    }
    if dataset == "DVSGesture":
        split["val_subjects"] = held_out
    if dataset == "NCALTECH101":
        split["label_names"] = src.label_names
    assert not (train & val) and not (train & test) and not (val & test), "Overlapping splits"
    return split


def splits_path(dataset, splits_dir=None):
    return os.path.join(splits_dir or SPLITS_DIR, f"{dataset}.json")


def load_splits(dataset, splits_dir=None):
    with open(splits_path(dataset, splits_dir)) as f:
        return json.load(f)


def split_hash(split):
    """Short split identifier (for cache names)."""
    return hashlib.sha256(json.dumps(split["splits"], sort_keys=True).encode()).hexdigest()[:10]


##########
# DATASETS
##########
class SplitDataset(Dataset):
    """Samples of a split, in JSON order. framed=False returns events (Speck); True returns frames (GPU)."""

    def __init__(self, dataset, split_name, data_path, splits_dir=None, framed=True, time_bins=None, check=True):
        self.split = load_splits(dataset, splits_dir)
        self.source = _Source(dataset, data_path)
        if check and self.source.fingerprint() != self.split["fingerprint"]:
            raise RuntimeError(f"The {dataset} files in {data_path} do not match splits/{dataset}.json "
                               "(different fingerprint). Use the same dataset files or regenerate the splits.")
        self.items = self.split["splits"][split_name]
        missing = [k for k, _ in self.items if k not in self.source.entries]
        if missing:
            raise RuntimeError(f"{len(missing)} files of the split do not exist in {data_path} (e.g. {missing[0]})")
        self.event_tf = event_transform(dataset)
        self.frame_tf = frame_transform(dataset, time_bins) if framed else None
        self.num_classes = CONFIG[dataset]["num_classes"]
        self.input_size = input_size(dataset)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        key, label = self.items[index]
        events = self.event_tf(self.source.events(key))
        if self.frame_tf is not None:
            events = self.frame_tf(events)
        return events, label

    @property
    def keys(self):
        return [k for k, _ in self.items]

    @property
    def labels(self):
        return torch.tensor([lab for _, lab in self.items])
