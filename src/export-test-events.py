"""Exports the already preprocessed test events (crop/downsampling), to run the Speck on a host without datasets or tonic.

Run on a machine with the datasets (the splits are checked through the fingerprint). Writes, per dataset,
<out>/<DATASET>/index.json (split hash, paths, labels) and one compressed .npz per sample, with the fields x, y, t,
p in compact types. test-speck.py reads them with --events-dir and checks that the split hash matches.
"""
import argparse
import json
import os
import sys

import numpy as np

PATH = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PATH)

from modules.data import CONFIG, SplitDataset, split_hash  # noqa: E402
from modules.progress import Bar  # noqa: E402

COMPACT = np.dtype([("x", "<i2"), ("y", "<i2"), ("t", "<i4"), ("p", "i1")])


def compact(events):
    for name in COMPACT.names:
        info = np.iinfo(COMPACT[name])
        assert events[name].min() >= info.min and events[name].max() <= info.max, f"{name} out of range for {COMPACT[name]}"
    out = np.empty(len(events), dtype=COMPACT)
    for name in COMPACT.names:
        out[name] = events[name]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", nargs="+", default=list(CONFIG), choices=list(CONFIG))
    parser.add_argument("--data-path", type=str, default=f"{PATH}/../../data/")
    parser.add_argument("--out-dir", type=str, default=f"{PATH}/test-events")
    args = parser.parse_args()

    for dataset in args.dataset:
        testset = SplitDataset(dataset, "test", args.data_path, framed=False)
        out = f"{args.out_dir}/{dataset}"
        os.makedirs(out, exist_ok=True)
        n_events = 0
        with Bar(len(testset), f"{dataset} test events", unit="sample", quiet=True) as bar:
            for i in range(len(testset)):
                events, _ = testset[i]
                np.savez_compressed(f"{out}/{i:05d}.npz", events=compact(events))
                n_events += len(events)
                bar.update()
        index = {
            "dataset": dataset, "split_hash": split_hash(testset.split), "n": len(testset),
            "keys": testset.keys, "labels": testset.labels.tolist(), "num_classes": testset.num_classes,
            "input_size": list(testset.input_size), "dtype": COMPACT.descr, "events_total": n_events,
        }
        with open(f"{out}/index.json", "w") as f:
            json.dump(index, f)
        print(f"{dataset}: {len(testset)} samples, {n_events} events -> {os.path.relpath(out, PATH)}")
