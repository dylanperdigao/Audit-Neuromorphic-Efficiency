"""Generates the reproducible splits (splits/<DATASET>.json) from the sorted file lists.

Run once; the JSON files are kept in the repository. On another machine, --check confirms that the dataset files
match (fingerprint) and that the generated splits are identical to the saved ones.
"""
import argparse
import json
import os
import sys

PATH = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PATH)

from modules.data import CONFIG, build_splits, splits_path  # noqa: E402


def summary(split):
    counts = {name: len(items) for name, items in split["splits"].items()}
    per_class = {name: len({lab for _, lab in items}) for name, items in split["splits"].items()}
    return f"{split['dataset']}: {counts} | classes {per_class} | fingerprint {split['fingerprint'][:12]}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", nargs="+", default=list(CONFIG), choices=list(CONFIG))
    parser.add_argument("--data-path", type=str, default=f"{PATH}/../../data/")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check", action="store_true", help="Does not write: compares with the existing JSON files")
    args = parser.parse_args()

    for dataset in args.dataset:
        split = build_splits(dataset, args.data_path, args.seed)
        path = splits_path(dataset)
        if args.check:
            with open(path) as f:
                saved = json.load(f)
            same_files = saved["fingerprint"] == split["fingerprint"]
            same_splits = saved["splits"] == split["splits"]
            print(f"{dataset}: files {'OK' if same_files else 'DIFFERENT'} | splits {'identical' if same_splits else 'DIFFERENT'}")
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(split, f, indent=1)
        print(summary(split), "->", os.path.relpath(path, PATH))
