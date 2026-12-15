"""Summarises every measurement into tables for the analysis notebook.

Inputs (whatever exists is read):
- models/selection.csv: the selected model of each study (validation accuracy).
- results/speck/SPECK-<model>.csv: Speck runs (inference protocol version 2 only), and SPECK-<model>-layers.csv for the spikes per layer on the chip.
- results/collected/server/CUDA-<dataset>.csv: GPU runs copied from the server, and
  results/collected/rpi4/RPI4-<model>-B<batch>.csv from the Raspberry Pi.
Copy the server results first (only summaries and preflights, without the per-sample predictions):
  rsync -am --exclude='preds/' --exclude='optuna*/' --exclude='*-partial/' --include='*/' \
    --include='CUDA-*.csv' --include='gpu-preflight*.json' --exclude='*' <server>:<repo>/src/results/ \
    src/results/collected/server/
  rsync -am --exclude='preds/' --include='*/' --include='RPI4-*.csv' --exclude='*' <pi>:<repo>/src/results/ \
    src/results/collected/rpi4/
Outputs (results/summary/):
- models.csv: one row per model (budget, trials, selected trial, validation accuracy, hyperparameters).
- runs.csv: one row per run, with the columns of the three platforms under common names.
- measurements.csv: one row per model, setup (platform, host, GPU board and power limit, source folder)
  and batch size, with the mean and standard deviation over the runs.
- speck_layers.csv: mean spikes per layer on the chip, per model.
`setup` names the configuration (Speck2f, RPi4 CPU, "GPU <host> <limit> W"); `primary` is 1 for the rows each
comparison uses: within a setup, every model of one dataset comes from one source folder, so from one board
and session (the folder with the most of those models, then the most runs, then the first by name), and the other
folders of that setup are repeats (primary 0).
"""
import argparse
import csv
import glob
import os
import re
import statistics as st

PATH = os.path.dirname(os.path.abspath(__file__))
PROTOCOLS = {"A": "models"}
# Per-run columns under common names: output name -> column in the GPU/CPU files, column in the Speck files
RUN_COLUMNS = {
    "run": ("run", "run"),
    "num_samples": ("num_samples_used", "num_samples"),
    "accuracy": ("accuracy", "accuracy"),
    "macro_f1": ("macro_f1", "macro_f1"),
    "zero_output_fraction": ("zero_output_fraction", "zero_output_fraction"),
    "duration_s": ("duration_s", "duration_s"),
    "energy_dynamic_mj": ("energy_dynamic_mj_per_sample", "energy_dynamic_mj_per_sample"),
    "energy_total_mj": ("energy_total_mj_per_sample", "energy_total_mj_per_sample"),
    "power_idle_w": ("power_idle_w", "power_idle_w"),
    "power_total_w": ("power_total_w", "power_chip_w"),
    "power_dynamic_w": ("power_dynamic_w", "power_dynamic_w"),
    "time_per_sample_ms": ("time_per_sample_ms", None),
    "latency_batch_ms_median": ("latency_batch_ms_median", None),
    "throughput_samples_per_s": ("throughput_samples_per_s", None),
    "input_events_per_sample": ("input_events_per_sample", "input_events_per_sample"),
    "spikes_out_per_sample": ("spikes_per_sample_output_layer", "output_events_per_sample"),
    "spikes_all_per_sample": ("spikes_per_sample_all_layers", None),
    "synops_per_sample": ("synops_per_sample", None),
    "dense_macs_per_sample": ("dense_macs_per_sample", None),
    **{f"spikes_L{i}": (f"spikes_per_sample_L{i}", None) for i in range(1, 6)},
    **{k: (None, k) for k in ("convert_s_mean", "reset_s_mean", "setup_s_mean", "write_s_mean", "wait_s_mean",
                              "grace_s_mean", "protocol_s_mean", "total_s_mean", "stale_samples_fraction",
                              "late_samples_fraction")},
    "energy_dynamic_minus_protocol_mj": (None, "energy_dynamic_minus_protocol_mj_per_sample"),
}
MEASUREMENT_METRICS = ("accuracy", "energy_dynamic_mj", "energy_total_mj", "time_per_sample_ms", "power_idle_w",
                       "power_total_w", "energy_dynamic_minus_protocol_mj")


def split_model(name):
    m = re.fullmatch(r"(\w+)-E(\d+)-(THRLR|THR)", name)
    return (m.group(1), int(m.group(2)), m.group(3)) if m else (name, None, None)


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def make_base(protocol, model, platform, host, device, limit, batch, source, meter):
    dataset, epochs, method = split_model(model)
    setup = f"GPU {host} {limit:.0f} W" if platform == "GPU" else platform
    base = {"protocol": protocol, "model": model, "dataset": dataset, "epochs": epochs, "method": method,
            "platform": platform, "setup": setup, "host": host, "device": device, "power_limit_w": limit,
            "batch_size": int(batch), "source": source, "energy_meter": meter}
    base["id"] = "|".join(str(base[k]) for k in ("protocol", "model", "setup", "device", "source", "batch_size"))
    return base


def run_rows(rows, base, speck):
    out = []
    for r in rows:
        run = dict(base)
        for name, (other, speck_col) in RUN_COLUMNS.items():
            column = speck_col if speck else other
            run[name] = number(r.get(column)) if column else None
        if speck:
            seconds = number(r.get("time_per_sample_s"))
            run["time_per_sample_ms"] = seconds * 1e3 if seconds else None
            run["throughput_samples_per_s"] = 1 / seconds if seconds else None
        if run["energy_total_mj"] is not None and run["energy_dynamic_mj"] is not None:
            run["energy_idle_mj"] = run["energy_total_mj"] - run["energy_dynamic_mj"]
        out.append(run)
    return out


def read_speck(results):
    runs, layers = [], []
    for protocol, folder in (("A", f"{results}/speck"),):
        for path in sorted(glob.glob(f"{folder}/SPECK-*.csv")):
            if path.endswith(("-layers.csv", "-synccheck.csv")):
                continue
            rows = [r for r in read_rows(path) if r.get("protocol_version", "2") == "2"]
            if not rows:
                continue
            model = rows[0]["model"]
            base = make_base(protocol, model, "Speck2f", "mac", "Speck2f devkit (chip rails)", None, 1,
                             os.path.relpath(folder, results), "speck power monitor")
            runs += run_rows(rows, base, speck=True)
            layer_path = path.replace(".csv", "-layers.csv")
            if os.path.isfile(layer_path):
                lrows = read_rows(layer_path)
                cols = [c for c in lrows[0] if c.startswith("spikes_L")]
                layers.append({"protocol": protocol, "model": model, "samples": len(lrows),
                               **{c: st.mean(float(r[c]) for r in lrows) for c in cols}})
    return runs, layers


def read_gpu(collected):
    runs = []
    for path in sorted(glob.glob(f"{collected}/server/**/CUDA-*.csv", recursive=True)):
        rel = os.path.relpath(path, collected)
        if "preds" in rel.split(os.sep):
            continue
        groups = {}
        for r in read_rows(path):
            groups.setdefault((r["model"], r["batch_size"], r.get("pci_bus_id"), r.get("power_limit_w")), []).append(r)
        for (model, batch, bus, limit), rows in sorted(groups.items()):
            device = f"{rows[0].get('hw_name') or 'GPU'} #{rows[0].get('nvml_index')} ({bus})"
            base = make_base("A", model, "GPU", "server", device, number(limit), batch,
                             os.path.dirname(rel), rows[0].get("energy_meter"))
            runs += run_rows(rows, base, speck=False)
    return runs


def read_rpi(collected):
    runs = []
    for path in sorted(glob.glob(f"{collected}/rpi4/**/RPI4-*.csv", recursive=True)):
        rel = os.path.relpath(path, collected)
        if "preds" in rel.split(os.sep):
            continue
        rows = read_rows(path)
        if rows:
            base = make_base("A", rows[0]["model"], "RPi4 CPU", "rpi4", "Raspberry Pi 4 (PowerJoular estimate)",
                             None, rows[0]["batch_size"], os.path.dirname(rel) or "rpi4", rows[0].get("energy_meter"))
            runs += run_rows(rows, base, speck=False)
    return runs


def measurements_from(runs):
    groups = {}
    for r in runs:
        groups.setdefault(r["id"], []).append(r)
    out = []
    for rows in groups.values():
        m = {k: rows[0][k] for k in ("id", "protocol", "model", "dataset", "epochs", "method", "platform", "setup", "host",
                                     "device", "power_limit_w", "batch_size", "source", "energy_meter")}
        m["n_runs"] = len(rows)
        for name in MEASUREMENT_METRICS:
            values = [r[name] for r in rows if r.get(name) is not None]
            m[name] = st.mean(values) if values else None
            m[f"{name}_sd"] = (st.stdev(values) if len(values) > 1 else 0.0) if values else None
        out.append(m)
    return out


def mark_primary(measurements):
    groups = {}
    for m in measurements:
        groups.setdefault((m["setup"], m["protocol"], m["dataset"]), []).append(m)
    for rows in groups.values():
        models, runs = {}, {}
        for m in rows:
            models.setdefault(m["source"], set()).add(m["model"])
            runs[m["source"]] = runs.get(m["source"], 0) + m["n_runs"]
        chosen = sorted(models, key=lambda s: (-len(models[s]), -runs[s], s))[0]
        for m in rows:
            m["primary"] = int(m["source"] == chosen)


def models_table(root):
    out = []
    for protocol, folder in PROTOCOLS.items():
        path = f"{root}/{folder}/selection.csv"
        if not os.path.isfile(path):
            continue
        for r in read_rows(path):
            dataset, epochs, method = split_model(r["model"])
            out.append({"protocol": protocol, "model": r["model"], "dataset": dataset, "epochs": epochs, "method": method,
                        **{k: r.get(k) for k in ("budget", "trials", "complete", "pruned", "failed", "selected_trial",
                                                   "val_acc", "lr", "threshold_1", "threshold_2", "threshold_3",
                                                   "threshold_4", "threshold_5", "gpu")}})
    return out


def write(path, rows):
    columns = []
    for r in rows:
        columns += [k for k in r if k not in columns]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=str, default=f"{PATH}/results")
    parser.add_argument("--collected", type=str, default=f"{PATH}/results/collected")
    parser.add_argument("--out-dir", type=str, default=f"{PATH}/results/summary")
    args = parser.parse_args()

    speck_runs, layers = read_speck(args.results)
    runs = speck_runs + read_gpu(args.collected) + read_rpi(args.collected)
    measurements = measurements_from(runs)
    mark_primary(measurements)
    primary = {m["id"]: m["primary"] for m in measurements}
    for r in runs:
        r["primary"] = primary[r["id"]]
    os.makedirs(args.out_dir, exist_ok=True)
    write(f"{args.out_dir}/models.csv", models_table(PATH))
    write(f"{args.out_dir}/runs.csv", runs)
    write(f"{args.out_dir}/measurements.csv", measurements)
    write(f"{args.out_dir}/speck_layers.csv", layers)
    print(f"{len(runs)} runs, {len(measurements)} measurements, {len(layers)} Speck layer summaries -> "
          f"{os.path.relpath(args.out_dir, PATH)}")
