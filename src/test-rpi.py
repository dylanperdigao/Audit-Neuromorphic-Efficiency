"""CPU inference on the Raspberry Pi (without the Speck), with energy ESTIMATED by PowerJoular.

- Same inference protocol as test-gpu.py, whose functions are imported unchanged: test frames from
  splits/<DATASET>.json, deterministic test, warm-up, timed passes of at least --min-seconds, a separate pass with
  spikes per layer, synaptic operations and per-sample predictions.
- Energy: PowerJoular (https://github.com/joular/powerjoular; stable version 1.1.1 or 2.x) runs in the background and
  writes a CSV with one sample per second. On the Raspberry Pi it is NOT a measurement: it is a (polynomial)
  regression model of the ARM CPU power as a function of CPU utilisation (/proc/stat), trained on the Pi 4B rev
  1.1/1.2; it excludes RAM, USB and the rest of the board. Report it as an estimate. Idle (before and after) and load
  are means of the samples inside each window.
- Defaults: batch 1, 4 threads, N-MNIST on a reproducible subset of 1000 samples (Pi RAM), 10 runs.
- One summary per model and batch (RPI4-<model>-B<batch>.csv); models already evaluated with the requested runs are
  skipped.
- The frame caches are generated on a machine with the datasets (--only-cache) and copied to the Pi: the Pi only
  needs torch, numpy, sinabs and PowerJoular.
"""
import argparse
import csv
import glob
import importlib.util
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

PATH = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("test_gpu", os.path.join(PATH, "test-gpu.py"))
gpu = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gpu)  # shared functions (the GPU script is not modified)

DEFAULT_MAX_SAMPLES = {"NMNIST": 1000}
MEASUREMENT_BOUNDARY = (
    "Frames resident in RAM; batch latency on host includes prediction readback; energy ESTIMATED by PowerJoular "
    "(polynomial regression of ARM CPU power from CPU utilisation, 1 s samples; excludes RAM, USB and board)"
)


###########
# HOST INFO
###########
def read_text(path):
    try:
        with open(path) as f:
            return f.read().strip().strip("\x00")
    except OSError:
        return None


def vcgencmd(*args):
    try:
        return subprocess.run(["vcgencmd", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def host_info():
    """Pi state in each run: board model, governor, temperature and throttling."""
    return {"board": read_text("/proc/device-tree/model"),
            "cpu_governor": read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
            "soc_temp": vcgencmd("measure_temp"), "throttled": vcgencmd("get_throttled")}


#############
# POWERJOULAR
#############
def read_powerjoular_csv(path):
    """Samples of the PowerJoular system CSV, in both versions:
    v1.x: Date (YYYY-MM-DD HH:MM:SS, local time),CPU Utilization,Total Power,CPU Power,GPU Power
    v2.x: Timestamp (Unix, s),CPU Usage,Total Power,CPU Power,GPU Power
    Returns a list of dicts with t (epoch), usage, cpu_w and total_w."""
    try:
        with open(path) as f:
            rows = list(csv.DictReader(f))
    except OSError:
        return []
    out = []
    for r in rows:
        try:
            if r.get("Timestamp"):
                t = float(r["Timestamp"])
            elif r.get("Date"):
                t = time.mktime(time.strptime(r["Date"].strip(), "%Y-%m-%d %H:%M:%S"))
            else:
                continue
            usage = r.get("CPU Usage", r.get("CPU Utilization"))
            out.append({"t": t, "usage": float(usage), "cpu_w": float(r["CPU Power"]), "total_w": float(r["Total Power"])})
        except (KeyError, TypeError, ValueError):
            continue  # incomplete line (being written)
    return out


class PowerJoularMeter:
    """Launches `powerjoular -f <csv>` (one sample per second; v1.x or v2.x) and computes the energy of each window as
    the mean CPU power over the window's samples x duration. Discards the first second of each window."""

    def __init__(self, csv_path, settle_seconds=2.5):
        exe = shutil.which("powerjoular")
        if exe is None:
            raise RuntimeError("powerjoular not found (install the aarch64 .deb from https://github.com/joular/powerjoular/releases)")
        self.csv_path, self.settle = csv_path, settle_seconds
        if os.path.exists(csv_path):
            os.remove(csv_path)
        self.proc = subprocess.Popen([exe, "-f", csv_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        t0 = time.time()
        while len(read_powerjoular_csv(self.csv_path)) < 2:
            header = self._header()
            if header and header != [""] and not {"Timestamp", "Date"} & set(header):
                self.close()
                raise RuntimeError(f"Unknown PowerJoular CSV format: {header}")
            if time.time() - t0 > 20 or self.proc.poll() is not None:
                self.close()
                raise RuntimeError(f"PowerJoular is not writing to {csv_path}")
            time.sleep(0.5)
        self._t0 = None
        self.last = {}

    def _header(self):
        try:
            with open(self.csv_path) as f:
                return f.readline().strip().split(",")
        except OSError:
            return []

    def start(self):
        self._t0 = time.time()

    def stop(self):
        t1 = time.time()
        time.sleep(self.settle)  # PowerJoular writes each second's sample at the end of that second
        window = [r for r in read_powerjoular_csv(self.csv_path) if self._t0 + 1 <= r["t"] <= t1]
        duration = t1 - self._t0
        if not window:
            self.last = {"duration_s": duration, "samples": 0}
            return float("nan")
        cpu_power = np.mean([r["cpu_w"] for r in window])
        self.last = {"duration_s": duration, "samples": len(window), "cpu_power_w": float(cpu_power),
                     "cpu_usage": float(np.mean([r["usage"] for r in window])),
                     "total_power_w": float(np.mean([r["total_w"] for r in window]))}
        return float(cpu_power) * duration

    def info(self):
        version = None
        try:
            version = subprocess.run(["dpkg-query", "-W", "-f=${Version}", "powerjoular"], capture_output=True, text=True,
                                     timeout=10).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            pass
        return {"hw_name": "Raspberry Pi CPU (PowerJoular regression model, estimated)", "powerjoular_version": version}

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def measure_idle(meter, seconds):
    """Mean idle power (the duration comes from the meter, without the PowerJoular settling time)."""
    meter.start()
    time.sleep(seconds)
    energy = meter.stop()
    return energy / meter.last["duration_s"], dict(meter.last)


########
# FRAMES
########
def cache_path(dataset, cache_dir, seed, max_samples):
    """Same name that test-gpu.load_frames gives the test cache."""
    suffix = f"-n{max_samples}-seed{seed}" if max_samples else ""
    bins = gpu.CONFIG[dataset]["time_bins"]
    return f"{cache_dir}/{dataset}-test-T{bins}-{gpu.split_hash(gpu.load_splits(dataset))}{suffix}.pt"


def load_test_frames(dataset, args, max_samples):
    """Reads the test frame cache; if it does not exist, creates it in a temporary folder and only gives it the final
    name at the end, so that a half-written cache never exists (or gets copied by rsync) under the final name."""
    final = cache_path(dataset, args.cache_dir, args.seed, max_samples)
    if os.path.isfile(final):
        try:
            return torch.load(final, weights_only=False)
        except (RuntimeError, EOFError, OSError) as e:
            raise RuntimeError(f"incomplete or corrupt cache: {final} ({os.path.getsize(final) / 1e6:.0f} MB). "
                               "Copy it again (rsync) or delete it and regenerate it with --only-cache.") from e
    tmp = os.path.join(args.cache_dir, f".tmp-{os.getpid()}")
    data = gpu.load_frames(dataset, gpu.CONFIG[dataset]["time_bins"], args.data_path, tmp, args.seed, max_samples)
    os.makedirs(args.cache_dir, exist_ok=True)
    os.replace(cache_path(dataset, tmp, args.seed, max_samples), final)
    shutil.rmtree(tmp, ignore_errors=True)
    return data


######
# MAIN
######
def evaluate(args, model_path, batch_size, data, meter):
    model_name = os.path.basename(model_path).replace(".pth", "")
    summary_path = f"{args.out_dir}/{args.platform}-{model_name}-B{batch_size}.csv"
    if os.path.isfile(summary_path) and args.skip_done:
        with open(summary_path) as f:
            if sum(1 for _ in csv.DictReader(f)) >= args.runs:
                print(f"{model_name} B{batch_size}: already evaluated ({args.runs} runs); skipping", flush=True)
                return
    frames, labels = data["frames"], data["labels"].numpy()
    batch_size = min(batch_size, len(frames))
    model = gpu.prepare_model(model_path, torch.device("cpu"), False, "multi")

    preds, outputs, stats = gpu.stats_pass(model, frames, batch_size)
    preds = preds.numpy()
    accuracy = float(np.mean(preds == labels))
    tag = f"{args.platform}-{model_name}-B{batch_size}"
    os.makedirs(f"{args.out_dir}/preds", exist_ok=True)
    with open(f"{args.out_dir}/preds/{tag}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["test_index", "test_key", "label", "prediction"] + [f"class_{i}" for i in range(outputs.shape[1])])
        for idx, key, y, p, o in zip(data["indices"].tolist(), data["keys"], labels.tolist(), preds.tolist(), outputs.tolist()):
            writer.writerow([idx, key, y, p] + [round(v, 4) for v in o])
    print(f"{tag}: accuracy {accuracy * 100:.2f}% | output spikes/sample {stats['spikes_per_sample_output_layer']:.1f}", flush=True)

    gpu.timed_passes(model, frames, batch_size, args.warmup_seconds)
    if os.path.isfile(summary_path):
        os.remove(summary_path)
    bar = gpu.Bar(args.runs, f"{tag} runs", unit="run")  # updated between runs, never inside a measurement window
    for run in range(args.runs):
        if meter is not None:
            idle_before, w_before = measure_idle(meter, args.idle_seconds)
        energy, elapsed, n_samples, passes, lat = gpu.timed_passes(model, frames, batch_size, args.min_seconds, meter)
        w_load = dict(meter.last) if meter is not None else {}
        if meter is not None:
            idle_after, w_after = measure_idle(meter, args.idle_seconds)
        else:
            idle_before = idle_after = float("nan")
            w_before = w_after = {}
        idle_power = (idle_before + idle_after) / 2
        dynamic_energy = energy - idle_power * elapsed
        row = {
            "model": model_name, "dataset": data["dataset"], "split_hash": data["split_hash"], "platform": args.platform,
            "run": run, "device": "cpu", "energy_meter": "powerjoular" if meter is not None else "none",
            "torch_threads": torch.get_num_threads(), "batch_size": batch_size,
            "num_samples_test_total": data["n_test_total"], "num_samples_used": len(frames),
            "num_samples_measured": n_samples, "passes": passes,
            "accuracy": accuracy, "macro_f1": gpu.macro_f1(labels, preds),
            "duration_s": elapsed, "energy_total_j": energy,
            "power_idle_before_w": idle_before, "power_idle_after_w": idle_after, "power_idle_w": idle_power,
            "power_total_w": energy / elapsed, "power_dynamic_w": dynamic_energy / elapsed,
            "energy_total_mj_per_sample": energy / n_samples * 1e3,
            "energy_dynamic_mj_per_sample": dynamic_energy / n_samples * 1e3,
            "cpu_usage_load": w_load.get("cpu_usage"), "cpu_usage_idle_before": w_before.get("cpu_usage"),
            "cpu_usage_idle_after": w_after.get("cpu_usage"),
            "powerjoular_samples_load": w_load.get("samples"), "powerjoular_samples_idle": w_before.get("samples"),
            "latency_batch_ms_median": float(np.median(lat) * 1e3), "latency_batch_ms_p95": float(np.percentile(lat, 95) * 1e3),
            "time_per_sample_ms": elapsed / n_samples * 1e3, "throughput_samples_per_s": n_samples / elapsed,
            "host_framing_ms_per_sample": data["framing_ms_per_sample"],
            "events_per_sample": float(data["n_events"].float().mean()),
            "measurement_boundary": MEASUREMENT_BOUNDARY,
            **stats, **(meter.info() if meter is not None else {}), **host_info(),
        }
        print(f"  run {run}: {row['energy_dynamic_mj_per_sample']:.3f} mJ/sample dyn (estimated) | P_dyn {row['power_dynamic_w']:.2f} W "
              f"(idle {idle_power:.2f} W, CPU {row['cpu_usage_load'] or float('nan'):.2f}) | latency {row['latency_batch_ms_median']:.1f} ms "
              f"| {row['soc_temp']} {row['throttled']}", flush=True)
        exists = os.path.isfile(summary_path)
        with open(summary_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not exists:
                writer.writeheader()
            writer.writerow(row)
        bar.update()
    bar.close()


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", nargs="+", default=["POKERDVS", "DVSGesture", "NCALTECH101", "NMNIST"], choices=gpu.DATASETS)
    parser.add_argument("--model", type=str, default="all", help="Name in models/ (without .pth) or 'all'")
    parser.add_argument("--models-dir", type=str, default=f"{PATH}/models")
    parser.add_argument("--batch", type=int, nargs="+", default=[1])
    parser.add_argument("--platform", type=str, default="RPI4")
    parser.add_argument("--energy", type=str, default="powerjoular", choices=["powerjoular", "none"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--min-seconds", type=float, default=30.0)
    parser.add_argument("--idle-seconds", type=float, default=30.0)
    parser.add_argument("--warmup-seconds", type=float, default=5.0)
    parser.add_argument("--max-samples", type=int, default=None, help="Test subset (default 1000 for N-MNIST; 0 = full)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-path", type=str, default=f"{PATH}/../../data/")
    parser.add_argument("--cache-dir", type=str, default=f"{PATH}/../../data/frames-cache")
    parser.add_argument("--out-dir", type=str, default=f"{PATH}/results")
    parser.add_argument("--no-skip-done", dest="skip_done", action="store_false", help="Evaluates already evaluated models again")
    parser.add_argument("--only-cache", action="store_true", help="Only creates the frame caches (on a machine with the datasets) and exits")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    os.makedirs(args.out_dir, exist_ok=True)
    meter = None
    if args.energy == "powerjoular" and not args.only_cache:
        meter = PowerJoularMeter(f"{args.out_dir}/powerjoular-{time.strftime('%Y%m%d-%H%M%S')}.csv")
        print(f"PowerJoular running: {meter.csv_path}", flush=True)
    failed = []
    try:
        for dataset in args.dataset:
            max_samples = args.max_samples if args.max_samples is not None else DEFAULT_MAX_SAMPLES.get(dataset)
            max_samples = max_samples or None
            try:
                data = load_test_frames(dataset, args, max_samples)
            except RuntimeError as e:
                print(f"{dataset}: {e} Skipping this dataset.", flush=True)
                failed.append(dataset)
                continue
            data["dataset"] = dataset
            print(f"{dataset}: {len(data['frames'])}/{data['n_test_total']} test samples, frames {tuple(data['frames'].shape[1:])}", flush=True)
            if args.only_cache:
                continue
            models = sorted(glob.glob(f"{args.models_dir}/{dataset}-*.pth")) if args.model == "all" else [f"{args.models_dir}/{args.model.replace('.pth', '')}.pth"]
            for model_path in models:
                for batch_size in args.batch:
                    evaluate(args, model_path, batch_size, data, meter)
            del data
    finally:
        if meter is not None:
            meter.close()
    if failed:
        print(f"Datasets skipped (unreadable cache): {', '.join(failed)}")
        sys.exit(1)

"""
# Test frame caches (on a machine with the datasets and the same split, e.g. the server)
python src/test-rpi.py --only-cache
# Copy to the Pi (folder ../data/frames-cache next to the repository)
rsync -av user@server:/path/to/data/frames-cache/ ~/Documents/data/frames-cache/

# On the Pi (without VS Code Remote connected; in a tmux session)
source ~/speck/bin/activate
python src/test-rpi.py --dataset POKERDVS --runs 1 --min-seconds 5 --idle-seconds 5 --out-dir /tmp/rpi-smoke
python src/test-rpi.py
"""
