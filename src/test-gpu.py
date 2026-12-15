"""Inference measurement on GPU or CPU with an explicit measurement boundary.

Main properties:
- The test set is converted to frames ONCE (outside the measurement, with a disk cache) and stays resident in device
  memory: the energy window measures inference, not the DataLoader or ToFrame on the CPU.
- Full, deterministic test (no shuffle and no dropped samples): the batch_size stored in the
  IAFSqueeze/UnflattenTime layers is adjusted for each batch, including the last, partial one.
- Warm-up before measuring; energy is measured over a window of at least --min-seconds, repeating passes over the
  test set; idle is measured before and after, with the model loaded and for the same duration.
- Each batch includes reading the prediction back to the host (.cpu()), as in a real application; the latency per
  batch is measured on the host. With --batch 1 it is the latency per sample, comparable with the Speck.
- Separate (unmeasured) pass with hooks: spikes per layer, fraction of non-zero activations, output layer spikes,
  synaptic operations (spikes x fan-out) and equivalent dense MACs.
- Options to separate simulation from hardware effects: --discretized (weights/thresholds quantized as on the
  Speck), --spike-fn single and --time-bins.

Energy meters (--energy):
- nvml: cumulative GPU energy counter (server/VM with passthrough);
- rapl: Intel CPU packages + DRAM through /sys/class/powercap (usually unavailable in VMs).
The test set comes from splits/<DATASET>.json (modules/data.py), the same one used for training and test-speck.py.
Only torch, numpy and sinabs are needed once the frame cache exists (tonic only to create it).
"""
import os

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")  # CUDA indices == NVML indices

import argparse
import copy
import csv
import glob
import random
import re
import sys
import time

import numpy as np
import sinabs
import sinabs.layers as sl
import torch
import torch.nn as nn
from sinabs.activation import MultiSpike, SingleSpike

PATH = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PATH)

from modules.data import CONFIG, SplitDataset, frame_transform, load_splits, split_hash  # noqa: E402
from modules.progress import Bar  # noqa: E402


DATASETS = list(CONFIG)
TRAIN_BATCH = {"NMNIST": 1024, "DVSGesture": 64, "NCALTECH101": 64, "POKERDVS": 1}
MEASUREMENT_BOUNDARY = (
    "Frames resident in device memory; excludes event-to-frame conversion (reported separately as "
    "host_framing_ms_per_sample); includes kernel launches and prediction readback to host per batch"
)


def read_text(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


###############
# ENERGY METERS
###############
def nvml_index_for_torch_device(nvml, torch_index):
    """NVML index of GPU cuda:torch_index. Uses the UUID when torch exposes it (torch >= 2.2); otherwise follows
    CUDA_VISIBLE_DEVICES (integers or UUIDs), whose integers follow the PCI order, which is the NVML order."""
    uuids = []
    for i in range(nvml.nvmlDeviceGetCount()):
        uuid = nvml.nvmlDeviceGetUUID(nvml.nvmlDeviceGetHandleByIndex(i))
        uuids.append((uuid.decode() if isinstance(uuid, bytes) else uuid).replace("GPU-", ""))
    torch_uuid = str(getattr(torch.cuda.get_device_properties(torch_index), "uuid", "")).replace("GPU-", "")
    if torch_uuid in uuids:
        return uuids.index(torch_uuid), "uuid"
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise RuntimeError("No UUID in torch: CUDA_DEVICE_ORDER=PCI_BUS_ID is needed to map the GPU to NVML")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not visible:
        return torch_index, "index (PCI order)"
    entry = visible.split(",")[torch_index].strip()
    if entry.isdigit():
        return int(entry), "CUDA_VISIBLE_DEVICES index (PCI order)"
    matches = [i for i, u in enumerate(uuids) if u.startswith(entry.replace("GPU-", ""))]
    if len(matches) != 1:
        raise RuntimeError(f"Could not map CUDA_VISIBLE_DEVICES={visible} to an NVML GPU")
    return matches[0], "CUDA_VISIBLE_DEVICES uuid"


def process_on_gpu(nvml, handle):
    """True if this process shows up on the NVML GPU (only after the CUDA context exists); None if it cannot be read."""
    try:
        return os.getpid() in [p.pid for p in nvml.nvmlDeviceGetComputeRunningProcesses(handle)]
    except Exception:
        return None


class NvmlMeter:
    """Cumulative NVML energy counter (mJ, 64 bits) on the NVML GPU that matches the torch device."""

    def __init__(self, torch_device):
        import pynvml

        self.nvml = pynvml
        pynvml.nvmlInit()
        index = torch_device.index if torch_device.index is not None else torch.cuda.current_device()
        self.nvml_index, self.match = nvml_index_for_torch_device(pynvml, index)
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(self.nvml_index)
        self.nvml.nvmlDeviceGetTotalEnergyConsumption(self.handle)  # fails right away if there is no counter (e.g. vGPU)
        self._start = None

    def verify_process(self, skip):
        """Aborts if this process does not show up in NVML on the measured GPU (avoids measuring the wrong GPU)."""
        on_gpu = process_on_gpu(self.nvml, self.handle)
        if on_gpu is False and not skip:
            raise RuntimeError(f"This process is not on NVML GPU {self.nvml_index} ({self.match}): energy would be "
                               "read on the wrong GPU. Check CUDA_VISIBLE_DEVICES/--device (or --skip-gpu-check in containers).")
        return on_gpu

    def start(self):
        self._start = self.nvml.nvmlDeviceGetTotalEnergyConsumption(self.handle)

    def stop(self):
        return (self.nvml.nvmlDeviceGetTotalEnergyConsumption(self.handle) - self._start) / 1000.0

    def info(self):
        n = self.nvml
        name = n.nvmlDeviceGetName(self.handle)
        bus = n.nvmlDeviceGetPciInfo(self.handle).busId
        return {
            "hw_name": name.decode() if isinstance(name, bytes) else name,
            "nvml_index": self.nvml_index,
            "nvml_match": self.match,
            "pci_bus_id": bus.decode() if isinstance(bus, bytes) else bus,
            "sm_clock_mhz": n.nvmlDeviceGetClockInfo(self.handle, n.NVML_CLOCK_SM),
            "mem_clock_mhz": n.nvmlDeviceGetClockInfo(self.handle, n.NVML_CLOCK_MEM),
            "pstate": n.nvmlDeviceGetPerformanceState(self.handle),
            "power_limit_w": n.nvmlDeviceGetPowerManagementLimit(self.handle) / 1000.0,
        }


class RaplMeter:
    """RAPL energy (packages + DRAM) through /sys/class/powercap, handling counter overflow."""

    def __init__(self):
        self.domains = []
        for d in sorted(glob.glob("/sys/class/powercap/intel-rapl:*")):
            if not re.fullmatch(r"intel-rapl:\d+(:\d+)?", os.path.basename(d)):
                continue
            name = read_text(f"{d}/name") or ""
            if name.startswith("package") or name == "dram":
                self.domains.append((d, name, int(read_text(f"{d}/max_energy_range_uj"))))
        if not self.domains:
            raise RuntimeError("no RAPL domains in /sys/class/powercap (common in VMs)")
        self._read()  # fails right away without read permission
        self._start = None

    def _read(self):
        return [int(read_text(f"{d}/energy_uj")) for d, _, _ in self.domains]

    def start(self):
        self._start = self._read()

    def stop(self):
        end = self._read()
        return sum((e - s) % r for e, s, (_, _, r) in zip(end, self._start, self.domains)) / 1e6

    def info(self):
        return {"hw_name": "CPU (RAPL: " + ",".join(n for _, n, _ in self.domains) + ")"}


class NullMeter:
    def start(self):
        pass

    def stop(self):
        return float("nan")

    def info(self):
        return {"hw_name": "no energy meter"}


def make_meter(kind, device):
    if kind == "auto":
        if device.type == "cuda":
            kind = "nvml"
        elif glob.glob("/sys/class/powercap/intel-rapl:*"):
            kind = "rapl"
        else:
            kind = "none"
    try:
        if kind == "nvml":
            return NvmlMeter(device), kind
        if kind == "rapl":
            return RaplMeter(), kind
    except Exception as e:
        print(f"Warning: meter '{kind}' unavailable ({e}). Energy will not be measured.")
    return NullMeter(), "none"


########
# FRAMES
########
def load_frames(dataset, time_bins, data_path, cache_dir, seed, max_samples):
    """Test frames (N, T, P, H, W) from splits/<DATASET>.json (modules/data.py), with a disk cache.
    With --max-samples it uses a reproducible random subset; the test indices and paths are saved."""
    split = load_splits(dataset)
    suffix = f"-n{max_samples}-seed{seed}" if max_samples else ""
    cache_file = f"{cache_dir}/{dataset}-test-T{time_bins}-{split_hash(split)}{suffix}.pt"
    if os.path.isfile(cache_file):
        return torch.load(cache_file, weights_only=False)

    testset = SplitDataset(dataset, "test", data_path, framed=False)
    n_test = len(testset)
    indices = list(range(n_test))
    if max_samples and max_samples < n_test:
        indices = sorted(random.Random(seed).sample(indices, max_samples))
    to_frame = frame_transform(dataset, time_bins)
    frames, labels, n_events = [], [], []
    bar = Bar(len(indices), f"{dataset} test frames", unit="sample", quiet=True)
    t0 = time.perf_counter()
    for i in indices:
        events, target = testset[i]  # already cropped/downsampled, as on the Speck
        frames.append(torch.from_numpy(to_frame(events)))
        labels.append(int(target))
        n_events.append(len(events))
        bar.update()
    framing_s = time.perf_counter() - t0
    bar.close()
    cached = {
        "frames": torch.stack(frames), "labels": torch.tensor(labels), "indices": torch.tensor(indices),
        "keys": [testset.keys[i] for i in indices], "split_hash": split_hash(split),
        "n_test_total": n_test, "num_classes": testset.num_classes, "input_size": testset.input_size,
        "n_events": torch.tensor(n_events), "framing_ms_per_sample": framing_s / len(indices) * 1e3,
    }
    os.makedirs(cache_dir, exist_ok=True)
    torch.save(cached, cache_file)
    return cached


#######
# MODEL
#######
def set_batch_size(model, batch_size):
    for module in model.modules():
        if "batch_size" in vars(module):
            module.batch_size = batch_size


def spiking_layers(model):
    return [m for m in model.modules() if isinstance(m, sl.IAF) or m.__class__.__name__.startswith("IAF")]


def prepare_model(path, device, discretized, spike_fn):
    model = torch.load(path, map_location="cpu", weights_only=False)
    if discretized:
        # imports sinabs.backend.dynapcnn, which requires samna
        from sinabs.backend.dynapcnn.discretize import discretize_conv_spike_

        model = copy.deepcopy(model)
        convs = [m for m in model if isinstance(m, nn.Conv2d)]
        spks = spiking_layers(model)
        assert len(convs) == len(spks), "Expected one IAF per Conv2d"
        for conv, spk in zip(convs, spks):
            discretize_conv_spike_(conv, spk, to_int=False)
    for spk in spiking_layers(model):
        spk.spike_fn = SingleSpike if spike_fn == "single" else MultiSpike
    return model.to(device).eval()


#########
# METRICS
#########
def macro_f1(labels, preds):
    """Same as sklearn f1_score(labels=<true classes>, average='macro', zero_division=0); pred -1 = no decision."""
    scores = []
    for c in np.unique(labels):
        tp = np.sum((preds == c) & (labels == c))
        fp = np.sum((preds == c) & (labels != c))
        fn = np.sum((preds != c) & (labels == c))
        scores.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores))


###########
# INFERENCE
###########
def forward_batch(model, x):
    set_batch_size(model, x.shape[0])
    sinabs.reset_states(model)
    with torch.no_grad():
        y = model(x)
    return y.sum(1)


def stats_pass(model, frames, batch_size):
    """Unmeasured pass: predictions, spikes per layer, synaptic operations and dense MACs."""
    spks = spiking_layers(model)
    modules = list(model.modules())
    fan_out = []
    for spk in spks:
        nxt = next((m for m in modules[modules.index(spk) + 1:] if isinstance(m, nn.Conv2d)), None)
        fan_out.append(nxt.out_channels * nxt.kernel_size[0] * nxt.kernel_size[1] if nxt is not None else 0)
    first_conv = next(m for m in modules if isinstance(m, nn.Conv2d))
    input_fan_out = first_conv.out_channels * first_conv.kernel_size[0] * first_conv.kernel_size[1]

    dev = frames.device
    acc = {i: {"spikes": torch.zeros((), device=dev, dtype=torch.float64),
               "nonzero": torch.zeros((), device=dev, dtype=torch.float64), "numel": 0} for i in range(len(spks))}
    macs = {"dense": 0}
    handles = []
    for i, spk in enumerate(spks):
        def hook(_, __, out, i=i):
            acc[i]["spikes"] += out.detach().sum(dtype=torch.float64)
            acc[i]["nonzero"] += (out.detach() > 0).sum(dtype=torch.float64)
            acc[i]["numel"] += out.numel()
        handles.append(spk.register_forward_hook(hook))
    for conv in (m for m in modules if isinstance(m, nn.Conv2d)):
        def conv_hook(m, _, out):
            macs["dense"] += out.numel() * m.in_channels // m.groups * m.kernel_size[0] * m.kernel_size[1]
        handles.append(conv.register_forward_hook(conv_hook))

    preds, outputs = [], []
    with Bar(len(frames), "stats pass", unit="sample", quiet=True) as bar:
        for start in range(0, len(frames), batch_size):
            out = forward_batch(model, frames[start:start + batch_size])
            pred = out.argmax(1)
            pred[out.sum(1) == 0] = -1  # no output spikes = no decision (counts as an error), as in test-speck.py
            outputs.append(out.cpu())
            preds.append(pred.cpu())
            bar.update(len(pred))
    for h in handles:
        h.remove()

    n = len(frames)
    input_events = frames.sum(dtype=torch.float64).item()
    layer_spikes = [acc[i]["spikes"].item() for i in range(len(spks))]
    stats = {
        "input_events_per_sample": input_events / n,
        "dense_macs_per_sample": macs["dense"] / n,
        "synops_per_sample": (input_events * input_fan_out + sum(s * f for s, f in zip(layer_spikes, fan_out))) / n,
        "spikes_per_sample_all_layers": sum(layer_spikes) / n,
        "spikes_per_sample_output_layer": layer_spikes[-1] / n,
        "zero_output_fraction": float((torch.cat(outputs).sum(1) == 0).float().mean()) if outputs else float("nan"),
        "nonzero_fraction_all_layers": sum(acc[i]["nonzero"].item() for i in acc) / sum(acc[i]["numel"] for i in acc),
    }
    for i in range(len(spks)):
        stats[f"spikes_per_sample_L{i + 1}"] = layer_spikes[i] / n
        stats[f"nonzero_fraction_L{i + 1}"] = acc[i]["nonzero"].item() / acc[i]["numel"]
    return torch.cat(preds), torch.cat(outputs), stats


def timed_passes(model, frames, batch_size, min_seconds, meter=None):
    """Repeats full passes over the test set until min_seconds. Returns energy (J), time (s), number of samples,
    number of passes and per-batch latencies (host, including reading the prediction)."""
    sync = (lambda: torch.cuda.synchronize(frames.device)) if frames.device.type == "cuda" else (lambda: None)
    latencies = []
    n_samples, passes = 0, 0
    sync()
    if meter is not None:
        meter.start()
    t0 = time.perf_counter()
    while True:
        for start in range(0, len(frames), batch_size):
            tb = time.perf_counter()
            out = forward_batch(model, frames[start:start + batch_size])
            out.argmax(1).cpu()
            latencies.append(time.perf_counter() - tb)
            n_samples += out.shape[0]
        passes += 1
        if time.perf_counter() - t0 >= min_seconds:
            break
    sync()
    elapsed = time.perf_counter() - t0
    energy = meter.stop() if meter is not None else float("nan")
    return energy, elapsed, n_samples, passes, np.asarray(latencies)


def measure_idle(meter, seconds):
    meter.start()
    t0 = time.perf_counter()
    time.sleep(seconds)
    return meter.stop() / (time.perf_counter() - t0)


######
# MAIN
######
def main(args, model_path, batch_size, data, meter, meter_kind):
    device = torch.device(args.device)
    model_name = os.path.basename(model_path).replace(".pth", "")
    frames = data["frames"].to(device)
    labels = data["labels"].numpy()
    batch_size = min(batch_size, len(frames))
    model = prepare_model(model_path, device, args.discretized, args.spike_fn)
    if meter_kind == "nvml":
        meter.verify_process(args.skip_gpu_check)

    preds, outputs, stats = stats_pass(model, frames, batch_size)
    preds = preds.numpy()
    accuracy = float(np.mean(preds == labels))
    variant = f"{'disc' if args.discretized else 'float'}-{args.spike_fn}-T{args.time_bins}"
    tag = f"{args.platform}-{model_name}-B{batch_size}-{variant}"
    os.makedirs(f"{args.out_dir}/preds", exist_ok=True)
    with open(f"{args.out_dir}/preds/{tag}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["test_index", "test_key", "label", "prediction"] + [f"class_{i}" for i in range(outputs.shape[1])])
        for idx, key, y, p, o in zip(data["indices"].tolist(), data["keys"], labels.tolist(), preds.tolist(), outputs.tolist()):
            writer.writerow([idx, key, y, p] + [round(v, 4) for v in o])
    print(f"{tag}: accuracy {accuracy * 100:.2f}% | output spikes/sample {stats['spikes_per_sample_output_layer']:.1f}")

    timed_passes(model, frames, batch_size, args.warmup_seconds)  # warm-up (cuDNN, allocations, caches)
    csv_path = f"{args.out_dir}/{args.platform}-{data['dataset']}.csv"
    measure = meter_kind != "none"
    bar = Bar(args.runs, f"{tag} runs", unit="run")  # updated between runs, never inside a measurement window
    for run in range(args.runs):
        idle_before = measure_idle(meter, args.idle_seconds) if measure else float("nan")
        energy, elapsed, n_samples, passes, lat = timed_passes(model, frames, batch_size, args.min_seconds, meter)
        idle_after = measure_idle(meter, args.idle_seconds) if measure else float("nan")
        idle_power = (idle_before + idle_after) / 2
        dynamic_energy = energy - idle_power * elapsed
        row = {
            "model": model_name, "dataset": data["dataset"], "split_hash": data["split_hash"], "platform": args.platform, "run": run, "variant": variant,
            "discretized": args.discretized, "spike_fn": args.spike_fn, "time_bins": args.time_bins,
            "device": str(device), "energy_meter": meter_kind, "clock_label": args.clock_label,
            "torch_threads": torch.get_num_threads(), "batch_size": batch_size,
            "num_samples_test_total": data["n_test_total"], "num_samples_used": len(frames),
            "num_samples_measured": n_samples, "passes": passes,
            "accuracy": accuracy, "macro_f1": macro_f1(labels, preds),
            "duration_s": elapsed, "energy_total_j": energy, "power_idle_before_w": idle_before,
            "power_idle_after_w": idle_after, "power_idle_w": idle_power, "power_total_w": energy / elapsed,
            "power_dynamic_w": dynamic_energy / elapsed,
            "energy_total_mj_per_sample": energy / n_samples * 1e3,
            "energy_dynamic_mj_per_sample": dynamic_energy / n_samples * 1e3,
            "energy_idle_mj_per_sample": idle_power * elapsed / n_samples * 1e3,
            "latency_batch_ms_median": float(np.median(lat) * 1e3),
            "latency_batch_ms_p95": float(np.percentile(lat, 95) * 1e3),
            "time_per_sample_ms": elapsed / n_samples * 1e3,
            "throughput_samples_per_s": n_samples / elapsed,
            "host_framing_ms_per_sample": data["framing_ms_per_sample"],
            "events_per_sample": float(data["n_events"].float().mean()),
            "measurement_boundary": MEASUREMENT_BOUNDARY,
            **stats, **meter.info(),
        }
        print(f"  run {run}: {row['energy_dynamic_mj_per_sample']:.4f} mJ/sample dyn | {row['energy_total_mj_per_sample']:.4f} mJ/sample total "
              f"| P_dyn {row['power_dynamic_w']:.3f} W (idle {idle_power:.3f} W) | batch latency {row['latency_batch_ms_median']:.3f} ms")
        file_exists = os.path.isfile(csv_path)
        with open(csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
        bar.update()
    bar.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=DATASETS)
    parser.add_argument("--model", type=str, default="all", help="Name in models/ (without .pth) or 'all' for the dataset's 4 models")
    parser.add_argument("--batch", type=int, nargs="+", default=None, help="Default: 1 and the training batch")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--platform", type=str, default=None, help="File prefix (e.g. GPU, CPU). Default: the device type")
    parser.add_argument("--energy", type=str, default="auto", choices=["auto", "nvml", "rapl", "none"])
    parser.add_argument("--threads", type=int, default=None, help="torch.set_num_threads (CPU)")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--min-seconds", type=float, default=30.0)
    parser.add_argument("--idle-seconds", type=float, default=30.0)
    parser.add_argument("--warmup-seconds", type=float, default=5.0)
    parser.add_argument("--time-bins", type=int, default=None, help="Default: the bins used in training")
    parser.add_argument("--spike-fn", type=str, default="multi", choices=["multi", "single"])
    parser.add_argument("--discretized", action="store_true", help="Quantizes weights/thresholds as on the Speck (requires samna)")
    parser.add_argument("--clock-label", type=str, default="default", help="E.g. 'lgc-210' after nvidia-smi -lgc 210,210")
    parser.add_argument("--max-samples", type=int, default=None, help="Reproducible random subset of the test set")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-path", type=str, default=f"{PATH}/../../data/")
    parser.add_argument("--models-dir", type=str, default=f"{PATH}/models")
    parser.add_argument("--cache-dir", type=str, default=f"{PATH}/../../data/frames-cache")
    parser.add_argument("--out-dir", type=str, default=f"{PATH}/results")
    parser.add_argument("--skip-gpu-check", action="store_true", help="Do not check the PID in NVML (e.g. containers without --pid=host)")
    parser.add_argument("--only-cache", action="store_true", help="Only creates the frame cache and exits")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    args.time_bins = args.time_bins or CONFIG[args.dataset]["time_bins"]
    args.platform = args.platform or torch.device(args.device).type.upper()
    batches = args.batch or sorted({1, TRAIN_BATCH[args.dataset]})
    models = sorted(glob.glob(f"{args.models_dir}/{args.dataset}-*.pth")) if args.model == "all" else [f"{args.models_dir}/{args.model.replace('.pth', '')}.pth"]
    data = load_frames(args.dataset, args.time_bins, args.data_path, args.cache_dir, args.seed, args.max_samples)
    data["dataset"] = args.dataset
    print(f"{args.dataset}: {len(data['frames'])}/{data['n_test_total']} test samples, frames {tuple(data['frames'].shape[1:])}, "
          f"framing {data['framing_ms_per_sample']:.2f} ms/sample (host, one-off)")
    if args.only_cache:
        sys.exit(0)
    os.makedirs(args.out_dir, exist_ok=True)
    meter, meter_kind = make_meter(args.energy, torch.device(args.device))
    print(f"Energy meter: {meter_kind} | {meter.info()}")
    for model_path in models:
        for batch_size in batches:
            main(args, model_path, batch_size, data, meter, meter_kind)

"""
# See README.md (section "GPU/CPU inference measurement (v2)").
"""
