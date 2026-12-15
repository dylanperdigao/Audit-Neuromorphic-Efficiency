"""Speck evaluation with the same test set as the GPU (splits/<DATASET>.json) and an instrumented protocol.

Main properties:
- Test set from splits/<DATASET>.json (modules/data.py): same samples and same preprocessing as the GPU, on any OS.
- A sample ends at a barrier, not after a silence. The sinabs forward considers a sample finished
  after 0.1 s without output spikes. When the input arrives faster than the chip processes it (N-Caltech101: ~95k
  events in 0.3 s), that silence happens while input is still waiting to be processed, and it spills into the next
  samples; the queue grows over the run and the predictions lag several samples behind. Here, after the spikes, a
  neuron read is sent to each core in layer order and the script waits for the reply: core k only answers after
  processing what it received before, and the previous cores have already finished. --sync-check confirms this on
  the chip.
- Neuron states set to zero before each sample (IAF without leak: otherwise the potential carries over from one
  sample to the next), as on the GPU.
- Per-sample validation: spikes still in the buffer before the sample (stale_events) and spikes with a timestamp later
  than the time the sample ran (late_outputs). Both must be 0.
- Sample order shuffled in each run (--order): a residual leak between samples shows up as an error and not as a
  correct answer (with the test set sorted by class, a lagged prediction is usually of the same class).
- --sync silence --no-reset reproduces the old protocol (for comparison).
- Measures per sample the host conversion, the reset, the write, the wait until the barrier and, on the device
  clock, the first/last input and output events (chip tail).
- Per-sample predictions in ALL runs, with the test index and path (allows paired tests against the GPU).
  No output spikes = no decision (pred -1, counts as an error), as in test-gpu.py.
- Power per channel (all monitor channels), idle (stopwatch stopped) and "active idle" (stopwatch running and output
  being read, without input); dynamic energy per sample and an estimate without the protocol cost.
- Power monitor attached to the same device handle used by sinabs (without opening the devkit twice).
- Optional, separate pass (no energy) with monitor_layers="all" to count spikes per layer on the chip.
- --check: validates the chip mapping and the event conversion without the devkit connected.
- --events-dir: reads the test events exported by export-test-events.py (host without datasets or tonic, e.g. Pi).
- One summary per model (SPECK-<model>.csv, rewritten when the model is evaluated again), with host and versions.
"""
import argparse
import csv
import glob
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

PATH = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PATH)

from modules.data import CONFIG, SplitDataset, load_splits, split_hash  # noqa: E402
from modules.progress import Bar  # noqa: E402

RAILS = {0: "io", 1: "ram", 2: "logic"}  # sum = "chip rails"
PROTOCOL_VERSION = 2  # 1: end by silence, no reset (sinabs forward); 2: per-core barrier + state reset


##########
# DATASETS
##########
class ExportedEvents:
    """Test events exported by export-test-events.py (same interface as SplitDataset(framed=False))."""

    def __init__(self, events_dir, dataset):
        self.dir = os.path.join(events_dir, dataset)
        with open(os.path.join(self.dir, "index.json")) as f:
            self.index = json.load(f)
        expected = split_hash(load_splits(dataset))
        if self.index["split_hash"] != expected:
            raise RuntimeError(f"Events in {self.dir} are from split {self.index['split_hash']}, but splits/{dataset}.json is {expected}.")
        self.split = load_splits(dataset)
        self.keys = self.index["keys"]
        self.labels = torch.tensor(self.index["labels"])
        self.num_classes = self.index["num_classes"]
        self.input_size = tuple(self.index["input_size"])

    def __len__(self):
        return self.index["n"]

    def __getitem__(self, i):
        with np.load(os.path.join(self.dir, f"{i:05d}.npz")) as data:
            return data["events"], int(self.labels[i])


def host_info():
    """Host and versions (host-side times depend on the machine); temperature and throttling on the Raspberry Pi."""
    import samna
    import sinabs

    info = {"host": platform.node(), "host_machine": platform.machine(), "python": platform.python_version(),
            "samna": samna.__version__, "sinabs": sinabs.__version__, "torch": torch.__version__}
    if shutil.which("vcgencmd"):
        for key, cmd in (("soc_temp", "measure_temp"), ("throttled", "get_throttled")):
            try:
                info[key] = subprocess.run(["vcgencmd", cmd], capture_output=True, text=True, check=True).stdout.strip()
            except (OSError, subprocess.CalledProcessError):
                pass
    return info


#########
# METRICS
#########
def macro_f1(labels, preds):
    scores = []
    for c in np.unique(labels):
        tp = np.sum((preds == c) & (labels == c))
        fp = np.sum((preds == c) & (labels != c))
        fn = np.sum((preds != c) & (labels == c))
        scores.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores))


########
# DEVICE
########
def load_network(model_path, input_size):
    from sinabs.backend.dynapcnn import DynapcnnNetwork

    snn = torch.load(model_path, map_location="cpu", weights_only=False)[1:-1]  # without FlattenTime/UnflattenTime
    return DynapcnnNetwork(snn, input_shape=(input_size[-1], input_size[0], input_size[1]), discretize=True, dvs_input=False)


def core_of_layer(net, layer):
    mapping = getattr(net, "layer2core_map", None)
    if isinstance(mapping, dict) and layer in mapping:
        return int(mapping[layer])
    ordering = net.chip_layers_ordering
    return int(ordering[layer] if not isinstance(ordering, dict) else ordering[layer])


class Chip:
    """Network on the devkit: input write, spike readout, read barriers and neuron state reset."""

    def __init__(self, model_path, input_size, factory, device, poll, timeout, monitor_layers=None):
        self.net = load_network(model_path, input_size)
        neurons = {int(k): int(v) for k, v in self.net.memory_summary()["neuron"].items()}
        self.net.to(device=device, **({"monitor_layers": monitor_layers} if monitor_layers else {}))
        self.factory, self.poll, self.timeout = factory, poll, timeout
        self.ev = factory.get_config_builder().get_samna_module().event
        self.layers = sorted(neurons)
        self.cores = [core_of_layer(self.net, layer) for layer in self.layers]
        self.first_core, self.last_core = self.cores[0], self.cores[-1]
        self.devkit = self.net.samna_device
        self.stopwatch = self.devkit.get_stop_watch()
        self.inp, self.out = self.net.samna_input_buffer, self.net.samna_output_buffer
        self.reset_events = []
        for layer, core in zip(self.layers, self.cores):
            for address in range(neurons[layer]):  # neuron memory used by the layer (sinabs memory_summary)
                write = self.ev.WriteNeuronValue()
                write.layer, write.address, write.neuron_state = core, address, 0
                self.reset_events.append(write)

    def close(self):
        """Stops the sinabs input/output graphs (otherwise samna warns that they were destroyed while running)."""
        for name in ("device_input_graph", "device_output_graph"):
            graph = getattr(self.net, name, None)
            if graph is not None:
                graph.stop()

    def read_request(self, core):
        request = self.ev.ReadNeuronValue()
        request.layer, request.address = core, 0
        return request

    def collect(self, spikes, core=None):
        """Appends the spikes in the output buffer to `spikes`; True if the reply to the `core` read arrived."""
        replied = False
        for e in self.out.get_events():
            name = type(e).__name__
            if name == "Spike":
                spikes.append(e)
            elif name == "NeuronValue" and core is not None and int(e.layer) == core:
                replied = True
        return replied

    def wait_reply(self, core, spikes):
        deadline = time.perf_counter() + self.timeout
        while not self.collect(spikes, core):
            if time.perf_counter() > deadline:
                raise RuntimeError(f"Core {core} did not answer within {self.timeout} s (devkit stuck? unplug and replug the USB)")
            time.sleep(self.poll)
        return time.perf_counter()

    def barrier(self, spikes, first_sent=False):
        """Reads one neuron in each core, in layer order; returns the time of each reply."""
        replies = []
        for i, core in enumerate(self.cores):
            if not (i == 0 and first_sent):
                self.inp.write([self.read_request(core)])
            replies.append(self.wait_reply(core, spikes))
        return replies

    def reset_states(self, spikes):
        """Sets the potential of all neurons in use to zero (as the GPU does between samples) and waits until it is applied."""
        self.inp.write(self.reset_events)
        self.barrier(spikes)

    def wait_silence(self, spikes, silence, t_from=None):
        """Reads spikes until `silence` s pass without any."""
        last = t_from or time.perf_counter()
        while time.perf_counter() - last < silence:
            time.sleep(self.poll)
            n = len(spikes)
            self.collect(spikes)
            if len(spikes) > n:
                last = time.perf_counter()


class PowerMonitor:
    def __init__(self, devkit, frequency_hz):
        import samna

        self.monitor = devkit.get_power_monitor()
        self.sink = samna.BasicSinkNode_unifirm_modules_events_measurement()
        self.graph = samna.graph.EventFilterGraph()
        self.graph.sequential([self.monitor.get_source_node(), self.sink])
        self.graph.start()
        self.frequency_hz = frequency_hz

    def start(self):
        self.sink.get_events()
        self.monitor.start_auto_power_measurement(self.frequency_hz)

    def stop(self):
        self.monitor.stop_auto_power_measurement()
        time.sleep(0.05)
        events = self.sink.get_events()
        per_channel = {}
        for e in events:
            per_channel.setdefault(int(e.channel), []).append(float(e.value))
        return {ch: (float(np.mean(v)), len(v)) for ch, v in sorted(per_channel.items())}

    def close(self):
        self.graph.stop()


def chip_power(channels):
    return sum(channels[c][0] for c in RAILS if c in channels)


def measure_quiet(power, seconds, stopwatch=None, output_buffer=None, poll=0.01):
    """Idle (stopwatch stopped) or, with stopwatch/output_buffer, 'active idle': stopwatch running and the output being
    read as during inference, but without input events."""
    if stopwatch is not None:
        stopwatch.reset()
        stopwatch.start()
    power.start()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        time.sleep(poll)
        if output_buffer is not None:
            output_buffer.get_events()
    channels = power.stop()
    if stopwatch is not None:
        stopwatch.stop()
    return channels


def infer(chip, events, args, sync=None):
    """Instrumented forward: returns the output spikes and the time of each phase (host and device)."""
    sync = sync or args.sync
    t = {}
    t0 = time.perf_counter()
    device_events = chip.factory.xytp_to_events(events, layer=chip.first_core, reset_timestamps=True)
    t["convert_s"] = time.perf_counter() - t0
    in_ts = [e.timestamp for e in device_events]

    t1 = time.perf_counter()
    stale = []
    if args.reset_states:
        chip.reset_states(stale)
    chip.collect(stale)  # whatever is still in the buffer: empty if the previous sample really finished
    t["stale_events"] = len(stale)
    t2 = time.perf_counter()
    t["reset_s"] = t2 - t1
    chip.stopwatch.reset()
    chip.stopwatch.start()
    t_sw = time.perf_counter()
    t["setup_s"] = t_sw - t2

    out = []
    if sync == "barrier":
        chip.inp.write(device_events + [chip.read_request(chip.first_core)])
        t3 = time.perf_counter()
        replies = chip.barrier(out, first_sent=True)
        t4 = time.perf_counter()
        t["input_done_s"] = replies[0] - t_sw  # reply of the 1st core: all input processed
        while time.perf_counter() - t4 < args.grace:  # spikes of the last core still on their way to the host
            time.sleep(chip.poll)
            chip.collect(out)
    else:  # old protocol (sinabs forward): real-time replay, then `silence` s without output
        chip.inp.write(device_events)
        t3 = time.perf_counter()
        replay_end = t_sw + max(in_ts) * 1e-6
        while time.perf_counter() < replay_end:
            time.sleep(min(chip.poll, max(replay_end - time.perf_counter(), 0)))
            chip.collect(out)
        t4 = time.perf_counter()
        t["input_done_s"] = None
        chip.wait_silence(out, args.silence)
    t5 = time.perf_counter()
    chip.stopwatch.stop()
    t["write_s"] = t3 - t_sw
    t["wait_s"] = t4 - t3
    t["grace_s"] = t5 - t4
    t["protocol_s"] = t["reset_s"] + t["setup_s"] + t["write_s"] + t["wait_s"] + t["grace_s"]
    t["total_s"] = time.perf_counter() - t0

    out_ts = [e.timestamp for e in out]
    elapsed_us = (t5 - t_sw) * 1e6
    t["late_outputs"] = int(sum(ts > elapsed_us + 10_000 for ts in out_ts))  # impossible on this sample's clock
    t["dev_first_in_us"], t["dev_last_in_us"] = min(in_ts), max(in_ts)
    t["dev_first_out_us"] = min(out_ts) if out_ts else None
    t["dev_last_out_us"] = max(out_ts) if out_ts else None
    t["chip_tail_us"] = (max(out_ts) - max(in_ts)) if out_ts else None
    return out, t


def class_counts(chip, spikes, num_classes):
    counts = np.zeros(num_classes, dtype=int)
    for e in spikes:
        if int(e.layer) == chip.last_core:
            counts[int(e.feature)] += 1
    return counts


######
# MAIN
######
def evaluate_model(args, model_path, testset, indices, factory, devkit_name):
    model_name = os.path.basename(model_path).replace(".pth", "")
    num_classes = testset.num_classes
    chip = Chip(model_path, testset.input_size, factory, devkit_name, args.poll, args.barrier_timeout)
    power = PowerMonitor(chip.devkit, args.power_frequency_hz)
    labels_all = testset.labels.numpy()
    os.makedirs(f"{args.out_dir}/preds", exist_ok=True)
    summary_path = f"{args.out_dir}/SPECK-{model_name}.csv"
    done_runs = set()
    if args.first_run == 0 and os.path.isfile(summary_path):
        os.remove(summary_path)  # new evaluation of the model: do not accumulate runs from interrupted evaluations
    elif os.path.isfile(summary_path):
        # runs added by an interrupted call (run-speck.sh only updates its marker when a call ends): kept, not redone
        with open(summary_path, newline="") as f:
            done_runs = {int(row["run"]) for row in csv.DictReader(f)}
    try:
        idle = measure_quiet(power, args.idle_seconds)
        active_idle = measure_quiet(power, args.idle_seconds, chip.stopwatch, chip.out, args.poll)
        for run in range(args.first_run, args.runs):
            if run in done_runs:
                print(f"{model_name} run {run}: already in {summary_path}; skipping", flush=True)
                continue
            order = list(indices)
            if args.order == "shuffled":
                random.Random(args.seed + run).shuffle(order)
            rows, preds = [], []
            bar = Bar(len(order), f"{model_name} run {run + 1}/{args.runs}", unit="sample")
            correct = 0
            power.start()
            t_run = time.perf_counter()
            for k, idx in enumerate(order, start=1):
                events, label = testset[idx]
                out, t = infer(chip, events, args)
                counts = class_counts(chip, out, num_classes)
                pred = int(counts.argmax()) if counts.sum() > 0 else -1
                preds.append(pred)
                correct += pred == int(label)
                bar.update(acc=f"{correct / k * 100:.1f}%")
                rows.append({"run": run, "position": k - 1, "test_index": idx, "test_key": testset.keys[idx], "label": int(label),
                             "prediction": pred, "input_events": len(events), "output_events": int(counts.sum()), **t,
                             **{f"class_{c}": int(counts[c]) for c in range(num_classes)}})
                if k % args.progress_every == 0 or k == len(order):
                    elapsed = time.perf_counter() - t_run
                    recent = rows[-args.progress_every:]
                    bad = sum(r["stale_events"] > 0 or r["late_outputs"] > 0 for r in rows)
                    print(f"{model_name} run {run + 1}/{args.runs}: {k}/{len(order)} samples | {elapsed / k:.2f} s/sample "
                          f"(conversion {np.mean([r['convert_s'] for r in recent]):.2f} s, reset {np.mean([r['reset_s'] for r in recent]):.2f} s, "
                          f"wait {np.mean([r['wait_s'] for r in recent]):.2f} s) | acc so far "
                          f"{np.mean(np.asarray(preds) == labels_all[order[:k]]) * 100:.1f}% | samples with leaks {bad} | "
                          f"~{(len(order) - k) * elapsed / k / 60:.0f} min left in this run", flush=True)
            duration = time.perf_counter() - t_run
            channels = power.stop()
            bar.close()

            n = len(order)
            labels = labels_all[order]
            preds = np.asarray(preds)
            p_run, p_idle, p_active = chip_power(channels), chip_power(idle), chip_power(active_idle)
            protocol_s = sum(r["protocol_s"] for r in rows)
            e_dyn = (p_run - p_idle) * duration
            e_protocol = max(p_active - p_idle, 0.0) * protocol_s
            tails = [r["chip_tail_us"] for r in rows if r["chip_tail_us"] is not None]
            done = [r["input_done_s"] for r in rows if r["input_done_s"] is not None]
            stale = np.mean([r["stale_events"] > 0 for r in rows])
            late = np.mean([r["late_outputs"] > 0 for r in rows])
            summary = {
                "model": model_name, "dataset": args.dataset, "split_hash": split_hash(testset.split), "run": run,
                "num_samples_test_total": len(testset), "num_samples": n,
                "accuracy": float(np.mean(preds == labels)), "macro_f1": macro_f1(labels, preds),
                "zero_output_fraction": float(np.mean(preds == -1)),
                "protocol_version": PROTOCOL_VERSION if args.sync == "barrier" and args.reset_states else 1,
                "sync": args.sync, "reset_states": args.reset_states, "order": args.order,
                "stale_samples_fraction": float(stale), "late_samples_fraction": float(late),
                "duration_s": duration, "time_per_sample_s": duration / n,
                "power_chip_w": p_run, "power_idle_w": p_idle, "power_active_idle_w": p_active, "power_dynamic_w": p_run - p_idle,
                "energy_total_mj_per_sample": p_run * duration / n * 1e3,
                "energy_dynamic_mj_per_sample": e_dyn / n * 1e3,
                "energy_dynamic_minus_protocol_mj_per_sample": (e_dyn - e_protocol) / n * 1e3,
                **{f"{k}_mean": float(np.mean([r[k] for r in rows])) for k in ("convert_s", "reset_s", "setup_s", "write_s", "wait_s", "grace_s", "protocol_s", "total_s")},
                "input_done_s_median": float(np.median(done)) if done else None,
                "chip_tail_us_median": float(np.median(tails)) if tails else None,
                "chip_tail_us_p95": float(np.percentile(tails, 95)) if tails else None,
                "output_events_per_sample": float(np.mean([r["output_events"] for r in rows])),
                "input_events_per_sample": float(np.mean([r["input_events"] for r in rows])),
                "neurons_reset": len(chip.reset_events), "poll_s": args.poll, "grace_s": args.grace, "silence_s": args.silence,
                "power_frequency_hz": args.power_frequency_hz,
                **{f"power_ch{c}_w": v[0] for c, v in channels.items()}, **{f"power_samples_ch{c}": v[1] for c, v in channels.items()},
                **{f"idle_ch{c}_w": v[0] for c, v in idle.items()}, **{f"active_idle_ch{c}_w": v[0] for c, v in active_idle.items()},
                "cores": json.dumps(chip.cores), "first_core": chip.first_core, "last_core": chip.last_core,
                "measurement_boundary": "Speck chip rails (channels 0-2: io, ram, logic) over the whole loop, including host "
                                        "conversion, state reset and USB transfer time; per-phase times reported separately",
                "events_source": args.events_dir or "SplitDataset", **host_info(),
            }
            print(f"{model_name} run {run}: acc {summary['accuracy'] * 100:.2f}% | {summary['energy_dynamic_mj_per_sample']:.3f} mJ/sample dyn "
                  f"({summary['energy_dynamic_minus_protocol_mj_per_sample']:.3f} without protocol) | {summary['time_per_sample_s']:.3f} s/sample | "
                  f"samples with leaks: {stale * 100:.1f}% stale, {late * 100:.1f}% late", flush=True)
            if stale > 0 or late > 0:
                print(f"WARNING: {model_name} run {run} has spikes from other samples; the results of this run are not reliable.", flush=True)
            with open(f"{args.out_dir}/preds/SPECK-{model_name}-run{run}.csv", "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            exists = os.path.isfile(summary_path)
            with open(summary_path, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
                if not exists:
                    writer.writeheader()
                writer.writerow(summary)
    finally:
        power.close()
        chip.close()


def monitor_layers_pass(args, model_path, testset, indices, factory, devkit_name):
    """Spikes per layer on the chip (without measuring energy: reading all layers increases the traffic)."""
    model_name = os.path.basename(model_path).replace(".pth", "")
    chip = Chip(model_path, testset.input_size, factory, devkit_name, args.poll, args.barrier_timeout, monitor_layers="all")
    core_to_layer = dict(zip(chip.cores, chip.layers))
    rows = []
    try:
        with Bar(len(indices), f"{model_name} spikes per layer", unit="sample", quiet=True) as bar:
            for idx in indices:
                events, label = testset[idx]
                out, t = infer(chip, events, args)
                per_layer = {}
                for e in out:
                    layer = core_to_layer.get(int(e.layer), int(e.layer))
                    per_layer[layer] = per_layer.get(layer, 0) + 1
                rows.append({"test_index": idx, "test_key": testset.keys[idx], "label": int(label), "input_events": len(events),
                             "stale_events": t["stale_events"], "late_outputs": t["late_outputs"],
                             **{f"spikes_L{layer + 1}": per_layer.get(layer, 0) for layer in chip.layers}})
                bar.update()
    finally:
        chip.close()
    with open(f"{args.out_dir}/SPECK-{model_name}-layers.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{model_name}: spikes per layer (mean) " + json.dumps({k: round(float(np.mean([r[k] for r in rows])), 1) for k in rows[0] if k.startswith("spikes_")}))


def sync_check(args, model_path, testset, indices, factory, devkit_name):
    """On the chip: does the barrier catch every spike of the sample? For each sample, runs a reference that waits
    `--ref-silence` s without any spike after the reset, the barrier protocol (then waits `--ref-silence` s again for
    anything arriving after the barrier) and the reference again. Samples: those with the most events (the ones that
    saturate the chip) and random ones. Returns True if no spike arrives after the barrier or leaks between samples."""
    model_name = os.path.basename(model_path).replace(".pth", "")
    chip = Chip(model_path, testset.input_size, factory, devkit_name, args.poll, args.barrier_timeout)
    rng = random.Random(args.seed)
    pool = rng.sample(indices, min(len(indices), 200))
    sizes = {i: len(testset[i][0]) for i in pool}
    heavy = sorted(pool, key=lambda i: -sizes[i])[: args.sync_check_samples // 2]
    rest = [i for i in pool if i not in heavy]
    chosen = heavy + rest[: args.sync_check_samples - len(heavy)]
    print(f"{model_name}: barrier check on {len(chosen)} samples (cores {chip.cores}, {len(chip.reset_events)} neurons reset)")

    def reference(device_events):
        spikes = []
        chip.reset_states(spikes)
        stale = len(spikes)
        spikes.clear()
        chip.stopwatch.reset()
        chip.stopwatch.start()
        t0 = time.perf_counter()
        chip.inp.write(device_events)
        chip.wait_silence(spikes, args.ref_silence, t_from=t0 + max(e.timestamp for e in device_events) * 1e-6)
        last = time.perf_counter() - t0 - args.ref_silence
        chip.stopwatch.stop()
        return class_counts(chip, spikes, testset.num_classes), last, stale

    def pred(counts):
        return int(counts.argmax()) if counts.sum() else -1

    rows = []
    bar = Bar(len(chosen), f"{model_name} barrier check", unit="sample")
    try:
        for idx in chosen:
            events, label = testset[idx]
            device_events = chip.factory.xytp_to_events(events, layer=chip.first_core, reset_timestamps=True)
            ref1, ref_s, stale1 = reference(device_events)
            out, t = infer(chip, events, args, sync="barrier")
            after = []
            chip.wait_silence(after, args.ref_silence)
            ref2, _, stale2 = reference(device_events)
            counts = class_counts(chip, out, testset.num_classes)
            row = {"test_index": idx, "label": int(label), "input_events": len(events),
                   "ref1_output_spikes": int(ref1.sum()), "barrier_output_spikes": int(counts.sum()), "ref2_output_spikes": int(ref2.sum()),
                   "spikes_after_barrier": len(after), "stale_events": t["stale_events"] + stale1 + stale2, "late_outputs": t["late_outputs"],
                   "diff_barrier_ref1": int(np.abs(counts - ref1).sum()), "diff_ref2_ref1": int(np.abs(ref2 - ref1).sum()),
                   "pred_ref1": pred(ref1), "pred_barrier": pred(counts), "pred_ref2": pred(ref2),
                   "ref_last_output_s": round(ref_s, 3), "input_done_s": round(t["input_done_s"], 3),
                   "wait_s": round(t["wait_s"], 3), "reset_s": round(t["reset_s"], 3)}
            rows.append(row)
            print("  " + " | ".join(f"{k}={v}" for k, v in row.items()), flush=True)
            bar.update()
    finally:
        bar.close()
        chip.close()
    # The barrier only misses spikes if some arrive after it; count differences without that are the chip's own
    # variation between repetitions of the same input (compared with the variation between two references).
    ok = all(r["spikes_after_barrier"] == 0 and r["stale_events"] == 0 and r["late_outputs"] == 0 for r in rows)
    with open(f"{args.out_dir}/SPECK-{model_name}-synccheck.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    n = len(rows)
    print(f"{model_name}: {'OK' if ok else 'FAILED'} — spikes after the barrier {sum(r['spikes_after_barrier'] for r in rows)}, "
          f"stale {sum(r['stale_events'] for r in rows)}, late {sum(r['late_outputs'] for r in rows)} | chip variation: "
          f"mean difference barrier-ref1 {np.mean([r['diff_barrier_ref1'] for r in rows]):.1f} spikes, ref2-ref1 "
          f"{np.mean([r['diff_ref2_ref1'] for r in rows]):.1f} (out of {np.mean([r['ref1_output_spikes'] for r in rows]):.0f}); same prediction "
          f"barrier/ref1 {sum(r['pred_barrier'] == r['pred_ref1'] for r in rows)}/{n}, ref2/ref1 {sum(r['pred_ref2'] == r['pred_ref1'] for r in rows)}/{n} | "
          f"input processed in {np.median([r['input_done_s'] for r in rows]):.2f} s (median), reset {np.median([r['reset_s'] for r in rows]):.2f} s")
    return ok


def check(args, models, testset, indices, factory):
    """Without the devkit: validates the split, the chip mapping and the event conversion."""
    for model_path in models:
        net = load_network(model_path, testset.input_size)
        print(os.path.basename(model_path), "memory:", net.memory_summary())
    for idx in indices[:3]:
        events, label = testset[idx]
        t0 = time.perf_counter()
        device_events = factory.xytp_to_events(events, layer=0, reset_timestamps=True)
        print(f"sample {idx} ({testset.keys[idx]}): {len(events)} events, conversion {time.perf_counter() - t0:.3f} s, "
              f"replay {max(e.timestamp for e in device_events) / 1e6:.3f} s")


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)  # with output to a file (run-speck.sh), each line shows up right away
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=list(CONFIG))
    parser.add_argument("--model", type=str, default="all", help="Name in models/ (without .pth) or 'all'")
    parser.add_argument("--models-dir", type=str, default=f"{PATH}/models")
    parser.add_argument("--device", type=str, default="speck2fdevkit")
    parser.add_argument("--runs", type=int, default=5, help="Total number of runs of the model")
    parser.add_argument("--first-run", type=int, default=0, help="First run to do (>0 adds runs to an existing summary)")
    parser.add_argument("--max-samples", type=int, default=None, help="Reproducible random subset (same as test-gpu.py)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--order", choices=["shuffled", "sorted"], default="shuffled", help="Sample order in each run (shuffled with seed+run)")
    parser.add_argument("--sync", choices=["barrier", "silence"], default="barrier", help="End of sample: per-core barrier, or silence (sinabs forward)")
    parser.add_argument("--no-reset", dest="reset_states", action="store_false", help="Do not set the neuron states to zero between samples (sinabs forward)")
    parser.add_argument("--barrier-timeout", type=float, default=120.0, help="Maximum wait for a core's reply (s)")
    parser.add_argument("--grace", type=float, default=0.02, help="Output readout after the barrier (s)")
    parser.add_argument("--idle-seconds", type=float, default=10.0)
    parser.add_argument("--power-frequency-hz", type=int, default=100)
    parser.add_argument("--poll", type=float, default=0.002, help="Output polling interval (s)")
    parser.add_argument("--silence", type=float, default=0.1, help="Only with --sync silence: end of sample after this time without output (s)")
    parser.add_argument("--monitor-samples", type=int, default=100, help="Samples of the monitor_layers='all' pass (0 = skip it)")
    parser.add_argument("--data-path", type=str, default=f"{PATH}/../../data/")
    parser.add_argument("--events-dir", type=str, default=None, help="Events exported by export-test-events.py (instead of --data-path)")
    parser.add_argument("--out-dir", type=str, default=f"{PATH}/results/speck")
    parser.add_argument("--progress-every", type=int, default=25, help="Progress line every N samples")
    parser.add_argument("--check", action="store_true", help="Validates without the devkit and exits")
    parser.add_argument("--sync-check", action="store_true", help="On the chip: checks the barrier against a reference and exits (code 2 on failure)")
    parser.add_argument("--sync-check-samples", type=int, default=16)
    parser.add_argument("--ref-silence", type=float, default=3.0, help="Reference silence in --sync-check (s)")
    args = parser.parse_args()

    from sinabs.backend.dynapcnn.chip_factory import ChipFactory

    testset = ExportedEvents(args.events_dir, args.dataset) if args.events_dir else SplitDataset(args.dataset, "test", args.data_path, framed=False)
    indices = list(range(len(testset)))
    if args.max_samples and args.max_samples < len(indices):
        indices = sorted(random.Random(args.seed).sample(indices, args.max_samples))
    models = sorted(glob.glob(f"{args.models_dir}/{args.dataset}-*.pth")) if args.model == "all" else [f"{args.models_dir}/{args.model.replace('.pth', '')}.pth"]
    factory = ChipFactory(args.device.lower())
    print(f"{args.dataset}: {len(indices)}/{len(testset)} test samples (split {split_hash(load_splits(args.dataset))}), {len(models)} models")
    if args.check:
        check(args, models, testset, indices, factory)
        sys.exit(0)

    import samna

    if not samna.device.get_all_devices():
        raise RuntimeError("No Speck devkit found.")
    os.makedirs(args.out_dir, exist_ok=True)
    if args.sync_check:
        results = [sync_check(args, model_path, testset, indices, factory, args.device.lower()) for model_path in models]
        sys.exit(0 if all(results) else 2)
    for model_path in models:
        if args.first_run < args.runs:
            evaluate_model(args, model_path, testset, indices, factory, args.device.lower())
        # spikes per layer: with every new evaluation, and whenever missing (e.g. its first evaluation was interrupted)
        layers_path = f"{args.out_dir}/SPECK-{os.path.basename(model_path).replace('.pth', '')}-layers.csv"
        if args.monitor_samples and (args.first_run == 0 or not os.path.isfile(layers_path)):
            monitor_indices = sorted(random.Random(args.seed).sample(indices, min(args.monitor_samples, len(indices))))
            monitor_layers_pass(args, model_path, testset, monitor_indices, factory, args.device.lower())
