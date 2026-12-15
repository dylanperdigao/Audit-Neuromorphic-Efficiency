"""Check before measuring energy on a GPU (written for the VM).

Meant to run with the GPU already locked in exclusive mode (nvidia-smi -c 3) and the only one visible
(CUDA_VISIBLE_DEVICES): opens a CUDA context only on --device; the other GPUs are only listed through NVML,
which does not create a context. Do not run at the same time as test-gpu.py (exclusive mode = one process).

Confirms, without changing anything on the system:
- whether the GPU is in passthrough (full NVML) or vGPU (energy counters often unavailable);
- the torch (cuda:N) <-> NVML mapping (UUID, or CUDA_VISIBLE_DEVICES in PCI order) and that this process shows up
  in NVML on the measured GPU;
- whether the cumulative NVML energy counter works and responds to load (idle vs. matmul load);
- compute mode, persistence mode, supported clocks (for nvidia-smi -lgc) and CPU RAPL.
Send the output (or the JSON) back before running test-gpu.py.
"""
import os

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import argparse
import glob
import json
import time

import torch

VIRT_MODES = {0: "NONE (bare metal)", 1: "PASSTHROUGH", 2: "VGPU (guest)", 3: "HOST_VGPU", 4: "HOST_VSGA"}
COMPUTE_MODES = {0: "DEFAULT", 1: "EXCLUSIVE_THREAD", 2: "PROHIBITED", 3: "EXCLUSIVE_PROCESS"}


def text(value):
    return value.decode() if isinstance(value, bytes) else value


def try_call(fn, *args):
    try:
        return fn(*args)
    except Exception as e:
        return f"unsupported ({type(e).__name__}: {e})"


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


def energy_test(nvml, handle, device, seconds):
    """Reads the energy counter at idle and under load; returns the mean power of each phase."""
    read = lambda: nvml.nvmlDeviceGetTotalEnergyConsumption(handle)
    try:
        a = torch.randn(4096, 4096, device=device)
        torch.cuda.synchronize(device)
        e0, t0 = read(), time.perf_counter()
        time.sleep(seconds)
        e1, t1 = read(), time.perf_counter()
        while time.perf_counter() - t1 < seconds:
            a = (a @ a).clamp_(-1, 1)
        torch.cuda.synchronize(device)
        e2, t2 = read(), time.perf_counter()
    except Exception as e:
        return {"energy_counter": f"unsupported ({type(e).__name__}: {e})"}
    idle_w = (e1 - e0) / 1000.0 / (t1 - t0)
    load_w = (e2 - e1) / 1000.0 / (t2 - t1)
    return {"energy_counter": "ok", "idle_w": round(idle_w, 2), "load_w": round(load_w, 2),
            "responds_to_load": load_w > idle_w + 20}


def main(device, seconds):
    import pynvml as nvml

    report = {"CUDA_DEVICE_ORDER": os.environ.get("CUDA_DEVICE_ORDER"), "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "torch": torch.__version__, "cuda_available": torch.cuda.is_available(), "all_gpus_nvml": [], "gpus": []}
    nvml.nvmlInit()
    report["driver"] = text(nvml.nvmlSystemGetDriverVersion())
    for i in range(nvml.nvmlDeviceGetCount()):
        handle = nvml.nvmlDeviceGetHandleByIndex(i)
        uuid = text(nvml.nvmlDeviceGetUUID(handle))
        processes = try_call(nvml.nvmlDeviceGetComputeRunningProcesses, handle)
        report["all_gpus_nvml"].append({
            "nvml_index": i, "name": text(nvml.nvmlDeviceGetName(handle)), "uuid": uuid,
            "compute_mode": COMPUTE_MODES.get(try_call(nvml.nvmlDeviceGetComputeMode, handle), "unknown"),
            "running_processes": len(processes) if isinstance(processes, list) else processes,
        })

    for t in [torch.device(device).index or 0]:
        nvml_index, matched_by = nvml_index_for_torch_device(nvml, t)
        handle = nvml.nvmlDeviceGetHandleByIndex(nvml_index)
        clocks = try_call(nvml.nvmlDeviceGetSupportedMemoryClocks, handle)
        gfx = try_call(nvml.nvmlDeviceGetSupportedGraphicsClocks, handle, clocks[0]) if isinstance(clocks, list) else clocks
        gpu = {
            "torch_device": f"cuda:{t}",
            "nvml_index": nvml_index,
            "matched_by": matched_by,
            "name": text(nvml.nvmlDeviceGetName(handle)),
            "pci_bus_id": text(nvml.nvmlDeviceGetPciInfo(handle).busId),
            "virtualization": VIRT_MODES.get(try_call(nvml.nvmlDeviceGetVirtualizationMode, handle), "unknown"),
            "compute_mode": COMPUTE_MODES.get(try_call(nvml.nvmlDeviceGetComputeMode, handle), "unknown"),
            "persistence_mode": try_call(nvml.nvmlDeviceGetPersistenceMode, handle),
            "power_draw_w": try_call(lambda h: nvml.nvmlDeviceGetPowerUsage(h) / 1000.0, handle),
            "power_limit_w": try_call(lambda h: nvml.nvmlDeviceGetPowerManagementLimit(h) / 1000.0, handle),
            "pstate": try_call(nvml.nvmlDeviceGetPerformanceState, handle),
            "sm_clock_mhz": try_call(nvml.nvmlDeviceGetClockInfo, handle, nvml.NVML_CLOCK_SM),
            "min_supported_sm_clock_mhz": min(gfx) if isinstance(gfx, list) else gfx,
            "running_processes": (lambda p: len(p) if isinstance(p, list) else p)(try_call(nvml.nvmlDeviceGetComputeRunningProcesses, handle)),
        }
        gpu.update(energy_test(nvml, handle, torch.device(f"cuda:{t}"), seconds))
        gpu["this_process_on_measured_gpu"] = process_on_gpu(nvml, handle)
        report["gpus"].append(gpu)

    report["cpu_rapl_domains"] = sorted(os.path.basename(d) for d in glob.glob("/sys/class/powercap/intel-rapl:*")) or "none (RAPL unavailable)"
    report["rapl_readable"] = all(os.access(f"{d}/energy_uj", os.R_OK) for d in glob.glob("/sys/class/powercap/intel-rapl:*")) if report["cpu_rapl_domains"] != "none (RAPL unavailable)" else False
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:0", help="GPU to test (the one you locked); with CUDA_VISIBLE_DEVICES=N it is cuda:0")
    parser.add_argument("--seconds", type=float, default=5.0, help="Duration of each phase (idle and load)")
    parser.add_argument("--out", type=str, default="gpu-preflight.json")
    args = parser.parse_args()
    report = main(args.device, args.seconds)
    print(json.dumps(report, indent=1))
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print(f"\nSaved to {args.out}")
    for g in report["all_gpus_nvml"]:
        print(f"NVML {g['nvml_index']}: {g['name']} | {g['compute_mode']} | processes: {g['running_processes']} | {g['uuid']}")
    for g in report["gpus"]:
        ok = g.get("energy_counter") == "ok" and g.get("responds_to_load") and g.get("this_process_on_measured_gpu") is not False
        print(f"{g['torch_device']} -> NVML {g['nvml_index']} ({g['name']}, {g['virtualization']}): "
              f"energy {'OK' if ok else 'NOT USABLE'} | idle {g.get('idle_w')} W, load {g.get('load_w')} W | {g['compute_mode']}")
