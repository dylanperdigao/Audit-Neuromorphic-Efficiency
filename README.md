# Audit-Neuromorphic-Efficiency

Code and data of the article *Auditing Neuromorphic Efficiency: A Benchmark and Analysis of Spiking Neural Networks on
Event-Based Hardware*.

The same spiking CNNs are compared on a neuromorphic chip (SynSense Speck2f), a GPU (NVIDIA RTX A6000) and a CPU
(Raspberry Pi 4), on four event datasets (N-MNIST, Poker-DVS, DVSGesture, N-Caltech101), for accuracy and energy per
sample. The hyperparameters come from a search of 1000 finished trials with median pruning.

Run every command from the repository root. `--data-path` defaults to `../data/`, next to the repository.

## How to reproduce the results

| Level | What it reproduces | Needs | Start at |
|---|---|---|---|
| Analysis | Every plot and table of the article, from the measurements in this repository | Python only, a few minutes | [Analysis](#7-analysis) |
| Measurements | Accuracy and energy of the selected models in `src/models/` | Datasets, Speck2f devkit, RTX A6000, Raspberry Pi 4 | [Speck2f](#4-speck2f), [GPU](#5-gpu), [CPU](#6-cpu-baseline) |
| Full pipeline | The search and the selection of the models | Datasets, GPU servers, about 1300 GPU-hours | [Splits](#1-splits) |

Quick start, from the measurements to the plots and tables:
```sh
pip install numpy pandas scipy statsmodels matplotlib seaborn jupyter
python src/summarize-results.py
cd src/analysis
jupyter nbconvert --to notebook --execute --inplace results.ipynb
```

Energy and time depend on the machine and on its load, so a new measurement will not match the stored numbers exactly.

## Contents

All paths are inside `src/`.

| Path | Contents |
|---|---|
| `splits/` | Train, validation and test split of each dataset. |
| `models/` | The selected model of each study and `selection.csv`. |
| `modules/` | Network, data loading and progress bars. |
| `results/optuna/` | One Optuna database per study. |
| `results/speck/` | Speck2f runs: summaries, spikes per layer and barrier checks. |
| `results/collected/` | GPU and Raspberry Pi runs, as copied from each machine. |
| `results/summary/` | Tables written by `summarize-results.py`, read by the notebook. |
| `analysis/` | `results.ipynb`, with the plots and LaTeX tables it writes. |

Per-sample predictions, training checkpoints and the exported test events are not included because of their size. The
evaluation scripts write the predictions again, step 2 writes the checkpoints, and `export-test-events.py` writes the
test events.

The panels of the article's figures are these files of `analysis/plots/`, with the suffix `-protocolA.pdf`:

| Figure | Panel a | Panel b |
|---|---|---|
| 2 | `tradeoff-per-model` | `accuracy-per-dataset` |
| 3 | `energy-per-dataset` | `power-per-dataset` |
| 4 | `speck-time-breakdown` | `spikes-per-layer` |
| 5 | `ablation-accuracy` | `ablation-energy` |

Figure 1 is a diagram of the pipeline and of the model.

## Software

`requirements.txt` lists the packages of the whole project. Each machine used its own environment, recorded below. The
versions of each study are also stored in the `environment` attribute of its Optuna database.

| Machine | Used for | Python | Main packages |
|---|---|---|---|
| GPU server | Search, GPU measurements | 3.10.12 | torch 2.1.0 (CUDA 12.1), sinabs 3.0.4, sinabs-exodus 2.0.0, optuna 4.5.0, tonic 1.6.0, numpy 1.26.4 |
| Second GPU server (`server2` in its Optuna database) | One search (N-MNIST, E=100, THR+LR) | | torch 2.6.0 (CUDA 12.4) |
| Mac with Speck2f devkit | Speck2f measurements | 3.10.17 | samna 0.48.3, sinabs 3.1.2, torch 2.5.1, tonic 1.6.0, numpy 1.23.5 |
| Any | Analysis | 3.11.12 | pandas 2.2.3, numpy 1.26.4, scipy 1.15.2, statsmodels 0.14.4, matplotlib 3.10.1, seaborn 0.13.2 |

The GPU server has an Intel Xeon Silver 4310 processor, 252 GB of memory, three NVIDIA RTX A6000 boards and one NVIDIA
L40S. The second server has the same GPU models.

`sinabs-exodus` is only needed for training, and it needs a CUDA GPU. Install it separately from `requirements.txt`.

## Pipeline at a glance

| Step | Script | Where | Output |
|---|---|---|---|
| 1. Splits | `make-splits.py` | Any machine with the datasets | `splits/<DATASET>.json` |
| 2. Hyperparameter search | `train.py` via `run-queue.sh` or `run-workers.sh` | GPU servers | `results/optuna/<study>.db`, `checkpoints/` |
| 3. Model selection | `select-models.py` | Server with the databases and checkpoints | `models/` |
| 4. Speck2f | `export-test-events.py`, `test-speck.py` via `run-speck.sh` | Mac with the Speck2f devkit | `results/speck/` |
| 5. GPU | `test-gpu.py` via `run-gpu-eval.sh` | GPU server, exclusive GPU | `results/<out>/` |
| 6. CPU | `test-rpi.py` | Raspberry Pi 4 | `results/rpi4/` |
| 7. Analysis | `summarize-results.py`, `analysis/results.ipynb` | Any machine | `results/summary/`, `analysis/plots/`, `analysis/tables/` |

## 1. Splits

The datasets are read with [Tonic](https://github.com/neuromorphs/tonic), which downloads them to `--data-path` on first
use. Samples are identified by their relative file path in a sorted list, so the splits do not depend on the file system
order. Each JSON stores a fingerprint of the dataset files that every script checks before use.

| Dataset | Test set | Validation | Train / val / test |
|---|---|---|---|
| N-MNIST | Official | Stratified 10% of the training set | 54001 / 5999 / 10000 |
| Poker-DVS | Official | 3 samples per class | 36 / 12 / 20 |
| DVSGesture | Official | 3 held-out subjects | 934 / 143 / 264 |
| N-Caltech101 | None official | Stratified 80/10/10 per class | 6967 / 871 / 871 |

Preprocessing: N-Caltech101 centre crop 180x180 of the 240x180 sensor, then 32x32; DVSGesture 128 to 32; N-MNIST (34x34)
and Poker-DVS (35x35) at native resolution.
```sh
python src/make-splits.py --data-path /path/to/data/ --check   # must print "files OK | splits identical" for the 4 datasets
```

## 2. Hyperparameter search

TPE over the thresholds of the 5 layers; THR+LR also searches the learning rate. The search uses fixed seeds, the full
validation set, cached frames (int16, `../data/frames-cache-train/`) and one checkpoint per complete trial. Each study
(dataset x E=10/100 x THR/THR+LR) is one SQLite file. The budget is 1000 finished trials per study with a MedianPruner
(5 startup trials, 2 warm-up epochs), in total 244 806 trained epochs and about 1300 GPU-hours.

```sh
bash src/run-queue.sh <GPU>          # one tmux session per GPU, studies longest first
ONLY="NMNIST-E100-THR" bash src/run-queue.sh <GPU>
python src/watch-training.py         # progress of every study and running trial, from the databases
python src/select-models.py --status
```
- A study runs in one process unless parallel workers are asked for. `train.py` skips a study that another process is
  running and exits at once for a finished one, so the same `run-queue.sh` command on several GPUs splits the queue. A
  file `<results-dir>/<study>.remote` marks a study that runs on another server. When a study is resumed, the TPE sampler
  gets the seed `seed + existing trials`; interrupted trials do not count towards the budget.
- **Frozen trials.** With thresholds up to 10, many sampled networks emit no spike: their gradients are exactly zero and
  the weights never change. `train.py` stops training a trial as soon as a full epoch leaves every weight unchanged and
  reports the same validation accuracy for the remaining epochs, which is what a full run would give (attribute
  `frozen_after_epoch`).
- **Parallel workers** (`train.py --worker K`, launched by `run-workers.sh`): several processes run trials of one study
  at once, each with its own TPE seed and the TPE "constant liar". Each trial keeps its seed, but the order of the trials
  depends on timing, and a study can end up to `workers - 1` trials above its budget. Used only for the two N-MNIST E=100
  studies (3 workers per RTX A6000, 2 per L40S). A study is one SQLite file, so its workers must share a server.
  ```sh
  bash src/run-workers.sh 0 NMNIST 100 THR 0 3     # workers 0-2 on GPU 0, one tmux window each
  ```
- With deterministic algorithms each server reproduces its own trials exactly, but the two servers give slightly
  different accuracies for the same trial.
- `NO_PROGRESS=1` turns the progress bars off.

## 3. Model selection

One rule for every study: best validation accuracy among the complete trials (ties: the oldest trial). Exports
`<DATASET>-E<epochs>-<THR|THRLR>.pth` and `selection.csv` (budget, trials per state, selected trial, hyperparameters, GPU,
hash of the source checkpoint). This step needs the checkpoints written by step 2.
```sh
python src/select-models.py
```

## 4. Speck2f

Runs on a Mac with the devkit, in an environment with the versions of the Speck2f row above. `test-speck.py` uses the
same test split as the GPU, times every phase per sample, stores per-sample predictions for every run, measures idle and
"active idle" power on the chip rails (io, ram, logic), counts spikes per layer on the chip in a separate pass without
energy measurement and writes one summary per model (`SPECK-<model>.csv`).

Inference protocol (version 2). The sinabs on-chip forward ends a sample after 0.1 s without output spikes and never
resets the neuron states, so when the input arrives faster than the chip processes it, the rest of a sample spills into
the next ones. Version 2:
- resets the membrane potential of every neuron in use before each sample;
- ends a sample with a barrier: a neuron read is sent to each core in layer order after the input, and the sample ends
  when the last core replies;
- records the spikes left in the output buffer before a sample (`stale_events`) and output timestamps later than the
  sample (`late_outputs`); both must be 0;
- shuffles the test order in each run (seed + run), so a residual leak shows as errors.

`--sync-check` verifies the barrier on the chip before each model and fails if any spike arrives after the barrier or
leaks between samples (`SPECK-<model>-synccheck.csv`).

`run-speck.sh` evaluates every model, 5 runs per model (`RUNS`, `NMNIST_RUNS`; an N-MNIST run is 10 000 samples, about
3.7 h). It skips models already evaluated with that many runs and only adds the missing runs to the same summary, so it
can be interrupted and relaunched with the same command.
```sh
python src/export-test-events.py --data-path /path/to/data/            # once, on a machine with the datasets
python -c "import samna; print(samna.device.get_all_devices())"
caffeinate -is bash src/run-speck.sh                                    # -> results/speck
DATASETS="POKERDVS DVSGesture" bash src/run-speck.sh                    # only these datasets
```
If the devkit stops answering (`Apply configuration timeout`), unplug and replug the USB cable. Quick test of one model:
```sh
python src/test-speck.py --dataset POKERDVS --model POKERDVS-E10-THR --runs 1 --events-dir src/test-events --out-dir /tmp/speck-smoke
```

## 5. GPU

`test-gpu.py` frames the test split once (cached), keeps it in device memory, warms up, and measures energy with the NVML
energy counter over windows of at least 30 s, with idle power measured before and after each run. Each model runs with
batch 1 and with its training batch (64 for DVSGesture and N-Caltech101, 1024 for N-MNIST; Poker-DVS trains with batch
1). A sample with no output spike counts as an error, as on the Speck.

`run-gpu-eval.sh` measures only in a clean state: it waits until the GPU is in exclusive-process mode, at the requested
power limit and idle, runs `gpu-preflight.py` once and then the datasets given. The article's GPU results come from
the GPU server, RTX A6000 at its stock power limit (300 W), 10 runs:
```sh
sudo nvidia-smi -i 0 -c 3; sudo nvidia-smi -i 3 -c 3                      # exclusive-process mode (300 W is the default limit)
bash src/run-gpu-eval.sh 0 300.00 src/results/server-300W 10 POKERDVS NMNIST
bash src/run-gpu-eval.sh 3 300.00 src/results/server-300W 10 DVSGesture NCALTECH101
sudo nvidia-smi -i 0 -c 0; sudo nvidia-smi -i 3 -c 0                      # afterwards
```
GPU numbers are the `nvidia-smi` ones (PCI order). To add new GPU results, copy them into
`results/collected/server/`.

## 6. CPU baseline

`test-rpi.py` runs the inference protocol of `test-gpu.py` on the CPU of a Raspberry Pi 4: batch 1, 4 threads, 10 runs,
N-MNIST on a reproducible subset of 1000 test samples. Energy comes from
[PowerJoular](https://github.com/joular/powerjoular), which on the Raspberry Pi estimates the ARM CPU power from CPU
utilisation with a regression model, so these numbers are estimates. Background CPU load changes the estimate.
```sh
python src/test-rpi.py --only-cache                                      # on a machine with the datasets
rsync -av <server>:<path>/data/frames-cache/ ~/Documents/data/frames-cache/  # on the Pi
sudo apt install ./powerjoular_1.1.1_arm64.deb                               # from the PowerJoular 1.1.1 release
python src/test-rpi.py --models-dir src/models --out-dir src/results/rpi4 --runs 10
```

## 7. Analysis

`summarize-results.py` reads the Speck results (`results/speck/`), the GPU and Raspberry Pi results copied from each
machine into `results/collected/` (the copy commands are at the top of the script) and the selected models. It
writes `results/summary/`: `runs.csv` (one row per run), `measurements.csv` (mean and sd per setup), `models.csv` and
`speck_layers.csv`.

`analysis/results.ipynb` produces the accuracy per model with Wilson intervals and per dataset; the energy and power per
sample; the energy ratios to the Speck; the energy-accuracy trade-off; the ablation of epochs and learning rate with
Newcombe intervals; the Speck time breakdown; the spikes per layer on the GPU and on the chip; the activation sparsity on the GPU; the paired Wilcoxon tests across models; and the inference-dynamics table.
```sh
python src/summarize-results.py
cd src/analysis
jupyter nbconvert --to notebook --execute --inplace results.ipynb
```
