# DAC26: GPU Task Scheduling

[English](README.md) | [中文说明](README_zh.md)

[Paper (arXiv)](https://arxiv.org/abs/2602.20826)

This repository contains the code for the DAC '26 conference paper
**Exploiting Dependency and Parallelism: Real-Time Scheduling and Analysis for GPU Tasks**.

Single-DAG GPU scheduling experiments accompanying the paper: three synthetic
parameter sweeps and case studies on Gaussian elimination, Laplace, and Stencil.

All test datasets, including the synthetic experiments and case-study DAGs,
were generated using [dag-gen-rnd](https://github.com/automaticdai/dag-gen-rnd).

## Setup

Use Python 3.10 and install dependencies:

```sh
git clone https://github.com/Aaron-zyh/gpu-dag-scheduling.git
cd gpu-dag-scheduling
python -m pip install -r requirements.txt
```

GPU case studies additionally require the corresponding NVIDIA GPU, CUDA
Toolkit (including nvcc), and a host C++ compiler. Use an MSVC developer shell
on Windows or the JetPack/CUDA toolchain on Jetson. Synthetic analysis and
schedule generation do not require a GPU. All commands below run from this
directory.

## Main scripts

| File | Purpose |
| --- | --- |
| `reproduce.py` | Synthetic sweeps and the three result figures |
| `benchmark_case_study.py` | Schedule generation and 100-run GPU measurements |
| `export_schedule.py` | Export one Proposed schedule for inspection |
| `code/scheduler/proposed_scheduler.cu` | Execute the Proposed schedule |
| `code/scheduler/greedy_scheduler.cu` | Execute the Greedy baseline |
| `code/scheduler/workload.cuh` | Shared synthetic workload kernel |
| `code/scheduler/device_info.cu` | Inspect the actual GPU |

## Synthetic experiments: reproduce the three figures

### Download the dataset

The three case-study inputs are included in the repository. The full
synthetic dataset is distributed separately as `synthetic-data.zip` in
[GitHub Releases](https://github.com/Aaron-zyh/gpu-dag-scheduling/releases). Download the ZIP and its
`synthetic-data.zip.sha256` checksum from the repository's Releases page.

From the project root, verify the checksum and extract the dataset:

```sh
python -c "import hashlib,pathlib; p=pathlib.Path('synthetic-data.zip'); expected=pathlib.Path('synthetic-data.zip.sha256').read_text().split()[0]; assert hashlib.sha256(p.read_bytes()).hexdigest()==expected, 'Checksum mismatch'; print('Checksum OK')"
python -m zipfile -e synthetic-data.zip .
```

The archive contains `data/` paths, so extract it into the project root,
not into `data/`. It adds the synthetic inputs alongside the included
case-study directories.

### Run the experiments

The first experiment group reproduces Figures 4, 5, and 6 in the paper:

| Paper figure | Experiment | Output |
| --- | --- | --- |
| Figure 4 | M sweep | `Figures/Figure_m.pdf` |
| Figure 5 | P sweep | `Figures/Figure_P.pdf` |
| Figure 6 | V sweep | `Figures/Figure_V.pdf` |

```sh
python reproduce.py analyze --sweep all --count 1000
python reproduce.py plot
```

Select one experiment with `--sweep m`, `--sweep p`, or `--sweep v`.

| Sweep | Input directories | Configuration |
| --- | --- | --- |
| M | `data/data-generic` | M = 4, 8, 16, 32, 64, 128, 256 |
| P | `data/data-p4` through `data/data-p9` | P = 4 through 9, M = 32 |
| V | `data/data-V10` through `data/data-V70` | V = 10 through 70, step 10, M = 32 |

Each dataset contains 1,000 DAGs in GML/gpickle format. Analysis reads the
gpickle inputs and writes results to `results/`.

Use `--count 10` for a small analysis run; its outputs cannot be used directly
by the default 1,000-DAG plotting scripts. Large DAGs can take significant
time. These are model analysis values, not measured GPU execution times.

## GPU case studies

The second experiment group corresponds to Tables 1 and 2 in the paper:

| Paper table | Target average node workload | Output per platform |
| --- | --- | --- |
| Table 1 | 4 | `table_avg4.md` |
| Table 2 | 20 | `table_avg20.md` |

Each table compares Proposed and Greedy for Gaussian, Laplace, and Stencil
on both platforms (M=8 and M=30), reporting maximum, mean, and standard
deviation of execution time in milliseconds. Run on each corresponding
platform to obtain its rows; each output file contains that platform's results.

The following benchmarks are the inputs used in the paper's case-study tables.
Each directory contains DAG data files and a structural illustration.

| Benchmark | Size | Directory |
| --- | --- | --- |
| Gaussian elimination | GM4 | `data/data_gaussian` |
| Laplace | LM4 | `data/data_laplace` |
| Stencil | 4x4 | `data/data_stencil` |

Run on the corresponding platform:

```sh
# NVIDIA RTX 3060
python benchmark_case_study.py --platform rtx3060

# Jetson Orin Nano
python benchmark_case_study.py --platform orin-nano
```

Add `--prepare-only` to generate schedules without GPU measurement.

Case-study execution times must be measured on the corresponding hardware:
RTX 3060 for M=30 and Jetson Orin Nano for M=8. Even on the same GPU model,
results may differ from the paper because of CUDA/driver versions, clock and
power settings, temperature, and background activity. Measurements are not
guaranteed to match the published values exactly.

The driver runs Proposed and Greedy 100 times each for every benchmark and
both target mean workloads (4 and 20), totaling 1,200 measured executions per
platform. The script checks GPU name, SM count, and architecture.

Each repetition starts a fresh executor process without warmup. Methods
alternate order. Timing uses the executor's host chrono interval around CUDA
graph launch and stream synchronization; compilation, parsing, and graph
construction are excluded. Timings are converted from microseconds to
milliseconds. Kernels simulate node work on the DAG topology rather than
numerically solving the named benchmark.

### Kernel launch configuration

Both schedulers use one-dimensional launches with **block dim = (256, 1, 1)**.
Grid dim is computed from the allocated parallelism rather than stored
as a fixed launch size in the schedule:

```text
gridDim.x = p * maxThreadsPerSM / 256
gridDim.y = gridDim.z = 1
```

- **Proposed:** `p` is the node or segment parallelism specified by the
  generated schedule, capped at the device SM count.
- **Greedy:** `p = max(1, min(node workload, device SM count))`.

`maxThreadsPerSM` is read from the actual GPU using
`cudaDeviceProp.maxThreadsPerMultiProcessor`; the division uses integer
arithmetic. Grid size controls the launched block count; it does
not pin those blocks to particular SMs.

### Shared workload: `workload.cuh`

`code/scheduler/workload.cuh` defines the CUDA kernel `workKernel`. Proposed
and Greedy include it with `#include "workload.cuh"`; it requires no separate
compilation.

All three case studies use the same kernel, with different DAG structures,
node workloads, and schedules. The kernel converts each node or segment's
workload into `(int)workload * 1,000,000` loop work units, distributed by
integer division across the launched threads. Each thread repeatedly computes:

```cpp
x = sinf(x) * cosf(x) + sqrtf(x + 1.0f);
```

Results are written to a GPU output buffer. The workload parameter is not a
duration in milliseconds; execution time depends on the GPU and launch
configuration. Each scheduler sets thread counts and dependencies; the
shared kernel does not choose the scheduling policy.

Changes to this file affect both methods. Use the same workload version for
comparisons and recompile both executors after changes.

### Outputs and measurement protocol

Outputs go to a new directory under `results/`: schedules, input hashes and
metadata, per-run logs and result JSON, raw.csv, summary.csv/summary.json,
and table_avg4.md/table_avg20.md. Statistics are arithmetic mean, maximum,
and population standard deviation. Integer workload rounding means actual
means can differ slightly from target means.

Proposed executes its generated node/segment allocation and extra dependency
scheme. Greedy uses maximum useful parallelism per original node, bounded by
node workload and GPU SM count, retains original DAG dependencies, and adds
no sequential constraints between otherwise independent nodes.

## Generate a Proposed schedule

```sh
python export_schedule.py --dataset data_gaussian --task 0 --sm 30
```

Exports `schedule.json` and prints model analysis bounds. Use `--sm 30` for
RTX 3060 or `--sm 8` for Orin Nano; the default is M=32.

## Acknowledgments

Thanks to [Ruizhe Gou](https://github.com/liuxiang-sudo) and [Songyang He](https://github.com/Sealed-Vessel) for their contributions to this project.

## License

This project is licensed under the [MIT License](LICENSE).
Notices for the existing utility code in `code/task.py` and `code/graph.py`
are retained in [LICENSES/MIT-Xiaotian-Dai.txt](LICENSES/MIT-Xiaotian-Dai.txt).

## Citation

If you use this code in your research or publications, please cite:

> Yuanhai Zhang, Songyang He, Ruizhe Gou, Mingyue Cui, Boyang Li, Shuai Zhao, and Kai Huang. 2026. Exploiting Dependency and Parallelism: Real-Time Scheduling and Analysis for GPU Tasks. In Proceedings of the 63rd ACM/IEEE Design Automation Conference (DAC '26). Association for Computing Machinery, New York, NY, USA, Article 453, 1–7. https://doi.org/10.1145/3770743.3804184

```bibtex
@inproceedings{zhang2026dependency,
  author = {Zhang, Yuanhai and He, Songyang and Gou, Ruizhe and Cui, Mingyue and Li, Boyang and Zhao, Shuai and Huang, Kai},
  title = {Exploiting Dependency and Parallelism: Real-Time Scheduling and Analysis for {GPU} Tasks},
  year = {2026},
  booktitle = {Proceedings of the 63rd ACM/IEEE Design Automation Conference},
  series = {DAC '26},
  publisher = {Association for Computing Machinery},
  address = {New York, NY, USA},
  articleno = {453},
  pages = {1--7},
  numpages = {7},
  doi = {10.1145/3770743.3804184},
  url = {https://doi.org/10.1145/3770743.3804184}
}
```
