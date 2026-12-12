# gpu-dag-scheduling

[English](README.md) | [中文说明](README_zh.md) | [Paper (arXiv)](https://arxiv.org/abs/2602.20826)

A real-time scheduling and analysis framework for DAG-structured GPU tasks,
accompanying our DAC '26 paper **Exploiting Dependency and Parallelism:
Real-Time Scheduling and Analysis for GPU Tasks**. An Ascend NPU backend
is also provided.

The framework schedules kernels by adjusting their launch parameters and
adding inter-kernel dependencies, and supports worst-case makespan analysis.
Scheduling is implemented entirely through standard CUDA APIs, without
modifications to the GPU hardware or driver.

All datasets were generated using [dag-gen-rnd](https://github.com/automaticdai/dag-gen-rnd).

If you find this code helpful, please consider giving this repository a star!

## Setup

Use Python 3.10:

```bash
git clone https://github.com/Aaron-zyh/gpu-dag-scheduling.git
cd gpu-dag-scheduling
python -m pip install -r requirements.txt
```

GPU measurements require CUDA Toolkit (`nvcc`) and a host C++ compiler.
NPU measurements require Linux, CANN, Ascend C, and CMake.
Analysis and schedule generation run without an accelerator.

## Synthetic experiments: Figures 4–6

Download `synthetic-data.zip` from [Releases](https://github.com/Aaron-zyh/gpu-dag-scheduling/releases/tag/data-v1)
and extract it into the repository root. A SHA-256 checksum is provided
alongside the archive.

```bash
python -m zipfile -e synthetic-data.zip .
python reproduce.py analyze --sweep all --count 1000
python reproduce.py plot
```

| Figure | Sweep | Dataset | Output |
| --- | --- | --- | --- |
| Figure 4 | M = 4, 8, 16, 32, 64, 128, 256 | `data-generic` | `Figures/Figure_m.pdf` |
| Figure 5 | P = 4–9, M = 32 | `data-p4` through `data-p9` | `Figures/Figure_P.pdf` |
| Figure 6 | V = 10–70, step 10, M = 32 | `data-V10` through `data-V70` | `Figures/Figure_V.pdf` |

Each dataset contains 1,000 DAGs. Use `--sweep m`, `p`, or `v` to run one
experiment. Analysis results are saved to `results/`.

## GPU case studies: Tables 1–2

The paper's case-study inputs are included:

| Benchmark | Size | Directory |
| --- | --- | --- |
| Gaussian elimination | GM4 | `data/data_gaussian` |
| Laplace | LM4 | `data/data_laplace` |
| Stencil | 4×4 | `data/data_stencil` |

Run on the corresponding hardware:

```bash
# RTX 3060: M = 30
python benchmark_case_study.py --platform rtx3060

# Jetson Orin Nano: M = 8
python benchmark_case_study.py --platform orin-nano
```

Proposed and Greedy each run 100 times per benchmark and target mean workload:
**4 for Table 1**, **20 for Table 2**. Results include maximum, mean, and
population standard deviation in milliseconds. Software, clocks, power,
temperature, and background load can affect timing; exact agreement with
the paper is not guaranteed.

Both methods share `code/scheduler/workload.cuh`, simulating computation
with `sinf(x) * cosf(x) + sqrtf(x + 1.0f)`. **Block dim = (256, 1, 1)**:

```text
gridDim = (p * maxThreadsPerSM / 256, 1, 1)
```

Proposed takes `p` from its node/segment allocation, capped at the SM count.
Greedy uses `max(1, min(node workload, SM count))`.
`maxThreadsPerSM` is read from the device; grid size does not bind blocks
to specific SMs.

Host `chrono` times CUDA graph launch through stream synchronization.
Each repetition starts a fresh executor without warmup; compilation,
JSON parsing, and graph construction are excluded.

## Ascend NPU case studies

The NPU implementation has been tested on **Ascend310P3**, with an
**eight-AI-Core budget**, using the same three case-study inputs.

Load the installed CANN environment and build:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cmake -S code/ascend -B build/ascend \
  -DSOC_VERSION=Ascend310P3 \
  -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH"
cmake --build build/ascend --parallel

python benchmark_case_study.py --platform ascend310p
```

CANN must provide the `aclmdlRI*` runtime-model APIs. The default executor
is `build/ascend/dag_bench`; use `--npu-binary PATH` to select another build.

The Ascend planner uses group-local allocation, filling, and segmentation
to generate NPU `.plan` files. Vector Sin/Cos/Sqrt kernels perform
`workload × updates` lane updates, with 1,000,000 updates per work unit.

Each method uses 3 warmup runs and 100 measured runs. Host `steady_clock`
times runtime-model replay through stream synchronization, excluding
model construction, input preparation, and output verification. Outputs
are checked after every replay. NPU results are separate from the paper's
GPU Tables 1–2.

## Scripts and outputs

| Path | Purpose |
| --- | --- |
| `reproduce.py` | Synthetic analysis and plotting |
| `benchmark_case_study.py` | GPU/NPU case-study measurements |
| `export_schedule.py` | Export one GPU Proposed schedule |
| `code/scheduler/` | CUDA executors and shared workload |
| `code/ascend/` | NPU planner, kernels, and replay executor |

Add `--prepare-only` to a case-study command to generate schedules only.
To inspect one GPU schedule:

```bash
python export_schedule.py --dataset data_gaussian --task 0 --sm 30
```

Case-study outputs go to `results/case_study_<platform>_.../`: plans,
metadata, logs, `raw.csv`, `summary.csv`/`summary.json`,
and `table_avg4.md`/`table_avg20.md`.

## Acknowledgments

Thanks to [Ruizhe Gou](https://github.com/liuxiang-sudo), [Songyang He](https://github.com/Sealed-Vessel), and [Langxi Yuan](https://github.com/yuanlx27) for their contributions to this project.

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
