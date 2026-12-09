# DAC26 单 DAG GPU 调度实验

[English](README.md) | [中文说明](README_zh.md)

[Paper (arXiv)](https://arxiv.org/abs/2602.20826)

本仓库是以下 **DAC '26 会议论文**的配套代码：
**Exploiting Dependency and Parallelism: Real-Time Scheduling and Analysis for GPU Tasks**。

本仓库提供单 DAG GPU 调度算法、合成实验和 Gaussian、Laplace、Stencil 三个 case study。Case study 数据包含在仓库中，合成实验的完整数据通过 GitHub Releases 单独提供。

所有测试集（包括第一组实验的合成数据和三个 case study 的 DAG）均使用 [dag-gen-rnd](https://github.com/automaticdai/dag-gen-rnd) 生成。

## 环境准备

建议使用 Python 3.10。克隆仓库并安装依赖：

```bash
git clone https://github.com/Aaron-zyh/gpu-dag-scheduling.git
cd gpu-dag-scheduling
python -m pip install -r requirements.txt
```

三个图的调度分析和调度方案生成不需要 GPU。实际测量 case study 耗时需要对应的 NVIDIA GPU、CUDA Toolkit（含 `nvcc`）和主机 C++ 编译器。Windows 需要配置 MSVC 编译环境；Jetson 使用相应的 JetPack/CUDA 环境。

## 各脚本的用途

| 脚本 | 用途 | 是否需要 GPU |
| --- | --- | --- |
| `reproduce.py` | 运行三个合成实验并生成 M、P、V 三个结果图 | 否 |
| `benchmark_case_study.py` | 为三个真实基准生成方案，执行 Proposed/Greedy 各 100 次并统计耗时 | 实测需要；仅生成方案不需要 |
| `export_schedule.py` | 单独导出一个 DAG 的 Proposed 调度方案，方便查看和调试 | 否 |
| `code/scheduler/proposed_scheduler.cu` | 在 GPU 上执行 Proposed 调度方案 | 是 |
| `code/scheduler/greedy_scheduler.cu` | 在 GPU 上执行 Greedy 对照方法 | 是 |
| `code/scheduler/device_info.cu` | 检查实际 GPU 的名称、SM 数量和计算能力 | 是 |

## 第一组实验：复现三个结果图

### 下载实验数据

第一组实验的完整合成数据打包为 `synthetic-data.zip`，通过本仓库的 [GitHub Releases](https://github.com/Aaron-zyh/gpu-dag-scheduling/releases) 页面提供。请同时下载 ZIP 和校验文件 `synthetic-data.zip.sha256`，放在项目根目录。

在项目根目录校验并解压：

```bash
python -c "import hashlib,pathlib; p=pathlib.Path('synthetic-data.zip'); expected=pathlib.Path('synthetic-data.zip.sha256').read_text().split()[0]; assert hashlib.sha256(p.read_bytes()).hexdigest()==expected, 'Checksum mismatch'; print('Checksum OK')"
python -m zipfile -e synthetic-data.zip .
```

压缩包内已包含 `data/` 路径，请解压到仓库根目录。

### 运行实验

第一组实验分别生成论文中的 Figure 4、Figure 5、Figure 6，对应关系如下：

| 论文图号 | 实验 | 输出文件 |
| --- | --- | --- |
| Figure 4 | M 扫描 | `Figures/Figure_m.pdf` |
| Figure 5 | P 扫描 | `Figures/Figure_P.pdf` |
| Figure 6 | V 扫描 | `Figures/Figure_V.pdf` |

在 `gpu-dag-scheduling` 目录执行：

```bash
# 运行三个实验，每个配置使用 1,000 个 DAG
python reproduce.py analyze --sweep all --count 1000

# 根据新生成的结果绘制三个图
python reproduce.py plot
```

也可以只运行一个实验：

```bash
python reproduce.py analyze --sweep m --count 1000
python reproduce.py analyze --sweep p --count 1000
python reproduce.py analyze --sweep v --count 1000
```

| 实验 | 数据目录 | 参数配置 |
| --- | --- | --- |
| M 扫描 | `data/data-generic` | M = 4、8、16、32、64、128、256 |
| P 扫描 | `data/data-p4` 至 `data/data-p9` | P = 4 至 9，固定 M=32 |
| V 扫描 | `data/data-V10` 至 `data/data-V70` | V = 10 至 70，步长 10，固定 M=32 |

每个数据目录包含 1,000 个 DAG，提供 GML、gpickle 两种格式。脚本读取 gpickle 文件，实验结果写入 `results/`。

可以先用 `--count 10` 检查分析流程，但这类小规模结果不能直接用于默认的 1,000 个 DAG 绘图流程。较大 DAG 的路径枚举可能耗时较长。

这里的结果是调度模型中的分析值，并非实际 GPU 测得的毫秒值。

## 第二组实验：三个 case study

第二组实验对应论文中的 Table 1、Table 2：

| 论文表号 | 目标平均节点工作量 | 每个平台的输出文件 |
| --- | --- | --- |
| Table 1 | 4 | `table_avg4.md` |
| Table 2 | 20 | `table_avg20.md` |

两张表均比较 Proposed 和 Greedy 在 Gaussian、Laplace、Stencil 三个基准上的执行耗时，包含 M=8、M=30 两个平台的最大值、平均值和标准差，单位为毫秒。需要分别在对应平台运行，获得各自的表格行；每次输出的表格文件只包含当前平台的结果。

Case study 使用以下三个基准，与论文表格中的输入一致。每个目录包含 DAG 数据文件和结构示意图：

| 基准 | 尺寸 | 目录 |
| --- | --- | --- |
| Gaussian elimination | GM4 | `data/data_gaussian` |
| Laplace | LM4 | `data/data_laplace` |
| Stencil | 4×4 | `data/data_stencil` |

### 实际 GPU 测量

Case study 的执行耗时需要在对应硬件平台上测量：M=30 对应 RTX 3060，M=8 对应 Jetson Orin Nano。即使使用相同型号的 GPU，CUDA/驱动版本、频率和功耗设置、温度及后台负载等因素也可能导致测量值与论文有所差异，不保证实测数值与论文完全一致。

在 RTX 3060 上执行：

```bash
python benchmark_case_study.py --platform rtx3060
```

在 Jetson Orin Nano 上执行：

```bash
python benchmark_case_study.py --platform orin-nano
```

| 平台参数 | 对应硬件 | M | CUDA 架构 |
| --- | --- | --- | --- |
| `rtx3060` | NVIDIA RTX 3060 | 30 | `sm_86` |
| `orin-nano` | Jetson Orin Nano | 8 | `sm_87` |

默认使用上述三个基准，分别测试目标平均节点工作量 4、20。每个基准、每种工作量、每种方法分别执行 100 次，因此每个平台共测量 1,200 次。工作量按节点取整后，实际平均值可能与目标略有差异，脚本会记录实际值。

脚本会核验实际设备。

### 只生成调度方案

没有目标设备时，可以先运行：

```bash
python benchmark_case_study.py --platform rtx3060 --prepare-only
```

这会生成三个基准在两种工作量下的 6 份调度方案，不编译 CUDA，也不产生 GPU 实测耗时。也可以改用 `--platform orin-nano`，生成 M=8 的方案。

### 输出和统计口径

每次运行默认创建新的 `results/case_study_.../` 目录；也可通过 `--output` 指定尚不存在的输出目录。输出包括：

- 调度 JSON、输入哈希、工作量和设备信息。
- 各次执行的日志和独立 `result.json`。
- `raw.csv`：逐次测量值。
- `summary.csv`、`summary.json`：最大值、算术平均值、总体标准差（`ddof=0`），单位为毫秒。
- `table_avg4.md`、`table_avg20.md`：两组工作量的统计表格。

每次测量启动独立的执行器进程，不额外预热，两种方法交替执行顺序。计时沿用 CUDA 执行器的主机 `chrono`，覆盖 CUDA Graph 启动和流同步；不包含编译、JSON 解析、图构建及调度方案生成。执行器输出微秒，脚本转换为毫秒。

CUDA kernel 按基准 DAG 的结构模拟节点工作量，不直接执行 Gaussian、Laplace 或 Stencil 的数值求解。

### Kernel 启动配置

两个 scheduler 均采用一维配置，**block dim = (256, 1, 1)**，即每个 block 包含 256 个线程。Grid dim 根据分配的并行度计算：

```text
gridDim.x = p * maxThreadsPerSM / 256
gridDim.y = gridDim.z = 1
```

- **Proposed：** `p` 由调度方案中节点或分段的并行度指定，并限制为不超过设备 SM 数。
- **Greedy：** `p = max(1, min(节点工作量, 设备 SM 数))`。

`maxThreadsPerSM` 从实际 GPU 的 `cudaDeviceProp.maxThreadsPerMultiProcessor` 读取，除法使用整数运算。调度方案不直接存储 grid 大小，而是通过并行度决定其计算结果。Grid 大小不表示将 block 绑定到指定 SM。

### 共享计算负载：`workload.cuh`

`code/scheduler/workload.cuh` 定义共享 CUDA kernel `workKernel`，由 Proposed 和 Greedy 通过 `#include "workload.cuh"` 引用，无需单独编译。

三个 case study 使用相同的计算 kernel，区别在于 DAG 结构、节点工作量及调度方案。kernel 将传入的节点或分段工作量转换为 `(int)workload × 1,000,000` 个循环工作单位，按实际启动的线程总数进行整数均分。每个线程反复计算：

```cpp
x = sinf(x) * cosf(x) + sqrtf(x + 1.0f);
```

计算结果写回 GPU 输出缓冲区。该 kernel 用于模拟计算负载，`workload` 不表示毫秒；实际执行时间由 GPU 和运行配置决定。线程数量与依赖关系由各 scheduler 设置，共享 kernel 本身不决定调度策略。

修改此文件会同步改变 Proposed 和 Greedy 的计算负载。对比两种方法时应使用同一版本，并在修改后重新编译两个执行器。

Proposed 使用生成的节点并行度、分段及额外依赖方案。Greedy 为每个原始节点分配最大有效并行度，受节点工作量和设备 SM 数量限制，保留原始 DAG 依赖，不给原本独立的节点添加串行约束。

## 单独查看 Proposed 调度方案

```bash
python export_schedule.py --dataset data_gaussian --task 0 --sm 30
```

输出为 `schedule.json`，同时打印调度模型的分析值。RTX 3060 使用 `--sm 30`，Orin Nano 使用 `--sm 8`；默认 M=32。

## 致谢

感谢 [Ruizhe Gou](https://github.com/liuxiang-sudo) 和 [Songyang He](https://github.com/Sealed-Vessel) 对本项目的贡献。

## 许可证

本项目采用 [MIT 许可证](LICENSE)。
`code/task.py` 和 `code/graph.py` 中现有工具代码的许可证声明保留在 [LICENSES/MIT-Xiaotian-Dai.txt](LICENSES/MIT-Xiaotian-Dai.txt)。

## 论文引用

如果在研究或论文中使用本代码，请引用以下文章：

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
