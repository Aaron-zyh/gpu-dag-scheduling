# gpu-dag-scheduling

[English](README.md) | [中文说明](README_zh.md) | [论文（arXiv）](https://arxiv.org/abs/2602.20826)

面向 DAG 结构 GPU 任务的实时调度与分析框架，是 DAC '26 论文
**Exploiting Dependency and Parallelism: Real-Time Scheduling and Analysis for GPU Tasks**
的配套代码，并提供昇腾 NPU 扩展。

框架通过调整 kernel 启动参数和添加 kernel 间的额外依赖关系实现调度，并支持任务最坏完成时间上界分析。调度机制完全基于标准 CUDA API 实现，无需修改 GPU 硬件或驱动。

所有测试集均使用 [dag-gen-rnd](https://github.com/automaticdai/dag-gen-rnd) 生成。

如果这份代码对你有帮助，欢迎给本仓库点个 Star！

## 环境准备

使用 Python 3.10：

```bash
git clone https://github.com/Aaron-zyh/gpu-dag-scheduling.git
cd gpu-dag-scheduling
python -m pip install -r requirements.txt
```

GPU 实测需要 CUDA Toolkit（含 `nvcc`）和主机 C++ 编译器；NPU 实测需要 Linux、CANN、Ascend C 和 CMake。分析与调度方案生成无需加速设备。

## 第一组实验：Figure 4–6

从 [Releases](https://github.com/Aaron-zyh/gpu-dag-scheduling/releases/tag/data-v1) 下载 `synthetic-data.zip`，解压到仓库根目录。发布附件中同时提供 SHA-256 校验文件。

```bash
python -m zipfile -e synthetic-data.zip .
python reproduce.py analyze --sweep all --count 1000
python reproduce.py plot
```

| 论文图号 | 实验配置 | 数据目录 | 输出 |
| --- | --- | --- | --- |
| Figure 4 | M = 4、8、16、32、64、128、256 | `data-generic` | `Figures/Figure_m.pdf` |
| Figure 5 | P = 4～9，M = 32 | `data-p4` 至 `data-p9` | `Figures/Figure_P.pdf` |
| Figure 6 | V = 10～70，步长 10，M = 32 | `data-V10` 至 `data-V70` | `Figures/Figure_V.pdf` |

每个数据集包含 1,000 个 DAG。使用 `--sweep m`、`p` 或 `v` 可单独运行对应实验。分析结果保存在 `results/`。

## 第二组实验：GPU case study（Table 1–2）

仓库包含论文表格使用的三个基准：

| 基准 | 尺寸 | 目录 |
| --- | --- | --- |
| Gaussian elimination | GM4 | `data/data_gaussian` |
| Laplace | LM4 | `data/data_laplace` |
| Stencil | 4×4 | `data/data_stencil` |

在对应硬件上运行：

```bash
# RTX 3060：M = 30
python benchmark_case_study.py --platform rtx3060

# Jetson Orin Nano：M = 8
python benchmark_case_study.py --platform orin-nano
```

每个基准分别测试目标平均工作量 **4（Table 1）** 和 **20（Table 2）**，Proposed、Greedy 各执行 100 次，统计最大值、平均值和总体标准差，单位为毫秒。软件、频率、功耗、温度和后台负载可能影响耗时，不保证实测数值与论文完全一致。

两种方法共用 `code/scheduler/workload.cuh`，通过 `sinf(x) * cosf(x) + sqrtf(x + 1.0f)` 模拟计算负载。**Block dim = (256, 1, 1)**：

```text
gridDim = (p * maxThreadsPerSM / 256, 1, 1)
```

Proposed 的 `p` 来自节点或分段的调度分配，并限制为不超过 SM 数；Greedy 使用 `max(1, min(节点工作量, SM 数))`。`maxThreadsPerSM` 从设备读取，grid 大小不将 block 绑定到指定 SM。

GPU 使用主机 `chrono` 计时，覆盖 CUDA Graph 启动至流同步返回。每次重复启动独立执行器，不额外预热；编译、JSON 解析和图构建不计入耗时。

## Ascend NPU case study

NPU 实现已在 **Ascend310P3** 上测试，使用 **8 个 AI Core 的预算**，复用上述三个基准输入。

加载已安装的 CANN 环境并编译：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cmake -S code/ascend -B build/ascend \
  -DSOC_VERSION=Ascend310P3 \
  -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH"
cmake --build build/ascend --parallel

python benchmark_case_study.py --platform ascend310p
```

CANN 需要提供 `aclmdlRI*` 运行时模型接口。默认执行器为 `build/ascend/dag_bench`，可用 `--npu-binary PATH` 指定。

Ascend 计划生成器通过组内分配、填充和分段，生成 NPU `.plan` 文件。向量 Sin/Cos/Sqrt kernel 执行 `workload × updates` 次 lane 更新，每工作量单位默认更新 1,000,000 次。

每种方法预热 3 次后正式测量 100 次。主机 `steady_clock` 计时覆盖运行时模型重放和流同步，模型构建、输入准备及输出校验不计入耗时。每次重放后检查计算结果。NPU 结果独立报告，不属于原论文 GPU Table 1、2。

## 脚本与输出

| 路径 | 用途 |
| --- | --- |
| `reproduce.py` | 合成实验分析与绘图 |
| `benchmark_case_study.py` | GPU/NPU case study 测量 |
| `export_schedule.py` | 单独导出 GPU Proposed 调度方案 |
| `code/scheduler/` | CUDA 执行器和共享负载 |
| `code/ascend/` | NPU 计划生成器、kernel 和重放执行器 |

在 case study 命令后添加 `--prepare-only`，即可只生成方案。单独查看 GPU 调度方案：

```bash
python export_schedule.py --dataset data_gaussian --task 0 --sm 30
```

Case study 结果写入 `results/case_study_<platform>_.../`，包括计划、元数据、日志、`raw.csv`、`summary.csv`/`summary.json` 和 `table_avg4.md`/`table_avg20.md`。

## 致谢

感谢 [Ruizhe Gou](https://github.com/liuxiang-sudo)、[Songyang He](https://github.com/Sealed-Vessel) 和 [Langxi Yuan](https://github.com/yuanlx27) 对本项目的贡献。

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
