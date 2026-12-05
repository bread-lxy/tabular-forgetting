# 环境与计算资源

本地工作区为 C:/Users/lixue/Documents/ChatGPT/nanotabpfn。正式实验的运行环境在对应任务开始时核查和登记。

## 微调准备实例（2026-12-05）

用户确认继续使用 `root@connect.bjb1.seetacloud.com:36910`。本次独立目录为 `/root/autodl-tmp/nanotabpfn-finetune-20261205`。准备开始时实查 RTX 4090 24GB、驱动 580.105.08、GPU 无计算进程，数据盘约剩余 35GB。原公开权重评价目录保留。

本地使用 `.venv-local`、Python 3.12.7、PyTorch `2.9.1+cpu`，检查进程设置 `CUDA_VISIBLE_DEVICES=-1`。3,303 个 W0、数据、划分及原预测文件校验值匹配，共 518,304,003 字节；见[本地核查](../runs/finetune-preparation-20261205/local-audit.json)与[逐文件清单](../runs/finetune-preparation-20261205/verified-files.json)。本地检查未加载 W0、执行模型预测或训练，没有变更依赖。

本次远端环境按已有 `requirements-linux.lock` 创建独立 `.venv`，复用原公开下载缓存，核对依赖版本与安装文件哈希。Python 为 3.12.3，PyTorch 为 `2.9.1+cu126`；81 个包通过兼容性检查，1,709 个本次评价输入文件的 SHA-256 全部匹配，14 项相关 CPU 测试通过（4.27 秒）。证据为[远端环境](../runs/finetune-preparation-20261205/remote-environment.json)与[测试记录](../runs/finetune-preparation-20261205/tests.xml)。依赖安装不构成对微调优化器及超参数的采用。用户已确认本次完成修复后的 W0 全量基线，取消单独八折推断对照；微调训练及其配置另行讨论。

修复后的 W0 全量评价已于 10:00:07（Asia/Shanghai）完成，覆盖 1,000 张合成测试表和 594 折真实任务；耗时 29 分 19.5 秒，峰值张量显存 17.258GiB、缓存保留峰值 21.271GiB。本次验证了修复实现的完整推断路径。评价及监控进程已结束，GPU 无计算进程，数据盘剩余约 26.78GiB；[资源状态](../runs/finetune-preparation-20261205/remote-readiness.json)。该目录的环境、W0 副本和数据保留供后续微调准备使用。

## 公开权重评价实例（2026-12-04）

用户确认公开权重全量评价使用 `root@connect.bjb1.seetacloud.com:36910`，独立目录 `/root/autodl-tmp/nanotabpfn-public-20261204`。实际为 RTX 4090 24GB、驱动 580.105.08、Ubuntu 22.04.5、Python 3.12.3；数据盘初始可用约 50GB。未重新连接原预训练实例，也未重新运行 W0。

独立 `.venv` 安装与原评价一致的 PyTorch `2.9.1+cu126`、NumPy `2.3.5`、SciPy `1.16.3`、scikit-learn `1.6.1`、pandas `2.3.3`、PyArrow `26.0.1`。依赖版本受原完整清单约束，实际推断依赖和哈希见 [requirements-inference-linux.lock](requirements-inference-linux.lock)，安装入口为 [prepare_public_evaluation.sh](../scripts/prepare_public_evaluation.sh)。公开镜像仅用于下载相同哈希的文件；40 项已安装依赖通过兼容性检查，来源记录见 [inference-install-transport.json](../runs/public-evaluation-20261204/deployment/inference-install-transport.json)。

公开权重 GPU 验收覆盖 11 张合成表和 1,776 特征、1,000 行上下文、128 查询行的实际 Bioresponse 输入，结果有限；峰值张量显存 17.258GiB，缓存保留峰值 21.268GiB。验收证据见 [summary.json](https://github.com/bread-lxy/tabular-forgetting/blob/6b62a941cfa95989f958d7115c9d254edf6a00be/runs/public-evaluation-20261204/public-preflight-20261204/summary.json)。全量评价已经完成 1,000 张合成测试表及 38 项、594 折，耗时 1,768.803 秒（29 分 28.8 秒），峰值张量显存 17.258GiB、缓存保留峰值 21.271GiB；耗时不含部署和数据传输。全量运行入口、范围和启动时间见 [launch.json](../runs/public-evaluation-20261204/launch.json)，结果见[实际汇总](https://github.com/bread-lxy/tabular-forgetting/blob/6b62a941cfa95989f958d7115c9d254edf6a00be/runs/public-evaluation-20261204/public-reference-20261204/summary.json)。评价及监控进程已结束，完整产物已经取回并发布。2026-12-05 按用户确认删除本地公开权重、原始结果目录及冗余压缩包，比较表和图保留；如需再次读取原始产物，先执行[恢复命令](../runs/public-evaluation-20261204/artifact-README.md#本地结果恢复)。原 W0、固定数据及下一阶段目录保留。

本机实际为 RTX 4060 Laptop 8GB。用户曾允许轻量本机推断，后明确选择全量远端评价；本机仅检查硬件及准备文件，CUDA 下载已停止，临时环境与未完成下载已清理，没有本机模型预测。

## 本次新实例部署

2026-11-25 已在用户指定的新实例完成独立安装和 GPU 验收。实际为 RTX 4090 24GB、Ubuntu 22.04.5、25 个 CPU、90GiB 内存；50GB 数据盘完成部署与预检后剩余约 34.97GiB。未连接旧服务器。完整验收和准备状态见[GPU 验收记录](../runs/preparation-20261125/instance/runs/instance-preflight-4/acceptance.json)与[最终准备检查](../runs/preparation-20261125/instance/runs/instance-setup/readiness.json)。

统一配置为 [pretrain.yaml](../configs/pretrain.yaml)。[依赖输入](requirements-linux.in)和[完整固定清单](requirements-linux.lock)指定 Python 3.12 下的 80 个依赖及安装文件 SHA-256；PyTorch 使用官方 `2.9.1+cu126` Linux wheel，其余包从 PyPI 安装。固定源码、许可证、逐文件校验值位于 [vendor](../src/nanopretrain/vendor/sources.json)。生成器原始采样算法保留，TreeSCM 内部线程数改为 1，差异单独保存。

在另一个新目录重建环境时，解压部署包并进入项目根目录执行：

```bash
bash scripts/prepare_instance.sh
.venv/bin/python -m nanopretrain.cli preflight --cuda --output runs/instance-preflight-4
```

安装脚本创建独立 `.venv`，核对依赖、GPU 和模型参数量。预检使用独立数据与输出，执行 CPU 测试、BF16 与 FP32 数值检查、1,024 行训练尺寸检查、1,776 特征与 1,000 行上下文的预测检查，以及短程保存恢复。预检权重不进入正式 W0。

公开软件源下载较慢时，可在同一安装脚本指定公开镜像：

```bash
NANOPRETRAIN_PACKAGE_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple NANOPRETRAIN_TORCH_MIRROR=https://mirrors.aliyun.com/pytorch-wheels bash scripts/prepare_instance.sh
```

镜像只改变下载地址，依赖版本和文件 SHA-256 保持原清单；镜像尚未同步的包从 PyPI 获取。`environment/install-transport.json` 保存实际下载源。脚本使用已有 Python 3.12，缺少时由 uv 获取；uv 引导安装也固定版本和 SHA-256。

GPU 预检比较同样四次更新的连续执行与第二步后恢复，检查模型和优化器状态逐位相同；另用 64 张独立预检表测量默认 8 个生成进程、64 张预取的实际耗时。这些短程检查用于验证运行与资源使用，不选择预训练参数，也不生成正式 W0。

项目导入时将 `PYTORCH_ALLOC_CONF` 和 `PYTORCH_CUDA_ALLOC_CONF` 默认设为 `expandable_segments:True`。固定版本的 CUDA 分配器实际读取后一名称，环境检查核对分配器内部是否已经启用该选项。该 PyTorch 分配选项让不同尺寸的张量复用可扩展的显存区域；1,776 特征的 FP32 验收需要这个设置来避免显存碎片。模型源码、输入范围及运算精度保持已确认值。实际分配设置进入环境和恢复记录，详见 [PyTorch 显存管理](https://docs.pytorch.org/docs/2.9/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf)。

模型执行启用 `torch.use_deterministic_algorithms(True)`、`cudnn.deterministic=True` 及 `CUBLAS_WORKSPACE_CONFIG=:4096:8`，用于同一环境下的连续执行与断点恢复一致性检查。这些设置选择可重复的计算实现；实际速度由 GPU 预检测量。设置依据见 [PyTorch 可复现性说明](https://docs.pytorch.org/docs/2.9/notes/randomness.html)。

预检目录必须是新目录。失败时保留对应输出，修复后使用另一个目录重新验收。`acceptance.json` 记录代码、配置和环境身份；训练入口会核对该记录。

## 固定数据准备

部署时可以解压已经生成的固定数据包到项目根目录，也可以从固定配置和公开来源准备：

```bash
.venv/bin/python -m nanopretrain.cli prepare-eval --output DataSet/pretraining
.venv/bin/python -m nanopretrain.cli prepare-real --output DataSet/real38 --cache .cache/openml
```

第一条命令准备各 1,000 张验证表和测试表。第二条命令读取 38 个 OpenML 任务的官方划分，保存原始输入、标签、上下文与查询行号。现有文件按配置与 SHA-256 校验后复用；两项准备均允许继续执行未完成部分，完成程度以对应 `manifest.json` 为准。内存较小的本机可为 `prepare-eval` 添加 `--workers 2`，不改变任务种子和数据分布。

训练表在线生成，每张表具有独立种子与任务编号；默认 8 个进程、每个进程一个计算线程、最多预取 64 张表，按编号顺序使用。不同进程数量下的数据顺序和断点恢复纳入测试。跨操作系统的浮点计算不承诺逐位一致，固定评价直接共享保存的数据文件。

## 正式训练与评价命令

新实例验收通过且进入正式训练阶段后执行：

```bash
.venv/bin/python -m nanopretrain.cli train --run-dir runs/pretrain-42 --eval-data DataSet/pretraining --acceptance runs/full-training-preflight/acceptance.json
.venv/bin/python -m nanopretrain.cli resume --run-dir runs/pretrain-42 --eval-data DataSet/pretraining --acceptance runs/full-training-preflight/acceptance.json
.venv/bin/python -m nanopretrain.cli evaluate --run-dir runs/pretrain-42 --eval-data DataSet/pretraining --real-data DataSet/real38 --output runs/pretrain-42/final-evaluation
```

`train` 从随机初始化开始；`resume` 读取该运行的完整状态。中断信号请求在本次更新或评价结束后保存，非数值异常不会跳过训练表。运行记录包括逐表种子、实际生成属性、损失、梯度范数、生成与训练耗时、峰值显存和代码快照。

通过 SSH 启动正式任务时，可用 `nohup` 保持进程在连接断开后继续运行。日志目录与模型运行目录分别创建：

```bash
mkdir -p runs/launch-logs
nohup .venv/bin/python -u -m nanopretrain.cli train --run-dir runs/pretrain-42 --eval-data DataSet/pretraining --acceptance runs/full-training-preflight/acceptance.json >runs/launch-logs/pretrain-42.log 2>&1 < /dev/null &
```

恢复时将 `train` 改为 `resume`，并将日志重定向改为 `>>`，保留既有启动日志。暂停时向训练主进程发送 `SIGTERM`，等待其写完完整恢复状态。主进程和每个生成进程均限制为一个 CPU 计算线程。

每 1,000 步保存完整恢复状态，保留最近两份；每 10,000 步保存评价权重和逐表验证结果。`best.pt` 为当前验证最佳权重；达到停止条件后导出 `W0.pt` 与 `W0.json`。恢复文件保存 ScheduleFree 的训练状态，推理文件保存其评价状态。正式训练没有固定更新步数上限。

最终评价入口要求 W0 已经确定，保存合成测试结果及真实任务逐折预测、预处理参数、指标与汇总；中断后会校验并复用已经完成的折。

## 本地检查与部署材料

2026-11-25 数值有效性修复后的接续验收为 `runs/finite-fix-preflight/acceptance.json`。原运行 `runs/pretrain-42` 因任务 34114 含 NaN 而退出，保留原目录。用户批准从经核验的第 34,000 步恢复，使用以下入口创建独立接续目录，再执行 `resume`；迁移会核对配置、依赖、源文件差异及模型、优化器和随机数状态。

```bash
.venv/bin/python scripts/continue_after_finite_fix.py --source-run runs/pretrain-42 --run-dir runs/pretrain-42-finite --acceptance runs/finite-fix-preflight/acceptance.json
.venv/bin/python -u -m nanopretrain.cli resume --run-dir runs/pretrain-42-finite --eval-data DataSet/pretraining --acceptance runs/finite-fix-preflight/acceptance.json
```

2026-11-25 新实例已连接：`root@connect.westb.seetacloud.com:49115`（本机别名 `nano1`），项目目录 `/root/autodl-tmp/nanotabpfn-pretraining-20261125`。实查 RTX 4090 24GB、驱动 595.71.05、Ubuntu 22.04.5，容器配额 25 个 CPU、90GiB 内存，数据盘约 50GB 可用。资源原始记录见 [实例检查](instance-probe-20261125.txt)。系统自带 TensorBoard 和 Jupyter 服务保持运行；本次环境独立安装在项目目录。

本地 `.venv-local` 为独立 CPU 测试环境，使用 Python 3.12.7、PyTorch 2.9.1 CPU 版本及固定的主要数值计算库。本地环境见 [本地检查](local-check-20261125.json)。新实例使用 Python 3.12.3，80 项依赖及项目包已经安装并通过兼容性检查；实际版本见[新实例环境](../runs/preparation-20261125/instance/environment/instance-check.json)。完整 GPU 预检通过 18 项测试及训练、恢复、显存和吞吐量检查，具体数值见[准备阶段结果](../experiment/results.md)。本地使用归档的官方生成器源码；Linux 部署同时安装固定版本的 TabICL 包。

本次准备完成时 GPU 使用率为 0%，已用显存 1MiB。预检权重和日志分别保存在 `runs/instance-preflight*`，正式训练将由 `train` 命令新建 `runs/pretrain-42`。固定合成与真实任务数据已经部署，原始文件和清单均校验通过。

制作部署包的命令为：

```bash
python scripts/package_preparation.py --output runs/preparation-20261125/bundles --include-data
```

打包范围包括源码、测试、配置、固定依赖、操作说明及单独的数据包。清单保存文件大小与 SHA-256，不包含虚拟环境、下载缓存或连接凭据。部署包内的 `deployment-revision.json` 将 Git 提交号与执行源码哈希对应；训练入口再次校验，并保存为运行目录的 `revision.json`。阶段提交按研究约定中的最新授权执行。

## 训练曲线与正式运行准备

2026-11-25 启动前重新核实 81 个已安装包（含项目包）兼容，固定合成数据各 1,000 张、真实任务 38 个及 594 个划分均通过文件哈希检查。训练、停止确认表生成与最终评价读取本地实现和数据。拦截 Python 网络连接的检查进程成功导入训练与评价入口，分别生成 MLP 与 Tree 检查表并完成 GPU 前向计算，无连接尝试。

曲线在本机已有 Python 3.12.7、Matplotlib 3.9.2、NumPy 1.26.4 环境绘制；仅读取结果，不参与模型计算。使用 `scripts/plot_pretraining.py --run-dir runs/pretrain-42 --output runs/pretrain-42/figures`，默认按连续 1,000 次更新汇总训练损失，验证点保持原值。导出 PNG、PDF、CSV 和绘图版本记录；当前正式训练状态与验收目录以交接为准。

2026-11-26，正式训练完成 500,000 次更新并导出 W0。最终评价沿用已验收的 FP32、确定性计算和可扩展显存分配设置，启动命令及实际环境变量保存在 [final-evaluation-launch.json](../runs/pretrain-42-finite/final-evaluation-launch.json)。监控入口为 `runs/pretrain-42-finite/operations/monitor_evaluation.py`；它读取实际评价进程、GPU、折数和日志。正式训练与评价均读取已部署的数据和依赖。

2026-11-27，原实例连接不可用。用户明确禁止使用本机 GPU，要求先完成本地可验证的修复。本次继续使用 `.venv-local` 的 PyTorch `2.9.1+cpu`，没有安装或变更依赖。常量列归一化修复通过 14 项 CPU 测试及 594 折数值检查，没有读取 W0 权重到模型、执行预测或训练；[核验记录](../runs/normalization-fix-20261127/audit.json)。既有 GPU 验收仅对应原实现，修复实现尚未进行 GPU 验收和 W0 推断对照。

## 已有资源记录

以下是原工作区保存的历史实查结果，日期表示记录所对应的检查时间。本次准备工作完成本地资料核查。

| 记录日期 | 连接与位置 | 已有环境事实及证据 |
|---|---|---|
| 2026-11-06 | SSH 别名 lxy2；connect.nmb1.seetacloud.com:42848；/root/autodl-tmp/projects/modded-nanotabpfn-forgetting | RTX 4090，Python 3.13.18、PyTorch 2.9.1+cu126；[原环境检查](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/DataSet/environment-check-2026-11-06.json) |
| 2026-11-23 | connect.nmb1.seetacloud.com:47820；/root/nanotabpfn-memit-20261123 | MEMIT 初步探索所用的环境恢复与运行记录；RTX 4090、Python 3.13.18、PyTorch 2.9.1+cu126；[探索运行环境核验](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/memit-study-20261123/runtime-verification.json)、[探索归档说明](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/memit-study-20261123/README.md) |
| 2026-11-24 | 原工作区内的数据归档、缓存归档和结果证据 | 本地可访问性及关键文件内容检查；[来源核查](../reference/source-check.json) |

两次远端记录分别保留历史端口与项目目录。本次使用另行建立的新实例，不通过这些连接复用旧环境。连接凭据由本机 SSH 管理。

## 正式运行前的核查

确认连接目标、当前 GPU 与显存、磁盘、正在运行的任务、解释器和依赖版本，以及代码、数据、缓存和输出目录。选定官方实现后，依据其实际要求准备依赖，并记录与已有环境的关系。

记录实查时间、命令与结果。新运行使用独立目录，保存配置和可恢复状态；根据生成、训练、评价成本与资源利用安排任务。环境变化时更新本文件，当前任务状态仍由 handoff.md 维护。

更多历史依赖、数据读取环境和恢复说明见[环境资料索引](../reference/README.md#environment-history)。
