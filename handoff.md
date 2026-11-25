# nanoTabPFN 研究进度交接

更新日期：2026-11-25，Asia/Shanghai。

## 当前任务与状态

用户已在四组弹窗中再次确认完整预训练配置，并授权连续完成正式预训练、独立评价、曲线展示和归档。Git 版本记录与绘图入口已完成，新的 GPU 验收全部通过，正在提交准备阶段成果并启动训练。正式预训练尚未启动；微调和 MEMIT 不在本次任务范围。

已实现统一配置、固定官方源码、生成器适配、训练、验证停止、断点恢复、最终评价及部署入口。Linux 清单固定 80 个依赖及 SHA-256，新实例已安装。最终通过 18 项测试和完整 GPU 验收，连续四次更新与第二次后恢复的模型和优化器状态逐位相同。固定合成验证和测试各 1,000 张已生成并校验；38 项真实任务的全部数据与官方划分已取得，594 折上下文预处理全部通过。所有数据已部署到新实例。

用户提供的新实例为 root@connect.westb.seetacloud.com:49115，本机别名 nano1，SSH 公钥认证通过。实际为 RTX 4090 24GB、Ubuntu 22.04.5、Python 3.12.3、容器配额 25 个 CPU 和 90GiB 内存，数据盘总量 50GB、准备完成时可用约 34.97GiB。部署目录为 /root/autodl-tmp/nanotabpfn-pretraining-20261125，独立环境为 .venv。未连接历史服务器。

新实例采用默认 8 个生成进程、每进程一个 CPU 线程、预取 64 张表。64 张独立预检表耗时 10.49 秒，包含进程启动；单次更新平均 0.08646 秒。1,776 特征、1,000 行上下文、128 行查询的 FP32 检查通过，张量峰值显存 17.331GiB。完整数据、资源结果及历次预检问题见[准备阶段记录](experiment/results.md)。

## 已确认条件

- 六层十输出官方 nanoTabPFN，嵌入 192、六个注意力头、前馈 768；随机初始化，预训练一次，默认种子 42，后续共用 W0。
- 固定 TabICL v1 mix_scm，MLP/Tree 比例 70%/30%；表格 1,024 行、请求 2–100 个特征，上下文比例 0.1–0.9。其余参数全部见配置。
- 前向与有效批量均为 1，不累积梯度；取消批量 8 比较。
- AdamWScheduleFree 1.4.1、学习率 1e-4、权重衰减 0、预热 1,000 步、梯度范数裁剪 1.0；训练 BF16 混合精度，评价 FP32。
- 每 10,000 步验证，以 100,000 步窗口检查历史最佳累计改善和实际端点逐表配对误差，阈值 0.5%。W0 为固定验证最佳检查点；取消固定 250,000 步结束。
- 固定验证与测试各 1,000 张，停止确认使用额外独立表，仅影响停止判定。
- 真实 38 项采用官方三折与已确认重复次数、最多 1,000 行上下文、全部查询和特征、上下文拟合预处理；二分类 ROC-AUC、多分类 log loss，在 W0 确定后评价。
- 首批 5–6 项微调任务仍须重新选择，微调及 MEMIT 设置保持待讨论状态。

完整条件见[研究约定](docs/research-agreement.md)、[执行配置](configs/pretrain.yaml)和[评价规则](experiment/evaluation.md)。

## 实现与证据入口

| 内容 | 入口 |
|---|---|
| 配置和任务身份 | [预训练配置](configs/pretrain.yaml)、[38 项清单](configs/real38.json) |
| 部署和操作命令 | [环境说明](environment/README.md) |
| 官方来源与补丁 | [实现来源](复现/README.md)、[来源清单](src/nanopretrain/vendor/sources.json) |
| 训练和评价入口 | [CLI](src/nanopretrain/cli.py) |
| 数据用途与路径 | [数据说明](dataset.md) |
| 检查证据 | [最终 GPU 验收](runs/preparation-20261125/instance/runs/instance-preflight-4/acceptance.json)、[新实例数据核验](runs/preparation-20261125/instance/runs/instance-setup/data-audit.json)、[准备状态](runs/preparation-20261125/instance/runs/instance-setup/readiness.json) |
| 研究背景与协作 | [实验方案](docs/experiment-plan.md)、[工作流程](workflow.md) |

## 本轮交付与接续

准备阶段已完成。最新验收目录为远端 `runs/full-training-preflight`，19 项测试全部通过，GPU 恢复状态逐位一致。配置身份为 `d3d7d7a3d1e301b2b553f6b5f0edc2370f605969a11e8c00e80a0fc72db51855`，代码身份为 `62cd9880d6c6f0edab4447d292aa9db8962a5075c61e14c4aae1d8c1bdb70e0f`。启动时会自动核对代码、配置、依赖、GPU、显存分配设置与验收记录。本地证据位于 [full-training-preflight](runs/launch-preparation-20261125/instance/runs/full-training-preflight/acceptance.json)。

固定数据位于远端 `DataSet/pretraining` 和 `DataSet/real38`，本地同名目录保留副本。部署包与数据包位于 `runs/preparation-20261125/bundles/`，配套清单记录 SHA-256。完整预检证据已取回 `runs/preparation-20261125/instance/`，各次预检权重仍保留在远端原目录。

正式预训练已获得用户授权，执行命令见[环境说明](environment/README.md#正式训练与评价命令)。`train` 将新建 `runs/pretrain-42`；当前该目录尚未创建，正式启动使用 `runs/full-training-preflight/acceptance.json`。研究配置保持四组弹窗确认的值。

部署验收采用可扩展显存分配、确定性 GPU 计算和固定 cuBLAS 工作空间；具体设置见环境说明。停止确认数据追加后发生中断时，恢复仅使用完整断点已经登记的表数。上述实现保证已确认协议在本实例可执行，所有正式研究条件仍见配置和评价规则。

## GitHub 与历史研究状态

项目为个人私有仓库 [bread-lxy/tabular-forgetting](https://github.com/bread-lxy/tabular-forgetting)。用户已授权可交付阶段完成后提交并推送；当前首次阶段提交正在准备。部署包和固定数据包在本地整理，附来源与 SHA-256。

2026-11-23 的 MEMIT 尝试及配套报告仍为初步探索，未计入本工作区正式实验。读取顺序：[AGENTS.md](AGENTS.md) → 本文件 → [执行要求](docs/execution-agent-requirements.md)及对应主题资料。
