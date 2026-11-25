# nanoTabPFN 研究进度交接

更新日期：2026-11-26，Asia/Shanghai。

## 当前任务与状态

用户已在四组弹窗中再次确认完整预训练配置，并授权连续完成正式预训练、独立评价、曲线展示和归档。正式训练正在本次新实例的 `runs/pretrain-42-finite` 运行，进程号 37854。最近已核实并取回本地的完整状态为第 310,000 步，固定验证最低交叉熵 0.792824，最佳检查点为第 310,000 步。尚未满足已确认停止条件，最终 W0 和独立评价未完成。微调和 MEMIT 不在本次任务范围。

用户已同意：确认异常表没有参与更新、34,000 步模型和优化器正常后，增加有限值检查，保留已抽取参数并重新生成含 NaN/Inf 的候选表，从 34,000 步恢复。两项条件均已核实。修复后的 [GPU 验收](runs/finite-fix-preflight/acceptance.json)已通过，22 项测试通过，连续四次更新与中断恢复的模型和优化器逐位相同。新代码身份为 `ab1901fc194f0aaa975915108da91a900d5835c4433f53cdb324de5073d904a9`。已于 16:59:27（Asia/Shanghai）在 `runs/pretrain-42-finite` 恢复，进程号 37854，原故障目录保留。模型、优化器、随机数及训练进度迁移前后逐位相同。连续 10 个非有限候选触发错误并排查，不重新抽取参数。继续监控至已确认停止条件成立，再执行最终评价。

恢复后重复执行的第 34,001–34,114 步，表格哈希、损失、梯度与原记录完全相同；任务 `train/34114` 在同组参数下第 2 次生成有效，随后正常完成更新。截至第 310,632 步的接续日志共记录 5 次非有限候选拒绝，全部损失与梯度有限，见 [generation-health.json](runs/pretrain-42-finite/generation-health.json)。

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

正式预训练目录为远端 `runs/pretrain-42`，启动使用 `runs/full-training-preflight/acceptance.json`。启动命令与版本记录已取回本地 [launch.json](runs/pretrain-42/launch.json)。远端输出日志为 `runs/launch-logs/pretrain-42.log`，资源监控为同目录 `monitor.jsonl`；完整恢复状态每 1,000 步保存，固定验证每 10,000 步执行。继续监控至双条件停止成立，再评价并归档；不能把用户暂停或资源中断记作训练完成。

在远端项目根目录执行 `.venv/bin/python runs/pretrain-42/operations/monitor.py` 读取并保存当前状态；`operations/backup.py` 归档已完成恢复状态、源码、配置、验证记录和日志至 `runs/launch-logs/pretrain-42-backup.tar.gz`，同名 JSON 提供步数与 SHA-256。取回后先校验哈希，再解压至本地工作区。训练源码、配置、依赖保持启动身份；不要重复启动 `train`，接续前先检查进程 27480 与实际日志。

当前活动运行使用 `.venv/bin/python runs/pretrain-42-finite/operations/monitor.py` 和同目录 `backup.py`。日志为 `runs/launch-logs/pretrain-42-finite.log`，备份为 `runs/launch-logs/pretrain-42-finite-backup.tar.gz`。验收入口必须使用 `runs/finite-fix-preflight/acceptance.json`，恢复只对当前活动目录执行 `resume`。`lineage.json` 记录原第 34,000 步哈希和迁移核验；`recovery-audit.json` 核对恢复后实际更新。

故障详情位于 [incident-34114](runs/pretrain-42/incident-34114/reproduction.json)：MLP 的 `ExpActivation` 输入最大 97.46379，FP32 指数计算首先出现 12 个非有限值，最终表的 22 个特征列含 NaN，标签编码正常。原异常表未用于参数更新。修复先执行原有类别检查及随机置换，再检查有限值，保留此前正常表的随机数路径；同一组抽样参数下第 2 次生成得到有效表。正常表以及曾因类别覆盖重新生成的表均检查哈希一致。三个新增针对性测试通过；源码、重新生成次数及恢复来源随接续运行保存。原运行 `status.json` 保留最后完整检查点的 `running` 状态，实际失败状态以 `failure.json` 和进程退出为准。

部署验收采用可扩展显存分配、确定性 GPU 计算和固定 cuBLAS 工作空间；具体设置见环境说明。停止确认数据追加后发生中断时，恢复仅使用完整断点已经登记的表数。上述实现保证已确认协议在本实例可执行，所有正式研究条件仍见配置和评价规则。

## GitHub 与历史研究状态

项目为个人私有仓库 [bread-lxy/tabular-forgetting](https://github.com/bread-lxy/tabular-forgetting)。准备阶段已提交并推送至 `codex/pretrain-42`，提交 `4ef8c369f201314979463e4f688834d4e5f19579`，正式运行记录同一提交与源码哈希。用户已授权可交付阶段完成后提交并推送。部署包和固定数据包在本地整理，附来源与 SHA-256；正式训练日志和阶段验证已产生，最终 W0 与独立评价尚未完成或发布。

有限值修复、原运行故障证据与 22 项 GPU 验收已提交并推送，提交为 `a5a7277323587bbdc769a54b37136563739f3ab3`；接续运行记录该提交，启动时工作树干净。

阶段验证、停止判定和生成统计持续保存；最近一次阶段记录覆盖第 310,000 步，见[正式实验记录](experiment/results.md#310000-步停止检查)。[逐表汇总脚本](runs/pretrain-42-finite/operations/summarize_training.py)读取日志并核对重复更新，[验证绘图脚本](runs/pretrain-42-finite/operations/plot_validation.py)读取已保存评价结果。两者不改变训练代码身份。

2026-11-23 的 MEMIT 尝试及配套报告仍为初步探索，未计入本工作区正式实验。读取顺序：[AGENTS.md](AGENTS.md) → 本文件 → [执行要求](docs/execution-agent-requirements.md)及对应主题资料。
