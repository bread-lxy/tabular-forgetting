# nanoTabPFN 研究进度交接

更新日期：2026-11-27，Asia/Shanghai。

## 当前任务与状态

用户已确认完整配置，并授权连续完成正式预训练、独立评价、曲线展示、归档及阶段 Git 提交。本次执行工作已完成，等待主控与用户审阅接受。预训练于 2026-11-26 05:37 完成 500,000 次更新，W0 已导出并核验；独立合成测试及 38 项真实任务的 594 折评价于 09:26:20 完成。全部产物已归档并发布。微调和 MEMIT 不在本次任务范围。

用户最新要求为修复预处理参数记录、核实预测/指标/W0 是否受影响、更新产物及交接，再排查 Bioresponse 异常折。禁止重新训练或改变配置，补充实验先弹窗确认。参数记录修复已完成本地应用和核验：594 折新旧预处理输入逐位一致，原预测文件哈希不变，指标复算最大差异 0，W0 哈希不变；详见[修复记录](experiment/results.md#2026-11-27-预处理参数记录修复)及[核验](runs/preprocessing-repair-20261127/audit.json)。全部历史资料、权重和预测均已保存在本地及私有 GitHub Release，不依赖远端实例才能开展修复。

本次运行目录为 `runs/pretrain-42-finite`。50 万步完整恢复状态、W0、全部训练日志、验证记录、2,000 张停止确认表及全部评价产物已取回本地，备份 SHA-256 核验通过。评价输出为该目录下的 `final-evaluation`。训练和评价进程均已结束；接续检查实际产物与发布状态。

私有 [Release：nanotabpfn-w0-20261126](https://github.com/bread-lxy/tabular-forgetting/releases/tag/nanotabpfn-w0-20261126) 已于 09:50:39 发布。共 10 份附件，1,984,683,693 字节；服务器返回的大小和 SHA-256 全部与本地一致。附件位于本地 `runs/delivery-20261126/`，具体内容见[清单](runs/delivery-20261126/manifest.json)、[归档核验](runs/delivery-20261126/packaging-audit.json)和[发布核验](runs/delivery-20261126/publication-audit.json)。Release 标签指向附件清单提交 `e847c81e231f10a4037e6dfab99c877f6e8d14e7`，发布核验记录由后续提交保存。

## 已完成成果

W0 为固定 1,000 张验证表上十输出交叉熵最低的第 500,000 步，验证交叉熵 **0.7844616763729136**。其 SHA-256 为 `c7ae1a4e836262cae4e17ca2890ad41463b2542908f4333c9d7ecb4f5c2b2ed0`。W0 与所选检查点逐位一致，最终模型及完整恢复优化器状态有限，全部 500,000 次更新日志完整。详见[权重登记](checkpoints/README.md)、[完成核验](runs/pretrain-42-finite/completion-audit.json)。

最终停止窗口为第 400,000–500,000 步：历史最佳相对改善 **0.473867%**；实际端点逐表配对改善加两个标准误后的相对值为 **0.491778%**，两项均小于 0.5%。第 490,000 和 500,000 步各追加 1,000 张停止确认表，最终第二项判定使用固定验证与停止确认合计 3,000 张表。W0 始终只由原固定验证集选择。停止判定已从保存的逐表损失重新计算并核对一致。

独立合成测试为 1,000 张表，十输出交叉熵 **0.7872751110156533**，实际类别范围内交叉熵 **0.7872467351756058**，逐表平均准确率 **0.6703991175293923**。测试在 W0 确定后首次执行，未用于配置调整、停止或权重选择。

真实评价的 30 项二分类宏平均 ROC-AUC 为 **0.8018909476498676**，8 项多分类宏平均 log loss 为 **0.3260952904294353**。全部 594 折、2,572,316 条逐折预测已核验查询行、特征数量、概率和文件哈希；重新计算指标的最大差异为 0。评价耗时 31 分 6 秒，见[结果核验](runs/pretrain-42-finite/final-evaluation/evaluation-audit.json)及[逐任务数值](runs/pretrain-42-finite/final-evaluation/real38_tasks.csv)。

训练共使用 500,000 张有效表、255,940,251 条查询行。19,817 张表需要重新生成，候选拒绝共 21,726 次，其中非有限候选为 7 次，均在相同参数下第二次生成有效。全部损失和梯度有限。恢复时重复执行的 114 次更新核对一致，并从统计中排除，见[完整统计](runs/pretrain-42-finite/training-summary.json)。

首次启动至 W0 导出历时 14 小时 8 分钟，包含验证及异常排查恢复；唯一更新的日志耗时合计 12.58 小时。监控结果在 01:33、03:09 和 08:53 之间存在返回间隔，原因未确定；W0 导出到最终评价启动相隔 3 小时 18 分钟。远端训练按规则完成，完整日志已核对，不能将监控间隔描述为连续人工监控。见[时间记录](runs/pretrain-42-finite/training-final-metadata.json)、[监控间隔](runs/pretrain-42-finite/monitor-gap-20261126.json)。

## 已确认条件与修复依据

- 官方 nanoTabPFN：6 层、嵌入 192、6 个注意力头、前馈 768、10 个输出，共 3,717,514 个参数；随机初始化，主种子 42，预训练一次，后续共用 W0。
- 固定 TabICL v1：MLP/Tree 70%/30%，分组大小均为 1，每表 1,024 行，请求 2–100 个特征，上下文比例均匀抽取 0.1–0.9。完整抽样分布及有效性规则见配置。
- 前向与有效批量均为 1 张表，无梯度累积。AdamWScheduleFree 1.4.1，学习率 1e-4、权重衰减 0、预热 1,000 步、梯度范数裁剪 1.0；BF16 训练，参数、优化器状态、损失和评价为 FP32。
- 每 10,000 步验证，100,000 步窗口双条件停止，阈值 0.5%，无固定步数或时间上限。固定验证及测试各 1,000 张；恢复状态每 1,000 步保存，远端保留最近两份，每 10,000 步保留评价权重。
- 真实 38 项使用官方三折；样本数小于 2,500 时重复 10 次，其余 3 次，共 594 折。上下文最多 1,000 行，保留全部查询和特征，预处理仅从上下文拟合。二分类 ROC-AUC、多分类 log loss；先在任务内汇总，再分别宏平均。
- 首批微调任务、微调设置及 MEMIT 仍待后续讨论；2026-11-23 的 MEMIT 尝试保留为初步探索材料。

原运行 `runs/pretrain-42` 因任务 `train/34114` 的指数激活溢出而退出。异常表未参与更新，第 34,000 步模型及优化器正常。用户批准保留抽样参数，重新生成非有限候选并从该步恢复。修复通过 22 项 GPU 测试，连续运行与中断恢复状态逐位一致；重复执行的 114 步与原记录的表格哈希、损失和梯度一致。连续 10 个非有限候选会终止并排查，不重新抽取参数。证据见[原故障](runs/pretrain-42/incident-34114/)、[有效性规则](runs/pretrain-42-finite/generation-validity-policy.json)、[来源迁移](runs/pretrain-42-finite/lineage.json)、[实际恢复](runs/pretrain-42-finite/recovery-audit.json)。

## 环境与接续操作

新实例为 `root@connect.westb.seetacloud.com:49115`，本机别名 `nano1`；项目根目录为 `/root/autodl-tmp/nanotabpfn-pretraining-20261125`，解释器为 `.venv/bin/python`。实际为 RTX 4090 24GB、驱动 595.71.05、Ubuntu 22.04.5、Python 3.12.3、25 个 CPU 配额和 90GiB 内存。完整依赖、官方源码、合成数据、真实数据及官方划分均已部署并通过离线验收。未连接历史服务器。

在远端项目根目录执行 `.venv/bin/python runs/pretrain-42-finite/operations/monitor_evaluation.py`，读取评价进程、已完成折数、GPU 与日志，并保存到 `evaluation-monitor.jsonl`。启动记录为 `final-evaluation-launch.json`，输出日志为 `runs/launch-logs/pretrain-42-finite-evaluation.log`。发生中断时先检查实际原因；评价入口会校验并复用同一输出目录下已完成的折。

原训练和最终预测已经完成。当前审阅建议为：W0 可用于本配置下的受控微调与遗忘比较，但不能宣称所有任务均已充分学习或训练已达到最优；用户尚未接受这个建议。最终停止依据计算正确，收益仍在持续减小；最后 100,000 步的全局改善为 0.474%，MLP 因果分支仍改善 0.852%。hiva_agnostic 差于上下文类别频率参照，kddcup09_appetency 多数折接近随机排序，Amazon 与 Diabetes130US 的排序能力弱，Bioresponse 有单折明显异常，MIC 的多个少数类别没有默认分类召回。完整任务保留，不据此擅自筛选或开始新实验。

参数记录问题已经修复：`common.jsonable` 在一次序列化期间保留所登记对象，避免临时列表地址重用；参数记录采用 `schema_version=2` 并验证结构。全部 594 折仅更新 `preprocessing` 字段，原记录保留于 `runs/preprocessing-repair-20261127/originals/`，修复记录与文件哈希见[清单](runs/preprocessing-repair-20261127/manifest.json)。相关 9 项测试通过，没有训练或重新预测。已发布旧归档需配合本次修正附件使用，保留原始版本。

Bioresponse 排查发现异常折独有一列非零常量 D193（1,000 个上下文值均约 0.043），其余八折无非零常量列；官方均值/标准差归一化可能放大浮点舍入误差。用户已弹窗确认本地数值对照，授权不涉及加载 W0、重新预测、训练或配置变更。数值对照已在 `runs/bioresponse-audit-20261127/` 启动，原模型归一化实现保持不变。原 SSH 当前关闭；用户已指出可使用本地与 GitHub 资料，目前不要求重新开启实例。

## 证据与资料入口

| 内容 | 入口 |
|---|---|
| 配置与完整生成器快照 | [pretrain.yaml](configs/pretrain.yaml)、[generator.json](runs/pretrain-42-finite/generator.json) |
| 实际结果与曲线 | [实验记录](experiment/results.md)、[训练曲线](runs/pretrain-42-finite/figures/loss_curve.png)、[验证与停止曲线](runs/pretrain-42-finite/figures/validation_progress.png) |
| 数据与评价规则 | [dataset.md](dataset.md)、[评价规则](experiment/evaluation.md)、[38 项清单](configs/real38.json) |
| 官方来源与研究依据 | [实现来源](复现/README.md)、[预训练调研](related_work/nanotabpfn-pretraining.md)、[研究约定](docs/research-agreement.md) |
| 环境与验收 | [环境](environment/README.md)、[修复 GPU 验收](runs/finite-fix-preflight/acceptance.json)、[CLI](src/nanopretrain/cli.py) |
| 历史资料与协作 | [资源索引](reference/README.md)、[工作流程](workflow.md)、[执行要求](docs/execution-agent-requirements.md) |

正式运行保存源码提交 `a5a7277323587bbdc769a54b37136563739f3ab3`，源码身份 `ab1901fc194f0aaa975915108da91a900d5835c4433f53cdb324de5073d904a9`，配置身份 `d3d7d7a3d1e301b2b553f6b5f0edc2370f605969a11e8c00e80a0fc72db51855`。结果与操作脚本不改变训练源码身份。

仓库为私有 [bread-lxy/tabular-forgetting](https://github.com/bread-lxy/tabular-forgetting)，分支 `codex/pretrain-42`。用户已授权各可交付阶段完成后提交并推送。预训练完成提交为 `e88bd1e`，独立评价完成提交为 `588adaa`，附件清单提交为 `e847c81`。大文件使用已发布的 Release 附件；Git 保存源码、配置、清单、核验结果和可读记录。当前为执行完成、等待用户接受。
