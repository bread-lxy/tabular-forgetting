# nanoTabPFN 研究进度交接

更新日期：2026-12-05，Asia/Shanghai。

## 当前任务与状态

2026-12-05，微调前的环境准备及修复后的 W0 全量基线评价已完成，交回用户审阅。用户确认使用 `root@connect.bjb1.seetacloud.com:36910`，独立目录为 `/root/autodl-tmp/nanotabpfn-finetune-20261205`。保留原 W0、数据与结果，禁止使用本机 GPU；本次没有微调或预训练。单独八折原实现／修复对照已取消。微调任务、数据划分与训练配置仍待共同确定，专用微调入口尚未实现；旧候选、交接和配置按建议读取。

本地 3,303 个 W0、固定数据、划分及原预测文件的 SHA-256 全部匹配；本地保持 PyTorch `2.9.1+cpu`，没有加载 W0 或执行模型预测。远端独立 `.venv` 使用 Python 3.12.3、PyTorch `2.9.1+cu126`，81 个包兼容，1,709 个本次评价输入文件校验通过，14 项相关 CPU 测试通过。评价和监控进程已结束，GPU 无计算进程，数据盘剩余约 26.78GiB。证据为[本地核查](runs/finetune-preparation-20261205/local-audit.json)、[远端环境](runs/finetune-preparation-20261205/remote-environment.json)、[测试记录](runs/finetune-preparation-20261205/tests.xml)及[结束后资源状态](runs/finetune-preparation-20261205/remote-readiness.json)。

修复后的基线位于 `runs/w0-normalized-20261205/`：1,000 张合成表十输出交叉熵 0.787275，30 项二分类宏平均 AUC 0.808857，8 项多分类宏平均 log loss 0.314804。全部 594 折及 2,572,316 条逐折查询核验通过，主要指标复算差异 0。预测发生变化的为 Bioresponse 1 折、MIC 5 折、KDD 8 折；其余 580 折预测逐位一致，合成逐表指标全部不变。W0 哈希保持 `c7ae1a4e…5c2b2ed0`。实际耗时 29 分 19.5 秒，源码与提交 `f772456` 一致。后续采用当前预测实现时，从本次基线计算遗忘量。完整数值和证据见[修复后基线结果](experiment/results.md#2026-12-05-修复后的-w0-基线)、[核验](runs/finetune-preparation-20261205/comparison/audit.json)和[产物说明](runs/w0-normalized-20261205/artifact-README.md)。

2026-12-04，用户安排另开对话开展下一步微调实验，相关交接已准备；微调和 MEMIT 尚未实施。新对话从本文件接续，先审阅现有 W0、评价和修复记录，再与用户确认微调方案及计算环境；尚未确定的配置不能直接进入实验。随后用户追加了下述公开权重全量对照，本对话现已完成该任务，交回用户和主控审阅。

正式预训练于 2026-11-26 完成 500,000 次更新，独立合成测试及 38 项真实任务的 594 折评价已经完成、归档及发布。参数记录修复也已完成：594 折新旧预处理输入逐位一致，原预测文件哈希不变，指标复算最大差异 0，W0 哈希不变；详见[修复记录](experiment/results.md#2026-11-27-预处理参数记录修复)及[核验](runs/preprocessing-repair-20261127/audit.json)。全部资料、权重和预测均在本地及私有 GitHub Release，无需找回旧服务器文件。

2026-12-04 新增的公开权重对照已经完成：按用户确认，在 `root@connect.bjb1.seetacloud.com:36910` 的 `/root/autodl-tmp/nanotabpfn-public-20261204` 使用 RTX 4090 24GB 评价完整 1,000 张合成测试表、38 项真实任务、594 折，直接复用 W0 原预测。公开六层权重的十输出交叉熵为 0.806829、二分类宏平均 AUC 为 0.798316、多分类宏平均 log loss 为 0.342716；W0 分别为 0.787275、0.801891、0.326095。W0 在 25/38 项主要指标上更好，但多分类平衡准确率低于公开权重，Bioresponse/MIC 的已知异常及 KDD 概率偏移明显影响平均差异。具体见[全量对照与逐任务解释](experiment/results.md#2026-12-04-公开六层权重全量对照)。

本次评价源码提交为 `9a18a0c`，沿用原归一化以匹配 W0 已有成绩；运行耗时 29 分 28.8 秒，峰值张量显存 17.258GiB、缓存保留峰值 21.271GiB。全部结果已取回本地，594 折输入条件与预测哈希、查询行和标签通过检查，主要指标复算差异 0；原 W0 文件哈希不变。证据位于 `runs/public-evaluation-20261204/`，特别是 `comparison/` 下的逐任务、逐折、类别召回、概率检查、核验及图表。评价及监控进程已经结束，没有本机模型推断、W0 重测或训练。该任务已执行完成，交回用户和主控审阅；尚未登记用户接受结论。后续微调仍待讨论；修复后 W0 基线的最新状态见本文件开头。

结果及分析提交 `6b62a941cfa95989f958d7115c9d254edf6a00be` 已推送。完整公开权重评价归档为 111,071,139 字节，含 2,251 个逐文件核验通过的文件；归档及两份清单已追加至[原私有 Release](https://github.com/bread-lxy/tabular-forgetting/releases/tag/nanotabpfn-w0-20261126)。当前共 16 份附件，原 13 份保持不变，服务器返回的三份新增附件大小与 SHA-256 全部匹配；见[发布核验](runs/delivery-public-20261204/publication-audit.json)和[读取说明](runs/public-evaluation-20261204/artifact-README.md)。仅克隆 Git 时，仍需从 Release 获取被忽略的权重、数据和预测数组。

2026-12-05，用户确认清理本次公开权重下载和冗余产物。GitHub 发布包及全部内容经重新核验后，本机已删除公开权重下载副本、正式结果和预检结果目录、三个部署／下载临时包、发布归档及两个未完成 PyTorch 下载的空缓存目录，共 2,226 个文件、727,919,373 字节。比较 CSV、图表、核验及来源清单保留；原 W0、训练配置、固定数据、原 W0 预测及微调准备的新运行目录均保留。需要读取公开权重或它的原始预测时，先按[恢复命令](runs/public-evaluation-20261204/artifact-README.md#本地结果恢复)从 Release 恢复。原下载包内容已全部收入正式发布包；清理证据见[删除前核验](runs/local-cleanup-20261205/pre-delete-audit.json)及[完成记录](runs/local-cleanup-20261205/completion.json)。

当前执行限制为禁止使用本机 GPU、保留现有 W0、不重新预训练。2026-12-04 公开权重评价曾按用户要求复用原 W0 成绩；2026-12-05 新授权的修复后 W0 基线已完成，范围与结果见本文件开头。

完整归档 `w0-normalized-evaluation-20261205.tar.gz` 为 69,581,001 字节，3,232 个文件逐个校验通过。用户明确确认上传范围后，归档及两份清单已追加至[原私有 Release](https://github.com/bread-lxy/tabular-forgetting/releases/tag/nanotabpfn-w0-20261126)，当前共 19 份附件。三份新增附件的服务器大小与 SHA-256 均匹配，原 16 份附件保持不变；见[发布核验](runs/delivery-w0-normalized-20261205/publication-audit.json)。本次准备和评价已完成交付，尚未登记用户接受结果；微调设置继续等待讨论。

## 微调对话的接续任务

环境及修复后 W0 基线已完成，现从任务选择和微调配置讨论接续。以下条目作为讨论与阅读建议，具体范围由用户决定。

目标是使用已有 nanoTabPFN W0，研究真实任务微调后的新任务学习及原有上下文学习能力变化。既定研究安排包括单任务微调和不同任务的连续微调；本次具体执行范围、顺序和配置须与用户确认。MEMIT 的正式方法实验仍属后续阶段。

新对话按以下顺序读取资料，无需依赖原对话记录：

1. [AGENTS.md](AGENTS.md)、[执行要求](docs/execution-agent-requirements.md)、本文件和[工作流程](workflow.md)的“微调与遗忘”“主控与执行对话”部分。
2. [研究约定](docs/research-agreement.md)、[实验方案](docs/experiment-plan.md)、[数据说明](dataset.md)、[评价规则](experiment/evaluation.md)。这些文件区分已确认条件和待讨论事项。
3. [实验结果](experiment/results.md)中的预训练完成、逐任务分析和 2026-11-27 修复记录；实际逐任务结果、诊断与曲线入口见下表及后文。阅读 [W0 登记](checkpoints/README.md)、[环境记录](environment/README.md)，检查本地实际文件。
4. 实现入口 [model.py](src/nanopretrain/model.py)、[training.py](src/nanopretrain/training.py)、[evaluation.py](src/nanopretrain/evaluation.py)、[real_data.py](src/nanopretrain/real_data.py)及[官方来源](复现/README.md)。现有本工作区实现主要覆盖预训练与评价，微调入口不能假定已经实现。历史微调资料按 [reference/README.md](reference/README.md) 指向读取，其设置不自动采用。

| 接续输入 | 本地位置 |
|---|---|
| 共同起点及权重身份 | `runs/pretrain-42-finite/` 下的 `W0.pt`、`W0.json` |
| 实际训练配置、完整生成器配置、执行源码 | `runs/pretrain-42-finite/` 下的 `config.yaml`、`generator.json`、`source.tar.gz`、`source_manifest.json` |
| 原 W0 逐任务、逐折成绩与预测 | `runs/pretrain-42-finite/final-evaluation/` 下的 `real38_tasks.csv`、`real38_folds.csv`、`real38/<task_id>/` |
| 已有曲线与效果分析 | `runs/pretrain-42-finite/` 下的 `figures/`、`review-20261126/`，详细解释见 `experiment/results.md` |
| 固定旧能力评价输入 | `DataSet/pretraining/test/`、`DataSet/real38/`；验证表单独位于 `DataSet/pretraining/validation/` |
| 参数记录修复与数值修复证据 | `runs/preprocessing-repair-20261127/`、`runs/bioresponse-audit-20261127/`、`runs/normalization-fix-20261127/` |

先向用户简要说明已经审阅的结果、W0 当前状态和待决定事项，再通过弹窗讨论关键选择。重点包括：重新选择的 5–6 项微调任务及其与旧评价任务的同源关系；用于参数更新、验证选择、最终测试的划分与每次前向的上下文/查询划分；更新哪些参数、优化器、学习率、有效批量、训练量和停止规则；单任务与连续微调的范围、任务顺序及重复种子；W0 基线验证和重新评价范围；远端资源。候选名单和预训练超参数均不能自动成为微调设置。依据需要说明任务目标、统计与计算含义及相关研究证据，不能只以“某篇文章或旧实验这样设置”为理由。

用户确认后，在明确范围内连续完成实现、检查、运行、评价与保存，不逐条询问常规操作。确认之前可以继续读取、审阅和准备不依赖选择的材料；补充推断实验、训练和新的研究条件须先确认。不得为了制造遗忘结论选择性删除原本表现较差的旧任务。

新工作修改相应的 `src/`、`scripts/`、`tests/`、`configs/` 及主要记录文件；新数据和运行使用独立的 `DataSet/`、`runs/` 子目录。保留原 W0、预训练配置、训练源码快照、原预测和修复证据。交付按照“操作 → 实际命令或关键代码 → 简短解释 → 实际结果”展示，直接给出训练曲线、新任务与旧任务的逐任务结果，保存配置、代码版本、划分、日志、权重和预测，更新对应记录与本文件。用户已授权可交付阶段完成后提交并推送；完成约定阶段后交回用户与主控审阅。

## W0 使用与归一化验证

现有 W0 保留为后续共同起点；目前没有证据要求因本次数值修复重新预训练。2026-12-04 本地重新核对文件 SHA-256，与下文登记一致。参数记录错误已证实不影响原预测和训练；第 34,000 步附近的 NaN/Inf 故障已证明未污染恢复检查点，相关证据见后文。

常量列归一化是单独的数值问题。已发现的 6 个异常折来自真实任务 CPU 诊断，不能据此声称 500,000 张训练表全部没有遇到同类情况。生成器清理整表常量列，但不排除仅在上下文中恒定的列；训练期间的发生率尚未核实。权重文件保持不变，也不等于训练过程完全不受此类问题影响。现阶段结论为保留 W0、验证修复后的实际表现，不擅自重新预训练。

当前代码的 `make_model` 已使用常量列修复，原正式预测使用修复前代码。2026-12-05 已完成同一 W0 在修复实现下的完整基线。后续 W0 与微调权重使用同一预测实现、相同评价上下文和查询记录，从 `runs/w0-normalized-20261205/` 的成绩计算变化。此次重新评价没有更新权重。

2026-12-04 按用户要求完成[官方论文结果核对](related_work/nanotabpfn-pretraining.md#2026-12-04-官方论文结果核对)。原文只评价抽样到 200 行的 diabetes、blood-transfusion-service-center、Amazon_employee_access 三项，官方末段 AUC 约为 0.82–0.83、0.67–0.68、0.55–0.56；本项目原 W0 为 0.832402、0.740041、0.584547。模型、上下文、划分、预处理和汇总方式不同，尚不能宣称完成官方性能复现。官方论文的“20 次重复”与固定代码的固定五折、多模型种子也有区别。该核对仅读取原文和已有结果，没有新增实验或推断授权。

同日完成[原作者公开权重可行性核查](related_work/nanotabpfn-pretraining.md#2026-12-04-原作者公开权重与评价开销)：TFM-Playground 的公开分类检查点可下载，实际为与本项目相同参数规模的六层十输出模型，SHA-256 为 `0458de6d75f3e02c72735e6e61d4cd9a0141041a4d09ce2f7a695b2d8d6eb0fc`。CPU 检查确认参数名称、形状全部匹配，参数有限，优化器记录处于评价状态；文件及检查记录在 `scratch/official-comparison-20261204/`。这是原作者团队公开的六层权重，不能视作原论文三层二分类实验权重。初次核查没有执行预测，后续授权与运行状态见本文件开头。

本次运行目录为 `runs/pretrain-42-finite`。50 万步完整恢复状态、W0、全部训练日志、验证记录、2,000 张停止确认表及全部评价产物已取回本地，备份 SHA-256 核验通过。评价输出为该目录下的 `final-evaluation`。训练和评价进程均已结束；接续检查实际产物与发布状态。

私有 [Release：nanotabpfn-w0-20261126](https://github.com/bread-lxy/tabular-forgetting/releases/tag/nanotabpfn-w0-20261126) 于 2026-11-26 初次发布 10 份附件，1,984,683,693 字节；服务器返回的大小和 SHA-256 全部与本地一致。2026-11-27 追加参数记录修正包及两份清单，共 13 份附件，发布核验已保存。本地原附件为 `runs/delivery-20261126/`，修正附件为 `runs/delivery-metadata-20261127/`；具体见[原清单](runs/delivery-20261126/manifest.json)、[原发布核验](runs/delivery-20261126/publication-audit.json)和[修正发布核验](runs/delivery-metadata-20261127/publication-audit.json)。仅从 Git 克隆无法取得被忽略的大文件；本地缺失时从 Release 恢复，解压原归档后应用参数修正包并核对哈希。Release 标签指向原附件清单提交 `e847c81e231f10a4037e6dfab99c877f6e8d14e7`，最新修复代码位于 `codex/pretrain-42` 分支。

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

正式训练所用实例为 `root@connect.westb.seetacloud.com:49115`，本机别名 `nano1`；项目根目录为 `/root/autodl-tmp/nanotabpfn-pretraining-20261125`。其历史验收为 RTX 4090 24GB、Ubuntu 22.04.5、Python 3.12.3，完整配置与环境记录保留。2026-11-27 连接不可用，本次未重试。2026-12-04 公开权重评价使用本文件开头的新实例，不依赖旧服务器。本地 `.venv-local` 保持 PyTorch `2.9.1+cpu`，取消的 `.venv-gpu` 已清理。2026-12-04 公开权重评价使用原归一化；2026-12-05 的修复后 W0 全量 GPU 评价已经完成，最新环境与结果见本文件开头。

已有审阅支持继续评估 W0 作为受控微调与遗忘比较的起点，不能据此宣称所有任务均已充分学习或训练达到最优。用户现已安排下一步微调对话，具体方案仍待确认。最终停止依据计算正确；最后 100,000 步的全局改善为 0.474%，MLP 因果分支仍改善 0.852%。原实现下，hiva_agnostic 差于上下文类别频率参照，KDD 多数折接近随机排序，Amazon 与 Diabetes130US 的排序能力弱，Bioresponse 有单折明显异常。修复后的新基线中，Bioresponse AUC 为 0.812915，KDD AUC 为 0.706316，MIC log loss 为 0.465470；KDD 和 MIC 的平衡准确率分别为 0.499983 和 0.233035。后续按新基线逐项判断已有能力，完整保留全部任务。

参数记录问题已经修复：`common.jsonable` 在一次序列化期间保留所登记对象，避免临时列表地址重用；参数记录采用 `schema_version=2` 并验证结构。全部 594 折仅更新 `preprocessing` 字段，原记录保留于 `runs/preprocessing-repair-20261127/originals/`，修复记录与文件哈希见[清单](runs/preprocessing-repair-20261127/manifest.json)。相关 9 项测试通过，没有训练或重新预测。已发布旧归档需配合本次修正附件使用，保留原始版本。

用户批准的本地数值诊断已完成全部 594 折：Bioresponse 异常折 D193 的 FP32 均值误差被 `1e-20` 除数放大，1,000 行常量上下文被归一化为 -100，准确常量统计应得到 0。MIC 的 5 个最差折也出现同类错误（KFK_BLOOD，中位数填补后为 1.4 或 1.8，错误归一化为 +100）。CPU 范围内共 6 折复现，所有非常量列在修正前后逐位一致。详见[数值诊断](experiment/results.md#2026-11-27-bioresponse-归一化数值诊断)及[实际结果](runs/bioresponse-audit-20261127/summary.json)。该错误与异常预测对应，恢复预测效果的程度尚未测量。

按用户最新要求，已在 [model.py](src/nanopretrain/model.py) 增加常量列的准确均值和零标准差处理，保留原 epsilon、截断范围、全部特征及线性层参数。官方 vendor 文件原样保留，参数名称、数量、初始数值和随机数状态均与官方构造一致。实际修复通过 [14 项测试](runs/normalization-fix-20261127/tests.xml)及[594 折检查](runs/normalization-fix-20261127/audit.json)，原权重、预测与汇总文件哈希均不变；修复源码身份为 `aaf2c3f9eb73c4a6e92edff8899eba3c89e1cc17111a0947e94465eb86f3a529`。评价入口新增预测源码身份检查，拒绝在原结果目录中混入修复后计算。

原八折对照建议已于 2026-12-05 取消；[原入口](runs/bioresponse-audit-20261127/verify_w0_predictions.py)和[当时计划](runs/bioresponse-audit-20261127/inference-plan.json)作为历史材料保留，未执行。用户选择的完整修复后 W0 基线已完成，后续微调直接使用该基线及同一预测实现。

参数修正包和两份清单已添加至原 Release，三份新增附件的服务器大小与 SHA-256 全部核对一致，下载说明已更新。完整原附件保留；新用户解压原归档后再应用 `preprocessing-correction-20261127.tar.gz`。发布证据见[publication-audit.json](runs/delivery-metadata-20261127/publication-audit.json)。

参数记录修复提交为 `bf95f62`，常量列修复及 CPU 核验提交为 `d08ec15`，均已推送。Release 说明已明确原成绩属于原实现、推断对照延期，并链接修复代码；回读核验见[发布记录](runs/normalization-fix-20261127/publication-audit.json)。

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

仓库为私有 [bread-lxy/tabular-forgetting](https://github.com/bread-lxy/tabular-forgetting)，当前分支 `codex/pretrain-42`。用户已授权各可交付阶段完成后提交并推送。预训练完成提交为 `e88bd1e`，独立评价完成提交为 `588adaa`，附件清单提交为 `e847c81`，修复和发布记录提交为 `bf95f62`、`d08ec15`、`87193e8`。大文件使用已发布的 Release 附件；Git 保存源码、配置、清单、核验结果和可读记录。环境与修复后基线已完成；接续从微调任务、划分和训练配置讨论开始。微调实验尚未启动。
