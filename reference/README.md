# 继承资料与历史证据

资料根目录：[原工作区](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting)。本页按研究问题提供具体入口；原文件、代码、数据和运行产物保持原位置。当前研究目标与条件见[研究约定](../docs/research-agreement.md)。

<a id="reading-rules"></a>
## 资料读取规则

开始任务时从对应主题读取必要资料，再查看其原始来源、实际代码和运行证据。记录所涉及的模型、数据、日期、采用状态和结论范围。历史规范中的执行要求、默认配置和待办属于其原工作区；当前任务遵循本工作区的 AGENTS.md、研究约定和用户最新指令。

来源核查保存在 [source-check.json](source-check.json)：记录原目录的全部 61 个一级入口、167 份关键文件的大小与 SHA-256，以及六项数据归档的检查。SHA-256 是根据文件内容计算的校验值，用于判断文件是否改变。文件版本以实际内容为依据，旧 Git 提交作为补充信息。[初始化核查](workspace-check.json)和[规划核查](planning-check-20261124.json)保留各自的检查范围与当时版本；MEMIT 探索资料的定位修订、当前链接及原文件保护检查见[定位核查](memit-status-check-20261124.json)。

本页集中维护外部路径，其他主题文档通过本页访问详细资料。原目录移动或文件更新时，先核查新的实际位置和版本，再更新本页及核查记录。远端历史记录的实时状态在相应运行任务开始时确认。

## 2026-11-24 用户资料

四份近期笔记的原路径、大小和 SHA-256 见[附件登记](inputs-20261124.json)。[规划资料与依据](../related_work/planning-notes-20261124.md)提供逐份阅读入口，整理模型、数据、指标和 MEMIT 的来源与采用条件。当前决定进入[研究约定](../docs/research-agreement.md)，整体建议进入[实验方案](../docs/experiment-plan.md)。

<a id="pretraining"></a>
## nanoTabPFN 与预训练

| 资料 | 作用与身份 |
|---|---|
| [nanoTabPFN 调研 B011](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/brainstorm.md#b011-nanotabpfn-预训练调研与配置选择) | 三组公开配置、代表性来源、生成器与训练接口、优化器状态、评价和候选方案；2026-11-23 的调研与讨论记录 |
| [预训练配置文献表](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/related_work/pretraining-configs-20261121.csv)及[文献说明](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/related_work/README.md) | 多篇表格模型论文的训练量、批量、优化设置、发表记录和来源缺口；按原检索日期使用 |
| [历史官方比较资料](C:/Users/lixue/Documents/Codex/2026-10-13/acl-icml-pfn-tabpfn-pfn-pinn-4/outputs/modded-nanotabpfn-online-20261105/official-comparison-research.md) | 原 nanoTabPFN、竞速实现和原运行的差异核查 |
| [原预训练代码](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/reference/train_prior.py)、[实际运行脚本](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/train_prior_local.py)、[模型模块](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/pfn_core.py) | modded-nanoTabPFN 的历史实现，用于查明旧结果的产生方式；训练脚本含顶层执行流程，阅读时使用文本 |
| [原配置](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/reference/pretraining-config.json)、[元数据](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/reference/metadata.json)、[训练摘要](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/reference/results/summary.json)、[训练曲线数据](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/reference/results/training-history-80-evaluations.csv) | 历史预训练的实际设置、权重状态、预算与过程成绩 |
| [旧 W0 说明](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/checkpoints/w0/README.md)、[推理权重](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/checkpoints/w0/inference-last.pth)、[训练恢复文件](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/checkpoints/w0/training-last.pth) | 原模型的 8000 步成果；保持原模型身份 |

接续配置讨论时先阅读本工作区的[预训练资料](../related_work/nanotabpfn-pretraining.md)，再读取 B011 和选定来源的固定版本代码。

<a id="data"></a>
## 六项数据与输入归档

| 资料 | 作用与读取位置 |
|---|---|
| [完整数据记录](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/dataset.md) | 来源、字段、标签、重复、分组、处理、划分、抽样、来源缺口及实际位置 |
| [数据目录说明](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/DataSet/README.md)、[探索结果](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/DataSet/exploration/2026-11-06) | 目录职责、逐项统计、字段与原始记录示例 |
| [UCI 来源笔记](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/related_work/data-exploration-uci-sources.md)、[T-Finance 与 VOCS 来源笔记](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/related_work/data-exploration-tfinance-vocs-sources.md)、[早期数据核查](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/docs/method-research/data-scope.md) | 来源版本、标签差异、记录单位和证据缺口 |
| [整理代码](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/DataSet/prepare_features.py)、[固定划分](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/DataSet/split_fixed.py)、[内外层划分](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/DataSet/split_nested.py)、[抽样代码](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/DataSet/prepare_sampling.py) | 历史数据处理实现；采用前检查其具体数据与路径假设 |
| [整理核验](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/DataSet/preparation-check-2026-11-06.json)、[划分核验](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/DataSet/split-check-2026-11-06.json)、[抽样核验](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/DataSet/sampling-check-2026-11-06.json) | 当时生成版本、输入输出、数量、校验值与检查；抽样脚本后来简化过，历史代码哈希对应生成版本 |
| [划分数量表](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/DataSet/split-counts-2026-11-06)、[抽样数量表](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/DataSet/sampling-counts-2026-11-06) | 六项任务逐类、逐折、各档位及上下文数量 |
| [六项输入归档](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/memit-inputs-20261123/six-task-inputs.tar.gz)、[已展开输入](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/memit-inputs-20261123/DataSet) | 262 份历史训练输入，包含 prepared、schema、splits 和 sampling；可按需读取或恢复 |
| [输入逐文件清单](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/memit-inputs-20261123/input-verification.json)、[原复核程序](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/memit-inputs-20261123/verify_inputs.py) | 归档与成员的内容校验值；2026-11-24 已重新核对归档及全部成员 |
| [T-Finance 传输记录](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/DataSet/tfinance-transfer-2026-11-06.json)、[读取程序](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/DataSet/explore_tfinance.py)、[DGL 依赖](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/DataSet/requirements-dgl.txt) | 原图文件身份及提取属性、标签的环境和代码 |

输入归档大小为 5,502,437 字节，SHA-256 为 89e41e32b04157d7986132113704cf0396f3b639256735ea4085c9674fcdd0c6。原恢复记录比较了 176 份训练清单涉及的 160 个不同输入文件；本次重新核对的范围为归档及其中全部 262 个文件。

数据选择和正式接入时的记录位置为 [dataset.md](../dataset.md)。

<a id="data-candidates"></a>
## 微调文献与候选数据

| 资料 | 可回答的问题 |
|---|---|
| [微调数据候选目录](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/related_work/finetuning-dataset-catalog.csv)、[来源说明](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/related_work/finetuning-dataset-sources.md) | 30 项来源的目标、记录单位、规模、原划分、同源关系和接入条件 |
| [微调与遗忘文献笔记](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/related_work/finetuning-and-forgetting.md) | 九项研究的新任务选择、学习率与模型选择、旧能力定义，以及与旧实验的对应关系 |
| [更早的研究来源索引](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/docs/research-handoff/03-research-source-index.md) | 应用论文、基准和来源去重材料的进一步入口 |

<a id="evaluation"></a>
## 旧能力与配对评价

| 资料 | 可回答的问题 |
|---|---|
| [合成预训练能力保留笔记](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/related_work/synthetic-pretraining-retention.md) | 独立合成任务、逐表损失与测试规模的文献依据 |
| [B009 评价设想](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/brainstorm.md#b009-预训练能力与跨表泛化的配对评价) | 原生成分布、历史真实表和独立真实任务的角色；具体生成器、数量及筛选属于原建议 |
| [旧 38 项任务清单](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/reference/tasks.csv)、[缓存归档](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/memit-study-20261123/public-old38-cache.tar.gz)、[缓存检查](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/memit-study-20261123/public-cache-check.json) | 数据身份、已保存的缓存和历史核验 |
| [原评价规则](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/experiment/evaluation.md)、[独立评价入口](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/evaluate.py)、[领域评价入口](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/evaluate_domain.py) | 原模型的预处理、预测上下文、权重加载、指标与选步流程 |
| [四组结果比较工具](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/compare_evaluations.py)、[对应测试](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/tests/test_compare_evaluations.py) | 任务身份配对、重复和缺失结果、非有限数值、指标方向的检查经验 |
| [独立复评](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/reuse-evaluation/auc.csv)、[最新 W0 复测](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/memit-study-20261123/runs/w0-recheck/auc.csv) | 原模型历史逐任务结果及独立加载一致性证据 |

历史真实任务在预训练过程中被反复评价，其使用情况应进入数据用途说明。新研究的评价对象与独立性见[评价规则](../experiment/evaluation.md)。

<a id="memit"></a>
## MEMIT 初步探索资料

2026-11-23 的末层尝试及其实现、配置、推导、分析报告和论文草稿均为初步探索。材料中的设置、方法、研究思路、评价判据和结论仅供回顾与讨论，后续采用须由用户针对具体任务明确决定。程序运行完成、核验通过和报告生成不计入本工作区的正式阶段进度。当时授权仅适用于该次尝试。原工作区的最新定位见[探索归档说明](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/memit-study-20261123/README.md)和[探索草稿说明](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/paper/README.md)。

| 资料 | 作用与适用条件 |
|---|---|
| [B010 探索推导](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/brainstorm.md#b010-表格查询表示的-memit-保护项探索记录) | 该次尝试中关于旧键二阶矩、查询行读出、偏置、表示变化与排序的推导；依据当时模型 |
| [MEMIT 原方法入口](https://memit.baulab.info/)、[原工作区文献入口](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/related_work/README.md) | 原方法论文、代码以及相关持续学习和二次保护文献 |
| [保护项实现](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/memit_protection.py)、[统计量估计](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/collect_memit_moments.py)、[选择规则](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/memit_selection.py)、[训练接入](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/train_domain.py) | 原模型末层保护、仿射统计量、权重选择和训练循环的实际实现 |
| [保护项测试](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/tests/test_memit_protection.py)、[选择测试](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/tests/test_memit_selection.py)、[完整测试目录](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/tests) | 代数一致性、梯度、选择与结果分析检查 |
| [探索配置](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/experiment/configs/memit-comparison.json)、[探索运行入口](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/run_memit_study.py)、[探索方向对照入口](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/run_memit_direction_control.py) | 该次尝试使用的任务、种子、强度、选步及矩阵对照设置，用于追溯实际运行 |
| [探索比较表](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/memit-study-20261123/runs/comparison/analysis/contrasts.csv)、[探索固定条件比较表](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/memit-study-20261123/runs/direction-control/analysis/contrasts.csv) | 该次尝试记录的新旧任务数值、区间及条件差异 |
| [真实任务机制比较](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/memit-study-20261123/runs/direction-control/mechanism-summary/contrasts.csv)、[历史权重核查](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/memit-archive-audit-20261123/decoder-only.csv) | 表示变化、概率与排序，以及仅更新解码器时的旧能力变化 |
| [探索运行与分析全文](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/experiment/results.md#memit-末层保护探索记录)、[探索评价方式](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/experiment/evaluation.md#末层保护探索尝试的配对评价) | 该次尝试的观察、推导、核验及当时的解释和评价设置 |

“旧键二阶矩”保存模型内部输入向量各坐标乘积的平均值，该次探索的保护项用它衡量参数变化对旧表示的影响。当时只更新末层 linear2 的权重和偏置，并固定解码器；模型沿特征列平均读出。这些描述用于说明该次尝试的实现条件。

探索记录中，按验证收益匹配的真实行级矩阵相对同谱置换的六领域平均旧 AUC 差为 +0.000412，配对区间为 [0.000053, 0.000965]，新 AUC 差为 −0.000334。固定强度与步数时旧 AUC 差为 +0.000425，区间为 [−0.000060, 0.001071]。原记录将主要差异归于 MAGIC，并讨论了表示变化与排序的关系；这些属于该次探索中的观察和解释。各领域及其他对照的完整数值保留在原表中。

<a id="historical-results"></a>
## 历史运行与探索产物

本节资料来自 modded-nanoTabPFN 探索工作区。MEMIT 尝试及配套报告的定位见上节；归档中的完成标记与核验状态仅描述当时的程序运行和文件检查。

| 实验材料 | 主要入口 |
|---|---|
| 预训练与复用验证 | [原结果摘要](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/reference/results/summary.json)、[验证说明](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/VALIDATION.md)、[复用检查目录](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/reuse-check) |
| MAGIC 首项微调 | [运行目录](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/magic-full-100pct-seed11-20261106-run01)、[原实验记录](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/experiment/results.md) |
| 六项基础微调 | [六项结果表](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/stage3-full-seed11-20261107-run01/six-task-results.csv)、[逐折结果](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/stage3-full-seed11-20261107-run01/per-fold-results.csv)、[完整运行](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/stage3-full-seed11-20261107-run01) |
| 方法比较与原条件尝试 | [方法结果表](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/stage4-methods-seed11-20261107-run01/method-results.csv)、[运行清单](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/stage4-methods-seed11-20261107-run01/inventory.json)、[原条件运行](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/stage4-conditions-20261107-run01)、[外部过程权重](D:/modded-nanotabpfn-forgetting/stage4-artifacts) |
| 综合分析 | [分析目录](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/stage5-analysis-20261108)、[分析代码](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/analyze_stage5.py)、[完整结果记录](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/experiment/results.md) |
| MEMIT 末层保护的初步尝试 | [探索归档说明](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/memit-study-20261123/README.md)、[探索运行目录](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/memit-study-20261123)、[归档与复算核验](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/memit-study-20261123/verified-archives.json)、[探索 W0 预测检查](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/memit-study-20261123/new-w0-recheck.json) |
| 历史问题和采用决定 | [原 brainstorm](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/brainstorm.md)、[原交接](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/handoff.md)、[原研究约定](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/docs/research-agreement.md)、[原实验方案](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/docs/experiment-plan.md) |

原 W0 的旧 38 项平均 AUC 为 0.809544046782699。六项基础微调记录显示新任务平均表现均提高、五项旧平均下降，Dermatology 的新旧平均同时提高；小数据还存在明显折间差异。历史方法比较和 MEMIT 初步尝试的起点、更新范围及选择规则各有区别，具体条件随记录一起读取。

MEMIT 初步尝试的四份证据归档共 884,357,774 字节，逐文件指纹和恢复说明见[探索证据索引](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/memit-study-20261123/evidence-index)、[恢复说明](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/memit-study-20261123/evidence-index/restore-summary.txt)。恢复该次尝试时需配合源代码、输入、公共缓存和原 W0；所选末层检查点只保存变化的权重与偏置。原记录中的绝对路径参与校验，保留原文件内容。未选择的优化器状态和逐步权重不包含在这四份证据归档中。

<a id="environment-history"></a>
## 环境与恢复资料

| 资料 | 内容 |
|---|---|
| [当前环境索引](../environment/README.md) | 不同日期的远端端口、目录与正式运行前核查 |
| [原环境目录](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/environment)、[环境检查](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/DataSet/environment-check-2026-11-06.json)、[最新运行环境](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs/memit-study-20261123/runtime-verification.json) | 历史解释器、依赖、GPU、缓存和连接记录 |
| [原环境入口](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/env.sh)、[依赖声明](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/pyproject.toml)、[锁定依赖](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/uv.lock)、[Python 版本文件](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/.python-version) | 原实验环境的路径与版本，采用新环境时核查兼容性 |
| [原训练交接](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/TRAINING_HANDOFF.md)、[原操作记录](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/OPERATIONS.md)、[工作区检查](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/docs/workspace-setup.md) | 旧环境复用、保存恢复、资产来源及历史路径 |
| [DGL 环境记录](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/DataSet/exploration/2026-11-06/dgl-environment.txt)、[依赖变更记录](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/DataSet/cloudpickle-install-2026-11-06.json) | 数据读取专用环境及已发生的依赖变化 |

<a id="workflow-history"></a>
## 工作流程、草稿与汇报资料

| 资料 | 读取用途 |
|---|---|
| [原协作约定](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/AGENTS.md)、[原工作流程](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/workflow.md)、[原执行要求](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/docs/execution-agent-requirements.md) | 查阅协作经验与当时约定；当前规则见本工作区入口 |
| [可复用流程说明](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/reusable-workflows/research-project-workflow/README.md)、[流程模板](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/reusable-workflows/research-project-workflow/assets/project) | 文档职责、阶段交付、执行与审查方式 |
| [方法调研索引](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/docs/method-research/README.md)、[原 program](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/program.md) | autoresearch、Agentic Scientist、AIDE 等组织方法的历史调查与建议 |
| [探索草稿用途说明](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/paper/README.md)、[探索 PDF](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/paper/main.pdf)、[探索 Word](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/paper/表格基础模型适配中的遗忘与纠错.docx)、[探索源码包](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/paper/tabular-forgetting-source.zip) | LaTeX、PDF、Word 和源码包均属于初步探索写作，包含当时的推导、观察与设想；报告生成不代表正式实验、论文研究阶段或结论已完成 |
| [实验室汇报材料](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/presentations/lab-update-20261108) | 既有模型、数据、评价与实验图表的可编辑材料 |

<a id="earlier-research"></a>
## 更早的研究资料

[原研究来源索引](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/docs/research-handoff/03-research-source-index.md)继续连接 LimiX 应用研究、领域任务、通用基准、配对评价及论文来源。[原交接目录](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/docs/research-handoff)保存当时需求、模型和环境证据。

更早工作区位于 [acl-icml-pfn-tabpfn-pfn-pinn-4](C:/Users/lixue/Documents/Codex/2026-10-13/acl-icml-pfn-tabpfn-pfn-pinn-4)。其中[预训练交付目录](C:/Users/lixue/Documents/Codex/2026-10-13/acl-icml-pfn-tabpfn-pfn-pinn-4/outputs/modded-nanotabpfn-online-20261105)保留报告和原始备份，来源索引中的其他入口按具体问题读取。本次检查本地引用是否存在，原调查的外部事实保持其检索时间。

<a id="coverage"></a>
## 原目录覆盖与代码分类

| 原一级目录 | 访问入口及本次处理 |
|---|---|
| DataSet | [数据目录](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/DataSet)，由数据主题索引读取 |
| docs | [历史文档](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/docs)，研究条件、来源和历史交接按问题查阅 |
| related_work | [原文献目录](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/related_work)，全部笔记与目录保留 |
| reference、checkpoints、复现 | [参考数据](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/reference)、[历史权重](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/checkpoints)、[历史复现](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/复现)，保留原基座身份 |
| experiment、runs、tests | [历史实验](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/experiment)、[全部运行](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/runs)、[测试](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/tests)，保留原始结果和实现证据 |
| environment | [环境目录](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/environment)，按时间区分资源记录 |
| paper、presentations | [草稿](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/paper)、[汇报](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/presentations)，按内容查阅 |
| reusable-workflows | [流程资料](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/reusable-workflows)，模板与验证材料保留原处 |
| .git、__pycache__、.playwright-mcp | 原仓库元数据和临时文件保留原处，本次未遍历其内容 |

根目录的全部文件名和内容校验值保存在 source-check.json。代码按用途读取：

- 模型、预训练和独立评价：pfn_core.py、train_prior_local.py、inspect_checkpoint.py、prepare_eval_data.py、evaluate.py。
- 领域适配和结果核验：train_domain.py、evaluate_domain.py、verify_domain.py、run_stage3.py、run_stage4.py、plot_domain_results.py、compare_evaluations.py、analyze_stage5.py。
- MEMIT 初步尝试的统计量、训练与选择：collect_memit_moments.py、memit_protection.py、memit_selection.py、run_memit_study.py、run_memit_backfill.py、run_memit_direction_control.py。
- MEMIT 初步尝试的评价与分析：evaluate_memit_study.py、evaluate_memit_mechanism.py、evaluate_memit_ranking.py、evaluate_memit_real_geometry.py、analyze_memit_study.py、analyze_memit_direction_control.py、summarize_memit_mechanism.py、summarize_memit_direction_mechanism.py、summarize_memit_real_rank.py、plot_memit_results.py。
- 根目录文档、环境文件、LICENSE 和忽略规则保留原处，分别由本页的历史规范、结果与环境入口访问。

上述名称均相对于本页开头的原资料根目录。实际采用某项代码时读取其完整依赖与模型假设，保留来源及修改差异。
