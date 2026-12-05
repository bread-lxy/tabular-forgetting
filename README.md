# nanoTabPFN 预训练、微调与遗忘研究

本工作区使用 nanoTabPFN 开展预训练和领域微调，检验新任务学习与已有能力变化，在可靠的遗忘现象基础上研究 MEMIT 方法。MEMIT 是一种模型权重编辑方法，其在本项目中的具体用法由研究设计确定。

接续阅读：[项目约定](AGENTS.md) → [当前进度](handoff.md) → [工作流程](workflow.md)中的对应阶段。当前进度统一在 handoff.md 维护。

## GitHub 仓库

项目仓库为个人账号下的私有仓库 [bread-lxy/tabular-forgetting](https://github.com/bread-lxy/tabular-forgetting)，用于管理代码、配置和实验记录。[正式 W0 Release](https://github.com/bread-lxy/tabular-forgetting/releases/tag/nanotabpfn-w0-20261126) 保存权重、固定数据、完整训练与评价产物；[权重登记](checkpoints/README.md)和[附件清单](runs/delivery-20261126/manifest.json)提供身份与文件哈希。仓库设置与提交安排见[研究约定](docs/research-agreement.md)，实际同步状态见[当前进度](handoff.md)，资产发布方式见[工作流程](workflow.md#artifact-sharing)。

## 文档导航

| 需要查看的内容 | 入口 |
|---|---|
| 已确认条件与研究设计 | [研究约定](docs/research-agreement.md)、[实验方案](docs/experiment-plan.md) |
| 主控交接、任务范围与交付审阅 | [协作流程](workflow.md#task-handoff) |
| 实际操作与交付要求 | [执行要求](docs/execution-agent-requirements.md) |
| 数据来源、候选数据与现有划分资料 | [数据说明](dataset.md)、[数据目录](DataSet/README.md) |
| nanoTabPFN 预训练调研与其他文献 | [文献入口](related_work/README.md)、[预训练资料](related_work/nanotabpfn-pretraining.md) |
| 本轮四份用户笔记与研究依据 | [规划资料](related_work/planning-notes-20261124.md)、[附件登记](reference/inputs-20261124.json) |
| 官方代码来源 | [实现资料](复现/README.md) |
| 评价与实验结果 | [实验入口](experiment/README.md)、[评价规则](experiment/evaluation.md)、[结果记录](experiment/results.md) |
| 微调前的修复后 W0 基线 | [产物说明](runs/w0-normalized-20261205/artifact-README.md)、[逐任务结果](runs/w0-normalized-20261205/real38_tasks.csv) |
| 问题、建议及采用决定 | [研究问题](brainstorm.md) |
| 继承资料、历史代码与原始证据 | [资源索引](reference/README.md) |
| 文档与资料的检查结果 | [初始化核查](reference/workspace-check.json)、[规划核查](reference/planning-check-20261124.json) |
| 环境与计算资源 | [环境记录](environment/README.md) |
| 新运行与权重的保存方式 | [运行目录](runs/README.md)、[权重目录](checkpoints/README.md) |
| GitHub 与 Releases 使用约定 | [资产共享方式](workflow.md#artifact-sharing) |

## 预训练实现入口

已确认配置保存在 [configs/pretrain.yaml](configs/pretrain.yaml)，实现入口为 `python -m nanopretrain.cli --help`。新实例安装、固定评价数据准备、运行验收、训练恢复和最终评价命令统一见[环境说明](environment/README.md#本次新实例部署)。当前实际完成程度见 [handoff.md](handoff.md)。

## 资料读取

本地工作区为 `C:/Users/lixue/Documents/ChatGPT/nanotabpfn`。原工作区的资料保持原路径，由资源索引按问题指向具体文件。开始一项任务时，先从对应主题入口读取已有资料，再检查其模型、数据版本、日期和采用状态。

当前研究条件以研究约定及用户后续确认的配置为准。历史资料保存原项目事实；当前文档与历史资料的具体职责见[资源索引](reference/README.md#reading-rules)。

前期 MEMIT 尝试及报告统一作为[初步探索资料](reference/README.md#memit)保存，正式方法实验尚未启动。探索材料的具体采用与正式阶段推进由用户针对后续任务决定。
