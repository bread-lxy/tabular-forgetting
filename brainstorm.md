# 研究问题与待决定事项

本文件保存当前问题、来源与采用状态。已确认条件见[研究约定](docs/research-agreement.md)，实际结果见[实验记录](experiment/results.md)。

<a id="pretraining"></a>
## nanoTabPFN 预训练配置

2026-11-25 配置已确认并获实施授权：采用固定版本的六层十输出 nanoTabPFN、TabICL v1 mix_scm、有效批量 1、AdamWScheduleFree 及固定验证集选择 W0。具体条件见[研究约定](docs/research-agreement.md)与 [pretrain.yaml](configs/pretrain.yaml)。批量 8 比较、固定 250,000 步结束及早期的大型合成评价配额均不执行。来源与依据见[预训练调研](related_work/nanotabpfn-pretraining.md)。

<a id="forgetting"></a>
## 数据与遗忘评价

首批 5–6 项微调任务全部重新选择，名单待讨论。旧能力主要评价采用独立合成测试和历史 38 项。已确认划分、权重选择和前后比较规则见[评价规则](experiment/evaluation.md)。

历史 38 项已确认二分类 ROC-AUC、多分类 log loss，独立合成测试固定 1,000 张表。具体划分、预处理和汇总见评价规则。微调与连续微调安排由用户在后续任务中确定。

<a id="memit"></a>
## MEMIT 方法与原理

研究方向已确定，具体方法与实验安排待讨论。用户希望借鉴 MEMIT 对旧知识的保护思想，合理迁移到表格模型，研究方法效果与原因。

2026-11-23 的推导、代码、观察和报告见[初步探索资料](reference/README.md#memit)，具体采用由用户针对任务决定。

<a id="resources"></a>
## 计算资源与运行安排

本次使用新实例，不连接历史服务器。本地完成部署材料和 CPU 检查，新实例建立后安装、测量显存和速度并进行 GPU 验收。实际状态见[环境记录](environment/README.md)和交接。

## 模型迁移与资料共享

用户希望后续使用 LimiX、TabPFN、TabICL 等公开权重开展微调与方法迁移，按需要拓展任务类型，具体版本和范围待讨论。

GitHub 仓库设置与首次提交安排已写入[研究约定](docs/research-agreement.md)，资产发布方式见[工作流程](workflow.md#artifact-sharing)。后续每次 Release 的具体内容与共享许可按相应资产讨论。
