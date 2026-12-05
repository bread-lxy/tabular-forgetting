# 官方实现资料

nanoTabPFN 官方来源为 [automl/nanoTabPFN](https://github.com/automl/nanoTabPFN)，已有版本与配置见[预训练资料](../related_work/nanotabpfn-pretraining.md)。

本次固定 nanoTabPFN 提交 `6071eec58a1a3225854480125001d5a62e279f6d`，模型源码逐字节保留在 [model.py](../src/nanopretrain/vendor/nanotabpfn/model.py)。TabICL v1 固定提交为 `c4cd0d02feef7a8440bd7f656aa8f356a6ce0982`，官方 prior 文件保存在 [tabicl_prior](../src/nanopretrain/vendor/tabicl_prior/)。资源修改将树模型内部 `n_jobs=-1` 改为 `n_jobs=1`，差异见 [patch](../src/nanopretrain/vendor/tabicl_prior/resource_threads.patch)。

两项实现分别保留 Apache 2.0 与 BSD 3-Clause 许可证。来源、提交、原始与本地文件 SHA-256 见 [sources.json](../src/nanopretrain/vendor/sources.json)。[获取脚本](../scripts/fetch_sources.py)可重新下载固定公开来源并核对，不覆盖不同内容的本地文件。

[prior.py](../src/nanopretrain/prior.py)调用官方采样、生成、转换与有效性检查，处理参数名称映射、种子、记录和并行顺序。测试核对 MLP 与 Tree 两个分支在相同随机状态下与官方生成路径结果一致。

2026-11-25，适配层按用户确认增加有限值检查：官方类别检查之后，含 NaN/Inf 的候选返回原有生成循环，保留已抽取参数并记录重新生成信息。故障来自官方 MLP 指数激活使用 FP32 计算时发生数值溢出；官方激活函数源码保持原内容。修复提交为 `a5a7277323587bbdc769a54b37136563739f3ab3`，实际恢复与数值验证见[实验记录](../experiment/results.md)。

2026-11-27，本地 [model.py](../src/nanopretrain/model.py) 增加精确常量上下文列的归一化修复：均值使用列内实际常量，标准差取零，保留官方 epsilon 和截断；非常量列计算不变。适配层复用官方特征编码器的线性层，官方 vendor 文件及参数名称保持不变。修复经过 14 项 CPU 测试及 594 折数值检查；原 W0 与正式预测保留，尚未执行修复后的 W0 推断。完整证据和授权范围见[修复记录](../experiment/results.md#2026-11-27-常量列归一化修复)。

2026-12-05，常量列修复后的 W0 已完成全量 GPU 预测：1,000 张合成表与 38 项、594 折均完成，W0 权重未更新。源码快照的 57 个文件与提交 `f772456` 全部一致，官方 vendor 继续保持原版本。新基线、原结果比较与核验见[修复后的 W0 基线](../experiment/results.md#2026-12-05-修复后的-w0-基线)。

实际结果见[实验记录](../experiment/results.md)，权重位置见[权重目录](../checkpoints/README.md)。当前任务以 [handoff.md](../handoff.md)为准。
