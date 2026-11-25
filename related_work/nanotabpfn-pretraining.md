# nanoTabPFN 预训练资料

本页整理 2026-11-23 的已有配置调研记录。完整来源、参数和待核实问题见[原 B011 记录](C:/Users/lixue/Documents/ChatGPT/modded-nanotabpfn-forgetting/brainstorm.md#b011-nanotabpfn-预训练调研与配置选择)。下表参数保留原核查日期，正式采用时核对固定版本和运行条件。

2026-11-25 已完成预训练讨论，采用条件见[研究约定](../docs/research-agreement.md)和[执行配置](../configs/pretrain.yaml)。下文的公开配置表保留为历史调研材料。四份用户笔记与此前论文核查见[规划资料](planning-notes-20261124.md)。

## 本次采用原则与实现

批量影响梯度估计、每次更新使用的任务数及计算成本；训练量同时记录更新次数和已见任务数。验证集负责选择检查点，测试集留至选择完成后评价。有限验证样本与反复选择会影响验证误差估计，因此保存选择过程及独立测试用途。方法依据包括 [Google Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook)、[McCandlish 等的批量研究](https://arxiv.org/abs/1812.06162)、[Cawley 与 Talbot 的模型选择研究](https://jmlr.org/papers/v11/cawley10a.html)。这些资料不规定本项目的唯一最优数值。

本项目经讨论采用批量 1、固定验证/测试各 1,000 张、每 10,000 步验证，以及 100,000 步窗口内的累计改善与实际端点配对误差条件。W0 选取固定验证最佳检查点。窗口和阈值作为本研究确认的操作规则记录，具体算法见[评价规则](../experiment/evaluation.md)。

ScheduleFree 的权重状态按[官方说明](https://github.com/facebookresearch/schedule_free)切换。BF16 使用 [PyTorch 2.9.1 AMP](https://github.com/pytorch/pytorch/blob/v2.9.1/docs/source/amp.md)，损失计算显式使用 FP32。固定源码与资源补丁见[来源清单](../src/nanopretrain/vendor/sources.json)，实际检查见实验记录。

## 公开配置来源

| 已有调研中的配置 | 模型与数据摘要 | 固定来源 |
|---|---|---|
| 原作者三层二分类 | 3 层、嵌入 96、4 个注意力头、前馈宽度 192；每表 150 行和 5 个特征；实际读取 8 万张表，批量 32、2,500 步 | [训练入口 6071eec](https://github.com/automl/nanoTabPFN/blob/6071eec58a1a3225854480125001d5a62e279f6d/train.py)、[论文复现笔记本](https://github.com/automl/nanoTabPFN/blob/6071eec58a1a3225854480125001d5a62e279f6d/experiment.ipynb) |
| speedrun 加速改动前的六层八分类基线 | 6 层、嵌入 192、6 个注意力头、前馈宽度 768；静态表库含 25.6 万张表，每表 1,000 行、最多 20 个特征和 8 类 | [固定基线代码与日志](https://github.com/borawhocodess/modded-nanotabpfn/blob/1821ca1e30c5ea0b2305fb942fbb1265ca1af75e/records/20260131baseline/260205-223919-fad38238-baseline-log.txt) |
| 《Is One Layer Enough?》的六层十分类 | 6 层、嵌入 192、前馈宽度 768；2–30 个特征、最多 10 类和 1,024 行；10,000 步，有效批量 512 | [论文](https://arxiv.org/html/2605.06510v1)、[作者配置 a1b8217](https://github.com/automl/TFM-Playground/blob/a1b821734d092f78fe711a66d818c76157de7849/tfmplayground/configs/models.py) |

这些配置提供来源和计算规模参考，正式采用值在[研究约定](../docs/research-agreement.md)及实验配置中记录。原作者二分类配置与多分类任务的接口关系需要核查。已有调研尚未核实第三项具体运行的完整优化器类别、精度和训练种子。

## 生成数据与批量

已有调研读取了 TabICL 固定提交 c4cd0d02feef7a8440bd7f656aa8f356a6ce0982 的[生成器](https://github.com/soda-inria/tabicl/blob/c4cd0d02feef7a8440bd7f656aa8f356a6ce0982/src/tabicl/prior/dataset.py)及[生成与保存入口](https://github.com/soda-inria/tabicl/blob/c4cd0d02feef7a8440bd7f656aa8f356a6ce0982/src/tabicl/prior/genload.py)，包括在线生成和预先保存两种方式。公开 HDF5 表库的完整生成配置和随机种子仍有缺口。

该版本保存的数据包含实际特征数、表长和上下文分界。接入 nanoTabPFN 时需要核对字段和组批方式。已有调研指出原读取器采用批内首张表的 single_eval_pos 作为整批分界；使用不同分界的生成表时，需检查这一假设并讨论相应适配。

批量同时影响一次更新平均多少任务的梯度及实际更新次数。记录生成批量、前向批量、梯度累积和有效批量。上下文比例还需结合绝对行数，说明模型可见多少带标签记录以及多少查询提供训练损失。

## 权重状态与预测路径

Schedule-Free AdamW 的训练和评价使用不同的权重状态。本次已确认采用 AdamWScheduleFree 1.4.1，推理权重保存评价状态，完整恢复文件同时保存训练权重与优化器状态。

原版 nanoTabPFN 的预测从查询行的标签位置读取表示；末层 linear2、残差和 LayerNorm 的关系会影响表示保护方法。LayerNorm 按样本内部的特征统计量进行归一化。实现 MEMIT 相关方法时，需要沿选定版本的真实预测路径核查统计量、受保护参数和输出变化，来源为[官方模型代码](https://github.com/automl/nanoTabPFN/blob/6071eec58a1a3225854480125001d5a62e279f6d/model.py)及原 B011 讨论。

## 配置讨论入口

具体待决定问题见[预训练研究问题](../brainstorm.md#pretraining)。讨论时读取原 B011、所选固定版本的代码及[预训练文献表](../reference/README.md#pretraining)，说明配置的来源、影响与尚缺信息。实际训练情况进入[实验记录](../experiment/results.md)。
