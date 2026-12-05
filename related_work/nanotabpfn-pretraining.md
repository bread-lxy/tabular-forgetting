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

## 2026-12-04 官方论文结果核对

本次读取 [nanoTabPFN 论文 v2](https://arxiv.org/abs/2511.03634v2) 的第 4 节、附录 A/B 及图 4/5，并检查固定提交 `6071eec58a1a3225854480125001d5a62e279f6d` 的 [experiment.ipynb](https://github.com/automl/nanoTabPFN/blob/6071eec58a1a3225854480125001d5a62e279f6d/experiment.ipynb) 和 [train.py](https://github.com/automl/nanoTabPFN/blob/6071eec58a1a3225854480125001d5a62e279f6d/train.py)。只比较既有结果，没有训练、重新预测或使用 GPU。

| 比较对象 | 官方实验 | 当前 W0 |
|---|---|---|
| 模型规模 | 3 层，嵌入 96，4 头，前馈 192，2 输出 | 6 层，嵌入 192，6 头，前馈 768，10 输出；沿用官方主体实现 |
| 合成训练表 | 80,000 张，150 行、5 特征、二分类，预先生成 | 500,000 张有效表，1,024 行、请求 2–100 特征、最多 10 类，在线生成 |
| 优化 | AdamWScheduleFree，学习率 0.004，批量 32，2,500 次更新 | 同类优化器，学习率 0.0001，批量 1，500,000 次更新 |
| 真实评价范围 | TabArena 中筛选的 3 项二分类，每项抽取 200 行，特征数不超过 10，无缺失值；代码另要求少数类占比至少 2.5% | 38 项：30 项二分类、8 项多分类；保留全部查询及特征，包含缺失和高维输入 |
| 上下文与查询 | 五折，每折 160 行上下文、40 行查询 | 官方三折；上下文最多 1,000 行，查询折完整保留 |
| 分数汇总 | 代码拼接五折查询预测后计算每任务 AUC，再对任务取平均 | 先计算每折 AUC/log loss，再对折、重复和任务逐级平均 |
| 外部参照 | 默认 kNN、决策树、随机森林、TabPFN v2 及关闭预处理/集成的 TabPFN v2 | 尚未在本次相同划分下评价这些模型；已有上下文类别频率参照 |

官方论文写“分层五折交叉验证、20 次重复”。固定代码实际使用 `StratifiedKFold(n_splits=5, shuffle=True, random_state=0)`，所有模型重复共用同一划分；`NUM_SEEDS` 默认 2，注释提示复现论文设为 20，预训练循环改变模型随机种子。本项目只有一次预训练，真实任务的重复划分不提供预训练种子方差。官方代码还在划分前对抽取的整张 200 行表拟合编码并删除常量列；本项目预处理仅使用每折上下文且保留全部特征。这些差异在严格比较时必须说明。

图 5 报告的三个任务均在本项目中。下表官方数值为曲线末段的人工读图范围；该固定版本笔记本未保存运行输出，因此不赋予更多小数位。本项目数值读取原 W0 的[逐任务结果](../runs/pretrain-42-finite/final-evaluation/real38_tasks.csv)，属于归一化修复前实现。

| 任务及 OpenML task ID | 官方 AUC 约值 | 本项目原 W0 AUC | 本项目上下文行数 |
|---|---:|---:|---:|
| diabetes，363629 | 0.82–0.83 | 0.832402 | 512 |
| blood-transfusion-service-center，363621 | 0.67–0.68 | 0.740041 | 498–499 |
| Amazon_employee_access，363613 | 0.55–0.56 | 0.584547 | 1,000 |
| 三项平均 | 0.68–0.69 | 0.718996 | 官方三项均为 160 |

任务表现的相对次序一致，当前三项原始分数接近或高于官方图示。但模型规模、上下文数量、查询样本、预处理及分数汇总不同，不能据此认定同条件性能达到或超过官方。官方图 4 的结论限定于该小表设置，不能直接用本项目 30 项二分类宏平均 AUC 0.801891 与其约 0.69 比较，也不能用原文约一分钟的训练曲线推断本项目应在相同时间或步数结束。

官方没有提供可与本项目十输出合成测试交叉熵 0.787275 直接比较的同分布、同权重选择条件。当前验证交叉熵 0.784462 与独立测试接近、测试优于上下文类别频率参照 0.89742，是本项目已有的有效学习证据。其余 35 项没有这篇论文的逐任务成绩；Bioresponse 和 MIC 的数值异常仍待修复后推断核验。当前结论为已有结果支持保留 W0，但尚未完成与原文的同条件性能核对。若继续验证，需先确认现有 W0 的官方三项同条件评价、对照模型及归一化验证范围；本次没有新增实验授权。

## 2026-12-04 原作者公开权重与评价开销

原作者团队的 TFM-Playground 提供[公开分类检查点](https://ml.informatik.uni-freiburg.de/research-artifacts/pfefferle/TFM-Playground/nanotabpfn_classifier.pth)，其来源由官方固定提交 `03591ebfa03e3edd52c3fe12d81c94ea4f7a127b` 的 [interface.py](https://github.com/automl/TFM-Playground/blob/03591ebfa03e3edd52c3fe12d81c94ea4f7a127b/tfmplayground/interface.py) 中默认下载地址确认。该文件是原作者团队公开的六层模型，不能称为原论文三层二分类实验所用权重。下载地址内容可变，本次文件身份以 SHA-256 为准；上述提交用于证明发布来源，不代表已经确定文件对应的训练源码提交。

本地以 PyTorch `2.9.1+cpu`、`torch.load(..., map_location="cpu", weights_only=True)` 读取文件，并在 `meta` 设备上构造本项目官方模型以比较参数名称和形状，没有推断或训练。文件共 44,724,891 字节，SHA-256 为 `0458de6d75f3e02c72735e6e61d4cd9a0141041a4d09ce2f7a695b2d8d6eb0fc`。实际结构为 6 层、嵌入 192、6 个注意力头、前馈 768、10 个输出，3,717,514 个参数；参数名称与形状全部匹配本项目 vendor 模型，参数全部有限。优化器记录 `train_mode=false`、`k=249994`、学习率 `0.0001`、权重衰减 `0`、预热 `0`；文件另有 `epoch=100`。这些字段不能还原完整训练数据与配置。历史 README 的小规模训练示例不作为该文件实际训练条件的证据。

下载文件及 CPU 检查记录位于本地 `scratch/official-comparison-20261204/` 下的 `tfm-playground-official-classifier.pth` 和 `public-checkpoint-inspection.json`。本段核查时尚未预测；随后完成的授权评价见本节末尾。

2026-12-05 用户确认清理本地公开权重副本和原始评价目录，CPU 检查记录继续保留。完整公开权重与预测已核验存于私有 Release，后续使用先按[恢复命令](../runs/public-evaluation-20261204/artifact-README.md#本地结果恢复)取得。

现有数据可以支持公开权重与 W0 的直接对照：固定 1,000 张独立合成测试表计算十输出交叉熵、实际类别范围交叉熵和准确率；38 项真实任务复用全部 594 折、上下文与查询行号，计算逐任务 log loss、ROC-AUC、准确率和各类别召回。正式执行前须确认预测实现及常量列修复的使用条件，两个权重采用一致的条件；原 W0 旧实现成绩不能直接当作修复后基线。对本项目合成生成分布的优势与真实任务泛化能力分别解释。该对照衡量两份具体权重的表现，不能证明完成原论文复现或预训练已经最优。

RTX 4090 24GB 的已有实测为：同规模 W0 评价 1,000 张固定合成验证表约 49.7 秒，完整合成测试及 38 项真实任务评价共 31 分 6 秒；最大真实任务输入的 FP32 张量峰值显存 17.331GiB。核查时估计公开权重完整评价约 30–60 分钟，不含环境部署、数据传输和适配；历史 TFM-Playground 注意力和归一化实现存在版本差异，该估计限于本项目相同预测实现。

同日用户确认全量评价改用新远端 GPU，并要求直接复用 W0 已有结果。本次实际完成 1,000 张固定合成测试表和 38 项、594 折，FP32、相同上下文和原归一化实现。公开权重十输出交叉熵为 0.806829，30 项二分类宏平均 AUC 为 0.798316，8 项多分类宏平均 log loss 为 0.342716；W0 分别为 0.787275、0.801891、0.326095。公开权重运行耗时 29 分 28.8 秒、峰值张量显存 17.258GiB。本次没有重测 W0，也没有本机 GPU 预测。逐任务差异、异常折和解释范围见[完整评价记录](../experiment/results.md#2026-12-04-公开六层权重全量对照)，不能用这些平均值掩盖少数类别能力不足及原实现的数值缺陷。
