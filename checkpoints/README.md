# 预训练权重与模型起点

W0 表示按确认规则选定的微调起点；各实验使用同一份权重和配置。2026-11-26 的正式 W0 已确定，完整运行位于 `runs/pretrain-42-finite`。

| 项目 | 实际记录 |
|---|---|
| 文件 | `runs/pretrain-42-finite/W0.pt`，配套身份记录 `W0.json` |
| 模型 | 官方 nanoTabPFN；6 层、嵌入 192、6 个注意力头、前馈 768、10 个输出，3,717,514 个参数 |
| 训练 | 主种子 42，500,000 张有效训练表、500,000 次更新 |
| 选择 | 固定 1,000 张验证表的最低十输出交叉熵；第 500,000 步，0.7844616763729136 |
| 权重状态 | `schedulefree_eval`，FP32 推理权重 |
| W0 SHA-256 | `c7ae1a4e836262cae4e17ca2890ad41463b2542908f4333c9d7ecb4f5c2b2ed0` |
| 源码身份 | `ab1901fc194f0aaa975915108da91a900d5835c4433f53cdb324de5073d904a9` |
| 配置身份 | `d3d7d7a3d1e301b2b553f6b5f0edc2370f605969a11e8c00e80a0fc72db51855` |
| 完整恢复状态 | `runs/pretrain-42-finite/resume/step-000500000.pt`，含优化器、随机数和下一张表编号 |

远端完整路径为 `/root/autodl-tmp/nanotabpfn-pretraining-20261125/runs/pretrain-42-finite/`。最终权重、完整恢复状态、逐表日志和停止判定已通过[完成核验](../runs/pretrain-42-finite/completion-audit.json)。恢复状态使用 ScheduleFree 的训练表示，W0 使用评价表示；推理入口 [load_inference](../src/nanopretrain/training.py)会检查权重状态。

权重及完整训练包已发布到私有 [Release](https://github.com/bread-lxy/tabular-forgetting/releases/tag/nanotabpfn-w0-20261126)。本地附件位于 `runs/delivery-20261126/`，服务器返回的 10 份附件 SHA-256 与大小均已核对，见[发布核验](../runs/delivery-20261126/publication-audit.json)。训练包保存 51 份阶段权重和第 499,000、500,000 步两份完整恢复状态。

每份权重记录模型结构、官方与本地代码版本、训练配置、步数、选择规则、保存时的权重状态及 SHA-256 内容校验值。推理权重与包含优化器、随机数和数据读取状态的训练恢复文件分别说明用途。

2026-11-27 的参数记录及常量列数值修复没有改动或重新训练 W0，文件 SHA-256 保持上表数值。2026-12-05 已在远端完成修复后的 1,000 张合成表及 38 项、594 折基线评价，权重仍为同一 W0；结果位于 `runs/w0-normalized-20261205/`，详细[结果与核验](../experiment/results.md#2026-12-05-修复后的-w0-基线)。后续采用当前预测实现的微调权重，与本次修复后基线进行比较。原正式成绩保留其原源码身份。

大型权重通过实际路径管理，说明和校验记录保存在 Git，训练情况进入[实验结果](../experiment/results.md)。
