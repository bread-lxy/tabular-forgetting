# 修复后的 W0 基线产物

本目录保存同一 nanoTabPFN W0 在常量列归一化修复后的完整评价，完成时间为 2026-12-05 10:00:07（Asia/Shanghai）。权重来自第 500,000 次预训练更新，SHA-256 为 `c7ae1a4e836262cae4e17ca2890ad41463b2542908f4333c9d7ecb4f5c2b2ed0`。本次没有更新权重。

固定 1,000 张合成测试表的十输出交叉熵为 0.7872751110156533；30 项二分类宏平均 AUC 为 0.8088570355253629；8 项多分类宏平均 log loss 为 0.31480382396165507。全部 594 折及 2,572,316 条逐折查询通过核验。后续采用同一预测实现、相同上下文和查询的微调结果，可以与这份基线比较。

| 内容 | 文件 |
|---|---|
| 模型、配置、数据和预测实现身份 | `W0.json`、`config.yaml`、`identity.json` |
| 运行与资源汇总 | `summary.json`、`launch.json`、`environment.json` |
| 执行源码 | `source.tar.gz`、`source_manifest.json`、`revision.json`、`source-verification.json` |
| 合成逐表指标与原始输出 | `synthetic_test.json`、`synthetic-predictions/` 下的 NPZ 和 JSON |
| 真实任务逐任务、逐折指标 | `real38_tasks.csv`、`real38_folds.csv`、`real38_summary.json` |
| 真实逐折概率、标签、查询行与预处理 | `real38/<task_id>/` 下的 NPZ 和 JSON |
| 原结果比较及独立复算 | `../finetune-preparation-20261205/comparison/` |
| 部署、测试、运行日志与资源监控 | `../finetune-preparation-20261205/` |

源码快照的全部 57 个文件与提交 `f772456` 一致；运行时保留基于 `386bed5` 的未提交源码身份。评价入口为 `scripts/evaluate_fixed_baseline.py`，复用项目的模型、权重加载及真实任务评价函数。模型输入采用 FP32，真实查询批量为 128，上下文、划分及全部输入特征沿用固定数据。

Git 保存汇总、配置和核验记录。完整预测及源码归档使用私有 [W0 Release](https://github.com/bread-lxy/tabular-forgetting/releases/tag/nanotabpfn-w0-20261126) 中的 `w0-normalized-evaluation-20261205.tar.gz`，配套清单为 `w0-normalized-manifest-20261205.json` 与 `w0-normalized-SHA256SUMS-20261205.txt`。校验归档 SHA-256 后，在工作区根目录解压，归档路径从 `runs/` 开始。原 W0、固定数据与原评价归档仍位于同一 Release；读取本次结果无需重新训练。

与原结果相比，14 折的预测发生变化：Bioresponse 1 折、MIC 5 折、kddcup09_appetency 8 折；其余 580 折预测数组相同，合成逐表指标全部相同。本次差异来自预测实现变化的比较，不作为微调遗忘量。
