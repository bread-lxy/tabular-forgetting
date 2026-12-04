# 公开权重评价产物

本包保存 2026-12-04 原作者 TFM-Playground 六层公开权重在本项目固定测试数据上的完整评价。正式输出位于 `runs/public-evaluation-20261204/public-reference-20261204/`，原始公开权重为其中的 `public-checkpoint.pth`。权重 SHA-256 为 `0458de6d75f3e02c72735e6e61d4cd9a0141041a4d09ce2f7a695b2d8d6eb0fc`，来源见同级运行目录中的 `public-checkpoint-inspection.json`。

运行范围为 1,000 张合成测试表及 38 项真实任务、594 折；原 W0 使用保存的预测，没有再次推断或训练。`comparison/` 保存逐任务、逐折、类别召回、二分类概率诊断、已知数值异常折分组和比较图。`comparison-audit.json` 核对输入条件、预测哈希、查询行、标签及指标。`synthetic_groups.csv` 按原生成分支及类别数量分组。

公开权重使用与 W0 原成绩相同的归一化实现，Bioresponse/MIC 的已知常量列数值缺陷在本次两份结果中保留。它不表示常量列修复已完成模型推断验证。后续遗忘比较须使用同一实现评价起点及后续权重，不能混用修复前后的成绩。

校验 `public-evaluation-SHA256SUMS-20261204.txt` 后，在独立目录解压归档，保留项目相对路径。逐文件哈希位于 `public-evaluation-manifest-20261204.json`。本包不重复包含固定输入表和原 W0 大型产物；它们位于同一私有 Release 的 `synthetic-evaluation.tar.gz`、`real38-evaluation.tar.gz`、`evaluation-results-20261126.tar.gz`、`W0.pt`、`W0.json` 中。原评价参数记录还需应用 `preprocessing-correction-20261127.tar.gz`。生成器及训练配置完整快照保留在原 `pretraining-run-20261126.tar.gz`。

原始评价的源码快照和逐文件哈希位于正式输出目录；执行提交为 `9a18a0cdb622b5b23c48dcd140e28920af131704`。本包另存分析、绘图、监控、安装入口及依赖清单。预检目录没有重复保存相同的 44.7MB 权重，正式输出目录保存完整原文件。`deployment/` 保存部署输入清单、下载来源、安装及取回核验，`evaluation-monitor.jsonl` 保存运行期间监控。

已有预测的本地复核命令（需先恢复上述 W0 与固定输入文件）：

```powershell
.\.venv-local\Scripts\python.exe scripts/compare_public_results.py --public runs/public-evaluation-20261204/public-reference-20261204 --output runs/public-evaluation-20261204/comparison
python scripts/plot_public_comparison.py --comparison runs/public-evaluation-20261204/comparison
```

第一条命令使用 CPU 读取已有数组并复算指标，不加载任何模型。第二条读取 CSV 并生成 PNG/PDF，需要 Matplotlib；运行版本可从交付的绘图环境记录核查。真实任务评价配置及结论见仓库 `experiment/evaluation.md` 与 `experiment/results.md`。归档清单对应交付时的文件，之后重新绘图可能改变图像文件哈希。
