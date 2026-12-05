# 公开权重评价产物

2026-12-05，按用户确认完成本地清理：`public-reference-20261204/`、`public-preflight-20261204/`、公开权重下载副本及部署、下载、发布压缩包已从本机删除。完整结果仍保存在下述私有 Release；比较表、图、配置身份清单及核验记录继续留在本地。原 W0、固定输入数据和下一阶段运行目录保留。清理详情见[完成记录](../local-cleanup-20261205/completion.json)。

本包保存 2026-12-04 原作者 TFM-Playground 六层公开权重在本项目固定测试数据上的完整评价。正式输出位于 `runs/public-evaluation-20261204/public-reference-20261204/`，原始公开权重为其中的 `public-checkpoint.pth`。权重 SHA-256 为 `0458de6d75f3e02c72735e6e61d4cd9a0141041a4d09ce2f7a695b2d8d6eb0fc`，来源见同级运行目录中的 `public-checkpoint-inspection.json`。

运行范围为 1,000 张合成测试表及 38 项真实任务、594 折；原 W0 使用保存的预测，没有再次推断或训练。`comparison/` 保存逐任务、逐折、类别召回、二分类概率诊断、已知数值异常折分组和比较图。`comparison-audit.json` 核对输入条件、预测哈希、查询行、标签及指标。`synthetic_groups.csv` 按原生成分支及类别数量分组。

公开权重使用与 W0 原成绩相同的归一化实现，Bioresponse/MIC 的已知常量列数值缺陷在本次两份结果中保留。它不表示常量列修复已完成模型推断验证。后续遗忘比较须使用同一实现评价起点及后续权重，不能混用修复前后的成绩。

校验 `public-evaluation-SHA256SUMS-20261204.txt` 后，在独立目录解压归档，保留项目相对路径。逐文件哈希位于 `public-evaluation-manifest-20261204.json`。本包不重复包含固定输入表和原 W0 大型产物；它们位于同一私有 Release 的 `synthetic-evaluation.tar.gz`、`real38-evaluation.tar.gz`、`evaluation-results-20261126.tar.gz`、`W0.pt`、`W0.json` 中。原评价参数记录还需应用 `preprocessing-correction-20261127.tar.gz`。生成器及训练配置完整快照保留在原 `pretraining-run-20261126.tar.gz`。

原始评价的源码快照和逐文件哈希位于正式输出目录；执行提交为 `9a18a0cdb622b5b23c48dcd140e28920af131704`。本包另存分析、绘图、监控、安装入口及依赖清单。预检目录没有重复保存相同的 44.7MB 权重，正式输出目录保存完整原文件。`deployment/` 保存部署输入清单、下载来源、安装及取回核验，`evaluation-monitor.jsonl` 保存运行期间监控。

## 本地结果恢复

在项目根目录执行以下命令，从已有私有 Release 恢复公开权重的两份结果目录。先校验归档 SHA-256，再仅解压所需目录，保留当前代码和其他运行文件。预检使用的权重与正式权重完全一致，从已恢复的正式目录复制一份即可。

```powershell
$publicArchive = 'runs/delivery-public-20261204/public-checkpoint-evaluation-20261204.tar.gz'
gh release download nanotabpfn-w0-20261126 --repo bread-lxy/tabular-forgetting --pattern public-checkpoint-evaluation-20261204.tar.gz --dir runs/delivery-public-20261204
if ($LASTEXITCODE -ne 0) { throw 'Release download failed' }
if ((Get-FileHash -LiteralPath $publicArchive -Algorithm SHA256).Hash.ToLowerInvariant() -ne 'db25918c026e86ef8a2c7bc6a5d57a9c9804959bfe84d6b79e0edf6f938bdf01') { throw 'Archive checksum mismatch' }
tar -xzf $publicArchive 'runs/public-evaluation-20261204/public-reference-20261204' 'runs/public-evaluation-20261204/public-preflight-20261204'
if ($LASTEXITCODE -ne 0) { throw 'Selective extraction failed' }
Copy-Item -LiteralPath 'runs/public-evaluation-20261204/public-reference-20261204/public-checkpoint.pth' -Destination 'runs/public-evaluation-20261204/public-preflight-20261204/public-checkpoint.pth'
```

清理前已逐文件核验正式结果 2,199 个文件及预检 19 个独有文件均包含在发布包中，预检权重副本与正式权重哈希相同；选择性归档列表共 2,218 项。输入上传包的 1,715 项内容均由保留的原文件及发布权重覆盖；部署源码对应 Git 提交 `9a18a0c`，包内独有部署记录另存[原始部署记录](../local-cleanup-20261205/source-bundle-deployment.json)。

## 已有预测复核

需先恢复上述公开权重结果，并准备 W0 与固定输入文件：

```powershell
.\.venv-local\Scripts\python.exe scripts/compare_public_results.py --public runs/public-evaluation-20261204/public-reference-20261204 --output runs/public-evaluation-20261204/comparison
python scripts/plot_public_comparison.py --comparison runs/public-evaluation-20261204/comparison
```

第一条命令使用 CPU 读取已有数组并复算指标，不加载任何模型。第二条读取 CSV 并生成 PNG/PDF，需要 Matplotlib；运行版本可从交付的绘图环境记录核查。真实任务评价配置及结论见仓库 `experiment/evaluation.md` 与 `experiment/results.md`。归档清单对应交付时的文件，之后重新绘图可能改变图像文件哈希。
