# A 分支 · TabM Baseline 复现

第 12 组。复现 Gorishniy、Kotelnikov、Babenko 的 ICLR 2025 论文《TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling》。

| 作业条目 | 审阅入口 |
|---|---|
| 2. 汇报 PPT | [A 部分汇报 PDF](presentation/Baseline汇报.pdf)、[讲解提纲](presentation/SPEAKING_NOTES.md)和[插图](presentation/figures/) |
| 3. 复现代码 | [运行与验收脚本](scripts/)、[作者训练代码](../../paper/bin/)、[原始配置及运行报告](../../paper/exp/course/A/) |
| 4. 环境配置与运行说明 | [环境和数据准备、深度模型与 GBDT 运行方法](environment/README.md) |
| 5. 复现日志及实验记录 | [附录 C 个人日志](LOG.md)、[验收报告及结果表](records/acceptance/README.md)、[逐次运行索引](records/run_index.csv) |
| 7. 个人贡献声明 | [A 个人贡献声明底稿](contribution/README.md)，由本人核对并签字 |
| 8. Git 记录 | [仓库链接、提交记录及证据来源](git/README.md) |

43 集四个深度模型共完成 4,980 次训练、996 组集成。TabM 相对单模型 MLP 提升 **+2.18%**，作者同范围为 **+2.13%**。GBDT 完成 **2,749/3,690** 次，可比较范围为六模型 39 集和七模型 10 集。

从仓库根目录执行 `python3 -B results/A/scripts/verify_delivery_a.py`，可以核对 578 份正式配置及 8,725 份原始报告、完成标记和记录指标。每份原始文件的路径相对仓库根目录。例：[TabM 在 California 的种子 0](../../paper/exp/course/A/tabm/california/0-evaluation/0/report.json)和[第一组五模型集成](../../paper/exp/course/A/tabm/california/0-ensemble-5/0/report.json)。

结果比较使用 [新版验收](records/acceptance/README.md)。汇报和正文里的排名需标明参评模型、数据集数和种子范围。本分支的 A 材料供组长纳入全组作业。
