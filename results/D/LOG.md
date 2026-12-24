# D：拓展一：实验日志

记录格式见仓库根目录 AGENTS.md 第 3 节，新记录追加在文件末尾。

## 2026-12-23 整理训练后加权代码并核对分类、回归流程

- 目的：从已有预实验中抽出 TabM 训练和加权部分。数据处理、模型训练和权重拟合分别在 `paper/bin/course_d_data.py`、`course_d_pilot.py` 和 `course_d_weights.py`。不修改官方训练入口。
- 版本：D 分支基于 `90a3aad2`，本次代码随本条记录提交。原始 `run.py` 的 SHA-256 为 `8893180d3f1a52ec9fe147325de74eab1c20b72046db43c9dbce922e1e110754`。
- 命令：在 `paper/` 下运行 `python bin/course_d_pilot.py --datasets magic california --epochs 2 --cache <已有的OpenML缓存目录> --output local/d-check/new`。用原脚本的 TabM 分支按相同设置重跑，逐字段对照。
- 配置与种子：每个数据集两组候选配置，用种子 7 选参，种子 11、29、47 各跑一次。仅将训练上限缩至 2 轮。
- 硬件与耗时：本地 CPU，原脚本重跑与核对共 7.15 秒。首次核对时新报告还未写完，待两个报告生成后重试通过。
- 结果：两组数据的划分、候选配置、最优轮次、8 个子模型权重和各项分数均完全一致。耗时未纳入一致性检查。短测不计入下文的 4090 实验。

## 2026-12-22 训练后加权预实验（12 月 23 日归档）

- 目的：训练好一个 TabM 后，固定 8 个子模型，对同一份测试预测分别做等权平均和加权平均。每个种子在独立校准集上学习一组非负、和为 1 的权重，所有测试样本共用。
- 代码版本：预实验在入库前运行。原始脚本指纹见上条记录，D 分支整理版为 `08f3def8`。本次仅从服务器原始报告中提取 TabM 部分，保留完整调参记录、各子模型成绩和权重。
- 原命令：`CUDA_VISIBLE_DEVICES=<卡号> python -u run.py --device cuda --part baseline --datasets <数据集> --output results`。整理版复跑命令见下。
- 配置：`exp/course/D/openml-pilot/<数据集>/`。每份 `report.json` 包含划分指纹、环境和 3 次评估。`config.toml` 根据原始设置和入选配置事后整理，供核对，脚本直接使用代码中的候选配置。`DONE` 表示 2 次选参与 3 次评估均已核验。
- 数据集与种子：分类为 adult、bank、electricity、magic，回归为 california、cpu-act、diamonds、house16h。划分约为训练 64%、选参 8%、校准 8%、测试 20%。electricity 按时间顺序划分，其余使用固定随机划分（2025），分类按标签分层。
- 超参数：种子 7 比较两组（宽度 48、学习率 0.002）和（宽度 96、学习率 0.001），按选参集准确率或 RMSE 选择，再用 11、29、47 分别训练。校准时最小化混合概率的负对数似然或标准化目标上的均方误差，加上 $0.05 \lVert w-1/8 \rVert_2^2$ 约束权重偏离等权的程度。测试集不参与选择。
- 硬件与耗时：2 张 RTX 4090 按数据集分工，每个进程使用一张卡。16 次候选训练和 24 次最终训练的 `train_seconds` 合计 209.58 秒。这个总数包含并行时段，仅供核对，不用于速度对比。
- 结果：8 个数据集均完成。已核对数据文件和划分的 SHA-256、选参结果、全部 24 组运行的两种预测指标及 192 个权重。原始报告中的 `test_score` 和 `weighted_test_score` 是准确率或正的 RMSE。
- 限制：使用独立的 OpenML 划分与 PyPI TabM，未运行官方检查点加载流程。这里的 california、adult 等同名数据也不能与官方划分混用。尚未按 common9 和种子 0–4 对齐 A 的 4090 基线，不计入正式对比。

### 复跑预实验

在 `paper/` 下执行以下命令。历史环境为 Python 3.11、tabm 0.0.3、PyTorch 2.8.0+cu126，其他版本见报告的 `settings.packages`。请将预实验环境与官方训练环境分开，官方训练依照 AGENTS.md 第 5 节。默认将 OpenML 缓存写入 `data/openml-pilot/`，遇到已有报告会停止。

```bash
CUDA_VISIBLE_DEVICES=0 python bin/course_d_pilot.py --device cuda --output exp/course/D/openml-rerun
```

## 2026-12-23 训练后加权的收益是否稳定？

- 目的：对照同一个模型的两种推理结果，检查各个种子上的变化方向，并按 AGENTS.md 第 7.2 节判断差异。
- 版本与配置：D 分支代码 `08f3def8`，实验记录 `9a430e8d`，输入为 `exp/course/D/openml-pilot/` 下全部 8 份报告。汇总脚本与本条记录一同提交。
- 命令：在 `paper/` 下用 Python 3.11+ 和 Matplotlib 运行 `python ../results/D/scripts/analyze_weights.py`。本地 CPU 用时 0.77 秒，未重新训练。
- 输出：[逐次成绩](openml_pilot/runs.csv)、[数据集汇总](openml_pilot/summary.csv)、[子模型权重与成绩](openml_pilot/members.csv)、[逐种子对比图 PDF](figures/openml_seed_deltas.pdf)。48 个测试指标和 192 条子模型记录已与服务器导出表逐项核对。

### 结果

每行是一个数据集、一个固定划分、3 个种子（11、29、47）的均值 ± 样本标准差。准确率越高越好，RMSE 越低越好。统计使用公共脚本 `tools/course_metrics.py` 的 `mean_std` 和 `strictly_better`。表中按原始精度判断差异，展示时保留四位小数。

| 数据集 | 指标 | TabM 等权 | TabM 训练后加权 | 判定 |
| :-- | :-- | --: | --: | :-- |
| adult | 准确率 | 0.8594 ± 0.0009 | 0.8595 ± 0.0010 | 没有明显差异 |
| bank | 准确率 | 0.9110 ± 0.0017 | 0.9108 ± 0.0015 | 没有明显差异 |
| electricity | 准确率 | 0.6498 ± 0.0005 | 0.6688 ± 0.0121 | 加权更好 |
| magic | 准确率 | 0.8684 ± 0.0018 | 0.8684 ± 0.0006 | 没有明显差异 |
| california | RMSE | 57265.1105 ± 103.3559 | 57171.7734 ± 164.7969 | 没有明显差异 |
| cpu-act | RMSE | 2.6991 ± 0.0104 | 2.6981 ± 0.0108 | 没有明显差异 |
| diamonds | RMSE | 789.1200 ± 69.9433 | 790.1766 ± 72.6668 | 没有明显差异 |
| house16h | RMSE | 33641.9279 ± 333.6764 | 33499.3231 ± 262.7768 | 没有明显差异 |

只有 **electricity** 达到组内的判定标准。三个种子下的准确率分别提高 2.85、0.53 和 2.33 个百分点，平均提高 **1.90 个百分点**。加权后的标准差也从 0.0005 增至 0.0121。它是本轮唯一按时间划分的数据集，还不能据此把收益归因于时间分布变化。

california、cpu-act 和 house16h 的 RMSE 在三个种子上均有下降，但降幅没有超过组内要求的波动范围。其余数据集也没有明显差异。正式实验需要在 common9 上对齐 A 的配置、划分和种子，并单独检查校准集大小对结果的影响。

图中正值表示加权后表现改善。上半部分为加权准确率减去等权准确率（百分点），下半部分为等权 RMSE 减去加权 RMSE（各数据集目标原单位），不同回归任务之间不直接比较差值大小。

![OpenML 上每个种子的加权与等权差值](figures/openml_seed_deltas.png)

`runs.csv` 的 `val` 是两种方法共用的原模型选参分数。`summary.csv` 的 `strict_win` 和 `strict_loss` 均以等权 TabM 为对照。预实验没有记录回归 R²，未计算相对 MLP 的提升或跨任务排名。子模型编号从 0 开始，只在同一训练实例内有意义。

## 2026-12-24 正式实验设计与启动（D，训练后加权）

**研究问题**　固定 TabM 的训练参数和检查点后，能否只利用校准样本给 32 个子模型分配不同的权重，从而提高未见样本上的预测质量？

**一个创新点对应一个实验**　D 在官方 TabM 上实现了带等权正则的连续权重学习。原实现提供了最优子模型和贪心选子集，本实验直接优化全部子模型的非负权重，允许权重为零，总和为 1。每次训练只产生一个检查点。对照组用算术平均，实验组使用校准后的权重，二者使用完全相同的子模型预测。D 的工作包括接入官方训练、隔离校准样本、实现三类任务的加权、配对核验和跨种子分析。基线配置与原始基线成绩由 A 提供。

- 版本与配置来源：D 基于 `6d56dda3`，方法和运行脚本随本条记录提交。A 分支 `2631e607` 的 `paper/exp/course/A/tabm/` 中 common9 的 135 份配置已逐一核对，D 仅新增 `course_d_weighting = true`。分类按标签分层，回归随机划分。固定随机种子 2025，将官方验证集一半用于早停，另一半用于校准。训练集、测试集和模型超参数不变。原超参数沿用已有调参结果，校准集仅与本次早停隔离。
- 方法：恢复早停选中的检查点后拟合权重。分类用混合概率的负对数似然，回归用按训练标签标准化后的均方误差。两者都加 $0.05\sum_j(w_j-1/32)^2$，沿用预实验的系数。SLSQP 从等权开始优化。训练期间只评价早停集，权重确定后再评价测试集。A 的全验证集早停结果作为外部参照，不能将与 A 的差值全部归因于加权。
- 运行：在 `paper/` 下用 `CUDA_VISIBLE_DEVICES=0 python bin/course_d_run.py --group 0` 和 `CUDA_VISIBLE_DEVICES=1 python bin/course_d_run.py --group 1`。单次命令为 `python bin/model.py exp/course/D/posthoc/<数据集>/0-evaluation/<种子>.toml`。同目录的 `0-evaluation` 与 `0-weighted-evaluation` 分别记录等权、加权结果。未启用开关时，官方入口保持原行为。
- 计划与状态：common9，种子 0–14。churn、house、california、adult、diamond、higgs-small、otto 已启动。当前缺组内转换的 ecom-offers 和 sberbank-housing，暂未运行。没有用预实验数据代替。
- 环境与排错：xk 上 2 张 RTX 4090，每进程单卡。Python 3.11.14、PyTorch 2.5.1+cu124。首次导入时系统 CUDA 库缺少 `__nvJitLinkComplete_12_4`，在训练会话中将虚拟环境的 `nvidia/nvjitlink/lib` 放到库搜索路径开头后恢复。耗时随结果归档，不作速度比较。
- 验证：`python ../results/D/scripts/test_posthoc.py` 通过。核验划分不相交、特征和标签对应、权重的非负性与归一化、交换子模型顺序的一致性，以及相同预测时回到等权。首批 7 个数据集已分别生成配对报告。
