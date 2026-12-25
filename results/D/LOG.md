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

### 2026-12-24 配置核验与复跑范围

- 正式训练代码为 `d57d7deb`。已核验 A 的每份配置与其 Git 记录相符，再对 D 的对应配置逐字段比较。除新增的实验开关外，9 个数据集 × 15 个种子的配置内容完全一致，包括 k、是否共享批次、学习率、网络结构、早停耐心和 AMP。
- A 的两个 TabReD 配置来自 `tabm/tabred/`，D 使用 `exp/course/D/posthoc/<数据集>/0-evaluation/<种子>.toml`。135 份配置是运行计划，完成情况以两种聚合各自的 `report.json` 和 `DONE` 为准。缺数据的配置留待同一入口补跑。
- 复核了 7 个公开任务的前两个种子。D 训练出的模型参数量与 A 的 TabM 一致，同一任务的两个种子使用相同的校准划分。原始数据、模型文件和服务器路径均不入库。

### 2026-12-24 正式配对实验第一阶段（7 个公开任务，种子 0–4）

- 目的：核对不同任务上，学习权重的收益是否一致。训练代码 `d57d7deb`，配置 `72cf9204`，使用上文的两条训练命令。此处使用连续队列的前 5 个种子，后续 15 种子汇总包含这 5 个种子。
- 执行：两张 RTX 4090 各自串行执行。35 次训练的报告时间相加为 2007.47 秒，部分时段并行，不能视作总墙钟时间。相同模型的两种聚合共用这次训练。
- 产出：35 个检查点的成对结果，70 份报告，1120 个校准权重。7 个数据集均齐全，每份都核对了配置、最佳步数、划分指纹、权重和及参数量。缺少两份 TabReD 数据，不作为完整 common9 结果。
- 汇总命令：在 `paper/` 执行 `git show 2631e607b778dc00866099c2bcd92e9986297dfa:results/A/common9/runs.csv > local/runs-A.csv`（需要先取回 A 分支该版本），然后执行 `python ../results/D/scripts/analyze_posthoc.py --a-runs local/runs-A.csv --seeds 5 --public-only`。脚本检查 A 来源版本及所有种子，使用 `tools/course_metrics.py` 计算均值、样本标准差、相对 MLP 的提升、排名和判定。
- 结果：[前 5 个种子的配对表与图](public7_5seeds/README.md)。35 组中 25 组改善、10 组下降。churn、california、diamond 的 5 个种子均改善，otto 有 4 个种子下降。按组内标准，7 个任务均没有明显差异。保持正则系数和划分不变，继续完成种子 5–14。

## 2026-12-25 正式实验复核（7 个公开任务，种子 0–14）

- 目的：在不改动校准方式和超参数的条件下，检查前 5 个种子的现象能否在 15 个种子上保持。方法版本 `d57d7deb`，配置 `72cf9204`，前 5 个种子的结果为 `f40e72e0`。本阶段新增 70 组配对，合计 105 组，未重复计算前 35 组。
- 训练记录：北京时间 12 月 24 日 23:02:40 至 12 月 25 日 00:09:47，双卡队列历时 1 小时 7 分 7 秒。两张 RTX 4090 各运行一个训练进程，所有选定任务均完成。等权报告中的训练时间相加为 5529.19 秒，含并行时段。未单独做独占计时，不比较运行速度。
- 配置和命令：沿用前一阶段的 `exp/course/D/posthoc/` 和两条训练命令。准备好同一份 A 基线文件后，在 `paper/` 运行 `python ../results/D/scripts/analyze_posthoc.py --a-runs local/runs-A.csv --seeds 15 --public-only`。脚本按数据集和种子核验配置、模型大小、最佳步数、划分与权重。极小的平均差改用科学计数法，避免显示成零。
- 复核：210 份报告均有完成标记，3360 个校准权重满足非负及每组求和为 1。用原始验证集标签重新生成 7 份划分，指纹均匹配。逐项核对前 5 个种子的分数和权重，与第一阶段完全相同。
- 缺失与处理：公共脚本会扫描两份尚未取得数据的 TabReD 配置目录，首次复核时按缺少种子停止。明确限定 7 个公开数据集后用 `--allow-missing` 复核，检查恰有 7 × 15 × 2 条记录，判定均与 D 的结果一致。sberbank-housing 和 ecom-offers 各缺 15 组，未完成 common9。
- 产出：[正式汇总与图](public7_15seeds/README.md)、[成对结果](public7_15seeds/pairs.csv)、[全部权重](public7_15seeds/weights.csv)、[配对判定](public7_15seeds/comparison.csv)。A 的模型只用于外部参照，表中 D 的每组权重都只用该次训练的校准集拟合。

### 结论与个人贡献

在 7 个数据集、每个 15 个种子的 105 组比较中，68 组改善、3 组持平、34 组下降。按全组均值和标准差判据，7 个任务上两种聚合都没有明显差异。相同数据划分上的 15 次训练共享测试样本，不能把 105 组视为 105 个独立数据集。

1. **改善的次数和幅度要分开看。** california 和 diamond 各有 14/15 个种子的 RMSE 下降。california 的 RMSE 从 0.4443 ± 0.0017 降到 0.4437 ± 0.0017。diamond 的平均降幅只有 $4.44 \times 10^{-5}$，有效子模型数均值为 31.59，接近完全等权时的 32。
2. **增加种子会改变判断。** house 前 5 个种子的 RMSE 平均下降 9.7278，扩展到 15 个后平均上升 34.1829。它的平均有效子模型数为 10.77，是本轮权重最集中的任务。权重集中和误差上升在这个任务上同时发生，现有实验无法确定因果关系。
3. **贡献边界。** D 设计了只改变聚合方式的对照，在官方训练入口实现校准与测试隔离，完成双卡训练、逐种子核验和权重集中度分析。原始模型来自 TabM，基线配置与外部成绩来自 A。现有证据不足以推荐用训练后加权全面替代等权平均。

## 2026-12-25 补齐 common9 输入并核验校准划分

- 目的与分工：D 负责检查两份补充数据与已有 7 个任务的来源是否一致，并让组员可以在本地复核每次训练的早停集和校准集。沿用方法 `d57d7deb` 和配置 `72cf9204`，本次检查基于 `ef3eaf3b`，未改训练参数。
- 数据：组内压缩包超过网盘工具的单文件上限。按 ZIP 目录仅取出 sberbank-housing 和 ecom-offers，校验各文件 CRC。共核对 9 个任务的 78 个 NumPy 文件，与组内压缩包目录记录一致。再次检查种子 0–14 的 135 份配置，与 A 的 `2631e607` 逐字段对比，仅多出 D 的加权开关。
- 方法：新增[输入检查脚本](scripts/check_inputs.py)和[数据与划分指纹表](common9_inputs.csv)。脚本核对各类特征的行列数，并用实际标签调用正式划分函数，检查两部分合并后每个验证样本恰好出现一次。再比对已生成报告的配置、划分指纹和正则系数。表中只保留样本数、任务类型和校验值。
- 复核命令：在 `paper/` 下执行 `python ../results/D/scripts/check_inputs.py > local/inputs9.csv`，再执行 `diff -u ../results/D/common9_inputs.csv local/inputs9.csv`。同时执行 `python ../results/D/scripts/test_posthoc.py`，2 项测试通过。稀疏检出缺少官方结果，改在临时目录按 Git 文件指纹核验官方报告后运行 `tools/course_metrics.py check`，通过论文图 2 的 46 个数据集自检。
- 结果：sberbank-housing 的 4827 个验证样本分为 2413 个早停样本和 2414 个校准样本，ecom-offers 的 24261 个验证样本分为 12130 个早停样本和 12131 个校准样本。此前 210 份报告均与重建的划分一致。
- 状态：本阶段在本地 CPU 上核验输入，无新增训练机时。xk 会话断开后需要重新登录。此时已有 105/135 组结果，两个 TabReD 任务的 30 组尚未运行，不能计入训练成绩。

## 2026-12-25 common9 前 5 个种子配对实验

- 目的：将同一套训练后加权方法扩展到组内两个 TabReD 任务，检验它在房价回归和优惠响应预测上的表现。训练入口 `d57d7deb`，配置 `72cf9204`，输入核验 `62ccf811`。原先 7 个任务的结果直接复用。
- 运行：恢复 xk 登录并核对传输文件的 SHA-256 后，在 `paper/` 分别运行 `CUDA_VISIBLE_DEVICES=0 python bin/course_d_run.py --group 0` 和 `CUDA_VISIBLE_DEVICES=1 python bin/course_d_run.py --group 1`。两张 RTX 4090 各运行一个队列，按两种聚合的完成标记跳过 105 次已完成的训练。使用上一阶段环境，种子 0–14 连续运行。
- 前 5 个种子：北京时间 19:01:13 至 19:02:38，两条队列均完成种子 0–4。新增 10 次训练、20 份报告，单次报告时间合计 99.09 秒，含并行时段。未做独占计时。
- 汇总：在 `paper/` 运行 `python ../results/D/scripts/analyze_posthoc.py --a-runs local/runs-A.csv --seeds 5`。从 A 的 `2631e607` 取出对应的 MLP 和 TabM 原始报告及完成标记并逐项核对 Git 文件指纹。使用下列公共命令独立复算四模型结果，逐行核对分数、模型参数量、排名及判定，并保存其 `overall.csv`。其中 `a` 指向取出的 A 数据目录，`n` 为种子数。

```bash
a=local/check_A9/exp/course/A
n=5
python tools/course_metrics.py compare --datasets common9 --seeds "$n" --baseline mlp \
  mlp="$a/mlp" tabm="$a/tabm" tabm-uniform=exp/course/D/posthoc \
  tabm-weighted=exp/course/D/posthoc@0-weighted-evaluation --out-dir "local/check4-$n"
```

- [配对结果](common9_5seeds/README.md)与[四模型总体表](common9_5seeds/overall.csv)：9 个任务各 5 个种子共 45 组，加权改善 33 组、下降 12 组。sberbank-housing 的 RMSE 从 0.2457 ± 0.0027 降至 0.2435 ± 0.0017，达到组内判据。ecom-offers 的 ROC-AUC 平均增加 0.0002，没有明显差异。继续沿用原方案复核全部 15 个种子。
