# C：参数实验（初始化与多样性）：实验日志

记录格式见仓库根目录 AGENTS.md 第 3 节，新记录追加在文件末尾。

## 2026-12-24 ⑤⑥⑦ 适配器消融、初始化、多样性来源：common9

- 目的：找出 TabM 中最关键的适配器，以及子模型多样性的来源
- 代码版本：`fc83508bd`（分支 C）
- 命令：`python bin/course_c.py run --exp 5 6 7 --workers 6`
- 配置：`exp/course/C/ablation`、`exp/course/C/init`、`exp/course/C/diversity`
- 数据集 / 种子：common9 / ⑤ 种子 0–14，⑥⑦ 种子 0–4，共 1275 次训练
- 硬件与耗时：1× RTX 4090（24 GB），6 个进程并发，约 6.7 h；PyTorch 2.7.1+cu126，Python 3.11
- 结果：见 `ablation*.csv`、`init_sigma*.csv`、`diversity_2x2*.csv`。对照为 A 的 MLP、TabM
  - ⑤ 相对 MLP 的平均提升：TabM 2.23%，mini 1.85%，naive 1.79%，bad 0.79%
  - ⑥ ±1、正态、均匀分别为 2.07%、2.07%、2.04%；σ=0 为 −2.69%，σ=1 为 0.89%（±1）、1.05%（正态）
  - ⑦ 把 R 设为全 1 后，多样性从 8.20% 降到 0.77%；全部来源去掉后为 0，符合预期
- 结论 / 问题：
  - 第一个适配器 R 最关键，与论文一致；初始化用哪种分布基本没有差别
  - R 全为 1 时的平均值受 sberbank-housing 影响很大（σ=0 时该数据集为 −20.14%，其余 8 个数据集平均为 −0.51%），报告中要说明
  - C 自己跑的 TabM 与 A 的 TabM 相比，8 个数据集在 1 个标准差以内；sberbank-housing 略差（RMSE 0.2442 对 0.2431）
  - 冒烟测试时 6 个进程并发出现显存不足，原因是评估批过大，改为 4096 后正常

## 2026-12-24 ⑧ 训练曲线与死神经元：common9

- 目的：比较 k=1 与 k=32 的训练过程和死神经元比例（论文图 5、5.4 节）
- 代码版本：同上
- 命令：`python bin/course_c.py run --exp 8 --workers 6`
- 配置：`exp/course/C/dynamics`
- 数据集 / 种子：common9 / 学习率搜索用种子 0，最优学习率用种子 0–2，共 144 次训练
- 硬件与耗时：1× RTX 4090，6 个进程并发，约 35 min
- 结果：见 `curves.csv`、`dead_neurons.csv`；死神经元比例 k=1 为 0.19±0.17，k=32 为 0.13±0.07（论文 5.4 节，46 个数据集：0.29±0.17、0.14±0.09）
- 结论 / 问题：平均趋势与论文一致，但 9 个数据集中只有 5 个是 k=32 更低，churn 明显相反；部分最优学习率落在网格边缘

## 2026-12-24 ⑨ 学习率、批大小与 k：california / house / adult / otto

- 目的：检验论文附录 A.3 的猜想：TabM 的最优学习率更高，是因为等效批大小更大
- 代码版本：同上
- 命令：`python bin/course_c.py run --exp 9 --workers 4`
- 配置：`exp/course/C/lr-batch`
- 数据集 / 种子：california, house, adult, otto / 种子 0–2，共 864 次训练
- 硬件与耗时：1× RTX 4090，4 个进程并发，约 3.5 h
- 结果：见 `lr_batch.csv`、`lr_batch_best.csv`
- 结论 / 问题：批大小同为 B 时，k=32 的最优学习率在 house、adult、otto 上高于 MLP，在 california 上更低；猜想只得到部分支持。MLP 在 adult、otto 上的最优值落在网格下边缘
