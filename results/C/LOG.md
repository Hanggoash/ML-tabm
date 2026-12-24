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

## 2026-12-24 ⑥⑦ 关键对比补到 15 个种子：common9

- 目的：⑥⑦ 只有 5 个种子，0.4 个百分点以内的差距不能下结论；把关键配置补到 15 个种子
- 代码版本：`fc83508bd`（分支 C）
- 命令：`python bin/course_c.py run --exp 6 7 --n-seeds 15 --workers 6 --name dist=normal dist=uniform r=signs,batch=indep,head=indep r=signs,batch=indep,head=same,dropout=tuned r=signs,batch=shared,head=indep,dropout=tuned`
- 配置：`exp/course/C/init/dist=*`、`exp/course/C/diversity/r=signs,...` 中的 4 个配置
- 数据集 / 种子：common9 / 新增种子 5–14，共 510 次训练，无失败。dropout=0 只在 6 个数据集上另外训练，churn、house、sberbank-housing 调好的 dropout 本来就是 0，直接复用
- 硬件与耗时：1× RTX 4090，6 个进程并发，约 4.2 h
- 结果：见 `init_sigma_15seeds*.csv`、`diversity_2x2_15seeds*.csv`，对照为 A 的 MLP、TabM（种子 0–14）。其余 ⑥⑦ 配置仍是 5 个种子，见原来的表；两种种子数不混用
  - ⑥ 相对 MLP 的平均提升：±1 为 2.23%，正态 2.27%，均匀 2.23%；验证集上为 1.56%、1.54%、1.55%
  - ⑦ 相对 MLP 的平均提升：默认 2.25%，共享批次 1.85%，输出头初始化相同 1.75%，dropout=0 为 2.05%；多样性依次为 8.41%、8.42%、7.95%、12.50%
  - ⑦ 与 A 的 TabM 相比，明显更差的数据集：共享批次 4 个，输出头相同 5 个，dropout=0 为 4 个；明显更好的都是 0 个
- 结论 / 问题：
  - 三种分布没有明显差别；按验证集仍是 ±1 最高，但只差 0.01–0.02 个百分点
  - 共享批次、输出头相同都会使性能小幅下降，但影响远小于去掉 R 的随机性（5 个种子时为 −2.69%）
  - 5 个种子时看到的“共享批次多样性更高”（8.87% 对 8.20%）在 15 个种子下消失
  - 多样性高不等于性能好：dropout=0 的多样性最高，性能反而略低于默认
  - C 自己跑的 TabM 与 A 的 TabM 相比，9 个数据集都在 1 个标准差以内；之前 sberbank-housing 的差距来自种子太少
