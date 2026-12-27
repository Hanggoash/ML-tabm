# B：参数实验（规模与容量）：实验日志

记录格式见仓库根目录 AGENTS.md 第 3 节，新记录追加在文件末尾。

## 2026-12-23

完成 9 个数据集全配置实验的调度运行代码，位于 `results/B/scripts/common9/`，正在运行。

## 2026-12-24

完成 9 个数据集的 k、宽度、深度实验，以及 TabM、TabM_packed、MLP×k 的对比。汇总表和图位于 `results/B/`，每次训练的配置和结果位于 `paper/exp/course/B/`。计时实验还没跑完。

## 2026-12-24 计时

完成计时实验，硬件为 2 张 RTX 4090（24 GB），每张卡独占运行。结果位于 `results/B/timing.csv`，每次计时的配置和报告位于 `paper/exp/course/B/timing/`。

## 2026-12-25

参数实验补跑种子 5–14，目前共计 15 个种子。改动的运行代码位于 `results/B/scripts/common9-seeds5-14/`，其余与 `common9/` 相同，正在运行。

## 2026-12-26

种子 5–14 已跑完，每次训练的配置和结果位于 `paper/exp/course/B/`。`results/B/` 的汇总表和图以及 MLP 对照组已改用 15 个种子。

## 2026-12-26 补充对比

补充三种集成方式在同一网络下的对比：TabM_packed 和 MLP 统一使用 3 层、宽度 512 的网络，学习率用种子 0 的验证集选出。MLP 增至 96 个种子，k=32 时分成 3 组。计时实验增至 3 个种子（MLP 为 32 个），每张卡独占运行。

每次训练的配置和结果位于 `paper/exp/course/B/`，汇总表和图位于 `results/B/`。改动的运行代码位于 `results/B/scripts/common9-fill/`，其余与 `common9/` 相同。
