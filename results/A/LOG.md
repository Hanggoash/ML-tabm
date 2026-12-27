# 成员 A · 复现日志和实验记录

对应课程附录 C。个人实际工时由成员本人填实。设备与时间记录用于追溯训练过程。

| 日期 | 成员 | 工作内容 | 个人用时 | 遇到的问题 | 解决方法 | 产出与代码版本 |
|---|---|---|---|---|---|---|
| 2026-12-22 | A | 配置环境、准备公开数据、验证 California 并启动公共对照 | 待本人填写 | 运行版本与作者环境不同，部分 TabReD 数据待交接 | 固定依赖，先跑可用公开数据，后补 TabReD 划分 | [环境和命令](environment/README.md)，历史版本 `b3bdcb4f` |
| 2026-12-23 | A | 完成 43 集四个深度模型的单模型训练与集成 | 待本人填写 | Mercedes 没有数值特征。House 的历史对照表口径有差异 | Mercedes 双方以 TabM_mini 补位，House 双方按同一 RMSE 单位比较 | [单模型汇总](records/acceptance/main43/summary.csv)、[集成汇总](records/acceptance/main43-ensemble5/summary.csv) |
| 2026-12-24 | A | 整理 GPU 到期前的配置、原始报告和未完成任务 | 待本人填写 | GBDT 仍有模型与种子未完成 | 冻结归档，区分完整配置、部分种子及来源缺失 | [覆盖与缺口](records/acceptance/gbdt_unfinished.csv) |
| 2026-12-26 | A | 将原始结果与论文表 18–20 对照，合并三处 GBDT 报告 | 待本人填写 | 多份归档报告重复，模型覆盖不同 | 按模型、划分和种子去重，只在共同完成范围计算排名 | [验收报告](records/acceptance/README.md)，本地 `33da07737`、`7fad57356` |
| 2026-12-27 | A，Codex 辅助核验 | 复算验收表，验证最小训练流程，整理汇报和证据 | 待本人填写 | 步骤和原始证据分散在多个工作副本 | 对照 578 份配置及 8,725 份报告，重算 18 张验收 CSV。California 的 MLP 单轮训练及 XGBoost 八棵树检查分别完成 | [校验命令](environment/README.md#校验现有结果)、[逐次运行索引](records/run_index.csv)、[汇报 PDF](presentation/Baseline汇报.pdf) |

GBDT 尚缺 941 个可执行的训练种子，其中 CatBoost 缺 903 个。另外 3 个 Isolet 的 CatBoost 配置缺可靠作者来源。当前以正式验收表和[缺失清单](records/acceptance/gbdt_unfinished.csv)为准。实验运行时间、器材和指标见相应原始报告及[深度模型逐次记录](records/acceptance/main43/runs.csv)。
