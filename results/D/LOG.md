# D：拓展一：实验日志

记录格式见仓库根目录 AGENTS.md 第 3 节，新记录追加在文件末尾。

## 2026-12-23 整理训练后加权代码并核对分类、回归流程

- 目的：从已有预实验中抽出 TabM 训练和加权部分。数据处理、模型训练和权重拟合分别在 `paper/bin/course_d_data.py`、`course_d_pilot.py` 和 `course_d_weights.py`。不修改官方训练入口。
- 版本：D 分支基于 `90a3aad2`，本次代码随本条记录提交。原始 `run.py` 的 SHA-256 为 `8893180d3f1a52ec9fe147325de74eab1c20b72046db43c9dbce922e1e110754`。
- 命令：在 `paper/` 下运行 `python bin/course_d_pilot.py --datasets magic california --epochs 2 --cache <已有的OpenML缓存目录> --output local/d-check/new`。用原脚本的 TabM 分支按相同设置重跑，逐字段对照。
- 配置与种子：每个数据集两组候选配置，用种子 7 选参，种子 11、29、47 各跑一次。仅将训练上限缩至 2 轮。
- 硬件与耗时：本地 CPU，原脚本重跑与核对共 7.15 秒。首次核对时新报告还未写完，待两个报告生成后重试通过。
- 结果：两组数据的划分、候选配置、最优轮次、8 个子模型权重和各项分数均完全一致。耗时未纳入一致性检查。短测不计入下文的 4090 实验。
