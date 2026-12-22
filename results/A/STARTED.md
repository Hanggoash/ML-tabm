# 任务 A 云端实验启动记录

正式首批训练于 **2026-12-22 12:44:13（北京时间）**启动。

- 服务器：`/root/autodl-tmp/ML-tabm`，分支 A，1×RTX4090D（24564 MiB）。
- 环境：Python3.10.8、Torch2.7.1+cu128、CUDA12.8；完整依赖检查和 GPU/BF16 预检通过。实际安装版本见 `environment_autodl_freeze.txt`。
- 数据：76 个公开数据/划分目录的 711 个文件已逐文件与校验过的公开归档匹配；数据保存在服务器 `paper/data/`。
- 首批：churn、california、house、adult、diamond、otto、higgs-small；MLP/TabM 各15种子，共210次训练，当前4个数据集组并行。每组完成后生成3组5模型集成。California 已完成的种子0复用。
- 首批仍缺：sberbank-housing、ecom-offers 的组内 TabReD 数据。
- 后续：`task-a-plan` 等首批成功完成后继续已准备数据上的四种深度模型实验；到2026-12-23 12:00或收到 `MONITOR_STOP` 停止后续队列。到期时间2026-12-23 12:10:21，已关闭到期转按量。

California 单种子验证结果（用于验证流程，不能代替15种子汇总）：

| 模型 | 种子 | 报告训练耗时 | 测试RMSE | 参数量 |
| --- | --- | --- | --- | --- |
| MLP | 0 | 58.619564秒 | 0.49621954396857787 | 45553 |
| TabM | 0 | 110.172093秒 | 0.4429676829599382 | 438688 |

来源为各自 `paper/exp/course/A/<模型>/california/0-evaluation/0/report.json`；两者的报告、预测文件、DONE均已确认存在。

SSH 登录后查看进度：

```bash
cd /root/autodl-tmp/ML-tabm
tail -f results/A/logs/bootstrap.log
python3 results/A/scripts/monitor_a.py --samples 1
tmux attach -t task-a
```

`Ctrl+B`，再按 `D` 可退出 tmux 观察而保持任务运行。无需重复启动 bootstrap；已有任务会继续在服务器后台运行。
