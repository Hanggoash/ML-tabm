# A 阶段自动汇总与细粒度 Git 提交

服务器 `task-a-results` 独立运行 `auto_commit_a.py`，每30秒检查一次已稳定至少2秒的 DONE/report.json；不启动或中断训练。后台只有一个记录进程，提交有跨进程单锁。已有完成结果会补记；重启后按 Git 中的文件内容去重。模型、数据目录、种子和集成成员都与实际配置核对，非法或未完成报告不计作成功。

提交分为：每个种子一次、每个五模型集成组一次、每个模型×数据集的15种子汇总一次、三组集成汇总一次，以及 priority/core 可用数据阶段完成时各一次。总表只在数据变化时更新并独立提交。每次提交正文和 LOG.md 记录实际指标、报告时间、参数量及来源。回归 score 为负 RMSE，越大越好；均值和 n−1 样本标准差直接复用公共 `course_metrics.py`。这里是数据集/划分的进度表，正式跨划分统计、提升和排名仍用公共 compare 流程。并行队列的 report.time 不可用于训练效率对比，列名明确为 report_seconds 并标记计时环境；独占计时结果另行实验。

输出：

- `stages/runs/<模型>/<数据集>/<阶段>/<编号>.csv`：单次指标及源报告。
- `stages/models/<模型>/<数据集>/{seeds,ensemble}.csv`：15种子与三组集成汇总。
- `auto_progress_results.csv`：包含 partial 状态的实时汇总，与原巡检表互不覆盖。
- `main_results.csv`：只纳入15种子完整组，集成报告数量单列。
- `stages/phases/{priority,core}.csv/.md`：全部可用配置完成15种子和三组集成后生成。未到位TabReD、缺失官方配置、GBDT/选做项仍需独立补齐；不将可用数据完成描述为任务A全部完成。

服务器启动命令：

```bash
python results/A/scripts/auto_commit_a.py --interval 30
```

本机 `publish_a.py` 每30秒通过既有 SSH 密钥拉取服务器 A 提交，在 `paper/local/a-stage-publisher/repository.git` 独立缓存中向 GitHub origin/A 正常推送。拒绝强推和分叉；网络失败保留服务器提交并重试。本机必须保持唤醒、联网，已存在的本机代理也需要可用。服务器不保存 GitHub 凭据。

```bash
python3 results/A/scripts/publish_a.py --interval 30 --http-proxy http://127.0.0.1:7897
```

推送进程只操作独立缓存，不覆盖本机工作区的巡检日志。GitHub/server A 是实验提交的权威历史；本机工作区需要在保留未提交巡检内容后快进同步。服务器推进期间，不在旧的本机 A 历史上另行提交实验结果，以免产生分叉。保留本机修改，并在同步时单独处理。

状态及错误分别在服务器 `paper/local/a-stage-recorder/`、本机 `paper/local/a-stage-publisher/` 的 `status.json/error.json`。判断成功以最新 status 和实际 Git 历史为准，不以旧 error 文件为准。两处 `STOP` 文件可停止对应后台进程；使用 `--once` 可完成单次补记或发布。两进程到2026-12-23 12:10:21北京时间做最后一轮后结束；12:00巡检须确保最终结果已备份与发布，避免到期网络断开。

提交使用独立 Git index 和 HEAD 比较交换，只更新本次白名单文件的常规 index；已有其他暂存项保留。本次文件有外部暂存改动时拒绝提交并重试，不覆盖他人暂存。白名单只允许 A 的 TOML、report.json、DONE、阶段CSV/Markdown、总表和日志；单文件不超过10MB，数据、模型、预测、凭据均不提交。

验证：`python3 results/A/scripts/check_auto_commit_a.py` 在临时 Git 仓库覆盖部分/完整汇总、24个细粒度提交、重复和并发去重、非法NaN报告拒绝、权重排除及外部暂存保留。
