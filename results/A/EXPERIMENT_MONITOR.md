# A 实验卡监控与续跑

## 阶段自动汇总与提交（用户新增要求）

先读 `AUTO_COMMIT.md`。服务器 `task-a-results` 每30秒记录单种子/集成/模型/阶段提交；本机 `publish_a.py` 每30秒通过独立Git缓存正常推送A。每轮巡检检查两端状态与真实Git历史，必要时在没有同名后台进程时恢复记录/发布进程；不重启有效训练。可执行 `python3 results/A/scripts/publish_a.py --once --http-proxy http://127.0.0.1:7897` 补推送，网络失败明确记为待推送，不能称已上传GitHub。

服务器A正在自动产生提交，禁止在落后的本机A上自行提交实验结果，避免分叉；巡检的未提交日志/表格保留，再在同步服务器历史时独立处理。本机独立发布缓存不改工作区。不要覆盖 `stages/`、`auto_progress_results.csv`、`main_results.csv` 或远端自动日志；巡检继续使用原 progress/completed 表和证据归档。12:00最终检查同时要求补记、发布和备份；结束后停止两端后台进程。自动结果提交以验证完成的实际报告为依据，不用测试集选择配置。

时区：Asia/Shanghai（北京时间）。白天 08:00–21:59 每半小时检查；夜间 22:00–次日 07:59 每小时检查。两项 heartbeat 均绑定当前聊天，已核验 ACTIVE：

- 白天：`24537170-a330-457f-916f-c6323eaf84b6`
- 夜间：`b870cfbb-7e1b-402c-8653-5457805aacbd`

定时任务由本机 Codex 执行，本机需要保持唤醒、联网和应用可运行。服务器上的 tmux 训练及衔接队列独立运行。原库存监控已经购买成功，本任务不得重新租用。

## 连接和首轮检查

本地仓库：`/Users/jason/Desktop/机器学习/大作业/ML-tabm`，A 分支。远程：`root@connect.cqa1.seetacloud.com`，SSH 端口 `21931`；项目 `/root/autodl-tmp/ML-tabm`，A 分支。

使用 `paper/local/experiment-monitor/id_ed25519` 专用密钥；父目录权限 700，私钥权限 600，Git 已忽略。不要把密码、私钥、平台令牌或机器人签名写入监控提示、日志、归档或 Git。

本地执行：

```bash
python3 results/A/scripts/check_training.py --backup
```

该命令采样 GPU，读取进程、日志、资源和已完成种子，保存到 `paper/local/experiment-monitor/latest.json`，并下载小型证据归档到同目录。归档保留 A 的配置、DONE、报告、脚本、日志和小型表格；不含数据集、权重和预测数组。不得将这种小型备份描述为完整模型备份。

备份完成后，用 `python3 results/A/scripts/summarize_a_progress.py <本轮证据归档>` 更新 `progress_results.csv` 和 `completed_results.csv`。前者明确记录各行的已完成种子数，后者只列出全部 15 种子已完成的模型-数据集；五模型集成数量单独列出。均值、样本标准差、训练耗时和参数量均读取归档内带 DONE 的实际报告。两张表是阶段结果，完整任务结束前不作整体论文复现结论。

直接连接时用参数数组或正确 shell 引号：

```bash
ssh -i paper/local/experiment-monitor/id_ed25519 -p 21931 -o BatchMode=yes root@connect.cqa1.seetacloud.com
```

非交互 SSH 没有 conda PATH，检查脚本用 `/root/miniconda3/bin/python`。训练用 `/root/autodl-tmp/ML-tabm/paper/local/a-blackwell-env/bin/python`。

## 实验顺序和调整

1. `task-a` 执行原 bootstrap：安装固定环境、下载 7 个公开数据集、GPU 预检、california 单种子短跑，然后 MLP/TabM 7 数据集 × 15 种子及五模型集成。先核实真实进程和报告，再登记成功。
2. `task-a-plan` 执行 `supervise_a.py`，等待 bootstrap 成功结束，然后按下载回执重新校验现有公开数据包 SHA256，安全解压 A 清单中其余可用数据集，不覆盖已有目录。随后对所有已准备数据集执行 core，默认最多 4 个数据集并发。已有 DONE 被原 run_a.py 校验并跳过。bootstrap 中断或重启时保持队列存活并标记 waiting_for_pipeline_recovery，等待恢复完成；不会自行重复启动失败的 bootstrap，也不会在短暂的进程空档启动 core。
3. 核实有效 GPU 利用率和每种子的耗时。若四进程发生 OOM、CPU/RAM 饱和或吞吐下降，下调并发；若 GPU 持续低利用率且有资源余量，增加未完成的数据集任务。不得只为占显存启动无关负载。并发控制文件是远程 `results/A/logs/monitor_workers.txt`，值 1–4。run_a.py 在请求至少 5 种子时于启动读取此文件，明确打印覆盖后的 worker 数，因此 priority 和 core 的下一次启动都遵循该策略；单种子校验保持原并发。文件不存在时使用 CLI 数值。不要声称它可以调整正在运行的进程。
4. 优先补全四个深度模型：mlp、tabm、mlp-piecewiselinear、tabm-mini-piecewiselinear。有余量再准备其余公开数据集、GBDT 或已有任务 A 的可选实验；不重新做完整调参，不操作 B–E 输出，不改官方目录。TabReD 缺失时明确记录并先跑可用数据。
5. 每次检查对照上次 `latest.json`，关注完成种子增量、日志修改时间、安装/下载进展、OOM/NaN/Traceback、GPU 多次采样、CPU/RAM和至少 10 GiB 磁盘预留。监控报告的 cgroup 字段是本实例资源上限，/proc/meminfo 和系统 load average 来自宿主机，不能当作实例独占资源。使用验证集判断训练异常，不根据测试集调参。不要因为一次 GPU 瞬时 0% 杀掉有效训练。
6. 运行任何新队列前检查 tmux 和真实训练 PID，确保同一个输出目录没有写入者。run_a.py 新增进程文件锁，第二个队列会在预检和训练之前拒绝运行；该行为已在本地真实进程验证。先解释故障，再修复、续跑；不覆盖 DONE，不删不明检查点。实际调整和结果追加到 `results/A/LOG.md`，小型原始结果放 `paper/exp/course/A/`；禁止提交凭据、大文件或其他成员的内容。

## 到期和停止

记录中的实例 `4f6a469bd1-6aa292b7` 为 1×RTX 4090D，包日已付 ¥42.75，到期 **2026-12-23 12:10:21 +08:00**，已记录关闭到期转按量。每轮检查平台或最新回执如有可用更新；本任务不自动续费、扩盘、购买或转按量。

队列硬性设置 2026-12-23 12:00 后不再启动 core，并在运行时请求正常停止，为最后备份留时间。12:00 的白天巡检须下载最终小型结果、汇总未完成项，并核实活动训练已停止；必要时在到期前再备份一次。远程 `results/A/logs/MONITOR_STOP` 可阻止队列或请求停止 core；它不会释放实例或删除数据。

用户停止、全部授权任务完成、实例释放或到期时，最后备份并通过 automation_update 暂停两项 heartbeat。不得让到期后的连接失败触发新购买。

## 初始状态（2026-12-22 12:24）

实际检查：RTX 4090D 24564 MiB，GPU 0%，显存 1 MiB；16 核、约 62 GiB RAM，数据盘可用约 50 GiB。task-a 正在下载安装 PyTorch 2.7.1/cu128，尚无真实训练结果。直接访问 Hugging Face 失败，正在核实服务器网络加速环境；不得将环境安装记为实验完成。

12:31 更新：镜像下载已完成，公开包 SHA256 `d8038250c20a83f241bab822c32b71c622c032b8c25559e9ab26caeafca5385d`、1034147840 字节，下载脚本验证通过。已安全补齐 A 清单中的其余公开数据，实际可用 **76 个数据集-划分、299 份模型配置**（不是训练完成数量）；7 个 TabReD 目录尚缺。PyTorch 已安装，固定科学计算依赖仍在安装。task-a-plan 的真实状态为 waiting_for_existing_pipeline。首次小型备份已下载并验证归档条目。

12:44 更新：环境和 GPU 预检已通过。California 的 MLP seed 0 已生成 DONE、报告和预测，TabM seed 0 正在训练；没有 15 种子统计结果。监控将 worker 策略设为 4，并通过真实 dry-run 核验下次 priority 将采用 14 份配置、7 组、15 种子、4 组并发；正在运行的单种子校验保持 1 组。supervisor 已修正为在 bootstrap 重启空档持续等待，真实日志已记录 recovery → existing_pipeline 转换。最新小型备份为 `paper/local/experiment-monitor/evidence-20261222-124359.tar.gz`。

13:00 巡检（快照 12:59:47）：首批 210 个种子训练已完成 110 个。churn 和 house 的 MLP/TabM 均完成 15 种子与三份五模型集成；共 6 个模型-数据集完成 15 种子，共 18 份集成报告。真实四组训练进程存活，GPU 三次采样 99%、98%、98%，显存 13575MiB、44–45°C，实例 RAM 使用约 15.34GiB/62GiB，磁盘可用约 40.27GiB。保持四组并发，后续 core 队列等待首批成功完成。证据归档 `evidence-20261222-125951.tar.gz` 已保存，阶段 CSV 已同步到本地和远程 A 目录。
