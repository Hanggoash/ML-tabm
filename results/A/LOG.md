# A：Baseline 复现：实验日志

记录格式见仓库根目录 AGENTS.md 第 3 节，新记录追加在文件末尾。

## 2026-12-22 上卡前工具准备与 AutoDL 流程核实

- 目的：在任务 A 正式租卡前准备配置、环境安装、预检和断点续跑，并核实平台使用方式。
- 代码版本：基于 `b3bdcb4f9`（分支 A）；本次新增准备工具尚未提交。
- 命令：`python results/A/scripts/prepare_a.py generate`；`python results/A/scripts/run_a.py --phase priority --dry-run`；`paper/local/a-cpu-310/bin/python paper/local/check_a_pipeline.py`。
- 配置：327 份官方来源配置放在 `paper/exp/course/A/`；缺少的 5 份 Mercedes 配置单独登记。首批计划为 18 个模型配置、9 个数据集组、15 种子。
- 数据集 / 种子：CPU 集成验证仅使用隔离临时目录内的合成回归、二分类数据，各四种模型、种子 0–4，共 40 次短训练及 8 次五模型集成；没有使用或下载真实课程实验数据。
- 硬件与环境：本地 macOS arm64 CPU，Python 3.10.20、Torch 2.7.1；不是 RTX PRO 6000 性能测试。
- 结果：四种模型均生成 DONE、报告、检查点和有限数值预测，五模型集成通过；重跑已完成的 TabM 评估后检查点时间戳不变。初期测试夹具的目录符号链接和分类预处理设置问题已修正，正式官方源码未修改。
- 平台核实：仅查看已登录页面与官方文档；账户无实例、余额 0，当前主机空闲 GPU 为 0/8。未充值、开机、上传或初始化存储。
- 结论 / 问题：详见 `AUTODL_GUIDE.md`、`BEFORE_GPU.md`。无卡模式资源为 0.5 核/2GB，仅安排轻量准备；目标 Linux/CUDA 环境、真实数据短跑及 GBDT 准备仍未完成。本条不包含论文复现指标或目标 GPU 实测耗时。

## 2026-12-22 RTX 4090库存监控与一次购买控制准备

- 目的：按用户明确授权，发现可用原版RTX 4090后租一张、包日一天，含扩容总费用不超过80元，禁止自动续费。
- 代码版本：分支A，本地准备文件尚未提交。
- 工具：`results/A/scripts/autodl_watch.py`记录库存和唯一购买意图；`autodl_bootstrap.sh`用于目标Linux实例启动首批实验；流程见`AUTODL_WATCH.md`。
- 验证：模拟检查通过，覆盖型号严格匹配、矛盾库存、超过80元、旧快照、未知主机、重复claim及错误回执。`bash -n`通过。模拟测试没有浏览器或付款操作。
- 实际平台状态：本会话检查到RTX 4090为0/1736，账户可用余额100元，实例数量0。未付款或开机。
- 问题：普通实例公开API没有库存/包日创建接口；Pro创建只支持按量。独立stdio工具客户端不能复用当前应用授权，Codex CLI也尚未登录。后台运行方式待用户选择；当前仅由本会话进行网页检查。

## 2026-12-22 切换为当前浏览器监控

- 用户最终选择：每次直接在当前浏览器窗口查看，不再使用独立CLI监控，无需命令行登录。
- 方法：同一个AutoDL市场标签页切换六个地区；等待地区主机列表同步，记录原版RTX 4090标签。每轮之后等待30秒；发现候选后重新选择包日、单卡及具体主机。
- 实际观察：西北B为0/1736，北京B为0/1344，重庆A为0/332，内蒙B为0/1704；北京A和佛山未列出该型号，不能当成已查询到零库存。没有租用、扣费或GPU实验结果。
- 工具改进：状态账本按地区分别保存库存，防止把地区数量误认为全平台汇总。模拟检查通过，覆盖地区混淆和原有预算、型号、重复购买限制；远程bootstrap脚本语法检查通过。
- 传输准备：`prepare_autodl_bundle.py`将真实A分支Git历史和当前A脚本/配置打包到Git忽略目录，不包含本地数据、虚拟环境或凭据。目标Linux环境与真实数据训练仍须租卡后实测。
- 监控边界：依赖当前会话、电脑唤醒和浏览器登录；不创建定时自动化或CLI后台进程。

## 2026-12-22 AutoDL HTTP监控：5线程与飞书通知

- 目的：按用户更新后的4090/4090D、单卡包日1天、总计≤¥80授权，实现地区库存并发查询和唯一购买。
- 代码版本：b3bdcb4f922de93cae25f9f553a5f1d63ad984a4（分支A，当前A脚本未提交）。
- 配置：results/A/scripts/autodl_watch_policy.json；程序autodl_http_watch.py；接口与静态源码证据autodl_api_evidence.json。
- 实现：最多5线程轮转6地区，约30秒一轮；threading单锁与fcntl进程锁；提交前持久化意图；创建订单与支付分开；订单型号/镜像/卡数/天数/价格核对；未知结果不重试；成功关闭到期转按量并保存回执。
- 通知：按用户新要求取消Codex CLI唤醒，使用飞书签名webhook。首次无密钥测试被19021拒绝；用户提供签名密钥后真实测试收到成功响应。两种凭据均仅在Git忽略目录、权限600。
- 验证：python3 results/A/scripts/check_autodl_http_watch.py，11项离线模拟测试通过；原浏览器账本测试通过；真实只读once通过。未使用实际付款测试接口。
- 首批磁盘：采用50GiB免费盘，不付费扩容；7公开集14模型报告参数张量估算约2.74GB（模型与Adam，15种子），不是完整磁盘实测。Bootstrap新增安装前25GiB、下载后10GiB空闲检查。
- 实验状态：尚未租用、尚未产生订单或扣费、尚未运行真实GPU训练。下一步启动已授权监控，成功后核实回执并部署。

- 监控启动验证：后台PID 21087，模式http，已完成6地区首轮查询；当前watching、purchase_count=0。飞书签名测试成功；未租用。实际运行状态以Git忽略目录state.json为准。

## 2026-12-22 昼夜实验监控与队列衔接

- 目的：按北京时间 08:00–21:59 每半小时、22:00–07:59 每小时检查当前实验卡，及时修复和规划 A 实验。
- 代码版本：b3bdcb4f922de93cae25f9f553a5f1d63ad984a4（A，监控工具及 A 准备文件尚未提交）。
- 连接：当前 RTX4090D 实例，专用 SSH 密钥保存在 Git 忽略目录，未在提示或结果中保存密码。
- 命令：`python3 results/A/scripts/check_training.py --backup`；远程 `monitor_a.py --save`；tmux `task-a-plan` 执行 `supervise_a.py`。
- 定时任务：白天 24537170-a330-457f-916f-c6323eaf84b6、夜间 b870cfbb-7e1b-402c-8653-5457805aacbd，均 ACTIVE，绑定当前聊天；依赖本机保持唤醒、联网及 Codex 运行。
- 真实数据准备：现有镜像下载已完成，1034147840 字节，SHA256 d8038250c20a83f241bab822c32b71c622c032b8c25559e9ab26caeafca5385d；复核后安全补齐其余公开目录。实际可用 76 个数据集-划分、299 份模型配置；7 个 TabReD 目录未到位。这些数字是数据准备量，不是训练结果。
- 当前实验状态（12:31 检查）：GPU 0%、显存约 1MiB，无已完成种子；PyTorch2.7.1/cu128 已安装，其他固定依赖仍在安装。task-a-plan 的真实状态 waiting_for_existing_pipeline；未记录任何论文复现指标。
- 队列规划：原 task-a 优先运行 MLP/TabM 对照组，成功完成后衔接四种深度模型 core，默认最多四个数据集并发；校验和跳过已完成种子，预留至少 10GiB 磁盘。run_a.py 增加进程文件锁，避免两个队列同时写入输出。
- 验证：三个新增 Python 脚本编译通过；本地真实第二个 run_a 进程在锁被占用时于预检和训练前拒绝启动；远程专用密钥连接、GPU/进程采样、cgroup 资源读取和小型证据备份均实际通过。备份包含配置、报告和日志，不含模型权重、数据集及预测数组。
- 到期：2026-12-23 12:10:21 +08:00；队列 12:00 正常停止并准备最后备份，不自动续费、扩盘、转按量或新增租用。操作规程见 EXPERIMENT_MONITOR.md。

## 2026-12-22 12:36 白天巡检：安装重试与衔接队列恢复

- 目的：检查当前环境准备、训练进程、GPU 和备份；与 12:33 快照对照。
- 实际检查（12:34:42）：完成种子仍为 0，GPU 三次采样均 0%，显存 1MiB、30°C；实例 cgroup 上限 16 核/62GiB，内存使用约 8.87GiB，可用磁盘约 42.20GiB，无已完成产物错误。
- 进展：76 个公开数据集-划分保持就绪；原依赖安装出现 cryptography 版本回溯。旧 pip 进程随后被取消，12:35:34 已有新的 task-a 启动，使用现有 wheelhouse，并补充 cryptography==45.0.7；本轮没有取消或重启该安装进程。
- 调整：原 task-a-plan 因 bootstrap 中断退出且状态 blocked。本轮检查没有活动的衔接队列后，仅恢复 task-a-plan，等待当前真实 bootstrap 完成，避免首批结束后卡空闲；未启动重复训练或覆盖结果。
- 备份：已下载 evidence-20261222-123447.tar.gz，113514 字节，保留本轮检查前的安装日志和小型证据，不含权重。
- 结论：当前仍为环境安装重试，尚无训练结果；新安装在推进，暂无用户操作要求。下次巡检重点确认依赖检查、GPU 预检及首批真实训练是否启动；若继续失败，依据最新日志修复。

## 2026-12-22T12:41:13.308392+08:00 priority: california

- 目的：任务 A priority 实验。
- 代码版本：b3bdcb4f922de93cae25f9f553a5f1d63ad984a4（分支 A）。
- 命令：`/root/autodl-tmp/ML-tabm/paper/local/a-blackwell-env/bin/python results/A/scripts/run_a.py --phase priority --datasets california --seeds 1 --workers 1`。
- 数据集 / 种子：california；0–0。
- GPU / 环境：{'torch': '2.7.1+cu128', 'cuda_runtime': '12.8', 'gpu': 'NVIDIA GeForce RTX 4090 D', 'capability': (8, 9)}。
- 运行记录：`results/A/run_status_priority_20261222-124113-308392.json`。
- mlp：completed；本次调用 64.1 秒；日志 `results/A/logs/mlp__california.log`。
- tabm：completed；本次调用 115.1 秒；日志 `results/A/logs/tabm__california.log`。
- 指标来源：对应 course/A 输出的 report.json；本次调用耗时包含续跑检查，不能当作单模型训练时间。

## 2026-12-22 12:44 巡检完成：首个真实种子与四组并发策略

- 目的：恢复稳定的实验衔接，确认真实训练启动并提高后续单卡利用率。
- 当前环境：现有 wheelhouse 修复已完成安装，GPU 预检通过；本轮复核离线依赖解析通过，保留已在运行的 task-a。科学模型、官方配置、数据划分和种子未改变。
- 实际结果：california / mlp / seed 0 已完成，来源 paper/exp/course/A/mlp/california/0-evaluation/0/report.json 和 DONE；报告 val score -0.4902495423664484、test score -0.49621954396857787，模型训练 time 0:00:58.619564。单种子结果不是 15 种子均值；没有使用测试集调参。
- 当前训练（12:43:55 快照）：california / tabm / seed 0 有真实 official_worker 进程，未完成；GPU 三次 10%、12%、12%，显存 2339MiB，35°C；空闲磁盘约 41.64GiB，完成产物校验无错误。
- 调整：supervise_a.py 改为在 bootstrap 中断后的进程空档保持 waiting_for_pipeline_recovery，等待修复；不会自行重复启动失败的 bootstrap。真实日志已确认从 recovery 转回 waiting_for_existing_pipeline。
- 调整：run_a.py 在至少五种子队列启动时读取 results/A/logs/monitor_workers.txt，值已设为 4，明确打印策略覆盖；单种子校验保持原并发。真实 dry-run 输出 14 model configs、7 dataset groups、15 seeds、4 concurrent groups，下一次 priority 与后续 core 生效；当前 TabM 单种子没有被中断。
- 验证：修改脚本编译通过，接续队列有真实存活进程；已有种子继续受完成文件校验及全队列进程锁保护。
- 备份：evidence-20261222-124359.tar.gz，319629 字节；含当前首个报告、配置、日志和监控代码，不含模型权重、数据集及预测数组。
- 下一轮：检查四组 priority 是否实际启动、种子增量与吞吐；若 OOM 或 CPU/RAM 饱和则降低下一次启动的并发，优先完成 7 个公开对照集的 MLP/TabM 15 种子和五模型集成，再接续 core。

## 2026-12-22T12:44:15.557320+08:00 priority: churn

- 目的：任务 A priority 实验。
- 代码版本：b3bdcb4f922de93cae25f9f553a5f1d63ad984a4（分支 A）。
- 命令：`/root/autodl-tmp/ML-tabm/paper/local/a-blackwell-env/bin/python results/A/scripts/run_a.py --phase priority --datasets churn california house adult diamond otto higgs-small --workers 2`。
- 数据集 / 种子：churn；0–14。
- GPU / 环境：{'torch': '2.7.1+cu128', 'cuda_runtime': '12.8', 'gpu': 'NVIDIA GeForce RTX 4090 D', 'capability': (8, 9)}。
- 运行记录：`results/A/run_status_priority_20261222-124415-557320.json`。
- mlp：completed；本次调用 106.0 秒；日志 `results/A/logs/mlp__churn.log`。
- tabm：completed；本次调用 200.8 秒；日志 `results/A/logs/tabm__churn.log`。
- 指标来源：对应 course/A 输出的 report.json；本次调用耗时包含续跑检查，不能当作单模型训练时间。

## 2026-12-22T12:44:15.557320+08:00 priority: house

- 目的：任务 A priority 实验。
- 代码版本：b3bdcb4f922de93cae25f9f553a5f1d63ad984a4（分支 A）。
- 命令：`/root/autodl-tmp/ML-tabm/paper/local/a-blackwell-env/bin/python results/A/scripts/run_a.py --phase priority --datasets churn california house adult diamond otto higgs-small --workers 2`。
- 数据集 / 种子：house；0–14。
- GPU / 环境：{'torch': '2.7.1+cu128', 'cuda_runtime': '12.8', 'gpu': 'NVIDIA GeForce RTX 4090 D', 'capability': (8, 9)}。
- 运行记录：`results/A/run_status_priority_20261222-124415-557320.json`。
- mlp：completed；本次调用 222.7 秒；日志 `results/A/logs/mlp__house.log`。
- tabm：completed；本次调用 493.7 秒；日志 `results/A/logs/tabm__house.log`。
- 指标来源：对应 course/A 输出的 report.json；本次调用耗时包含续跑检查，不能当作单模型训练时间。

## 2026-12-22 13:00 巡检：首批两组完整对照与GPU高利用率

- 目的：对照上一轮快照检查进度、资源和验证指标，保存可复查的小型阶段结果。
- 快照时间：12:59:47 +08:00；完成种子由上一轮 1 增至 110，首批计划为 14 份模型配置 × 15 种子 = 210 次训练；无完成产物错误。
- 完成组：MLP 的 adult、california、churn、house，以及 TabM 的 churn、house，均已完成 15 种子，每组有三份五模型集成报告。churn 和 house 的两个模型对照已完整；总计 6 个完成的模型-数据集组、18 份集成报告。
- 在跑组：MLP diamond、MLP otto、TabM adult、TabM california 有四个真实 official_worker 进程；日志持续推进，指标有限，未发现 OOM、NaN 或终止报错。
- 资源：GPU 三次 99%、98%、98%，显存 13575MiB/24564MiB，44–45°C；实例 RAM 约 15.34GiB/62GiB，CPU 上限 16 核、四个训练进程各约占一核；空闲磁盘 40.27GiB。维持四组并发，后续 core 仍等待首批成功完成。
- 评估警告核实：Otto 的概率和警告来自 float32 预测；实际 seed 0 的 test 预测全为有限概率，范围 0–1，最大概率和误差 2.384185791015625e-7。当前固定 sklearn1.3.1 评估完成，原官方评估逻辑保持不变。
- 整理工具：新增 summarize_a_progress.py，只读取证据归档中有 DONE 的实际报告；输出 progress_results.csv（明确标记部分完成和种子数）与 completed_results.csv（15 种子完成组），均值、样本标准差、集成指标、报告训练时间及参数量均可追溯到归档。
- 验证与备份：evidence-20261222-125951.tar.gz，846465 字节；汇总实际得到 110 份种子报告、6 个完成组和18份集成报告，与快照和训练日志一致。脚本与两张阶段表已同步到本地及远程 A 目录；不含权重或原始数据。
- 下一轮：跟踪其余公开对照集、完整15种子及集成，保持已有成功种子；确认 GPU 吞吐与磁盘余量，再由接续队列进入四模型 core。该阶段结果不代表全部43个数据集的复现结论。

## 2026-12-22T12:44:15.557320+08:00 priority: adult

- 目的：任务 A priority 实验。
- 代码版本：b3bdcb4f922de93cae25f9f553a5f1d63ad984a4（分支 A）。
- 命令：`/root/autodl-tmp/ML-tabm/paper/local/a-blackwell-env/bin/python results/A/scripts/run_a.py --phase priority --datasets churn california house adult diamond otto higgs-small --workers 2`。
- 数据集 / 种子：adult；0–14。
- GPU / 环境：{'torch': '2.7.1+cu128', 'cuda_runtime': '12.8', 'gpu': 'NVIDIA GeForce RTX 4090 D', 'capability': (8, 9)}。
- 运行记录：`results/A/run_status_priority_20261222-124415-557320.json`。
- mlp：completed；本次调用 631.5 秒；日志 `results/A/logs/mlp__adult.log`。
- tabm：completed；本次调用 1484.1 秒；日志 `results/A/logs/tabm__adult.log`。
- 指标来源：对应 course/A 输出的 report.json；本次调用耗时包含续跑检查，不能当作单模型训练时间。

## 2026-12-22T12:44:15.557320+08:00 priority: california

- 目的：任务 A priority 实验。
- 代码版本：b3bdcb4f922de93cae25f9f553a5f1d63ad984a4（分支 A）。
- 命令：`/root/autodl-tmp/ML-tabm/paper/local/a-blackwell-env/bin/python results/A/scripts/run_a.py --phase priority --datasets churn california house adult diamond otto higgs-small --workers 2`。
- 数据集 / 种子：california；0–14。
- GPU / 环境：{'torch': '2.7.1+cu128', 'cuda_runtime': '12.8', 'gpu': 'NVIDIA GeForce RTX 4090 D', 'capability': (8, 9)}。
- 运行记录：`results/A/run_status_priority_20261222-124415-557320.json`。
- mlp：completed；本次调用 718.8 秒；日志 `results/A/logs/mlp__california.log`。
- tabm：completed；本次调用 1962.4 秒；日志 `results/A/logs/tabm__california.log`。
- 指标来源：对应 course/A 输出的 report.json；本次调用耗时包含续跑检查，不能当作单模型训练时间。

## 2026-12-22T12:44:15.557320+08:00 priority: otto

- 目的：任务 A priority 实验。
- 代码版本：b3bdcb4f922de93cae25f9f553a5f1d63ad984a4（分支 A）。
- 命令：`/root/autodl-tmp/ML-tabm/paper/local/a-blackwell-env/bin/python results/A/scripts/run_a.py --phase priority --datasets churn california house adult diamond otto higgs-small --workers 2`。
- 数据集 / 种子：otto；0–14。
- GPU / 环境：{'torch': '2.7.1+cu128', 'cuda_runtime': '12.8', 'gpu': 'NVIDIA GeForce RTX 4090 D', 'capability': (8, 9)}。
- 运行记录：`results/A/run_status_priority_20261222-124415-557320.json`。
- mlp：completed；本次调用 632.8 秒；日志 `results/A/logs/mlp__otto.log`。
- tabm：completed；本次调用 1711.9 秒；日志 `results/A/logs/tabm__otto.log`。
- 指标来源：对应 course/A 输出的 report.json；本次调用耗时包含续跑检查，不能当作单模型训练时间。

## 2026-12-22 RTX4090D实例确认与远程部署

- 目的：使用已租用实例启动任务A首批实验。
- 代码版本：b3bdcb4f922de93cae25f9f553a5f1d63ad984a4（A，包含未提交的A配置及脚本传输包）。
- 实例：4f6a469bd1-6aa292b7，重庆A区，1×RTX4090D；实付¥42.75，包日1天，到期2026-12-23T12:10:21+08:00；已核实auto_trans_to_payg=0。没有重复创建或付款。
- 核验修正：实际instance/detail以instance_uuid标识实例，实例列表以uuid标识且包含型号快照与到期设置；支付后订单状态最终为success。原监控将已支付实例误记payment_unknown，按真实返回修正并补齐回执，11项模拟测试仍通过。
- 服务器检查：Python3.10.8；GPU为NVIDIA GeForce RTX4090D、24564MiB、驱动595.71.05；16CPU核、约62GiB内存，数据盘50GiB。连接前无实验进程。
- 部署：上传约17.6MB包，SHA256验证；在/root/autodl-tmp/ML-tabm安装A工作区；安装tmux；task-a会话后台执行autodl_bootstrap.sh，日志results/A/logs/bootstrap.log。
- 当前状态：安装依赖进行中，尚未完成GPU预检或训练，不记录为实验成功。成功租用与部署开始的飞书通知已确认发送。
- 2026-12-22 数据下载修复：服务器直连 Hugging Face 连接超时；`/etc/network_turbo` 明确输出平台已停止维护学术加速，未设置任何代理。AutoDL 官方文档列出的 `hf-mirror.com` 返回 HTTP 200，已在独立 `task-a-data` 会话下载公共归档。新增 `download_a_data.py`，按公开仓库 LFS 元数据的 1,034,147,840 字节与 SHA256 `d8038250c20a83f241bab822c32b71c622c032b8c25559e9ab26caeafca5385d` 校验后暂存解压七个首批公开集；校验和数据预检通过之前不计作实验完成。原 bootstrap 仍在安装 pinned 依赖，没有修改服务器上正在执行的脚本。


## 2026-12-22 昼夜实验监控与队列衔接

- 目的：按北京时间 08:00–21:59 每半小时、22:00–07:59 每小时检查当前实验卡，及时修复和规划 A 实验。
- 代码版本：b3bdcb4f922de93cae25f9f553a5f1d63ad984a4（A，监控工具及 A 准备文件尚未提交）。
- 连接：当前 RTX4090D 实例，专用 SSH 密钥保存在 Git 忽略目录，未在提示或结果中保存密码。
- 命令：`python3 results/A/scripts/check_training.py --backup`；远程 `monitor_a.py --save`；tmux `task-a-plan` 执行 `supervise_a.py`。
- 定时任务：白天 24537170-a330-457f-916f-c6323eaf84b6、夜间 b870cfbb-7e1b-402c-8653-5457805aacbd，均 ACTIVE，绑定当前聊天；依赖本机保持唤醒、联网及 Codex 运行。
- 真实数据准备：现有镜像下载已完成，1034147840 字节，SHA256 d8038250c20a83f241bab822c32b71c622c032b8c25559e9ab26caeafca5385d；复核后安全补齐其余公开目录。实际可用 76 个数据集-划分、299 份模型配置；7 个 TabReD 目录未到位。这些数字是数据准备量，不是训练结果。
- 当前实验状态（12:31 检查）：GPU 0%、显存约 1MiB，无已完成种子；PyTorch2.7.1/cu128 已安装，其他固定依赖仍在安装。task-a-plan 的真实状态 waiting_for_existing_pipeline；未记录任何论文复现指标。
- 队列规划：原 task-a 优先运行 MLP/TabM 对照组，成功完成后衔接四种深度模型 core，默认最多四个数据集并发；校验和跳过已完成种子，预留至少 10GiB 磁盘。run_a.py 增加进程文件锁，避免两个队列同时写入输出。
- 验证：三个新增 Python 脚本编译通过；本地真实第二个 run_a 进程在锁被占用时于预检和训练前拒绝启动；远程专用密钥连接、GPU/进程采样、cgroup 资源读取和小型证据备份均实际通过。备份包含配置、报告和日志，不含模型权重、数据集及预测数组。
- 到期：2026-12-23 12:10:21 +08:00；队列 12:00 正常停止并准备最后备份，不自动续费、扩盘、转按量或新增租用。操作规程见 EXPERIMENT_MONITOR.md。

- 2026-12-22 安装兼容性修正：服务器 pip 因 TensorBoard 的间接依赖 cryptography 与固定 typing-extensions 反复回溯。参考本机 40 次隔离短训练实际环境，将 cryptography 固定为 45.0.7；先复制 51 份已下载 wheel 到服务器 Git 忽略的 a-wheelhouse，再中断仅属于 A 环境的 pip 进程，保留 bootstrap_install_attempt1.log。旧 bootstrap 已退出后才同步修正并重启 task-a；模型、数据划分、优化器配置未修改。
- 公开数据完整性：服务器 76 个公开数据/划分目录、711 个文件共 333,190,415 字节与已校验归档逐文件 SHA256 匹配，验证时间 2026-12-22T12:33:24+08:00；证据 results/A/logs/public_data_inventory.json。


## 2026-12-22 12:36 白天巡检：安装重试与衔接队列恢复

- 目的：检查当前环境准备、训练进程、GPU 和备份；与 12:33 快照对照。
- 实际检查（12:34:42）：完成种子仍为 0，GPU 三次采样均 0%，显存 1MiB、30°C；实例 cgroup 上限 16 核/62GiB，内存使用约 8.87GiB，可用磁盘约 42.20GiB，无已完成产物错误。
- 进展：76 个公开数据集-划分保持就绪；原依赖安装出现 cryptography 版本回溯。旧 pip 进程随后被取消，12:35:34 已有新的 task-a 启动，使用现有 wheelhouse，并补充 cryptography==45.0.7；本轮没有取消或重启该安装进程。
- 调整：原 task-a-plan 因 bootstrap 中断退出且状态 blocked。本轮检查没有活动的衔接队列后，仅恢复 task-a-plan，等待当前真实 bootstrap 完成，避免首批结束后卡空闲；未启动重复训练或覆盖结果。
- 备份：已下载 evidence-20261222-123447.tar.gz，113514 字节，保留本轮检查前的安装日志和小型证据，不含权重。
- 结论：当前仍为环境安装重试，尚无训练结果；新安装在推进，暂无用户操作要求。下次巡检重点确认依赖检查、GPU 预检及首批真实训练是否启动；若继续失败，依据最新日志修复。

- 安装收尾：PIP_FIND_LINKS 默认仍会优先选择索引中的相同版本，所以 setup_blackwell.sh 增加可选 A_WHEELHOUSE 离线安装；补齐 pycparser、cloudpickle、pyasn1、greenlet、oauthlib，失败尝试保留独立日志。最终 pip check 通过，七公开集完整 GPU 预检 errors=[]，Torch2.7.1+cu128/CUDA12.8/RTX4090D。California 的 MLP 单种子真实训练已启动；短跑和首批完成状态待后续实际报告确认。


## 2026-12-22 California 验证完成与首批正式启动

- 目的：确认实际 RTX4090D 上的完整训练、检查点加载和评估成功，并启动 B/C 对照组。
- 代码版本：b3bdcb4f922de93cae25f9f553a5f1d63ad984a4（A），加本轮 A 环境与运行脚本；未修改官方训练源码。
- 命令：`A_WHEELHOUSE=/root/autodl-tmp/ML-tabm/paper/local/a-wheelhouse bash results/A/scripts/autodl_bootstrap.sh`；内部先跑 California 两模型各1种子，再运行七公开集15种子。
- 配置 / 数据：course/A/mlp 与 course/A/tabm 的 California 官方超参数；种子0；已完成种子复用。
- 实际验证结果：MLP time=0:00:58.619564、test RMSE=0.49621954396857787、45553参数；TabM time=0:01:50.172093、test RMSE=0.4429676829599382、438688参数。仅单种子验证，不作为复现均值。对应 report.json/DONE 已同步本机；预测保留服务器。
- 正式队列启动时间：2026-12-22T12:44:13+08:00；七公开集×两模型×15种子=210次训练，monitor_workers.txt 实际设置4。真实进程和 GPU 显存使用已确认。
- 2026-12-22T12:46:07+08:00 快照：27个种子已完成，artifact_errors=[]；GPU瞬时利用率91%、显存2913MiB；数据盘空闲41.06GiB。这是单次采样，不能代表平均效率。
- 首批结论：训练已实际启动，尚未完成210次训练或正式统计。sberbank-housing/ecom-offers数据仍待组内提供。已发送并确认飞书启动通知。后续 task-a-plan 等首批成功完成再运行现有数据的 core；到2026-12-23 12:00停止后续队列，实例到期2026-12-23 12:10:21，禁止转按量。


## 2026-12-22 保存已有巡检工具与阶段快照

- 完成内容：保存先前监控会话创建的检查脚本、归档汇总脚本与110种子阶段快照，保持其已有结果。
- 来源：13:00巡检记录及evidence-20261222-125951.tar.gz；此提交不表示当前总进度或全任务完成。


## 2026-12-22 自动阶段汇总与细粒度提交程序

- 完成内容：新增独立DONE观察程序auto_commit_a.py，单种子、集成组、模型汇总、可用数据阶段分别提交；Git单锁、独立index、白名单与内容去重。
- 汇总：使用实际report指标、n−1标准差、report.time、参数量，partial单独标记，未到位数据不记完成。
- 验证：临时真实Git仓库24次细粒度提交通过；重复/并发不重复提交、NaN拒绝、权重排除、外部暂存保留。
- 状态：程序已验证，部署与实际运行提交将在后续日志中核实。


## 2026-12-22 同步组长A分支新统计规范

- 完成内容：合并origin/A（80b28162d）公共汇总与main43口径更新；官方训练源码不变。
- 口径修正：自动进度表均值/样本标准差复用course_metrics.py；并行report时间明确不能用于独占效率对比，跨划分正式统计另用公共脚本。
- 快照记录纠正：3114797c9提交正文引用了13:00旧快照，实际纳入表格来自evidence-20261222-133219.tar.gz，包含178种子、10个15种子完整组、30个集成报告；以该提交内CSV和归档为准。
- 验证：更新后的临时Git完整测试已重新运行；服务器部署尚待下条实证记录。


## 2026-12-22 自动发布与运行约定

- 完成内容：publish_a.py通过本机独立bare缓存拉取服务器A并正常推送GitHub，网络失败重试、拒绝强推/分叉，不覆盖本机巡检修改。
- 文档：AUTO_COMMIT.md和EXPERIMENT_MONITOR.md明确后台进程、细粒度提交、白名单、最终备份及两端状态检查。
- 网络验证：直连GitHub超时；通过既有127.0.0.1:7897代理成功读取并fetch组长A分支，后续发布使用该代理。
- 状态：准备部署到正在训练的服务器，不需要中断训练；实际提交和推送将在部署后核验。

## 2026-12-22T13:38:05+08:00 mlp / adult / seed 0 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：adult；seed 0。
- 实际验证 score=0.8587440503608168；test score=0.8555985504575886。
- 报告秒数=38.29968；参数量=525602；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/adult/0-evaluation/0/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:05+08:00 mlp / adult / seed 1 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：adult；seed 1。
- 实际验证 score=0.857362198679564；test score=0.8540015969535041。
- 报告秒数=46.339221；参数量=525602；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/adult/0-evaluation/1/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:06+08:00 mlp / adult / seed 2 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：adult；seed 2。
- 实际验证 score=0.857976354982343；test score=0.8532645414900805。
- 报告秒数=37.988139；参数量=525602；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/adult/0-evaluation/2/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:07+08:00 mlp / adult / seed 3 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：adult；seed 3。
- 实际验证 score=0.855980346998311；test score=0.8583625084454272。
- 报告秒数=34.444412；参数量=525602；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/adult/0-evaluation/3/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:08+08:00 mlp / adult / seed 4 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：adult；seed 4。
- 实际验证 score=0.8565945033010901；test score=0.8532645414900805。
- 报告秒数=44.252282；参数量=525602；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/adult/0-evaluation/4/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:08+08:00 mlp / adult / seed 5 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：adult；seed 5。
- 实际验证 score=0.855980346998311；test score=0.8538173330876482。
- 报告秒数=40.239702；参数量=525602；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/adult/0-evaluation/5/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:09+08:00 mlp / adult / seed 6 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：adult；seed 6。
- 实际验证 score=0.857976354982343；test score=0.8533259627786991。
- 报告秒数=44.255524；参数量=525602；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/adult/0-evaluation/6/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:10+08:00 mlp / adult / seed 7 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：adult；seed 7。
- 实际验证 score=0.8552126516198373；test score=0.8523432221608009。
- 报告秒数=37.975544；参数量=525602；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/adult/0-evaluation/7/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:10+08:00 mlp / adult / seed 8 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：adult；seed 8。
- 实际验证 score=0.8569015814524796；test score=0.8546158098396904。
- 报告秒数=37.855547；参数量=525602；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/adult/0-evaluation/8/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:11+08:00 mlp / adult / seed 9 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：adult；seed 9。
- 实际验证 score=0.8562874251497006；test score=0.8544315459738345。
- 报告秒数=45.65548；参数量=525602；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/adult/0-evaluation/9/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:12+08:00 mlp / adult / seed 10 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：adult；seed 10。
- 实际验证 score=0.8550591125441425；test score=0.8552300227258768。
- 报告秒数=44.105951；参数量=525602；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/adult/0-evaluation/10/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:12+08:00 mlp / adult / seed 11 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：adult；seed 11。
- 实际验证 score=0.855980346998311；test score=0.8538787543762668。
- 报告秒数=37.15912；参数量=525602；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/adult/0-evaluation/11/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:13+08:00 mlp / adult / seed 12 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：adult；seed 12。
- 实际验证 score=0.8545984953170582；test score=0.8531416989128432。
- 报告秒数=38.456662；参数量=525602；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/adult/0-evaluation/12/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:14+08:00 mlp / adult / seed 13 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：adult；seed 13。
- 实际验证 score=0.8581298940580377；test score=0.8556599717462072。
- 报告秒数=45.961667；参数量=525602；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/adult/0-evaluation/13/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:15+08:00 mlp / adult / seed 14 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：adult；seed 14。
- 实际验证 score=0.8558268079226163；test score=0.8532031202014618。
- 报告秒数=45.397701；参数量=525602；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/adult/0-evaluation/14/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:15+08:00 mlp / adult / ensemble 0 (seeds 0,1,2,3,4) 完成

- 阶段：0-ensemble-5；模型：mlp；数据集/划分：adult；ensemble 0 (seeds 0,1,2,3,4)。
- 实际验证 score=0.8569015814524796；test score=0.8563356059210122。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/adult/0-ensemble-5/0/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:16+08:00 mlp / adult / ensemble 1 (seeds 5,6,7,8,9) 完成

- 阶段：0-ensemble-5；模型：mlp；数据集/划分：adult；ensemble 1 (seeds 5,6,7,8,9)。
- 实际验证 score=0.8570551205281745；test score=0.8551686014372581。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/adult/0-ensemble-5/1/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:17+08:00 mlp / adult / ensemble 2 (seeds 10,11,12,13,14) 完成

- 阶段：0-ensemble-5；模型：mlp；数据集/划分：adult；ensemble 2 (seeds 10,11,12,13,14)。
- 实际验证 score=0.8565945033010901；test score=0.8554757078803513。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/adult/0-ensemble-5/2/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:18+08:00 seeds 模型汇总完成

- 模型/数据集：mlp / adult；15种子全部完成。
- test score均值=0.8542759453760006；样本标准差=0.0014875525772252323。
- 五模型集成组数=0；集成均值=。
- 平均每种子报告秒数=41.22577546666667（report.time；并行队列，不可用于效率对比）。
- 来源：paper/exp/course/A/mlp/adult；汇总：results/A/stages/models/mlp/adult/seeds.csv。

## 2026-12-22T13:38:18+08:00 ensemble 模型汇总完成

- 模型/数据集：mlp / adult；15种子全部完成。
- test score均值=0.8542759453760006；样本标准差=0.0014875525772252323。
- 五模型集成组数=3；集成均值=0.8556599717462072。
- 平均每种子报告秒数=41.22577546666667（report.time；并行队列，不可用于效率对比）。
- 来源：paper/exp/course/A/mlp/adult；汇总：results/A/stages/models/mlp/adult/ensemble.csv。

## 2026-12-22T13:38:19+08:00 mlp / california / seed 0 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：california；seed 0。
- 实际验证 score=-0.4902495423664484；test score=-0.49621954396857787。
- 报告秒数=58.619564；参数量=45553；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/california/0-evaluation/0/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:20+08:00 mlp / california / seed 1 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：california；seed 1。
- 实际验证 score=-0.4857487578766354；test score=-0.48975540410906593。
- 报告秒数=71.077555；参数量=45553；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/california/0-evaluation/1/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:20+08:00 mlp / california / seed 2 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：california；seed 2。
- 实际验证 score=-0.48640792069483657；test score=-0.49252077959247903。
- 报告秒数=67.596349；参数量=45553；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/california/0-evaluation/2/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:21+08:00 mlp / california / seed 3 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：california；seed 3。
- 实际验证 score=-0.4932726145711344；test score=-0.49208184273785005。
- 报告秒数=54.021719；参数量=45553；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/california/0-evaluation/3/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:22+08:00 mlp / california / seed 4 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：california；seed 4。
- 实际验证 score=-0.49496912200064064；test score=-0.4994009721134672。
- 报告秒数=46.155912；参数量=45553；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/california/0-evaluation/4/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:22+08:00 mlp / california / seed 5 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：california；seed 5。
- 实际验证 score=-0.5008343054031527；test score=-0.4998290544587285。
- 报告秒数=47.25921；参数量=45553；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/california/0-evaluation/5/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:23+08:00 mlp / california / seed 6 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：california；seed 6。
- 实际验证 score=-0.4920859913373325；test score=-0.4940677181935877。
- 报告秒数=54.727703；参数量=45553；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/california/0-evaluation/6/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:24+08:00 mlp / california / seed 7 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：california；seed 7。
- 实际验证 score=-0.492830446916736；test score=-0.4962269761824465。
- 报告秒数=50.385612；参数量=45553；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/california/0-evaluation/7/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:25+08:00 mlp / california / seed 8 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：california；seed 8。
- 实际验证 score=-0.490496819754157；test score=-0.4941977818419226。
- 报告秒数=59.939636；参数量=45553；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/california/0-evaluation/8/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:25+08:00 mlp / california / seed 9 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：california；seed 9。
- 实际验证 score=-0.48989417137541647；test score=-0.4923098881250137。
- 报告秒数=55.58191；参数量=45553；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/california/0-evaluation/9/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:26+08:00 mlp / california / seed 10 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：california；seed 10。
- 实际验证 score=-0.5007332848774407；test score=-0.5084593834179877。
- 报告秒数=39.65101；参数量=45553；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/california/0-evaluation/10/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:27+08:00 mlp / california / seed 11 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：california；seed 11。
- 实际验证 score=-0.49555047392496776；test score=-0.49828817468606174。
- 报告秒数=58.083067；参数量=45553；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/california/0-evaluation/11/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:28+08:00 mlp / california / seed 12 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：california；seed 12。
- 实际验证 score=-0.49698089514822036；test score=-0.5012487077577443。
- 报告秒数=51.161704；参数量=45553；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/california/0-evaluation/12/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:28+08:00 mlp / california / seed 13 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：california；seed 13。
- 实际验证 score=-0.5013669223881293；test score=-0.5043470539448309。
- 报告秒数=26.078074；参数量=45553；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/california/0-evaluation/13/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:29+08:00 mlp / california / seed 14 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：california；seed 14。
- 实际验证 score=-0.5019901128418375；test score=-0.5082039717975807。
- 报告秒数=27.637326；参数量=45553；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/california/0-evaluation/14/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:30+08:00 mlp / california / ensemble 0 (seeds 0,1,2,3,4) 完成

- 阶段：0-ensemble-5；模型：mlp；数据集/划分：california；ensemble 0 (seeds 0,1,2,3,4)。
- 实际验证 score=-0.48333154080595664；test score=-0.4872829608240126。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/california/0-ensemble-5/0/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:31+08:00 mlp / california / ensemble 1 (seeds 5,6,7,8,9) 完成

- 阶段：0-ensemble-5；模型：mlp；数据集/划分：california；ensemble 1 (seeds 5,6,7,8,9)。
- 实际验证 score=-0.4872038283924276；test score=-0.489094385198476。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/california/0-ensemble-5/1/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:31+08:00 mlp / california / ensemble 2 (seeds 10,11,12,13,14) 完成

- 阶段：0-ensemble-5；模型：mlp；数据集/划分：california；ensemble 2 (seeds 10,11,12,13,14)。
- 实际验证 score=-0.4932072233443411；test score=-0.4979022096453101。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/california/0-ensemble-5/2/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:32+08:00 seeds 模型汇总完成

- 模型/数据集：mlp / california；15种子全部完成。
- test score均值=-0.4978104835284896；样本标准差=0.005799272827613832。
- 五模型集成组数=0；集成均值=。
- 平均每种子报告秒数=51.1984234（report.time；并行队列，不可用于效率对比）。
- 来源：paper/exp/course/A/mlp/california；汇总：results/A/stages/models/mlp/california/seeds.csv。

## 2026-12-22T13:38:33+08:00 ensemble 模型汇总完成

- 模型/数据集：mlp / california；15种子全部完成。
- test score均值=-0.4978104835284896；样本标准差=0.005799272827613832。
- 五模型集成组数=3；集成均值=-0.4914265185559329。
- 平均每种子报告秒数=51.1984234（report.time；并行队列，不可用于效率对比）。
- 来源：paper/exp/course/A/mlp/california；汇总：results/A/stages/models/mlp/california/ensemble.csv。

## 2026-12-22T13:38:33+08:00 mlp / churn / seed 0 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：churn；seed 0。
- 实际验证 score=0.858125；test score=0.8515。
- 报告秒数=6.686536；参数量=2845570；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/churn/0-evaluation/0/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:34+08:00 mlp / churn / seed 1 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：churn；seed 1。
- 实际验证 score=0.865；test score=0.8605。
- 报告秒数=8.911644；参数量=2845570；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/churn/0-evaluation/1/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:35+08:00 mlp / churn / seed 2 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：churn；seed 2。
- 实际验证 score=0.864375；test score=0.8555。
- 报告秒数=6.271697；参数量=2845570；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/churn/0-evaluation/2/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:36+08:00 mlp / churn / seed 3 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：churn；seed 3。
- 实际验证 score=0.861875；test score=0.8545。
- 报告秒数=5.874755；参数量=2845570；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/churn/0-evaluation/3/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:36+08:00 mlp / churn / seed 4 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：churn；seed 4。
- 实际验证 score=0.864375；test score=0.857。
- 报告秒数=5.203797；参数量=2845570；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/churn/0-evaluation/4/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:37+08:00 mlp / churn / seed 5 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：churn；seed 5。
- 实际验证 score=0.859375；test score=0.854。
- 报告秒数=5.61039；参数量=2845570；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/churn/0-evaluation/5/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:38+08:00 mlp / churn / seed 6 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：churn；seed 6。
- 实际验证 score=0.858125；test score=0.8515。
- 报告秒数=6.836378；参数量=2845570；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/churn/0-evaluation/6/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:38+08:00 mlp / churn / seed 7 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：churn；seed 7。
- 实际验证 score=0.85875；test score=0.854。
- 报告秒数=6.438975；参数量=2845570；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/churn/0-evaluation/7/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:39+08:00 mlp / churn / seed 8 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：churn；seed 8。
- 实际验证 score=0.86375；test score=0.8525。
- 报告秒数=5.230461；参数量=2845570；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/churn/0-evaluation/8/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:40+08:00 mlp / churn / seed 9 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：churn；seed 9。
- 实际验证 score=0.86125；test score=0.8485。
- 报告秒数=5.780078；参数量=2845570；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/churn/0-evaluation/9/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:41+08:00 mlp / churn / seed 10 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：churn；seed 10。
- 实际验证 score=0.85625；test score=0.851。
- 报告秒数=5.239526；参数量=2845570；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/churn/0-evaluation/10/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:41+08:00 mlp / churn / seed 11 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：churn；seed 11。
- 实际验证 score=0.86875；test score=0.857。
- 报告秒数=5.800964；参数量=2845570；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/churn/0-evaluation/11/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:42+08:00 mlp / churn / seed 12 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：churn；seed 12。
- 实际验证 score=0.860625；test score=0.859。
- 报告秒数=8.02336；参数量=2845570；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/churn/0-evaluation/12/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:43+08:00 mlp / churn / seed 13 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：churn；seed 13。
- 实际验证 score=0.863125；test score=0.86。
- 报告秒数=6.449769；参数量=2845570；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/churn/0-evaluation/13/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:44+08:00 mlp / churn / seed 14 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：churn；seed 14。
- 实际验证 score=0.864375；test score=0.8515。
- 报告秒数=5.792604；参数量=2845570；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/churn/0-evaluation/14/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:44+08:00 mlp / churn / ensemble 0 (seeds 0,1,2,3,4) 完成

- 阶段：0-ensemble-5；模型：mlp；数据集/划分：churn；ensemble 0 (seeds 0,1,2,3,4)。
- 实际验证 score=0.865625；test score=0.8605。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/churn/0-ensemble-5/0/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:45+08:00 mlp / churn / ensemble 1 (seeds 5,6,7,8,9) 完成

- 阶段：0-ensemble-5；模型：mlp；数据集/划分：churn；ensemble 1 (seeds 5,6,7,8,9)。
- 实际验证 score=0.868125；test score=0.855。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/churn/0-ensemble-5/1/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:46+08:00 mlp / churn / ensemble 2 (seeds 10,11,12,13,14) 完成

- 阶段：0-ensemble-5；模型：mlp；数据集/划分：churn；ensemble 2 (seeds 10,11,12,13,14)。
- 实际验证 score=0.865625；test score=0.859。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/churn/0-ensemble-5/2/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:46+08:00 seeds 模型汇总完成

- 模型/数据集：mlp / churn；15种子全部完成。
- test score均值=0.8545333333333334；样本标准差=0.0035830287799702614。
- 五模型集成组数=0；集成均值=。
- 平均每种子报告秒数=6.276728933333334（report.time；并行队列，不可用于效率对比）。
- 来源：paper/exp/course/A/mlp/churn；汇总：results/A/stages/models/mlp/churn/seeds.csv。

## 2026-12-22T13:38:47+08:00 ensemble 模型汇总完成

- 模型/数据集：mlp / churn；15种子全部完成。
- test score均值=0.8545333333333334；样本标准差=0.0035830287799702614。
- 五模型集成组数=3；集成均值=0.8581666666666666。
- 平均每种子报告秒数=6.276728933333334（report.time；并行队列，不可用于效率对比）。
- 来源：paper/exp/course/A/mlp/churn；汇总：results/A/stages/models/mlp/churn/ensemble.csv。

## 2026-12-22T13:38:48+08:00 mlp / diamond / seed 0 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：diamond；seed 0。
- 实际验证 score=-0.1391427614818017；test score=-0.13897679613280223。
- 报告秒数=76.06366；参数量=39937；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/diamond/0-evaluation/0/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:49+08:00 mlp / diamond / seed 1 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：diamond；seed 1。
- 实际验证 score=-0.13880154765838643；test score=-0.13974874401978266。
- 报告秒数=63.21625；参数量=39937；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/diamond/0-evaluation/1/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:49+08:00 mlp / diamond / seed 2 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：diamond；seed 2。
- 实际验证 score=-0.1435300844869004；test score=-0.14410347395156814。
- 报告秒数=35.805599；参数量=39937；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/diamond/0-evaluation/2/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:50+08:00 mlp / diamond / seed 3 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：diamond；seed 3。
- 实际验证 score=-0.141110383898284；test score=-0.1429627860237603。
- 报告秒数=45.489147；参数量=39937；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/diamond/0-evaluation/3/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:51+08:00 mlp / diamond / seed 4 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：diamond；seed 4。
- 实际验证 score=-0.14051951982404115；test score=-0.1400844662641026。
- 报告秒数=61.335046；参数量=39937；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/diamond/0-evaluation/4/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:51+08:00 mlp / diamond / seed 5 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：diamond；seed 5。
- 实际验证 score=-0.13839752298171926；test score=-0.1403764010840969。
- 报告秒数=63.622369；参数量=39937；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/diamond/0-evaluation/5/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:52+08:00 mlp / diamond / seed 6 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：diamond；seed 6。
- 实际验证 score=-0.13787238592062973；test score=-0.14094064970155187。
- 报告秒数=57.750092；参数量=39937；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/diamond/0-evaluation/6/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:53+08:00 mlp / diamond / seed 7 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：diamond；seed 7。
- 实际验证 score=-0.13881444989260047；test score=-0.1419997896680651。
- 报告秒数=59.395599；参数量=39937；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/diamond/0-evaluation/7/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:54+08:00 mlp / diamond / seed 8 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：diamond；seed 8。
- 实际验证 score=-0.13905919076432474；test score=-0.13959942471097386。
- 报告秒数=57.788204；参数量=39937；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/diamond/0-evaluation/8/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:54+08:00 mlp / diamond / seed 9 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：diamond；seed 9。
- 实际验证 score=-0.14030067475791186；test score=-0.14001848636279365。
- 报告秒数=52.576424；参数量=39937；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/diamond/0-evaluation/9/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:55+08:00 mlp / diamond / seed 10 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：diamond；seed 10。
- 实际验证 score=-0.13824361164990315；test score=-0.1389341225245739。
- 报告秒数=66.909963；参数量=39937；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/diamond/0-evaluation/10/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:56+08:00 mlp / diamond / seed 11 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：diamond；seed 11。
- 实际验证 score=-0.13932764782106766；test score=-0.14230407217323618。
- 报告秒数=59.970893；参数量=39937；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/diamond/0-evaluation/11/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:57+08:00 mlp / diamond / seed 12 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：diamond；seed 12。
- 实际验证 score=-0.13992772484696223；test score=-0.14287687382508063。
- 报告秒数=48.377757；参数量=39937；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/diamond/0-evaluation/12/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:57+08:00 mlp / diamond / seed 13 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：diamond；seed 13。
- 实际验证 score=-0.13903146113420173；test score=-0.14011695935177845。
- 报告秒数=58.687917；参数量=39937；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/diamond/0-evaluation/13/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:58+08:00 mlp / diamond / seed 14 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：diamond；seed 14。
- 实际验证 score=-0.14075058389266476；test score=-0.14074042669333495。
- 报告秒数=48.073643；参数量=39937；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/diamond/0-evaluation/14/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:59+08:00 mlp / diamond / ensemble 0 (seeds 0,1,2,3,4) 完成

- 阶段：0-ensemble-5；模型：mlp；数据集/划分：diamond；ensemble 0 (seeds 0,1,2,3,4)。
- 实际验证 score=-0.1361023016278317；test score=-0.1367116313170959。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/diamond/0-ensemble-5/0/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:38:59+08:00 mlp / diamond / ensemble 1 (seeds 5,6,7,8,9) 完成

- 阶段：0-ensemble-5；模型：mlp；数据集/划分：diamond；ensemble 1 (seeds 5,6,7,8,9)。
- 实际验证 score=-0.13431306537235813；test score=-0.13620318204452547。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/diamond/0-ensemble-5/1/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:00+08:00 mlp / diamond / ensemble 2 (seeds 10,11,12,13,14) 完成

- 阶段：0-ensemble-5；模型：mlp；数据集/划分：diamond；ensemble 2 (seeds 10,11,12,13,14)。
- 实际验证 score=-0.13515644486914902；test score=-0.13654134684742425。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/diamond/0-ensemble-5/2/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:01+08:00 seeds 模型汇总完成

- 模型/数据集：mlp / diamond；15种子全部完成。
- test score均值=-0.14091889816583342；样本标准差=0.0015706645635016122。
- 五模型集成组数=0；集成均值=。
- 平均每种子报告秒数=57.00417086666667（report.time；并行队列，不可用于效率对比）。
- 来源：paper/exp/course/A/mlp/diamond；汇总：results/A/stages/models/mlp/diamond/seeds.csv。

## 2026-12-22T13:39:02+08:00 ensemble 模型汇总完成

- 模型/数据集：mlp / diamond；15种子全部完成。
- test score均值=-0.14091889816583342；样本标准差=0.0015706645635016122。
- 五模型集成组数=3；集成均值=-0.13648538673634855。
- 平均每种子报告秒数=57.00417086666667（report.time；并行队列，不可用于效率对比）。
- 来源：paper/exp/course/A/mlp/diamond；汇总：results/A/stages/models/mlp/diamond/ensemble.csv。

## 2026-12-22T13:39:02+08:00 mlp / higgs-small / seed 0 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：higgs-small；seed 0。
- 实际验证 score=0.7275624681285059；test score=0.7176440591534932。
- 报告秒数=121.239887；参数量=231202；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/higgs-small/0-evaluation/0/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:03+08:00 mlp / higgs-small / seed 1 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：higgs-small；seed 1。
- 实际验证 score=0.7264150943396226；test score=0.7195818459969403。
- 报告秒数=196.654599；参数量=231202；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/higgs-small/0-evaluation/1/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:04+08:00 mlp / higgs-small / seed 2 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：higgs-small；seed 2。
- 实际验证 score=0.7262238653748088；test score=0.7194798572157063。
- 报告秒数=130.404061；参数量=231202；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/higgs-small/0-evaluation/2/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:05+08:00 mlp / higgs-small / seed 3 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：higgs-small；seed 3。
- 实际验证 score=0.7278811830698623；test score=0.7194288628250892。
- 报告秒数=119.578903；参数量=231202；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/higgs-small/0-evaluation/3/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:06+08:00 mlp / higgs-small / seed 4 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：higgs-small；seed 4。
- 实际验证 score=0.7232916879143294；test score=0.7136155022947476。
- 报告秒数=75.213002；参数量=231202；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/higgs-small/0-evaluation/4/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:06+08:00 mlp / higgs-small / seed 5 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：higgs-small；seed 5。
- 实际验证 score=0.7269887812340643；test score=0.722182559918409。
- 报告秒数=128.855953；参数量=231202；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/higgs-small/0-evaluation/5/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:07+08:00 mlp / higgs-small / seed 6 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：higgs-small；seed 6。
- 实际验证 score=0.725841407445181；test score=0.7200407955124937。
- 报告秒数=103.344932；参数量=231202；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/higgs-small/0-evaluation/6/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:08+08:00 mlp / higgs-small / seed 7 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：higgs-small；seed 7。
- 实际验证 score=0.7283273839877613；test score=0.7195308516063234。
- 报告秒数=112.00295700000001；参数量=231202；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/higgs-small/0-evaluation/7/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:09+08:00 mlp / house / seed 0 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：house；seed 0。
- 实际验证 score=-28554.072213959254；test score=-31297.2719577921。
- 报告秒数=14.356808；参数量=735217；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/house/0-evaluation/0/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:09+08:00 mlp / house / seed 1 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：house；seed 1。
- 实际验证 score=-28699.788988771328；test score=-31208.460391374643。
- 报告秒数=15.330083；参数量=735217；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/house/0-evaluation/1/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:10+08:00 mlp / house / seed 2 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：house；seed 2。
- 实际验证 score=-28808.94416669934；test score=-31082.192972826095。
- 报告秒数=14.871764；参数量=735217；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/house/0-evaluation/2/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:11+08:00 mlp / house / seed 3 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：house；seed 3。
- 实际验证 score=-28636.70036858297；test score=-31375.611420337293。
- 报告秒数=12.201903；参数量=735217；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/house/0-evaluation/3/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:12+08:00 mlp / house / seed 4 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：house；seed 4。
- 实际验证 score=-28943.583192134312；test score=-31144.115078133138。
- 报告秒数=15.039547；参数量=735217；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/house/0-evaluation/4/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:12+08:00 mlp / house / seed 5 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：house；seed 5。
- 实际验证 score=-29136.7666016667；test score=-31215.701690014914。
- 报告秒数=11.186987；参数量=735217；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/house/0-evaluation/5/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:13+08:00 mlp / house / seed 6 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：house；seed 6。
- 实际验证 score=-28625.827778424155；test score=-31207.12431480991。
- 报告秒数=12.049644；参数量=735217；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/house/0-evaluation/6/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:14+08:00 mlp / house / seed 7 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：house；seed 7。
- 实际验证 score=-28498.58494732677；test score=-31334.963475325767。
- 报告秒数=13.612297；参数量=735217；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/house/0-evaluation/7/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:15+08:00 mlp / house / seed 8 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：house；seed 8。
- 实际验证 score=-28659.10759252632；test score=-31650.672283539257。
- 报告秒数=11.859015；参数量=735217；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/house/0-evaluation/8/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:16+08:00 mlp / house / seed 9 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：house；seed 9。
- 实际验证 score=-28789.328022723974；test score=-31467.05909359818。
- 报告秒数=14.004552；参数量=735217；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/house/0-evaluation/9/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:16+08:00 mlp / house / seed 10 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：house；seed 10。
- 实际验证 score=-28824.107687836582；test score=-30693.660583253994。
- 报告秒数=16.533372；参数量=735217；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/house/0-evaluation/10/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:17+08:00 mlp / house / seed 11 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：house；seed 11。
- 实际验证 score=-28850.017677637563；test score=-31474.911914094377。
- 报告秒数=15.931482；参数量=735217；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/house/0-evaluation/11/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:18+08:00 mlp / house / seed 12 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：house；seed 12。
- 实际验证 score=-28454.815831419466；test score=-31000.655476941127。
- 报告秒数=15.71764；参数量=735217；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/house/0-evaluation/12/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:18+08:00 mlp / house / seed 13 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：house；seed 13。
- 实际验证 score=-28691.043898750006；test score=-31078.721209213225。
- 报告秒数=14.990334；参数量=735217；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/house/0-evaluation/13/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:19+08:00 mlp / house / seed 14 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：house；seed 14。
- 实际验证 score=-28813.410211219358；test score=-30946.74341509943。
- 报告秒数=15.623421；参数量=735217；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/house/0-evaluation/14/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:20+08:00 mlp / house / ensemble 0 (seeds 0,1,2,3,4) 完成

- 阶段：0-ensemble-5；模型：mlp；数据集/划分：house；ensemble 0 (seeds 0,1,2,3,4)。
- 实际验证 score=-28301.99766800923；test score=-30811.504344968293。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/house/0-ensemble-5/0/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:21+08:00 mlp / house / ensemble 1 (seeds 5,6,7,8,9) 完成

- 阶段：0-ensemble-5；模型：mlp；数据集/划分：house；ensemble 1 (seeds 5,6,7,8,9)。
- 实际验证 score=-28266.89484184635；test score=-30962.234544683623。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/house/0-ensemble-5/1/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:21+08:00 mlp / house / ensemble 2 (seeds 10,11,12,13,14) 完成

- 阶段：0-ensemble-5；模型：mlp；数据集/划分：house；ensemble 2 (seeds 10,11,12,13,14)。
- 实际验证 score=-28262.9176130137；test score=-30637.867288700105。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/house/0-ensemble-5/2/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:22+08:00 seeds 模型汇总完成

- 模型/数据集：mlp / house；15种子全部完成。
- test score均值=-31211.857685090232；样本标准差=238.85824922329397。
- 五模型集成组数=0；集成均值=。
- 平均每种子报告秒数=14.220589933333333（report.time；并行队列，不可用于效率对比）。
- 来源：paper/exp/course/A/mlp/house；汇总：results/A/stages/models/mlp/house/seeds.csv。

## 2026-12-22T13:39:23+08:00 ensemble 模型汇总完成

- 模型/数据集：mlp / house；15种子全部完成。
- test score均值=-31211.857685090232；样本标准差=238.85824922329397。
- 五模型集成组数=3；集成均值=-30803.86872611734。
- 平均每种子报告秒数=14.220589933333333（report.time；并行队列，不可用于效率对比）。
- 来源：paper/exp/course/A/mlp/house；汇总：results/A/stages/models/mlp/house/ensemble.csv。

## 2026-12-22T13:39:24+08:00 mlp / otto / seed 0 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：otto；seed 0。
- 实际验证 score=0.8202201797798202；test score=0.8188429217840982。
- 报告秒数=49.670087；参数量=723209；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/otto/0-evaluation/0/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:24+08:00 mlp / otto / seed 1 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：otto；seed 1。
- 实际验证 score=0.817998182001818；test score=0.8176308985132514。
- 报告秒数=36.19686；参数量=723209；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/otto/0-evaluation/1/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:25+08:00 mlp / otto / seed 2 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：otto；seed 2。
- 实际验证 score=0.8194121805878194；test score=0.8194085326438267。
- 报告秒数=34.217579；参数量=723209；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/otto/0-evaluation/2/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:26+08:00 mlp / otto / seed 3 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：otto；seed 3。
- 实际验证 score=0.8196141803858196；test score=0.8194085326438267。
- 报告秒数=49.788721；参数量=723209；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/otto/0-evaluation/3/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:26+08:00 mlp / otto / seed 4 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：otto；seed 4。
- 实际验证 score=0.8186041813958186；test score=0.818923723335488。
- 报告秒数=33.003353；参数量=723209；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/otto/0-evaluation/4/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:27+08:00 mlp / otto / seed 5 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：otto；seed 5。
- 实际验证 score=0.8218361781638218；test score=0.8203781512605042。
- 报告秒数=51.433481；参数量=723209；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/otto/0-evaluation/5/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:28+08:00 mlp / otto / seed 6 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：otto；seed 6。
- 实际验证 score=0.8197151802848197；test score=0.8217517776341305。
- 报告秒数=38.560335；参数量=723209；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/otto/0-evaluation/6/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:29+08:00 mlp / otto / seed 7 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：otto；seed 7。
- 实际验证 score=0.819008180991819；test score=0.8169844861021331。
- 报告秒数=29.072955；参数量=723209；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/otto/0-evaluation/7/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:29+08:00 mlp / otto / seed 8 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：otto；seed 8。
- 实际验证 score=0.8173921826078174；test score=0.8192469295410472。
- 报告秒数=31.86132；参数量=723209；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/otto/0-evaluation/8/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:30+08:00 mlp / otto / seed 9 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：otto；seed 9。
- 实际验证 score=0.8195131804868195；test score=0.8184389140271493。
- 报告秒数=38.674468；参数量=723209；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/otto/0-evaluation/9/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:31+08:00 mlp / otto / seed 10 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：otto；seed 10。
- 实际验证 score=0.8193111806888194；test score=0.8206205559146735。
- 报告秒数=50.266343；参数量=723209；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/otto/0-evaluation/10/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:31+08:00 mlp / otto / seed 11 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：otto；seed 11。
- 实际验证 score=0.8196141803858196；test score=0.818923723335488。
- 报告秒数=33.786105；参数量=723209；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/otto/0-evaluation/11/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:32+08:00 mlp / otto / seed 12 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：otto；seed 12。
- 实际验证 score=0.8226441773558226；test score=0.8201357466063348。
- 报告秒数=55.903816；参数量=723209；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/otto/0-evaluation/12/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:33+08:00 mlp / otto / seed 13 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：otto；seed 13。
- 实际验证 score=0.8188061811938188；test score=0.8213477698771816。
- 报告秒数=44.511292；参数量=723209；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/otto/0-evaluation/13/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:34+08:00 mlp / otto / seed 14 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：otto；seed 14。
- 实际验证 score=0.8206241793758207；test score=0.8202165481577246。
- 报告秒数=43.001417；参数量=723209；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/otto/0-evaluation/14/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:34+08:00 mlp / otto / ensemble 0 (seeds 0,1,2,3,4) 完成

- 阶段：0-ensemble-5；模型：mlp；数据集/划分：otto；ensemble 0 (seeds 0,1,2,3,4)。
- 实际验证 score=0.8214321785678215；test score=0.822721396250808。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/otto/0-ensemble-5/0/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:35+08:00 mlp / otto / ensemble 1 (seeds 5,6,7,8,9) 完成

- 阶段：0-ensemble-5；模型：mlp；数据集/划分：otto；ensemble 1 (seeds 5,6,7,8,9)。
- 实际验证 score=0.8217351782648218；test score=0.8234486102133161。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/otto/0-ensemble-5/1/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:36+08:00 mlp / otto / ensemble 2 (seeds 10,11,12,13,14) 完成

- 阶段：0-ensemble-5；模型：mlp；数据集/划分：otto；ensemble 2 (seeds 10,11,12,13,14)。
- 实际验证 score=0.8221391778608221；test score=0.8247414350355526。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/otto/0-ensemble-5/2/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:37+08:00 seeds 模型汇总完成

- 模型/数据集：mlp / otto；15种子全部完成。
- test score均值=0.8194839474251239；样本标准差=0.001296954496413897。
- 五模型集成组数=0；集成均值=。
- 平均每种子报告秒数=41.329875466666664（report.time；并行队列，不可用于效率对比）。
- 来源：paper/exp/course/A/mlp/otto；汇总：results/A/stages/models/mlp/otto/seeds.csv。

## 2026-12-22T13:39:37+08:00 ensemble 模型汇总完成

- 模型/数据集：mlp / otto；15种子全部完成。
- test score均值=0.8194839474251239；样本标准差=0.001296954496413897。
- 五模型集成组数=3；集成均值=0.8236371471665589。
- 平均每种子报告秒数=41.329875466666664（report.time；并行队列，不可用于效率对比）。
- 来源：paper/exp/course/A/mlp/otto；汇总：results/A/stages/models/mlp/otto/ensemble.csv。

## 2026-12-22T13:39:38+08:00 tabm / adult / seed 0 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：adult；seed 0。
- 实际验证 score=0.861200675571933；test score=0.8574411891161476。
- 报告秒数=87.116643；参数量=478400；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/adult/0-evaluation/0/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:39+08:00 tabm / adult / seed 1 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：adult；seed 1。
- 实际验证 score=0.8595117457392907；test score=0.8575026104047663。
- 报告秒数=53.917101；参数量=478400；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/adult/0-evaluation/1/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:40+08:00 tabm / adult / seed 2 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：adult；seed 2。
- 实际验证 score=0.862582527253186；test score=0.8559670781893004。
- 报告秒数=124.825807；参数量=478400；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/adult/0-evaluation/2/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:40+08:00 tabm / adult / seed 3 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：adult；seed 3。
- 实际验证 score=0.8618148318747121；test score=0.8570726613844358。
- 报告秒数=111.514375；参数量=478400；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/adult/0-evaluation/3/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:41+08:00 tabm / adult / seed 4 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：adult；seed 4。
- 实际验证 score=0.860586519269154；test score=0.8569498188071986。
- 报告秒数=54.918734；参数量=478400；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/adult/0-evaluation/4/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:42+08:00 tabm / adult / seed 5 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：adult；seed 5。
- 实际验证 score=0.8639643789344388；test score=0.8583010871568085。
- 报告秒数=146.737032；参数量=478400；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/adult/0-evaluation/5/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:43+08:00 tabm / adult / seed 6 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：adult；seed 6。
- 实际验证 score=0.8598188238906802；test score=0.8574411891161476。
- 报告秒数=44.305591；参数量=478400；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/adult/0-evaluation/6/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:43+08:00 tabm / adult / seed 7 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：adult；seed 7。
- 实际验证 score=0.8619683709504069；test score=0.8562127633437749。
- 报告秒数=165.04047500000001；参数量=478400；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/adult/0-evaluation/7/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:44+08:00 tabm / adult / seed 8 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：adult；seed 8。
- 实际验证 score=0.8608935974205435；test score=0.8581782445795713。
- 报告秒数=89.20177100000001；参数量=478400；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/adult/0-evaluation/8/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:45+08:00 tabm / adult / seed 9 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：adult；seed 9。
- 实际验证 score=0.8608935974205435；test score=0.858055402002334。
- 报告秒数=105.986485；参数量=478400；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/adult/0-evaluation/9/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:45+08:00 tabm / adult / seed 10 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：adult；seed 10。
- 实际验证 score=0.8616612927990174；test score=0.858055402002334。
- 报告秒数=64.831538；参数量=478400；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/adult/0-evaluation/10/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:46+08:00 tabm / adult / seed 11 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：adult；seed 11。
- 实际验证 score=0.8622754491017964；test score=0.8578711381364781。
- 报告秒数=144.4015；参数量=478400；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/adult/0-evaluation/11/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:47+08:00 tabm / adult / seed 12 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：adult；seed 12。
- 实际验证 score=0.8622754491017964；test score=0.8571955039616731。
- 报告秒数=81.867993；参数量=478400；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/adult/0-evaluation/12/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:48+08:00 tabm / adult / seed 13 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：adult；seed 13。
- 实际验证 score=0.8598188238906802；test score=0.8571340826730545。
- 报告秒数=51.374196；参数量=478400；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/adult/0-evaluation/13/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:48+08:00 tabm / adult / seed 14 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：adult；seed 14。
- 实际验证 score=0.8619683709504069；test score=0.8574411891161476。
- 报告秒数=138.78541；参数量=478400；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/adult/0-evaluation/14/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:49+08:00 tabm / adult / ensemble 0 (seeds 0,1,2,3,4) 完成

- 阶段：0-ensemble-5；模型：tabm；数据集/划分：adult；ensemble 0 (seeds 0,1,2,3,4)。
- 实际验证 score=0.8618148318747121；test score=0.8575640316933849。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/adult/0-ensemble-5/0/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:50+08:00 tabm / adult / ensemble 1 (seeds 5,6,7,8,9) 完成

- 阶段：0-ensemble-5；模型：tabm；数据集/划分：adult；ensemble 1 (seeds 5,6,7,8,9)。
- 实际验证 score=0.8613542146476278；test score=0.8586696148885203。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/adult/0-ensemble-5/1/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:50+08:00 tabm / adult / ensemble 2 (seeds 10,11,12,13,14) 完成

- 阶段：0-ensemble-5；模型：tabm；数据集/划分：adult；ensemble 2 (seeds 10,11,12,13,14)。
- 实际验证 score=0.8619683709504069；test score=0.8582396658681899。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/adult/0-ensemble-5/2/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:51+08:00 seeds 模型汇总完成

- 模型/数据集：tabm / adult；15种子全部完成。
- test score均值=0.8573879573326781；样本标准差=0.000675979747360087。
- 五模型集成组数=0；集成均值=。
- 平均每种子报告秒数=97.65497673333334（report.time；并行队列，不可用于效率对比）。
- 来源：paper/exp/course/A/tabm/adult；汇总：results/A/stages/models/tabm/adult/seeds.csv。

## 2026-12-22T13:39:52+08:00 ensemble 模型汇总完成

- 模型/数据集：tabm / adult；15种子全部完成。
- test score均值=0.8573879573326781；样本标准差=0.000675979747360087。
- 五模型集成组数=3；集成均值=0.8581577708166984。
- 平均每种子报告秒数=97.65497673333334（report.time；并行队列，不可用于效率对比）。
- 来源：paper/exp/course/A/tabm/adult；汇总：results/A/stages/models/tabm/adult/ensemble.csv。

## 2026-12-22T13:39:53+08:00 tabm / california / seed 0 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：california；seed 0。
- 实际验证 score=-0.4458540751929464；test score=-0.4429676829599382。
- 报告秒数=110.17209299999999；参数量=438688；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/california/0-evaluation/0/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:53+08:00 tabm / california / seed 1 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：california；seed 1。
- 实际验证 score=-0.44416775717013945；test score=-0.4414468763442053。
- 报告秒数=176.249217；参数量=438688；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/california/0-evaluation/1/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:54+08:00 tabm / california / seed 2 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：california；seed 2。
- 实际验证 score=-0.4444108166324213；test score=-0.44139728705834674。
- 报告秒数=166.310122；参数量=438688；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/california/0-evaluation/2/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:55+08:00 tabm / california / seed 3 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：california；seed 3。
- 实际验证 score=-0.4469009812011583；test score=-0.4414586061468117。
- 报告秒数=160.55896；参数量=438688；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/california/0-evaluation/3/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:55+08:00 tabm / california / seed 4 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：california；seed 4。
- 实际验证 score=-0.44596747700609307；test score=-0.445374350686233。
- 报告秒数=130.917396；参数量=438688；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/california/0-evaluation/4/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:56+08:00 tabm / california / seed 5 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：california；seed 5。
- 实际验证 score=-0.44730208802161203；test score=-0.44466649430096233。
- 报告秒数=114.659058；参数量=438688；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/california/0-evaluation/5/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:57+08:00 tabm / california / seed 6 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：california；seed 6。
- 实际验证 score=-0.44604619135099177；test score=-0.4420335582566361。
- 报告秒数=161.297288；参数量=438688；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/california/0-evaluation/6/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:58+08:00 tabm / california / seed 7 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：california；seed 7。
- 实际验证 score=-0.447310882677366；test score=-0.44263510004826634。
- 报告秒数=114.35788600000001；参数量=438688；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/california/0-evaluation/7/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:58+08:00 tabm / california / seed 8 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：california；seed 8。
- 实际验证 score=-0.4452289369046535；test score=-0.443598476920854。
- 报告秒数=117.895572；参数量=438688；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/california/0-evaluation/8/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:39:59+08:00 tabm / california / seed 9 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：california；seed 9。
- 实际验证 score=-0.4455080774048081；test score=-0.44203123222774443。
- 报告秒数=136.427646；参数量=438688；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/california/0-evaluation/9/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:00+08:00 tabm / california / seed 10 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：california；seed 10。
- 实际验证 score=-0.44862510598139704；test score=-0.4422966744811279。
- 报告秒数=112.011917；参数量=438688；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/california/0-evaluation/10/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:01+08:00 tabm / california / seed 11 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：california；seed 11。
- 实际验证 score=-0.4427194556540771；test score=-0.43898636507396865。
- 报告秒数=175.46758；参数量=438688；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/california/0-evaluation/11/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:01+08:00 tabm / california / seed 12 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：california；seed 12。
- 实际验证 score=-0.44446870266588845；test score=-0.4408839688969241。
- 报告秒数=142.299078；参数量=438688；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/california/0-evaluation/12/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:02+08:00 tabm / california / seed 13 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：california；seed 13。
- 实际验证 score=-0.4453962146975028；test score=-0.4425182682512141。
- 报告秒数=127.042737；参数量=438688；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/california/0-evaluation/13/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:03+08:00 tabm / california / seed 14 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：california；seed 14。
- 实际验证 score=-0.44895993945667184；test score=-0.44418684585542445。
- 报告秒数=114.99080000000001；参数量=438688；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/california/0-evaluation/14/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:04+08:00 tabm / california / ensemble 0 (seeds 0,1,2,3,4) 完成

- 阶段：0-ensemble-5；模型：tabm；数据集/划分：california；ensemble 0 (seeds 0,1,2,3,4)。
- 实际验证 score=-0.44438197976812943；test score=-0.44138229777748045。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/california/0-ensemble-5/0/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:04+08:00 tabm / california / ensemble 1 (seeds 5,6,7,8,9) 完成

- 阶段：0-ensemble-5；模型：tabm；数据集/划分：california；ensemble 1 (seeds 5,6,7,8,9)。
- 实际验证 score=-0.44519839581704373；test score=-0.44187220733062244。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/california/0-ensemble-5/1/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:05+08:00 tabm / california / ensemble 2 (seeds 10,11,12,13,14) 完成

- 阶段：0-ensemble-5；模型：tabm；数据集/划分：california；ensemble 2 (seeds 10,11,12,13,14)。
- 实际验证 score=-0.4447795623573604；test score=-0.4405152434418883。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/california/0-ensemble-5/2/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:06+08:00 seeds 模型汇总完成

- 模型/数据集：tabm / california；15种子全部完成。
- test score均值=-0.44243211916724384；样本标准差=0.0016040411384631028。
- 五模型集成组数=0；集成均值=。
- 平均每种子报告秒数=137.37715666666668（report.time；并行队列，不可用于效率对比）。
- 来源：paper/exp/course/A/tabm/california；汇总：results/A/stages/models/tabm/california/seeds.csv。

## 2026-12-22T13:40:07+08:00 ensemble 模型汇总完成

- 模型/数据集：tabm / california；15种子全部完成。
- test score均值=-0.44243211916724384；样本标准差=0.0016040411384631028。
- 五模型集成组数=3；集成均值=-0.4412565828499971。
- 平均每种子报告秒数=137.37715666666668（report.time；并行队列，不可用于效率对比）。
- 来源：paper/exp/course/A/tabm/california；汇总：results/A/stages/models/tabm/california/ensemble.csv。

## 2026-12-22T13:40:07+08:00 tabm / churn / seed 0 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：churn；seed 0。
- 实际验证 score=0.871875；test score=0.8615。
- 报告秒数=15.584978；参数量=194112；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/churn/0-evaluation/0/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:08+08:00 tabm / churn / seed 1 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：churn；seed 1。
- 实际验证 score=0.8725；test score=0.8605。
- 报告秒数=15.694124；参数量=194112；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/churn/0-evaluation/1/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:09+08:00 tabm / churn / seed 2 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：churn；seed 2。
- 实际验证 score=0.8725；test score=0.8625。
- 报告秒数=14.606488；参数量=194112；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/churn/0-evaluation/2/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:09+08:00 tabm / churn / seed 3 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：churn；seed 3。
- 实际验证 score=0.87125；test score=0.862。
- 报告秒数=10.82988；参数量=194112；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/churn/0-evaluation/3/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:10+08:00 tabm / churn / seed 4 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：churn；seed 4。
- 实际验证 score=0.87125；test score=0.859。
- 报告秒数=11.63256；参数量=194112；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/churn/0-evaluation/4/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:11+08:00 tabm / churn / seed 5 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：churn；seed 5。
- 实际验证 score=0.873125；test score=0.862。
- 报告秒数=12.790159；参数量=194112；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/churn/0-evaluation/5/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:12+08:00 tabm / churn / seed 6 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：churn；seed 6。
- 实际验证 score=0.873125；test score=0.8625。
- 报告秒数=11.862926；参数量=194112；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/churn/0-evaluation/6/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:12+08:00 tabm / churn / seed 7 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：churn；seed 7。
- 实际验证 score=0.873125；test score=0.8575。
- 报告秒数=10.914356；参数量=194112；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/churn/0-evaluation/7/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:13+08:00 tabm / churn / seed 8 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：churn；seed 8。
- 实际验证 score=0.87375；test score=0.8595。
- 报告秒数=15.972129；参数量=194112；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/churn/0-evaluation/8/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:14+08:00 tabm / churn / seed 9 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：churn；seed 9。
- 实际验证 score=0.871875；test score=0.861。
- 报告秒数=10.557085；参数量=194112；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/churn/0-evaluation/9/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:15+08:00 tabm / churn / seed 10 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：churn；seed 10。
- 实际验证 score=0.874375；test score=0.862。
- 报告秒数=11.926521；参数量=194112；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/churn/0-evaluation/10/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:15+08:00 tabm / churn / seed 11 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：churn；seed 11。
- 实际验证 score=0.873125；test score=0.8605。
- 报告秒数=11.334372；参数量=194112；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/churn/0-evaluation/11/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:16+08:00 tabm / churn / seed 12 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：churn；seed 12。
- 实际验证 score=0.87125；test score=0.8585。
- 报告秒数=11.578319；参数量=194112；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/churn/0-evaluation/12/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:17+08:00 tabm / churn / seed 13 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：churn；seed 13。
- 实际验证 score=0.87375；test score=0.861。
- 报告秒数=12.803957；参数量=194112；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/churn/0-evaluation/13/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:18+08:00 tabm / churn / seed 14 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：churn；seed 14。
- 实际验证 score=0.87；test score=0.86。
- 报告秒数=11.423848；参数量=194112；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/churn/0-evaluation/14/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:18+08:00 tabm / churn / ensemble 0 (seeds 0,1,2,3,4) 完成

- 阶段：0-ensemble-5；模型：tabm；数据集/划分：churn；ensemble 0 (seeds 0,1,2,3,4)。
- 实际验证 score=0.8725；test score=0.861。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/churn/0-ensemble-5/0/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:19+08:00 tabm / churn / ensemble 1 (seeds 5,6,7,8,9) 完成

- 阶段：0-ensemble-5；模型：tabm；数据集/划分：churn；ensemble 1 (seeds 5,6,7,8,9)。
- 实际验证 score=0.873125；test score=0.8605。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/churn/0-ensemble-5/1/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:20+08:00 tabm / churn / ensemble 2 (seeds 10,11,12,13,14) 完成

- 阶段：0-ensemble-5；模型：tabm；数据集/划分：churn；ensemble 2 (seeds 10,11,12,13,14)。
- 实际验证 score=0.871875；test score=0.862。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/churn/0-ensemble-5/2/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:21+08:00 seeds 模型汇总完成

- 模型/数据集：tabm / churn；15种子全部完成。
- test score均值=0.8606666666666667；样本标准差=0.0015197117521174189。
- 五模型集成组数=0；集成均值=。
- 平均每种子报告秒数=12.634113466666667（report.time；并行队列，不可用于效率对比）。
- 来源：paper/exp/course/A/tabm/churn；汇总：results/A/stages/models/tabm/churn/seeds.csv。

## 2026-12-22T13:40:21+08:00 ensemble 模型汇总完成

- 模型/数据集：tabm / churn；15种子全部完成。
- test score均值=0.8606666666666667；样本标准差=0.0015197117521174189。
- 五模型集成组数=3；集成均值=0.8611666666666666。
- 平均每种子报告秒数=12.634113466666667（report.time；并行队列，不可用于效率对比）。
- 来源：paper/exp/course/A/tabm/churn；汇总：results/A/stages/models/tabm/churn/ensemble.csv。

## 2026-12-22T13:40:22+08:00 tabm / diamond / seed 0 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：diamond；seed 0。
- 实际验证 score=-0.1287010394561061；test score=-0.1303420016515153。
- 报告秒数=178.370275；参数量=509760；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/diamond/0-evaluation/0/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:23+08:00 tabm / diamond / seed 1 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：diamond；seed 1。
- 实际验证 score=-0.12925409577399113；test score=-0.13087920138347567。
- 报告秒数=212.704592；参数量=509760；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/diamond/0-evaluation/1/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:24+08:00 tabm / diamond / seed 2 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：diamond；seed 2。
- 实际验证 score=-0.12897091024117963；test score=-0.12984051410026068。
- 报告秒数=196.986364；参数量=509760；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/diamond/0-evaluation/2/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:25+08:00 tabm / diamond / seed 3 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：diamond；seed 3。
- 实际验证 score=-0.13030564883630136；test score=-0.13188799783869223。
- 报告秒数=118.719325；参数量=509760；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/diamond/0-evaluation/3/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:25+08:00 tabm / diamond / seed 4 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：diamond；seed 4。
- 实际验证 score=-0.12808432224066071；test score=-0.1301770283896136。
- 报告秒数=257.056408；参数量=509760；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/diamond/0-evaluation/4/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:26+08:00 tabm / diamond / seed 5 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：diamond；seed 5。
- 实际验证 score=-0.12954360723509242；test score=-0.13109682375063111。
- 报告秒数=153.787147；参数量=509760；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/diamond/0-evaluation/5/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:27+08:00 tabm / diamond / seed 6 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：diamond；seed 6。
- 实际验证 score=-0.13011557294885448；test score=-0.13154017155879763。
- 报告秒数=136.806323；参数量=509760；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/diamond/0-evaluation/6/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:28+08:00 tabm / diamond / seed 7 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：diamond；seed 7。
- 实际验证 score=-0.13134039536157696；test score=-0.1325642776563409。
- 报告秒数=103.660204；参数量=509760；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/diamond/0-evaluation/7/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:28+08:00 tabm / diamond / seed 8 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：diamond；seed 8。
- 实际验证 score=-0.12925050024824897；test score=-0.13101860578691277。
- 报告秒数=168.575056；参数量=509760；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/diamond/0-evaluation/8/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:29+08:00 tabm / diamond / seed 9 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：diamond；seed 9。
- 实际验证 score=-0.13065070267875944；test score=-0.13265368839931405。
- 报告秒数=118.628195；参数量=509760；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/diamond/0-evaluation/9/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:30+08:00 tabm / diamond / seed 10 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：diamond；seed 10。
- 实际验证 score=-0.12920178867128332；test score=-0.1313549592777976。
- 报告秒数=161.135637；参数量=509760；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/diamond/0-evaluation/10/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:31+08:00 tabm / diamond / seed 11 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：diamond；seed 11。
- 实际验证 score=-0.12809826031059315；test score=-0.13000309902632975。
- 报告秒数=160.45114；参数量=509760；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/diamond/0-evaluation/11/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:31+08:00 tabm / house / seed 0 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：house；seed 0。
- 实际验证 score=-27252.97312221182；test score=-30321.77303522998。
- 报告秒数=34.911309；参数量=2848032；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/house/0-evaluation/0/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:32+08:00 tabm / house / seed 1 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：house；seed 1。
- 实际验证 score=-27438.240176804342；test score=-30127.902283431547。
- 报告秒数=46.268108；参数量=2848032；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/house/0-evaluation/1/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:33+08:00 tabm / house / seed 2 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：house；seed 2。
- 实际验证 score=-27457.77849717635；test score=-30538.867038578886。
- 报告秒数=25.560117；参数量=2848032；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/house/0-evaluation/2/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:34+08:00 tabm / house / seed 3 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：house；seed 3。
- 实际验证 score=-27232.36662502912；test score=-30193.62369772797。
- 报告秒数=26.176993；参数量=2848032；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/house/0-evaluation/3/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:34+08:00 tabm / house / seed 4 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：house；seed 4。
- 实际验证 score=-27168.056537043645；test score=-30013.051027844536。
- 报告秒数=28.369489；参数量=2848032；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/house/0-evaluation/4/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:35+08:00 tabm / house / seed 5 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：house；seed 5。
- 实际验证 score=-27368.805600537264；test score=-30339.493469733472。
- 报告秒数=36.286983；参数量=2848032；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/house/0-evaluation/5/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:36+08:00 tabm / house / seed 6 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：house；seed 6。
- 实际验证 score=-27249.633538820297；test score=-30250.49870663292。
- 报告秒数=29.353369；参数量=2848032；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/house/0-evaluation/6/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:37+08:00 tabm / house / seed 7 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：house；seed 7。
- 实际验证 score=-27331.139163964606；test score=-30225.521401623497。
- 报告秒数=34.965504；参数量=2848032；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/house/0-evaluation/7/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:37+08:00 tabm / house / seed 8 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：house；seed 8。
- 实际验证 score=-27698.83521016723；test score=-30042.994258229322。
- 报告秒数=29.88535；参数量=2848032；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/house/0-evaluation/8/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:38+08:00 tabm / house / seed 9 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：house；seed 9。
- 实际验证 score=-27540.897879335742；test score=-30071.77015075767。
- 报告秒数=29.720558；参数量=2848032；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/house/0-evaluation/9/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:39+08:00 tabm / house / seed 10 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：house；seed 10。
- 实际验证 score=-27309.45975298669；test score=-29947.546677482613。
- 报告秒数=36.276474；参数量=2848032；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/house/0-evaluation/10/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:40+08:00 tabm / house / seed 11 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：house；seed 11。
- 实际验证 score=-27133.13546201397；test score=-29982.672329197074。
- 报告秒数=27.167305；参数量=2848032；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/house/0-evaluation/11/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:40+08:00 tabm / house / seed 12 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：house；seed 12。
- 实际验证 score=-27383.547761384023；test score=-30209.522207410035。
- 报告秒数=31.228262；参数量=2848032；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/house/0-evaluation/12/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:41+08:00 tabm / house / seed 13 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：house；seed 13。
- 实际验证 score=-27257.547358484033；test score=-29834.199972514765。
- 报告秒数=28.242976；参数量=2848032；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/house/0-evaluation/13/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:42+08:00 tabm / house / seed 14 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：house；seed 14。
- 实际验证 score=-27208.107027134392；test score=-30037.27604161203。
- 报告秒数=35.366824；参数量=2848032；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/house/0-evaluation/14/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:43+08:00 tabm / house / ensemble 0 (seeds 0,1,2,3,4) 完成

- 阶段：0-ensemble-5；模型：tabm；数据集/划分：house；ensemble 0 (seeds 0,1,2,3,4)。
- 实际验证 score=-27114.4076830013；test score=-30061.42724489308。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/house/0-ensemble-5/0/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:43+08:00 tabm / house / ensemble 1 (seeds 5,6,7,8,9) 完成

- 阶段：0-ensemble-5；模型：tabm；数据集/划分：house；ensemble 1 (seeds 5,6,7,8,9)。
- 实际验证 score=-27281.901400012426；test score=-30050.1532774793。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/house/0-ensemble-5/1/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:44+08:00 tabm / house / ensemble 2 (seeds 10,11,12,13,14) 完成

- 阶段：0-ensemble-5；模型：tabm；数据集/划分：house；ensemble 2 (seeds 10,11,12,13,14)。
- 实际验证 score=-27100.241770139248；test score=-29856.777053124806。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/house/0-ensemble-5/2/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:45+08:00 seeds 模型汇总完成

- 模型/数据集：tabm / house；15种子全部完成。
- test score均值=-30142.447486533754；样本标准差=180.32922735212978。
- 五模型集成组数=0；集成均值=。
- 平均每种子报告秒数=31.98530806666667（report.time；并行队列，不可用于效率对比）。
- 来源：paper/exp/course/A/tabm/house；汇总：results/A/stages/models/tabm/house/seeds.csv。

## 2026-12-22T13:40:46+08:00 ensemble 模型汇总完成

- 模型/数据集：tabm / house；15种子全部完成。
- test score均值=-30142.447486533754；样本标准差=180.32922735212978。
- 五模型集成组数=3；集成均值=-29989.45252516573。
- 平均每种子报告秒数=31.98530806666667（report.time；并行队列，不可用于效率对比）。
- 来源：paper/exp/course/A/tabm/house；汇总：results/A/stages/models/tabm/house/ensemble.csv。

## 2026-12-22T13:40:46+08:00 tabm / otto / seed 0 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：otto；seed 0。
- 实际验证 score=0.8264821735178265；test score=0.824983839689722。
- 报告秒数=77.142797；参数量=2530128；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/otto/0-evaluation/0/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:47+08:00 tabm / otto / seed 1 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：otto；seed 1。
- 实际验证 score=0.8299161700838299；test score=0.8289431157078216。
- 报告秒数=152.29172499999999；参数量=2530128；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/otto/0-evaluation/1/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:48+08:00 tabm / otto / seed 2 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：otto；seed 2。
- 实际验证 score=0.8295121704878295；test score=0.8297511312217195。
- 报告秒数=166.571796；参数量=2530128；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/otto/0-evaluation/2/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:49+08:00 tabm / otto / seed 3 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：otto；seed 3。
- 实际验证 score=0.8304211695788304；test score=0.8282159017453136。
- 报告秒数=136.547458；参数量=2530128；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/otto/0-evaluation/3/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:49+08:00 tabm / otto / seed 4 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：otto；seed 4。
- 实际验证 score=0.8289061710938289；test score=0.8282967032967034。
- 报告秒数=130.679903；参数量=2530128；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/otto/0-evaluation/4/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:50+08:00 tabm / otto / seed 5 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：otto；seed 5。
- 实际验证 score=0.8293101706898293；test score=0.827650290885585。
- 报告秒数=159.88463000000002；参数量=2530128；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/otto/0-evaluation/5/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:51+08:00 tabm / otto / seed 6 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：otto；seed 6。
- 实际验证 score=0.8281991718008282；test score=0.8284583063994829。
- 报告秒数=89.953694；参数量=2530128；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/otto/0-evaluation/6/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:52+08:00 tabm / otto / seed 7 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：otto；seed 7。
- 实际验证 score=0.8284011715988284；test score=0.8256302521008403。
- 报告秒数=84.475847；参数量=2530128；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/otto/0-evaluation/7/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:52+08:00 tabm / otto / seed 8 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：otto；seed 8。
- 实际验证 score=0.8299161700838299；test score=0.8291047188106012。
- 报告秒数=145.637682；参数量=2530128；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/otto/0-evaluation/8/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:53+08:00 tabm / otto / seed 9 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：otto；seed 9。
- 实际验证 score=0.8276941723058276；test score=0.826115061409179。
- 报告秒数=83.41431800000001；参数量=2530128；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/otto/0-evaluation/9/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:54+08:00 tabm / otto / seed 10 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：otto；seed 10。
- 实际验证 score=0.8299161700838299；test score=0.8291047188106012。
- 报告秒数=122.76243；参数量=2530128；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/otto/0-evaluation/10/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:55+08:00 tabm / otto / seed 11 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：otto；seed 11。
- 实际验证 score=0.8273911726088274；test score=0.8278118939883645。
- 报告秒数=78.476861；参数量=2530128；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/otto/0-evaluation/11/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:55+08:00 tabm / otto / seed 12 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：otto；seed 12。
- 实际验证 score=0.8285021714978285；test score=0.8257918552036199。
- 报告秒数=82.901445；参数量=2530128；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/otto/0-evaluation/12/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:56+08:00 tabm / otto / seed 13 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：otto；seed 13。
- 实际验证 score=0.8280981719018281；test score=0.8258726567550096。
- 报告秒数=81.50919；参数量=2530128；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/otto/0-evaluation/13/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:57+08:00 tabm / otto / seed 14 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：otto；seed 14。
- 实际验证 score=0.8281991718008282；test score=0.8289431157078216。
- 报告秒数=90.631015；参数量=2530128；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/otto/0-evaluation/14/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:58+08:00 tabm / otto / ensemble 0 (seeds 0,1,2,3,4) 完成

- 阶段：0-ensemble-5；模型：tabm；数据集/划分：otto；ensemble 0 (seeds 0,1,2,3,4)。
- 实际验证 score=0.8284011715988284；test score=0.8277310924369747。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/otto/0-ensemble-5/0/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:58+08:00 tabm / otto / ensemble 1 (seeds 5,6,7,8,9) 完成

- 阶段：0-ensemble-5；模型：tabm；数据集/划分：otto；ensemble 1 (seeds 5,6,7,8,9)。
- 实际验证 score=0.8283001716998283；test score=0.8278926955397543。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/otto/0-ensemble-5/1/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:40:59+08:00 tabm / otto / ensemble 2 (seeds 10,11,12,13,14) 完成

- 阶段：0-ensemble-5；模型：tabm；数据集/划分：otto；ensemble 2 (seeds 10,11,12,13,14)。
- 实际验证 score=0.8280981719018281；test score=0.8283775048480931。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/otto/0-ensemble-5/2/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:41:00+08:00 seeds 模型汇总完成

- 模型/数据集：tabm / otto；15种子全部完成。
- test score均值=0.8276449041154924；样本标准差=0.001548376842865033。
- 五模型集成组数=0；集成均值=。
- 平均每种子报告秒数=112.19205273333334（report.time；并行队列，不可用于效率对比）。
- 来源：paper/exp/course/A/tabm/otto；汇总：results/A/stages/models/tabm/otto/seeds.csv。

## 2026-12-22T13:41:01+08:00 ensemble 模型汇总完成

- 模型/数据集：tabm / otto；15种子全部完成。
- test score均值=0.8276449041154924；样本标准差=0.001548376842865033。
- 五模型集成组数=3；集成均值=0.8280004309416074。
- 平均每种子报告秒数=112.19205273333334（report.time；并行队列，不可用于效率对比）。
- 来源：paper/exp/course/A/tabm/otto；汇总：results/A/stages/models/tabm/otto/ensemble.csv。

## 2026-12-22T13:41:02+08:00 更新阶段数据总表

- 实际已完成种子=185；15种子完整模型/数据集=11；集成组=33。
- auto_progress_results.csv 保留partial；main_results.csv仅列15种子完整组，集成完成数单列。
- 不计算未完成全任务的排名或论文复现结论。

## 2026-12-22T13:41:02.829019+08:00 自动提交部署与发布凭据修复

- 完成内容：task-a-results已运行，真实单种子/集成/模型汇总提交持续产生；原训练tmux和4组并行保持运行。
- Git历史：安全对齐本机6bf710940与组长origin/A更新，未覆盖训练输出；保留服务器历史日志并追加本机缺失记录。
- 发布：本机独立缓存已通过SSH下载服务器提交；直连失败后使用已存在的本机代理连接GitHub。
- 修复：发布程序复用本机已登录GitHub CLI，记录fetched_head与pending状态；成功才标记published。
- 待处理：GitHub返回403，账号shishaohua_ruijie无Hanggoash/ML-tabm写权限；当前只完成服务器提交/本机Git备份，尚未推送GitHub。后台重试，已请求用户添加协作者或切换有写权限的账号。
- 验证：GitHub仓库读取成功；真实push权限失败已复核，不将读取/fetch成功写成push成功。

## 2026-12-22T13:41:33+08:00 mlp / higgs-small / seed 8 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：higgs-small；seed 8。
- 实际验证 score=0.7280724120346762；test score=0.7219275879653239。
- 报告秒数=146.433816；参数量=231202；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/higgs-small/0-evaluation/8/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:41:33+08:00 mlp / higgs-small / seed 9 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：higgs-small；seed 9。
- 实际验证 score=0.7216343702192759；test score=0.7149413564507904。
- 报告秒数=77.745509；参数量=231202；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/higgs-small/0-evaluation/9/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:41:34+08:00 tabm / diamond / seed 12 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：diamond；seed 12。
- 实际验证 score=-0.1291552869016457；test score=-0.13120532921868794。
- 报告秒数=154.540944；参数量=509760；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/diamond/0-evaluation/12/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:41:35+08:00 更新阶段数据总表

- 实际已完成种子=188；15种子完整模型/数据集=11；集成组=33。
- auto_progress_results.csv 保留partial；main_results.csv仅列15种子完整组，集成完成数单列。
- 不计算未完成全任务的排名或论文复现结论。

## 2026-12-22T13:42:36+08:00 mlp / higgs-small / seed 10 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：higgs-small；seed 10。
- 实际验证 score=0.7276262111167772；test score=0.7164201937786844。
- 报告秒数=138.76841；参数量=231202；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/higgs-small/0-evaluation/10/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:42:37+08:00 tabm / diamond / seed 13 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：diamond；seed 13。
- 实际验证 score=-0.12902915759432987；test score=-0.1302744403554586。
- 报告秒数=170.630722；参数量=509760；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/diamond/0-evaluation/13/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:42:38+08:00 更新阶段数据总表

- 实际已完成种子=190；15种子完整模型/数据集=11；集成组=33。
- auto_progress_results.csv 保留partial；main_results.csv仅列15种子完整组，集成完成数单列。
- 不计算未完成全任务的排名或论文复现结论。

## 2026-12-22T13:44:41+08:00 自动汇总/提交/发布验证完成

- 完成内容：服务器task-a-results与本机publish_a.py已部署，每30秒观察DONE并细粒度提交/发布；当前训练持续运行。
- 实证快照：13:43:09北京时间记录190个真实种子、11个完整模型/数据集组、33组五模型集成；重复检查new_commits=0、errors=[]。
- Git实证：从6bf710940至90a2d314d已有249次自动后续提交（190种子、33集成、25汇总、1发布修复）。
- 权限处理完成：用户指定Penicillin520，并确认官方GitHub CLI授权；本机已成功切换该账号。
- 发布成功：2026-12-22T13:43:50+08:00，本机published_head=90a2d314dcd5b06f9de1cafc034788bb6ec2d1c2，GitHub origin/A正常push成功；先前403已解决。
- 白名单验证：新增结果路径只属于results/A和paper/exp/course/A，不含模型权重、预测、数据集或local凭据。
- 限制：本机保持唤醒、联网和代理可用，发布失败重试；服务器训练/提交独立运行。未到位TabReD和未完成实验继续标记未完成；并行报告时间不可用于独占训练效率比较。

## 2026-12-22T12:44:15.557320+08:00 priority: diamond

- 目的：任务 A priority 实验。
- 代码版本：b3bdcb4f922de93cae25f9f553a5f1d63ad984a4（分支 A）。
- 命令：`/root/autodl-tmp/ML-tabm/paper/local/a-blackwell-env/bin/python results/A/scripts/run_a.py --phase priority --datasets churn california house adult diamond otto higgs-small --workers 2`。
- 数据集 / 种子：diamond；0–14。
- GPU / 环境：{'torch': '2.7.1+cu128', 'cuda_runtime': '12.8', 'gpu': 'NVIDIA GeForce RTX 4090 D', 'capability': (8, 9)}。
- 运行记录：`results/A/run_status_priority_20261222-124415-557320.json`。
- mlp：completed；本次调用 864.8 秒；日志 `results/A/logs/mlp__diamond.log`。
- tabm：completed；本次调用 2464.8 秒；日志 `results/A/logs/tabm__diamond.log`。
- 指标来源：对应 course/A 输出的 report.json；本次调用耗时包含续跑检查，不能当作单模型训练时间。

## 2026-12-22T13:45:11+08:00 mlp / higgs-small / seed 11 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：higgs-small；seed 11。
- 实际验证 score=0.7309408465068843；test score=0.7226415094339622。
- 报告秒数=172.80233900000002；参数量=231202；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/higgs-small/0-evaluation/11/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:45:12+08:00 tabm / diamond / seed 14 完成

- 阶段：0-evaluation；模型：tabm；数据集/划分：diamond；seed 14。
- 实际验证 score=-0.12926711520776168；test score=-0.13080206370426334。
- 报告秒数=158.437181；参数量=509760；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/diamond/0-evaluation/14/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:45:13+08:00 tabm / diamond / ensemble 0 (seeds 0,1,2,3,4) 完成

- 阶段：0-ensemble-5；模型：tabm；数据集/划分：diamond；ensemble 0 (seeds 0,1,2,3,4)。
- 实际验证 score=-0.12873320090314894；test score=-0.13027790753932655。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/diamond/0-ensemble-5/0/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:45:13+08:00 tabm / diamond / ensemble 1 (seeds 5,6,7,8,9) 完成

- 阶段：0-ensemble-5；模型：tabm；数据集/划分：diamond；ensemble 1 (seeds 5,6,7,8,9)。
- 实际验证 score=-0.12989733191770086；test score=-0.13149213821240677。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/diamond/0-ensemble-5/1/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:45:14+08:00 tabm / diamond / ensemble 2 (seeds 10,11,12,13,14) 完成

- 阶段：0-ensemble-5；模型：tabm；数据集/划分：diamond；ensemble 2 (seeds 10,11,12,13,14)。
- 实际验证 score=-0.1286981593664524；test score=-0.13047644826597266。
- 报告秒数=None；参数量=None；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/tabm/diamond/0-ensemble-5/2/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:45:15+08:00 seeds 模型汇总完成

- 模型/数据集：tabm / diamond；15种子全部完成。
- test score均值=-0.13104268013987275；样本标准差=0.0008635971175542084。
- 五模型集成组数=0；集成均值=。
- 平均每种子报告秒数=163.36596753333333（report.time；并行队列，不可用于效率对比）。
- 来源：paper/exp/course/A/tabm/diamond；汇总：results/A/stages/models/tabm/diamond/seeds.csv。

## 2026-12-22T13:45:16+08:00 ensemble 模型汇总完成

- 模型/数据集：tabm / diamond；15种子全部完成。
- test score均值=-0.13104268013987275；样本标准差=0.0008635971175542084。
- 五模型集成组数=3；集成均值=-0.13074883133923532。
- 平均每种子报告秒数=163.36596753333333（report.time；并行队列，不可用于效率对比）。
- 来源：paper/exp/course/A/tabm/diamond；汇总：results/A/stages/models/tabm/diamond/ensemble.csv。

## 2026-12-22T13:45:17+08:00 更新阶段数据总表

- 实际已完成种子=192；15种子完整模型/数据集=12；集成组=36。
- auto_progress_results.csv 保留partial；main_results.csv仅列15种子完整组，集成完成数单列。
- 不计算未完成全任务的排名或论文复现结论。

## 2026-12-22T13:46:49+08:00 mlp / higgs-small / seed 12 完成

- 阶段：0-evaluation；模型：mlp；数据集/划分：higgs-small；seed 12。
- 实际验证 score=0.7250127485976543；test score=0.7185619581845997。
- 报告秒数=101.091116；参数量=231202；并行队列耗时不能作独占训练效率对比。
- 来源：paper/exp/course/A/mlp/higgs-small/0-evaluation/12/report.json 与同目录 DONE；本次提交仅此运行及其配置/汇总。
- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。

## 2026-12-22T13:46:50+08:00 更新阶段数据总表

- 实际已完成种子=193；15种子完整模型/数据集=12；集成组=36。
- auto_progress_results.csv 保留partial；main_results.csv仅列15种子完整组，集成完成数单列。
- 不计算未完成全任务的排名或论文复现结论。

## 7个TabReD数据集准备与校验完成

- 本地来源：`4bf138cab53f597e7be3d39ab860eb832a2b89ba`。
- 训练报告：0；集成报告：0。
- 可复查证据：`results/A/milestones/tabred-data-ready.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## 阶段一首批7个数据集完成：MLP/TabM，210次训练及42份集成

- 本地来源：`4bf138cab53f597e7be3d39ab860eb832a2b89ba`。
- 训练报告：210；集成报告：42。
- 可复查证据：`results/A/milestones/phase1-public7.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## common9对照完成：MLP/TabM，270次训练及54份集成

- 本地来源：`4bf138cab53f597e7be3d39ab860eb832a2b89ba`。
- 训练报告：270；集成报告：54。
- 可复查证据：`results/A/milestones/common9-baselines.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## common9四深度模型对照实验完成：540次训练及108份集成

- 本地来源：`4bf138cab53f597e7be3d39ab860eb832a2b89ba`。
- 训练报告：540；集成报告：108。
- 可复查证据：`results/A/milestones/common9-four-models.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## common9-baselines 对比汇总完成：9个数据集、2个模型

- 本地来源：`4bf138cab53f597e7be3d39ab860eb832a2b89ba`。
- 训练报告：270；集成报告：54。
- 可复查证据：`results/A/milestones/declared-common9-baselines.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## common9-ensemble5 对比汇总完成：9个数据集、4个模型

- 本地来源：`4bf138cab53f597e7be3d39ab860eb832a2b89ba`。
- 训练报告：540；集成报告：108。
- 可复查证据：`results/A/milestones/declared-common9-ensemble5.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## common9 对比汇总完成：9个数据集、4个模型

- 本地来源：`4bf138cab53f597e7be3d39ab860eb832a2b89ba`。
- 训练报告：540；集成报告：108。
- 可复查证据：`results/A/milestones/declared-common9.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## common9-with-gbdt 对比汇总完成：9个数据集、7个模型

- 本地来源：`b797080eeaf7bf75bf544af2f48ca706be8ffa17`。
- 训练报告：945；集成报告：108。
- 可复查证据：`results/A/milestones/declared-common9-with-gbdt.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## main43四模型及Mercedes替代实验完成：332组、4980次训练及996份集成

- 本地来源：`3cd4e7fdfd56bac5e8243169b7a5766026bb1eed`。
- 训练报告：4980；集成报告：996。
- 可复查证据：`results/A/milestones/main43-core.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## main43-ensemble5 对比汇总完成：43个数据集、4个模型

- 本地来源：`3cd4e7fdfd56bac5e8243169b7a5766026bb1eed`。
- 训练报告：4980；集成报告：996。
- 可复查证据：`results/A/milestones/declared-main43-ensemble5.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## main43 对比汇总完成：43个数据集、4个模型

- 本地来源：`3cd4e7fdfd56bac5e8243169b7a5766026bb1eed`。
- 训练报告：4980；集成报告：996。
- 可复查证据：`results/A/milestones/declared-main43.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：lightgbm / why/regression-num-medium-0-isolet，15种子

- 本地来源：`ea8758a147a4e1d2ebd016bdfda5bb7aa369443b`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-lightgbm-101ee5f23f42.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：lightgbm / why/regression-num-medium-1-isolet，15种子

- 本地来源：`ea8758a147a4e1d2ebd016bdfda5bb7aa369443b`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-lightgbm-41988456a54b.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：lightgbm / why/regression-num-medium-2-isolet，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-lightgbm-011d4a13e412.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：lightgbm / why/regression-num-large-0-year，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-lightgbm-5aae1f5dc6b3.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：lightgbm / why/classif-cat-medium-1-KDDCup09_upselling，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-lightgbm-5bbc49e4d6e4.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：lightgbm / why/regression-cat-large-0-nyc-taxi-green-dec-2016，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-lightgbm-63c9dcba0587.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：lightgbm / why/regression-cat-large-0-particulate-matter-ukair-2017，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-lightgbm-ad4e5d5e0a5e.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：lightgbm / why/regression-num-medium-0-pol，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-lightgbm-bf5c74378124.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：lightgbm / why/regression-num-medium-0-superconduct，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-lightgbm-e3ebd8e0a5f8.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-num-medium-1-wine_quality，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-0142f2bf2e86.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-cat-medium-1-Mercedes_Benz_Greener_Manufacturing，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-0911ac689ef2.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-num-medium-0-wine_quality，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-0a54680dcb40.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/classif-num-medium-0-wine，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-0b3516a7bad7.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/classif-num-medium-2-wine，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-0f92937df730.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-num-medium-0-isolet，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-101ee5f23f42.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/classif-num-medium-3-phoneme，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-150f5469fb64.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-cat-medium-4-Mercedes_Benz_Greener_Manufacturing，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-270485cf3fc4.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-cat-medium-1-analcatdata_supreme，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-496262597ed0.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-cat-medium-3-Mercedes_Benz_Greener_Manufacturing，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-6492e3af3027.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-cat-medium-4-analcatdata_supreme，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-887ff40a2d80.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-cat-medium-2-analcatdata_supreme，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-96acd6f35cc6.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-cat-medium-3-analcatdata_supreme，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-a1a8a04eed55.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/classif-num-medium-3-wine，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-a3c9016469e0.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/classif-num-medium-4-phoneme，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-b05a1ee21e98.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/classif-num-medium-1-wine，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-b4c20fb07131.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-cat-medium-2-Mercedes_Benz_Greener_Manufacturing，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-b68384b44e1e.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-cat-medium-0-Mercedes_Benz_Greener_Manufacturing，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-c5ae9b68d7f2.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/classif-num-medium-4-wine，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-c5e1d3926e55.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/classif-num-medium-1-phoneme，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-d27e958e0ca8.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-cat-medium-0-analcatdata_supreme，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-d5d6c936dd6b.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/classif-num-medium-2-phoneme，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-d825c6cc2e73.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-num-medium-2-wine_quality，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-e73d64ee1adc.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/classif-num-medium-0-phoneme，15种子

- 本地来源：`8b64edf9f5f24adc32f3206f4503e52074eda526`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-fe2a9d7044c0.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-num-medium-2-isolet，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-011d4a13e412.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-num-medium-1-pol，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-03c557fb6844.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-num-medium-0-cpu_act，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-0c728cdf71d0.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/classif-num-medium-1-credit，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-13e2a1473dd5.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-cat-medium-0-house_sales，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-1b541935ae3f.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-cat-medium-2-Brazilian_houses，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-25224cf630b2.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-num-medium-1-MiamiHousing2016，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-26ddab0847c6.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/classif-num-large-0-jannis，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-29e40ff2d68b.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-cat-medium-0-OnlineNewsPopularity，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-2b327f9864df.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-cat-medium-1-Brazilian_houses，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-2e564017b6b1.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-num-medium-0-Ailerons，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-322019270070.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/classif-num-medium-0-kdd_ipums_la_97-small，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-3ae05c37b82a.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-num-medium-1-isolet，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-41988456a54b.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-num-medium-0-medical_charges，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-4d92af52a6c1.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/classif-num-medium-2-bank-marketing，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-4eb6758cdfcf.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/classif-num-medium-0-bank-marketing，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-50bd094dc0ab.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-num-medium-2-cpu_act，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-5144aee12d63.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-num-large-0-year，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-5aae1f5dc6b3.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/classif-cat-medium-1-KDDCup09_upselling，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-5bbc49e4d6e4.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/classif-num-medium-0-MagicTelescope，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-6112c3931156.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-num-medium-0-elevators，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-675bc0ac86d8.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/classif-cat-medium-0-KDDCup09_upselling，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-6a462bd60410.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/classif-num-medium-0-credit，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-750bdbfe2fc4.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/classif-num-medium-1-MagicTelescope，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-828d0a0de59b.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/classif-num-medium-2-MagicTelescope，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-8611b693366c.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-num-medium-1-Ailerons，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-8b501f13b5b8.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/classif-num-large-0-MiniBooNE，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-8bf3f269f1bc.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-num-medium-1-cpu_act，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-9295d0f612dc.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/classif-num-medium-2-kdd_ipums_la_97-small，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-9457dc520404.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-num-medium-2-Ailerons，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-9f69b6602f97.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-cat-medium-0-Brazilian_houses，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-a10565cb5499.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-num-medium-2-MiamiHousing2016，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-afd256b16cd8.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-num-medium-1-elevators，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-b190802005cd.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/classif-num-medium-1-kdd_ipums_la_97-small，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-b3b2792a5b4e.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-num-medium-0-MiamiHousing2016，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-b735f5309c35.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-num-medium-0-pol，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-bf5c74378124.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/classif-num-medium-1-bank-marketing，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-c4d9a1e80f85.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-num-medium-0-fifa，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-c5b589d21841.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-num-medium-0-superconduct，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-e3ebd8e0a5f8.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/classif-cat-medium-2-KDDCup09_upselling，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-e58efd69400f.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-num-medium-1-fifa，15种子

- 本地来源：`2e2122a5f875f55852847a8095a0545e36d5a5cc`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-f11399635e95.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-cat-large-0-nyc-taxi-green-dec-2016，15种子

- 本地来源：`c30ad8c238e7dee3d0e790474108946955d8fe86`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-63c9dcba0587.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/classif-cat-large-0-road-safety，15种子

- 本地来源：`c30ad8c238e7dee3d0e790474108946955d8fe86`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-a7d51d203ec6.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / why/regression-cat-large-0-particulate-matter-ukair-2017，15种子

- 本地来源：`c30ad8c238e7dee3d0e790474108946955d8fe86`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-ad4e5d5e0a5e.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## 2026-12-26 验收 12 月 24 日冻结的 TabM 基线并核对论文表 18–20

- [验收报告](acceptance_20261226/README.md)以 2026-12-24 停机归档为准，未计入 12 月 25 日新增的 GBDT 结果。本次复算未新增训练。
- 核对 43 个数据集、83 个划分、种子 0–14，含 4,980 次深度模型训练、996 组集成和 1,679 次 GBDT 训练。TabM 相对 MLP 提升 +2.18%，作者同范围为 +2.13%。归档内七模型可比交集为 10 个数据集。
- 公共统计自检通过，验收脚本重复运行的 CSV 一致。命令见报告第 4 节。
- 本地来源 `33da07737938bd3b9f756bce9ba7423533e60137`，详见[验收清单](milestones/acceptance-20261226.json)。

## GBDT对照完成：xgboost / tabred/maps-routing，15种子

- 本地来源：`cf43d33f094d4c4a5ccfad42368a367b1b736f70`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-07928ff86363.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。

## GBDT对照完成：xgboost / tabred/delivery-eta，15种子

- 本地来源：`cf43d33f094d4c4a5ccfad42368a367b1b736f70`。
- 训练报告：15；集成报告：0。
- 可复查证据：`results/A/milestones/declared-gbdt-xgboost-663af884d085.json`。
- 本地细粒度历史保留，GitHub以里程碑组织新增提交。
