# A：GPU空闲时的文件缓存恢复

当前运行策略见RUNTIME_STABILITY.md：每30秒检查，在RAM低于22 GiB时提前维护至24 GiB，不再等待GPU空闲；下文保留历次诊断和当时的策略记录。

2026-12-23 14:47（北京时间）核验，两轮各5次GPU采样均为0%，无真实GPU训练worker，但标准核心队列仍持有原锁。4个候选组都在显存准入等待：可用RAM约15.5 GiB，低于原16 GiB门槛；显存仅454 MiB，磁盘约12.1 GiB。cgroup内存中匿名内存约3.6 GiB、文件缓存约41.9 GiB，无OOM/OOM-kill。

14:49只对Task A中已完成15种子和3份集成的62个checkpoint执行只读POSIX_FADV_DONTNEED建议。可用RAM从15.5279升至20.0645 GiB；文件inode、长度和mtime保持不变。实际记录见logs/gpu_ram_cache_recovery_20261223.json。未删除权重、优化器、预测、报告或源数据，未结束任何训练进程，未绕过锁。原核心队列自动启动Ailerons/MLP、superconduct/TabM†mini、wine_quality/MLP；后续一次采样GPU为93%。

watch_gpu_ram_a.py负责后续自动处理，每60秒检查，采用独立gpu_ram_cache_guard.lock。只在准入状态新鲜、唯一标准队列健康、存在待跑组、RAM低于16 GiB且文件缓存至少1 GiB时处理；至少两次观测并间隔45秒。完全空闲要求无活跃准入和GPU worker、GPU≤5%、显存≤2 GiB；低负载允许最多两个活跃准入，且全部精确匹配该标准队列的健康子worker，GPU≤35%、显存≤12 GiB，无活跃或待调度独占任务。只建议释放资格校验通过的已完成checkpoint缓存，与checkpoint维护共用锁，目标RAM20 GiB，单次建议范围最多8 GiB，五分钟冷却。建议字节数不是实测释放量，以前后cgroup快照为准。缓存建议本身无需磁盘写入，不以磁盘10 GiB门槛阻塞它，让原checkpoint维护也能恢复所需RAM；训练的磁盘门槛仍由原队列执行。

此守护不启动训练writer、不修改16 GiB RAM/10 GiB磁盘门槛、官方配置、数据划分或15种子要求。文件缓存释放后由现有队列自行准入。GPU队列退出后守护保持待命，正常恢复队列出现时按其真实PID继续检查；MONITOR_STOP或2026-12-24 12:00截止时结束。动态状态见logs/gpu_ram_cache_guard_status.json；实际动作账本见logs/gpu_ram_cache_recoveries.jsonl。小时源提交、六小时GitHub里程碑与本机完整备份保持原安排。

## 2026-12-23 15:31–15:35 第二次低并发排查

- 首轮GPU采样为13%、13%、14%、14%、14%；第二轮为13%、23%、13%、14%、13%。TabM/cpu_act划分1的唯一worker正常推进至14/15种子，另外3组等待；RAM约15.44–15.46 GiB，匿名内存约4.82 GiB、文件缓存约40.76 GiB，无OOM。旧守护因存在活跃worker而跳过，未覆盖此场景。
- 原cpu_act任务自然完成后，原核心队列自行启动TabM/elevators划分1、MLP†/MiamiHousing2016划分1、MLP/fifa划分1。15:34:56五次采样92%、91%、69%、86%、90%，中位数90%；显存约5.23 GiB。此轮恢复发生在新守护执行缓存建议之前，不能记为缓存释放效果。
- 只热重载缓存守护，最终核验PID544692，原核心控制器437909、健康GBDT worker413157和三个GPU worker身份保持。守护已覆盖持续低并发，3个健康任务的高负载情况下状态为busy_or_exclusive_training，不再为提高利用率另开主队列。
- 验证：语法检查；隔离状态检查确认低负载及完全空闲均需两次观测，跳过高GPU利用率、外来worker、独占worker、待调度独占、过期准入及尚未绑定PID。部署前校验服务器源文件哈希，在原小时记录器commit.lock下替换，部署/进程保留凭据位于忽略目录paper/local/gpu-ram-low-load-20261223/。
- 未提前触发提交或推送：当时下次小时源提交为15:38:51；六小时GitHub里程碑规则保持。日间和夜间原有每小时巡检已同步此检查条件。

## 2026-12-23 16:47 核心队列退出后的断点恢复

- 实测GPU连续五次为0%、显存1 MiB，原核心队列已于16:20退出；恢复前300/332配置完成15种子及三集成，另外30份配置尚需450次训练、2份已完成训练但缺三集成。
- run_status_core_20261223-101544-113992.json记录首个失败为MLP/wine_quality划分1，错误Disk reserve reached；它设置全局stop，导致MLP/pol划分1在准入等待中报GPU admission stopped，其余待跑组未执行。不是训练器或显卡故障。16:47数据盘已恢复约11.8 GiB，可用RAM约16.4 GiB。
- run_a.py将组开始时的磁盘不足改为每5秒等待，按10 GiB保留量复查，等待/恢复写入logs/disk_reserve_waits.jsonl；遵守全局stop、MONITOR_STOP及动态截止，不因短暂磁盘门槛主动停止其他健康任务。模型配置、种子和指标算法保持。
- 使用已有--recover-after-current恢复入口，显式选择9个含未完成项目的数据集组、15种子、最多4并发及memory-guard；子队列仍须获取原run_a.lock/run_a_fill.lock/run_a_supplement.lock。完成种子复用DONE和配置核验；补齐两份缺失集成。恢复状态见logs/core_memory_recovery_status.json，启动日志见logs/core_resume_launch.log。原CPU队列和LightGBM/cooking-time健康worker保留。
- 缓存守护不再因旧续费状态exited退出；以真实标准run_a.py确认恢复队列，并排除--recover-after-current包装进程，避免误判两个训练控制器。无真实队列时仅待命。
- 验证：训练环境预检通过36份配置；隔离检查确认磁盘9→11 GiB恢复不设置共享stop，停止标记仍生效，旧exited状态下可识别标准恢复子队列并忽略包装进程。源安装与进程复核证据在忽略目录paper/local/gpu-core-resume-20261223/。
