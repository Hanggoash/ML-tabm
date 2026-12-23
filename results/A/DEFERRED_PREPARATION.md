> 2026-12-23用户最新决定：取消全部选做实验及其输出，仅保留核心复现与GBDT对照。下文历史选做安排失效。

# A：后续实验准备与自动接续

2026-12-22；只操作分支A。服务器项目为 `/root/autodl-tmp/ML-tabm`。最新实际状态以 `logs/supervisor_status.json`、`gbdt_queue_status.json` 和 `analysis_status.json` 为准。

## Mercedes 与 GPU 核心队列

- 官方 `paper/exp/tabm-mini/why/*Mercedes_Benz_Greener_Manufacturing/0-evaluation/0.toml` 的五份配置已复制到 `paper/exp/course/A/tabm-mini/`，仅增加既有 `head_selection=false` 开关。
- 原始数据、标签、划分、学习率、批量大小、模型结构等不变。每份配置15种子、3份五模型集成报告。
- 五份配置加入 `experiment_manifest.csv`，共332份配置、83个划分；全量目标4980次种子训练和996份集成报告，包含已经完成的 common9 和小批实验。
- `prepare_a.py` 保留四模型的 MODELS 定义，新增 ALL_MODELS 支持 fallback；`run_a.py` 仍使用原队列锁和断点校验。
- recovery 批次已完成；既有 supervisor 于2026-12-22 16:30:14读取新清单并启动332份配置的core队列，在同一个core队列中调度Mercedes。实际runner和四个训练工作进程已核验。
- `logs/mercedes_preflight.json` 的5份配置、`core_with_fallback_preflight.json` 的332份配置均通过CPU预检；dry-run核验5个替代划分。

## GBDT 官方来源与评估组核验

- 非TabReD来源：`paper/local/a-gbdt-tabr`，原仓库 `yandex-research/tabular-dl-tabr`。
- TabReD来源：`paper/local/a-gbdt-tabred/paper`，原仓库 `yandex-research/tabred`。
- 原仓库代码与结果只读；克隆和环境均在Git忽略的 `paper/local/`。源码版本由 SOURCE_REVISION 和 `gbdt_reference_audit.json` 记录，配置逐文件保留SHA256。
- 从用户提供的参考论文英文侧提取表18–20的46×3条单模型均值和样本标准差。按同一数据集的全部划分、种子0–14聚合公开报告，识别对应的 `2-evaluation`、`default2-evaluation` 或 `evaluation`；这是定位已发表配置，不是用测试集挑选新超参数。
- house 在较早TabR报告中使用的标签单位为TabM数据/论文表格的10000倍。仅在官方来源识别与官方对比的临时投影中转换均值/指标单位；训练始终使用同一份已验证的Task A数据，原始报告和数组不改。
- homecredit-default/CatBoost 的论文标准差为nan、单模型数字对应公开种子0；定位时记录此情况，自己的实验仍计划15种子，不把论文该项当作完整15种子参照。
- 已识别并准备246份配置，计划3690次种子训练；输出为 `paper/exp/course/A/{xgboost,lightgbm,catboost}/<数据集路径>/0-evaluation/`，每份15种子，GBDT本阶段不要求集成。
- **显式暂缓3份 isolet/CatBoost 配置**：公开三个划分可用评估组聚合均值2.8852141604、标准差0.0225373118，与论文2.8847±0.0227未在表格精度下匹配；其中部分划分只有default2评估。不得静默丢弃该数据集，记录在来源审计的blocked_configs中，也不得宣称全部43数据集七模型对比完成。后续有可验证来源才能解除该项。

## 隔离环境与 CPU 队列

- `a-gbdt-tabr-env`：XGBoost1.7.4、LightGBM3.3.5、CatBoost1.1.1，取官方TabR环境版本。
- `a-gbdt-tabred-env`：XGBoost2.0.3、LightGBM4.3.0、CatBoost1.2.3，取官方TabReD paper环境版本；使用CPU LightGBM轮子。
- 两个环境通过 `.pth` 复用现有已验证训练环境的数据/PyTorch依赖；各自的GBDT包位于隔离环境，不升级GPU训练环境。
- `gbdt_worker_a.py` 直接调用相应官方 `bin/{模型}_.py` 函数。TabReD仅替换存储读取：直接加载现有X/Y_train、val、test数组，不重新划分，不修改官方预处理算法。
- 运行变化仅包括数据路径、关闭磁盘缓存及CPU设备设置；XGBoost使用CPU hist可能与原GPU hist有数值差异，需在官方对比中分析。每个差异记录在清单runtime_changes中。
- `queue_gbdt_a.py` 单锁、一个CPU工作组，优先common9；OMP/MKL/OpenBLAS线程数1，CatBoost沿用官方4线程。调低CPU优先级；GPU不可见。
- 队列使用实例cgroup的16核/约62GiB限制进行判断，不使用宿主机 `free` 显示的大内存。启动预留至少16GiB可用内存、10GiB磁盘；不符合时等待。
- 断点仅复用配置一致且DONE/report/predictions齐全的结果；保留失败输出供排查，拒绝覆盖。错误记录后可继续其他独立配置。
- 正式启动前须环境导入、实际官方CPU冒烟运行、原数组等价性和GBDT预检全部通过；冒烟降低树数且输出到 `course/A/preparation-smoke/.../trial/`，不会进入正式统计或记录器。
- 2026-12-22 16:37，两个环境版本/导入校验、12组实际分类与回归冒烟、三份原数据划分的数组等价性测试和246份配置预检全部通过；证据为 `logs/gbdt_environment.json`、`gbdt_smoke.json`、`gbdt_preflight.json`。缺DONE、错误种子及NaN均能阻止阶段完成。
- 现有巡检于16:37:08启动唯一 `task-a-gbdt`；队列PID50445、日志 `logs/gbdt_pipeline.log`。16:38核验churn的XGBoost、LightGBM均已完成15种子，正在执行CatBoost；失败清单为空。CPU队列启动时内存可用35.72GiB、磁盘30.34GiB；四个既有GPU工作进程保持，采样GPU利用率95%。

## 自动分析、提交与发布

- `analyze_stages_a.py` 每60秒检查完整证据；单独持有analysis.lock，读取报告，不占用GPU。
- 分阶段包括：common9两模型、common9四模型及集成、main43四模型及集成、common9七模型。只有249份GBDT配置全部可用且完成时才允许完整main43七模型分析。
- common9两模型、四模型和四模型ensemble5三个分析阶段均已完成，生成runs、summary、overall、vs_official、ranks_vs_paper及PNG/PDF图。四模型对应9数据集、540次种子训练、108份五模型集成报告；三个阶段的官方比较错误清单均为空。main43和包含GBDT的阶段保持waiting并列出缺项。
- 使用 `paper/tools/course_metrics.py`，用隔离的只读目录投影限定范围，避免把其他阶段尚未完成的目录混入common9检查。均值、样本标准差、R²相对提升和排名不另写公式。
- 每次输出记录有效配置/DONE/report的证据摘要。声明位于 `milestones/declarations/`，发布器再次核验已提交证据，不依据单个“完成”标记发布。
- 每1小时记录器提交种子、模型和阶段结果；新增准备脚本、审计、配置按工作内容/模型分别提交，分析阶段单独提交。复用现有提交锁，保留既有next_commit_at。
- 每6小时GitHub只发布已提交且证据完整的里程碑，新增代码作为复现依赖随里程碑发布；保留next_push_at和完整本地source-A历史，不强推。
- 不在落后的本机A checkout创建新提交；服务器A为来源，本机隔离仓库备份。

## 操作命令与截止

```bash
# 新机器先取得同一源码版本；现有服务器已下载，无需重复克隆。
git clone https://github.com/yandex-research/tabular-dl-tabr.git paper/local/a-gbdt-tabr
git -C paper/local/a-gbdt-tabr checkout 17baa9082506f8e7a0f8d11bb1e08212926a1507
git clone https://github.com/yandex-research/tabred.git paper/local/a-gbdt-tabred
git -C paper/local/a-gbdt-tabred checkout b5ef15b3749f30da7a1eb8fba21a5b54d706bf32
# 均在项目根目录运行；状态和日志先核实，无同名进程时才启动。
paper/local/a-blackwell-env/bin/python results/A/scripts/prepare_deferred_a.py
paper/local/a-blackwell-env/bin/python results/A/scripts/setup_gbdt_a.py --install
paper/local/a-gbdt-tabred-env/bin/python results/A/scripts/check_deferred_a.py
paper/local/a-gbdt-tabred-env/bin/python results/A/scripts/queue_gbdt_a.py --preflight-only
paper/local/a-gbdt-tabred-env/bin/python -u results/A/scripts/queue_gbdt_a.py
paper/local/a-gbdt-tabred-env/bin/python -u results/A/scripts/analyze_stages_a.py
```

2026-12-23 12:00 Asia/Shanghai 停止启动新训练并收尾，实例12:10:21到期；保留未完成种子与明确缺项。费用、租期、停止规则不变，不额外租卡、续费或扩盘。
