# A：CPU与RTX4090D的GBDT耗时评估

现场测量完成：2026-12-23T21:09:47.796915 Asia/Shanghai。当前RTX4090D，16逻辑CPU、62GiB RAM限额；保留健康CPU GBDT任务。XGBoost原CPU配置为1线程，另测8线程；CatBoost为4线程。每项8轮预热、128轮训练，保持原数据及其他统计超参数。单次短测用于资源规划，不是正式baseline指标，也不是独占整机计时。

| 模型 | 数据集 | CPU原配置秒 | CPU8线程秒 | GPU秒 | GPU相对原CPU倍数 |
|---|---|---:|---:|---:|---:|
| xgboost | california | 1.26 | 0.54 | 0.57 | 2.21× |
| xgboost | higgs-small | 18.13 | 4.77 | 2.46 | 7.38× |
| xgboost | tabred/cooking-time | 87.11 | 19.50 | 12.01 | 7.26× |
| catboost | california | 0.93 | — | 1.00 | 0.92× |
| catboost | higgs-small | 4.51 | — | 1.16 | 3.89× |
| catboost | tabred/cooking-time | 32.48 | — | 3.64 | 8.93× |

training_seconds来自官方模型函数的report.time；wall_seconds另见CSV，包含本次数据处理、预测及输出，不包含进程导入和预热。128轮短测的加速比不能直接当作完整4000轮的精确比率；早停位置、树结构、固定初始化成本均可能改变比值。

主要发现：XGBoost相对当前单线程CPU快约2.2–7.4倍；CPU改8线程后，GPU在california略慢，在higgs-small/cooking-time分别快约1.94/1.62倍。CatBoost在california略慢，在higgs-small约3.89倍，在高特征cooking-time约8.93倍。大特征数据的GPU收益明显，小数据不能统一套用这个倍数。

当前LightGBM没有可直接工作的GPU环境：3.3.5构建未启用GPU/CUDA，4.3.0未启用CUDA且OpenCL找不到设备，因此本次不编造LightGBM GPU加速比。两套XGBoost GPU均已实际运行；CatBoost GPU短测也已成功。

正式CPU完整记录：cooking-time的XGBoost每种子约26–28分钟，LightGBM约10分钟，CatBoost约17–18分钟。结合128轮比率和线性轮数外推，XGBoost GPU粗估约4–7分钟/种子，CatBoost GPU粗估约2–3分钟/种子；这些是规划估算，不是完整GPU训练实测。

对剩余214份可运行配置不能给一个统一GPU倍数：其中XGBoost72份、LightGBM72份、CatBoost70份，多数是不同规模和结构的数据集。CPU线程优化能明显改善XGBoost；较大数据可优先评估GPU。CatBoost的两个官方评估脚本要求GPU配置切回CPU以获得良好结果；正式复现仍使用CPU，GPU速度短测单独记录。

用户已取消全部选做实验。其本机/服务器输出、配置、队列状态和结果记录已清除，原核心332配置和GBDT输出保留；optional_gpu_experiments=false，两项小时巡检不再追加选做。当前正式GBDT运行模式未改变。

复现：results/A/scripts/assess_gbdt_devices_a.py；原始15次测量见gbdt_cpu_gpu_assessment.csv和本机忽略目录paper/local/gbdt-device-assessment-20261223/results.json。保留原小时提交及六小时GitHub里程碑安排。
