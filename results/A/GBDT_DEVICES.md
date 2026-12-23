# A：服务器GPU与本机CPU的GBDT队列

用户于2026-12-23要求剩余必做任务优先GPU，无法在GPU运行的配置转至本机CPU；本机数据、环境、过程及输出位于 `/Volumes/Jason512/TabM/ML-tabm`。选做实验仍全部取消。

- 接续快照：已完成CPU训练485次（XGBoost165、LightGBM165、CatBoost155）保留；剩余3205次训练。源配置246份不改，isolet/CatBoost三份来源异常仍暂缓。
- 服务器：RTX4090D，两个独立种子进程；XGBoost使用官方版本对应的CUDA接口，CatBoost使用GPU，后续任务GPU内存比例上限0.4。首次两份GPU任务在上限生效前启动，其结果同样保留并标记。
- 本机：原始数据与独立Python3.10环境位于外置盘，LightGBM3.3.5/4.3.0及CatBoost1.1.1/1.2.3分别隔离；同样的NumPy1.26.3、scikit-learn1.3.1、SciPy1.11.3、Pandas2.1.1。只运行一个CPU种子，沿用4线程设置，至少3GiB可回收内存与10GiB磁盘余量。
- LightGBM3.3.5及4.3.0已分别完成相同版本的CUDA构建，并通过官方函数8轮实际训练检查。新库以系统libstdc++和CUDA11.8运行，真实库哈希见logs/gbdt_device_environment.json。全部未完成种子现分配GPU；明确不兼容GPU的配置才执行本机CPU。
- 分配依据见 `gbdt_execution_plan.json`；原CPU队列已停止，未完成输出归档在服务器忽略目录 `paper/local/a-hybrid/interrupted-cpu/`。
- 原15个种子、4000轮上限、早停和数据划分保留。每个新结果记录真实设备、主机、版本、来源配置哈希及实际配置哈希；GPU设备参数与CPU不同，混合设备不宣称精确复现原CPU数值。
- 本机数据首次使用前逐文件核对服务器SHA256，只有完整匹配的数组才能训练。成功结果先在独立临时目录完成，再原子发布到course/A；本机结果验证后同步服务器，现有小时记录器与六小时里程碑发布负责归档，不提前提交、不强推。
- 服务器训练截至2026-12-24 12:00 Asia/Shanghai，12:10:21到期；不购买、不续费、不扩盘。本机CPU可在外置盘继续，未同步项保留完整结果。

入口：服务器 `queue_gbdt_gpu_a.py`，本机 `coordinate_gbdt_a.py`。状态：服务器 `logs/gbdt_gpu_queue_status.json`，外置盘 `paper/local/a-hybrid/cpu-status.json`，本机工作区 `logs/gbdt_local_cpu_status.json`。

切换收尾：本机新完成18次CPU训练全部保留并同步；当两版LightGBM的GPU验证完成后，未完成的homesite-insurance CPU种子停止并保留临时输出，转回GPU。当前本机仅保留CPU备援协调器，不执行GPU可用配置。GPU内存不足先等待独占并重试一次，再明确转CPU；未知错误保留并隔离。
