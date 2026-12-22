# 任务 A：AutoDL 使用方案

核实日期：2026-12-22（Asia/Shanghai）。依据为已登录控制台、租卡页面和平台官方帮助文档。本次仅查看；未充值、创建实例、初始化存储、上传文件或开机。

后续比较发现西北B区361机的RTX A4000有空闲、参考价0.92元/小时，可作为低成本起步选择；4090/5090是全量候选。具体建议见 [GPU_CHOICES.md](GPU_CHOICES.md)，无需限定必须租原来的RTX PRO 6000。

## 当前账户与主机

- 容器实例数量为 0，账户可用余额为 0 元。
- 当前选择西部 D 区主机 `bn4j86qxx5`（D38机）：RTX PRO 6000 96GB，单卡分配 25 核 CPU、120GB 内存。
- 页面空闲 GPU 为 `0/8`，当前不能依赖该主机立即开机。充值不会预留或增加空闲 GPU。
- 页面显示按量价 8.36 元/小时，另一标价 8.80 元/小时；最终以实际开机时价格为准。
- 系统盘 30GB，数据盘免费 50GB、可另扩 47GB。全部实验权重和优化器状态的粗估已接近 89GB，尚未包括数据和缓存，因此即使扩到约 97GB 也需分批归档。
- 控制台文件存储区域列表仅看到北京 B、内蒙 B、重庆 A、北京 A、西北 B、A800 专区，未看到当前 `west-D`。不能承诺这台主机支持 `/root/autodl-fs`；先按本地数据盘和 Mac 备份安排，或选择明确支持文件存储且有更大数据盘的主机。

## 推荐流程

### 1. 充值前完成本地准备

确认 A 分支，检查本次脚本和配置，准备代码包。数据无需先下载到 Mac；本次尚未下载真实实验数据。

代码包必须包含当前未提交的新文件。仅在服务器 clone 远端 A 分支会漏掉本次准备工具。打包排除 `paper/local/` 的本机环境、数据及大型训练文件。

TabReD 的 `sberbank-housing` 和 `ecom-offers` 优先向组长要转换好的数据；自行下载时需用户先完成相应 Kaggle 竞赛规则接受步骤。完整任务需七个 TabReD 数据集，不含 weather。

### 2. 创建一张卡的按量实例

控制台 → 容器实例 → 租用新实例。选择有空闲 GPU 的主机、1 张 RTX PRO 6000、合适数据盘和基础镜像。

已在当前镜像菜单核实可用组合：`Miniconda → conda3 → Python 3.10 (Ubuntu 22.04) → CUDA 11.8`。推荐以它建立独立 Python 环境，A 的 setup 脚本会安装 Torch 2.7.1/cu128；镜像中的 CUDA 11.8 不等于最终 Torch wheel 的 CUDA 运行库版本。仍须实际 GPU 预检验证兼容。

平台快速开始说明是「创建并开机」，不能把新实例的首次创建当成无卡启动。先完成创建，再关机切换无卡模式，首次正常开机期间会计费。具体付费创建操作在用户充值、确定主机后执行。

### 3. 切到无卡模式做轻量准备

容器实例关机后，使用无卡模式开机。官方说明为 **0.5 核 CPU、2GB 内存、无 GPU，0.1 元/小时**；同一主账号同时只能有一个无卡实例。

适合顺序下载压缩包、上传代码、解压、安装依赖；2GB 内存不能保证安装全过程或所有解压操作都足够，遇到资源不足时改正常模式。大型 TabReD 转换、全量数据检查和 GBDT 不应安排在无卡模式。

无卡模式保留已有数据和环境，但不预留 GPU。准备结束后正常开机若 GPU 已被租走，需要等待或按平台迁移/克隆流程换主机。

### 4. 在服务器直接下载与安装

通过实例「快捷工具 → JupyterLab」打开终端，或使用实例显示的 SSH 命令连接。域名、端口和密码以实例页面为准，不使用官方文档的示例值。

将项目放到 `/root/autodl-tmp/ML-tabm`，使数据、实验输出和独立环境使用数据盘。公开数据直接下载到此项目的 `paper/local/` 并解压到 `paper/data/`。可按需要在服务器终端执行官方学术资源加速：

```bash
source /etc/network_turbo
```

它支持 GitHub/Hugging Face，但平台不保证可用性；没有实际实例前不能确认该主机的数据下载速度。

安装环境与生成配置：

```bash
cd /root/autodl-tmp/ML-tabm
bash results/A/scripts/setup_blackwell.sh
source paper/local/a-blackwell-env/bin/activate
python results/A/scripts/prepare_a.py generate
```

数据下载、转换和预检命令详见 [BEFORE_GPU.md](BEFORE_GPU.md)。如果镜像里的 Python 命令不是 `python3.10`，用 `A_PYTHON_BIN` 指定实际的 Python 3.10 或 3.11 路径。不要复制 Mac 虚拟环境，不要用根目录的 `uv sync` 建 A 的训练环境。

上传代码优先使用 SSH/SCP 或上传一个压缩包到 JupyterLab（网页只支持文件，不支持整个目录）。只有主机所在地区支持且初始化了文件存储时，才能不开实例先上传到文件存储，再从 `/root/autodl-fs` 拷贝到数据盘。

### 5. 正常开机后完成验收与首批实验

无卡准备完成后关机，再正常开机。GPU 预检实际验证 CUDA 与 BF16，不以页面显示的 CUDA 13.2 代替验证。

```bash
cd /root/autodl-tmp/ML-tabm
source paper/local/a-blackwell-env/bin/activate
python results/A/scripts/prepare_a.py check --phase priority --gpu
tmux new -s task-a
```

在 tmux 中先短跑，再启动首批对照组：

```bash
python results/A/scripts/run_a.py --phase priority --datasets california --seeds 1 --workers 1
python results/A/scripts/run_a.py --phase priority --workers 2
```

首批九个数据集、MLP/TabM、15 种子共 270 次运行。之后运行 `--phase core --workers 2`，复用已完成种子。每组完成自动写入日志；状态与详细输出在 `results/A/`。CPU 基线用另外两个官方仓库，尚未由本次脚本统一准备。

### 6. 备份并关机

每完成一组，保留报告、配置、DONE 和预测文件，完成五模型集成后再安排权重归档。数据盘只有 50GB 时，持续检查空间并分批回传。当前 runner 不会自动删除文件。

按量计费依据实例开关机时间，空闲 GPU、退出 SSH、关闭网页或停止 Python 不会结束计费。训练结束在控制台关机，并确认状态已关机。

关机保留系统盘和数据盘；**连续关机 15 天会释放实例并清空数据，释放后不可恢复**。镜像仅保存系统盘，不包含 `/root/autodl-tmp`，不能用「保存镜像」代替实验数据备份。付费扩容盘和超出免费容量的文件存储，在实例关机后仍可能计费。

## 充值与实际验证的边界

当前仅已探明平台操作和规则。尚无实例，无法验证 SSH、GPU wheel、真实数据下载、磁盘实际容量或目标机吞吐。Linux 环境和真实数据短跑通过后才可确认完整上卡就绪。

本地已完成 CPU 合成数据集成验证：四种深度模型、回归/二分类任务、各五种子，共 40 次短训练和 8 次五模型集成通过，断点续跑保留已完成检查点。它验证准备工具可调用官方流水线，不是论文复现结果或目标 GPU 性能证明。

先用按量模式做验收，测出吞吐后再比较包日价格。既有完整深度实验时间估算为 16–30 小时，预算可按 36 小时余量规划；这是尚未在目标机实测的估计。充值金额由用户按最终选择的主机价格和存储费用确定。

## 已查看的官方依据

- [快速开始](https://www.autodl.com/docs/quick_start/)
- [省钱绝招：无卡模式](https://www.autodl.com/docs/save_money/)
- [充值与计费](https://www.autodl.com/docs/price/)
- [实例目录与资源](https://www.autodl.com/docs/env/)
- [数据保留](https://www.autodl.com/docs/instance_data/)
- [上传文件](https://www.autodl.com/docs/scp/)
- [文件存储](https://www.autodl.com/docs/fs/)
- [SSH](https://www.autodl.com/docs/ssh/)
- [学术资源加速](https://www.autodl.com/docs/network_turbo/)
