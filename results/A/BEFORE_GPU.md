# 任务 A：上卡前准备与启动手册

目标是在租用 RTX PRO 6000 96GB 之前完成数据、配置、依赖和脚本准备。上卡后只做 GPU 检查、短时吞吐标定，然后运行首批实验。

当前工具覆盖四个深度模型。GBDT 使用另外两个官方仓库，需单独在 CPU 上准备；不能将本手册理解为已经准备好了全部 GBDT 实验。

## 1. 固定实验范围与配置

本地已生成 `paper/exp/course/A/` 下的 327 份配置，并保留官方训练参数、批次大小、AMP 设置和随机种子约定。只增加 `head_selection=false`，跳过 A 的主要指标不需要的训练后子模型裁剪。

- `experiment_manifest.csv`：327 个可执行的模型×数据集划分，共 4,905 次运行。
- `dataset_checklist.csv`：83 个数据目录及所需标签文件。
- `missing_official_configs.csv`：TabM†mini 的 Mercedes 数据集 5 个划分没有公开评估配置，暂不自行补参数。
- 首批：9 个数据集 × MLP/TabM × 15 种子，共 270 次运行。

所有命令从 `ML-tabm` 根目录运行，确认 `git branch --show-current` 为 `A`。不要覆盖 `paper/exp/` 中的官方实验目录。

重新生成和查看排队计划：

```bash
python results/A/scripts/prepare_a.py generate
python results/A/scripts/run_a.py --phase priority --dry-run
```

生成器不会覆盖已被修改的 A 配置；预检会核对官方源文件哈希和配置内容。

## 2. 在 CPU 机器上完成数据准备

建议直接在云端实例的数据盘下载公开数据，无需先下载到 Mac 再上传。AutoDL 的平台流程与限制见 [AUTODL_GUIDE.md](AUTODL_GUIDE.md)：无卡模式仅有 0.5 核、2GB 内存，适合文件下载和依赖安装；大型数据转换、完整预检和 GBDT 需要正常模式的 CPU/内存资源。

先准备首批九个数据集：`churn`、`california`、`house`、`adult`、`diamond`、`otto`、`higgs-small`、`sberbank-housing`、`ecom-offers`。后两个属于 TabReD，优先向组长取得已转换的数据。

非 TabReD 数据按官方说明获取：

```bash
mkdir -p paper/local paper/data
curl -fL --retry 3 https://huggingface.co/datasets/rototoHF/tabm-data/resolve/main/data.tar -o paper/local/tabm-data.tar
tar -xf paper/local/tabm-data.tar -C paper/data
```

TabReD 应使用组长提供的数据，或在接受相关 Kaggle 规则后自行下载，再按 AGENTS.md 第 5 节转换：

```bash
cd paper
python tools/convert_tabred.py local/tabred data --datasets sberbank-housing ecom-offers
cd ..
```

全量需要七个 TabReD 数据集，不包含 weather。源文件、压缩包和转换后的数组可能同时占用空间，应在上卡前确认实际容量。数据不得提交到 Git 或公开发布。

实际目录通常为 `paper/data/california/`、`paper/data/sberbank-housing/`，`why/` 和 `tabred/` 是配置目录层级；真实数据路径以清单的 `data_directory` 列为准。

使用安装了 NumPy 的 Python 检查数据：

```bash
python results/A/scripts/prepare_a.py check --phase priority
python results/A/scripts/prepare_a.py check --phase core
```

检查内容包括 info.json、三份标签、特征矩阵、类型、行列数、分类标签范围、回归标签方差、配置一致性和磁盘余量。缺数据时返回非零退出码，并将具体问题写入 `preflight_report.json`。特征 NaN 不直接判失败，因为官方预处理会处理它们；无穷值会判失败。

## 3. 提前建立 Linux Blackwell 环境

本机是 macOS，不能将本机虚拟环境直接搬到 Linux GPU 服务器。建议在与 GPU 实例相同的 Linux x86_64 CPU 镜像上，提前安装依赖并准备数据；CUDA 版 PyTorch 的安装本身不需要 GPU。

使用 Python 3.10（也支持 3.11），执行：

```bash
bash results/A/scripts/setup_blackwell.sh
source paper/local/a-blackwell-env/bin/activate
```

如果镜像只有 Python 3.11：

```bash
A_PYTHON_BIN=python3.11 bash results/A/scripts/setup_blackwell.sh
```

环境脚本单独安装 `torch==2.7.1` 的 CUDA 12.8 wheel，并按 `requirements-blackwell.txt` 安装依赖。这里不使用原始 PyTorch 2.0.1 的 Pixi 环境。其余核心科学计算与模型包尽量沿用官方版本。

不要在仓库根目录直接运行 `uv sync` 来建立 A 的环境：根 pyproject.toml 的 uv 约束用于模型包开发，锁定更老的 Torch 和不同的数值嵌入版本。提供的 setup 脚本使用独立 venv 和 pip，避免混入这些约束。

项目旧检查点保存完整训练状态。A 的独立 worker 在自己的进程中为自产且可信的检查点设置 `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`，兼容新版 PyTorch 的默认加载策略；没有修改公共 `paper/lib/util.py`。

将本地代码包上传到目标实例，公开数据优先直接在服务器下载，组长提供的 TabReD 数据按私有文件传输。代码包必须包含当前 A 分支和本次新建的 scripts、CSV、course/A 配置；仅重新 git clone 远端 A 分支不会包含尚未推送的本地文件。不要打包本机 `paper/local/` 的 macOS 环境。

## 4. 准备 CPU 基线仓库

```bash
mkdir -p paper/local
git clone --depth 1 https://github.com/yandex-research/tabular-dl-tabr.git paper/local/tabular-dl-tabr
git clone --depth 1 https://github.com/yandex-research/tabred.git paper/local/tabred-code
```

按 A 的 AGENTS.md 第 8 节选择 XGBoost、LightGBM、CatBoost 的官方配置，记录仓库提交号，在 CPU 上先跑通一个小数据集。核对两个仓库各自的数据格式和运行环境，输出最终整理到 `paper/exp/course/A/`。GBDT 的配置、接口和汇总脚本尚未在本次工具中自动生成。

## 5. 规划存储与断点续跑

当前数据盘只有 50GB。全部检查点的模型和 Adam 状态数组粗估约 89GB，另有数据和种子缓存。因此必须按数据集分组完成、归档；不要计划永久保存全部权重。

- 每个数据集的所有模型、种子和五模型集成完成后，先确认 `report.json`、`DONE`、配置与 `predictions.npz`，再归档检查点和缓存。
- 在五模型集成完成之前保留预测；后续重算集成也依赖这些预测。
- 执行器默认保留至少 10GB 可用空间，空间不足会停止新任务，不会自动删除文件。
- 执行器以数据集为并发单元，同一数据集的模型依次运行，避免同时写入相同的预处理缓存。
- 默认不使用 `--force`；已完成的种子会跳过，未完成的种子由官方 evaluate 重新运行。完整结果若缺预测或报告，会报错而不是假装成功。
- 已完成结果还会检查参数和种子是否与本次配置一致，防止复用不同参数的旧结果。

执行器会按数据集将完成与失败情况追加到 `results/A/LOG.md`，记录版本、命令、种子、GPU 和日志路径。每阶段结束补充指标结论，再按 AGENTS.md 提交自己的 A 文件。

## 6. 上卡后的最短启动流程

进入已准备好的环境后先检查 GPU：

```bash
source paper/local/a-blackwell-env/bin/activate
python results/A/scripts/prepare_a.py check --phase priority --gpu
```

GPU 预检会实际执行 BF16 CUDA 矩阵乘法；CUDA 不可用时停止，不会静默回退 CPU。页面的 CUDA ≤13.2 不能代替这个检查。

先用三个代表数据集、一种子做运行和吞吐标定：

```bash
python results/A/scripts/run_a.py --phase core --datasets california higgs-small maps-routing --seeds 1 --workers 1
```

随后启动首批对照组：

```bash
python results/A/scripts/run_a.py --phase priority --workers 2
```

再启动全部可执行深度配置：

```bash
python results/A/scripts/run_a.py --phase core --workers 2
```

默认 15 个种子；达到五个种子后，会调用官方 ensemble 脚本，15 个种子形成三组五模型集成。短时标定的已完成种子可以被后续完整运行复用。

建议在 tmux 会话中执行，断开网页终端不会中断训练。先确认 2 个数据集组并发的显存、内存和吞吐，再考虑 `--workers 3` 或 `4`。仅使用平台分配的 GPU，不要覆盖平台设置的 CUDA_VISIBLE_DEVICES。

进度输出在终端，详细日志写入 `results/A/logs/`，每次运行状态写入带时间戳的 `run_status_<phase>_<时间>.json`。失败后先看日志，再用同一命令续跑。

## 上卡前验收

1. A 分支和本地新增文件已经传到目标机器。
2. 首批 9 个数据集检查通过；全量缺失数据已列明。
3. Linux 环境依赖安装完成，pip check 通过。
4. 327 份官方来源配置已生成，5 份未公开配置已明确标注。
5. 存储、结果归档和日志记录安排已确定。
6. 启动命令与终端保活方式已经准备好。

数据与依赖仍需用户在目标 CPU/服务器环境准备；本次工具生成不表示这些外部条件已经完成。只有通过目标机器 GPU 检查和真实数据短跑后，才能确认该机器可以正式批量运行。

兼容性依据：PyTorch 官方 [2.7 发布说明](https://pytorch.org/blog/pytorch-2-7/)、[安装历史版本](https://pytorch.org/get-started/previous-versions/)、[序列化说明](https://docs.pytorch.org/docs/2.7/notes/serialization.html)。
