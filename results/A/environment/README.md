# 环境配置与运行说明

深度模型正式环境为 Linux x86_64、Python 3.10.8、PyTorch 2.7.1+cu128、CUDA 12.8 与 RTX 4090 D。见[依赖清单](requirements-blackwell.txt)和[实际 pip freeze](environment_autodl_freeze.txt)。作者环境见 [Conda](../../../paper/environment.yaml) 或 [Pixi](../../../paper/pixi.toml)。

## 校验现有结果

以下命令在仓库根目录执行。核对配置和报告只需 Python 3.10+ 标准库，不需要训练数据或 GPU。

```bash
python3 -B results/A/scripts/verify_delivery_a.py
(cd paper && python3 -B tools/course_metrics.py check)
```

## 准备数据和环境

- 见[组内数据说明](../../../AGENTS.md#5-环境与数据)。在 `paper/data/` 下准备公开数据，TabReD 按原比赛条款和组内方式取得并转换。逐划分目录见[数据清单](../records/dataset_checklist.csv)。
- 如需深度模型 GPU 环境，在 Linux 上运行如下命令。已有环境可按实际路径调整。

```bash
python3.10 -m venv paper/local/a-baseline-env
baseline_python=paper/local/a-baseline-env/bin/python
"$baseline_python" -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
"$baseline_python" -m pip install -r results/A/environment/requirements-blackwell.txt
```

## 运行深度模型

从[正式配置](../records/experiment_manifest.csv)定位目标划分和模型。示例为在独立输出目录训练 California 的 MLP。正式运行使用种子 0–14，先用一颗种子时将 `--seeds` 改为 1。

```bash
evaluation=$(mktemp -d paper/exp/course/A/california-check.XXXXXX)
mkdir "$evaluation/0-evaluation"
cp paper/exp/course/A/mlp/california/0-evaluation/0.toml "$evaluation/0-evaluation/"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD" "$baseline_python" -B \
  results/A/scripts/official_worker.py evaluate "$evaluation/0-evaluation" --seeds 15
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD" "$baseline_python" -B \
  results/A/scripts/official_worker.py ensemble "$evaluation/0-evaluation" --seeds 15
```

集成按 0–4、5–9、10–14 分三组。训练入口加载本次运行生成的检查点。

## 运行 GBDT

树模型来源为 [TabR 17baa908](https://github.com/yandex-research/tabular-dl-tabr/tree/17baa908) 和 [TabReD b5ef15b3](https://github.com/yandex-research/tabred/tree/b5ef15b3)，分别放在 `paper/local/a-gbdt-tabr` 和 `paper/local/a-gbdt-tabred`。源码版本和原配置校验值见 [GBDT 清单](../records/gbdt_manifest.csv)。使用独立 Python 3.10 环境，安装 CPU 版 Torch 以及[共用依赖](requirements-blackwell.txt)，再按参考仓库安装 [TabR 依赖](requirements-gbdt-tabr.txt) 或 [TabReD 依赖](requirements-gbdt-tabred.txt)。以下为 TabR 的 XGBoost 单种子最小检查，输出另存。

```bash
paper/local/a-gbdt-tabr-env/bin/python -B results/A/scripts/gbdt_worker_a.py \
  xgboost tabr paper/exp/course/A/xgboost/california/0-evaluation --seeds 1 --smoke
```

混合设备正式实验使用 [单种子 worker](../scripts/gbdt_hybrid_worker_a.py)和[设备适配](../scripts/gbdt_execution_a.py)。`--plan` 是含 `tasks` 的 JSON 文件，每项含 `id`、`row`、`seed`。其中 `row` 使用 manifest 原行，`id` 写作 `模型/划分/种子`，并向 worker 传入对应的 `--task` 与 `--device cpu|gpu`。GPU LightGBM 使用支持 CUDA 的构建。`--smoke` 输出到 `paper/local/a-hybrid/smoke`。复现设备见[逐种子表](../records/acceptance/gbdt_runs.csv)。

复算冻结验收需要 Python 3.12+、Poppler、本地原始归档、论文和固定 Git 快照。见[完整验收命令](../records/acceptance/README.md#4-核验方法与复查)。绘图使用 Matplotlib，运行 `python3 -B results/A/scripts/plot_main43_a.py`。
