# AGENTS.md：协作规范

本文件写给组内五位成员，也写给大家使用的 coding agent（Codex、Claude Code、Cursor 等）。
**开始任何工作前请先读完本文件。** 项目背景与分工见 [README.md](README.md)。

## 1. 身份与分支

每位成员有一个固定编号 A–E，并在同名分支上工作：

| 编号 | 分支 | 负责内容 | 结果文件夹 |
| :-: | :-: | :-- | :-- |
| A | `A` | Baseline 复现 | `results/A/` |
| B | `B` | 参数实验：规模与容量 | `results/B/` |
| C | `C` | 参数实验：初始化与多样性 | `results/C/` |
| D | `D` | 拓展一 | `results/D/` |
| E | `E` | 拓展二 | `results/E/` |

规则：

- **只在自己的分支上提交。** 动手前先运行 `git branch --show-current`，确认当前分支等于自己的编号。
- **不要直接向 `main` 提交或推送。** `main` 只放公共内容：本文件、README、公共脚本和数据转换工具。
- 公共内容的修改由组长合入 `main`，然后各人执行 `git merge main` 同步到自己的分支。
- 不要改动、删除或强推（`push --force`）别人的分支。

> **给 agent 的说明：** 如果当前分支不是 A–E 之一，或与用户声明的编号不一致，先停下来问用户，不要自行切换分支或创建新分支。不要修改 `results/` 下其他编号的文件夹。

## 2. 目录约定

```
ML-tabm/
├── AGENTS.md / README.md      # 公共文档（只在 main 上修改）
├── tabm.py                    # 官方 tabm 包（尽量不改）
├── paper/                     # 官方复现代码，所有 paper 命令都在 paper/ 目录下运行
│   ├── bin/                   # model.py / tune.py / evaluate.py / ensemble.py / go.py
│   ├── data/                  # 数据集（不入库，见第 5 节）
│   └── exp/
│       ├── <官方模型>/...      # 官方结果，只读，不要修改或覆盖
│       └── course/<X>/...     # 本组实验的原始输出，X 为自己的编号
└── results/<X>/               # 本组实验的整理结果，X 为自己的编号
    ├── LOG.md                 # 实验日志（必须维护）
    ├── *.csv / *.md           # 汇总表格
    ├── figures/               # 报告和 PPT 用的图
    └── scripts/               # 汇总、画图等个人脚本
```

### 原始输出：`paper/exp/course/<X>/`

- 训练、调参、评估的配置和输出一律放在 `paper/exp/course/<X>/<实验名>/<数据集>/` 下，例如 `paper/exp/course/B/k-sweep/k=8/california/0-evaluation/`。
- 官方的 `.gitignore` 会自动忽略这里的大文件，只保留 `*.toml`、`report.json` 和 `DONE`。这些小文件**需要提交**，它们是结果可复查的依据。
- **严禁修改 `paper/exp/` 下的官方目录**（如 `paper/exp/tabm/`）。如需在官方配置基础上改动，请先复制到自己的 `course/<X>/` 下再改。

### 整理结果：`results/<X>/`

- 报告和 PPT 里用到的每个数字、每张图，都必须能在 `results/<X>/` 中找到来源。
- 汇总表优先用 `.csv` 或 Markdown；`results/` 下的 `.csv` 已在 `.gitignore` 中放行。
- 图片同时保存 `.pdf`（给 LaTeX 用）和 `.png`（给 PPT 和预览用），文件名写清内容，如 `k_sweep_rmse.pdf`。
- 单个文件不要超过 10 MB，不要提交模型权重、`.npy` 或数据集。

## 3. 实验日志：`results/<X>/LOG.md`

每完成一组实验（包括失败的），在 `LOG.md` **末尾追加**一条记录，格式如下：

```markdown
## 2026-12-22 k 扫描：california / adult

- 目的：验证 k 对 TabM 性能的影响
- 代码版本：<commit hash>（分支 B）
- 命令：`python bin/evaluate.py exp/course/B/k-sweep/k=8/california/0-evaluation`
- 配置：exp/course/B/k-sweep/...（相对 paper/ 的路径）
- 数据集 / 种子：california, adult / 种子 0–4
- 硬件与耗时：1× RTX 4090，约 1.5 h
- 结果：见 `k_sweep.csv`；k=32 时 RMSE <均值>±<标准差>
- 结论 / 问题：<一两句话；遇到的问题，如显存不足、某数据集未跑完>
```

要求：

- 数字必须来自实际运行，不允许估计或编造。没跑完的写"未完成"，跑失败的写明失败原因。
- 与原论文对比时，注明原论文数字的出处（表号、图号或 `paper/exp` 中的文件路径）。

## 4. 提交与 git log

把 git log 当作第二份实验记录。每跑完一个阶段就提交一次，不要攒到最后。

**提交信息格式：**

```
[<编号>] <类型>: <一句话说明>

<可选正文：做了什么、命令、关键结果>
```

- `<编号>`：A–E；修改 main 上的公共内容时用 `[main]`。
- `<类型>`：
  - `exp`：新增或完成实验，即配置和结果；
  - `code`：修改代码；
  - `result`：汇总表和图；
  - `doc`：LOG 或文档；
  - `fix`：修正错误。

示例：

```
[B] exp: k ∈ {1,2,4,8,16,32,64} on california, 5 seeds

命令: python bin/evaluate.py exp/course/B/k-sweep/k=*/california/0-evaluation
结果: k=32 RMSE <均值>±<标准差>；详见 results/B/LOG.md
```

**提交前检查：**

1. `git status`：确认只改动了自己的 `results/<X>/`、`paper/exp/course/<X>/`，以及确实需要改的代码。
2. `git diff --stat`：确认没有大文件。
3. `results/<X>/LOG.md` 已追加对应记录。

**推送：** `git push origin <X>`。每天结束前至少推送一次，方便组长汇总。

## 5. 环境与数据

- 环境：在 `paper/` 下使用 `pixi run -e cuda ...`，或使用 `paper/environment.yaml` 建 conda 环境，官方环境用的是 PyTorch 2.0.1。详见 [paper/README.md](paper/README.md)。
  - 如果自己用 pip 装环境，必须装 **`torch<2.6`**。PyTorch 2.6 起 `torch.load` 默认 `weights_only=True`，官方代码训练结束加载检查点时会报 `UnpicklingError`。
- 数据：数据集不入库。下载后放到 `paper/data/`，即每个数据集一个子目录，结构与官方 `data.tar` 解压后一致：

  ```bash
  cd paper && mkdir -p local data
  wget https://huggingface.co/datasets/rototoHF/tabm-data/resolve/main/data.tar -O local/tabm-data.tar
  tar -xf local/tabm-data.tar -C data
  ```

  如果本机已有解压好的数据，也可以直接建软链接：`ln -s <数据目录> paper/data`。

- TabReD：共 8 个数据集，来自 Kaggle。有两种获取方式：
  1. **推荐：向组长要转换好的数据**，直接放到 `paper/data/<数据集名>/`。这些数据来自 Kaggle 竞赛，只在组内私下传，不要上传到公开位置。
  2. **自己下载并转换**：
     - 先注册 Kaggle 账号，把 API token 放到 `~/.kaggle/`。
     - 在 Kaggle 上接受相应竞赛的规则（closed 的竞赛在 Rules 页面或 Late Submission 入口接受）：

       | 数据集 | 需要接受规则的竞赛 |
       | :-- | :-- |
       | `homesite-insurance` | homesite-quote-conversion |
       | `ecom-offers` | acquire-valued-shoppers-challenge |
       | `homecredit-default` | home-credit-credit-risk-model-stability |
       | `sberbank-housing` | sberbank-russian-housing-market |

       其余 4 个数据集不需要。
     - 然后在 `paper/` 下运行：

       ```bash
       uvx --from tabred --with six tabred download sberbank-housing ecom-offers --output-path local/tabred   # 不写数据集名则下载全部
       python tools/convert_tabred.py local/tabred data
       ```

  - 官方的 `tools/prepare_tabred.py` 只适用于旧版下载格式，新版请用 `tools/convert_tabred.py`。
  - 这个转换脚本已核对过：
    - 7 个数据集的样本数、特征数与论文表 5 一致；
    - 在 `sberbank-housing`、`ecom-offers` 上训练 2 轮，结果已与官方 TabM 一致；
    - `weather` 的训练集是 340,596 条，而论文为 106,764 条，脚本会给出警告。该数据集不在我们的计划内。
- 随机种子、数据划分沿用官方设置；如需改动，在 LOG 中写明。

## 6. 代码修改原则

- 优先**新增文件**，如 `paper/bin/course_<x>_*.py` 或 `results/<X>/scripts/`，少改公共文件。
- 必须修改 `paper/bin/model.py`、`tabm.py` 等公共文件时：
  - 改动要尽量小；
  - 用开关参数控制新行为，默认行为必须与原实现一致；
  - 在提交信息中说明改了哪里、为什么改。
- 拓展类实验（D、E）的新方法要保留原 TabM 作为对照组，在同样的数据集和种子下比较。

## 7. 最终汇总

截止前，各成员确认自己分支上的 `results/<X>/` 已完整、`LOG.md` 已更新并已推送。组长再按 A→E 的顺序把各分支合入 `main`。由于每人只写自己的文件夹，合并时一般不会冲突。若公共代码出现冲突，由组长与相关成员一起解决。
