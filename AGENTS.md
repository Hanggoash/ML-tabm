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
- 本文中的**组长**指仓库所有者（GitHub 账号 `Hanggoash`），负责合入 `main`、分发数据和最终汇总。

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
- 命令：`python bin/evaluate.py exp/course/B/k-sweep/k=8/california/0-evaluation --function bin.model.main --n_seeds 5`
- 配置：exp/course/B/k-sweep/...（相对 paper/ 的路径）
- 数据集 / 种子：california, adult / 种子 0–4
- 硬件与耗时：1× RTX 4090，约 1.5 h
- 结果：见 `k_sweep.csv`；k=32 时 RMSE <均值>±<标准差>
- 结论 / 问题：<一两句话；遇到的问题，如显存不足、某数据集未跑完>
```

要求：

- 数字必须来自实际运行，不允许估计或编造。没跑完的写"未完成"，跑失败的写明失败原因。
- 与原论文对比时，注明原论文数字的出处（表号、图号或 `paper/exp` 中的文件路径）。

### 同步填写报告附录 C“复现日志”

附录 C 要随报告交给老师，用来证明过程真实、区分个人工作量。`LOG.md` 是仓库里的详细记录，附录 C 是它的精简版，**两处都要写**。

**什么时候写：** 每次出现下面任一情况，当天就在 Overleaf 报告项目的 `sec/X_appendix.tex` 中“复现日志”表格里加一行：

- 修改了代码功能（新增选项、修复错误、新增脚本等）；
- 得到了实验结果（包括失败和未完成的）。

同一天围绕同一件事的多次改动或多组运行，合并成一行。

**怎么写：** 每行 7 列，`&` 分隔，`\\` 结尾，按日期先后排列：

```latex
2026-12-22 & \MemberBName & <做了什么> & <用时> & <遇到的问题> & <解决方法> & <文件或 commit> \\
```

- **日期**写实际工作的日期，不要事后统一补成同一天；**用时**写本人投入的时间，训练机时另外注明，如“2 h（训练 1.5 h）”。
- **产出**写 commit 短哈希或文件路径，要能在自己的分支上查到。
- 没有遇到问题就写“无”，不要编造。
- 表格里的 `_`、`%`、`&`、`#` 要写成 `\_`、`\%`、`\&`、`\#`。
- 只加自己的行，不改别人的。

**推荐本人手写**，用自己的话写，答辩时老师可能按日志提问。

> **给 agent 的说明：** 完成代码功能修改或得到实验结果后，在回复末尾提醒用户填写附录 C，并列出可核对的事实（日期、改了什么、训练耗时、报错与解决办法、commit 哈希）供其参考。默认不要代写，也不要自行修改或推送 Overleaf 项目；用户明确要求时才代为起草，且不得编造用时、问题或结果。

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

命令: 对每个 k 运行 python bin/evaluate.py exp/course/B/k-sweep/k=<k>/california/0-evaluation --function bin.model.main --n_seeds 5
结果: k=32 RMSE <均值>±<标准差>；详见 results/B/LOG.md
```

**提交前检查：**

1. `git status`：确认只改动了自己的 `results/<X>/`、`paper/exp/course/<X>/`，以及确实需要改的代码。
2. `git diff --stat`：确认没有大文件。
3. `results/<X>/LOG.md` 已追加对应记录。

**提交后：** 如果这次提交修改了代码功能或得到了实验结果，当天在 Overleaf 报告的附录 C“复现日志”中加一行（见第 3 节），产出一列填这次提交的哈希。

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
    - 7 个数据集的样本数、特征数与论文表 5 完全一致；
    - 在 `sberbank-housing`、`ecom-offers` 上训练 2 轮，结果已与官方 TabM 一致；
    - `weather` 的训练集是 340,596 条，论文表 5 写的是 106,764 条，应为论文笔误：官方 `report.json` 的 `epoch_size` 是 333，正好等于 340,596 / 1024 向上取整。数据可以正常使用。
- 随机种子、数据划分沿用官方设置；如需改动，在 LOG 中写明。

## 6. 代码修改原则

- 优先**新增文件**，如 `paper/bin/course_<x>_*.py` 或 `results/<X>/scripts/`，少改公共文件。
- 必须修改 `paper/bin/model.py`、`tabm.py` 等公共文件时：
  - 改动要尽量小；
  - 用开关参数控制新行为，默认行为必须与原实现一致；
  - 在提交信息中说明改了哪里、为什么改。
- 拓展类实验（D、E）的新方法要保留原 TabM 作为对照组，在同样的数据集和种子下比较。默认使用第 7.1 节的 9 个公共数据集。

## 7. 统一口径与最终汇总

本节对所有人生效。各分支第 8 节若与本节冲突，以本节为准。

### 7.1 数据集范围

| 名称 | 内容 | 使用者 |
| :-- | :-- | :-- |
| `common9` | `churn`、`california`、`house`、`adult`、`diamond`、`otto`、`higgs-small`、`sberbank-housing`、`ecom-offers` | B、C；D、E 默认也用 |
| `main43` | 全部 46 个去掉 `microsoft`、`covtype2`、`weather` | A |

- 数据集名称一律用上表和 `paper/data/` 中的写法。`classif-num-medium-3-wine` 这类目录是数据集 `wine` 的一个划分，不是单独的数据集。
- 报告里写任何平均值时，都要写明用了几个数据集、几个种子。
- 与论文对比时，参照值要取**同样的数据集和种子**。官方结果按下文公式算出的 TabM 相对 MLP 的提升为：

  | 范围 | 种子 0–14 | 种子 0–4 |
  | :-- | :-: | :-: |
  | 全部 46 个（论文图 2） | +2.15% | — |
  | `main43` | +2.13% | — |
  | `common9` | +2.03% | +1.63% |

- 从上表可见，只换种子数就相差 0.4 个百分点。只用 5 个种子时，这个量级的差距**不能当作结论**；关键对比要补到 15 个种子。

### 7.2 指标和统计方法

- **主指标：** 回归用 RMSE；分类用准确率；TabReD 的分类数据集用 ROC-AUC。`report.json` 中的 `score` 已统一为越大越好，回归的 `score` 是 −RMSE。
- **均值 ± 标准差：** 把一个数据集的所有划分和种子混在一起计算，标准差用样本标准差（ddof = 1）。这与论文表 18–20 一致。不要先在每个划分内算标准差。
- **相对 MLP 的提升：** 每个数据集先对所有划分和种子取平均，再算 (A / MLP − 1) × 100%，最后在数据集之间取平均。
  - 分类用主指标；**回归用 R²，不用 RMSE**。
  - 论文没有写出公式。这个算法对官方结果算出的 6 个模型的数字与论文图 2 全部一致；如果回归改用 RMSE，TabM 会得到 4.4%–5.7%。
- **"A 优于 B"：** 按论文附录 D.3，主指标上 A 的均值减去 A 的标准差仍好于 B 的均值，才能说 A 更好。否则写"没有明显差异"。
- **排名：** 按附录 D.3 的分档规则。
  - 平均排名取决于有哪些模型参与，**不能直接和论文图 3 的数字比较**。要比较，就用同一组模型、同一批数据集，从论文表 18–20 重算一遍。
  - 用表 18–20 的数字重算图 3，模型的先后次序一致，但数值比论文低 0.1–0.3，原因未知。
- **TabM†mini 缺少 Mercedes：** 该数据集没有数值特征，官方没有对应配置。用 TabM_mini 的结果代替，论文图 2 的数字也与这种做法一致。

### 7.3 公共汇总脚本

以上算法都在 `paper/tools/course_metrics.py` 中实现，**不要自己重写**。脚本只依赖 Python 标准库，在 `paper/` 下运行：

```bash
python tools/course_metrics.py check      # 用官方结果自检，应显示"自检通过"

python tools/course_metrics.py compare --datasets common9 --seeds 5 --baseline mlp \
    mlp=exp/course/A/mlp tabm=exp/course/A/tabm \
    tabm-k8=exp/course/B/k-sweep/n=3,d=512/k=8 \
    --out-dir ../results/B/k8
```

- 模型写成 `名称=目录`。默认读取 `0-evaluation`；要读取其他评估目录就加 `@`，例如 `...@0-best-head-evaluation`（TabM[B]）、`...@0-ensemble-5`（5 模型集成）。
- 输出 `runs.csv`（每次运行）、`summary.csv`（每个数据集）、`overall.csv`（每个模型），所有人的列名相同，方便合并。需要 `k`、`sigma` 等额外的列时，在自己的表里追加，不要改已有列名。
- 有种子缺失或训练失败时，脚本会停止并列出问题。优先补跑；确实补不了才加 `--allow-missing`，并在 LOG 和报告里写明缺了什么。**不允许悄悄去掉某个种子或数据集。**

### 7.4 实验公平性

- **对照组：** B–E 与 A 在 4090 上跑出的 MLP、TabM 比较，并使用相同的种子。只跑 5 个种子时，对照组也只取种子 0–4。官方 `report.json` 只用来检查复现是否正确。
- **超参数来源：** 同一组对比中的模型，超参数来源要相同，并在报告中写明。官方的 `tabm-mini`、`tabm-packed`、`tabm-sharetrainingbatches` 都各自单独调过参，不能直接与"沿用 TabM 配置"的变体放在一起做消融，需要用同一份配置重跑。
- **只用验证集做选择：** 学习率、k、σ、模型结构等都按验证集指标挑选，测试集只用于最后报告。
- **不要顺手改其他设置：** `amp`、`patience`、`batch_size`、`gradient_clipping_norm`、`num_policy` 等保持官方值；实验方案明确要求改动的除外，并在 LOG 中写明。

### 7.5 运行与计时

- **种子数：** `bin/evaluate.py` 默认跑 15 个种子，只跑 5 个时要加 `--n_seeds 5`。评估手写的配置时必须加 `--function bin.model.main`。
- **每个进程只用一张卡：** 设 `CUDA_VISIBLE_DEVICES=0` 或 `1`，不要设成 `0,1`，否则官方代码会启用多卡并行。
- **计时要独占显卡：** 同一张卡同时跑多个进程时，`report.json` 里的 `time` 会偏大，只能用于看指标。报告里的训练时间必须另外单独跑：
  - 每张卡只跑一个进程，同一组对比在同一台机器上完成；
  - 结果放在单独的 `timing` 实验目录，并在 LOG 中写明"独占"。
- 官方记录的时间来自 A100，不能和我们的 4090 时间直接比较。

### 7.6 记号、图表和数字

- **模型记号与颜色：** 统一用下表。画图脚本可以直接导入 `course_metrics.py` 中的 `MODEL_STYLE`。

  | 目录名 | 报告写法 | 颜色 | 标记 |
  | :-- | :-- | :-: | :-: |
  | `mlp` | MLP | `#666666` | ● |
  | `mlp-piecewiselinear` | MLP† | `#00b894` | ▲ |
  | `tabm` | TabM | `#257de0` | ● |
  | `tabm-mini` | TabM_mini | `#ee7fac` | ▼ |
  | `tabm-mini-piecewiselinear` | TabM†mini | `#f47230` | ■ |
  | `tabm-packed` | TabM_packed | `#f2a600` | ◆ |
  | `mlp-ensemble` | MLP×k | `#008a17` | ✚ |
  | `xgboost` / `lightgbm` / `catboost` | XGBoost / LightGBM / CatBoost | `#6a4ce2` | ● / ■ / ▲ |

  † 表示分段线性嵌入，♠ 表示子模型共享训练批次。图中除了颜色，还要用标记或文字标出模型。
- **小数位数：** RMSE、准确率、ROC-AUC 保留 4 位小数；相对提升保留 2 位，写成 `+2.15%`；平均排名保留 1 位。
- **% 和百分点不能混用：** 按 7.2 公式算出的是相对提升，写"%"；两个准确率直接相减，写"个百分点"。
- 报告和 PPT 中的实验数字都通过 `results.tex` 中的宏引用。

### 最终汇总

截止前，各成员确认自己分支上的 `results/<X>/` 已完整、`LOG.md` 已更新并已推送，报告附录 C 中自己的复现日志已填完整。组长再按 A→E 的顺序把各分支合入 `main`。由于每人只写自己的文件夹，合并时一般不会冲突。若公共代码出现冲突，由组长与相关成员一起解决。

## 8. 本分支任务：B（第二部分：规模与容量）

> 本节只存在于分支 `B`。最终合入 `main` 时，各分支的第 8 节会在 AGENTS.md 末尾发生冲突，保留全部内容即可。

**研究问题：** TabM 的性能如何随集成规模 $k$ 和网络容量（宽度 $d$、深度 $n$）变化？共享权重的集成与不共享权重的集成相比如何？

**公共设置（与 C 一致）：**
- 数据集（9 个）：`churn`、`california`、`house`、`adult`、`diamond`、`otto`、`higgs-small`、`sberbank-housing`、`ecom-offers`。
- 基础配置：`paper/exp/tabm/<数据集>/0-evaluation/0.toml`，即官方调好的 TabM 超参数。每次只改要研究的参数。
- 数据：其中 `sberbank-housing`、`ecom-offers` 来自 TabReD。按第 5 节获取：推荐直接向组长要转换好的数据，也可以自己下载后用 `tools/convert_tabred.py` 转换。其余 7 个数据集在官方 `data.tar` 里。
- 种子：默认 5 个（0–4）。
- 对照组：A 跑的 MLP 和标准 TabM（$k=32$），只取种子 0–4，与本组实验一致（见 7.4 节）。
- 只有 5 个种子时，`common9` 上约 0.4 个百分点的平均差距可能只是随机波动（见 7.1 节）。画曲线时要标出误差，关键的 $k$ 值补到 15 个种子。

### 实验清单

| 编号 | 实验 | 论文出处 | 做法 |
| :-: | :-- | :-- | :-- |
| ① | $k$ × 宽度 / 深度扫描 | 图 7、5.3 节、附录 D.7 | 见下文 |
| ② | 最好的单个子模型 TabM[B]、贪心子集 TabM[G] | 图 6、5.2 节 | 不用另跑，见下文 |
| ③ | 共享权重 vs 不共享：MLP×k、TabM_packed | 图 2、3.3 节 | 见下文 |
| ④ | 计算开销随 $k$ 的变化 | 4.3 节、表 3 | 从 ① 的输出中统计 |

**① $k$ × 宽度 / 深度扫描**
- 网格：
  - $k \in \{1, 2, 4, 8, 16, 32, 64, 128\}$；
  - 主线固定 $n=3$，取 $d \in \{64, 128, 256, 512\}$；
  - 另固定 $d=512$，取 $n \in \{1, 2\}$。
- 算力不够时用精简版：$d \in \{128, 512\}$。
- 按论文设置：`dropout = 0.1`；每个 $(k, n, d)$ 单独选学习率。
- 选学习率的方法：在候选 `lr ∈ {1e-4, 3e-4, 1e-3, 3e-3}` 中，用种子 0 的验证集指标选出最佳值，再用该学习率跑 5 个种子。选择过程也要记入 LOG。
- 要改的配置项：`[model] k`、`[model.backbone] n_blocks / d_block / dropout`、`[optimizer] lr`。
- 建议写一个脚本批量生成配置，放在 `results/B/scripts/`。生成的配置放在 `paper/exp/course/B/k-sweep/n=<n>,d=<d>/k=<k>/<数据集>/0-evaluation/`。

**② TabM[B] 和 TabM[G]**
- 当输出目录名以 `-evaluation` 结尾时，官方 `bin/model.py` 会自动生成同级的 `*-best-head-evaluation/` 和 `*-greedy-heads-evaluation/` 目录（`head_selection` 默认开启）。
- 所以 ① 的每次运行都自带这两项结果，只需汇总。
- 要回答的问题：增大 $k$ 时，集成整体在变好，单个子模型是否在变差？

**③ 共享权重 vs 不共享**
- MLP×k：
  - 用官方 MLP 配置（`paper/exp/mlp/<数据集>/0-evaluation/0.toml`）跑 32 个种子；
  - 对任意 $k$ 个种子的预测取平均，自己写脚本实现，可参考 `bin/ensemble.py`；
  - 预测文件不入库，所以要在自己的机器上跑，不能用 A 的结果；
  - 分组互不重叠：32 个种子在 $k=8$ 时有 4 组，$k=32$ 时只有 1 组。只有 1 组时没有标准差，不能判定胜负，报告中要写明。
- TabM_packed：用官方配置（`paper/exp/tabm-packed/...`），取 $k \in \{4, 8, 16, 32\}$。
- 和同样 $k$ 下的 TabM 画在同一张图里。官方的 MLP、TabM_packed、TabM 各自单独调过参，① 中的 TabM 则用固定的 $n$、$d$ 和 dropout。报告里要写明每条曲线的超参数来源；与 TabM_packed 对比时，TabM 也用官方调好的配置、只改 $k$。

**④ 计算开销**
- 参数量从 `report.json` 的 `n_parameters` 读取。
- 训练时间要另外跑：每个 $k$ 在同一张卡上单独占卡运行，再读 `time`。并行跑出来的时间偏大，不能用（见 7.5 节）。
- 显存需要自己记录，例如在脚本里调用 `torch.cuda.max_memory_allocated()`。
- 只在同一型号显卡上的结果之间比较时间。

### 交付物（`results/B/`）

- `k_sweep.csv`：由公共脚本 `course_metrics.py` 的 `summary.csv` 合并而成，再追加 `n`、`d`、`k`、`lr`、`variant`（整体 / TabM[B] / TabM[G]）几列。TabM[B]、TabM[G] 用 `@0-best-head-evaluation`、`@0-greedy-heads-evaluation` 读取。
- `timing.csv`：独占显卡测得的训练时间、显存和参数量。
- `figures/`：
  - 类似原文图 7 的曲线：相对 MLP 的提升随 $k$ 的变化；
  - 集成整体 vs 最佳单个子模型随 $k$ 的变化；
  - TabM、MLP×k、TabM_packed 的对比；
  - 开销曲线。
- `LOG.md`：按第 3 节格式记录。
- 报告写在 Overleaf 的 `sec/5a_k.tex`，PPT 写在"参数实验"一节中 B 的页面。
- 报告用的数字宏是 `\resBBestK`，放在 `results.tex`。
