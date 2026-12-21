# TabM 论文复现与拓展：机器学习课程大作业（第 12 组）

本仓库是北京交通大学机器学习课程大作业的代码仓库。
我们选择 ICLR 2025 论文 **TabM**，对它进行复现、参数分析和拓展研究。

- **论文：** *TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling*，中文译名为《TabM：基于参数高效集成的表格深度学习》。
  - 作者：Yury Gorishniy、Akim Kotelnikov、Artem Babenko。
  - 会议：ICLR 2025。
  - 论文链接：[arXiv:2410.24210](https://arxiv.org/abs/2410.24210)。
- **官方代码：** [yandex-research/tabm](https://github.com/yandex-research/tabm)。本仓库是它的 fork。官方 README 保存在 [README.upstream.md](README.upstream.md)，复现代码的说明见 [paper/README.md](paper/README.md)。

## 论文简介

TabM 用一个模型高效模拟 $k$ 个 MLP 组成的集成（默认 $k=32$）：

- 子模型共享绝大部分权重，只各自保留少量逐元素缩放的适配器（BatchEnsemble 风格），所有子模型并行训练；
- 预测时对 $k$ 个输出取平均。

原论文在 46 个公开表格数据集上评估，TabM 在深度学习方法中整体表现最好，平均排名优于 GBDT。

## 分工

本组采用 1 + 2 + 2 的分工：

| 编号 | 分支 | 任务 | 内容 |
| :-: | :-: | :-- | :-- |
| A | [`A`](https://github.com/Hanggoash/ML-tabm/tree/A) | **Baseline 复现** | 在计算预算内尽可能多地复现原论文的模型和基线（MLP、TabM 系列、GBDT 等），并与论文报告的结果对比。 |
| B | [`B`](https://github.com/Hanggoash/ML-tabm/tree/B) | **参数实验：集成规模 $k$** | 研究集成规模 $k$ 对性能、训练开销等的影响。 |
| C | [`C`](https://github.com/Hanggoash/ML-tabm/tree/C) | **参数实验：初始化方式** | 研究适配器初始化方式的影响，如 TabM 与 TabM<sub>naive</sub> 等。 |
| D | [`D`](https://github.com/Hanggoash/ML-tabm/tree/D) | **拓展一** | 原论文未涉及的拓展研究（方向待定）。 |
| E | [`E`](https://github.com/Hanggoash/ML-tabm/tree/E) | **拓展二** | 原论文未涉及的拓展研究（方向待定）。 |

各成员在自己编号的分支上工作，结果整理在 `results/<编号>/`。分支、目录、日志与提交的具体规范见 **[AGENTS.md](AGENTS.md)**。

## 仓库结构

```
ML-tabm/
├── AGENTS.md          # 协作规范（必读）
├── README.md          # 本文件
├── README.upstream.md # 官方 README（tabm 包的用法与 API）
├── tabm.py            # 官方 tabm 包
├── paper/             # 官方复现代码与官方实验结果（paper/exp）
│   └── exp/course/    # 本组实验的原始输出，按编号分目录
└── results/           # 本组实验的整理结果
    ├── A/ … E/        # 每人一个文件夹，内含 LOG.md、汇总表与 figures/
```

## 快速开始

```bash
git clone https://github.com/Hanggoash/ML-tabm.git
cd ML-tabm
git switch <你的编号>        # A / B / C / D / E

cd paper
# 准备数据：见 AGENTS.md 第 5 节
pixi run -e cuda python bin/model.py exp/debug/0.toml --force   # 检查环境
```

## 许可与引用

本仓库基于官方代码修改，沿用原仓库的 [LICENSE](LICENSE)。如引用原论文：

```bibtex
@inproceedings{gorishniy2025tabm,
  title     = {{TabM}: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling},
  author    = {Yury Gorishniy and Akim Kotelnikov and Artem Babenko},
  booktitle = {ICLR},
  year      = {2025}
}
```
