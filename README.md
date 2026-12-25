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
| B | [`B`](https://github.com/Hanggoash/ML-tabm/tree/B) | **参数实验：规模与容量** | 研究集成规模 $k$ 与网络宽度、深度对性能的影响，分析子模型质量，对比共享权重的 TabM 与独立集成（MLP×k、TabM<sub>packed</sub>），以及计算开销。 |
| C | [`C`](https://github.com/Hanggoash/ML-tabm/tree/C) | **参数实验：初始化与多样性** | 适配器消融（TabM<sub>naive</sub>、TabM<sub>bad</sub>、TabM<sub>mini</sub>、TabM），研究初始化分布与扰动幅度，拆分子模型多样性的来源（初始化、训练批次、dropout），分析训练动态与死神经元，以及学习率、批大小与 $k$ 的关系。 |
| D | [`D`](https://github.com/Hanggoash/ML-tabm/tree/D) | **拓展一：TabM 子模型的训练后加权** | TabM 默认对各子模型的预测取算术平均。本部分在训练结束后固定模型参数，利用独立校准集学习各子模型的权重（非负且总和为 1），比较加权平均与等权平均在分类和回归任务中的表现，分析哪些情况下加权能带来稳定收益。 |
| E | [`E`](https://github.com/Hanggoash/ML-tabm/tree/E) | **拓展二：训练损失中 $D$ 的作用** | TabM 训练时优化各子模型损失的平均值 $L_{\mathrm{ind}}$，推理时使用的却是平均预测，对应的损失为 $L_{\mathrm{col}}$。两者满足 $L_{\mathrm{ind}} = L_{\mathrm{col}} + D$，其中 $D$ 反映子模型之间的差异。本部分研究 $D$ 在 TabM 中的作用：分析 $L_{\mathrm{col}}$ 与 $D$ 的梯度关系，检验去掉 $D$ 或改变其系数的影响，并用 $D$ 挑选需要标注的样本，减少回归任务所需的标签。 |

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
