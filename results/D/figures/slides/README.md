# 拓展一 · TabM 子模型的训练后加权

徐文熙（D）用同一批检查点检验训练后学习权重的效果。每个种子的一次训练只对应一组配对。三页分别展示方法、对照设计与跨种子的结果。

| 页 | 图表 | 证据和读法 | 导出 |
|---|---|---|---|
| 1 | [子模型权重分布](figures/D/weights.tex) | 对每个种子的 32 个权重降序排列，再按名次对 15 个种子取均值。排名第一的成员可以随种子变化。有效成员数先逐次计算再求平均。 | [PDF](weights.pdf) · [PNG](weights.png) |
| 2 | [同一检查点的配对实验](figures/D/pairing.tex) | 早停与学习权重分别使用验证集的两半。等权和加权共用测试集上的子模型预测。以 california 的 RMSE 展示差值。 | [PDF](pairing.pdf) · [PNG](pairing.png) |
| 3 | [逐种子配对与稳定性](figures/D/robustness.tex) | 蓝圆表示改善，橙方块表示下降，短横线表示持平。右图将 sberbank-housing 的 15 个种子分段，前 5 个和后 10 个的平均效果方向相反。 | [PDF](robustness.pdf) · [PNG](robustness.png) |

## 数据与判据

- [权重](../../common9_15seeds/weights.csv)与[同种子配对](../../common9_15seeds/pairs.csv)按数据集和种子一一对应。对误差指标取等权减加权，对越大越好的分类指标取加权减等权。
- [分任务判定](../../common9_15seeds/comparison.csv)用论文附录 D.3 的主指标标准。89 组改善仅描述方向。9 个任务均未达到组内的明显差异判据。
- [相对 MLP 的汇总](../../common9_15seeds/overall.csv)按小组约定在回归任务用 R²。A 的原始 TabM 用完整验证集早停。D 的两条路径预留校准样本，只有这两条路径之间的比较可单独考察权重学习的效果。

## 复现

从本目录执行以下命令。脚本只读已有统计表，无需训练或下载数据集。

```bash
python3 ../../scripts/slide_metrics.py > results.tex
tectonic standalone.tex
```

也可用 XeLaTeX 编译 [standalone.tex](standalone.tex)。单页 PDF 和 PNG 由独立预览稿逐页导出，预览稿只包含 D 的三页。小组版沿用拓展二的颜色和 Epage 环境，另有统一的页眉和页脚。

[frames.tex](frames.tex) 对应小组 slide.tex 内成员 D 的三页，[results.tex](results.tex) 只包含共享结果文件中 D 的数字与图表数据。同步时仅更新相应段落，并保留 [figures/D](figures/D) 的相对路径。
