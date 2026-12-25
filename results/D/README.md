# D · TabM 子模型的训练后加权

**同一个训练好的 TabM，换一组聚合权重会更准吗？** 在 7 个公开任务、每个 15 个种子的实验中，加权在 68 组改善、3 组持平、34 组下降。按组内判据，7 个任务都没有明显差异。两个 TabReD 任务已完成[输入核验](common9_inputs.csv)，另有 30 组待训练。

[15 个种子的结果表](public7_15seeds/README.md) · [实验日志](LOG.md) · [逐种子结果](public7_15seeds/pairs.csv) · [全部权重](public7_15seeds/weights.csv) · [报告用 PDF](figures/public7_15seeds.pdf)

![同一检查点的逐种子差值](figures/public7_15seeds.png)

每个点表示一个种子，菱形表示均值。零点右侧表示加权后改善。各行刻度不同，准确率差使用百分点，RMSE 差使用目标变量原单位。

## 实验设计和分工

D 将官方验证集按固定种子拆成早停集和校准集。恢复同一最佳检查点后，在校准集上学习 32 个非负、和为 1 的权重。分类优化混合概率的负对数似然，回归优化标准化后的均方误差，两者均惩罚权重过度偏离等权。测试集只用于最终报告。

| D 的工作 | 可复查材料 |
| :-- | :-- |
| 设计同一检查点的等权和加权对照 | [训练入口](../../paper/bin/model.py)中的 `course_d_weighting` 开关、[校准方法](../../paper/bin/course_d_weights.py) |
| 对齐 A 的配置并隔离校准集 | [原始配置与报告](../../paper/exp/course/D/posthoc/)、[测试](scripts/test_posthoc.py) |
| 运行 105 次训练，核对 210 份配对报告 | [运行脚本](../../paper/bin/course_d_run.py)、[逐次成绩](public7_15seeds/runs.csv) |
| 分析跨种子稳定性与权重集中程度 | [汇总脚本](scripts/analyze_posthoc.py)、[判定表](public7_15seeds/comparison.csv) |

[前 5 个种子](public7_5seeds/README.md)包含在 15 个种子的结果中。[早期 OpenML 预实验](openml_pilot/)使用不同划分，单独保留。sberbank-housing 和 ecom-offers 的数据及配置已核验，当前成绩仅覆盖其余 7 项。
