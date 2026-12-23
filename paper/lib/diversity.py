"""课程项目 C：衡量 k 个子模型之间的差异（多样性）。

在配置顶层加入 `report_diversity = true` 后由 bin/model.py 调用，结果写入 report.json：
`diversity_init`（训练前）和 `diversity`（验证集最优的检查点）。
只读取预测，不改变训练过程，也不消耗随机数。
"""

import numpy as np

from .data import Task

# 单精度 softmax 可能得到恰好为 0 的概率，取对数前截断。
_EPS = 1e-12


def compute_diversity(
    head_predictions: dict[str, np.ndarray], task: Task
) -> dict[str, dict[str, float]]:
    """
    输入为 bin/model.py 中 evaluate() 返回的 head_predictions：
    回归 (N, K)，原始单位；二分类 (N, K)，正类概率；多分类 (N, K, C)，概率。

    对每个数据划分返回：
    - loss_individual  子模型各自损失的平均。回归为 MSE（标签按训练集标准差归一化），
                       分类为负对数似然（NLL）。
    - loss_collective  先平均 k 个子模型的预测（分类时平均概率），再算损失。
    - diversity        loss_individual - loss_collective，恒 >= 0。
                       回归时恰好等于子模型预测的方差；所有子模型相同时为 0。
    - pred_std         子模型预测的标准差，对样本（和类别）取平均。回归同样做了归一化。
    - disagreement     仅分类：任取两个不同的子模型，预测类别不同的概率。
    """
    result = {}
    y_std = float(task.labels['train'].std()) if task.is_regression else None
    for part, p in head_predictions.items():
        p = p.astype(np.float64)
        y = task.labels[part]
        assert p.shape[0] == len(y)
        if task.is_regression:
            assert p.ndim == 2
            y = y.astype(np.float64)
            individual = float(((p - y[:, None]) ** 2).mean() / y_std**2)
            collective = float(((p.mean(1) - y) ** 2).mean() / y_std**2)
            pred_std = float(p.std(1).mean() / y_std)
            extra = {}
        else:
            if task.is_binclass:
                p = np.stack([1.0 - p, p], -1)
            assert p.ndim == 3
            n, k, n_classes = p.shape
            y = y.astype(np.int64)
            p_true = p[np.arange(n), :, y]  # (N, K)
            individual = float(-np.log(p_true.clip(_EPS)).mean())
            collective = float(-np.log(p_true.mean(1).clip(_EPS)).mean())
            pred_std = float(p.std(1).mean())
            votes = np.zeros((n, n_classes))
            np.add.at(votes, (np.arange(n)[:, None], p.argmax(-1)), 1)
            extra = {
                'disagreement': float(
                    1.0 - ((votes * (votes - 1)).sum(1) / (k * (k - 1))).mean()
                )
                if k > 1
                else 0.0
            }
        result[part] = {
            'loss_individual': individual,
            'loss_collective': collective,
            'diversity': individual - collective,
            'pred_std': pred_std,
            **extra,
        }
    return result
