"""汇总 L_col 与 D 的梯度日志。在 paper/ 目录下运行，只读取训练输出。

python ../results/E/scripts/analyze_gradients.py --out-dir ../results/E/grad_analysis

scores.csv        每行一次训练：测试成绩、对应的官方成绩、最优步附近的 D / L_col
grad_runs.csv     每行为一次训练 x 训练阶段 x 参数组
grad_summary.csv  对种子取均值和样本标准差（ddof=1）

参数组：all 为全部参数；W、R、S、B、head 按种类合并；W1、R1 等为第几层的单个参数。
TabM_mini 的偏置由子模型共用，记作 b，与 TabM 中各子模型独有的 B 区分。
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np

EXP = Path('exp')
ROOT = EXP / 'course/E/grad-analysis'
MODELS = ('tabm-sharetrainingbatches', 'tabm-sharetrainingbatches-mini')
DATASETS = {
    'california': 'california',
    'house': 'house',
    'diamond': 'diamond',
    'higgs-small': 'higgs-small',
    'superconduct': 'why/regression-num-medium-0-superconduct',
    'jannis': 'why/classif-num-large-0-jannis',
}
SEEDS = range(5)
METRICS = (
    'grad_ratio',  # |g_D| / |g_col|，探针样本，关闭 dropout
    'grad_cos',
    'grad_d_share',  # 该参数组占 |g_D|^2 的比例
    'grad_col_share',
    'update_ratio',  # AdamW 更新中两部分的长度之比
    'update_cos',
    'half_cos',  # 对照：前、后各 16 个子模型的更新夹角，只对共享参数有意义
    'val_col_by_col',  # 每步更新对验证集 L_col 的一阶影响，来自 L_col 的部分
    'val_col_by_d',  # 同上，来自 D 的部分；负值表示使 L_col 下降
)


def parameter_name(name: str) -> tuple[str, str]:
    """官方参数名 -> (种类, 种类加层号)。"""
    if name.startswith('output'):
        return 'head', 'head.' + name.rsplit('.', 1)[1]
    if name.startswith('minimal_ensemble_adapter'):
        return 'R', 'R1'
    _, _, layer, _, kind = name.split('.')
    kind = {'weight': 'W', 'r': 'R', 's': 'S', 'bias': 'B'}[kind]
    return kind, f'{kind}{int(layer) + 1}'


def analyze(path: Path) -> tuple[dict, list[dict]]:
    report = json.loads((path / 'report.json').read_text())
    best = report['best_step']
    steps = np.load(path / 'd_steps.npz')
    grads = np.load(path / 'd_grads.npz')
    window = slice(max(best - 200, 1), best + 1)
    score = {
        'test': abs(report['metrics']['test']['score']),
        'val': abs(report['metrics']['val']['score']),
        'best_step': best,
        'n_parameters': report['n_parameters'],
        'train_d_over_col': float(
            steps['train_d'][window].mean() / steps['train_l_col'][window].mean()
        ),
        'val_d_over_col': float(
            steps['val_d'][window].mean() / steps['val_l_col'][window].mean()
        ),
        'max_update_error': float(grads['update_error'].max()),
    }

    mini = any(n.startswith('minimal') for n in grads['names'])
    groups: dict[str, list[int]] = {'all': list(range(len(grads['names'])))}
    for i, name in enumerate(grads['names']):
        for key in parameter_name(name):
            key = key.replace('B', 'b') if mini else key
            groups.setdefault(key, []).append(i)
    vectors = {v: i for i, v in enumerate(grads['vectors'])}
    t = grads['step'].astype(int)
    phases = {
        '0-19': t < 20,
        '20-199': (t >= 20) & (t < 200),
        '200-best': (t >= 200) & (t <= best),
    }
    total = grads['gram'].sum(1)

    rows = []
    for group, index in groups.items():
        gram = grads['gram'][:, index].sum(1)

        def dot(a: str, b: str, g: np.ndarray = gram) -> np.ndarray:
            return g[:, vectors[a], vectors[b]]

        def ratio(a: str, b: str) -> np.ndarray:
            return np.sqrt(dot(a, a) / dot(b, b))

        def cos(a: str, b: str) -> np.ndarray:
            return dot(a, b) / np.sqrt(dot(a, a) * dot(b, b))

        shared = group[0] in 'Wb'
        with np.errstate(divide='ignore', invalid='ignore'):
            values = {
                'grad_ratio': ratio('train_d', 'train_col'),
                'grad_cos': cos('train_d', 'train_col'),
                'grad_d_share': dot('train_d', 'train_d') / dot('train_d', 'train_d', total),
                'grad_col_share': dot('train_col', 'train_col')
                / dot('train_col', 'train_col', total),
                'update_ratio': ratio('update_d', 'update_col'),
                'update_cos': cos('update_d', 'update_col'),
                'half_cos': cos('update_half1', 'update_half2')
                if shared and 'update_half1' in vectors
                else None,
                'val_col_by_col': dot('val_col', 'update_col'),
                'val_col_by_d': dot('val_col', 'update_d'),
            }
        for phase, mask in phases.items():
            # 夹角和比值取各诊断步的中位数；一阶影响可以相加，取平均。
            rows.append(
                {'phase': phase, 'group': group}
                | {
                    k: None
                    if v is None
                    else float((np.mean if k.startswith('val') else np.median)(v[mask]))
                    for k, v in values.items()
                }
            )
    return score, rows


def write(path: Path, rows: list[dict]) -> None:
    def text(x):
        return '' if x is None else f'{x:.6g}' if isinstance(x, float) else x

    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows({k: text(v) for k, v in row.items()} for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', type=Path, required=True)
    out = parser.parse_args().out_dir
    out.mkdir(parents=True, exist_ok=True)

    scores, runs = [], []
    for model in MODELS:
        for dataset, folder in DATASETS.items():
            for seed in SEEDS:
                key = {'model': model, 'dataset': dataset, 'seed': seed}
                path = ROOT / model / folder / '0-evaluation' / str(seed)
                assert (path / 'DONE').exists(), f'未完成：{path}'
                score, rows = analyze(path)
                official = EXP / model / folder / f'0-evaluation/{seed}/report.json'
                official = json.loads(official.read_text())['metrics']['test']['score']
                scores.append(key | {'official_test': abs(official)} | score)
                runs += [key | row for row in rows]

    summary = {}
    for row in runs:
        key = tuple(row[k] for k in ('model', 'dataset', 'phase', 'group'))
        summary.setdefault(key, []).append(row)
    summary_rows = []
    for key, rows in summary.items():
        row = dict(zip(('model', 'dataset', 'phase', 'group'), key))
        for metric in METRICS:
            x = [r[metric] for r in rows if r[metric] is not None]
            row[f'{metric}_n'] = len(x)
            row[f'{metric}_mean'] = statistics.mean(x) if x else None
            row[f'{metric}_std'] = statistics.stdev(x) if len(x) > 1 else None
        summary_rows.append(row)

    write(out / 'scores.csv', scores)
    write(out / 'grad_runs.csv', runs)
    write(out / 'grad_summary.csv', summary_rows)


if __name__ == '__main__':
    main()
