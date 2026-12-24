"""汇总“去掉 D”“D 的系数”和“学习率对照”三组实验。在 paper/ 目录下运行。

python ../results/E/scripts/analyze_d_loss.py --out-dir ../results/E/d_loss

runs.csv     每次训练一行：测试集成绩，以及最优步时 1024 个固定样本上的损失和 D。
summary.csv  对种子平均，并与同种子的官方训练比较。
curves.csv   逐轮比较：从头去掉 D 从哪一轮起一直更差，中途去掉 D 后第 20 轮的变化。
lr.csv       学习率取官方的 1、1/2、1/4 时，从头去掉 D（no_d）与官方损失（ind）的同种子比较。
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path('exp/course/E')
DATASETS = {
    'california': 'california',
    'house': 'house',
    'diamond': 'diamond',
    'superconduct': 'why/regression-num-medium-0-superconduct',
    'higgs-small': 'higgs-small',
    'jannis': 'why/classif-num-large-0-jannis',
}
CLASSIFICATION = ('higgs-small', 'jannis')
BASELINE = 'grad-analysis/tabm-sharetrainingbatches'
GROUPS = (
    BASELINE,
    'drop-d/from-start/all',
    'drop-d/from-half/all',
    'drop-d/from-start/shared',
    'drop-d/from-start/member',
    'd-weight/0.25',
    'd-weight/0.5',
    'd-weight/2',
    'd-weight/4',
    'd-weight/8',
)
AFTER = 20  # 中途去掉 D 之后，比较第几轮；学习率对照也比较这一轮
LR_GROUPS = {  # 学习率的倍数：（去掉 D，官方损失）
    1.0: ('drop-d/from-start/all', BASELINE),
    0.5: ('lr/d-weight-0/0.5', 'lr/d-weight-1/0.5'),
    0.25: ('lr/d-weight-0/0.25', 'lr/d-weight-1/0.25'),
}


def read_run(path: Path) -> dict:
    report = json.loads((path / 'report.json').read_text())
    epochs = np.load(path / 'd_epochs.npz')
    steps = np.load(path / 'd_steps.npz')
    best = report['best_step'] // report['epoch_size']
    # d-weight 每轮记一行，其余实验每步记一行
    row = best if len(steps['val_d']) == len(epochs['epoch']) else report['best_step']
    member = epochs['test_heads'][list(epochs['epoch']).index(best)].mean()
    return {
        'test': report['metrics']['test']['score'],
        'val': report['metrics']['val']['score'],
        'test_member': float(member),
        'best_epoch': best,
    } | {
        f'{part}_{key}': float(steps[f'{part}_{key}'][row])
        for part in ('train', 'val')
        for key in ('l_ind', 'l_col', 'd')
    }


def read_curves(path: Path) -> tuple[dict, dict]:
    """每轮内各步的平均。"""
    report = json.loads((path / 'report.json').read_text())
    size = report['epoch_size']
    steps = np.load(path / 'd_steps.npz')
    n = (len(steps['val_d']) - 1) // size
    keys = ('train_l_col', 'val_l_col')
    return report, {k: steps[k][1 : n * size + 1].reshape(n, size).mean(1) for k in keys}


def compare_curves(dataset: str, seed: int) -> dict:
    path = Path(DATASETS[dataset]) / '0-evaluation' / str(seed)
    _, base = read_curves(ROOT / BASELINE / path)
    _, start = read_curves(ROOT / 'drop-d/from-start/all' / path)
    report, half = read_curves(ROOT / 'drop-d/from-half/all' / path)
    n = min(len(base['val_l_col']), len(start['val_l_col']))
    not_worse = np.where(start['val_l_col'][:n] <= base['val_l_col'][:n])[0]
    row = {
        'dataset': dataset,
        'seed': seed,
        'worse_from_epoch': int(not_worse[-1]) + 2 if len(not_worse) else 1,
        'compared_epochs': n,
        'half_epoch': report['config']['drop_d']['epoch'],
    }
    i = row['half_epoch'] + AFTER - 1
    for key in half:
        exists = i < min(len(half[key]), len(base[key]))
        row[f'half_{key}_change'] = half[key][i] - base[key][i] if exists else np.nan
    return row


def compare_lr(dataset: str, seed: int, scale: float) -> dict:
    row = {'dataset': dataset, 'seed': seed, 'lr_scale': scale}
    for name, group in zip(('no_d', 'ind'), LR_GROUPS[scale]):
        path = ROOT / group / DATASETS[dataset] / f'0-evaluation/{seed}'
        run = read_run(path)
        size = json.loads((path / 'report.json').read_text())['epoch_size']
        steps = np.load(path / 'd_steps.npz')
        # 每步记一行时，取第 AFTER 轮结束时的一行
        by_epoch = len(steps['val_d']) == len(np.load(path / 'd_epochs.npz')['epoch'])
        i = AFTER if by_epoch else AFTER * size
        row |= {f'{key}_{name}': run[key] for key in ('test', 'val', 'best_epoch', 'val_d')}
        for key in ('train_l_col', 'val_l_col'):
            values = steps[key]
            row[f'{key}_epoch{AFTER}_{name}'] = float(values[i]) if i < len(values) else np.nan
    return row


def summarize(runs: list[dict]) -> list[dict]:
    rows = []
    for dataset in DATASETS:
        base = [r for r in runs if (r['dataset'], r['group']) == (dataset, BASELINE)]
        for group in GROUPS:
            these = [r for r in runs if (r['dataset'], r['group']) == (dataset, group)]
            if not these:
                continue
            pairs = [(r, b) for r in these for b in base if r['seed'] == b['seed']]
            x, y = (np.array([p[i]['test'] for p in pairs]) for i in (0, 1))
            member = np.array([r['test_member'] for r, _ in pairs])
            if dataset in CLASSIFICATION:  # 百分点
                change = 100 * (x.mean() - y.mean())
                gain = 100 * (x - member).mean()
            else:  # RMSE 的百分比；score 为负的 RMSE
                change = 100 * (x.mean() - y.mean()) / abs(y.mean())
                gain = 100 * ((member + x) / member).mean()
            std_x, std_y = x.std(ddof=1), y.std(ddof=1)
            rows.append(
                {
                    'dataset': dataset,
                    'group': group,
                    'seeds': len(pairs),
                    'test': abs(x.mean()),
                    'test_std': std_x,
                    'change': change,
                    'better_seeds': int((x > y).sum()),
                    'better': bool(x.mean() - std_x > y.mean()),
                    'worse': bool(y.mean() - std_y > x.mean()),
                    'val': np.mean([r['val'] for r in these]),
                    'test_member': abs(member.mean()),
                    'ensemble_gain': gain,
                }
                | {
                    k: np.mean([r[k] for r in these])
                    for k in ('train_l_col', 'val_l_ind', 'val_l_col', 'val_d')
                }
            )
    return rows


def write(path: Path, rows: list[dict]) -> None:
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, rows[0], lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: f'{v:.10g}' if isinstance(v, float) else v for k, v in row.items()}
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', type=Path, required=True)
    out = parser.parse_args().out_dir
    out.mkdir(parents=True, exist_ok=True)
    runs = [
        {'dataset': dataset, 'group': group, 'seed': seed} | read_run(path)
        for dataset in DATASETS
        for group in GROUPS
        for seed in range(5)
        if ((path := ROOT / group / DATASETS[dataset] / f'0-evaluation/{seed}') / 'DONE').exists()
    ]
    write(out / 'runs.csv', runs)
    write(out / 'summary.csv', summarize(runs))
    write(out / 'curves.csv', [compare_curves(d, s) for d in DATASETS for s in range(5)])
    write(
        out / 'lr.csv',
        [compare_lr(d, s, x) for d in DATASETS for x in LR_GROUPS for s in range(3)],
    )


if __name__ == '__main__':
    main()
