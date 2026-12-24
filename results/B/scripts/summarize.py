"""把 B 的训练结果汇总成 results/B/*.csv。算法全部来自公共脚本 course_metrics.py。

在 paper/ 下运行（A 的 MLP 在 A 分支，可用 git archive 取出后用 --mlp 指定）：
    python ../results/B/scripts/summarize.py --mlp exp/course/A/mlp
"""

import argparse
import statistics
import sys
from pathlib import Path

assert Path('pixi.toml').exists(), '请在 paper/ 目录下运行'
sys.path.insert(0, str(Path.cwd() / 'tools'))
import json

from course_metrics import (
    COMMON_9, compare, load_model, mean_std, relative_improvement, strictly_better, write_csv,
)  # fmt: skip

BACKBONES = [(3, 64), (3, 128), (3, 256), (3, 512), (1, 512), (2, 512)]
KS = [1, 2, 4, 8, 16, 32, 64, 128]
VARIANTS = {
    'full': '0-evaluation',
    'best': '0-best-head-evaluation',
    'greedy': '0-greedy-heads-evaluation',
}
DATASETS = ','.join(COMMON_9)


def k_sweep(args) -> tuple[list[dict], list[dict]]:
    """每个 (n, d, k) 单独调用一次 compare；rank 是 MLP 与三种 variant 之间的排名。"""
    rows, overall = [], []
    for n, d in BACKBONES:
        for k in KS:
            root = args.exp / f'k-sweep/n={n},d={d}/k={k}'
            specs = [f'mlp={args.mlp}'] + [f'{v}={root}@{f}' for v, f in VARIANTS.items()]
            _, summary, means = compare(specs, 'mlp', DATASETS, 5)
            for r in summary:
                if r['model'] == 'mlp':
                    continue
                report = root / r['dataset'] / '0-evaluation/0/report.json'
                lr = json.loads(report.read_text())['config']['optimizer']['lr']
                rows.append(r | {'model': 'tabm', 'n': n, 'd': d, 'k': k, 'lr': lr, 'variant': r['model']})
            for r in means:
                if r['model'] != 'mlp':
                    overall.append({
                        'n': n, 'd': d, 'k': k, 'variant': r['model'],
                        **{c: r[c] for c in ('n_datasets', 'n_seeds', 'improvement_mean_pct',
                                             'improvement_std_pct', 'strict_wins', 'strict_losses')},
                    })  # fmt: skip
    return rows, overall


def ensembles(args) -> list[dict]:
    """③ TabM、TabM_packed 各 5 个种子；MLP×k 用 32 个种子的全部不重叠分组。"""
    todo = [('tabm', 'tabm-official-k', k, 5) for k in (4, 8, 16, 32)]
    todo += [('tabm-packed', 'tabm-packed-k', k, 5) for k in (4, 8, 16, 32)]
    todo += [('mlp-ensemble', 'mlp-ensemble', k, 32 // k) for k in (1, 2, 4, 8, 16, 32)]
    base = load_model(f'mlp={args.mlp}', 5)[1]
    rows = []
    for model, folder, k, count in todo:
        _, runs, _ = load_model(f'{model}={args.exp / folder / f"k={k}"}', count)
        for ds in COMMON_9:
            a, b = runs[ds], base[ds]
            assert len(a) == count and len(b) == 5
            mean, std = mean_std([r.test for r in a])
            rows.append({
                'model': model, 'k': k, 'dataset': ds, 'metric': a[0].metric, 'n_runs': count,
                'test_mean': mean, 'test_std': std if count > 1 else '',
                'improvement_pct': relative_improvement(a, b),
                # 只有 1 组时没有标准差，不判胜负。
                'strict_win': int(strictly_better(a, b)) if count > 1 else '',
                'strict_loss': int(strictly_better(b, a)) if count > 1 else '',
            })  # fmt: skip
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--exp', type=Path, default=Path('exp/course/B'))
    parser.add_argument('--mlp', type=Path, default=Path('exp/course/A/mlp'))
    parser.add_argument('--out', type=Path, default=Path('../results/B'))
    args = parser.parse_args()
    rows, overall = k_sweep(args)
    third = ensembles(args)
    base = load_model(f'mlp={args.mlp}', 5)[1]
    mlp = [
        {'dataset': ds, 'metric': base[ds][0].metric,
         **dict(zip(('test_mean', 'test_std'), mean_std([r.test for r in base[ds]])))}
        for ds in COMMON_9
    ]  # fmt: skip
    for name, data in [('k_sweep', rows), ('k_sweep_overall', overall),
                       ('ensemble_comparison', third), ('mlp_baseline', mlp)]:  # fmt: skip
        write_csv(args.out / f'{name}.csv', data)
        print(f'已写入 {name}.csv：{len(data)} 行')
    for model in ('tabm', 'tabm-packed', 'mlp-ensemble'):
        for k in (4, 8, 16, 32):
            x = [r['improvement_pct'] for r in third if (r['model'], r['k']) == (model, k)]
            print(f'{model:13s} k={k:<3d} {statistics.mean(x):+.2f}%')


if __name__ == '__main__':
    main()
