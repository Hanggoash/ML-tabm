"""把 B 的训练结果汇总成 results/B/*.csv。算法全部来自公共脚本 course_metrics.py。

在 paper/ 下运行（A 的 MLP 在 A 分支，可用 git archive 取出后用 --mlp 指定）：
    python ../results/B/scripts/summarize.py --mlp exp/course/A/mlp
"""

import argparse
import re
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
SEEDS = 15  # 种子 0–14，MLP 对照组相同
SAME = 'n=3,d=512'  # ③④ 中三种方法统一使用的网络


def k_sweep(args) -> tuple[list[dict], list[dict]]:
    """每个 (n, d, k) 单独调用一次 compare；rank 是 MLP 与三种 variant 之间的排名。"""
    rows, overall = [], []
    for n, d in BACKBONES:
        for k in KS:
            root = args.exp / f'k-sweep/n={n},d={d}/k={k}'
            specs = [f'mlp={args.mlp}'] + [f'{v}={root}@{f}' for v, f in VARIANTS.items()]
            _, summary, means = compare(specs, 'mlp', DATASETS, SEEDS)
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
    """③ TabM、TabM_packed 各 15 个种子；MLP×k 用 96 个种子的全部不重叠分组。

    network 为 official 时三种方法各用官方配置，为 n=3,d=512 时都用这一网络。
    """
    folders = {
        'official': ('tabm-official-k', 'tabm-packed-k', 'mlp-ensemble'),
        SAME: (f'k-sweep/{SAME}', f'tabm-packed-{SAME}', f'mlp-ensemble-{SAME}'),
    }
    todo = []
    for network, (tabm, packed, mlp) in folders.items():
        todo += [(network, 'tabm', tabm, k, SEEDS) for k in (4, 8, 16, 32)]
        todo += [(network, 'tabm-packed', packed, k, SEEDS) for k in (4, 8, 16, 32)]
        todo += [(network, 'mlp-ensemble', mlp, k, 96 // k) for k in (1, 2, 4, 8, 16, 32)]
    base = load_model(f'mlp={args.mlp}', SEEDS)[1]
    rows = []
    for network, model, folder, k, count in todo:
        _, runs, _ = load_model(f'{model}={args.exp / folder / f"k={k}"}', count)
        for ds in COMMON_9:
            a, b = runs[ds], base[ds]
            assert len(a) == count and len(b) == SEEDS
            mean, std = mean_std([r.test for r in a])
            rows.append({
                'network': network, 'model': model, 'k': k, 'dataset': ds, 'metric': a[0].metric,
                'n_runs': count, 'test_mean': mean, 'test_std': std,
                'improvement_pct': relative_improvement(a, b),
                'strict_win': int(strictly_better(a, b)),
                'strict_loss': int(strictly_better(b, a)),
            })  # fmt: skip
    return rows


def timing(args) -> list[dict]:
    """④ 独占显卡的完整训练，MLP 测 32 个种子，其余测 3 个。每步时间只含训练，完整时间还含每轮验证。"""
    rows = []
    folders = {
        'k-sweep': (SAME, 'tabm'), f'tabm-packed-{SAME}': (SAME, 'tabm-packed'), f'mlp-{SAME}': (SAME, 'mlp'),
        'tabm-official-k': ('official', 'tabm'), 'tabm-packed-k': ('official', 'tabm-packed'),
        'mlp-32seeds': ('official', 'mlp'),
    }  # fmt: skip
    for path in (args.exp / 'timing').rglob('report.json'):
        r = json.loads(path.read_text())
        p, model = r['capacity_profile'], r['config']['model']
        h, m, s = re.fullmatch(r'(\d+):(\d+):([\d.]+)', r['time']).groups()
        rows.append({
            **dict(zip(('network', 'model'), folders[path.relative_to(args.exp / 'timing').parts[0]])),
            'dataset': r['config']['data']['path'].split('/')[-1],
            'n': model['backbone']['n_blocks'], 'd': model['backbone']['d_block'], 'k': model.get('k') or 1,
            'lr': r['config']['optimizer']['lr'], 'seed': r['config']['seed'],
            'n_parameters': r['n_parameters'],
            'time_s': round(int(h) * 3600 + int(m) * 60 + float(s), 3),
            'epochs': p['epochs'], 'steps': p['steps'],
            'train_ms_per_step': round(p['summed_epoch_train_seconds'] / p['steps'] * 1000, 4),
            'peak_allocated_mib': round(p['training_peak_allocated_bytes'] / 2**20, 2),
            'gpu': ';'.join(r['gpus']),
        })  # fmt: skip
    order = list(folders.values())
    return sorted(rows, key=lambda r: (order.index((r['network'], r['model'])), COMMON_9.index(r['dataset']), r['k'], r['seed']))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--exp', type=Path, default=Path('exp/course/B'))
    parser.add_argument('--mlp', type=Path, default=Path('exp/course/A/mlp'))
    parser.add_argument('--out', type=Path, default=Path('../results/B'))
    args = parser.parse_args()
    rows, overall = k_sweep(args)
    third = ensembles(args)
    base = load_model(f'mlp={args.mlp}', SEEDS)[1]
    mlp = [
        {'dataset': ds, 'metric': base[ds][0].metric,
         **dict(zip(('test_mean', 'test_std'), mean_std([r.test for r in base[ds]])))}
        for ds in COMMON_9
    ]  # fmt: skip
    for name, data in [('k_sweep', rows), ('k_sweep_overall', overall),
                       ('ensemble_comparison', third), ('mlp_baseline', mlp), ('timing', timing(args))]:  # fmt: skip
        write_csv(args.out / f'{name}.csv', data)
        print(f'已写入 {name}.csv：{len(data)} 行')
    for network in ('official', SAME):
        for model in ('tabm', 'tabm-packed', 'mlp-ensemble'):
            for k in (4, 8, 16, 32):
                x = [r['improvement_pct'] for r in third if (r['network'], r['model'], r['k']) == (network, model, k)]
                print(f'{network:9s} {model:13s} k={k:<3d} {statistics.mean(x):+.2f}%')


if __name__ == '__main__':
    main()
