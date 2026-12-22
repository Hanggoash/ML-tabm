"""第 12 组公共汇总脚本：统一"相对 MLP 的提升"、胜负、排名的算法和 CSV 格式。

算法约定见仓库根目录 AGENTS.md 第 7 节。只依赖 Python 标准库，在 paper/ 下运行。

模型写成 `名称=目录[@评估文件夹名]`，评估文件夹名默认为 0-evaluation：

    python tools/course_metrics.py compare --baseline mlp --datasets common9 --seeds 5 \\
        mlp=exp/course/A/mlp tabm=exp/course/A/tabm \\
        tabm-k8=exp/course/B/k-sweep/n=3,d=512/k=8 \\
        tabm-k8-best=exp/course/B/k-sweep/n=3,d=512/k=8@0-best-head-evaluation \\
        --out-dir ../results/B/k8

输出目录中有三个文件：
    runs.csv      每行一次运行（模型 × 划分 × 种子）
    summary.csv   每行一个"模型 × 数据集"：均值、标准差、相对提升、是否严格胜出、排名
    overall.csv   每行一个模型：平均提升、严格胜出数、平均排名

用官方结果自检（应与论文图 2 一致）：

    python tools/course_metrics.py check
"""

import argparse
import csv
import json
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

# B、C、D、E 共用的 9 个数据集。
COMMON_9 = (
    'churn', 'california', 'house', 'adult', 'diamond', 'otto', 'higgs-small',
    'sberbank-housing', 'ecom-offers',
)  # fmt: skip
# A 的 43 个数据集 = 全部 46 个去掉这 3 个最大的。
LARGE_3 = ('microsoft', 'covtype2', 'weather')
TABRED = (
    'sberbank-housing', 'ecom-offers', 'maps-routing', 'homesite-insurance',
    'cooking-time', 'homecredit-default', 'delivery-eta', 'weather',
)  # fmt: skip

# 模型 -> (图例写法, 颜色, 标记)。全组画图统一使用；画图脚本可直接 import。
# MLP 是基准，用灰色；三种 GBDT 同色，靠标记区分。
MODEL_STYLE = {
    'mlp': ('MLP', '#666666', 'o'),
    'tabm': ('TabM', '#257de0', 'o'),
    'tabm-mini-piecewiselinear': (r'TabM$^\dagger_{\mathrm{mini}}$', '#f47230', 's'),
    'mlp-piecewiselinear': (r'MLP$^\dagger$', '#00b894', '^'),
    'tabm-packed': (r'TabM$_{\mathrm{packed}}$', '#f2a600', 'D'),
    'tabm-mini': (r'TabM$_{\mathrm{mini}}$', '#ee7fac', 'v'),
    'mlp-ensemble': (r'MLP$^{\times k}$', '#008a17', 'P'),
    'xgboost': ('XGBoost', '#6a4ce2', 'o'),
    'lightgbm': ('LightGBM', '#6a4ce2', 's'),
    'catboost': ('CatBoost', '#6a4ce2', '^'),
}

_SPLIT_RE = re.compile(r'^(?:classif|regression)-(?:num|cat)-(?:medium|large)-\d+-(.+)$')


@dataclass(frozen=True)
class Run:
    model: str
    dataset: str
    split: str
    seed: int
    metric: str  # rmse / accuracy / roc-auc
    val: float
    test: float
    test_r2: float | None
    test_roc_auc: float | None
    time_s: float | None
    n_parameters: int | None
    gpu: str
    path: str

    @property
    def score(self) -> float:
        """主指标，统一为越大越好（回归取 -RMSE）。用于胜负和排名。"""
        return -self.test if self.metric == 'rmse' else self.test

    @property
    def relative_base(self) -> float:
        """计算相对提升用的量：回归用 R2，分类用主指标。"""
        if self.metric == 'rmse':
            assert self.test_r2 is not None
            return self.test_r2
        return self.test


def dataset_name(split: str) -> str:
    """classif-num-medium-3-wine -> wine；其他名称不变。"""
    m = _SPLIT_RE.match(split)
    return m.group(1) if m else split


def _seconds(text: str | None) -> float | None:
    m = re.match(r'(?:(\d+) days?, )?(\d+):(\d+):([\d.]+)$', text or '')
    if m is None:
        return None
    d, h, mi, s = m.groups()
    return int(d or 0) * 86400 + int(h) * 3600 + int(mi) * 60 + float(s)


def load_run(model: str, path: Path) -> Run:
    r = json.loads(path.read_text())
    split = r['config']['data']['path'].rsplit('/', 1)[-1]
    dataset = dataset_name(split)
    val, test = r['metrics']['val'], r['metrics']['test']
    # 预测含 NaN 时官方代码只写入 score=-999999，不能当作正常结果参与平均。
    if not {'rmse', 'accuracy'} & test.keys():
        raise ValueError(f'训练失败（预测无效）：{path}')
    if 'rmse' in test:
        metric = 'rmse'
    else:
        metric = 'roc-auc' if dataset in TABRED else 'accuracy'
    return Run(
        model=model, dataset=dataset, split=split, seed=int(path.parent.name),
        metric=metric, val=val[metric], test=test[metric],
        test_r2=test.get('r2'), test_roc_auc=test.get('roc-auc'),
        time_s=_seconds(r.get('time')), n_parameters=r.get('n_parameters'),
        gpu=';'.join(r.get('gpus') or []), path=str(path),
    )  # fmt: skip


def load_model(spec: str, n_seeds: int) -> tuple[str, dict[str, list[Run]], list[str]]:
    """返回 (名称, {数据集: 运行}, 问题列表)。种子不全的数据集整体不返回，只记入问题。"""
    name, sep, location = spec.partition('=')
    if not sep:
        raise ValueError(f'模型应写成 名称=目录：{spec}')
    root, _, folder = location.partition('@')
    folder = folder or '0-evaluation'
    if not Path(root).is_dir():
        raise FileNotFoundError(f'目录不存在：{root}')
    # 5 模型集成固定是 3 组。
    expected = set(range(3 if '-ensemble-' in folder else n_seeds))

    runs: dict[str, dict[str, dict[int, Run]]] = {}
    problems, bad = [], set()
    # 以数据集-划分的评估目录为单位检查，一个种子都没跑完的目录也会报出来。
    for eval_dir in sorted(Path(root).glob(f'**/{folder}')):
        done = {}
        errors = []
        for seed in sorted(expected):
            path = eval_dir / str(seed) / 'report.json'
            if not (path.exists() and path.with_name('DONE').exists()):
                errors.append(f'种子 {seed} 缺失或未完成')
                continue
            try:
                done[seed] = load_run(name, path)
            except ValueError as err:
                errors.append(str(err))
        if errors:
            problems.append(f'{name}: {eval_dir}: ' + '；'.join(errors))
        if done:
            any_run = next(iter(done.values()))
            splits = runs.setdefault(any_run.dataset, {})
            if any_run.split in splits:
                raise ValueError(f'{name}: 划分 {any_run.split} 出现多次，请指定更具体的目录')
            splits[any_run.split] = done
            if errors:
                bad.add(any_run.dataset)
    result = {
        d: [r for s in splits.values() for r in s.values()]
        for d, splits in runs.items()
        if d not in bad
    }
    return name, result, problems


def mean_std(values: list[float]) -> tuple[float, float]:
    """所有划分和种子混在一起，样本标准差（ddof=1），与论文表 18-20 一致。"""
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def relative_improvement(a: list[Run], b: list[Run]) -> float:
    """a 相对基准 b 的提升（%）：先各自取平均，再求比值。"""
    if {r.split for r in a} != {r.split for r in b}:
        raise ValueError(f'{a[0].dataset}: {a[0].model} 与 {b[0].model} 的划分不一致')
    base = statistics.mean(r.relative_base for r in b)
    if base <= 0:
        raise ValueError(f'{b[0].dataset}: 基准的 R2 <= 0，相对提升没有意义')
    return (statistics.mean(r.relative_base for r in a) / base - 1) * 100


def strictly_better(a: list[Run], b: list[Run]) -> bool:
    """论文附录 D.3：mean_A - std_A > mean_B。"""
    mean, std = mean_std([r.score for r in a])
    return mean - std > statistics.mean(r.score for r in b)


def compute_ranks(stats: dict[str, tuple[float, float]]) -> dict[str, int]:
    """论文附录 D.3 的分档排名。stats 为 {模型: (均值, 标准差)}，均值越大越好。"""
    order = sorted(stats, key=lambda m: -stats[m][0])
    ranks, rank, reference = {}, 1, order[0]
    for m in order:
        ref_mean, ref_std = stats[reference]
        if ref_mean - ref_std > stats[m][0]:
            rank, reference = rank + 1, m
        ranks[m] = rank
    return ranks


def compare(
    specs: list[str],
    baseline: str,
    datasets: str = 'all',
    n_seeds: int = 15,
    fallbacks: list[str] | None = None,
    allow_missing: bool = False,
) -> tuple[list[Run], list[dict], list[dict]]:
    data, problems = {}, []
    for spec in specs:
        name, runs, issues = load_model(spec, n_seeds)
        if name in data:
            raise ValueError(f'模型名重复：{name}')
        data[name] = runs
        problems += issues
    if baseline not in data:
        raise ValueError(f'基准 {baseline} 不在模型列表中')

    everything = {d for runs in data.values() for d in runs}
    selected = {
        'all': everything,
        'main43': everything - set(LARGE_3),
        'common9': set(COMMON_9),
    }.get(datasets)
    if selected is None:
        selected = set(datasets.split(','))
    if datasets == 'main43' and len(selected) != 43:
        problems.append(f'main43 应有 43 个数据集，只找到 {len(selected)} 个')

    for item in fallbacks or []:
        target, source, _ = load_model(item, n_seeds)
        for d in sorted((selected - data[target].keys()) & source.keys()):
            print(f'[替代] {target} 缺 {d}，使用 {item.partition("=")[2]} 的结果')
            data[target][d] = source[d]

    for m, runs in data.items():
        for d in sorted(selected - runs.keys()):
            problems.append(f'{m}: 没有 {d} 的完整结果')
    if problems:
        print('以下结果缺失或无效：', *problems, sep='\n  ', file=sys.stderr)
        if not allow_missing:
            raise SystemExit('已停止。补跑后重试，或加 --allow-missing 只比较所有模型都完整的数据集。')
        kept = {d for d in selected if all(d in runs for runs in data.values())}
        print(f'[注意] 只比较 {len(kept)}/{len(selected)} 个数据集，报告中须写明', file=sys.stderr)
        selected = kept
    if not selected:
        raise SystemExit('没有可比较的数据集。')

    summary = []
    for d in sorted(selected):
        ranks = compute_ranks({m: mean_std([r.score for r in data[m][d]]) for m in data})
        for m in data:
            runs, base = data[m][d], data[baseline][d]
            mean, std = mean_std([r.test for r in runs])
            summary.append({
                'model': m, 'dataset': d, 'metric': runs[0].metric,
                'n_splits': len({r.split for r in runs}),
                'n_seeds': len({r.seed for r in runs}),
                'test_mean': mean, 'test_std': std,
                'improvement_pct': relative_improvement(runs, base),
                'strict_win': int(strictly_better(runs, base)),
                'strict_loss': int(strictly_better(base, runs)),
                'rank': ranks[m],
            })  # fmt: skip
    overall = []
    for m in data:
        rows = [r for r in summary if r['model'] == m]
        imp, rank = [r['improvement_pct'] for r in rows], [r['rank'] for r in rows]
        overall.append({
            'model': m, 'baseline': baseline, 'n_datasets': len(rows), 'n_seeds': n_seeds,
            'improvement_mean_pct': statistics.mean(imp),
            'improvement_std_pct': statistics.pstdev(imp),
            'strict_wins': sum(r['strict_win'] for r in rows),
            'strict_losses': sum(r['strict_loss'] for r in rows),
            'rank_mean': statistics.mean(rank), 'rank_std': statistics.pstdev(rank),
            'n_ranked_models': len(data),
        })  # fmt: skip
    all_runs = [r for m in data for d in sorted(selected) for r in data[m][d]]
    return all_runs, summary, overall


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def print_overall(overall: list[dict]) -> None:
    print(f'{"model":32s}{"n":>4s}{"提升 %":>16s}{"严格胜/负":>10s}{"平均排名":>12s}')
    for r in overall:
        print(
            f'{r["model"]:32s}{r["n_datasets"]:4d}'
            f'{r["improvement_mean_pct"]:+10.2f} ± {r["improvement_std_pct"]:.2f}'
            f'{r["strict_wins"]:8d}/{r["strict_losses"]:<3d}'
            f'{r["rank_mean"]:8.2f} ± {r["rank_std"]:.2f}'
        )


def check() -> None:
    """用官方结果重算论文图 2 的平均提升，保留两位小数后应完全一致。"""
    paper = {
        'mlp': 0.00, 'tabm-packed': 1.42, 'tabm-mini': 1.96, 'tabm': 2.15,
        'tabm-sharetrainingbatches': 2.07, 'tabm-mini-piecewiselinear': 2.92,
    }  # fmt: skip
    # Mercedes 没有数值特征，因此没有 TabM†mini 的官方结果；论文以 TabM_mini 代替。
    _, _, overall = compare(
        [f'{m}=exp/{m}' for m in paper], 'mlp',
        fallbacks=['tabm-mini-piecewiselinear=exp/tabm-mini'],
    )  # fmt: skip
    print_overall(overall)
    wrong = [
        r['model'] for r in overall
        if f'{r["improvement_mean_pct"]:.2f}' != f'{paper[r["model"]]:.2f}'
    ]  # fmt: skip
    if wrong or any(r['n_datasets'] != 46 for r in overall):
        raise SystemExit(f'自检失败：{wrong}')
    print('自检通过：46 个数据集上的平均提升与论文图 2 一致')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('check', help='用官方结果自检')
    p = sub.add_parser('compare', help='比较若干模型并导出 CSV')
    p.add_argument('models', nargs='+', metavar='名称=目录[@评估文件夹]')
    p.add_argument('--baseline', default='mlp')
    p.add_argument('--datasets', default='all', help='all / main43 / common9 / 逗号分隔的名称')
    p.add_argument('--seeds', type=int, default=15, help='使用种子 0..N-1，对所有模型相同')
    p.add_argument('--fallback', action='append', metavar='模型=替代目录')
    p.add_argument('--allow-missing', action='store_true')
    p.add_argument('--out-dir', type=Path)
    args = parser.parse_args()
    if args.command == 'check':
        check()
        return
    runs, summary, overall = compare(
        args.models, args.baseline, args.datasets, args.seeds, args.fallback, args.allow_missing
    )
    print_overall(overall)
    if args.out_dir:
        write_csv(args.out_dir / 'runs.csv', [vars(r) for r in runs])
        write_csv(args.out_dir / 'summary.csv', summary)
        write_csv(args.out_dir / 'overall.csv', overall)
        print(f'已写入 {args.out_dir}/{{runs,summary,overall}}.csv')


if __name__ == '__main__':
    main()
