"""汇总 C 的全部实验，写入 results/C/*.csv。不需要 GPU 和 PyTorch（需要 numpy、tomli、loguru）。

在 paper/ 下运行：
    python ../results/C/scripts/summarize.py                 # 汇总全部
    python ../results/C/scripts/summarize.py --exp 5         # 只汇总 ⑤
    python ../results/C/scripts/summarize.py --allow-missing # 没跑完时先看已完成的部分

均值、相对提升、胜负、排名都调用全组的 tools/course_metrics.py（AGENTS.md 第 7 节）。
对照组 MLP、TabM 是 A 的结果，依次在 exp/course/A、local/A 中查找。A 的分支尚未合入时，
取法见 results/C/RUN.md 第 6 节。

输出：
    ablation.csv      ⑤    init_sigma.csv    ⑥    diversity_2x2.csv ⑦
    （以上三个：每行一个“变体 x 数据集”；同名的 *_overall.csv 是跨数据集平均）
    init_sigma_15seeds.csv, diversity_2x2_15seeds.csv    ⑥⑦ 中补到 15 个种子的关键配置，
    单独成表，不与 5 个种子的完整网格混在一起（同样各有一个 *_overall.csv）
    dead_neurons.csv, curves.csv    ⑧    lr_batch.csv, lr_batch_best.csv  ⑨

*_overall.csv 中除 course_metrics.py 的列外，追加：
    val_improvement_pct        验证集上相对 MLP 的提升。挑选“最佳方案”只能看这一列
    improvement_vs_tabm_pct    测试集上相对 TabM 的提升
    strict_wins/losses_vs_tabm 相对 TabM 严格更好 / 更差的数据集个数
    diversity_pct              多样性：1 - 集成损失 / 子模型平均损失（测试集，%）
    diversity_init_pct         同上，训练开始前
"""

import argparse
import json
import math
import shutil
import statistics
import sys
import tempfile
from pathlib import Path

assert Path('pixi.toml').exists(), '请在 paper/ 目录下运行'
sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / 'tools')]

import course_metrics as cm

import bin.course_c as exps


# ⑥⑦ 默认 5 个种子（与论文的 k 实验相同），其中以下配置补到了 15 个种子
N_SEEDS_KEY = 15
INIT_KEY = ('dist=normal', 'dist=uniform')
DIVERSITY_KEY = (
    ('signs', 'indep', 'indep', 'tuned'),
    ('signs', 'indep', 'same', 'tuned'),
    ('signs', 'shared', 'indep', 'tuned'),
    ('signs', 'indep', 'indep', '0'),
)


def read(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def val_base(report: dict, metric: str) -> float:
    """验证集上用于计算相对提升的量，与 course_metrics.Run.relative_base 的定义相同。"""
    return report['metrics']['val']['r2' if metric == 'rmse' else metric]


def relative_diversity(report: dict, key: str) -> float:
    """D / L_ind = 1 - L_col / L_ind（%）。取比值后，不同数据集之间才能平均。"""
    d = report[key]['test']
    return 100 * d['diversity'] / d['loss_individual']


def stage(source: Path, datasets: list[str], target: Path) -> Path:
    """把所需数据集已完成的 report.json 复制到临时目录，返回该目录。

    course_metrics.py 会检查目录下的全部数据集，任何一个没跑完就停止；A 的目录里有
    我们用不到、也可能没跑完的数据集，因此只把需要的部分交给它。
    """
    if not source.is_dir():
        raise FileNotFoundError(source)
    for d in datasets:
        for eval_dir in source.glob(f'**/{d}/0-evaluation'):
            staged = target / eval_dir.relative_to(source)
            staged.mkdir(parents=True, exist_ok=True)
            for done in eval_dir.glob('*/DONE'):
                output = staged / done.parent.name
                output.mkdir(exist_ok=True)
                shutil.copyfile(done.parent / 'report.json', output / 'report.json')
                (output / 'DONE').touch()
    target.mkdir(parents=True, exist_ok=True)
    return target


def compare_with_controls(
    variants: dict[str, tuple[str, dict]], args, n_seeds: int, fallbacks: dict[str, str]
) -> tuple[list[dict], list[dict]]:
    """variants: {名称: (相对根目录的路径, 附加列)}。返回逐数据集的行和跨数据集的行。

    名称中不能有 "="，因为 course_metrics.py 用它分隔名称和目录。
    """
    assert not any('=' in x for x in variants)

    def spec(name: str, source: Path) -> str:
        target = args.tmp / str(source).replace('/', '__')
        return f'{name}={stage(source, args.dataset_list, target)}'

    specs = [spec(m, args.a_dir / m) for m in ('mlp', 'tabm')]
    specs += [spec(name, args.root / path) for name, (path, _) in variants.items()]
    runs, summary, overall = cm.compare(
        specs, 'mlp', args.datasets, n_seeds,
        [spec(name, args.root / path) for name, path in fallbacks.items()],
        args.allow_missing,
    )  # fmt: skip

    # runs 按“模型、数据集、种子”排列；这 9 个数据集都只有一个划分
    assert len(runs) == len(summary) * n_seeds
    order = iter(runs)
    groups: dict[tuple[str, str], list[cm.Run]] = {}
    for m in dict.fromkeys(r['model'] for r in summary):
        for d in sorted({r['dataset'] for r in summary}):
            groups[m, d] = [next(order) for _ in range(n_seeds)]

    extra_names = list(dict.fromkeys(x for _, e in variants.values() for x in e))
    for row in summary:
        m, d = row['model'], row['dataset']
        group, tabm, mlp = groups[m, d], groups['tabm', d], groups['mlp', d]
        reports, mlp_reports = [read(r.path) for r in group], [read(r.path) for r in mlp]
        metric = row['metric']
        row['val_improvement_pct'] = 100 * (
            statistics.mean(val_base(r, metric) for r in reports)
            / statistics.mean(val_base(r, metric) for r in mlp_reports)
            - 1
        )
        row['improvement_vs_tabm_pct'] = cm.relative_improvement(group, tabm)
        row['strict_win_vs_tabm'] = int(cm.strictly_better(group, tabm))
        row['strict_loss_vs_tabm'] = int(cm.strictly_better(tabm, group))
        for column, key in [
            ('diversity_pct', 'diversity'),
            ('diversity_init_pct', 'diversity_init'),
        ]:
            has = all(key in r for r in reports)
            row[column] = (
                statistics.mean(relative_diversity(r, key) for r in reports) if has else ''
            )
        extra = variants[m][1] if m in variants else {}
        row.update({x: extra.get(x, '') for x in extra_names})

    for row in overall:
        rows = [r for r in summary if r['model'] == row['model']]
        for x in ('val_improvement_pct', 'improvement_vs_tabm_pct'):
            row[x] = statistics.mean(r[x] for r in rows)
        row['strict_wins_vs_tabm'] = sum(r['strict_win_vs_tabm'] for r in rows)
        row['strict_losses_vs_tabm'] = sum(r['strict_loss_vs_tabm'] for r in rows)
        for x in ('diversity_pct', 'diversity_init_pct'):
            has = all(r[x] != '' for r in rows)
            row[x] = statistics.mean(r[x] for r in rows) if has else ''
        row.update({x: rows[0][x] for x in extra_names})
    return summary, overall


def report_comparison(name: str, args, summary: list[dict], overall: list[dict]) -> None:
    cm.write_csv(args.out / f'{name}.csv', summary)
    cm.write_csv(args.out / f'{name}_overall.csv', overall)
    print(
        f'{"":44s}{"测试提升%":>8}{"验证提升%":>8}{"比TabM%":>9}{"胜/负TabM":>9}{"多样性%":>8}'
    )
    for r in overall:
        d = '' if r['diversity_pct'] == '' else f'{r["diversity_pct"]:.2f}'
        print(
            f'{r["model"]:44s}{r["improvement_mean_pct"]:+12.2f}'
            f'{r["val_improvement_pct"]:+12.2f}{r["improvement_vs_tabm_pct"]:+12.2f}'
            f'{r["strict_wins_vs_tabm"]:>8d}/{r["strict_losses_vs_tabm"]}{d:>12s}'
        )
    print(f'已写入 {args.out}/{name}.csv 和 {name}_overall.csv')


def summarize_ablation(args) -> None:
    variants = {x: (f'ablation/{x}', {}) for x in ('tabm-naive', 'tabm-bad', 'tabm-mini')}
    summary, overall = compare_with_controls(variants, args, args.seeds or 15, {})
    report_comparison('ablation', args, summary, overall)


def summarize_init(args) -> None:
    compare_init(args, exps.INIT_VARIANTS, args.seeds or 5, 'init_sigma')
    if args.seeds is None:
        print(f'\n--- 三种分布，{N_SEEDS_KEY} 个种子 ---')
        key = {x: exps.INIT_VARIANTS[x] for x in INIT_KEY}
        compare_init(args, key, N_SEEDS_KEY, f'init_sigma_{N_SEEDS_KEY}seeds')


def compare_init(args, configs: dict[str, dict], n_seeds: int, output: str) -> None:
    variants = {}
    for name, options in configs.items():
        sigma = options.get('first_adapter_sigma', '')
        variants[name.replace('=', ':')] = (
            f'init/{name}',
            {'eps_distribution': options['first_adapter_init'], 'sigma': sigma},
        )
    # 对照组（A 的 TabM，±1）没有保存多样性，用 ⑦ 中同一配置的运行补上这一行
    control = exps.diversity_name('signs', 'indep', 'indep', 'tuned')
    variants['tabm (C)'] = (control, {'eps_distribution': 'random-signs', 'sigma': ''})
    summary, overall = compare_with_controls(variants, args, n_seeds, {})
    report_comparison(output, args, summary, overall)
    candidates = [r for r in overall if r['model'] not in ('mlp', 'tabm (C)')]
    best = max(candidates, key=lambda r: r['val_improvement_pct'])
    print(f'按验证集，最佳初始化是 {best["model"]}（用于 \\resCBestInit；差距见上表）')


def summarize_diversity(args) -> None:
    compare_diversity(args, exps.DIVERSITY_CELLS, args.seeds or 5, 'diversity_2x2')
    if args.seeds is None:
        print(f'\n--- 关键配置，{N_SEEDS_KEY} 个种子 ---')
        compare_diversity(
            args, DIVERSITY_KEY, N_SEEDS_KEY, f'diversity_2x2_{N_SEEDS_KEY}seeds'
        )


def compare_diversity(args, cells: tuple, n_seeds: int, output: str) -> None:
    variants, fallbacks = {}, {}
    for cell in cells:
        r, batch, head, dropout = cell
        name = f'r:{r},batch:{batch},head:{head},dropout:{dropout}'
        extra = {'r_init': r, 'batches': batch, 'head_init': head, 'dropout': dropout}
        variants[name] = (exps.diversity_name(*cell), extra)
        if dropout == '0':
            # 调好的 dropout 本来就是 0 的数据集没有重复跑，用 dropout=tuned 的同一格
            fallbacks[name] = exps.diversity_name(r, batch, head, 'tuned')
    summary, overall = compare_with_controls(variants, args, n_seeds, fallbacks)
    report_comparison(output, args, summary, overall)

    # 环境核对：C 自己跑的 TabM 与 A 的 TabM 配置、种子都相同，指标应非常接近
    control = 'r:signs,batch:indep,head:indep,dropout:tuned'
    print('环境核对（同一配置和种子，C / A 的测试指标）：')
    for d in sorted({r['dataset'] for r in summary}):
        c, a = (
            next(r for r in summary if (r['model'], r['dataset']) == (m, d))
            for m in (control, 'tabm')
        )
        gap = abs(c['test_mean'] - a['test_mean'])
        flag = '' if gap <= max(a['test_std'], c['test_std']) else '   ← 差距超过 1 个标准差'
        print(f'  {d:18s}{c["test_mean"]:.4f} / {a["test_mean"]:.4f}{flag}')


def summarize_dynamics(args) -> None:
    n_seeds = min(args.seeds or exps.DYNAMICS_SEEDS, exps.DYNAMICS_SEEDS)
    rows, curves, missing = [], [], []
    for d in args.dataset_list:
        for k in (1, 32):
            lr = exps.select_dynamics_lr(args.root, d, k)
            if lr is None:
                missing.append(f'{d}, k={k}：学习率搜索未完成')
                continue
            for seed in range(n_seeds):
                output = args.root / exps.dynamics_name(k, lr) / d / f'0-evaluation/{seed}'
                if not (output / 'DONE').exists():
                    missing.append(str(output))
                    continue
                r = read(output / 'report.json')
                rows.append({
                    'dataset': d, 'k': k, 'lr': lr, 'seed': seed,
                    'lr_at_grid_edge': int(lr in (exps.DYNAMICS_LRS[0], exps.DYNAMICS_LRS[-1])),
                    'dead_ratio': r['dead_neurons']['dead_ratio'],
                    'dead_ratio_single_submodel':
                        r['dead_neurons']['dead_ratio_single_submodel'],
                    **{f'dead_ratio_layer{i}': x for i, x in
                       enumerate(r['dead_neurons']['dead_ratio_per_layer'], 1)},
                    'best_epoch': r['best_epoch'], 'n_epochs': r['n_completed_epochs'],
                    'val_score': r['metrics']['val']['score'],
                    'test_score': r['metrics']['test']['score'],
                })  # fmt: skip
                c = r['curves']
                if 'train_individual' in c:
                    curves += [
                        {'dataset': d, 'k': k, 'seed': seed, 'epoch': i + 1}
                        | {x: c[x][i] for x in c}
                        for i in range(len(c['val_score']))
                    ]
    if missing:
        print('以下结果缺失：', *missing, sep='\n  ')
        if not args.allow_missing:
            raise SystemExit('已停止。补跑后重试，或加 --allow-missing。')
    if not rows:
        raise SystemExit('没有可汇总的结果。')
    cm.write_csv(args.out / 'dead_neurons.csv', rows)
    if curves:
        cm.write_csv(args.out / 'curves.csv', curves)
    # 与论文 5.4 节一致：先在每个数据集内对种子取平均，再报告跨数据集的均值 ± 标准差
    print('死神经元比例（论文 5.4 节，46 个数据集：k=1 为 0.29 ± 0.17，k=32 为 0.14 ± 0.09）')
    complete = {d for d in args.dataset_list
                if all(any(r['dataset'] == d and r['k'] == k for r in rows) for k in (1, 32))}  # fmt: skip
    for k in (1, 32):
        x = [
            statistics.mean(r['dead_ratio'] for r in rows if (r['dataset'], r['k']) == (d, k))
            for d in sorted(complete)
        ]
        if x:
            print(f'  k={k:<3d}{statistics.mean(x):.2f} ± {statistics.pstdev(x):.2f}'
                  f'（{len(x)} 个数据集）')  # fmt: skip
    print(f'已写入 {args.out}/dead_neurons.csv 和 curves.csv')


def summarize_lr_batch(args) -> None:
    rows, best_rows, missing = [], [], []
    for d in args.dataset_list:
        if d not in exps.LR_BATCH_DATASETS:
            continue
        for k, multiplier in exps.LR_BATCH_CELLS:
            cell = []
            for lr in exps.LR_BATCH_LRS:
                path = args.root / exps.lr_batch_name(k, multiplier, lr) / d / '0-evaluation'
                n_seeds = min(args.seeds or 3, 3)
                outputs = [path / str(s) for s in range(n_seeds)]
                if not all((x / 'DONE').exists() for x in outputs):
                    missing.append(str(path))
                    continue
                reports = [read(x / 'report.json') for x in outputs]
                scores = {
                    part: [r['metrics'][part]['score'] for r in reports]
                    for part in ('val', 'test')
                }
                # 学习率过大时训练可能发散（预测为 NaN/Inf），这样的学习率不参与选择
                diverged = sum(x <= exps.lib.WORST_SCORE for x in scores['val'])
                config = reports[0]['config']
                cell.append({
                    'dataset': d, 'model': 'mlp' if k is None else 'tabm', 'k': k or 1,
                    'batch_multiplier': multiplier, 'batch_size': config['batch_size'],
                    'effective_batch_size': config['batch_size'] * (k or 1),
                    'lr': lr, 'n_seeds': n_seeds, 'n_diverged': diverged,
                    'val_score': statistics.mean(scores['val']) if not diverged else math.nan,
                    'val_score_std': cm.mean_std(scores['val'])[1] if not diverged else math.nan,
                    'test_score': statistics.mean(scores['test']) if not diverged else math.nan,
                })  # fmt: skip
            rows += cell
            valid = [r for r in cell if not math.isnan(r['val_score'])]
            if len(cell) == len(exps.LR_BATCH_LRS) and valid:
                best = max(valid, key=lambda r: r['val_score'])
                # 验证指标在最优值 1 个标准差以内的学习率范围：最优点的不确定性
                near = [r['lr'] for r in valid
                        if r['val_score'] >= best['val_score'] - best['val_score_std']]  # fmt: skip
                best_rows.append(best | {
                    'lr_near_best_min': min(near), 'lr_near_best_max': max(near),
                    'lr_at_grid_edge':
                        int(best['lr'] in (exps.LR_BATCH_LRS[0], exps.LR_BATCH_LRS[-1])),
                })  # fmt: skip
    if missing:
        print(f'{len(missing)} 个目录未完成，例如：', *missing[:5], sep='\n  ')
        if not args.allow_missing:
            raise SystemExit('已停止。补跑后重试，或加 --allow-missing。')
    if not rows:
        raise SystemExit('没有可汇总的结果。')
    cm.write_csv(args.out / 'lr_batch.csv', rows)
    if best_rows:
        cm.write_csv(args.out / 'lr_batch_best.csv', best_rows)
        for r in best_rows:
            name = 'MLP' if r['model'] == 'mlp' else f'TabM k={r["k"]}'
            edge = '  ← 在网格边缘，最优值可能在网格之外' if r['lr_at_grid_edge'] else ''
            print(f'  {r["dataset"]:12s}{name:12s}批大小 {r["batch_multiplier"]:>2d}B'
                  f'  最优学习率 {r["lr"]:.1e}{edge}')  # fmt: skip
    print(f'已写入 {args.out}/lr_batch.csv 和 lr_batch_best.csv')


SUMMARIZERS = {
    5: summarize_ablation,
    6: summarize_init,
    7: summarize_diversity,
    8: summarize_dynamics,
    9: summarize_lr_batch,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--exp', type=int, nargs='+', choices=list(SUMMARIZERS))
    parser.add_argument('--datasets', default='common9', help='common9 或逗号分隔的名称')
    parser.add_argument('--seeds', type=int, help='默认 ⑤ 15、⑥⑦ 5（关键配置另有 15 个种子的表）、⑧⑨ 3')
    parser.add_argument('--allow-missing', action='store_true')
    parser.add_argument('--root', type=Path, default=exps.ROOT)
    parser.add_argument('--a-dir', type=Path)
    parser.add_argument('--out', type=Path, default=Path('../results/C'))
    args = parser.parse_args()
    if args.a_dir is None:
        candidates = [Path('exp/course/A'), Path('local/A')]
        args.a_dir = next((x for x in candidates if (x / 'tabm').is_dir()), None)
        if args.a_dir is None:
            raise SystemExit('找不到 A 的对照组结果，获取方法见 results/C/RUN.md 第 6 节。')
    args.dataset_list = (
        list(cm.COMMON_9) if args.datasets == 'common9' else args.datasets.split(',')
    )
    failed = []
    with tempfile.TemporaryDirectory() as tmp:
        args.tmp = Path(tmp)
        for exp in args.exp or list(SUMMARIZERS):
            print(f'\n===== 实验 {exp} =====', flush=True)
            try:
                SUMMARIZERS[exp](args)
            except SystemExit as err:  # 某个实验没跑完时，继续汇总其他实验
                print(err)
                failed.append(exp)
            except FileNotFoundError as err:
                print(f'尚未运行：{err}')
                failed.append(exp)
    if failed:
        raise SystemExit(f'\n未汇总的实验：{failed}')


if __name__ == '__main__':
    main()
