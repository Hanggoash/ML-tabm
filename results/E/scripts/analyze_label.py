"""汇总“用 D 挑选要标注的样本”实验。在 paper/ 目录下运行，不需要 GPU。

python ../results/E/scripts/analyze_label.py --out ../results/E/label

runs.csv       每次训练的标签数、测试和验证 RMSE、测试平均绝对误差、各部分样本上的平均 D
summary.csv    同一标注量下各挑法相对随机挑选的变化（同种子配对）
saving.csv     达到同样误差，随机挑选需要多少标签（在随机组的平均曲线上插值）
picked.csv     被挑中的样本与全部未标注样本相比有什么不同
deciles.csv    测试样本按起点模型的 D 分成 10 组，补标签前后各组的平方误差
california_map.csv  california 种子 5 的未标注样本：位置、D 的平方根、真实误差、是否被挑中
"""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import tomli
from run_label import CURVE, MAIN, N_START, Run, make_runs


def rmse(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(((pred - y) ** 2).mean()))


def data_dir(run: Run) -> Path:
    return Path(tomli.loads(run.path('.toml').read_text())['data']['path'])


def heads(run: Run) -> dict[str, np.ndarray]:
    file = np.load(run.path('') / 'head_predictions.npz')
    return {k: file[k].astype('float64') for k in file.files}


def rank_correlation(x: np.ndarray, y: np.ndarray) -> float:
    rank = [np.argsort(np.argsort(v)).astype('float64') for v in (x, y)]
    return float(np.corrcoef(*rank)[0, 1])


def name(run: Run) -> str:
    return run.dataset.split('/')[-1]


def summarize_run(run: Run) -> dict:
    report = json.loads((run.path('') / 'report.json').read_text())
    pred = heads(run)
    y = np.load(data_dir(run) / 'Y_test.npy').astype('float64')
    test = rmse(pred['test'].mean(1), y)
    assert abs(test / report['metrics']['test']['rmse'] - 1) < 1e-5, run
    y_std = np.load(data_dir(run) / 'Y_train.npy').astype('float64').std()
    return {
        'arm': run.name,
        'dataset': name(run),
        'seed': run.seed,
        'n_labels': len(np.load(run.path('.npz'))['train']),
        'test_rmse': test,
        'test_mae': float(np.abs(pred['test'].mean(1) - y).mean()),
        'val_rmse': report['metrics']['val']['rmse'],
        'best_epoch': report['best_step'] // report['epoch_size'],
        # D 除以标签方差，便于跨数据集比较
        **{
            f'd_{part}': pred[part].var(1).mean() / y_std**2 if part in pred else ''
            for part in ('train', 'pool', 'test')
        },
    }


def describe_picks(run: Run) -> dict:
    """run 从 source 的未标注样本里挑了一批，看这批样本有什么特点。"""
    source = run.source
    y = np.load(data_dir(run) / 'Y_train.npy').astype('float64')
    labeled = np.load(source.path('.npz'))['train']
    pool = np.setdiff1d(np.arange(len(y)), labeled)
    picked = np.isin(pool, np.load(run.path('.npz'))['train'])
    pred = heads(source)
    error = np.abs(pred['pool'].mean(1) - y[pool])
    d = pred['pool'].var(1)
    return {
        'arm': run.name,
        'dataset': name(run),
        'seed': run.seed,
        'picked_share': picked.mean(),
        # 被挑中的样本占全部未标注样本平方误差的比例
        'squared_error_share': (error[picked] ** 2).sum() / (error**2).sum(),
        'error_ratio': error[picked].mean() / error.mean(),
        'corr_d_error': rank_correlation(d, error),
        'd_pool_over_train': d.mean() / pred['train'].var(1).mean(),
        'y_mean_shift': (y[pool][picked].mean() - y[pool].mean()) / y[pool].std(),
        'y_std_ratio': y[pool][picked].std() / y[pool].std(),
    }


def error_by_decile(run: Run) -> list[dict]:
    """补标签前后，测试误差主要在哪些样本上下降。分组用起点模型的 D。"""
    start = Run('start', run.dataset, run.seed, N_START)
    y = np.load(data_dir(run) / 'Y_test.npy').astype('float64')
    before = heads(start)['test']
    group = np.argsort(np.argsort(before.var(1), kind='stable')) * 10 // len(y)
    after = heads(run)['test'].mean(1)
    base = ((before.mean(1) - y) ** 2).sum()
    return [
        {
            'arm': run.name,
            'dataset': name(run),
            'seed': run.seed,
            'decile': i + 1,
            # 都除以起点模型在全部测试样本上的平方误差之和
            'before': ((before.mean(1) - y) ** 2)[group == i].sum() / base,
            'after': ((after - y) ** 2)[group == i].sum() / base,
        }
        for i in range(10)
    ]


def california_map(seed: int = 5) -> list[dict]:
    start = Run('start', 'california', seed, N_START)
    folder = data_dir(start)
    y = np.load(folder / 'Y_train.npy').astype('float64')
    pool = np.setdiff1d(np.arange(len(y)), np.load(start.path('.npz'))['train'])
    pred = heads(start)['pool']
    picked = {
        arm: np.isin(pool, np.load(Run(arm, 'california', seed, 2000).path('.npz'))['train'])
        for arm in ('d-2000', 'random-2000')
    }
    x = np.load(folder / 'X_num_train.npy')[pool]
    return [
        {
            'longitude': float(x[i, 7]),
            'latitude': float(x[i, 6]),
            'sqrt_d': float(pred[i].std()),
            'error': float(abs(pred[i].mean() - y[pool[i]])),
            'picked_by_d': int(picked['d-2000'][i]),
            'picked_at_random': int(picked['random-2000'][i]),
        }
        for i in range(len(pool))
    ]


def write(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(
            {k: f'{v:.6g}' if isinstance(v, float) else v for k, v in row.items()}
            for row in rows
        )
    print(path, len(rows))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=12)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    runs = [x for x in make_runs() if x.done()]
    picks = [x for x in runs if x.source is not None and x.source.name.startswith('start')]
    first = [x for x in runs if x.name.endswith('-2000')]
    with ProcessPoolExecutor(args.jobs) as executor:
        table = list(executor.map(summarize_run, runs, chunksize=4))
        picked = list(executor.map(describe_picks, picks, chunksize=4))
        deciles = sum(executor.map(error_by_decile, first, chunksize=4), [])
    write(args.out / 'runs.csv', table)
    write(args.out / 'picked.csv', picked)
    write(args.out / 'deciles.csv', deciles)
    write(args.out / 'california_map.csv', california_map())

    score = {(x['arm'], x['dataset'], x['seed']): x['test_rmse'] for x in table}
    datasets = list(dict.fromkeys(x['dataset'] for x in table))

    # >>> 与随机挑选比较
    summary = []
    for arm in sorted({x['arm'] for x in table}):
        if '-' not in arm or arm.startswith(('random', 'start')):
            continue
        n = arm.rsplit('-', 1)[1]
        for dataset in datasets:
            pairs = [
                (score[arm, dataset, s], score[f'random-{n}', dataset, s])
                for s in sorted({x['seed'] for x in table})
                if (arm, dataset, s) in score and (f'random-{n}', dataset, s) in score
            ]
            if pairs:
                a, b = np.array(pairs).T
                summary.append(
                    {
                        'arm': arm,
                        'dataset': dataset,
                        'n_seeds': len(a),
                        'rmse': a.mean(),
                        'rmse_random': b.mean(),
                        'change_percent': 100 * (a / b - 1).mean(),
                        'n_better': int((a < b).sum()),
                    }
                )
    write(args.out / 'summary.csv', summary)

    # >>> 省下的标签
    saving = []
    for path in MAIN:
        dataset = path.split('/')[-1]
        points = {}
        for x in table:
            if x['dataset'] == dataset and (
                x['arm'] in ('start', 'full') or x['arm'].startswith('random-')
            ):
                points.setdefault(x['n_labels'], []).append(x['test_rmse'])
        n = np.array(sorted(points), 'float64')
        curve = np.array([np.mean(points[int(i)]) for i in n])
        curve = np.minimum.accumulate(curve)
        for m in CURVE:
            values = [v for (a, d, _), v in score.items() if (a, d) == (f'd-{m}', dataset)]
            if not values:
                continue
            target = np.mean(values)
            reached = target >= curve[-1]
            need = (
                np.exp(np.interp(-np.log(target), -np.log(curve), np.log(n)))
                if reached
                else n[-1]
            )
            saving.append(
                {
                    'dataset': dataset,
                    'n_labels': m,
                    'rmse_d': target,
                    'random_needs': float(need),
                    'exceeds_full': int(not reached),
                    'saved_percent': 100 * (1 - m / need),
                }
            )
    if saving:
        write(args.out / 'saving.csv', saving)


if __name__ == '__main__':
    main()
