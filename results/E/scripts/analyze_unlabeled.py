"""汇总没标签样本的几组实验：试点、两步训练、其他三种做法。不需要 GPU。

在 paper/ 目录下运行：
python ../results/E/scripts/analyze_unlabeled.py --pilot <试点输出> \
    --two-stage ../results/E/label/two_stage.json --semi <其他做法输出> --out ../results/E/label/unlabeled.csv

每行一次训练。base_ 开头的两列是同一数据划分的对照：试点和两步训练是只用 1000 条标签的
起点模型，其他三种做法是换了训练种子的起点模型，random-2000 和 d-2000 是正式实验的起点。

joint-w             从头训练，损失为有标签样本的 L_ind 加没标签样本的 D 乘 w
labeled-4           不用没标签的样本，在有标签样本上多加 4 倍的 D
pilot-*-2000        试点：加 1000 条标签，按随机、D 最大、按 D 抽样、预测值最大选
two-stage-*         先训练起点模型，再训练第二步，取第 1000 步；-val 为按验证集选步数
pseudo-*            伪标签：全部没标签样本，或起点模型 D 最小、最大的一半
perturb、pretrain   扰动特征后减小 D；先用特征预训练
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

DATASETS = {
    'california': 'california',
    'house': 'house',
    'diamond': 'diamond',
    'superconduct': 'why/regression-num-medium-0-superconduct',
}
LABEL = Path('exp/course/E/label')
PILOT = {
    'joint-1': 'semi1',
    'joint-4': 'semi4',
    'joint-16': 'semi16',
    'labeled-4': 'lab4',
    'pilot-random-2000': 'al-random',
    'pilot-d-2000': 'al-topD',
    'pilot-d-sample-2000': 'al-probD',
    'pilot-value-2000': 'al-topvalue',
}
TWO_STAGE = ('D', 'D-new', 'D-lr0.01', 'L+4D', 'L')
SEMI = ('pseudo-all', 'pseudo-low', 'pseudo-high', 'perturb', 'pretrain')


def score(folder: Path, dataset: str) -> tuple[float, float]:
    """官方测试集上的 RMSE 和平均 D。试点把没标签的样本接在测试集后面，这里去掉。"""
    y = np.load(Path('data') / Path(DATASETS[dataset]).name / 'Y_test.npy').astype('float64')
    heads = np.load(folder / 'head_predictions.npz')['test'][: len(y)].astype('float64')
    return float(np.sqrt(((heads.mean(1) - y) ** 2).mean())), float(heads.var(1).mean())


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ('--pilot', '--two-stage', '--semi', '--out'):
        parser.add_argument(name, type=Path, required=True)
    args = parser.parse_args()
    two_stage = {
        (x['variant'], x['dataset'], x['seed']): x['rows']
        for x in json.loads(args.two_stage.read_text())
    }
    rows = []

    def add(method: str, dataset: str, seed: int, run: tuple, base: tuple) -> None:
        rows.append((method, dataset, seed, *(f'{x:.8g}' for x in (*run, *base))))

    for dataset, path in DATASETS.items():
        for seed in range(5):
            base = score(args.pilot / 'base' / dataset / str(seed), dataset)
            for method, arm in PILOT.items():
                run = score(args.pilot / arm / dataset / str(seed), dataset)
                add(method, dataset, seed, run, base)
        for seed in range(5, 10):
            for variant in TWO_STAGE:
                steps = two_stage[variant, dataset, seed]
                best = min(steps, key=lambda x: x['val'])
                for suffix, x in (('', steps[-1]), ('-val', best)):
                    pair = ((r['test'], r['d_test']) for r in (x, steps[0]))
                    add(f'two-stage-{variant}{suffix}', dataset, seed, *pair)
            base = score(args.semi / 'base' / path / str(seed), dataset)
            for arm in SEMI:
                run = score(args.semi / arm / path / str(seed), dataset)
                add(arm, dataset, seed, run, base)
            folder = f'{path}/0-evaluation/{seed}'
            base = score(LABEL / 'start' / folder, dataset)
            for arm in ('random-2000', 'd-2000'):
                add(arm, dataset, seed, score(LABEL / arm / folder, dataset), base)
    order = {m: i for i, m in enumerate(dict.fromkeys(r[0] for r in rows))}
    rows.sort(key=lambda r: (order[r[0]], list(DATASETS).index(r[1]), r[2]))
    with args.out.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(
            ('method', 'dataset', 'seed', 'test_rmse', 'd_test', 'base_test_rmse', 'base_d_test')
        )
        writer.writerows(rows)


if __name__ == '__main__':
    main()
