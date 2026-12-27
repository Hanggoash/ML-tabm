"""用 D 挑选要标注的样本：生成配置，并按先后依赖训练。在 paper/ 目录下运行。

python ../results/E/scripts/run_label.py --gpus 0 1 --jobs 6
python ../results/E/scripts/run_label.py --gpus 0 1 --jobs 6 --smoke

第一条命令跑完全部实验，已有 DONE 的跳过；第二条每个数据集只训练 2 轮，检查能否跑通。

设定：官方训练集随机取 1000 条作为有标签的起点，其余当作没有标签；验证集随机取
500 条；测试集不变。网络结构、学习率等用官方 TabM（共享批次）的配置，只把
batch_size 改为 128、patience 改为 40，各组相同。

start          起点，1000 条标签
random-N       随机标到 N 条
d-N            用当前模型算 D，把 D 最大的样本补上标签，标到 N 条，再继续挑下一批
start-no-d     起点，但训练时去掉 D
no-d-2000      用 start-no-d 的 D 来挑，标到 2000 条
cover-2000     按特征挑离已有标签最远的样本（k-center），不用模型
value-2000     挑预测值最大的样本，排除“只是挑了数值大的”
error-2000     挑真实误差最大的样本；要先知道标签，实际做不到，只作参照
full           使用全部训练标签

除 start-no-d 外，训练都用官方损失 L_ind。
"""

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tomli
import tomli_w

OFFICIAL = Path('exp/tabm-sharetrainingbatches')
ROOT = Path('exp/course/E/label')
SMOKE_ROOT = Path('exp/check_label')
MAIN = (
    'california',
    'house',
    'diamond',
    'why/regression-num-medium-0-superconduct',
)
# 官方 benchmark 中训练集为 5000 到 110000 条的其余回归数据集，都用第 0 个划分
MORE = (
    'black-friday',
    'tabred/sberbank-housing',
    'why/regression-cat-large-0-nyc-taxi-green-dec-2016',
    'why/regression-cat-large-0-particulate-matter-ukair-2017',
    'why/regression-cat-medium-0-Brazilian_houses',
    'why/regression-cat-medium-0-OnlineNewsPopularity',
    'why/regression-cat-medium-0-house_sales',
    'why/regression-num-large-0-year',
    'why/regression-num-medium-0-Ailerons',
    'why/regression-num-medium-0-MiamiHousing2016',
    'why/regression-num-medium-0-cpu_act',
    'why/regression-num-medium-0-elevators',
    'why/regression-num-medium-0-fifa',
    'why/regression-num-medium-0-isolet',
    'why/regression-num-medium-0-medical_charges',
    'why/regression-num-medium-0-pol',
)
SEEDS = range(5, 10)  # 种子 0-4 用在试点里，正式实验换新的划分
N_START, N_VAL = 1000, 500
CURVE = (2000, 3000, 4000, 6000, 8000)
MORE_CURVE = (2000, 3000, 4000)  # MORE 里的数据集只做到 4000 条
# 随机组在 8000 条以后再加几个点，用来估计随机标要多少条才能追上
RANDOM_ONLY = {
    'california': (10000,),
    'house': (10000, 12000),
    'diamond': (12000, 16000, 24000),
}


@dataclass(frozen=True)
class Run:
    name: str
    dataset: str
    seed: int
    n: None | int  # 标签数，None 表示全部
    pick: str = 'random'
    source: 'None | Run' = None  # 用哪次训练得到的模型来挑
    d_weight: None | float = None

    def path(self, suffix: str) -> Path:
        folder = ROOT / self.name / self.dataset / '0-evaluation'
        return folder / f'{self.seed}{suffix}'

    def done(self) -> bool:
        return (self.path('') / 'DONE').exists()


def make_runs() -> list[Run]:
    curve, controls, more = [], [], []
    for dataset in MAIN + MORE:
        for seed in SEEDS:
            args = (dataset, seed)
            start = Run('start', *args, N_START)
            if dataset in MORE:
                more.append(start)
                source = start
                for n in MORE_CURVE:
                    source = Run(f'd-{n}', *args, n, 'd', source)
                    more += [source, Run(f'random-{n}', *args, n)]
                continue
            curve.append(start)
            source = start
            for n in CURVE:
                source = Run(f'd-{n}', *args, n, 'd', source)
                curve.append(source)
            curve.append(Run('full', *args, None))
            controls += [
                Run(f'random-{n}', *args, n)
                for n in CURVE + RANDOM_ONLY.get(dataset, ())
            ]
            no_d = Run('start-no-d', *args, N_START, d_weight=0.0)
            controls += [
                no_d,
                Run('no-d-2000', *args, 2000, 'd', no_d),
                Run('cover-2000', *args, 2000, 'cover', start),
                Run('error-2000', *args, 2000, 'error', start),
                Run('value-2000', *args, 2000, 'value', start),
            ]
    return curve + controls + more


def official_config(run: Run) -> dict:
    path = OFFICIAL / run.dataset / '0-evaluation' / f'{run.seed}.toml'
    return tomli.loads(path.read_text())


def k_center(run: Run, n: int) -> np.ndarray:
    """在模型的输入特征上，每次取离已有标签最远的样本，返回 pool 中的位置。"""
    sys.path.insert(0, '.')
    import lib.data

    assert run.source is not None
    data = official_config(run)['data'] | {'cache': False}
    dataset = lib.data.build_dataset(**data, split=run.source.path('.npz'))
    blocks = {part: [] for part in ('train', 'pool')}
    for key in ('x_num', 'x_bin', 'x_cat'):
        if key not in dataset:
            continue
        values = dataset[key]
        for part in blocks:
            if key == 'x_cat':
                # 两个样本的某个类别特征不同，对应的距离为 1
                for j in range(values['train'].shape[1]):
                    size = int(max(x[:, j].max() for x in values.values())) + 1
                    blocks[part].append(np.eye(size)[values[part][:, j]] / 2**0.5)
            else:
                blocks[part].append(values[part])
    train, pool = (np.column_stack(blocks[x]).astype('float32') for x in blocks)
    distance = np.full(len(pool), np.inf, 'float32')
    for x in train:
        distance = np.minimum(distance, ((pool - x) ** 2).sum(1))
    picked = []
    for _ in range(n):
        picked.append(int(distance.argmax()))
        distance = np.minimum(distance, ((pool - pool[picked[-1]]) ** 2).sum(1))
    return np.array(picked)


def labeled_rows(run: Run) -> np.ndarray:
    """有标签样本在官方训练集中的行号。"""
    y = np.load(Path(official_config(run)['data']['path']) / 'Y_train.npy')
    if run.pick == 'random':
        # 同一个种子下，标签多的一组包含标签少的一组
        return np.random.default_rng(1000 + run.seed).permutation(len(y))[: run.n]

    assert run.source is not None and run.n is not None
    labeled = np.load(run.source.path('.npz'))['train']
    pool = np.setdiff1d(np.arange(len(y)), labeled)  # 与 lib.data.take_split 一致
    n = run.n - len(labeled)
    if run.pick == 'cover':
        picked = k_center(run, n)
    else:
        heads = np.load(run.source.path('') / 'head_predictions.npz')['pool']
        heads = heads.astype('float64')
        assert len(heads) == len(pool)
        score = {
            'd': lambda: heads.var(1),
            'value': lambda: heads.mean(1),
            'error': lambda: np.abs(heads.mean(1) - y[pool]),
        }[run.pick]()
        picked = np.argsort(-score, kind='stable')[:n]
    assert len(set(picked.tolist())) == n
    return np.concatenate([labeled, pool[picked]])


def write_config(run: Run, smoke: bool) -> None:
    config = official_config(run)
    n_val = len(np.load(Path(config['data']['path']) / 'Y_val.npy'))
    val = np.random.default_rng(2000 + run.seed).permutation(n_val)[:N_VAL]
    split = run.path('.npz')
    split.parent.mkdir(parents=True, exist_ok=True)
    np.savez(split, train=labeled_rows(run), val=val)
    config |= {
        'batch_size': 128,
        'eval_batch_size': 4096,
        'patience': 40,
        'parameter_statistics': False,
        'head_selection': False,
        'd_log': {'epochs_only': True, 'snapshot_epochs': []},
    }
    if run.d_weight is not None:
        config['d_weight'] = run.d_weight
    if smoke:
        config['n_epochs'] = 2
    config['data'] |= {'cache': False, 'split': split.as_posix()}
    run.path('.toml').write_text(tomli_w.dumps(config))


def execute(run: Run, gpu: int, smoke: bool) -> None:
    write_config(run, smoke)
    with open(run.path('.log'), 'w') as log:
        subprocess.run(
            [sys.executable, '-s', 'bin/model.py', str(run.path('.toml')), '--force'],
            env=os.environ | {'CUDA_VISIBLE_DEVICES': str(gpu)},
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


def main() -> None:
    global ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', type=int, nargs='+', required=True)
    parser.add_argument('--jobs', type=int, required=True, help='每张卡的并行数')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    runs = make_runs()
    if args.smoke:
        ROOT = SMOKE_ROOT
        runs = [
            x for x in runs if x.seed == SEEDS[0] and x.n in (None, N_START, 2000)
        ]
    pending = [x for x in runs if not x.done()]
    print(f'共 {len(runs)} 次，待跑 {len(pending)} 次', flush=True)

    free = {gpu: args.jobs for gpu in args.gpus}
    running, failed, start = {}, 0, time.time()
    with ThreadPoolExecutor(sum(free.values())) as executor:
        while True:
            for run in list(pending):
                gpu = max(free, key=lambda x: free[x])
                if not free[gpu]:
                    break
                if run.source is None or run.source.done():
                    pending.remove(run)
                    free[gpu] -= 1
                    running[executor.submit(execute, run, gpu, args.smoke)] = run, gpu
            if not running:
                break
            for future in wait(running, return_when=FIRST_COMPLETED).done:
                run, gpu = running.pop(future)
                free[gpu] += 1
                error = future.exception()
                failed += error is not None
                print(
                    f'{(time.time() - start) / 60:6.1f} 分钟',
                    '完成' if error is None else f'失败（{error}）',
                    run.path(''),
                    flush=True,
                )
    print(f'失败 {failed} 次，因依赖失败没有跑 {len(pending)} 次', flush=True)


if __name__ == '__main__':
    main()
