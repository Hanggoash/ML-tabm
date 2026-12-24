"""第十轮试点：没标签的样本能不能帮助训练。在 semi/paper/ 目录下运行。

python semi_run.py smoke            每组跑 2 轮，检查能否跑通
python semi_run.py check            不加 [semi]、种子与第八轮起点相同，核对副本与原代码结果一致
python semi_run.py run              完整运行，已有 DONE 的跳过

数据划分用第八轮的起点（种子 s = 5-9，1000 条标签）；伪标签来自同一划分的起点模型。
训练用的随机种子改为 s + 100，这样伪标签组的初始化与起点模型不同；各组（包括对照）都相同。
"""

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

import tomli
import tomli_w

START = Path('../../repo_e/paper/exp/course/E/label/start').resolve()
DATASETS = (
    'california',
    'house',
    'diamond',
    'why/regression-num-medium-0-superconduct',
)
PRETRAIN = {'kind': 'pretrain', 'p': 0.3, 'steps': 20000, 'eval_every': 1000, 'patience': 3}
ARMS = {
    'pretrain': PRETRAIN,
    'base': None,
    'pseudo-all': {'kind': 'pseudo', 'rows': 'all'},
    'pseudo-low': {'kind': 'pseudo', 'rows': 'low'},
    'pseudo-high': {'kind': 'pseudo', 'rows': 'high'},
    'perturb': {'kind': 'perturb', 'p': 0.3, 'weight': 1.0},
}


def write_config(root: Path, arm: str, dataset: str, seed: int, mode: str) -> Path:
    source = START / dataset / '0-evaluation' / str(seed)
    config = tomli.loads(source.with_suffix('.toml').read_text())
    config['data']['split'] = source.with_suffix('.npz').as_posix()
    if mode != 'check':
        config['seed'] = seed + 100
    if mode == 'smoke':
        config['n_epochs'] = 2
    semi = ARMS[arm]
    if semi is not None:
        semi = dict(semi)
        if semi['kind'] == 'pseudo':
            semi['teacher'] = (source / 'head_predictions.npz').as_posix()
        if mode == 'smoke' and semi['kind'] == 'pretrain':
            semi |= {'steps': 600, 'eval_every': 200}
        config['semi'] = semi
    path = root / arm / dataset / f'{seed}.toml'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(tomli_w.dumps(config))
    return path


def main() -> None:
    mode = sys.argv[1]
    root = Path('exp') / {'smoke': 'semi_smoke', 'check': 'semi_check', 'run': 'semi'}[mode]
    seeds = range(5, 10) if mode == 'run' else (5,)
    arms = ['base'] if mode == 'check' else list(ARMS)
    datasets = DATASETS[:1] + DATASETS[2:3] if mode == 'check' else DATASETS
    jobs = [(a, d, s) for a in arms for d in datasets for s in seeds]
    jobs = [x for x in jobs if not (root / x[0] / x[1] / str(x[2]) / 'DONE').exists()]
    gpus: Queue = Queue()
    for _ in range(int(os.environ.get('JOBS', 6))):
        for gpu in (0, 1):
            gpus.put(gpu)
    start = time.time()

    def execute(job: tuple) -> str:
        path = write_config(root, *job, mode)
        gpu, t = gpus.get(), time.time()
        try:
            with open(path.with_suffix('.log'), 'w') as log:
                code = subprocess.run(
                    [sys.executable, '-s', 'bin/model.py', str(path), '--force'],
                    env=os.environ | {'CUDA_VISIBLE_DEVICES': str(gpu)},
                    stdout=log,
                    stderr=subprocess.STDOUT,
                ).returncode
        finally:
            gpus.put(gpu)
        state = '完成' if code == 0 else '失败'
        line = f'{(time.time() - start) / 60:5.1f} 分钟 {state} {job} 用时 {time.time() - t:.0f} 秒'
        print(line, flush=True)
        return state

    print(f'待跑 {len(jobs)} 次', flush=True)
    with ThreadPoolExecutor(gpus.qsize()) as executor:
        states = list(executor.map(execute, jobs))
    print(f'全部结束，失败 {states.count("失败")} 次', flush=True)


if __name__ == '__main__':
    main()
