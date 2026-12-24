"""生成“去掉 D”实验的配置。在 paper/ 目录下运行，只写 .toml。

python ../results/E/scripts/make_drop_d.py --seeds 0 1
python ../results/E/scripts/make_drop_d.py --seeds 2 3 4 --params all

对照组是 exp/course/E/grad-analysis 中同种子的 TabM（共享批次）。
  from-start：从第一步起去掉 D，其余与对照组相同，使用官方早停。
  from-half ：从对照组最优轮的一半起去掉 D，之前与对照组完全相同；
              训练轮数与对照组的总轮数相同，不早停，检查点仍按验证集取最优。
all / shared / member 表示在哪些参数上去掉 D，见 lib/d_log.py。
"""

import argparse
import json
from pathlib import Path

import tomli
import tomli_w

ROOT = Path('exp/course/E')
BASELINE = ROOT / 'grad-analysis/tabm-sharetrainingbatches'
DATASETS = (
    'california',
    'house',
    'diamond',
    'higgs-small',
    'why/regression-num-medium-0-superconduct',
    'why/classif-num-large-0-jannis',
)


VARIANTS = (
    ('from-start', 'all'),
    ('from-start', 'shared'),
    ('from-start', 'member'),
    ('from-half', 'all'),
)


def make(dataset: str, seed: int, start: str, params: str) -> dict:
    path = BASELINE / dataset / '0-evaluation'
    config = tomli.loads((path / f'{seed}.toml').read_text())
    if start == 'from-start':
        return config | {'d_log': {}, 'drop_d': {'epoch': 0, 'params': params}}
    report = json.loads((path / str(seed) / 'report.json').read_text())
    best = report['best_step'] // report['epoch_size']
    total = best + config['patience']  # 对照组早停时的轮数
    return config | {
        'n_epochs': total,
        'patience': total,
        'd_log': {'snapshot_epochs': [best // 2, best, total]},
        'drop_d': {'epoch': best // 2, 'params': params},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--params', nargs='+', default=['all', 'shared', 'member'])
    args = parser.parse_args()
    for dataset in DATASETS:
        for start, params in VARIANTS:
            if params not in args.params:
                continue
            out = ROOT / 'drop-d' / start / params / dataset / '0-evaluation'
            out.mkdir(parents=True, exist_ok=True)
            for seed in args.seeds:
                config = make(dataset, seed, start, params)
                (out / f'{seed}.toml').write_text(tomli_w.dumps(config))
                print(out / f'{seed}.toml')


if __name__ == '__main__':
    main()
