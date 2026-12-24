"""生成“改变 D 的系数”实验的配置。在 paper/ 目录下运行，只写 .toml。

python ../results/E/scripts/make_d_weight.py --seeds 0 1 2 3 4
python ../results/E/scripts/make_d_weight.py --seeds 0 1 2 3 4 --weights 8 --datasets house

训练损失为 L_col + d_weight * D，从第一步起固定不变。除 d_weight 和日志选项外，
配置与 exp/course/E/grad-analysis 中同种子的 TabM（共享批次）相同。
d_weight = 1 即该对照组，d_weight = 0 即 exp/course/E/drop-d/from-start/all。
"""

import argparse
from pathlib import Path

import tomli
import tomli_w

ROOT = Path('exp/course/E')
BASELINE = ROOT / 'grad-analysis' / 'tabm-sharetrainingbatches'
DATASETS = (
    'california',
    'house',
    'diamond',
    'higgs-small',
    'why/regression-num-medium-0-superconduct',
    'why/classif-num-large-0-jannis',
)
WEIGHTS = (0.25, 0.5, 2.0, 4.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--weights', type=float, nargs='+', default=WEIGHTS)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=DATASETS)
    args = parser.parse_args()
    for dataset in args.datasets:
        for seed in args.seeds:
            path = Path(dataset) / '0-evaluation' / f'{seed}.toml'
            config = tomli.loads((BASELINE / path).read_text())
            config['d_log'] = {'epochs_only': True, 'snapshot_epochs': []}
            for weight in args.weights:
                config['d_weight'] = weight
                out = ROOT / 'd-weight' / f'{weight:g}' / path
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(tomli_w.dumps(config))
                print(out)


if __name__ == '__main__':
    main()
