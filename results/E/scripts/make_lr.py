"""生成学习率对照实验的配置。在 paper/ 目录下运行，只写 .toml。

python ../results/E/scripts/make_lr.py --seeds 0 1 2

训练损失为 L_col + d_weight * D，d_weight 取 0（去掉 D）和 1（官方的 L_ind），
学习率取官方的 1/2 和 1/4，其余设置与 exp/course/E/grad-analysis 中同种子的
TabM（共享批次）相同。官方学习率下的两组已有结果：
d_weight = 0 即 exp/course/E/drop-d/from-start/all，d_weight = 1 即 grad-analysis。
"""

import argparse
from pathlib import Path

import tomli
import tomli_w
from make_d_weight import BASELINE, DATASETS, ROOT

WEIGHTS = (0.0, 1.0)
LR_SCALES = (0.5, 0.25)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    args = parser.parse_args()
    for dataset in DATASETS:
        for seed in args.seeds:
            path = Path(dataset) / '0-evaluation' / f'{seed}.toml'
            for weight in WEIGHTS:
                for scale in LR_SCALES:
                    config = tomli.loads((BASELINE / path).read_text())
                    config['d_log'] = {'epochs_only': True, 'snapshot_epochs': []}
                    config['d_weight'] = weight
                    config['optimizer']['lr'] *= scale
                    out = ROOT / 'lr' / f'd-weight-{weight:g}' / f'{scale:g}' / path
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_text(tomli_w.dumps(config))
                    print(out)


if __name__ == '__main__':
    main()
