"""Convert TabReD datasets downloaded with the current `tabred` tool to the TabM format.

The official `tools/prepare_tabred.py` expects the old TabReD layout
(`X_num.npy`, `Y.npy`, `split-default/train_idx.npy`, info.json with `task_type`).
The current `tabred` package (e.g. 0.1.2, `tabred download ... --output-path <dir>`)
produces a different layout:

    <src>/<dataset>/
        info.json            {"task": {"type": "regression", "score": "rmse"}}
        x_num.npy  x_bin.npy  x_cat.npy  x_meta.npy  y.npy
        splits/<split>/{train,val,test}.npy

This script writes the layout that `lib/data.py` reads, i.e. the same layout as the
other datasets in `data/` (e.g. `data/california`):

    <dst>/<dataset>/
        info.json            {"task_type": ..., "score": ..., sizes, feature counts}
        X_num_{train,val,test}.npy  X_bin_*.npy  X_cat_*.npy  Y_*.npy  READY

`x_meta` (timestamps etc.) is not a feature and is skipped, as in `prepare_tabred.py`.

Usage (run from `paper/`):

    python tools/convert_tabred.py <tabred download dir> data
    python tools/convert_tabred.py <src> data --datasets sberbank-housing ecom-offers
    python tools/convert_tabred.py <src> data --split random-0   # -> data/<name>--random-0

Only numpy is required.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

PARTS = ('train', 'val', 'test')
# x_* / y in the TabReD download -> prefix in the TabM layout.
KEYS = {'x_num': 'X_num', 'x_bin': 'X_bin', 'x_cat': 'X_cat', 'y': 'Y'}

# Table 5 of the TabM paper: (#train, #val, #test, #num, #bin, #cat).
# Used only for sanity checks of the default split.
# NOTE: for weather, the paper prints #train = 106764 (the same as Black Friday in
# Table 4), which looks like a typo: the official reports in exp/*/tabred/weather have
# epoch_size = 333 = ceil(340596 / 1024), i.e. the authors used 340596 objects.
PAPER_TABLE_5 = {
    'sberbank-housing': (18847, 4827, 4647, 365, 17, 10),
    'ecom-offers': (109341, 24261, 26455, 113, 6, 0),
    'maps-routing': (160019, 59975, 59951, 984, 0, 2),
    'homesite-insurance': (224320, 20138, 16295, 253, 23, 23),
    'cooking-time': (227087, 51251, 41648, 186, 3, 3),
    'homecredit-default': (267645, 58018, 56001, 612, 2, 82),
    'delivery-eta': (279415, 34174, 36927, 221, 1, 1),
    'weather': (340596, 42359, 40840, 100, 3, 0),
}


def convert_one(src: Path, dst_root: Path, split: str, force: bool) -> None:
    name = src.name
    dst = dst_root / (name if split == 'default' else f'{name}--{split}')
    print(f'>>> {name} [{split}] -> {dst}')
    if dst.exists():
        if not force:
            raise FileExistsError(f'{dst} exists. Use --force to overwrite.')
        shutil.rmtree(dst)

    src_info = json.loads((src / 'info.json').read_text())
    task = src_info['task']
    split_dir = src / 'splits' / split
    if not split_dir.exists():
        raise FileNotFoundError(f'Split not found: {split_dir}')
    idx = {part: np.load(split_dir / f'{part}.npy') for part in PARTS}

    tmp = dst.with_name(dst.name + '.tmp')
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    n_features = {}
    for key, prefix in KEYS.items():
        path = src / f'{key}.npy'
        if not path.exists():
            n_features[key] = 0
            continue
        x = np.load(path, mmap_mode='r')
        if key != 'y':
            n_features[key] = x.shape[1]
        if key == 'y' and task['type'] == 'regression':
            x = x.astype(np.float32)  # lib/data.py requires float32 regression labels.
        for part in PARTS:
            np.save(tmp / f'{prefix}_{part}.npy', np.ascontiguousarray(x[idx[part]]))
        print(f'    {key}{tuple(x.shape)} {x.dtype}')

    info = {
        'name': name,
        'id': f'{name}--{split}',
        'task_type': task['type'],
        'score': task['score'],
        'n_num_features': n_features['x_num'],
        'n_bin_features': n_features['x_bin'],
        'n_cat_features': n_features['x_cat'],
        **{f'{part}_size': int(len(idx[part])) for part in PARTS},
        'source': 'converted by tools/convert_tabred.py from the tabred download',
    }
    (tmp / 'info.json').write_text(json.dumps(info, indent=4) + '\n')
    (tmp / 'READY').touch()
    tmp.rename(dst)

    if split == 'default' and name in PAPER_TABLE_5:
        got = (
            *(info[f'{part}_size'] for part in PARTS),
            info['n_num_features'],
            info['n_bin_features'],
            info['n_cat_features'],
        )
        if got != PAPER_TABLE_5[name]:
            print(f'    WARNING: sizes differ from the paper: {got} vs {PAPER_TABLE_5[name]}')
        else:
            print('    OK: sizes match the ones used in the paper')
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('src', type=Path, help='Directory produced by `tabred download`.')
    parser.add_argument('dst', type=Path, help='Data directory of TabM, usually `data`.')
    parser.add_argument('--datasets', nargs='*', help='Subset of datasets (default: all).')
    parser.add_argument('--split', default='default', help='TabReD split (default: default).')
    parser.add_argument('--force', action='store_true', help='Overwrite existing outputs.')
    args = parser.parse_args()

    sources = sorted(p for p in args.src.iterdir() if (p / 'info.json').exists())
    if args.datasets:
        missing = set(args.datasets) - {p.name for p in sources}
        if missing:
            raise FileNotFoundError(f'Not found in {args.src}: {sorted(missing)}')
        sources = [p for p in sources if p.name in args.datasets]
    args.dst.mkdir(parents=True, exist_ok=True)
    for src in sources:
        convert_one(src, args.dst, args.split, args.force)


if __name__ == '__main__':
    main()
