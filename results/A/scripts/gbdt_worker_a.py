"""Run pinned, official GBDT functions on existing Task A split arrays, on CPU."""
import argparse
import copy
import importlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / 'paper'


def decode_nulls(value):
    if isinstance(value, dict):
        return {k: decode_nulls(v) for k, v in value.items()}
    if isinstance(value, list):
        return [decode_nulls(v) for v in value]
    return None if value == '__null__' else value


def configure_project(kind):
    project = PAPER / 'local' / f'a-gbdt-{kind}'
    if kind == 'tabred':
        project = project / 'paper'
    os.environ['PROJECT_DIR'] = str(project)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.path.insert(0, str(project))
    os.chdir(PAPER)
    import lib
    lib.configure_libraries()
    # Cache arguments and data never share the deep-model dataset cache.
    cache = PAPER / 'local/a-gbdt-cache' / kind
    cache.mkdir(parents=True, exist_ok=True)
    lib.CACHE_DIR = cache
    if kind == 'tabr':
        lib.env.CACHE_DIR = cache
    else:
        lib.util.CACHE_DIR = cache
        install_split_reader(lib)
    return lib


def install_split_reader(lib):
    """Replace storage loading only, preserving the official transformation functions."""
    import numpy as np
    data_module = lib.data

    def path_and_info(path):
        path = Path(lib.get_path(path)).resolve()
        if not path.is_relative_to((PAPER/'data').resolve()):
            raise ValueError('GBDT input must be Task A prepared data')
        return path, json.loads((path/'info.json').read_text())

    def task_from_dir(cls, path, split='default'):
        if split != 'default':
            raise ValueError('Only the verified default split is supported')
        path, info = path_and_info(path)
        type_ = lib.TaskType(info['task_type'])
        score = lib.Score(info.get('score') or ('rmse' if type_ == lib.TaskType.REGRESSION else 'accuracy'))
        labels = {part: np.load(path/f'Y_{part}.npy', allow_pickle=False)
                  for part in ('train', 'val', 'test')}
        return cls(labels, type_, score)

    def load_data(path, split='default'):
        if split != 'default':
            raise ValueError('Only the verified default split is supported')
        path, _ = path_and_info(path)
        return {key.lower(): {part: np.load(path/f'{key}_{part}.npy', allow_pickle=False)
                             for part in ('train', 'val', 'test')}
                for key in ('X_num', 'X_bin', 'X_cat', 'Y')
                if (path/f'{key}_train.npy').exists()}

    data_module.Task.from_dir = classmethod(task_from_dir)
    data_module.load_data = load_data


def valid_output(evaluation, seed, expected):
    output = evaluation / str(seed)
    if not (output/'DONE').exists():
        return False
    for name in ('report.json', 'predictions.npz'):
        if not (output/name).is_file():
            raise ValueError(f'Completed GBDT output lacks {name}: {output}')
    report = json.loads((output/'report.json').read_text())
    if report['config'] != expected:
        raise ValueError(f'Completed GBDT configuration differs: {output}')
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=('xgboost', 'lightgbm', 'catboost'))
    parser.add_argument('repository', choices=('tabr', 'tabred'))
    parser.add_argument('evaluation', type=Path)
    parser.add_argument('--seeds', type=int, default=15)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.seeds <= 15:
        raise ValueError('Use 1–15 seeds')
    evaluation = args.evaluation.resolve()
    if not evaluation.is_relative_to(PAPER/'exp/course/A'):
        raise ValueError('GBDT output must remain in course/A')
    lib = configure_project(args.repository)
    module = importlib.import_module(f'bin.{args.model}_')
    config = lib.load_config(evaluation/'0')
    # lib.start/finish must not update the external repositories' exp index.
    lib.backup_output = lambda output: None
    if args.repository == 'tabr':
        lib.util.backup_output = lambda output: None
    else:
        lib.util.backup_output = lambda output: None
    for seed in range(args.seeds):
        expected = copy.deepcopy(config)
        expected['seed'] = seed
        output = evaluation / str(seed)
        if args.smoke:
            expected['model']['iterations' if args.model == 'catboost' else 'n_estimators'] = 8
            for section in ('model', 'fit'):
                for key in ('early_stopping_rounds', 'stopping_rounds'):
                    if key in expected[section]:
                        expected[section][key] = 2
            output = PAPER/'exp/course/A/preparation-smoke'/args.repository/args.model/evaluation.parent.name/'trial'/str(seed)
            if valid_output(output.parent,seed,expected):
                print(f'reused smoke: {args.repository} {args.model}',flush=True)
                continue
        elif valid_output(evaluation, seed, expected):
            print(f'reused: {args.model} {evaluation} seed={seed}', flush=True)
            continue
        if output.exists():
            raise ValueError(f'Incomplete output retained for inspection; refusing overwrite: {output}')
        output.parent.mkdir(parents=True, exist_ok=True)
        # Execute directly, avoiding evaluate.py's automatic deletion of incomplete outputs.
        report = module.main(copy.deepcopy(expected), output)
        if report is None or report['config'] != expected:
            raise ValueError('Official GBDT report changed the prepared configuration')
        for part in ('val', 'test'):
            if (not isinstance(report['metrics'][part].get('score'), (int, float))
                    or not math.isfinite(report['metrics'][part]['score'])
                    or not {'rmse','accuracy'} & report['metrics'][part].keys()):
                raise ValueError('GBDT report is missing validation/test score')
        print(f'completed: {args.model} {evaluation} seed={seed}', flush=True)


if __name__ == '__main__':
    main()
