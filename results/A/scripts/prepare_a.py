"""Generate Task A configs and check data before starting paid GPU work."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import shutil
import subprocess
import sys
from pathlib import Path
from verified_metadata_a import allows_metadata_mismatch

try:
    import tomllib
except ImportError:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / 'paper'
RESULTS = ROOT / 'results/A'
MODELS = ('mlp', 'tabm', 'mlp-piecewiselinear', 'tabm-mini-piecewiselinear')
ALL_MODELS = (*MODELS, 'tabm-mini')
EXCLUDED = {'microsoft', 'covtype2', 'weather'}
PRIORITY = (
    'churn', 'california', 'house', 'adult', 'diamond', 'otto', 'higgs-small',
    'sberbank-housing', 'ecom-offers',
)
MANIFEST = RESULTS / 'experiment_manifest.csv'


def require_branch_a():
    branch = subprocess.check_output(
        ['git', 'branch', '--show-current'], cwd=ROOT, text=True
    ).strip()
    if branch != 'A':
        raise RuntimeError(f'Expected branch A, got {branch!r}')


def load_config(path):
    return tomllib.loads(Path(path).read_text())


def write_csv(path, rows, fields):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def generate():
    require_branch_a()
    rows, missing, writes = [], [], []
    baseline = PAPER / 'exp/mlp'
    datasets = sorted(
        p.parent.parent.relative_to(baseline).as_posix()
        for p in baseline.rglob('0-evaluation/0.toml')
        if p.parent.parent.name not in EXCLUDED
    )
    for dataset in datasets:
        for model in MODELS:
            source = PAPER / 'exp' / model / dataset / '0-evaluation/0.toml'
            if not source.is_file():
                missing.append({'model': model, 'dataset_split': dataset,
                                'reason': 'Official 0-evaluation/0.toml is absent'})
                continue
            text = source.read_text()
            original = load_config(source)
            if 'head_selection' in original:
                raise RuntimeError(f'Unexpected existing head_selection: {source}')
            # Skip the optional post-training submodel selection, preserving training.
            prepared = 'head_selection = false\n\n' + text
            parsed = tomllib.loads(prepared)
            if {k: v for k, v in parsed.items() if k != 'head_selection'} != original:
                raise RuntimeError(f'Training configuration changed: {source}')
            target = PAPER / 'exp/course/A' / model / dataset / '0-evaluation/0.toml'
            if target.exists() and target.read_text() != prepared:
                raise RuntimeError(f'Refusing to overwrite modified config: {target}')
            writes.append((target, prepared))
            rows.append({
                'model': model, 'dataset_split': dataset,
                'data_directory': original['data']['path'],
                'phase': ('priority' if model in MODELS[:2]
                          and dataset.split('/')[-1] in PRIORITY else 'core'),
                'n_seeds': 15, 'source_config': source.relative_to(ROOT).as_posix(),
                'config': target.relative_to(ROOT).as_posix(),
                'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            })
    # Validate every destination before writing any configuration.
    for target, text in writes:
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_text(text)
    fields = list(rows[0])
    write_csv(MANIFEST, rows, fields)
    write_csv(RESULTS / 'missing_official_configs.csv', missing,
              ['model', 'dataset_split', 'reason'])
    data_rows = {}
    for row in rows:
        data_rows.setdefault(row['dataset_split'], {
            'dataset_split': row['dataset_split'],
            'data_directory': row['data_directory'],
            'required_labels': 'Y_train.npy;Y_val.npy;Y_test.npy',
            'required_metadata': 'info.json',
        })
    write_csv(RESULTS / 'dataset_checklist.csv', list(data_rows.values()),
              ['dataset_split', 'data_directory', 'required_labels', 'required_metadata'])
    print(f'Prepared {len(rows)} configurations / {len(data_rows)} dataset splits.')
    print(f'Priority: {sum(r["phase"] == "priority" for r in rows)} configs / 270 runs.')
    print(f'Known missing official configurations: {len(missing)}.')


def selected_rows(phase='core', datasets=None, models=None):
    if not MANIFEST.exists():
        raise RuntimeError('Run prepare_a.py generate first.')
    with MANIFEST.open() as stream:
        rows = list(csv.DictReader(stream))
    if phase == 'priority':
        rows = [r for r in rows if r['phase'] == 'priority']
    if datasets:
        wanted = set(datasets)
        found = {r['dataset_split'] for r in rows} | {
            r['dataset_split'].split('/')[-1] for r in rows}
        if wanted - found:
            raise RuntimeError(f'Unknown datasets for this phase: {sorted(wanted-found)}')
        rows = [r for r in rows if r['dataset_split'] in wanted
                or r['dataset_split'].split('/')[-1] in wanted]
    if models:
        if set(models) - set(ALL_MODELS):
            raise RuntimeError(f'Unknown model: {models}')
        rows = [r for r in rows if r['model'] in models]
    if not rows:
        raise RuntimeError('No configurations selected; check phase/models/datasets')
    return rows


def check_dataset(directory):
    import numpy as np

    info = json.loads((directory / 'info.json').read_text())
    task = info['task_type']
    if task not in ('regression', 'binclass', 'multiclass'):
        raise ValueError(f'Invalid task_type {task!r}')
    sizes, columns, train_labels = {}, {}, None
    for part in ('train', 'val', 'test'):
        y = np.load(directory / f'Y_{part}.npy', mmap_mode='r', allow_pickle=False)
        if y.ndim != 1 or not len(y) or not np.isfinite(y).all():
            raise ValueError(f'Invalid labels: Y_{part}.npy')
        allowed = ('float32', 'float64') if task == 'regression' else ('int64',)
        if str(y.dtype) not in allowed:
            raise ValueError(f'Y_{part}.npy dtype {y.dtype}; expected {allowed}')
        if part == 'train':
            train_labels = np.unique(y) if task != 'regression' else None
            if task == 'regression' and np.std(y) == 0:
                raise ValueError('Regression training labels have zero variance')
            if train_labels is not None:
                if len(train_labels) < 2 or not np.array_equal(
                    train_labels, np.arange(len(train_labels))
                ):
                    raise ValueError('Class labels must be consecutive integers from 0')
                if task == 'binclass' and len(train_labels) != 2:
                    raise ValueError('Binary classification must have two classes')
        elif train_labels is not None and not np.isin(y, train_labels).all():
            raise ValueError(f'Unknown class labels in {part}')
        sizes[part] = len(y)
        n_features = 0
        for prefix in ('X_num', 'X_bin', 'X_cat'):
            path = directory / f'{prefix}_{part}.npy'
            if not path.exists():
                if part == 'train':
                    columns[prefix] = 0
                elif columns[prefix]:
                    raise ValueError(f'Missing {path.name}')
                continue
            x = np.load(path, mmap_mode='r', allow_pickle=False)
            if x.ndim != 2 or len(x) != len(y):
                raise ValueError(f'Invalid shape: {path.name} {x.shape}')
            if part == 'train':
                columns[prefix] = x.shape[1]
            elif x.shape[1] != columns[prefix]:
                raise ValueError(f'Feature count differs in {path.name}')
            if prefix != 'X_cat' and x.dtype != np.float32:
                raise ValueError(f'{path.name} must use float32')
            if prefix == 'X_cat' and x.dtype.kind not in ('U', 'i'):
                raise ValueError(f'{path.name} must use Unicode strings or int32/int64')
            if prefix == 'X_cat' and x.dtype.kind == 'i' and x.dtype.itemsize not in (4, 8):
                raise ValueError(f'{path.name} must use int32/int64')
            if prefix != 'X_cat':
                for start in range(0, len(x), 8192):
                    if np.isinf(x[start:start+8192]).any():
                        raise ValueError(f'Infinite values in {path.name}')
            n_features += x.shape[1]
        if not n_features:
            raise ValueError('No feature matrices found')
        if (f'{part}_size' in info and info[f'{part}_size'] != len(y)
                and not allows_metadata_mismatch(directory, part, len(y), info[f'{part}_size'])):
            raise ValueError(f'Metadata size differs for {part}')
    return {'task_type': task, 'sizes': sizes, 'feature_columns': columns}


def check_gpu():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable: refusing to silently run on CPU')
    if not torch.__version__.startswith('2.7.1'):
        raise RuntimeError(f'Expected prepared torch 2.7.1, got {torch.__version__}')
    x = torch.randn(512, 512, device='cuda')
    with torch.autocast('cuda', dtype=torch.bfloat16):
        z = x @ x.T
    torch.cuda.synchronize()
    if not torch.isfinite(z).all():
        raise RuntimeError('CUDA matrix multiplication produced non-finite values')
    return {'torch': torch.__version__, 'cuda_runtime': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(0),
            'capability': torch.cuda.get_device_capability(0)}


def preflight(rows, gpu=False, min_free_gb=10.0):
    errors, data, environment = [], {}, {}
    for row in rows:
        source, config = ROOT / row['source_config'], ROOT / row['config']
        try:
            if hashlib.sha256(source.read_bytes()).hexdigest() != row['source_sha256']:
                raise ValueError('Official source configuration changed')
            expected = load_config(source) | {'head_selection': False}
            if load_config(config) != expected:
                raise ValueError('Prepared config differs from the official training config')
        except Exception as error:
            errors.append(f'{row["config"]}: {error}')
    for relative in sorted({r['data_directory'] for r in rows}):
        try:
            data[relative] = check_dataset(PAPER / relative)
        except Exception as error:
            errors.append(f'{relative}: {error}')
    free = shutil.disk_usage(PAPER).free / 1e9
    if free < min_free_gb:
        errors.append(f'Free disk {free:.1f} GB < minimum {min_free_gb:.1f} GB')
    if gpu:
        try:
            requirements = RESULTS / 'scripts/requirements-blackwell.txt'
            for line in requirements.read_text().splitlines():
                if not line or line.startswith('#'):
                    continue
                package, expected = line.split('==')
                version = importlib.metadata.version(package)
                if version != expected:
                    raise RuntimeError(f'{package}: {version}, expected {expected}')
            environment = check_gpu()
        except Exception as error:
            errors.append(f'Environment: {error}')
    report = {'ready': not errors, 'selected_configs': len(rows), 'datasets': data,
              'environment': environment, 'free_disk_gb': free, 'errors': errors,
              'note': 'Preparation checks only; no experimental metrics.'}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('generate')
    check = commands.add_parser('check')
    check.add_argument('--phase', choices=('priority', 'core'), default='priority')
    check.add_argument('--datasets', nargs='+')
    check.add_argument('--models', nargs='+')
    check.add_argument('--gpu', action='store_true')
    check.add_argument('--min-free-gb', type=float, default=10.0)
    args = parser.parse_args()
    require_branch_a()
    if args.command == 'generate':
        generate()
    else:
        report = preflight(selected_rows(args.phase, args.datasets, args.models),
                           args.gpu, args.min_free_gb)
        destination = RESULTS / 'preflight_report.json'
        destination.write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
        print(json.dumps(report, indent=2, ensure_ascii=False))
        raise SystemExit(0 if report['ready'] else 1)


if __name__ == '__main__':
    main()
