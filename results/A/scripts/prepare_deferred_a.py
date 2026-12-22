"""Prepare the Mercedes fallback and audited CPU GBDT experiments for Task A."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys

from prepare_a import ROOT, PAPER, RESULTS, MANIFEST, load_config, require_branch_a
sys.path.insert(0, str(PAPER / 'tools'))
from course_metrics import dataset_name, TABRED

GBDT = ('xgboost', 'lightgbm', 'catboost')


def atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.new')
    temporary.write_text(content)
    temporary.replace(path)


def csv_write(path, rows, fields=None):
    import io
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fields or list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, stream.getvalue())


def prepare_mercedes():
    rows = list(csv.DictReader(MANIFEST.open()))
    original_keys = {(r['model'], r['dataset_split']) for r in rows}
    fallback = []
    for base in rows:
        if base['model'] != 'mlp' or not base['dataset_split'].endswith('Mercedes_Benz_Greener_Manufacturing'):
            continue
        dataset = base['dataset_split']
        source = PAPER / 'exp/tabm-mini' / dataset / '0-evaluation/0.toml'
        target = PAPER / 'exp/course/A/tabm-mini' / dataset / '0-evaluation/0.toml'
        prepared = 'head_selection = false\n\n' + source.read_text()
        if target.exists() and target.read_text() != prepared:
            raise ValueError(f'Refusing to overwrite modified fallback: {target}')
        atomic(target, prepared)
        row = dict(base, model='tabm-mini', phase='core',
                   source_config=source.relative_to(ROOT).as_posix(),
                   config=target.relative_to(ROOT).as_posix(),
                   source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        fallback.append(row)
        if ('tabm-mini', dataset) not in original_keys:
            rows.append(row)
    if len(fallback) != 5:
        raise ValueError(f'Expected 5 Mercedes fallback configurations, found {len(fallback)}')
    csv_write(MANIFEST, rows)
    atomic(RESULTS / 'logs/mercedes_prepared.json', json.dumps({
        'status': 'prepared', 'configs': 5, 'n_seeds': 15, 'n_ensembles': 3,
        'core_configs': len(rows), 'rows': fallback,
        'note': 'Configuration preparation only; training joins the existing core queue.'
    }, indent=2) + '\n')
    return rows


def extract_reference(text):
    table, heads, rows = 0, [], []
    for line in text.splitlines():
        match = re.search(r'Table (18|19|20):', line)
        if match:
            table, heads = int(match[1]), []
        if not table:
            continue
        headings = [x[:-1].strip() for x in re.split(r'\s{2,}', line.strip())
                    if x.endswith(('↑', '↓'))]
        if len(headings) >= 2:
            heads = [h.replace(' ', '_') for h in headings[:2]]
        if not re.match(r'\s*(XGBoost|LightGBM|CatBoost)\s', line):
            continue
        values = list(re.finditer(r'(XGBoost|LightGBM|CatBoost)\s+([\d.]+)\s*±\s*([\d.]+|nan)', line))
        if len(heads) != 2 or len(values) < 2:
            raise ValueError(f'Cannot identify reference table row: {line}')
        for head, value in zip(heads, values[:2]):
            rows.append({'dataset': head, 'model': value[1].lower(), 'table': table,
                         'mean': float(value[2]), 'std': float(value[3])})
    if len(rows) != 138 or len({r['dataset'] for r in rows}) != 46:
        raise ValueError('Expected the 46 datasets × 3 GBDT models in tables 18–20')
    return rows


def choose_variant(repo, model, splits, reference):
    directories = [repo / 'exp' / (model + '_') / split for split in splits]
    variants = set.intersection(*[{p.parent.name for p in directory.glob('*/0.toml')
                                  if p.parent.name.endswith('evaluation')}
                                 for directory in directories])
    if all(any((directory / v / '0.toml').exists() for v in ('2-evaluation', 'default2-evaluation'))
           for directory in directories):
        variants.add('2-or-default2-evaluation')
    candidates = []
    for variant in sorted(variants):
        values, configurations, errors = [], [], []
        for directory in directories:
            actual_variant = variant
            if variant == '2-or-default2-evaluation':
                actual_variant = '2-evaluation' if (directory/'2-evaluation/0.toml').exists() else 'default2-evaluation'
            evaluation = directory / actual_variant
            reports = []
            for seed in range(15):
                path = evaluation / str(seed) / 'report.json'
                if not path.exists() or not path.with_name('DONE').exists():
                    errors.append(f'{path}: missing official seed')
                    continue
                report = json.loads(path.read_text())
                metrics = report['metrics']['test']
                metric = 'rmse' if 'rmse' in metrics else ('roc-auc' if reference['dataset'] in TABRED else 'accuracy')
                value = metrics.get(metric)
                if not isinstance(value, (int, float)) or not math.isfinite(value):
                    errors.append(f'{path}: invalid {metric}')
                    continue
                # TabM's house labels/table units are 1/10000 of the earlier TabR archive.
                values.append(value / (10000 if reference['dataset'] == 'house' else 1))
                reports.append(report)
            if reports:
                configurations.append((evaluation / '0.toml', reports[0]['config']))
        if not values:
            continue
        mean = statistics.mean(values)
        std = statistics.stdev(values) if len(values) > 1 else math.nan
        # Identification of a published configuration, never selection of new hyperparameters.
        matched_mean = values[0] if math.isnan(reference['std']) else mean
        matches = (abs(matched_mean - reference['mean']) <= .000051
                   and (math.isnan(reference['std']) or abs(std - reference['std']) <= .000051)
                   and (not errors or math.isnan(reference['std']))
                   and len(configurations) == len(splits))
        candidates.append({'variant': variant, 'mean': mean, 'std': std,
                           'n_reports': len(values), 'matches': matches,
                           'errors': errors, 'configurations': configurations})
    matched = [c for c in candidates if c['matches']]
    if not matched:
        raise ValueError(json.dumps({'reference': reference, 'candidates': [
            {k: v for k, v in c.items() if k != 'configurations'} for c in candidates]}, default=str))
    def priority(candidate):
        return ({'2-evaluation': 0, 'evaluation': 0, '0-evaluation': 0,
                 '2-or-default2-evaluation': 0, 'default2-evaluation': 1}.get(candidate['variant'], 10), candidate['variant'])
    selected = sorted(matched, key=priority)[0]
    return selected, [{k: v for k, v in c.items() if k != 'configurations'} for c in candidates]


def prepare_gbdt(core_rows, reference_path):
    import tomli_w
    references = extract_reference(reference_path.read_text())
    by_name = {}
    for row in core_rows:
        if row['model'] == 'mlp':
            by_name.setdefault(dataset_name(row['dataset_split'].split('/')[-1]), []).append(row)
    rows, audit, errors = [], [], []
    revisions = {}
    for name in ('tabr', 'tabred'):
        root = PAPER / 'local' / f'a-gbdt-{name}'
        revisions[name] = (subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
                           if (root/'.git').exists() else (root/'SOURCE_REVISION').read_text().strip())
    for reference in references:
        dataset, model = reference['dataset'], reference['model']
        if dataset not in by_name:
            continue
        bases = sorted(by_name[dataset], key=lambda r: r['dataset_split'])
        kind = 'tabred' if dataset in TABRED else 'tabr'
        repo = PAPER / 'local' / f'a-gbdt-{kind}'
        project = repo / 'paper' if kind == 'tabred' else repo
        splits = [r['dataset_split'].removeprefix('tabred/') for r in bases]
        try:
            selected, candidates = choose_variant(project, model, splits, reference)
        except ValueError as error:
            errors.append({'dataset': dataset, 'model': model, 'error': str(error)})
            continue
        audit.append(dict(reference, selected_variant=selected['variant'],
                          official_mean=selected['mean'], official_std=selected['std'],
                          official_reports=selected['n_reports'], candidates=candidates))
        for base, (source, original) in zip(bases, selected['configurations']):
            config = json.loads(json.dumps(original))
            config['seed'] = 0
            config['data']['path'] = base['data_directory']
            config['data']['cache'] = False
            changes = {'data.path': 'Task A prepared split arrays', 'data.cache': False}
            # CPU execution preserves all tuned statistical hyperparameters.
            if model == 'xgboost':
                config['model']['tree_method'] = 'hist'
                changes['model.tree_method'] = 'hist (CPU; official GPU results may differ)'
                if kind == 'tabred':
                    config['model']['device'] = 'cpu'
                    changes['model.device'] = 'cpu'
            if model == 'lightgbm':
                config['model']['device_type'] = 'cpu'
                changes['model.device_type'] = 'cpu'
            if model == 'catboost':
                config['model']['task_type'] = 'CPU'
                changes['model.task_type'] = 'CPU'
            # TOML has no null; official loaders decode this exact sentinel recursively.
            def sentinel(value):
                if value is None:
                    return '__null__'
                if isinstance(value, dict):
                    return {k: sentinel(v) for k, v in value.items()}
                if isinstance(value, list):
                    return [sentinel(v) for v in value]
                return value
            output = PAPER / 'exp/course/A' / model / base['dataset_split'] / '0-evaluation/0.toml'
            prepared = tomli_w.dumps(sentinel(config))
            if output.exists() and output.read_text() != prepared:
                raise ValueError(f'Refusing to overwrite modified GBDT configuration: {output}')
            atomic(output, prepared)
            rows.append({'model': model, 'dataset_split': base['dataset_split'],
                         'data_directory': base['data_directory'], 'n_seeds': 15, 'n_ensembles': 0,
                         'repository': kind, 'source_revision': revisions[kind],
                         'source_config': source.relative_to(ROOT).as_posix(),
                         'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                         'config': output.relative_to(ROOT).as_posix(),
                         'reference_table': reference['table'], 'reference_variant': selected['variant'],
                         'runtime_changes': json.dumps(changes, sort_keys=True)})
    csv_write(RESULTS / 'gbdt_manifest.csv', rows, ['model', 'dataset_split', 'data_directory',
        'n_seeds', 'n_ensembles', 'repository', 'source_revision', 'source_config', 'source_sha256',
        'config', 'reference_table', 'reference_variant', 'runtime_changes'])
    known_exception = (len(rows) == 246 and len(errors) == 1
                       and errors[0]['dataset'] == 'isolet' and errors[0]['model'] == 'catboost')
    atomic(RESULTS / 'logs/gbdt_reference_audit.json', json.dumps({
        'status': 'prepared' if len(rows) == 249 and not errors else ('prepared_with_exceptions' if known_exception else 'blocked'),
        'execution_ready': not errors or known_exception,
        'blocked_configs': [{'model': 'catboost', 'dataset_split': r['dataset_split'],
                             'reason': 'Public evaluated configurations do not match the paper to table precision'}
                            for r in by_name.get('isolet', [])] if known_exception else [],
        'selected_configs': len(rows), 'expected_configs': 249, 'n_seeds': 15,
        'source_revisions': revisions, 'reference_sha256': hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        'reference_tables': '18–20, published single-model mean and sample standard deviation',
        'audit': audit, 'errors': errors,
        'note': 'CPU GBDT configuration identification only; no new training metrics.'
    }, indent=2, ensure_ascii=False, allow_nan=True) + '\n')
    if errors:
        print(json.dumps(errors, ensure_ascii=False, indent=2))
    return rows, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=PAPER / 'local/a-next-preparation/reference.txt')
    parser.add_argument('--gbdt-only', action='store_true')
    args = parser.parse_args()
    require_branch_a()
    core = list(csv.DictReader(MANIFEST.open())) if args.gbdt_only else prepare_mercedes()
    rows, errors = prepare_gbdt(core, args.reference)
    print(f'Prepared {len(core)} core configurations and {len(rows)} CPU GBDT configurations.')
    known_exception = (len(rows) == 246 and len(errors) == 1
                       and errors[0]['dataset'] == 'isolet' and errors[0]['model'] == 'catboost')
    if (errors or len(rows) != 249) and not known_exception:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
