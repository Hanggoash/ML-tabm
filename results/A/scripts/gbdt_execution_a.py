"""Exact device adaptations and provenance checks for the authorized GBDT split."""
import copy
import hashlib
import json
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def execution_config(base, model, repository, device, gpu_ram_part=0.4):
    result = copy.deepcopy(base)
    if device == 'cpu':
        return result
    if device != 'gpu':
        raise ValueError('Expected cpu or gpu')
    if model == 'xgboost':
        if repository == 'tabr':
            result['model'].update(tree_method='gpu_hist', gpu_id=0)
        else:
            result['model'].update(tree_method='hist', device='cuda')
    elif model == 'catboost':
        if gpu_ram_part not in (0.4, 0.8):
            raise ValueError('Unexpected GPU memory allocation policy')
        result['model'].update(task_type='GPU', devices='0', gpu_ram_part=gpu_ram_part)
    elif model == 'lightgbm':
        result['model']['device_type'] = 'cuda'
    else:
        raise ValueError('The pinned LightGBM GPU backend is unavailable')
    return result


def report_matches(report, baseline, model):
    provenance = report.get('execution')
    if provenance is None:
        return report['config'] == baseline
    if provenance.get('schema') != 'gbdt-devices-v1':
        return False
    if provenance.get('base_config_sha256') != digest(baseline):
        return False
    repository, device = provenance.get('repository'), provenance.get('device')
    if repository not in ('tabr', 'tabred') or device not in ('cpu', 'gpu'):
        return False
    ram_part = report['config']['model'].get('gpu_ram_part', 0.4)
    expected = execution_config(baseline, model, repository, device, ram_part)
    if model == 'catboost' and device == 'gpu' and 'gpu_ram_part' not in report['config']['model']:
        # Preserve the first running GPU seeds started before the allocation cap.
        expected['model'].pop('gpu_ram_part')
    if report['config'] != expected or provenance.get('executed_config_sha256') != digest(expected):
        return False
    if 'xgboost_cpu_threads' in provenance or 'effective_config_sha256' in provenance:
        threads = provenance.get('xgboost_cpu_threads')
        if (model != 'xgboost' or repository != 'tabred' or device != 'cpu'
                or provenance.get('worker_id') not in ('primary', 'mini111')
                or type(threads) is not int or not 1 <= threads <= 4):
            return False
        expected['model']['n_jobs'] = threads
        return provenance.get('effective_config_sha256') == digest(expected)
    return True


def task_id(row, seed):
    return f'{row["model"]}/{row["dataset_split"]}/{seed}'


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    import os
    import tempfile
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
        pending = stream.name
    os.replace(pending, path)
