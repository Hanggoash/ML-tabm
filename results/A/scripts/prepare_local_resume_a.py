"""Preserve the final GPU snapshot and prepare only its missing seeds for Mac CPU."""
import argparse
import collections
import copy
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess

from gbdt_execution_a import atomic_json, report_matches, task_id
from gbdt_worker_a import decode_nulls
from prepare_a import load_config

ROOT = Path(__file__).resolve().parents[3]
STORAGE = Path('/Volumes/Jason512/TabM/ML-tabm')
CANONICAL = Path('/Users/jason/Desktop/机器学习/大作业/ML-tabm')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def preserve_copy(source, target, originals):
    content = source.read_bytes()
    if target.is_file() and target.read_bytes() == content:
        return False
    if target.exists():
        old = originals / target.relative_to(ROOT)
        old.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target, old)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + '.local-resume.tmp')
    temporary.write_bytes(content)
    os.replace(temporary, target)
    return True


def prepare():
    if ROOT != Path('/Volumes/Jason512/TabM/ML-tabm-local-cpu'):
        raise RuntimeError('Use the dedicated external-disk source checkout')
    if subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip() != 'A':
        raise RuntimeError('Expected A')
    stage = ROOT / 'paper/local/a-local-runner'
    stage.mkdir(parents=True, exist_ok=True)
    if (stage / 'prepared.json').exists():
        raise RuntimeError('Preparation already completed; do not replace a running plan')
    for relative in ('paper/data', 'paper/local/a-gbdt-tabr', 'paper/local/a-gbdt-tabred',
                     'paper/local/a-gbdt-tabr-env', 'paper/local/a-gbdt-tabred-env'):
        source, target = STORAGE / relative, ROOT / relative
        if not source.exists():
            raise RuntimeError(f'Missing external data/environment: {source}')
        if target.exists() or target.is_symlink():
            if target.resolve() != source.resolve():
                raise RuntimeError(f'Unexpected existing data link: {target}')
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(source, target_is_directory=True)
    import csv
    rows = list(csv.DictReader((ROOT / 'results/A/gbdt_manifest.csv').open()))
    if len(rows) != 246:
        raise RuntimeError('Expected 246 valid original configurations')
    cutoff_path = next(p for p in (ROOT / 'results/A/logs/gpu_final_unfinished_20261224-1200.json',
                                   STORAGE / 'results/A/logs/gpu_final_unfinished_20261224-1200.json',
                                   CANONICAL / 'results/A/logs/gpu_final_unfinished_20261224-1200.json') if p.is_file())
    cutoff = json.loads(cutoff_path.read_text())
    expected_missing = {f'{row["model"]}/{row["dataset_split"]}/{seed}'
                        for row in cutoff['unfinished'] for seed in row['unfinished_seeds']}
    snapshot = STORAGE / 'paper/local/a-full-result-backup/snapshot'
    receipt = json.loads((STORAGE / 'paper/local/a-full-result-backup/status.json').read_text())
    if receipt['state'] != 'completed_snapshot' or receipt['files_verified'] != 72395:
        raise RuntimeError('Final complete snapshot receipt is required')
    tasks, complete, missing = [], [], []
    device_counts, model_counts = collections.Counter(), collections.Counter()
    copied = 0
    for row in rows:
        if sha(ROOT / row['source_config']) != row['source_sha256']:
            raise RuntimeError('Pinned source changed: ' + row['source_config'])
        config = snapshot / row['config']
        base = decode_nulls(load_config(config))
        copied += preserve_copy(config, ROOT / row['config'], stage / 'checkout-originals')
        for seed in range(15):
            id_ = task_id(row, seed)
            directory = config.parent / str(seed)
            done = (directory / 'DONE').is_file()
            if done:
                report = json.loads((directory / 'report.json').read_text())
                if not report_matches(report, base | {'seed': seed}, row['model']):
                    raise RuntimeError('Preserved config/provenance mismatch: ' + id_)
                if not (directory / 'predictions.npz').is_file():
                    raise RuntimeError('Preserved predictions missing: ' + id_)
                if any(not math.isfinite(report['metrics'][part]['score']) for part in ('val', 'test')):
                    raise RuntimeError('Invalid preserved metric: ' + id_)
                for name in ('report.json', 'DONE'):
                    copied += preserve_copy(directory / name, (ROOT / row['config']).parent / str(seed) / name,
                                            stage / 'checkout-originals')
                device = report.get('execution', {}).get('device', 'cpu')
                complete.append(id_)
                model_counts[row['model']] += 1
                device_counts[device] += 1
            else:
                missing.append(id_)
                device = 'cpu'
                if ((ROOT / row['config']).parent / str(seed)).exists():
                    raise RuntimeError('Unfinished existing output needs inspection: ' + id_)
            tasks.append({'id': id_, 'row': row, 'seed': seed, 'device': device,
                          'status': 'preserved' if done else 'pending',
                          'reason': 'Preserved final snapshot' if done else 'User authorized local CPU continuation'})
    if len(complete) != 1679 or len(missing) != 2011 or set(missing) != expected_missing:
        raise RuntimeError('Local missing-seed set differs from the final GPU cutoff')
    validation = STORAGE / 'paper/local/a-hybrid/local-resume-validation-20261224'
    tests = json.loads((validation / 'status.json').read_text())
    data = json.loads((validation / 'data-verified.json').read_text())
    if len(tests['results']) != 6 or any(x['returncode'] for x in tests['results']) or data['mismatches']:
        raise RuntimeError('Pinned CPU backends and input data must pass validation')
    stamp = dt.datetime.now().astimezone().isoformat()
    plan = {'schema': 'gbdt-devices-v1', 'created_at': stamp, 'updated_at': stamp,
            'runtime': 'mac-cpu-after-gpu-cutoff', 'local_root': str(ROOT), 'cpu_workers': 1,
            'cpu_threads': 4, 'memory_reserve_gib': 3, 'disk_reserve_gib': 10,
            'optional_gpu_experiments': False, 'completed_seed_ids': complete,
            'initial_remaining_seed_ids': missing, 'completed_counts': dict(model_counts),
            'preserved_device_counts': dict(device_counts), 'source_snapshot': str(snapshot),
            'source_head': receipt['source_head'], 'tasks': tasks,
            'note': 'CPU continuation authorized after the rental. Preserve all completed CPU/GPU results; no server dependency.'}
    atomic_json(ROOT / 'results/A/gbdt_local_execution_plan.json', plan)
    policy = {'updated_at': stamp, 'execution_root': str(ROOT), 'storage_root': '/Volumes/Jason512/TabM',
              'device': 'cpu', 'optional_experiments': False, 'server_required': False,
              'cpu_workers': 1, 'cpu_threads': 4, 'source_commit_interval_seconds': 3600,
              'github_milestone_interval_seconds': 21600}
    atomic_json(ROOT / 'results/A/logs/gbdt_local_runtime_policy.json', policy)
    evidence = {'checked_at': stamp, 'completed_seeds_preserved': len(complete), 'pending_seeds': len(missing),
                'completed_counts': dict(model_counts), 'preserved_device_counts': dict(device_counts),
                'configs_verified': len(rows), 'cutoff_missing_set_identical': True,
                'copied_small_artifacts': copied, 'snapshot': str(snapshot),
                'model_weights_and_predictions_kept_in_snapshot': True,
                'cpu_backend_checks': tests['results'], 'data_verification': data}
    atomic_json(stage / 'prepared.json', evidence)
    atomic_json(ROOT / 'results/A/logs/gbdt_local_preparation.json', evidence)
    print(json.dumps(evidence, ensure_ascii=False))


if __name__ == '__main__':
    prepare()
