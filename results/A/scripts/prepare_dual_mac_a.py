"""Partition only the verified missing GBDT seeds between two Mac CPU hosts."""
import collections
import datetime as dt
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

from gbdt_execution_a import atomic_json, report_matches
from gbdt_worker_a import decode_nulls
from prepare_a import load_config

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'paper/tools'))
from course_metrics import _seconds


def prepare():
    if subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip() != 'A':
        raise RuntimeError('Expected A')
    path = ROOT / 'results/A/gbdt_dual_assignments.json'
    if path.exists():
        raise RuntimeError('Assignments already exist; do not repartition live workers')
    plan = json.loads((ROOT / 'results/A/gbdt_local_execution_plan.json').read_text())
    groups = collections.defaultdict(list)
    for task in plan['tasks']:
        groups[(task['row']['model'], task['row']['dataset_split'])].append(task)
    missing, preserved, weights, original_cpu_times = [], [], {}, {}
    for key, tasks in groups.items():
        row = tasks[0]['row']
        base = decode_nulls(load_config(ROOT / row['config']))
        times = []
        for task in tasks:
            directory = (ROOT / row['config']).parent / str(task['seed'])
            if (directory / 'DONE').is_file():
                report = json.loads((directory / 'report.json').read_text())
                if not report_matches(report, base | {'seed': task['seed']}, row['model']):
                    raise RuntimeError('Invalid completed report: ' + task['id'])
                preserved.append(task['id'])
                provenance = report.get('execution', {})
                if provenance.get('device') == 'cpu' and provenance.get('platform', '').startswith('macOS'):
                    seconds = _seconds(report.get('time'))
                    if seconds and seconds > 0:
                        times.append(seconds)
            else:
                if directory.exists():
                    raise RuntimeError('Unfinished course output requires inspection: ' + str(directory))
                missing.append(task)
        source_report = (ROOT / row['source_config']).parent / '0/report.json'
        official_time = _seconds(json.loads(source_report.read_text()).get('time')) if source_report.is_file() else None
        if official_time and official_time > 0:
            original_cpu_times[key] = official_time
        if times:
            weights[key] = statistics.median(times)
    ratios = collections.defaultdict(list)
    for key, seconds in weights.items():
        if key in original_cpu_times:
            ratios[key[0]].append(seconds / original_cpu_times[key])
    fallback_ratios = {model: statistics.median(values) for model, values in ratios.items()}
    fallback_times = {model: statistics.median([value for (m, _), value in weights.items() if m == model])
                      for model in ('xgboost', 'lightgbm', 'catboost') if any(m == model for m, _ in weights)}
    def weight(task):
        key = (task['row']['model'], task['row']['dataset_split'])
        if key in weights:
            return weights[key]
        if key in original_cpu_times:
            return original_cpu_times[key] * fallback_ratios.get(key[0], 1)
        return fallback_times.get(key[0], 60)
    assignments = {'primary': [], 'mini111': []}
    loads = {'primary': 0.0, 'mini111': 0.0}
    for task in sorted(missing, key=lambda t: (-weight(t), t['id'])):
        host = min(loads, key=lambda h: (loads[h], len(assignments[h]), h))
        assignments[host].append(task['id'])
        loads[host] += weight(task)
    assert set(assignments['primary']).isdisjoint(assignments['mini111'])
    assert set(assignments['primary']) | set(assignments['mini111']) == {t['id'] for t in missing}
    stamp = dt.datetime.now().astimezone().isoformat()
    result = {'schema': 'gbdt-dual-mac-v1', 'created_at': stamp,
        'source_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'preserved_seed_ids': sorted(preserved), 'remaining_seed_ids': sorted(t['id'] for t in missing),
        'assignments': {h: sorted(ids) for h, ids in assignments.items()},
        'scheduling_weight_totals': loads, 'scheduling_weight_note':
            'Planning heuristic from completed Mac CPU reports and official runtime ratios; not an efficiency result or ETA guarantee.',
        'workers_per_host': {'primary': 1, 'mini111': 3}, 'overlap': 0, 'optional_experiments': False,
        'monitor_until': '2026-12-25T07:00:00+08:00', 'stop_training_at_monitor_deadline': False}
    atomic_json(path, result)
    for host, ids in result['assignments'].items():
        root = ROOT if host == 'primary' else Path('/Users/jason/TabM/ML-tabm-worker')
        config = {'host_id': host, 'execution_root': str(root),
            'assignment_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'assigned_seed_ids': ids, 'plan': 'results/A/gbdt_local_execution_plan.json',
            'memory_reserve_gib': 3, 'disk_reserve_gib': 10, 'workers': 1 if host == 'primary' else 3,
            'memory_per_worker_gib': 1.5,
            'environment': {} if host == 'primary' else {
                'DYLD_LIBRARY_PATH': '/Users/jason/TabM/runtime/lib',
                'DYLD_FALLBACK_LIBRARY_PATH': '/Users/jason/TabM/runtime/lib:/usr/lib'},
            'shared_cpu_lock': str(Path('/Volumes/Jason512/TabM/ML-tabm/paper/local/a-hybrid/cpu.lock'))
                if host == 'primary' else None}
        if host == 'mini111':
            eligible = [t for t in missing if t['id'] in set(ids) and t['row']['model'] == 'xgboost']
            config['first_task'] = min(eligible, key=lambda t: sum(p.stat().st_size for p in
                (ROOT / 'paper' / t['row']['data_directory']).glob('X_*_train.npy')))['id']
        atomic_json(ROOT / f'paper/local/a-dual-host/{host}/host.json', config)
    inventory = json.loads(Path('/Volumes/Jason512/TabM/ML-tabm/paper/local/a-hybrid/data-inventory.json').read_text())
    atomic_json(ROOT / 'paper/local/a-dual-host/transfer/data-inventory.json', inventory)
    print(json.dumps({'preserved': len(preserved), 'remaining': len(missing),
        'assigned': {h: len(ids) for h, ids in assignments.items()}, 'overlap': 0}, ensure_ascii=False))


if __name__ == '__main__':
    prepare()
