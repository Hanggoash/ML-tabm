"""One Mac CPU worker for the exact missing-seed set, with no server dependency."""
import argparse
import collections
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from gbdt_execution_a import atomic_json, report_matches
from gbdt_worker_a import decode_nulls
from prepare_a import load_config
from coordinate_gbdt_a import resources as mac_resources

ROOT = Path(__file__).resolve().parents[3]
LEGACY = Path('/Volumes/Jason512/TabM/ML-tabm')
STAGE = ROOT / 'paper/local/a-local-runner'


def completed(task):
    path = (ROOT / task['row']['config']).parent / str(task['seed'])
    if not (path / 'DONE').is_file():
        return False
    report = json.loads((path / 'report.json').read_text())
    base = decode_nulls(load_config(ROOT / task['row']['config'])) | {'seed': task['seed']}
    if not report_matches(report, base, task['row']['model']):
        raise RuntimeError('Completed task has unexpected config: ' + task['id'])
    if task['status'] == 'pending' and (not (path / 'predictions.npz').is_file()
            or report.get('execution', {}).get('device') != 'cpu'):
        raise RuntimeError('New local completion lacks CPU provenance/predictions')
    return True


def ordered(tasks):
    groups = collections.defaultdict(list)
    for task in tasks:
        groups[(task['row']['model'], task['row']['dataset_split'])].append(task)
    def group_key(item):
        (model, split), values = item
        row = values[0]['row']
        total = sum((ROOT / 'paper' / row['data_directory'] / f'Y_{part}.npy').stat().st_size
                    for part in ('train', 'val', 'test'))
        return (('lightgbm', 'xgboost', 'catboost').index(model), total, len(values), split)
    return [task for _, values in sorted(groups.items(), key=group_key)
            for task in sorted(values, key=lambda t: t['seed'])]


def run(interval=5):
    if ROOT != Path('/Volumes/Jason512/TabM/ML-tabm-local-cpu'):
        raise RuntimeError('Use the independent external-disk A checkout')
    if subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip() != 'A':
        raise RuntimeError('Expected A')
    plan_path = ROOT / 'results/A/gbdt_local_execution_plan.json'
    plan = json.loads(plan_path.read_text())
    candidates = [t for t in plan['tasks'] if t['status'] == 'pending']
    if {t['id'] for t in candidates} != set(plan['initial_remaining_seed_ids']):
        raise RuntimeError('Pending set changed')
    STAGE.mkdir(parents=True, exist_ok=True)
    state_path = STAGE / 'status.json'
    previous = json.loads(state_path.read_text()) if state_path.exists() else {}
    failed = previous.get('failed', {})
    blocked = set(previous.get('blocked_groups', []))
    finished = {t['id'] for t in candidates if completed(t)}
    remaining = ordered([t for t in candidates if t['id'] not in finished])
    stopping = False
    active = None
    def stop(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with (STAGE / 'queue.lock').open('a') as guard, (LEGACY / 'paper/local/a-hybrid/cpu.lock').open('a') as shared:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(shared, fcntl.LOCK_EX | fcntl.LOCK_NB)
        atomic_json(STAGE / 'pid.json', {'pid': os.getpid()})
        try:
            while True:
                if active and active[0].poll() is not None:
                    proc, task, log, stream = active
                    stream.close()
                    if proc.returncode == 0 and completed(task):
                        finished.add(task['id'])
                        print('LOCAL_COMPLETED ' + task['id'], flush=True)
                    else:
                        error = log.read_text(errors='replace')[-4000:]
                        failed[task['id']] = {'returncode': proc.returncode, 'log': str(log), 'error': error}
                        blocked.add(task['row']['model'] + '/' + task['row']['dataset_split'])
                        print('LOCAL_FAILED ' + task['id'] + ' ' + error[-1000:], flush=True)
                    active = None
                stopping = stopping or (STAGE / 'STOP').exists()
                resource = mac_resources()
                # mac_resources measures the current Mac and this external filesystem.
                resource['free_disk_gib'] = shutil.disk_usage(ROOT).free / 2**30
                ready = [t for t in remaining if t['id'] not in failed
                         and t['row']['model'] + '/' + t['row']['dataset_split'] not in blocked]
                if not stopping and active is None and ready and resource['memory_reclaimable_gib'] >= 3 \
                        and resource['free_disk_gib'] >= 10:
                    task = ready[0]
                    remaining.remove(task)
                    output = (ROOT / task['row']['config']).parent / str(task['seed'])
                    if output.exists():
                        if completed(task):
                            finished.add(task['id'])
                            continue
                        raise RuntimeError('Unfinished target exists; inspect instead of overwriting: ' + str(output))
                    log = STAGE / 'logs' / (task['id'].replace('/', '__') + '.log')
                    log.parent.mkdir(parents=True, exist_ok=True)
                    temporary = STAGE / 'tmp'
                    temporary.mkdir(exist_ok=True)
                    env = os.environ | {'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1',
                        'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1',
                        'TMPDIR': str(temporary), 'XDG_CACHE_HOME': str(STAGE / 'cache'),
                        'MPLCONFIGDIR': str(STAGE / 'matplotlib')}
                    command = [str(ROOT / f'paper/local/a-gbdt-{task["row"]["repository"]}-env/bin/python'), '-u',
                        str(ROOT / 'results/A/scripts/gbdt_hybrid_worker_a.py'), '--plan', str(plan_path),
                        '--task', task['id'], '--device', 'cpu']
                    stream = log.open('a')
                    proc = subprocess.Popen(['nice', '-n', '10', *command], cwd=ROOT, env=env,
                        stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                    active = (proc, task, log, stream)
                    print('LOCAL_STARTED ' + task['id'] + ' pid=' + str(proc.pid), flush=True)
                counts = collections.Counter(plan['completed_counts'])
                for task in candidates:
                    if task['id'] in finished:
                        counts[task['row']['model']] += 1
                pending_count = len(candidates) - len(finished)
                state = 'stopping' if stopping else 'running' if active else 'waiting_for_resources' if ready \
                    else 'completed_with_failures' if pending_count else 'completed'
                status = {'checked_at': dt.datetime.now().astimezone().isoformat(), 'schema': 'gbdt-local-queue-v1',
                    'state': state, 'pid': os.getpid(), 'execution_root': str(ROOT), 'storage_root': '/Volumes/Jason512/TabM',
                    'device': 'cpu', 'cpu_workers': 1, 'cpu_threads': 4,
                    'cpu_threads_by_model': {'xgboost': 1, 'lightgbm': 4, 'catboost': 4},
                    'active': {'pid': active[0].pid, 'task': active[1]['id'], 'log': str(active[2])} if active else None,
                    'preserved_seeds': 1679, 'new_completed_seeds': len(finished),
                    'completed_seeds': 1679 + len(finished), 'target_seeds': 3690, 'pending_seeds': pending_count,
                    'completed_by_model': dict(counts), 'failed': failed, 'blocked_groups': sorted(blocked),
                    'resources': resource, 'server_required': False, 'optional_experiments': False}
                atomic_json(state_path, status)
                atomic_json(ROOT / 'results/A/logs/gbdt_local_cpu_status.json', status)
                if stopping or (active is None and not ready):
                    break
                time.sleep(interval)
        finally:
            if active and active[0].poll() is None:
                os.killpg(active[0].pid, signal.SIGTERM)
                active[0].wait(timeout=30)
                active[3].close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--interval', type=float, default=5)
    args = parser.parse_args()
    if args.interval < 1:
        parser.error('Poll at least one second apart')
    run(args.interval)
