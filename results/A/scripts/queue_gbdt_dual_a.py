"""Run an immutable, disjoint Mac CPU assignment and publish verified artifact receipts."""
import argparse
import collections
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time

from coordinate_gbdt_a import resources
from gbdt_execution_a import atomic_json, report_matches
from gbdt_worker_a import decode_nulls
from prepare_a import load_config
from queue_gbdt_local_a import ordered

ROOT = Path(__file__).resolve().parents[3]


def digest_file(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            result.update(block)
    return result.hexdigest()


def output(task):
    return (ROOT / task['row']['config']).parent / str(task['seed'])


def valid(task):
    directory = output(task)
    if not (directory / 'DONE').is_file():
        return False
    report = json.loads((directory / 'report.json').read_text())
    expected = decode_nulls(load_config(ROOT / task['row']['config'])) | {'seed': task['seed']}
    if not report_matches(report, expected, task['row']['model']):
        raise RuntimeError('Completed configuration mismatch: ' + task['id'])
    if report.get('execution', {}).get('device') != 'cpu' or not (directory / 'predictions.npz').is_file():
        raise RuntimeError('Completed CPU result/predictions missing: ' + task['id'])
    if any(not math.isfinite(report['metrics'][part]['score']) for part in ('val', 'test')):
        raise RuntimeError('Nonfinite metric: ' + task['id'])
    return True


def receipt(task, config, stage):
    directory = output(task)
    files = {str(p.relative_to(ROOT)): {'bytes': p.stat().st_size, 'sha256': digest_file(p)}
             for p in directory.rglob('*') if p.is_file() and not p.is_symlink()}
    result = {'task': task['id'], 'host_id': config['host_id'],
        'assignment_sha256': config['assignment_sha256'], 'files': files,
        'created_at': dt.datetime.now().astimezone().isoformat()}
    atomic_json(stage / 'receipts' / (hashlib.sha256(task['id'].encode()).hexdigest() + '.json'), result)


def run(config_path):
    config = json.loads(config_path.read_text())
    if ROOT != Path(config['execution_root']) or config['workers'] < 1:
        raise RuntimeError('Expected configured dedicated single-worker root')
    if subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip() != 'A':
        raise RuntimeError('Expected A')
    assignments_path = ROOT / 'results/A/gbdt_dual_assignments.json'
    if digest_file(assignments_path) != config['assignment_sha256']:
        raise RuntimeError('Assignment ledger changed')
    assignment = json.loads(assignments_path.read_text())
    owned = set(config['assigned_seed_ids'])
    if owned != set(assignment['assignments'][config['host_id']]):
        raise RuntimeError('Host does not own this task set')
    plan_path = ROOT / config['plan']
    plan = json.loads(plan_path.read_text())
    tasks = [t for t in plan['tasks'] if t['id'] in owned]
    if len(tasks) != len(owned) or any(t['status'] != 'pending' for t in tasks):
        raise RuntimeError('Assignment must contain only original missing seeds')
    stage = config_path.parent
    stage.mkdir(parents=True, exist_ok=True)
    state_path = stage / 'status.json'
    previous = json.loads(state_path.read_text()) if state_path.exists() else {}
    failed = previous.get('failed', {})
    blocked = set(previous.get('blocked_groups', []))
    stopping = False
    active = {}
    def stop(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    locks = [stage / 'queue.lock', ROOT / 'paper/local/a-local-runner/queue.lock']
    if config.get('shared_cpu_lock'):
        locks.append(Path(config['shared_cpu_lock']))
    with contextlib.ExitStack() as stack:
        for path in locks:
            path.parent.mkdir(parents=True, exist_ok=True)
            guard = stack.enter_context(path.open('a'))
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finished = {t['id'] for t in tasks if valid(t)}
        for task in tasks:
            if task['id'] in finished:
                receipt(task, config, stage)
        remaining = ordered([t for t in tasks if t['id'] not in finished])
        first = config.get('first_task')
        if first is not None and first not in owned:
            raise RuntimeError('First verification task is outside the assignment')
        if first is not None:
            remaining.sort(key=lambda t: t['id'] != first)
        per_worker = config.get('memory_per_worker_gib', 1.5)

        def ready_tasks():
            return [t for t in remaining if t['id'] not in failed and
                    t['row']['model'] + '/' + t['row']['dataset_split'] not in blocked]

        def launch(task):
            if output(task).exists():
                raise RuntimeError('Unfinished target exists; inspect before restarting: ' + task['id'])
            remaining.remove(task)
            log = stage / 'logs' / (task['id'].replace('/', '__') + '.log')
            log.parent.mkdir(parents=True, exist_ok=True)
            for path in ('tmp', 'cache', 'matplotlib'):
                (stage / path).mkdir(exist_ok=True)
            environment = os.environ | config['environment'] | {
                'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1',
                'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                'TMPDIR': str(stage / 'tmp'), 'XDG_CACHE_HOME': str(stage / 'cache'),
                'MPLCONFIGDIR': str(stage / 'matplotlib'), 'TABM_WORKER_ID': config['host_id']}
            command = [str(ROOT / f'paper/local/a-gbdt-{task["row"]["repository"]}-env/bin/python'), '-u',
                str(ROOT / 'results/A/scripts/gbdt_hybrid_worker_a.py'), '--plan', str(plan_path),
                '--task', task['id'], '--device', 'cpu']
            stream = log.open('a')
            process = subprocess.Popen(['nice', '-n', '10', *command], cwd=ROOT, env=environment,
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            active[task['id']] = process, task, log, stream
            print('DUAL_STARTED ' + task['id'] + ' pid=' + str(process.pid), flush=True)

        try:
            while True:
                for task_id in list(active):
                    process, task, log, stream = active[task_id]
                    if process.poll() is None:
                        continue
                    stream.close()
                    del active[task_id]
                    if process.returncode == 0 and valid(task):
                        receipt(task, config, stage)
                        finished.add(task['id'])
                        print('DUAL_COMPLETED ' + task['id'], flush=True)
                    else:
                        failed[task['id']] = {'returncode': process.returncode, 'log': str(log),
                            'error': log.read_text(errors='replace')[-4000:]}
                        blocked.add(task['row']['model'] + '/' + task['row']['dataset_split'])
                        print('DUAL_FAILED ' + task['id'], flush=True)
                stopping = stopping or (stage / 'STOP').exists()
                available = resources()
                live = json.loads(config_path.read_text())
                max_workers = live.get('workers', config['workers'])
                reserve = live.get('memory_reserve_gib', config['memory_reserve_gib'])
                per_worker_now = live.get('memory_per_worker_gib', per_worker)
                ready = ready_tasks()
                while (not stopping and len(active) < max_workers and ready
                       and available['memory_reclaimable_gib'] >= reserve + per_worker_now * len(active)
                       and available['free_disk_gib'] >= config['disk_reserve_gib']):
                    launch(ready.pop(0))
                ready = ready_tasks()
                state = 'stopping' if stopping else 'running' if active else 'waiting_for_resources' if ready \
                    else 'completed_with_failures' if len(finished) != len(tasks) else 'completed'
                status = {'schema': 'gbdt-dual-worker-v1', 'checked_at': dt.datetime.now().astimezone().isoformat(),
                    'host_id': config['host_id'], 'assignment_sha256': config['assignment_sha256'],
                    'state': state, 'pid': os.getpid(), 'assigned_seeds': len(tasks),
                    'completed_seeds': len(finished), 'pending_seeds': len(tasks) - len(finished),
                    'completed_seed_ids': sorted(finished), 'failed': failed, 'blocked_groups': sorted(blocked),
                    'active': [{'pid': v[0].pid, 'task': v[1]['id'], 'log': str(v[2])} for v in active.values()],
                    'resources': available, 'workers': max_workers, 'device': 'cpu',
                    'memory_per_worker_gib': per_worker_now, 'memory_reserve_gib': reserve, 'optional_experiments': False}
                atomic_json(state_path, status)
                if not active and (stopping or not ready):
                    break
                time.sleep(5)
        finally:
            for process, task, log, stream in active.values():
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        pass
                stream.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    run(parser.parse_args().config)
