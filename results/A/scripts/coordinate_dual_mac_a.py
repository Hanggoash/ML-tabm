"""Receive complete Mac mini artifacts and keep one authoritative Task A result tree."""
import argparse
import collections
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import time

from gbdt_execution_a import atomic_json, report_matches
from gbdt_worker_a import decode_nulls
from prepare_a import load_config
from queue_gbdt_dual_a import digest_file
from queue_gbdt_local_a import completed

ROOT = Path(__file__).resolve().parents[3]
STAGE = ROOT / 'paper/local/a-dual-host'
REMOTE = '/Users/jason/TabM/ML-tabm-worker'
SSH = ['ssh', '-i', str(STAGE / 'ssh/id_ed25519'), '-o', 'BatchMode=yes', '-o',
       'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=15',
       '-o', 'ServerAliveCountMax=3', 'jason@192.168.0.111']


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, TypeError):
        return False


def local_status():
    path = STAGE / 'primary/status.json'
    if not path.exists():
        return {'state': 'not_started', 'process_alive': False, 'completed_seed_ids': []}
    status = json.loads(path.read_text())
    status['process_alive'] = alive(status.get('pid'))
    status['status_age_seconds'] = time.time() - path.stat().st_mtime
    workers = status.get('active') or []
    if isinstance(workers, dict):
        workers = [workers]
    status['active'] = workers
    for worker in workers:
        worker['process_alive'] = alive(worker.get('pid'))
        log = Path(worker['log'])
        worker['log_bytes'] = log.stat().st_size if log.exists() else 0
        worker['log_age_seconds'] = time.time() - log.stat().st_mtime if log.exists() else None
    return status


def remote_status():
    code = f"""import json,os,time
from pathlib import Path
p=Path({REMOTE!r})/'paper/local/a-dual-host/mini111/status.json'
if p.exists():
    v=json.loads(p.read_text())
    try: os.kill(v.get('pid',0),0); v['process_alive']=True
    except ProcessLookupError: v['process_alive']=False
    v['status_age_seconds']=time.time()-p.stat().st_mtime
    workers=v.get('active') or []
    if isinstance(workers,dict): workers=[workers]
    for a in workers:
        log=Path(a['log'])
        try: os.kill(a['pid'],0); a['process_alive']=True
        except ProcessLookupError: a['process_alive']=False
        a['log_bytes']=log.stat().st_size if log.exists() else 0
        a['log_age_seconds']=time.time()-log.stat().st_mtime if log.exists() else None
else: v={{'state':'not_started','process_alive':False,'completed_seed_ids':[]}}
print(json.dumps(v))
"""
    python = REMOTE + '/paper/local/a-gbdt-tabr-env/bin/python'
    return json.loads(subprocess.check_output(SSH + [shlex.quote(python) + ' -c ' + shlex.quote(code)],
        text=True, timeout=60))


def transfer(relative, destination, directory=False):
    destination.mkdir(parents=True, exist_ok=True)
    source = 'jason@192.168.0.111:' + REMOTE + '/' + relative + ('/' if directory else '')
    subprocess.run(['rsync', '-az', '--partial', '-e', shlex.join(SSH[:-1]), source,
                    str(destination) + '/'], check=True, capture_output=True, text=True, timeout=600)


def verify_artifacts(directory, receipt, task, ledger_sha):
    if receipt['task'] != task['id'] or receipt['host_id'] != 'mini111' or \
            receipt['assignment_sha256'] != ledger_sha:
        raise RuntimeError('Receipt ownership/configuration mismatch: ' + task['id'])
    prefix = str((ROOT / task['row']['config']).parent.relative_to(ROOT) / str(task['seed'])) + '/'
    expected = {}
    for name, value in receipt['files'].items():
        if not name.startswith(prefix):
            raise RuntimeError('Receipt outside assigned seed')
        relative = Path(name[len(prefix):])
        if relative.is_absolute() or '..' in relative.parts:
            raise RuntimeError('Unsafe artifact path')
        expected[str(relative)] = value
    actual = {str(p.relative_to(directory)) for p in directory.rglob('*') if p.is_file()}
    if actual != set(expected) or any(p.is_symlink() for p in directory.rglob('*')):
        raise RuntimeError('Receipt file set differs from artifacts: ' + task['id'])
    for name, value in expected.items():
        path = directory / name
        if path.stat().st_size != value['bytes'] or digest_file(path) != value['sha256']:
            raise RuntimeError('Artifact checksum mismatch: ' + name)
    if not {'DONE', 'report.json', 'predictions.npz'} <= actual:
        raise RuntimeError('Required original outputs missing')
    report = json.loads((directory / 'report.json').read_text())
    base = decode_nulls(load_config(ROOT / task['row']['config'])) | {'seed': task['seed']}
    if not report_matches(report, base, task['row']['model']):
        raise RuntimeError('Report differs from official settings')
    execution = report.get('execution', {})
    if execution.get('device') != 'cpu' or execution.get('worker_id') != 'mini111' or \
            execution.get('task') != task['id']:
        raise RuntimeError('CPU/host provenance mismatch')
    if any(not math.isfinite(report['metrics'][part]['score']) for part in ('val', 'test')):
        raise RuntimeError('Invalid metrics')


def receive(status, assignment, tasks, sha):
    ids = set(status.get('completed_seed_ids', []))
    if not ids <= set(assignment['assignments']['mini111']):
        raise RuntimeError('Remote reports seeds outside its immutable assignment')
    if ids and status.get('assignment_sha256') != sha:
        raise RuntimeError('Remote assignment changed')
    received_path = STAGE / 'received.json'
    received = json.loads(received_path.read_text()) if received_path.exists() else {}
    errors = {}
    missing = sorted(ids - set(received))
    if missing:
        transfer('paper/local/a-dual-host/mini111/receipts', STAGE / 'incoming/receipts', True)
    for id_ in missing:
        task = tasks[id_]
        hashed = hashlib.sha256(id_.encode()).hexdigest()
        try:
            receipt = json.loads((STAGE / 'incoming/receipts' / (hashed + '.json')).read_text())
            target = (ROOT / task['row']['config']).parent / str(task['seed'])
            incoming = STAGE / 'incoming/artifacts' / hashed
            if target.exists():
                verify_artifacts(target, receipt, task, sha)
            else:
                transfer(str(target.relative_to(ROOT)), incoming, True)
                verify_artifacts(incoming, receipt, task, sha)
                target.parent.mkdir(parents=True, exist_ok=True)
                os.rename(incoming, target)
            received[id_] = {'received_at': dt.datetime.now().astimezone().isoformat(),
                              'receipt_sha256': digest_file(STAGE / 'incoming/receipts' / (hashed + '.json'))}
            atomic_json(received_path, received)
            print('DUAL_RECEIVED ' + id_, flush=True)
        except Exception as error:
            errors[id_] = str(error)
    return received, errors


def cycle():
    ledger_path = ROOT / 'results/A/gbdt_dual_assignments.json'
    assignment = json.loads(ledger_path.read_text())
    sha = digest_file(ledger_path)
    if set(assignment['assignments']['primary']) & set(assignment['assignments']['mini111']):
        raise RuntimeError('Overlapping assignments')
    plan = json.loads((ROOT / 'results/A/gbdt_local_execution_plan.json').read_text())
    tasks = {t['id']: t for t in plan['tasks']}
    primary, mini, sync_errors = local_status(), None, {}
    try:
        mini = remote_status()
        _, sync_errors = receive(mini, assignment, tasks, sha)
        atomic_json(STAGE / 'mini111/last_remote_status.json', mini)
    except Exception as error:
        mini = {'state': 'unreachable_or_unprepared', 'error': str(error), 'completed_seed_ids': []}
        previous = STAGE / 'mini111/last_remote_status.json'
        if previous.exists():
            mini['last_observed'] = json.loads(previous.read_text())
    if not set(primary.get('completed_seed_ids', [])) <= set(assignment['assignments']['primary']):
        raise RuntimeError('Primary violated assignment')
    for host, observed in [('primary', primary), ('mini111', mini)]:
        workers = observed.get('active') or []
        if isinstance(workers, dict):
            workers = [workers]
        for worker in workers:
            if worker['task'] not in assignment['assignments'][host]:
                raise RuntimeError('Active worker violates ownership: ' + host)
    done = {id_ for id_, task in tasks.items() if completed(task)}
    hosts = {}
    failed = {}
    active = {}
    for host, observed in [('primary', primary), ('mini111', mini)]:
        owned = set(assignment['assignments'][host])
        verified = len(done & owned)
        hosts[host] = {'assigned_seeds': len(owned), 'locally_verified_seeds': verified,
                      'pending_seeds': len(owned) - verified, **observed}
        failed.update({host + '/' + k: v for k, v in observed.get('failed', {}).items()})
        if observed.get('active'):
            active[host] = observed['active']
    target = len(tasks)
    running = any(s.get('process_alive') and s.get('state') in ('running', 'waiting_for_resources')
                  and s.get('status_age_seconds', 999) < 120 for s in (primary, mini))
    state = 'completed' if len(done) == target else 'running' if running else 'needs_inspection'
    counts = collections.Counter(tasks[id_]['row']['model'] for id_ in done)
    status = {'schema': 'gbdt-dual-coordinator-v1', 'checked_at': dt.datetime.now().astimezone().isoformat(),
        'pid': os.getpid(), 'state': state, 'execution_root': str(ROOT), 'storage_root': '/Volumes/Jason512/TabM',
        'assignment_sha256': sha, 'hosts': hosts, 'active': active, 'failed': failed, 'sync_errors': sync_errors,
        'completed_seeds': len(done), 'target_seeds': target, 'pending_seeds': target - len(done),
        'completed_by_model': dict(counts), 'preserved_seeds': 1679, 'new_completed_seeds': len(done) - 1679,
        'device': 'cpu', 'cpu_workers': 2, 'cpu_threads_by_model': {'xgboost': 1, 'lightgbm': 4, 'catboost': 4},
        'server_required': False, 'optional_experiments': False, 'monitor_until': assignment['monitor_until']}
    for path in (ROOT / 'results/A/logs/gbdt_dual_status.json',
                 ROOT / 'results/A/logs/gbdt_local_cpu_status.json',
                 ROOT / 'paper/local/a-local-runner/status.json'):
        atomic_json(path, status)
    print(json.dumps({k: status[k] for k in ('checked_at', 'state', 'completed_seeds', 'pending_seeds', 'sync_errors')}), flush=True)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if ROOT != Path('/Volumes/Jason512/TabM/ML-tabm-local-cpu') or subprocess.check_output(
            ['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip() != 'A':
        raise RuntimeError('Only dedicated primary A may receive results')
    with (STAGE / 'coordinator.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            status = cycle()
            if args.once or status['state'] == 'completed' or (STAGE / 'STOP_COORDINATOR').exists():
                break
            time.sleep(60)


if __name__ == '__main__':
    main()
