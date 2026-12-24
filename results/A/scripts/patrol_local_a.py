"""Read local Task A CPU progress, live processes, logs and scheduled source/publication services."""
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import time

from gbdt_execution_a import atomic_json
from start_local_a import locked

ROOT = Path(__file__).resolve().parents[3]
STAGE = ROOT / 'paper/local/a-local-runner'


def alive(pid):
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def main():
    queue = json.loads((STAGE / 'status.json').read_text())
    active = queue.get('active') or {}
    log = Path(active['log']) if active else None
    old_path = STAGE / 'patrol-latest.json'
    previous = json.loads(old_path.read_text()) if old_path.exists() else {}
    problems = []
    now = dt.datetime.now().astimezone()
    terminal = queue['state'] in ('completed', 'completed_with_failures', 'stopped')
    controller = locked(STAGE / 'queue.lock') and alive(queue['pid'])
    if not terminal and not controller:
        problems.append('CPU controller stopped; inspect error/attempts before restarting')
    if controller and (now - dt.datetime.fromisoformat(queue['checked_at'])).total_seconds() > 120:
        problems.append('CPU controller status has not advanced for over 120 seconds')
    if active and controller and not alive(active.get('pid')):
        problems.append('Active worker exited; confirm queue catches up before intervention')
    for id_, failure in queue['failed'].items():
        problems.append('Blocked failed seed: ' + id_ + '; ' + failure['log'])
    if queue['resources']['free_disk_gib'] < 10:
        problems.append('External disk below 10 GiB admission reserve; do not delete unverified data')
    services = {}
    for name, directory in (('recorder', ROOT / 'paper/local/a-stage-recorder'),
                            ('publisher', ROOT / 'paper/local/a-stage-publisher')):
        status_path = directory / 'status.json'
        status = json.loads(status_path.read_text()) if status_path.exists() else {}
        running = locked(directory / 'daemon.lock')
        services[name] = {'running': running, 'status': status}
        if not running and not terminal and not (directory / 'STOP').exists():
            problems.append(name + ' service stopped; inspect logs before recovery')
        if status.get('errors'):
            problems.append(name + ' has artifact validation errors')
        error = directory / 'error.json'
        if error.exists():
            services[name]['error'] = json.loads(error.read_text())
            if not status_path.exists() or error.stat().st_mtime > status_path.stat().st_mtime:
                problems.append(name + ' has a current error: ' + str(services[name]['error']))
    log_size = log.stat().st_size if log and log.exists() else None
    evidence = {'checked_at': now.isoformat(), 'execution_root': str(ROOT),
        'queue': queue, 'controller_running': controller,
        'worker_running': alive(active.get('pid')), 'active_log_bytes': log_size,
        'same_worker_log_growth': log_size - previous['active_log_bytes']
            if active and previous.get('queue', {}).get('active', {}).get('task') == active['task']
            and previous.get('active_log_bytes') is not None and log_size is not None else None,
        'completed_seed_delta': queue['completed_seeds'] - previous.get('queue', {}).get(
            'completed_seeds', queue['completed_seeds']),
        'services': services, 'problems': problems, 'server_contacted': False,
        'optional_experiments': False}
    atomic_json(old_path, evidence)
    archive = STAGE / 'patrol' / (now.strftime('%Y%m%d-%H%M%S') + '.json')
    atomic_json(archive, evidence)
    print(json.dumps({'completed_seeds': queue['completed_seeds'], 'pending_seeds': queue['pending_seeds'],
        'active': active, 'state': queue['state'], 'problems': problems,
        'next_commit_at': services['recorder']['status'].get('next_commit_at'),
        'next_push_at': services['publisher']['status'].get('next_push_at')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
