"""Start missing local services once, protected by each service's own exclusive lock."""
import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import subprocess

from gbdt_execution_a import atomic_json

ROOT = Path(__file__).resolve().parents[3]
STAGE = ROOT / 'paper/local/a-local-runner'
SERVICES = {
    'queue': ('queue_gbdt_local_a.py', STAGE / 'queue.lock', []),
    'recorder': ('record_local_a.py', ROOT / 'paper/local/a-stage-recorder/daemon.lock', []),
    'publisher': ('publish_local_a.py', ROOT / 'paper/local/a-stage-publisher/daemon.lock',
                  ['--http-proxy', 'http://127.0.0.1:7897']),
}


def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def start(name):
    script, lock, options = SERVICES[name]
    if locked(lock):
        return {'service': name, 'state': 'already_running'}
    if (lock.parent / 'STOP').exists():
        return {'service': name, 'state': 'stopped_by_marker'}
    if name == 'queue':
        state = STAGE / 'status.json'
        if state.exists() and json.loads(state.read_text())['state'] in ('completed', 'completed_with_failures'):
            return {'service': name, 'state': 'finished_inspect_missing_instead_of_restarting'}
        # Do not recreate a controller while an orphaned training process owns an attempt.
        processes = subprocess.check_output(['ps', '-axo', 'pid,command'], text=True)
        if any('gbdt_hybrid_worker_a.py --plan ' + str(ROOT) in line for line in processes.splitlines()):
            raise RuntimeError('A training process exists without controller lock; inspect first')
    for path in (STAGE / 'tmp', STAGE / 'cache', STAGE / 'matplotlib'):
        path.mkdir(exist_ok=True)
    environment = os.environ | {'PATH': '/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin',
        'PYTHONDONTWRITEBYTECODE': '1', 'TMPDIR': str(STAGE / 'tmp'),
        'XDG_CACHE_HOME': str(STAGE / 'cache'), 'MPLCONFIGDIR': str(STAGE / 'matplotlib')}
    with (STAGE / f'{name}.stdout.log').open('a') as out, (STAGE / f'{name}.stderr.log').open('a') as err:
        command = [str(ROOT / 'paper/local/a-gbdt-tabr-env/bin/python'), '-u',
                   str(ROOT / 'results/A/scripts' / script), *options]
        if name == 'queue':
            command = ['/usr/bin/caffeinate', '-i', *command]
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=out, stderr=err, start_new_session=True)
    receipt = {'service': name, 'state': 'launched_pending_validation', 'pid': process.pid,
               'started_at': dt.datetime.now().astimezone().isoformat(), 'command': command}
    atomic_json(STAGE / f'{name}.launch.json', receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--service', choices=(*SERVICES, 'all'), default='all')
    args = parser.parse_args()
    if ROOT != Path('/Volumes/Jason512/TabM/ML-tabm-local-cpu'):
        raise RuntimeError('Use dedicated external-disk checkout')
    if subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip() != 'A':
        raise RuntimeError('Expected A')
    STAGE.mkdir(parents=True, exist_ok=True)
    with (STAGE / 'starter.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in SERVICES if args.service == 'all' else [args.service]:
            print(json.dumps(start(name), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
