"""Gate the existing Task A supervisor on complete, validated shared TabReD data."""

import datetime as dt
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
ZONE = dt.timezone(dt.timedelta(hours=8))
CUTOFF = dt.datetime(2026, 12, 23, 12, 0, tzinfo=ZONE)
DATASETS = {'cooking-time', 'delivery-eta', 'ecom-offers', 'homecredit-default',
            'homesite-insurance', 'maps-routing', 'sberbank-housing'}


def main():
    branch = subprocess.check_output(['git', '-C', str(ROOT), 'branch', '--show-current'], text=True).strip()
    if branch != 'A':
        raise RuntimeError(f'Expected branch A, found {branch}')
    logs = ROOT / 'results/A/logs'
    receipt = logs / 'shared_tabred_prepared.json'
    shared_priority = logs / 'shared_tabred_priority_status.json'
    bootstrap = logs / 'bootstrap.log'

    def has_training():
        for line in subprocess.check_output(['ps', '-eo', 'pid,args'], text=True).splitlines()[1:]:
            matched = re.match(r'^\s*(\d+)\s+(.+)$', line)
            if not matched:
                continue
            pid, command = matched.groups()
            if int(pid) == os.getpid():
                continue
            try:
                tokens = shlex.split(command)
            except ValueError:
                continue
            if (len(tokens) >= 2 and Path(tokens[0]).name.startswith('python')
                    and Path(tokens[1]).name in ('run_a.py', 'official_worker.py')):
                return True
        return False

    def supplement_priority():
        previous = json.loads(shared_priority.read_text()) if shared_priority.exists() else {}
        if previous.get('state') == 'completed':
            return True
        if previous.get('state') in ('running', 'failed', 'stopped'):
            raise RuntimeError('Inspect the existing shared priority status before starting another writer')
        command = [str(ROOT / 'paper/local/a-blackwell-env/bin/python'),
                   str(ROOT / 'results/A/scripts/run_a.py'), '--phase', 'priority',
                   '--datasets', 'ecom-offers', 'sberbank-housing',
                   '--models', 'mlp', 'tabm', '--workers', '2']
        shared_priority.write_text(json.dumps({'state': 'running', 'command': command,
                                               'started_at': dt.datetime.now(ZONE).isoformat()}, indent=2) + '\n')
        with (logs / 'shared_tabred_priority.log').open('a') as stream:
            child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            while child.poll() is None:
                if dt.datetime.now(ZONE) >= CUTOFF or (logs / 'MONITOR_STOP').exists():
                    child.send_signal(signal.SIGINT)
                    try:
                        child.wait(timeout=45)
                    except subprocess.TimeoutExpired:
                        raise RuntimeError('Shared priority backup stop timed out; inspect its children')
                    shared_priority.write_text(json.dumps({'state': 'stopped', 'returncode': child.returncode}, indent=2) + '\n')
                    return False
                time.sleep(15)
        state = 'completed' if child.returncode == 0 else 'failed'
        shared_priority.write_text(json.dumps({'state': state, 'returncode': child.returncode,
                                               'finished_at': dt.datetime.now(ZONE).isoformat()}, indent=2) + '\n')
        if child.returncode:
            raise RuntimeError('Shared priority failed; inspect shared_tabred_priority.log')
        return True

    while dt.datetime.now(ZONE) < CUTOFF and not (logs / 'MONITOR_STOP').exists():
        evidence = json.loads(receipt.read_text()) if receipt.exists() else {}
        first_priority_done = (bootstrap.exists() and 'Priority experiments completed:'
                               in bootstrap.read_text(errors='replace'))
        shared_ready = {'ecom-offers', 'sberbank-housing'}.issubset(evidence.get('datasets', {}))
        priority_done = (shared_priority.exists()
                         and json.loads(shared_priority.read_text()).get('state') == 'completed')
        if first_priority_done and shared_ready and not priority_done and not has_training():
            print('Supplementing the two ready shared baseline datasets', flush=True)
            if not supplement_priority():
                return
            priority_done = True
        complete = (evidence.get('completed_at') and set(evidence.get('datasets', {})) == DATASETS
                    and all((ROOT / 'paper/data' / name / file).is_file()
                            for name in DATASETS
                            for file in ('info.json', 'Y_train.npy', 'Y_val.npy', 'Y_test.npy', 'READY')))
        state = {'timestamp': dt.datetime.now(ZONE).isoformat(),
                 'state': 'shared_tabred_ready' if complete else 'waiting_for_shared_tabred',
                 'prepared_datasets': sorted(evidence.get('datasets', {}))}
        temporary = logs / 'shared_tabred_gate_status.json.tmp'
        temporary.write_text(json.dumps(state, indent=2) + '\n')
        temporary.replace(logs / 'shared_tabred_gate_status.json')
        print(json.dumps(state), flush=True)
        if complete and priority_done:
            os.chdir(ROOT)
            os.execv(sys.executable, [sys.executable, str(ROOT / 'results/A/scripts/supervise_a.py')])
        time.sleep(30)
    print('Stopped at the existing backup deadline or stop marker', flush=True)


if __name__ == '__main__':
    main()
