"""Wait for the current recovery to finish, then run one normal locked queue."""
import argparse
from runtime_policy_a import training_cutoff
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from prepare_a import ROOT, RESULTS, selected_rows, preflight, require_branch_a
from run_a import training_owners

ZONE = datetime.timezone(datetime.timedelta(hours=8))
CUTOFF = training_cutoff()


def stopped(logs, now=None):
    return (logs / 'MONITOR_STOP').exists() or (now or datetime.datetime.now(ZONE)) >= training_cutoff()


def blockers(exclude=None, proc=Path('/proc')):
    return training_owners(proc=proc, exclude=exclude)


def command_for(rows, executable=sys.executable, workers=4):
    datasets = sorted({row['dataset_split'] for row in rows})
    return [executable, str(RESULTS / 'scripts/run_a.py'), '--phase', 'core',
            '--datasets', *datasets, '--seeds', '15', '--workers', str(workers), '--memory-guard']


def execute_once(command, logs, record, *, should_stop=None, owners=None, launch=None, poll=15):
    should_stop = should_stop or (lambda: stopped(logs))
    owners = owners or (lambda: blockers(exclude=os.getpid()))
    launch = launch or (lambda stream: subprocess.Popen(
        command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT))
    while not should_stop():
        current = owners()
        if current:
            record('waiting_for_current_recovery', owners=current)
            time.sleep(poll)
            continue
        # The normal child obtains the original three queue locks. No bypass.
        with (logs / 'core_memory_next.log').open('a') as stream:
            child = launch(stream)
            record('launch_requested', pid=child.pid)
            while child.poll() is None:
                if should_stop():
                    child.send_signal(signal.SIGINT)
                    child.wait(timeout=45)
                    record('stopped_for_backup', pid=child.pid, returncode=child.returncode)
                    return
                time.sleep(poll)
        record('completed' if child.returncode == 0 else 'failed',
               pid=child.pid, returncode=child.returncode)
        return  # One handoff, never a loop of failed training retries.
    record('stopped_before_launch')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    require_branch_a()
    logs = RESULTS / 'logs'
    rows = selected_rows('core')
    report = preflight(rows, gpu=False, min_free_gb=10)
    (logs / 'core_memory_next_preflight.json').write_text(json.dumps(report, indent=2) + '\n')
    if not report['ready']:
        raise RuntimeError('Next core preflight failed: ' + json.dumps(report['errors']))
    if args.preflight_only:
        print(json.dumps({'ready': True, 'selected_configs': len(rows)}, ensure_ascii=False))
        return
    command = command_for(rows)
    source = RESULTS / 'scripts/run_a.py'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()

    def record(state, **details):
        value = {'timestamp': datetime.datetime.now(ZONE).isoformat(), 'state': state,
                 'controller_pid': os.getpid(), 'command': command,
                 'source_sha256': digest, 'selected_configs': len(rows), **details}
        temp = logs / 'core_memory_next_status.tmp'
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
        temp.replace(logs / 'core_memory_next_status.json')
        print(json.dumps(value, ensure_ascii=False), flush=True)

    with (logs / 'core_memory_next.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute_once(command, logs, record)


if __name__ == '__main__':
    main()
