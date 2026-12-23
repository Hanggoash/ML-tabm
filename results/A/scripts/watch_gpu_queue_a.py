"""Observe one Task A queue and allow bounded, verified transient recovery."""
import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from prepare_a import ROOT, selected_rows, require_branch_a
from run_a import completed_rows
from renew_runtime_a import process_table
from runtime_policy_a import ZONE, training_cutoff
from watch_gpu_ram_a import resources, recover, write_status

MAX_RESTARTS = 2


def owners():
    result = []
    for info in process_table().values():
        args = info['command']
        if not args or info['state'] in ('Z', 'X') or not Path(args[0]).name.startswith('python'):
            continue
        names = {Path(arg).name for arg in args[1:]}
        if names.intersection({'run_a.py', 'official_worker.py'}) and '--dry-run' not in args:
            result.append(info)
    return result


def remaining():
    pending = [row for row in selected_rows('core') if not completed_rows([row])]
    missing_data = sorted({row['data_directory'] for row in pending
                           if not (ROOT/'paper'/row['data_directory']).is_dir()})
    return pending, missing_data


def recovery_reason():
    statuses = list((ROOT/'results/A').glob('run_status_core_*.json'))
    if not statuses:
        return False, 'no_verified_previous_run'
    latest = max(statuses, key=lambda path: path.stat().st_mtime)
    outcomes = json.loads(latest.read_text()).get('outcomes', [])
    failed = [item for item in outcomes if item.get('status') == 'failed']
    if not failed:
        return bool(outcomes), 'completed_scope_has_remaining_work'
    resource_failure = False
    unknown = []
    for item in failed:
        message = item.get('error') or ''
        relative = Path(item.get('log') or '.')
        if relative.is_absolute() or '..' in relative.parts or not str(relative).startswith('results/A/logs/'):
            unknown.append('unverified_failure_log')
            continue
        log = ROOT/relative
        # Bound diagnostic reads; outputs and credentials are never uploaded.
        if log.is_file():
            with log.open('rb') as stream:
                stream.seek(max(0, log.stat().st_size-16384))
                message += stream.read().decode(errors='replace')
        lowered = message.lower()
        if 'disk reserve reached' in lowered or 'no space left on device' in lowered or '[errno 28]' in lowered:
            resource_failure = True
        elif 'gpu admission stopped for draining or final backup' not in lowered:
            unknown.append(item.get('error') or 'unknown_failure')
    return resource_failure and not unknown, ('transient_disk_pressure' if resource_failure and not unknown
                                               else 'unclassified_failure_requires_attention')


def gpu_idle():
    output = subprocess.check_output(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used',
                                      '--format=csv,noheader,nounits'], text=True, timeout=10)
    if len(output.strip().splitlines()) != 1:
        raise RuntimeError('Exactly one GPU is required')
    utilization, memory = [float(value.strip()) for value in output.strip().split(',')]
    return utilization <= 5 and memory <= 2048, {'utilization': utilization, 'gpu_memory_mib': memory}


def original_locks_free(logs):
    handles = []
    try:
        for name in ('run_a.lock', 'run_a_fill.lock', 'run_a_supplement.lock'):
            stream = (logs/name).open('a')
            handles.append(stream)
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
    finally:
        for stream in handles:
            stream.close()


def cycle(logs):
    now = dt.datetime.now(ZONE)
    path = logs/'gpu_queue_health_status.json'
    previous = json.loads(path.read_text()) if path.exists() else {}
    value = {'checked_at': now.isoformat(), 'pid': os.getpid(),
             'training_cutoff': training_cutoff().isoformat(),
             'automatic_restarts': previous.get('automatic_restarts', 0),
             'last_launch_at': previous.get('last_launch_at')}

    def record(state, **details):
        value.update(state=state, **details)
        write_status(path, value)
        return value

    if now >= training_cutoff() or (logs/'MONITOR_STOP').exists():
        return record('stopped')
    current = owners()
    if current:
        return record('queue_or_worker_present', owner_pids=[info['pid'] for info in current])
    pending, missing_data = remaining()
    if not pending:
        return record('core_completed')
    if missing_data:
        return record('waiting_for_data', missing_data=missing_data)
    value['pending_configs'] = len(pending)
    permitted, reason = recovery_reason()
    value['recovery_reason'] = reason
    if not permitted:
        return record('needs_attention')
    if value['automatic_restarts'] >= MAX_RESTARTS:
        return record('restart_limit_reached')
    last = value['last_launch_at']
    if last and (now-dt.datetime.fromisoformat(last)).total_seconds() < 300:
        return record('restart_backoff')
    idle, gpu = gpu_idle()
    value.update(gpu)
    if not idle:
        return record('external_gpu_activity')
    if not original_locks_free(logs):
        return record('waiting_for_original_locks')
    confirming = ('confirming_missing_queue', 'waiting_for_resources', 'checkpoint_maintenance_has_lock')
    since = previous.get('missing_since') if previous.get('state') in confirming else None
    since = since or now.isoformat()
    if (now-dt.datetime.fromisoformat(since)).total_seconds() < 45:
        return record('confirming_missing_queue', missing_since=since)
    before = resources()
    if before['available_ram_gib'] < 22 and before['file_cache_gib'] >= 1:
        try:
            receipt = recover(logs, before)
        except BlockingIOError:
            return record('checkpoint_maintenance_has_lock', missing_since=since)
        value['cache_preparation'] = {key:item for key,item in receipt.items() if key != 'files'}
    ram = resources()
    free = shutil.disk_usage(ROOT/'paper').free/2**30
    if ram['available_ram_gib'] < 16 or free < 10:
        return record('waiting_for_resources', missing_since=since, resources=ram, free_disk_gib=free)
    if owners() or not original_locks_free(logs):
        return record('queue_appeared_before_launch')
    idle, _ = gpu_idle()
    if not idle:
        return record('external_gpu_activity')
    python = ROOT/'paper/local/a-blackwell-env/bin/python'
    if not python.is_file():
        return record('needs_attention', error='Verified training environment missing')
    datasets = sorted({row['dataset_split'] for row in pending})
    command = [str(python), '-u', str(ROOT/'results/A/scripts/run_a.py'), '--phase', 'core',
               '--datasets', *datasets, '--seeds', '15', '--workers', '4', '--memory-guard']
    with (logs/'gpu_queue_health_launch.log').open('a') as stream:
        child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                 stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    value.update(automatic_restarts=value['automatic_restarts']+1, last_launch_at=now.isoformat())
    event = record('launch_requested', child_pid=child.pid, command=command, missing_since=since)
    with (logs/'gpu_queue_health_events.jsonl').open('a') as stream:
        stream.write(json.dumps(event, ensure_ascii=False)+'\n')
    return event


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--interval', type=float, default=30)
    args = parser.parse_args()
    if args.interval < 30:
        parser.error('Keep at least a 30-second interval')
    require_branch_a()
    logs = ROOT/'results/A/logs'
    with (logs/'gpu_queue_health.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while dt.datetime.now(ZONE) < training_cutoff() and not (logs/'MONITOR_STOP').exists():
            try:
                state = cycle(logs)
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                path = logs/'gpu_queue_health_status.json'
                previous = json.loads(path.read_text()) if path.exists() else {}
                state = dict(previous, checked_at=dt.datetime.now(ZONE).isoformat(), pid=os.getpid(),
                             state='observation_failed', error=str(error))
                write_status(path, state)
            print(json.dumps(state, ensure_ascii=False), flush=True)
            if args.once or state['state'] in ('core_completed', 'stopped'):
                return
            time.sleep(args.interval)


if __name__ == '__main__':
    main()
