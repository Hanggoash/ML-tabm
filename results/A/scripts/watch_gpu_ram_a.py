"""Maintain RAM headroom using clean, fully completed Task A checkpoints."""
import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from compact_completed_checkpoints import validate_ready
from prepare_a import ROOT, require_branch_a
from runtime_policy_a import training_cutoff, ZONE
from renew_runtime_a import process_table


def resources():
    group = Path('/sys/fs/cgroup')
    limit = (group/'memory.max').read_text().strip()
    if limit == 'max':
        raise RuntimeError('A finite instance RAM limit is required')
    values = dict((key, int(value)) for key, value in
                  (line.split() for line in (group/'memory.stat').read_text().splitlines()))
    return {'available_ram_gib': (int(limit)-int((group/'memory.current').read_text()))/2**30,
            'anon_gib': values.get('anon', 0)/2**30,
            'file_cache_gib': values.get('file', 0)/2**30}


def write_status(path, value):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    os.replace(pending, path)


def recover(logs, before, max_bytes=8*2**30, target_gib=24):
    advised, processed, skipped = 0, [], 0
    with (logs/'checkpoint_compaction.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        history_path = logs/'gpu_ram_cache_advice_history.json'
        history = json.loads(history_path.read_text()) if history_path.exists() else {}
        files = []
        for path in (ROOT/'paper/exp/course/A').rglob('checkpoint.pt'):
            try:
                if path.is_file() and not path.is_symlink():
                    files.append(path)
            except OSError:
                continue
        files.sort(key=lambda path: path.stat().st_mtime, reverse=True)
        for path in files:
            if resources()['available_ram_gib'] >= target_gib or advised >= max_bytes:
                break
            if dt.datetime.now(ZONE) >= training_cutoff() or (logs/'MONITOR_STOP').exists():
                break
            try:
                validate_ready(path)
            except (ValueError, OSError):
                skipped += 1
                continue
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            try:
                original = os.fstat(fd)
                relative = path.relative_to(ROOT).as_posix()
                identity = [original.st_ino, original.st_size, original.st_mtime_ns]
                prior = history.get(relative, {})
                offset = 0
                now = dt.datetime.now(ZONE)
                if prior.get('identity') == identity and (now-dt.datetime.fromisoformat(
                        prior['advised_at'])).total_seconds() < 900:
                    offset = prior['advised_length']
                length = min(original.st_size-offset, max_bytes-advised)
                if length <= 0:
                    continue
                os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
                actual = os.fstat(fd)
                if (original.st_ino, original.st_size, original.st_mtime_ns) != (
                        actual.st_ino, actual.st_size, actual.st_mtime_ns):
                    raise RuntimeError('Checkpoint identity changed during cache advice')
                advised += length
                processed.append(relative)
                history[relative] = {'identity': identity, 'advised_length': offset+length,
                                     'advised_at': now.isoformat()}
            finally:
                os.close(fd)
        write_status(history_path, history)
    return {'before': before, 'after': resources(), 'advised_files': len(processed),
            'advised_bytes': advised, 'files': processed, 'skipped_unready_files': skipped,
            'file_metadata_unchanged': True, 'training_processes_stopped': False,
            'queue_locks_bypassed': False, 'target_ram_gib': target_gib}


def cycle(logs):
    now = dt.datetime.now(ZONE)
    path = logs/'gpu_ram_cache_guard_status.json'
    previous = json.loads(path.read_text()) if path.exists() else {}
    state = {'checked_at': now.isoformat(), 'pid': os.getpid(),
             'training_cutoff': training_cutoff().isoformat(),
             'last_recovery_at': previous.get('last_recovery_at')}

    def record(reason, **extra):
        state.update(state=reason, **extra)
        write_status(path, state)
        return state

    processes = process_table()
    controllers, workers = [], []
    for info in processes.values():
        args = info['command']
        if not args or info['state'] in ('Z', 'X') or not Path(args[0]).name.startswith('python'):
            continue
        names = [Path(arg).name for arg in args[1:]]
        if ('run_a.py' in names and '--dry-run' not in args
                and '--recover-after-current' not in args):
            controllers.append(info)
        if 'official_worker.py' in names:
            workers.append(info)
    handoff = logs/'renewal_transition_status.json'
    if handoff.exists():
        queue_state = json.loads(handoff.read_text()).get('groups', {}).get('gpu', {}).get('state')
        if queue_state == 'exited' and not controllers:
            return record('waiting_for_gpu_queue')

    source = logs/'gpu_admission_status.json'
    if not source.exists():
        return record('no_admission_status')
    admission = json.loads(source.read_text())
    age = (now-dt.datetime.fromisoformat(admission['timestamp'])).total_seconds()
    if not 0 <= age <= 30:
        return record('stale_admission_status', admission_age_seconds=age)
    active = admission.get('active', {})
    if not active and not admission.get('waiting'):
        return record('no_training_groups')
    if len(active) > 4:
        return record('unexpected_concurrency')
    before = resources()
    state['resources'] = before
    state['free_disk_gib'] = shutil.disk_usage(ROOT/'paper').free/2**30
    if before['available_ram_gib'] >= 22:
        return record('ram_headroom_available')
    if before['file_cache_gib'] < 1:
        return record('insufficient_file_cache_to_advise')
    if len(controllers) != 1 or controllers[0]['state'] in ('T', 't'):
        return record('queue_not_healthy', controller_pids=[x['pid'] for x in controllers],
                      worker_pids=[x['pid'] for x in workers])
    controller = controllers[0]
    worker_pids = {item['pid'] for item in workers}
    active_pids = {item.get('pid') for item in active.values()}
    if worker_pids != active_pids or any(item['ppid'] != controller['pid'] or
            item['state'] in ('T', 't') for item in workers):
        return record('worker_admission_mismatch', controller_pid=controller['pid'],
                      worker_pids=sorted(worker_pids))
    output = subprocess.check_output(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used',
                                      '--format=csv,noheader,nounits'], text=True, timeout=10)
    if len(output.strip().splitlines()) != 1:
        raise RuntimeError('Exactly one GPU is required')
    utilization, memory = [float(x.strip()) for x in output.strip().split(',')]
    mode = 'ram_pressure'
    state.update(mode=mode, utilization=utilization, gpu_memory_mib=memory,
                 controller_pid=controller['pid'], worker_pids=sorted(worker_pids))
    # Cache advice touches only completed groups; current GPU load is diagnostic.
    observation_states = ('confirming_persistent_ram_pressure',
                          'recovery_cooldown', 'checkpoint_maintenance_has_lock')
    idle_since = previous.get('idle_since') if (previous.get('state') in observation_states and
                 previous.get('mode') == mode and previous.get('controller_pid') == controller['pid']) else None
    idle_since = idle_since or now.isoformat()
    if (now-dt.datetime.fromisoformat(idle_since)).total_seconds() < 20:
        return record('confirming_persistent_'+mode, idle_since=idle_since)
    last = previous.get('last_recovery_at')
    if last and (now-dt.datetime.fromisoformat(last)).total_seconds() < 60:
        return record('recovery_cooldown', idle_since=idle_since)
    try:
        receipt = recover(logs, before)
    except BlockingIOError:
        return record('checkpoint_maintenance_has_lock', idle_since=idle_since)
    state['last_recovery_at'] = now.isoformat()
    with (logs/'gpu_ram_cache_recoveries.jsonl').open('a') as stream:
        stream.write(json.dumps({'checked_at': now.isoformat(),
                                **{k:v for k,v in receipt.items() if k != 'files'}},
                               ensure_ascii=False)+'\n')
    return record('completed_checkpoint_cache_advised', recovery=receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--interval', type=float, default=30)
    args = parser.parse_args()
    if args.interval < 30:
        parser.error('Keep at least a 30-second observation interval')
    require_branch_a()
    logs = ROOT/'results/A/logs'
    with (logs/'gpu_ram_cache_guard.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while dt.datetime.now(ZONE) < training_cutoff() and not (logs/'MONITOR_STOP').exists():
            try:
                state = cycle(logs)
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                status = logs/'gpu_ram_cache_guard_status.json'
                previous = json.loads(status.read_text()) if status.exists() else {}
                state = {'checked_at': dt.datetime.now(ZONE).isoformat(), 'pid': os.getpid(),
                         'state': 'observation_failed', 'error': str(error),
                         'last_recovery_at': previous.get('last_recovery_at')}
                write_status(status, state)
            print(json.dumps({k:v for k,v in state.items() if k != 'recovery'},
                             ensure_ascii=False), flush=True)
            if args.once:
                return
            time.sleep(args.interval)


if __name__ == '__main__':
    main()
