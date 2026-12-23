"""Keep the approved disk reserve by compacting newly completed A groups."""
import argparse
from runtime_policy_a import training_cutoff
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import compact_completed_checkpoints as compact

ZONE = dt.timezone(dt.timedelta(hours=8))
CUTOFF = training_cutoff()


def stopped(root, now=None):
    return ((now or dt.datetime.now(ZONE)) >= training_cutoff()
            or (root / 'results/A/logs/MONITOR_STOP').exists())


def available_ram():
    group = Path('/sys/fs/cgroup')
    limit = (group / 'memory.max').read_text().strip()
    return ((int(limit) - int((group / 'memory.current').read_text())) / 2**30
            if limit != 'max' else 0)


def processed_sizes(ledger):
    sizes = {}
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            record = json.loads(line)
            if record.get('status') == 'compacted':
                sizes[record['source']] = record['prepared_bytes']
            elif record.get('status') == 'already_compacted':
                sizes[record['source']] = record['source_bytes']
    return sizes


def pending_files(course, ledger):
    sizes = processed_sizes(ledger)
    return [path for path in sorted(course.rglob('checkpoint.pt'))
            if not path.is_symlink() and path.is_file()
            and sizes.get(str(path)) != path.stat().st_size]


def status(path, state, **details):
    value = {'timestamp': dt.datetime.now(ZONE).isoformat(), 'pid': os.getpid(),
             'state': state, **details}
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    os.replace(temporary, path)


def cycle(root, trigger_gib=14):
    logs = root / 'results/A/logs'
    state = logs / 'checkpoint_compaction_daemon_status.json'
    free = shutil.disk_usage(root).free / 2**30
    if stopped(root):
        status(state, 'stopped_for_backup', free_disk_gib=free)
        return
    if free >= trigger_gib:
        status(state, 'reserve_available', free_disk_gib=free)
        return
    ram = available_ram()
    if ram < 16:
        status(state, 'waiting_for_ram', free_disk_gib=free, available_ram_gib=ram)
        return
    with (logs / 'checkpoint_compaction.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            status(state, 'waiting_for_patrol_compaction', free_disk_gib=free)
            return
        if not compact.POLICY.exists() or json.loads(compact.POLICY.read_text()).get('compact_optimizer_after_done') is not True:
            raise PermissionError('Approved completed-group retention policy is required')
        ledger = logs / 'checkpoint_compaction.jsonl'
        changed = 0
        saved = 0
        for path in pending_files(compact.COURSE, ledger):
            if stopped(root):
                break
            # Recheck RAM between checkpoints; healthy GPU/CPU workers take priority.
            if available_ram() < 16:
                break
            try:
                compact.validate_ready(path)
            except (ValueError, OSError):
                continue
            record = compact.apply(compact.prepare(path, path.parent))
            with ledger.open('a') as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                stream.flush()
            if record['status'] == 'compacted':
                changed += 1
                saved += record['saved_bytes']
        status(state, 'compacted' if changed else 'waiting_for_completed_groups',
               compacted=changed, saved_bytes=saved, available_ram_gib=available_ram(),
               free_disk_before_gib=free, free_disk_gib=shutil.disk_usage(root).free / 2**30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--interval', type=float, default=60)
    parser.add_argument('--trigger-gib', type=float, default=14)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if args.interval < 10 or args.trigger_gib < 10:
        parser.error('Keep at least a 10-second interval and the 10-GiB reserve')
    root = compact.ROOT
    if subprocess.check_output(['git', '-C', str(root), 'branch', '--show-current'], text=True).strip() != 'A':
        raise RuntimeError('Expected branch A')
    logs = root / 'results/A/logs'
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / 'checkpoint_compaction_daemon.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not stopped(root):
            try:
                cycle(root, args.trigger_gib)
            except Exception as error:
                status(logs / 'checkpoint_compaction_daemon_status.json', 'failed', error=str(error))
                raise
            if args.once:
                return
            # Short sleeps make the cutoff and MONITOR_STOP responsive.
            for _ in range(max(1, int(args.interval))):
                if stopped(root):
                    break
                time.sleep(1)
        status(logs / 'checkpoint_compaction_daemon_status.json', 'stopped_for_backup')


if __name__ == '__main__':
    main()
