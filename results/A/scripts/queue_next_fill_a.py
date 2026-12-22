"""Hand off to one tested supplemental batch when the current batch releases its lock."""
import argparse
import datetime as dt
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from prepare_a import ROOT, RESULTS, MODELS, require_branch_a, selected_rows
from run_a import completed_rows, validate_supplement_fill

ZONE = dt.timezone(dt.timedelta(hours=8))
CUTOFF = dt.datetime(2026, 12, 23, 12, 0, tzinfo=ZONE)


def owners(proc=Path('/proc')):
    found = []
    for path in proc.iterdir():
        if not path.name.isdigit():
            continue
        try:
            tokens = (path/'cmdline').read_bytes().split(b'\0')
            tokens = [token.decode() for token in tokens if token]
        except (OSError, UnicodeError):
            continue
        script = 1
        while script < len(tokens) and tokens[script] in ('-u','-B','-E','-s','-S','-I','-O','-OO'):
            script += 1
        if (len(tokens) > script and Path(tokens[0]).name.startswith('python')
                and Path(tokens[script]).name == 'run_a.py' and '--dry-run' not in tokens):
            found.append({'pid': int(path.name), 'tokens': tokens})
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--interval', type=float, default=15)
    args = parser.parse_args()
    if not 1 <= args.workers <= 2 or not 1 <= len(args.datasets) <= 2 or args.interval < 1:
        parser.error('Use 1–2 datasets/workers and an interval of at least one second')
    require_branch_a()
    args.phase, args.models, args.seeds = 'core', list(MODELS[2:]), 15
    rows = selected_rows(args.phase, args.datasets, args.models)
    if len(rows) != len(set(args.datasets))*2:
        raise ValueError('Requested datasets must have both official embedding configurations')
    command = [str(ROOT/'paper/local/a-blackwell-env/bin/python'),
               str(RESULTS/'scripts/run_a.py'), '--phase', 'core', '--models', *args.models,
               '--datasets', *args.datasets, '--workers', str(args.workers), '--supplement-fill']
    logs = RESULTS/'logs'
    status_path = logs/'gpu_next_fill_status.json'

    def record(state, **details):
        value = {'timestamp': dt.datetime.now(ZONE).isoformat(), 'state': state,
                 'command': command, **details}
        temporary = status_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
        temporary.replace(status_path)
        print(json.dumps(value, ensure_ascii=False), flush=True)

    with (logs/'gpu_next_fill.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            if dt.datetime.now(ZONE) >= CUTOFF or (logs/'MONITOR_STOP').exists():
                record('stopped_before_launch'); return
            active = owners()
            if any(not any(flag in owner['tokens'] for flag in ('--disjoint-fill','--supplement-fill'))
                   for owner in active):
                record('yielded_to_full_core', owners=active); return
            if not active:
                record('yielded_to_full_core', reason='All finite fill queues ended; let the full core refill four slots')
                return
            if rows and completed_rows(rows):
                record('already_completed'); return
            if any('--supplement-fill' in owner['tokens'] for owner in active):
                record('waiting_for_current_supplement', owners=active)
                time.sleep(args.interval); continue
            with (logs/'run_a_supplement.lock').open('a') as admission:
                try:
                    fcntl.flock(admission, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    record('waiting_for_existing_admission_lock', owners=active)
                    time.sleep(args.interval); continue
            free_disk = shutil.disk_usage(ROOT).free/2**30
            cgroup = Path('/sys/fs/cgroup')
            used = int((cgroup/'memory.current').read_text())/2**30
            limit_text = (cgroup/'memory.max').read_text().strip()
            limit = int(limit_text)/2**30 if limit_text != 'max' else None
            gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free',
                                           '--format=csv,noheader,nounits'], text=True)
            free_gpu = float(gpu.strip())/1024
            if free_disk < 10 or free_gpu < 12 or (limit is not None and limit-used < 24):
                record('waiting_for_resource_reserve', free_disk_gib=free_disk,
                       free_gpu_gib=free_gpu, used_ram_gib=used, limit_ram_gib=limit)
                time.sleep(args.interval); continue
            try:
                validate_supplement_fill(args, rows)
            except ValueError as error:
                record('waiting_for_safe_admission', reason=str(error), owners=active)
                time.sleep(args.interval); continue
            # The child acquires the existing exclusive locks and reruns validation.
            # A racing full-core process may win admission; never force or bypass it.
            with (logs/'core_next_supplement.log').open('a') as stream:
                child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
                record('launch_requested', pid=child.pid)
                code = child.wait()
            if code:
                tail = (logs/'core_next_supplement.log').read_text(errors='replace')[-2000:]
                if 'already running' in tail:
                    record('waiting_after_admission_race', pid=child.pid, returncode=code)
                    time.sleep(args.interval); continue
                record('launch_or_training_failed', pid=child.pid, returncode=code,
                       log='results/A/logs/core_next_supplement.log'); return
            record('completed', pid=child.pid, returncode=code); return


if __name__ == '__main__':
    main()
