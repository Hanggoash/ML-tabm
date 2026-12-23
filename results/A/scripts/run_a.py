"""Run Task A dataset groups, reusing complete seeds without overwriting results."""

import argparse
from runtime_policy_a import training_cutoff
import datetime
import fcntl
import json
import os
import shutil
import signal
import shlex
import subprocess
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from prepare_a import PAPER, RESULTS, ROOT, MODELS, ALL_MODELS, PRIORITY, preflight
from prepare_a import load_config, require_branch_a, selected_rows


def gpu_oom(text):
    lowered = text.lower()
    return ('cuda out of memory' in lowered
            or 'cuda error: out of memory' in lowered
            or 'torch.outofmemoryerror' in lowered)


def wait_for_disk_reserve(path, minimum_gib, stop, logs, dataset, interval=5):
    """Wait for approved checkpoint maintenance without stopping healthy jobs."""
    waiting, last_record = False, 0
    while True:
        now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
        if stop.is_set() or (logs / 'MONITOR_STOP').exists() or now >= training_cutoff():
            raise RuntimeError('Disk reserve wait stopped for draining or final backup')
        free = shutil.disk_usage(path).free / 2**30
        if free >= minimum_gib:
            if waiting:
                record = {'timestamp': now.isoformat(), 'dataset': dataset,
                          'state': 'disk_reserve_restored', 'free_disk_gib': free}
                with (logs / 'disk_reserve_waits.jsonl').open('a') as stream:
                    fcntl.flock(stream, fcntl.LOCK_EX)
                    stream.write(json.dumps(record) + '\n')
            return
        if not waiting or time.monotonic() - last_record >= 60:
            record = {'timestamp': now.isoformat(), 'dataset': dataset,
                      'state': 'waiting_for_disk_reserve', 'free_disk_gib': free,
                      'minimum_gib': minimum_gib}
            with (logs / 'disk_reserve_waits.jsonl').open('a') as stream:
                fcntl.flock(stream, fcntl.LOCK_EX)
                stream.write(json.dumps(record) + '\n')
            last_record = time.monotonic()
        waiting = True
        stop.wait(interval)


def training_owners(proc=Path('/proc'), exclude=None):
    owners = []
    for path in proc.iterdir():
        if not path.name.isdigit() or int(path.name) == exclude:
            continue
        try:
            tokens = [x.decode() for x in (path / 'cmdline').read_bytes().split(b'\0') if x]
        except (OSError, UnicodeError):
            continue
        script = 1
        while script < len(tokens) and tokens[script] in ('-u', '-B', '-E', '-s', '-S', '-I', '-O', '-OO'):
            script += 1
        if (len(tokens) > script and Path(tokens[0]).name.startswith('python')
                and Path(tokens[script]).name in ('run_a.py', 'official_worker.py')
                and '--dry-run' not in tokens):
            owners.append({'pid': int(path.name), 'tokens': tokens})
    return owners


class GPUAdmission:
    """Reserve estimated peaks inside the existing exclusive core queue."""

    def __init__(self, logs, stop, probe=None, interval=5):
        self.logs, self.stop, self.interval = logs, stop, interval
        self.condition = threading.Condition()
        self.active, self.pending, self.waiting = {}, [], {}
        self.sequence = 0
        self.probe = probe or self.resources
        self.profile_path = logs / 'gpu_admission_profiles.json'
        self.profiles = json.loads(self.profile_path.read_text()) if self.profile_path.exists() else {}

    @staticmethod
    def resources():
        output = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.total,memory.used',
                                          '--format=csv,noheader,nounits'], text=True, timeout=10)
        rows = output.strip().splitlines()
        if len(rows) != 1:
            raise RuntimeError('Memory admission requires exactly one GPU')
        total, used = map(float, rows[0].split(','))
        output = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory',
                                          '--format=csv,noheader,nounits'], text=True, timeout=10)
        pids = {}
        for line in output.splitlines():
            pid, memory = line.split(',')
            pids[int(pid)] = float(memory)
        cgroup = Path('/sys/fs/cgroup')
        limit = (cgroup / 'memory.max').read_text().strip()
        if limit == 'max':
            raise RuntimeError('A finite instance RAM limit is required')
        available = (int(limit) - int((cgroup / 'memory.current').read_text())) / 2**30
        return {'total_mib': total, 'used_mib': used, 'pids': pids,
                'available_ram_gib': available, 'free_disk_gib': shutil.disk_usage(PAPER).free / 2**30}

    def required(self, key):
        # Admission estimates, not experimental measurements. Known large jobs
        # reserve more; live PID memory and future OOMs refine these estimates.
        estimates = {'tabm::tabred/homecredit-default': 16384,
                     'tabm-mini-piecewiselinear::tabred/delivery-eta': 24000,
                     'tabm-mini-piecewiselinear::tabred/cooking-time': 4096,
                     'tabm::black-friday': 4096}
        estimate = estimates.get(key, 6144)
        if key.endswith('::tabred/homecredit-default') and 'piecewiselinear::' in key:
            estimate = 20000
        profile = self.profiles.get(key, {})
        return max(estimate, profile.get('observed_peak_mib', 0) * 1.15 + 1024,
                   profile.get('oom_required_mib', 0))

    @staticmethod
    def admissible(resource, active, required, exclusive=False, pending=False):
        if resource['available_ram_gib'] < 16 or resource['free_disk_gib'] < 10:
            return False
        if exclusive:
            return not active and resource['used_mib'] <= 2048
        if pending or any(value.get('exclusive') for value in active.values()):
            return False
        managed = sum(resource['pids'].get(value.get('pid'), 0) for value in active.values())
        external = max(0, resource['used_mib'] - managed)
        reserved = sum(max(value['required_mib'], resource['pids'].get(value.get('pid'), 0))
                       for value in active.values())
        return external + reserved + required <= resource['total_mib'] - 2048

    def record(self, event, resource=None, **details):
        value = {'timestamp': datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
                 'event': event, 'active': self.active, 'pending_exclusive': self.pending,
                 'waiting': self.waiting, 'resources': resource, **details}
        text = json.dumps(value, ensure_ascii=False)
        temporary = self.logs / 'gpu_admission_status.tmp'
        temporary.write_text(text + '\n')
        temporary.replace(self.logs / 'gpu_admission_status.json')
        with (self.logs / 'gpu_admission_events.jsonl').open('a') as stream:
            stream.write(text + '\n')

    def check_stop(self):
        zone = datetime.timezone(datetime.timedelta(hours=8))
        if (self.stop.is_set() or (self.logs / 'MONITOR_STOP').exists()
                or datetime.datetime.now(zone) >= training_cutoff()):
            raise RuntimeError('GPU admission stopped for draining or final backup')

    def acquire(self, key, exclusive=False):
        with self.condition:
            self.sequence += 1
            token = str(self.sequence)
            self.waiting[token] = {'key': key, 'exclusive': exclusive}
            try:
                while True:
                    self.check_stop()
                    resource = self.probe()
                    required = self.required(key)
                    effective_exclusive = exclusive or required > resource['total_mib'] - 4096
                    if effective_exclusive and key not in self.pending:
                        self.pending.append(key)
                    self.waiting[token]['exclusive'] = effective_exclusive
                    first = not self.pending or self.pending[0] == key
                    if first and self.admissible(resource, self.active, required, effective_exclusive, bool(self.pending)):
                        if key in self.pending:
                            self.pending.remove(key)
                        self.active[token] = {'key': key, 'required_mib': required,
                                              'pid': None, 'exclusive': effective_exclusive, 'peak_mib': 0}
                        self.waiting.pop(token)
                        self.record('admitted', resource, token=token, key=key)
                        return token
                    self.record('waiting_for_memory', resource, token=token, key=key)
                    self.condition.wait(timeout=self.interval)
            except BaseException:
                self.waiting.pop(token, None)
                raise

    def attach(self, token, pid):
        with self.condition:
            self.active[token]['pid'] = pid
            self.record('worker_started', token=token, pid=pid)

    def sample(self, token):
        with self.condition:
            try:
                resource = self.probe()
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                self.record('probe_failed_preserved_worker', token=token, error=str(error))
                return
            entry = self.active[token]
            entry['peak_mib'] = max(entry['peak_mib'], resource['pids'].get(entry['pid'], 0))
            self.record('sample', resource, token=token)

    def release(self, token, retry=False):
        with self.condition:
            entry = self.active.pop(token)
            key = entry['key']
            profile = self.profiles.setdefault(key, {})
            profile['observed_peak_mib'] = max(profile.get('observed_peak_mib', 0), entry['peak_mib'])
            if retry:
                if key not in self.pending:
                    self.pending.append(key)
                profile['oom_required_mib'] = max(profile.get('oom_required_mib', 0), entry['required_mib'] * 1.5)
            self.profile_path.write_text(json.dumps(self.profiles, ensure_ascii=False, indent=2) + '\n')
            self.record('oom_waiting_for_exclusive_retry' if retry else 'worker_released', token=token, key=key)
            self.condition.notify_all()


def recover_after_current(args, rows):
    """Wait for every current writer; the child still acquires all normal locks."""
    logs = RESULTS / 'logs'
    logs.mkdir(exist_ok=True)
    report = preflight(rows, gpu=False, min_free_gb=args.min_free_gb)
    (logs / 'core_memory_recovery_preflight.json').write_text(json.dumps(report, indent=2) + '\n')
    if not report['ready']:
        raise RuntimeError('Recovery preflight failed: ' + json.dumps(report['errors']))
    command = [sys.executable, str(RESULTS / 'scripts/run_a.py'), '--phase', 'core',
               '--datasets', *args.datasets, '--seeds', str(args.seeds), '--workers', str(args.workers), '--memory-guard']
    if args.models:
        command += ['--models', *args.models]

    def record(state, **details):
        value = {'timestamp': datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
                 'state': state, 'command': command, **details}
        temporary = logs / 'core_memory_recovery_status.tmp'
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
        temporary.replace(logs / 'core_memory_recovery_status.json')
        print(json.dumps(value, ensure_ascii=False), flush=True)

    def stopped():
        zone = datetime.timezone(datetime.timedelta(hours=8))
        return ((logs / 'MONITOR_STOP').exists()
                or datetime.datetime.now(zone) >= training_cutoff())

    with (logs / 'core_memory_recovery.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not stopped():
            owners = training_owners(exclude=os.getpid())
            if owners:
                record('waiting_for_current_writers', owners=owners)
                time.sleep(15)
                continue
            with (logs / 'core_memory_recovery.log').open('a') as stream:
                child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
                record('launch_requested', pid=child.pid)
                while child.poll() is None:
                    if stopped():
                        child.send_signal(signal.SIGINT)
                        child.wait(timeout=45)
                        record('stopped_for_backup', pid=child.pid, returncode=child.returncode)
                        return
                    time.sleep(10)
            tail = (logs / 'core_memory_recovery.log').read_text(errors='replace')[-3000:]
            if child.returncode and 'already running' in tail:
                record('waiting_after_lock_race', pid=child.pid, returncode=child.returncode)
                time.sleep(15)
                continue
            record('completed' if child.returncode == 0 else 'failed', pid=child.pid, returncode=child.returncode)
            return
        record('stopped_before_launch')


def completed_rows(group):
    """Verify durable completion before treating an owner's slot as released."""
    for row in group:
        evaluation = (ROOT / row['config']).parent
        expected = load_config(evaluation / '0.toml')
        for seed in range(15):
            output = evaluation / str(seed)
            if not all((output / name).is_file() for name in ('DONE', 'report.json', 'predictions.npz')):
                return False
            if json.loads((output / 'report.json').read_text())['config'] != expected | {'seed': seed}:
                return False
        for ensemble in range(3):
            output = evaluation.parent / '0-ensemble-5' / str(ensemble)
            if not all((output / name).is_file() for name in ('DONE', 'report.json')):
                return False
            if json.loads((output / 'report.json').read_text())['config']['seeds'] != list(range(5*ensemble, 5*ensemble+5)):
                return False
    return True


def validate_supplement_fill(args, rows):
    """Allow one disjoint batch beside an existing, bounded embedding fill."""
    if (args.phase != 'core' or set(args.models or ()) != set(MODELS[2:])
            or args.seeds != 15 or not 1 <= args.workers <= 2 or not args.datasets):
        raise ValueError('Supplement requires both embedding models, 15 seeds and 1–2 workers')
    zone = datetime.timezone(datetime.timedelta(hours=8))
    if ((RESULTS / 'logs/MONITOR_STOP').exists()
            or datetime.datetime.now(zone) >= training_cutoff()):
        raise ValueError('Supplement stopped at backup deadline or stop marker')
    priority = defaultdict(list)
    for row in selected_rows('priority'):
        priority[row['dataset_split']].append(row)
    selected = {row['dataset_split'] for row in rows}
    if not selected.issubset(priority) or not all(completed_rows(priority[name]) for name in selected):
        raise ValueError('Supplement datasets must have complete common9 baselines and ensembles')
    owners = []
    for line in subprocess.check_output(['ps', '-eo', 'pid,args'], text=True).splitlines()[1:]:
        parts = line.strip().split(None, 1)
        if len(parts) != 2 or int(parts[0]) == os.getpid():
            continue
        try:
            tokens = shlex.split(parts[1])
        except ValueError:
            continue
        if (len(tokens) < 2 or not Path(tokens[0]).name.startswith('python')
                or Path(tokens[1]).name != 'run_a.py' or '--dry-run' in tokens):
            continue
        if '--disjoint-fill' not in tokens or '--supplement-fill' in tokens:
            raise ValueError('Another queue is not a disjoint fill; refusing another writer')
        owners.append(tokens)
    if len(owners) > 1:
        raise ValueError('Multiple owners are active')
    for tokens in owners:
        def values(option):
            if option not in tokens:
                raise ValueError('Owner has no explicit ' + option)
            result = []
            for token in tokens[tokens.index(option)+1:]:
                if token.startswith('--'):
                    break
                result.append(token)
            return result
        workers = int(values('--workers')[0])
        if (values('--phase') != ['core'] or set(values('--models')) != set(MODELS[2:])
                or not 1 <= workers <= 3 or ('--seeds' in tokens and values('--seeds') != ['15'])):
            raise ValueError('Owner is not a supported embedding fill')
        owned = defaultdict(list)
        for row in selected_rows('core', values('--datasets'), MODELS[2:]):
            owned[row['dataset_split']].append(row)
        if selected.intersection(owned):
            raise ValueError('Supplement overlaps an existing dataset owner')
        remaining = sum(not completed_rows(group) for group in owned.values())
        if min(workers, remaining) + args.workers > 4:
            raise ValueError('Supplement would exceed four concurrent dataset groups')
    bootstrap = RESULTS / 'logs/bootstrap.log'
    if not bootstrap.exists() or 'Priority experiments completed:' not in bootstrap.read_text(errors='replace'):
        raise ValueError('No completed bootstrap found')


def validate_disjoint_fill(args, rows):
    if (args.phase != 'core' or set(args.models or ()) != set(MODELS[2:])
            or args.seeds != 15 or args.workers > 3 or not args.datasets):
        raise ValueError('Disjoint fill requires both embedding models, core phase, 15 seeds and at most 3 workers')
    if (RESULTS / 'logs/MONITOR_STOP').exists():
        raise ValueError('The experiment stop marker is present')
    zone = datetime.timezone(datetime.timedelta(hours=8))
    if datetime.datetime.now(zone) >= training_cutoff():
        raise ValueError('The experiment backup deadline has been reached')
    priority = selected_rows('priority')
    available = defaultdict(list)
    for row in priority:
        if all((PAPER / row['data_directory'] / name).is_file()
               for name in ('info.json', 'Y_train.npy', 'Y_val.npy', 'Y_test.npy')):
            available[row['dataset_split']].append(row)

    def completed(group):
        for row in group:
            evaluation = (ROOT / row['config']).parent
            expected = load_config(evaluation / '0.toml')
            for seed in range(15):
                output = evaluation / str(seed)
                if not all((output / name).is_file() for name in ('DONE', 'report.json', 'predictions.npz')):
                    return False
                if json.loads((output / 'report.json').read_text())['config'] != expected | {'seed': seed}:
                    return False
            for ensemble in range(3):
                output = evaluation.parent / '0-ensemble-5' / str(ensemble)
                if not all((output / name).is_file() for name in ('DONE', 'report.json')):
                    return False
        return True

    closed = {dataset for dataset, group in available.items() if completed(group)}
    if len(available) - len(closed) > 1:
        raise ValueError('More than one priority dataset remains; keep the existing queue alone')
    if not {row['dataset_split'] for row in rows}.issubset(closed):
        raise ValueError('Fill datasets must have both baselines and all ensembles completed')
    active_priority = False
    for line in subprocess.check_output(['ps', '-eo', 'pid,args'], text=True).splitlines()[1:]:
        pid, command = line.strip().split(None, 1)
        if int(pid) == os.getpid():
            continue
        if not Path(command.split(None, 1)[0]).name.startswith('python'):
            continue
        try:
            tokens = shlex.split(command)
        except ValueError:
            continue
        if (len(tokens) < 2 or not Path(tokens[0]).name.startswith('python')
                or Path(tokens[1]).name != 'run_a.py' or '--dry-run' in tokens):
            continue
        phase = tokens[tokens.index('--phase') + 1] if '--phase' in tokens else 'priority'
        if phase != 'priority':
            raise ValueError('Another core queue is already active')
        active_priority = True
    bootstrap = RESULTS / 'logs/bootstrap.log'
    if not active_priority and (not bootstrap.exists() or 'Priority experiments completed:' not in bootstrap.read_text(errors='replace')):
        raise ValueError('No healthy priority queue or completed bootstrap was found')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('priority', 'core'), default='priority')
    parser.add_argument('--datasets', nargs='+')
    parser.add_argument('--models', nargs='+')
    parser.add_argument('--seeds', type=int, default=15)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--min-free-gb', type=float, default=10.0)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--memory-guard', action='store_true',
                        help='Reserve GPU peaks and retry one GPU OOM exclusively without changing model settings')
    parser.add_argument('--recover-after-current', action='store_true',
                        help='Wait for existing writers, then launch one normal locked memory-guarded core queue')
    fill_modes = parser.add_mutually_exclusive_group()
    fill_modes.add_argument('--disjoint-fill', action='store_true',
                        help='Fill up to three idle slots using completed priority datasets and embedding models')
    fill_modes.add_argument('--supplement-fill', action='store_true',
                            help='Add at most two disjoint embedding groups beside an existing fill')
    args = parser.parse_args()
    if not 1 <= args.seeds <= 15 or not 1 <= args.workers <= 4:
        parser.error('Use 1–15 seeds and 1–4 workers')
    require_branch_a()
    worker_control = RESULTS / 'logs/monitor_workers.txt'
    if args.seeds >= 5 and not (args.disjoint_fill or args.supplement_fill) and worker_control.exists():
        try:
            monitored_workers = int(worker_control.read_text().strip())
        except ValueError:
            parser.error('monitor_workers.txt must contain an integer from 1 to 4')
        if not 1 <= monitored_workers <= 4:
            parser.error('monitor_workers.txt must contain an integer from 1 to 4')
        if monitored_workers != args.workers:
            print(f'Monitor worker policy: {args.workers} -> {monitored_workers}', flush=True)
        args.workers = monitored_workers
    rows = selected_rows(args.phase, args.datasets, args.models)
    if args.recover_after_current and not args.dry_run:
        if args.phase != 'core' or not args.datasets or args.seeds != 15 or not args.memory_guard or args.disjoint_fill or args.supplement_fill:
            parser.error('Recovery requires explicit core datasets, 15 seeds and memory guard, without fill modes')
        recover_after_current(args, rows)
        return
    if args.disjoint_fill:
        validate_disjoint_fill(args, rows)
    if args.supplement_fill:
        validate_supplement_fill(args, rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row['dataset_split']].append(row)
    for values in groups.values():
        values.sort(key=lambda r: ALL_MODELS.index(r['model']))
    order = sorted(groups, key=lambda d: (
        0 if d.split('/')[-1] in PRIORITY else 1,
        PRIORITY.index(d.split('/')[-1]) if d.split('/')[-1] in PRIORITY else 99,
        d,
    ))
    print(f'{len(rows)} model configs, {len(groups)} dataset groups, '
          f'{args.seeds} seeds, {args.workers} concurrent groups.')
    if args.dry_run:
        for dataset in order:
            for row in groups[dataset]:
                print(row['model'], dataset, row['config'])
        return
    logs = RESULTS / 'logs'
    logs.mkdir(exist_ok=True)
    supplement_lock = (logs / 'run_a_supplement.lock').open('a')
    try:
        fcntl.flock(supplement_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('A supplemental batch or exclusive queue is already running') from None
    if args.supplement_fill:
        validate_supplement_fill(args, rows)
    else:
        fill_lock = (logs / 'run_a_fill.lock').open('a')
        try:
            fcntl.flock(fill_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('A Task A queue or disjoint fill is already running') from None
    if args.disjoint_fill:
        # Recheck under the lock. The existing priority process owns run_a.lock;
        # selected datasets are complete and its remaining dataset is disjoint.
        validate_disjoint_fill(args, rows)
    # Hold this handle for the whole invocation so monitoring cannot start a
    # second writer while the existing queue is still running.
    if not (args.disjoint_fill or args.supplement_fill):
        process_lock = (logs / 'run_a.lock').open('a')
        try:
            fcntl.flock(process_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another Task A queue is already running; inspect its PID and logs') from None
    report = preflight(rows, gpu=True, min_free_gb=args.min_free_gb)
    preflight_name = ('preflight_supplement_fill.json' if args.supplement_fill else
                      'preflight_disjoint_fill.json' if args.disjoint_fill else 'preflight_report.json')
    (RESULTS / preflight_name).write_text(json.dumps(report, indent=2)+'\n')
    if not report['ready']:
        raise RuntimeError('Preflight failed:\n'+'\n'.join(report['errors']))
    stop, lock, active = threading.Event(), threading.Lock(), set()
    admission = GPUAdmission(logs, stop) if args.memory_guard else None
    started = datetime.datetime.now().astimezone()
    run_id = started.strftime('%Y%m%d-%H%M%S-%f')
    status_path = RESULTS / f'run_status_{args.phase}_{run_id}.json'
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                     text=True).strip()

    def invoke(mode, evaluation, log):
        # Official ensemble.py combines saved arrays on CPU; it does not need
        # the GPU reservation used to train this model.
        gate = admission if mode == 'evaluate' else None
        environment = os.environ.copy()
        environment.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                           OPENBLAS_NUM_THREADS='1')
        command = [sys.executable, str(RESULTS/'scripts/official_worker.py'), mode,
                   str(evaluation), '--seeds', str(args.seeds)]
        relative = evaluation.relative_to(PAPER / 'exp/course/A')
        key = relative.parts[0] + '::' + '/'.join(relative.parts[1:-1])
        for attempt in range(2 if gate else 1):
            token = gate.acquire(key, exclusive=attempt > 0) if gate else None
            offset = log.stat().st_size if log.exists() else 0
            process = None
            try:
                with log.open('a') as stream:
                    process = subprocess.Popen(command, cwd=PAPER, env=environment,
                                               stdout=stream, stderr=subprocess.STDOUT,
                                               start_new_session=True)
                    if gate:
                        gate.attach(token, process.pid)
                    with lock:
                        active.add(process)
                    try:
                        while True:
                            try:
                                code = process.wait(timeout=10)
                                break
                            except subprocess.TimeoutExpired:
                                if gate:
                                    gate.sample(token)
                                zone = datetime.timezone(datetime.timedelta(hours=8))
                                cutoff = training_cutoff()
                                if (args.disjoint_fill or args.supplement_fill) and (datetime.datetime.now(zone) >= cutoff
                                        or (logs / 'MONITOR_STOP').exists()):
                                    stop.set()
                                    os.killpg(process.pid, signal.SIGTERM)
                                    process.wait(timeout=30)
                                    raise RuntimeError('Fill stopped for the final backup')
                    finally:
                        with lock:
                            active.discard(process)
            except BaseException:
                if process is not None and process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=30)
                if gate:
                    gate.release(token)
                raise
            with log.open('rb') as stream:
                stream.seek(offset)
                new_text = stream.read().decode(errors='replace') if code else ''
            retry = bool(code and gate and attempt == 0 and gpu_oom(new_text))
            if gate:
                gate.release(token, retry=retry)
            if retry:
                print(f'OOM isolated retry pending: {key}; preserve all other healthy workers', flush=True)
                continue
            if code:
                raise RuntimeError(f'{mode} failed ({code}); see {log}')
            return

    def run_group(dataset):
        outcomes = []
        # One worker owns a dataset, preventing simultaneous writes to its seed cache.
        for row in groups[dataset]:
            if stop.is_set():
                break
            start = time.monotonic()
            evaluation = (ROOT / row['config']).parent
            log = logs / (row['model']+'__'+dataset.replace('/', '__')+'.log')
            try:
                wait_for_disk_reserve(PAPER, args.min_free_gb, stop, logs, dataset)
                for seed in range(args.seeds):
                    output = evaluation / str(seed)
                    if (output / 'DONE').exists() and not all(
                        (output/name).is_file() for name in ('report.json', 'predictions.npz')
                    ):
                        raise RuntimeError(f'Completed output has missing artifacts: {output}')
                    if (output / 'DONE').exists():
                        actual = json.loads((output/'report.json').read_text())['config']
                        expected = load_config(evaluation/'0.toml') | {'seed': seed}
                        if actual != expected:
                            raise RuntimeError(f'Completed run used a different config: {output}')
                if not (admission and all((evaluation / str(seed) / 'DONE').is_file()
                                          for seed in range(args.seeds))):
                    invoke('evaluate', evaluation, log)
                if args.seeds >= 5 and not stop.is_set():
                    invoke('ensemble', evaluation, log)
                status, error = 'completed', None
            except Exception as caught:
                # A model failure remains visible while other datasets continue.
                zone = datetime.timezone(datetime.timedelta(hours=8))
                if ((logs/'MONITOR_STOP').exists()
                        or datetime.datetime.now(zone) >= training_cutoff()):
                    stop.set()
                status, error = 'failed', str(caught)
            outcomes.append({'model': row['model'], 'dataset_split': dataset,
                             'seeds_requested': args.seeds, 'status': status,
                             'wall_seconds': time.monotonic()-start,
                             'error': error, 'log': log.relative_to(ROOT).as_posix()})
            print(f'{status}: {row["model"]} / {dataset}', flush=True)
        if outcomes:
            entry = [f'\n## {started.isoformat()} {args.phase}: {dataset}\n',
                     f'- 目的：任务 A {args.phase} 实验。',
                     f'- 代码版本：{commit}（分支 A）。',
                     f'- 命令：`{shlex.join([sys.executable, *sys.argv])}`。',
                     f'- 数据集 / 种子：{dataset}；0–{args.seeds-1}。',
                     f'- GPU / 环境：{report["environment"]}。',
                     f'- 运行记录：`{status_path.relative_to(ROOT)}`。']
            for outcome in outcomes:
                entry.append(f'- {outcome["model"]}：{outcome["status"]}；'
                             f'本次调用 {outcome["wall_seconds"]:.1f} 秒；'
                             f'日志 `{outcome["log"]}`。')
                if outcome['error']:
                    entry.append(f'  错误：{outcome["error"]}')
            entry.append('- 指标来源：对应 course/A 输出的 report.json；'
                         '本次调用耗时包含续跑检查，不能当作单模型训练时间。\n')
            with lock:
                with (RESULTS/'LOG.md').open('a') as stream:
                    stream.write('\n'.join(entry))
        return outcomes

    outcomes = []
    executor = ThreadPoolExecutor(max_workers=args.workers)
    futures = [executor.submit(run_group, dataset) for dataset in order]
    try:
        for future in as_completed(futures):
            outcomes.extend(future.result())
    except KeyboardInterrupt:
        stop.set()
        with lock:
            for process in active:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for future in futures:
            future.cancel()
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
        status_path.write_text(json.dumps({'requested_configs': len(rows),
                                          'outcomes': outcomes}, indent=2)+'\n')
    if any(r['status'] == 'failed' for r in outcomes):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
