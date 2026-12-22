"""Take a dependency-free, read-only snapshot of the Task A GPU experiment."""
import argparse
import csv
import datetime as dt
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / 'results/A'


def command(args):
    result = subprocess.run(args, capture_output=True, text=True, timeout=20)
    return result.stdout.strip() or result.stderr.strip()


def snapshot(samples=3, interval=2):
    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=8)))
    gpu = []
    for index in range(samples):
        raw = command(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw', '--format=csv,noheader,nounits'])
        try:
            values = [float(x.strip()) for x in raw.splitlines()[0].split(',')]
            gpu.append(dict(zip(('utilization_pct', 'memory_used_mib', 'memory_total_mib', 'temperature_c', 'power_w'), values)))
        except (ValueError, IndexError):
            gpu.append({'error': raw})
        if index + 1 < samples:
            time.sleep(interval)
    memory = {}
    if Path('/proc/meminfo').exists():
        for line in Path('/proc/meminfo').read_text().splitlines():
            key, value = line.split(':', 1)
            if key in ('MemTotal', 'MemAvailable'):
                memory[key + '_gib'] = int(value.strip().split()[0]) / 2**20
    cgroup = Path('/sys/fs/cgroup')
    limit_path, used_path = cgroup / 'memory.max', cgroup / 'memory.current'
    if limit_path.exists() and used_path.exists():
        limit = limit_path.read_text().strip()
        if limit != 'max':
            memory['container_limit_gib'] = int(limit) / 2**30
            memory['container_used_gib'] = int(used_path.read_text()) / 2**30
            memory['container_available_gib'] = max(0, memory['container_limit_gib'] - memory['container_used_gib'])
    groups, errors = [], []
    manifest = RESULTS / 'experiment_manifest.csv'
    with manifest.open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        evaluation = (ROOT / row['config']).parent
        completed, partial, validation = [], [], []
        for seed in range(15):
            output = evaluation / str(seed)
            if (output / 'DONE').exists():
                try:
                    report = json.loads((output / 'report.json').read_text())
                    if not (output / 'predictions.npz').is_file():
                        raise ValueError('missing predictions.npz')
                    value = report.get('metrics', {}).get('val', {}).get('score')
                    if isinstance(value, (float, int)):
                        if not math.isfinite(value):
                            raise ValueError('non-finite validation score')
                        validation.append(value)
                    completed.append(seed)
                except (OSError, ValueError) as error:
                    errors.append(f'{output.relative_to(ROOT)}: {error}')
            elif output.exists():
                partial.append(seed)
        if completed or partial:
            groups.append({'model': row['model'], 'dataset': row['dataset_split'],
                           'completed_seeds': completed, 'partial_seeds': partial,
                           'mean_validation_score': statistics.mean(validation) if validation else None})
    logs = []
    for path in sorted((RESULTS / 'logs').glob('*.log'), key=lambda p: p.stat().st_mtime, reverse=True)[:8]:
        with path.open('rb') as stream:
            stream.seek(max(0, path.stat().st_size - 8000))
            tail = stream.read().decode(errors='replace').splitlines()[-18:]
        logs.append({'file': str(path.relative_to(ROOT)), 'bytes': path.stat().st_size,
                     'modified': dt.datetime.fromtimestamp(path.stat().st_mtime, now.tzinfo).isoformat(), 'tail': tail})
    processes = command(['ps', '-eo', 'pid,ppid,etimes,pcpu,pmem,args'])
    active = [line for line in processes.splitlines() if
              any(term in line for term in ('run_a.py', 'official_worker.py', 'autodl_bootstrap.sh', 'setup_blackwell.sh', 'supervise_a.py', 'pip install', 'tar -xf', 'huggingface.co/datasets'))
              and 'ps -eo' not in line and 'bash -c cd ' not in line]
    cpu_limit = None
    cpu_max = cgroup / 'cpu.max'
    if cpu_max.exists():
        quota, period = cpu_max.read_text().split()
        if quota != 'max':
            cpu_limit = int(quota) / int(period)
    return {'timestamp': now.isoformat(), 'branch': command(['git', '-C', str(ROOT), 'branch', '--show-current']),
            'gpu_samples': gpu, 'ram': memory, 'load_average': os.getloadavg(),
            'container_cpu_cores': cpu_limit,
            'free_disk_gib': shutil.disk_usage(ROOT).free / 2**30,
            'tmux': command(['tmux', 'ls']), 'processes': active,
            'completed_seed_runs': sum(len(group['completed_seeds']) for group in groups),
            'groups': groups, 'artifact_errors': errors, 'logs': logs}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=int, default=3)
    parser.add_argument('--interval', type=float, default=2)
    parser.add_argument('--save', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.samples <= 30 or not 0 <= args.interval <= 10:
        parser.error('Use 1–30 samples, interval 0–10 seconds')
    state = snapshot(args.samples, args.interval)
    if args.save:
        directory = RESULTS / 'logs/monitor'
        directory.mkdir(parents=True, exist_ok=True)
        (directory / 'latest.json').write_text(json.dumps(state, indent=2, ensure_ascii=False) + '\n')
        with (directory / 'history.jsonl').open('a') as stream:
            stream.write(json.dumps(state, ensure_ascii=False) + '\n')
    print(json.dumps(state, indent=2, ensure_ascii=False))
