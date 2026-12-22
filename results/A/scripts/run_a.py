"""Run Task A dataset groups, reusing complete seeds without overwriting results."""

import argparse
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

from prepare_a import PAPER, RESULTS, ROOT, MODELS, PRIORITY, preflight
from prepare_a import load_config, require_branch_a, selected_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('priority', 'core'), default='priority')
    parser.add_argument('--datasets', nargs='+')
    parser.add_argument('--models', nargs='+')
    parser.add_argument('--seeds', type=int, default=15)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--min-free-gb', type=float, default=10.0)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.seeds <= 15 or not 1 <= args.workers <= 4:
        parser.error('Use 1–15 seeds and 1–4 workers')
    require_branch_a()
    worker_control = RESULTS / 'logs/monitor_workers.txt'
    if args.seeds >= 5 and worker_control.exists():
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
    groups = defaultdict(list)
    for row in rows:
        groups[row['dataset_split']].append(row)
    for values in groups.values():
        values.sort(key=lambda r: MODELS.index(r['model']))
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
    # Hold this handle for the whole invocation so monitoring cannot start a
    # second writer while the existing queue is still running.
    process_lock = (logs / 'run_a.lock').open('a')
    try:
        fcntl.flock(process_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('Another Task A queue is already running; inspect its PID and logs') from None
    report = preflight(rows, gpu=True, min_free_gb=args.min_free_gb)
    (RESULTS / 'preflight_report.json').write_text(json.dumps(report, indent=2)+'\n')
    if not report['ready']:
        raise RuntimeError('Preflight failed:\n'+'\n'.join(report['errors']))
    stop, lock, active = threading.Event(), threading.Lock(), set()
    started = datetime.datetime.now().astimezone()
    run_id = started.strftime('%Y%m%d-%H%M%S-%f')
    status_path = RESULTS / f'run_status_{args.phase}_{run_id}.json'
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                     text=True).strip()

    def invoke(mode, evaluation, log):
        environment = os.environ.copy()
        environment.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                           OPENBLAS_NUM_THREADS='1')
        command = [sys.executable, str(RESULTS/'scripts/official_worker.py'), mode,
                   str(evaluation), '--seeds', str(args.seeds)]
        with log.open('a') as stream:
            process = subprocess.Popen(command, cwd=PAPER, env=environment,
                                       stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            with lock:
                active.add(process)
            try:
                code = process.wait()
            finally:
                with lock:
                    active.discard(process)
        if code:
            raise RuntimeError(f'{mode} failed ({code}); see {log}')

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
                if shutil.disk_usage(PAPER).free / 1e9 < args.min_free_gb:
                    raise RuntimeError('Disk reserve reached; no automatic deletion performed')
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
                invoke('evaluate', evaluation, log)
                if args.seeds >= 5 and not stop.is_set():
                    invoke('ensemble', evaluation, log)
                status, error = 'completed', None
            except Exception as caught:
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
