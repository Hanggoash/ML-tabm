"""Run only remaining GPU-capable GBDT seeds; explicitly route unsupported tasks to Mac CPU."""
import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from gbdt_execution_a import atomic_json
from queue_gbdt_a import resource_state
from runtime_policy_a import training_cutoff

ROOT = Path(__file__).resolve().parents[3]
ZONE = dt.timezone(dt.timedelta(hours=8))
UNSUPPORTED = ('rsm on gpu is supported', 'not supported on gpu', 'gpu support',
               'not enough memory', 'out of memory', 'cannot allocate',
               'gpu is not supported', 'gpu_hist is not supported', 'cuda was not enabled',
               'cuda tree learner was not enabled', 'supports symmetric trees')


def group_priorities(tasks):
    """Finish small remaining groups before spreading new outputs across all groups."""
    result = {}
    for task in tasks:
        row = task['row']
        key = (row['model'], row['dataset_split'])
        if key in result:
            continue
        evaluation = (ROOT / row['config']).parent
        completed, footprints = 0, []
        for seed in range(15):
            output = evaluation / str(seed)
            if not (output / 'DONE').is_file():
                continue
            completed += 1
            paths = [output / 'model.pickle', output / 'predictions.npz']
            if all(path.is_file() for path in paths):
                footprints.append(sum(path.stat().st_size for path in paths))
        per_seed = max(footprints, default=64 * 1024**2)
        result[key] = (per_seed * (15 - completed), -completed,
                       ('xgboost', 'lightgbm', 'catboost').index(row['model']), row['dataset_split'])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--order', choices=('seed', 'group'), default='seed')
    a = p.parse_args()
    if a.workers not in (1, 2):
        p.error('Use one or two GPU workers')
    stage = ROOT/'paper/local/a-hybrid'
    plan_path = ROOT/'results/A/gbdt_execution_plan.json'
    plan = json.loads(plan_path.read_text())
    status_path = ROOT/'results/A/logs/gbdt_gpu_queue_status.json'
    tasks = [t for t in plan['tasks'] if t['device'] == 'gpu']
    known = {t['id'] for t in tasks}
    priorities = group_priorities(tasks) if a.order == 'group' else {}
    if a.order == 'group':
        tasks = [t for t in tasks if not (((ROOT / t['row']['config']).parent / str(t['seed']) / 'DONE').is_file())]
    running, completed, failed, fallback, blocked_groups = {}, [], [], [], set()
    stage.mkdir(parents=True, exist_ok=True)
    with (stage/'gpu.lock').open('a') as lock, (ROOT/'results/A/logs/gbdt_queue.lock').open('a') as oldlock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(oldlock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stopping = False
        draining = False
        def stop(*_):
            nonlocal stopping
            stopping = True
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        try:
            while tasks or running:
                plan = json.loads(plan_path.read_text())
                for task in plan['tasks']:
                    if task['device'] == 'gpu' and task['id'] not in known:
                        tasks.append(task)
                        known.add(task['id'])
                if a.order == 'group':
                    if any((t['row']['model'], t['row']['dataset_split']) not in priorities for t in tasks):
                        priorities.update(group_priorities(tasks))
                    tasks.sort(key=lambda t:(t.get('exclusive') is not True,
                               priorities[(t['row']['model'],t['row']['dataset_split'])],t['seed']))
                else:
                    tasks.sort(key=lambda t:(t.get('exclusive') is not True,t['seed'],t['row']['dataset_split'],
                                             ('xgboost','lightgbm','catboost').index(t['row']['model'])))
                stopping = stopping or dt.datetime.now(ZONE) >= training_cutoff() or (stage/'STOP_GPU').exists()
                draining = (stage/'DRAIN_GPU').exists()
                for pid, (proc, task, log, stream) in list(running.items()):
                    code = proc.poll()
                    if code is None:
                        continue
                    stream.close()
                    del running[pid]
                    if code == 0:
                        completed.append(task['id'])
                    else:
                        text = log.read_text(errors='replace')[-10000:]
                        if any(k in text.lower() for k in ('out of memory','not enough memory','cannot allocate')) and not task.get('gpu_retry'):
                            tasks.insert(0, task | {'gpu_retry':1,'exclusive':True})
                            continue
                        if any(k in text.lower() for k in UNSUPPORTED):
                            key = (task['row']['model'], task['row']['dataset_split'])
                            blocked_groups.add(key)
                            fallback.append(task | {'device': 'cpu', 'reason': text[-1600:]})
                        else:
                            failed.append({'task': task['id'], 'returncode': code, 'log': str(log.relative_to(ROOT)), 'error': text[-1600:]})
                if stopping:
                    break
                if draining and not running:
                    break
                resources = resource_state()
                gpu_free = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).splitlines()[0])
                while not draining and tasks and len(running) < a.workers and resources['memory_available_gib'] >= 16 and resources['free_disk_gib'] >= 10 and gpu_free >= 4096:
                    if any(v[1].get('exclusive') for v in running.values()) or (tasks[0].get('exclusive') and running):
                        break
                    index = next((i for i,t in enumerate(tasks) if (t['row']['model'],t['row']['dataset_split']) not in {(v[1]['row']['model'],v[1]['row']['dataset_split']) for v in running.values()}), None)
                    if index is None:
                        break
                    task = tasks.pop(index)
                    key = (task['row']['model'], task['row']['dataset_split'])
                    if key in blocked_groups:
                        fallback.append(task | {'device': 'cpu', 'reason': 'Earlier seed proved this GPU configuration unsupported'})
                        continue
                    output = (ROOT/task['row']['config']).parent/str(task['seed'])
                    if (output/'DONE').exists():
                        completed.append(task['id'])
                        continue
                    log = stage/'logs'/('gpu_'+task['id'].replace('/','__')+'.log')
                    log.parent.mkdir(parents=True, exist_ok=True)
                    command = [str(ROOT/f'paper/local/a-gbdt-{task["row"]["repository"]}-env/bin/python'), '-u',
                               str(ROOT/'results/A/scripts/gbdt_hybrid_worker_a.py'), '--plan', str(plan_path), '--task', task['id'], '--device', 'gpu']
                    if task.get('exclusive'):
                        command += ['--gpu-ram-part','0.8']
                    env = os.environ | {'CUDA_VISIBLE_DEVICES':'0','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
                    if task['row']['model']=='lightgbm':
                        env['LD_LIBRARY_PATH']='/usr/local/cuda/lib64:'+env.get('LD_LIBRARY_PATH','')
                        env['LD_PRELOAD']='/usr/lib/x86_64-linux-gnu/libstdc++.so.6'
                    stream = log.open('a')
                    proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                    running[proc.pid] = (proc, task, log, stream)
                    resources = resource_state()
                    gpu_free = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).splitlines()[0])
                atomic_json(status_path, {'checked_at': dt.datetime.now(ZONE).isoformat(),
                    'ordering_policy':a.order,
                    'execution_plan_revision': plan.get('updated_at',plan['created_at']),
                    'state': 'running' if running else 'waiting_for_resources',
                    'active': [{'pid': pid, 'task': value[1]['id']} for pid,value in running.items()],
                    'completed_seeds': completed, 'remaining_seeds':len(tasks), 'cpu_fallback':fallback,
                    'failed': failed, 'resources':resources, 'gpu_free_mib':gpu_free})
                time.sleep(5)
        finally:
            interrupted = []
            for proc, task, log, stream in running.values():
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=30)
                    interrupted.append(task['id'])
                stream.close()
            atomic_json(status_path, {'checked_at':dt.datetime.now(ZONE).isoformat(),
                'ordering_policy':a.order,
                'execution_plan_revision': plan.get('updated_at',plan['created_at']),
                'state':'stopped_for_backup' if stopping else 'drained' if draining else 'completed_with_failures' if failed else 'completed',
                'completed_seeds':completed,'remaining_seeds':len(tasks),'unfinished_active':interrupted,
                'cpu_fallback':fallback,'failed':failed})


if __name__ == '__main__':
    main()
