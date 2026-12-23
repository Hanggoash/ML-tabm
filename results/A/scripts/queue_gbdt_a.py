"""Run one resource-guarded CPU GBDT group at a time while Task A GPU work continues."""
import argparse
from runtime_policy_a import training_cutoff
import csv
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

from prepare_a import ROOT, PAPER, RESULTS, PRIORITY, check_dataset, require_branch_a
from prepare_deferred_a import atomic

ZONE=dt.timezone(dt.timedelta(hours=8))
CUTOFF=training_cutoff()


def resource_state():
    cgroup=Path('/sys/fs/cgroup')
    limit=(cgroup/'memory.max').read_text().strip()
    used=int((cgroup/'memory.current').read_text())
    available=(int(limit)-used)/2**30 if limit!='max' else 0
    quota,period=(cgroup/'cpu.max').read_text().split()
    cores=int(quota)/int(period) if quota!='max' else os.cpu_count()
    return {'memory_available_gib':available,'cpu_cores':cores,
            'free_disk_gib':shutil.disk_usage(ROOT).free/2**30}


def preflight(rows):
    errors=[];data={}
    for row in rows:
        source=ROOT/row['source_config'];config=ROOT/row['config']
        if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest()!=row['source_sha256']:
            errors.append(f'Official configuration changed: {source}')
        if not config.is_file():errors.append(f'Missing prepared configuration: {config}')
        python=PAPER/'local'/f'a-gbdt-{row["repository"]}-env/bin/python'
        if not python.is_file():errors.append(f'Missing isolated environment: {python}')
    for relative in sorted({r['data_directory'] for r in rows}):
        try:data[relative]=check_dataset(PAPER/relative)
        except Exception as error:errors.append(f'{relative}: {error}')
    audit=json.loads((RESULTS/'logs/gbdt_reference_audit.json').read_text())
    if not audit.get('execution_ready'):errors.append('Official-reference audit is not executable')
    smoke=RESULTS/'logs/gbdt_smoke.json'
    if not smoke.exists() or not json.loads(smoke.read_text()).get('ready'):
        errors.append('GBDT smoke verification has not passed')
    state=resource_state()
    if state['cpu_cores']<8:errors.append('Less than 8 CPU cores; reserve GPU training capacity')
    if state['free_disk_gib']<10:errors.append('Less than 10 GiB disk reserve')
    result={'ready':not errors,'selected_configs':len(rows),'n_seeds':15,'workers':1,
            'datasets':data,'resources':state,'errors':errors,
            'blocked_configs':audit.get('blocked_configs',[])}
    atomic(RESULTS/'logs/gbdt_preflight.json',json.dumps(result,indent=2)+'\n')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight-only',action='store_true')
    args=parser.parse_args();require_branch_a()
    rows=list(csv.DictReader((RESULTS/'gbdt_manifest.csv').open()))
    rows.sort(key=lambda r:(0 if r['dataset_split'].split('/')[-1] in PRIORITY else 1,
                           PRIORITY.index(r['dataset_split'].split('/')[-1]) if r['dataset_split'].split('/')[-1] in PRIORITY else 99,
                           r['dataset_split'],('xgboost','lightgbm','catboost').index(r['model'])))
    with (RESULTS/'logs/gbdt_queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        checked=preflight(rows)
        if not checked['ready']:raise RuntimeError(json.dumps(checked['errors']))
        if args.preflight_only:
            print(json.dumps(checked));return
        completed=[];errors=[];process=None
        try:
            for row in rows:
                while True:
                    if dt.datetime.now(ZONE)>=training_cutoff() or (RESULTS/'logs/MONITOR_STOP').exists():return
                    resources=resource_state()
                    if resources['memory_available_gib']>=16 and resources['free_disk_gib']>=10:break
                    atomic(RESULTS/'logs/gbdt_queue_status.json',json.dumps({'state':'waiting_for_resources',
                        'resources':resources,'completed_configs':len(completed)},indent=2)+'\n')
                    time.sleep(30)
                evaluation=(ROOT/row['config']).parent
                python=PAPER/'local'/f'a-gbdt-{row["repository"]}-env/bin/python'
                command=['nice','-n','10',str(python),str(RESULTS/'scripts/gbdt_worker_a.py'),
                         row['model'],row['repository'],str(evaluation),'--seeds','15']
                log=RESULTS/'logs'/('gbdt_'+row['model']+'__'+row['dataset_split'].replace('/','__')+'.log')
                atomic(RESULTS/'logs/gbdt_queue_status.json',json.dumps({'state':'running','active':row,
                    'completed_configs':len(completed),'failed_configs':errors,'resources':resources,
                    'command':command},indent=2)+'\n')
                environment=os.environ|{'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1',
                    'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1'}
                with log.open('a') as stream:
                    process=subprocess.Popen(command,cwd=PAPER,env=environment,stdout=stream,
                                             stderr=subprocess.STDOUT,start_new_session=True)
                    while process.poll() is None:
                        if dt.datetime.now(ZONE)>=training_cutoff() or (RESULTS/'logs/MONITOR_STOP').exists():
                            os.killpg(process.pid,signal.SIGTERM);process.wait(timeout=30)
                            atomic(RESULTS/'logs/gbdt_queue_status.json',json.dumps({'state':'stopped_for_backup',
                                'completed_configs':len(completed),'unfinished_active':row,'failed_configs':errors},indent=2)+'\n')
                            return
                        time.sleep(10)
                if process.returncode:
                    errors.append({'model':row['model'],'dataset_split':row['dataset_split'],'log':str(log.relative_to(ROOT))})
                else:completed.append(row)
                with (RESULTS/'LOG.md').open('a') as stream:
                    stream.write(f'\n## {dt.datetime.now(ZONE).isoformat()} GBDT {row["model"]} / {row["dataset_split"]}\n\n'
                        f'- 目的：官方超参数CPU复现；种子0–14；来源：{row["source_config"]}，版本{row["source_revision"]}。\n'
                        f'- 命令：{command}；结果：'+('完成' if process.returncode==0 else '失败')+f'；日志：{log.relative_to(ROOT)}。\n'
                        f'- 运行适配：{row["runtime_changes"]}；CPU计时不与A100/GPU原文直接比较。\n')
            atomic(RESULTS/'logs/gbdt_queue_status.json',json.dumps({'state':'completed' if not errors else 'completed_with_failures',
                'completed_configs':len(completed),'failed_configs':errors,
                'note':'This queue excludes explicitly blocked isolet/CatBoost references.'},indent=2)+'\n')
        finally:
            if process is not None and process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM);process.wait(timeout=30)


if __name__ == '__main__':main()
