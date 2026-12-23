"""Run Mac CPU fallbacks on the external disk and feed validated results to existing commits."""
import argparse
import datetime as dt
import fcntl
import json
import hashlib
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import tarfile
import tempfile
import time

from gbdt_execution_a import atomic_json

ROOT = Path(__file__).resolve().parents[3]
STAGE = ROOT/'paper/local/a-hybrid'
REMOTE_ROOT = '/root/autodl-tmp/ML-tabm'
CANONICAL = Path('/Users/jason/Desktop/机器学习/大作业/ML-tabm')
SSH = ['ssh','-i',str(CANONICAL/'paper/local/experiment-monitor/id_ed25519'),'-p','21931',
       '-o','BatchMode=yes','-o','ConnectTimeout=10','-o','ServerAliveInterval=15',
       '-o','ServerAliveCountMax=2','root@connect.cqa1.seetacloud.com']
VERIFIED_DATA = set()


def resources():
    text = subprocess.check_output(['vm_stat'],text=True)
    page = int(re.search(r'page size of (\d+)',text)[1])
    values = {key:int(value) for key,value in re.findall(r'^([^:\n]+):\s+(\d+)\.',text,re.M)}
    available = sum(values.get(k,0) for k in ('Pages free','Pages inactive','Pages speculative'))*page/2**30
    import shutil
    return {'memory_reclaimable_gib':available,'free_disk_gib':shutil.disk_usage(ROOT).free/2**30}


def remote_status():
    code = ("import json;from pathlib import Path;p=Path('"+REMOTE_ROOT+
            "/results/A/logs/gbdt_gpu_queue_status.json');print(p.read_text())")
    command = '/root/miniconda3/bin/python -c '+shlex.quote(code)
    return json.loads(subprocess.check_output(SSH+[command],text=True,timeout=45))


def ready_data(task):
    relative = task['row']['data_directory']
    directory = ROOT/'paper'/task['row']['data_directory']
    if relative in VERIFIED_DATA:
        return True
    if not (directory/'info.json').is_file():
        return False
    info = json.loads((directory/'info.json').read_text())
    keys = ['Y']+[prefix for prefix,count in (('X_num','n_num_features'),('X_bin','n_bin_features'),('X_cat','n_cat_features')) if info.get(count,0)]
    try:
        import numpy as np
        for key in keys:
            for part in ('train','val','test'):
                array = np.load(directory/f'{key}_{part}.npy',mmap_mode='r',allow_pickle=False)
                if len(array) != info[f'{part}_size']:
                    return False
    except (OSError,ValueError,EOFError):
        return False
    inventory_path=STAGE/'data-inventory.json'
    if not inventory_path.is_file():
        return False
    inventory=json.loads(inventory_path.read_text())[relative]
    for name,expected in inventory.items():
        path=directory/name
        if not path.exists() or path.stat().st_size != expected['size']:
            return False
        checksum=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(8*1024*1024),b''):
                checksum.update(block)
        if checksum.hexdigest()!=expected['sha256']:
            return False
    VERIFIED_DATA.add(relative)
    return True


def send(task):
    output = (ROOT/task['row']['config']).parent/str(task['seed'])
    archive = STAGE/'outbox'/f'{task["id"].replace("/","__")}.tar.gz'
    archive.parent.mkdir(parents=True,exist_ok=True)
    with tarfile.open(archive,'w:gz') as tar:
        for name in ('report.json','predictions.npz','DONE'):
            tar.add(output/name,arcname=name)
    command = '/root/miniconda3/bin/python '+shlex.quote(REMOTE_ROOT+'/results/A/scripts/receive_gbdt_cpu_a.py')+' --task '+shlex.quote(task['id'])
    with archive.open('rb') as stream:
        result = subprocess.run(SSH+[command],stdin=stream,capture_output=True,text=True,timeout=90)
    if result.returncode:
        raise RuntimeError(result.stderr[-1800:])
    archive.unlink()
    return result.stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--interval',type=int,default=30)
    a = parser.parse_args()
    if ROOT != Path('/Volumes/Jason512/TabM/ML-tabm'):
        raise ValueError('CPU training must use the user-specified external volume')
    if subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip() != 'A':
        raise ValueError('CPU execution copy must remain on A')
    plan_path = ROOT/'results/A/gbdt_execution_plan.json'
    plan = json.loads(plan_path.read_text())
    state_path = STAGE/'cpu-status.json'
    previous = json.loads(state_path.read_text()) if state_path.exists() else {}
    completed = set(previous.get('completed',[]))
    synced = set(previous.get('synced',[]))
    failed = previous.get('failed',{})
    for task in plan['tasks']:
        output=(ROOT/task['row']['config']).parent/str(task['seed'])
        if (output/'DONE').exists() and (output/'report.json').exists():
            report=json.loads((output/'report.json').read_text())
            if report.get('execution',{}).get('device')=='cpu':
                completed.add(task['id'])
    tasks = {t['id']:t for t in plan['tasks'] if t['device']=='cpu' or t['id'] in completed}
    active = None
    stopping = False
    def stop(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    STAGE.mkdir(parents=True,exist_ok=True)
    with (STAGE/'cpu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            while not stopping and not (STAGE/'STOP_CPU').exists():
                gpu,network_error = {},None
                try:
                    gpu=remote_status()
                    atomic_json(STAGE/'gpu-status.json',gpu)
                    revision = gpu.get('execution_plan_revision')
                    if revision and revision != plan.get('updated_at',plan['created_at']):
                        code = "from pathlib import Path;print(Path('"+REMOTE_ROOT+"/results/A/gbdt_execution_plan.json').read_text())"
                        plan=json.loads(subprocess.check_output(SSH+['/root/miniconda3/bin/python -c '+shlex.quote(code)],text=True,timeout=45))
                        atomic_json(plan_path,plan)
                        tasks={t['id']:t for t in plan['tasks'] if t['device']=='cpu' or t['id'] in completed or (active and t['id']==active[1]['id'])}
                    for task in gpu.get('cpu_fallback',[]):
                        tasks[task['id']]=task
                except Exception as error:
                    network_error=str(error)
                if active and active[0].poll() is not None:
                    proc,task,log,stream=active
                    stream.close()
                    if proc.returncode==0:
                        completed.add(task['id'])
                    else:
                        failed[task['id']]={'returncode':proc.returncode,'log':str(log),'error':log.read_text(errors='replace')[-1600:]}
                    active=None
                for id in list(completed-synced)[:4]:
                    try:
                        send(tasks[id]);synced.add(id)
                    except Exception as error:
                        network_error=str(error)
                        break
                state=resources()
                pending=[task for id,task in tasks.items() if id not in completed and id not in failed and (active is None or id!=active[1]['id'])]
                if active is None and state['memory_reclaimable_gib']>=3 and state['free_disk_gib']>=10:
                    task=next((t for t in pending if ready_data(t)),None)
                    if task:
                        log=STAGE/'logs'/('cpu_'+task['id'].replace('/','__')+'.log')
                        log.parent.mkdir(parents=True,exist_ok=True)
                        command=[str(ROOT/f'paper/local/a-gbdt-{task["row"]["repository"]}-env/bin/python'),'-u',
                                 str(ROOT/'results/A/scripts/gbdt_hybrid_worker_a.py'),'--plan',str(plan_path),'--task',task['id'],'--device','cpu']
                        env=os.environ|{'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
                                        'MPLCONFIGDIR':str(STAGE/'matplotlib-cache'),'XDG_CACHE_HOME':str(STAGE/'cache')}
                        stream=log.open('a')
                        proc=subprocess.Popen(['nice','-n','10',*command],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                        active=(proc,task,log,stream)
                value={'checked_at':dt.datetime.now().astimezone().isoformat(),'state':'running' if active else 'waiting_for_data_or_resources' if pending else 'idle_waiting_for_gpu_fallback' if gpu.get('state') not in ('completed','completed_with_failures','stopped_for_backup') else 'completed',
                       'execution_plan_revision':plan.get('updated_at',plan['created_at']),
                       'active':{'pid':active[0].pid,'task':active[1]['id']} if active else None,'completed':sorted(completed),'synced':sorted(synced),
                       'failed':failed,'pending_seeds':len(pending),'resources':state,'network_error':network_error,
                       'storage_root':str(ROOT),'note':'CPU continues locally after GPU rental; source commits/pushes remain on the existing schedule.'}
                atomic_json(state_path,value)
                atomic_json(CANONICAL/'results/A/logs/gbdt_local_cpu_status.json',value)
                if not pending and active is None and gpu.get('state') in ('completed','completed_with_failures','stopped_for_backup'):
                    if completed<=synced or network_error:
                        break
                time.sleep(a.interval)
        finally:
            if active and active[0].poll() is None:
                os.killpg(active[0].pid,signal.SIGTERM)
                active[0].wait(timeout=30)
                active[3].close()


if __name__=='__main__':
    main()
