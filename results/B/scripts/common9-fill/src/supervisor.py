"""One durable dual-GPU coordinator. CPU selection never occupies a GPU slot."""
from collections import Counter,defaultdict
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from common import HERE,PROJECT,GIB,read,write,sha,lock,connect,environment,event,toml,server_only
from plan import initialize,configuration,DATASETS
from admission import host_memory,host_ok,budget,fits,Feedback
from gpu import snapshot,idle,occupied,intruder,IdleGate
from job import validate


def select_learning_rates(db,groups):
    for row in db.execute("SELECT gid FROM groups WHERE lr IS NULL").fetchall():
        gid=row['gid'];tasks=db.execute("SELECT * FROM tasks WHERE gid=? AND role='tune' ORDER BY tid",(gid,)).fetchall()
        if not all(t['status'] in ['done','invalid','failed'] for t in tasks):continue
        if any(t['status']=='failed' for t in tasks) or not any(t['status']=='done' for t in tasks):
            with db:
                db.execute("UPDATE tasks SET status='blocked',error='Learning-rate grid incomplete' WHERE gid=? AND role!='tune' AND status='pending'",(gid,))
            continue
        tasks=[t for t in tasks if t['status']=='done']
        values=[float(read(Path(t['output'])/'report.json')['metrics']['val']['score']) for t in tasks]
        if not all(math.isfinite(v) for v in values):raise ValueError('Invalid validation selection')
        i=max(range(len(tasks)),key=lambda i:(values[i],-i));winner=tasks[i]
        with db:db.execute('UPDATE groups SET lr=?,selection=? WHERE gid=?',(winner['lr'],winner['tid'],gid))
        write(HERE/'results/selections'/(gid+'.json'),dict(group=gid,lr=winner['lr'],source=winner['tid'],
               validation_scores=values,uses_test=False))


def progress(db,active,controllers,phase,extra=None):
    counts={r['status']:r['n'] for r in db.execute('SELECT status,count(*) AS n FROM tasks GROUP BY status')}
    by={}
    for r in db.execute('SELECT kind,status,count(*) AS n FROM tasks GROUP BY kind,status'):
        by.setdefault(r['kind'],{})[r['status']]=r['n']
    workers={}
    for gpu in [0,1]:
        tasks=[a for a in active if a['gpu']==gpu]
        workers[str(gpu)]=dict(target=controllers[gpu].target,active=len(tasks),
                               tasks=[a['task']['tid'] for a in tasks],
                               reserved_budget_gib=sum(a['budget'] for a in tasks)/GIB)
    value=dict(time=time.time(),pid=os.getpid(),phase=phase,counts=counts,by_type=by,gpus=workers,extra=extra)
    write(HERE/'runtime/progress.json',value);return value


def recover(db):
    # The coordinator lock is inherited by children. Acquiring it means no old child still owns it.
    for task in db.execute("SELECT * FROM tasks WHERE status='running'").fetchall():
        spec=read(HERE/'runtime/specs'/(task['tid']+'.json'))
        try:
            if task['kind']=='timing':raise ValueError('timing is always repeated')
            validate(spec);status='done';error=None
        except Exception as e:status='pending';error='Interrupted attempt: '+str(e)
        with db:db.execute('UPDATE tasks SET status=?,error=?,pid=NULL WHERE tid=?',(status,error,task['tid']))


def ready_timing(db):
    return db.execute("SELECT t.* FROM tasks t JOIN groups g ON t.gid=g.gid WHERE t.kind='timing' AND t.status='pending' AND g.lr IS NOT NULL ORDER BY t.gid,t.seed").fetchall()


def pick_timing(candidates,gpu,opened,groups):
    """同一数据集尽量在同一张卡（与 common9-v1 相同）；另一张卡用不了时，不分数据集。"""
    mine=[t for t in candidates if DATASETS.index(groups[t['gid']]['dataset'])%2==gpu]
    return (mine or ([] if 1-gpu in opened else candidates) or [None])[0]


def block_failed_dependencies(db):
    with db:
        db.execute("UPDATE tasks SET status='blocked',error='Source training failed' WHERE kind='ensemble' AND status='pending' AND gid IN (SELECT gid FROM tasks WHERE kind='train' AND status IN ('failed','blocked'))")


def ready_ensembles(db):
    return db.execute("SELECT * FROM tasks WHERE kind='ensemble' AND status='pending' AND gid NOT IN (SELECT gid FROM tasks WHERE kind='train' AND status!='done') ORDER BY tid").fetchall()


def run():
    server_only();policy=read(HERE/'policy.json');plan=read(HERE/'plan.json');groups={g['id']:g for g in plan['groups']}
    with lock(HERE/'runtime/coordinator.lock') as coordinator:
        if coordinator is None:raise SystemExit('Coordinator/child already active; no duplicate launch')
        db=connect();initialize(db,plan)
        result_directory=HERE/'results'
        fingerprint=sha(HERE/'manifest.json')
        previous=db.execute("SELECT value FROM meta WHERE key='implementation'").fetchone()
        if previous and previous[0]!=fingerprint:raise ValueError('Campaign implementation changed; use a new directory')
        with db:db.execute("INSERT OR IGNORE INTO meta VALUES ('implementation',?)",(fingerprint,))
        recover(db)
        # All preparation stays in this campaign; the data link is read-only by convention.
        link=HERE/'paper/data';target=PROJECT/'vendor/tabm/paper/data'
        if link.is_symlink():
            if link.resolve()!=target.resolve():raise ValueError('Unexpected dataset link')
        elif link.exists():raise ValueError('Unexpected data directory in new campaign')
        else:link.symlink_to(target,target_is_directory=True)
        opened=set(read(HERE/'runtime/start-gpus.json'));checked=set()
        gates={g:IdleGate(policy['idle_seconds']) for g in [0,1]}
        def preflight(gpu):
            command=[sys.executable,'-B',str(HERE/'src/preflight.py'),'--gpu',str(gpu)]
            if not checked:command.append('--data')
            with (HERE/'logs/preflight.log').open('a') as f:
                subprocess.run(command,cwd=HERE/'paper',env=environment(gpu),stdout=f,stderr=subprocess.STDOUT,
                               pass_fds=(coordinator.fileno(),),check=True)
            checked.add(gpu)
        def update_opened(snaps):
            """卡上没有我们的任务又被别人占用时让出；重新空闲满 30 秒再加入。"""
            for gpu in [0,1]:
                if any(a['gpu']==gpu for a in active):gates[gpu].since=None;continue
                if gpu in opened:
                    if occupied(snaps[gpu]):opened.discard(gpu);gates[gpu].since=None;event('GPU_RELEASED',gpu=gpu)
                elif gates[gpu].update(time.monotonic(),idle(snaps,(gpu,))):
                    gates[gpu].since=None
                    if gpu not in checked:
                        try:preflight(gpu)
                        except subprocess.CalledProcessError as e:event('PREFLIGHT_FAILED',gpu=gpu,error=str(e));continue
                    opened.add(gpu);last_adjust[gpu]=time.monotonic();window[gpu].clear();event('GPU_JOINED',gpu=gpu)
        for gpu in sorted(opened):preflight(gpu)
        ds=read(HERE/'runtime/datasets.json');templates=read(HERE/'assets/datasets.json')
        for name in ds:ds[name]['batch_size']=templates[name]['batch_size']
        controllers={g:Feedback(policy) for g in [0,1]};active=[];peaks=read(HERE/'assets/peaks.json');exclusive=set()
        stopped=False
        def drain(signum,frame):
            nonlocal stopped
            stopped=True;event('DRAIN_REQUESTED',signal=signum)
        signal.signal(signal.SIGTERM,drain);signal.signal(signal.SIGINT,drain)
        last_adjust={0:time.monotonic(),1:time.monotonic()};last_progress=0;last_telemetry=0
        window={0:defaultdict(float),1:defaultdict(float)};seen_steps={}
        def track(a):
            if a['task']['kind']!='train':return
            live=read(Path(a['output'])/'live.json',{})
            if live:
                gid=a['task']['gid'];peak=live.get('peak_reserved_bytes',0)
                peaks[gid]=max(peaks.get(gid,0),peak)
                a['memory_ready']=bool(live.get('memory_ready'))
                requested=budget(groups[gid],ds[groups[gid]['dataset']],peaks.get(gid),policy)
                a['budget']=min(requested,policy['gpu_budget_gib']*GIB)
                a['exclusive']=gid in exclusive or requested>policy['gpu_budget_gib']*GIB
                key=(a['task']['tid'],a['attempt']);steps=live.get('steps',0);delta=max(0,steps-seen_steps.get(key,0))
                seen_steps[key]=steps;window[a['gpu']][gid]+=delta*templates[groups[gid]['dataset']]['batch_size']
        # 显存峰值的初值来自之前的实测，只用于排队；继续运行时再加上本次的记录。
        for t in db.execute("SELECT gid,output FROM tasks WHERE kind='train' AND status='done'"):
            profile=read(Path(t['output'])/'profile.json',{})
            peak=max(profile.get('training_peak_reserved_bytes',0),profile.get('validation_peak_reserved_bytes',0))
            peaks[t['gid']]=max(peaks.get(t['gid'],0),peak)

        def launch(task,gpu,reservation=0):
            task=dict(task);attempt=task['attempt']+1;gid=task['gid'];group=groups[gid]
            if task['kind'] in ('train','timing'):
                lr=task['lr'] if task['role']=='tune' else db.execute('SELECT lr FROM groups WHERE gid=?',(gid,)).fetchone()[0]
                config=configuration(group,task['seed'],lr)
                cfg=HERE/'configs/realized'/(task['tid']+'.toml');cfg.parent.mkdir(parents=True,exist_ok=True)
                text=toml(config)
                if cfg.exists() and cfg.read_text()!=text:raise ValueError('Frozen realized configuration changed')
                if not cfg.exists():cfg.write_text(text)
                output=HERE/'runs'/task['tid']/f'attempt-{attempt}'
                spec=dict(config=config,config_path=str(cfg))
            else:
                if task['kind']=='ensemble':
                    source={str(r['seed']):r['output'] for r in db.execute("SELECT seed,output FROM tasks WHERE gid=? AND kind='train' ORDER BY seed",(gid,))}
                else:source=db.execute('SELECT output FROM tasks WHERE tid=?',(gid+f'__seed{task["seed"]}',)).fetchone()[0]
                output=HERE/'results'/task['kind']/(task['tid'].split('__',1)[1]+'.json')
                # Each failed analysis attempt has its own preserved result file.
                if output.exists():output.rename(output.with_name(output.stem+f'.previous-{attempt-1}.json'))
                spec=dict(source=source)
            receipt=HERE/'runtime/receipts'/(task['tid']+f'.{attempt}.json')
            spec.update(tid=task['tid'],kind=task['kind'],role=task['role'],attempt=attempt,
                        group=group,gpu=gpu,output=str(output),receipt=str(receipt))
            spec_path=HERE/'runtime/specs'/(task['tid']+'.json');write(spec_path,spec)
            logfile=HERE/'logs/tasks'/(task['tid']+f'.{attempt}.log');logfile.parent.mkdir(parents=True,exist_ok=True)
            with logfile.open('a') as f:
                process=subprocess.Popen([sys.executable,'-B',str(HERE/'src/job.py'),str(spec_path),'--hold-fd',str(coordinator.fileno())],
                          cwd=HERE/'paper',env=environment(gpu),stdout=f,stderr=subprocess.STDOUT,pass_fds=(coordinator.fileno(),),
                          start_new_session=task['kind']=='timing')
            with db:db.execute("UPDATE tasks SET status='running',attempt=?,gpu=?,pid=?,output=?,started=?,finished=NULL,error=NULL WHERE tid=?",
                               (attempt,gpu,process.pid,str(output),time.time(),task['tid']))
            a=dict(task=task,process=process,gpu=gpu,budget=reservation,attempt=attempt,output=str(output),
                   receipt=str(receipt),log=str(logfile),memory_ready=task['kind']!='train',spec=spec,rejected=None,used_mib=0)
            active.append(a);event('START',task=task['tid'],kind=task['kind'],gpu=gpu,attempt=attempt,
                                  budget_gib=reservation/GIB,target=None if gpu is None else controllers[gpu].target)

        event('COORDINATOR_STARTED',gpus=sorted(opened),policy=policy,training_tasks=plan['counts']['training'])
        while True:
            stopped=stopped or (HERE/'runtime/STOP').exists()
            for a in list(active):
                track(a)
                if a['process'].poll() is None:continue
                receipt=read(a['receipt'],{});success=receipt.get('success') and a['process'].returncode==0
                try:
                    if success:validate(a['spec'])
                except Exception as e:success=False;receipt['error']=str(e)
                if a['task']['kind']=='timing' and success and not a['rejected']:
                    p=read(Path(a['output'])/'profile.json')
                    own=max(p['training_peak_reserved_bytes'],p['validation_peak_reserved_bytes'])
                    a['rejected']=intruder(dict(processes=[],used_mib=a['used_mib']),own)
                if a['rejected']:success=False;receipt['error']='Not exclusive: '+a['rejected']
                failures=a['task']['failures']+(not success and not a['rejected'])
                status='done' if success else ('pending' if failures<policy['max_attempts'] else 'failed')
                if success and a['task']['role'] in ('tune','timing'):
                    (Path(a['output'])/'checkpoint.pt').unlink(missing_ok=True)  # 选学习率和计时的权重没有后续用途
                if not success and not a['rejected']:
                    log=Path(a['log']).read_text(errors='replace')[-30000:]
                    if 'out of memory' in log.lower():
                        exclusive.add(a['task']['gid']);event('OOM_EXCLUSIVE_RETRY',group=a['task']['gid'])
                    elif a['task']['role']=='tune' and 'non-finite' in log.lower():
                        status='invalid'
                        receipt['error']='Numerically invalid LR candidate; excluded from validation selection'
                with db:db.execute('UPDATE tasks SET status=?,failures=?,started=?,finished=?,error=?,pid=NULL WHERE tid=?',
                                   (status,failures,receipt.get('started',time.time()),receipt.get('finished',time.time()),
                                    None if success else receipt.get('error','Missing/failed child receipt'),a['task']['tid']))
                event('DONE' if success else ('TIMING_REJECTED' if a['rejected'] else 'FAILED_ATTEMPT'),reason=a['rejected'],task=a['task']['tid'],gpu=a['gpu'],attempt=a['attempt'],status=status)
                active.remove(a)
            select_learning_rates(db,groups);block_failed_dependencies(db)
            train_left=db.execute("SELECT count(*) FROM tasks WHERE kind='train' AND status IN ('pending','running')").fetchone()[0]
            heads_left=db.execute("SELECT count(*) FROM tasks WHERE kind IN ('heads','ensemble') AND status IN ('pending','running')").fetchone()[0]
            phase='training' if train_left else ('cpu_analysis' if heads_left else 'measurement')
            if stopped:
                if not active:progress(db,active,controllers,'paused');event('PAUSED');return
            else:
                try:snaps=snapshot();available,total=host_memory();telemetry_error=None
                except Exception as e:snaps={};available=total=0;telemetry_error=str(e)
                if not snaps:  # 读不到状态不算空闲
                    for g in gates.values():g.since=None
                elif phase in ('training','measurement'):update_opened(snaps)
                for a in active:  # 计时途中有别人进来：停掉我们自己的这一次，等空闲后重测
                    if a['task']['kind']!='timing' or not snaps or a['rejected']:continue
                    a['used_mib']=max(a['used_mib'],snaps[a['gpu']]['used_mib']);a['rejected']=intruder(snaps[a['gpu']])
                    if a['rejected'] and a['process'].poll() is None:os.killpg(a['process'].pid,signal.SIGTERM)
                disk_free=shutil.disk_usage(HERE).free
                resource_ok=bool(snaps) and host_ok(available,total,policy) and disk_free>=20*GIB
                analysis_resource_ok=bool(snaps) and host_ok(available,total,policy) and disk_free>=GIB
                if phase=='training' and resource_ok:
                    candidates=db.execute("SELECT t.* FROM tasks t JOIN groups g ON t.gid=g.gid WHERE t.kind='train' AND t.status='pending' AND (t.role='tune' OR g.lr IS NOT NULL)").fetchall()
                    def priority(t):
                        g=groups[t['gid']]
                        work=ds[g['dataset']]['train_size']*g['k']*g['n']*g['d']**2
                        return (t['role']!='tune',-work,t['tid'])  # 先选学习率，再从大到小
                    candidates=sorted(candidates,key=priority)
                    for gpu in sorted(opened):
                        current=[a for a in active if a['gpu']==gpu]
                        for task in candidates:
                            if len(current)>=controllers[gpu].target:break
                            if any(a['task']['tid']==task['tid'] for a in active):continue
                            g=groups[task['gid']]
                            # Serialize only genuinely uncalibrated startups. Known groups can fill all slots now.
                            unknown_startup=sum(a['task']['gid'] not in peaks and not a['memory_ready'] for a in current)>=policy['cold_starts_per_gpu']
                            if unknown_startup and g['id'] not in peaks:continue
                            requested=budget(g,ds[g['dataset']],peaks.get(g['id']),policy)
                            needs_solo=g['id'] in exclusive or requested>policy['gpu_budget_gib']*GIB
                            if needs_solo and current:continue
                            reservation=min(requested,policy['gpu_budget_gib']*GIB)
                            if any(a.get('exclusive') for a in current):continue
                            if not fits([a['budget'] for a in current],reservation,snaps[gpu],policy):continue
                            host_reserved=sum(ds[groups[a['task']['gid']]['dataset']]['host_array_bytes']*3+512*1024**2
                                              for a in active if a['task']['kind']=='train' and not a['memory_ready'])
                            if not host_ok(available,total,policy,additional=host_reserved+ds[g['dataset']]['host_array_bytes']*3+512*1024**2):continue
                            launch(task,gpu,reservation);active[-1]['exclusive']=needs_solo;current.append(active[-1])
                # CPU analyses are independent from GPU slots and skip busy host periods.
                cpu_active=sum(a['gpu'] is None for a in active)
                cpu_room=(os.getloadavg()[0]<0.85*(os.cpu_count() or 1))
                if analysis_resource_ok and cpu_room and cpu_active<policy['analysis_workers'] and phase!='measurement':
                    candidates=ready_ensembles(db)
                    for task in candidates[:policy['analysis_workers']-cpu_active]:launch(task,None)
                if phase=='measurement':
                    if resource_ok:
                        candidates=ready_timing(db)
                        for gpu in sorted(opened):  # 每卡一次只跑一个完整训练
                            if any(a['gpu']==gpu for a in active) or not idle(snaps,(gpu,)):continue
                            task=pick_timing(candidates,gpu,opened,groups)
                            if task:launch(task,gpu,0);candidates=[t for t in candidates if t['tid']!=task['tid']]
                now=time.monotonic()
                for gpu in [0,1]:
                    elapsed=now-last_adjust[gpu]
                    if phase=='training' and elapsed>=policy['adjust_seconds']:
                        rates={g:v/elapsed for g,v in window[gpu].items() if v>0}
                        headroom=resource_ok and snaps[gpu]['used_mib']<policy['gpu_stop_dispatch_gib']*1024
                        change=controllers[gpu].adjust(rates,headroom);event('CONCURRENCY_ADJUST',gpu=gpu,**change)
                        last_adjust[gpu]=now;window[gpu].clear()
                if now-last_telemetry>=15:
                    event('TELEMETRY',gpus=snaps,host_available=available,host_total=total,error=telemetry_error)
                    last_telemetry=now
            now=time.monotonic()
            if now-last_progress>=5:
                value=progress(db,active,controllers,phase,dict(stop_requested=stopped,opened=sorted(opened)));last_progress=now
            left=db.execute("SELECT count(*) FROM tasks WHERE status IN ('pending','running')").fetchone()[0]
            if not left and not active:
                from summarize import export
                export(db,plan)
                successful=read(result_directory/'completion.json')['complete']
                progress(db,active,controllers,'complete' if successful else 'failed')
                event('CAMPAIGN_FINISHED',complete=successful)
                if not read(result_directory/'completion.json')['complete']:raise SystemExit(2)
                return
            time.sleep(policy['poll_seconds'])


if __name__=='__main__':run()
