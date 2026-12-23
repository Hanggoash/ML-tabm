"""Replace old deadline controllers after their healthy workers finish naturally."""
import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from prepare_a import ROOT, RESULTS, require_branch_a
from runtime_policy_a import training_cutoff, ZONE

PLAN = RESULTS/'logs/renewal_transition_plan.json'
STATUS = RESULTS/'logs/renewal_transition_status.json'


def process_info(pid, proc=Path('/proc')):
    try:
        directory = proc/str(pid)
        raw = (directory/'stat').read_text()
        fields = raw[raw.rfind(')')+2:].split()
        command = (directory/'cmdline').read_bytes().split(b'\0')
        return {'pid':int(pid), 'ppid':int(fields[1]), 'state':fields[0],
                'start_ticks':fields[19], 'command':[x.decode() for x in command if x]}
    except (OSError, ValueError, IndexError):
        return None


def same_process(record):
    actual = process_info(record['pid'])
    return actual if actual and actual['start_ticks']==record['start_ticks'] else None


def process_table():
    return {int(p.name):info for p in Path('/proc').iterdir() if p.name.isdigit()
            and (info:=process_info(int(p.name))) is not None}


def live_descendants(pid):
    processes = process_table(); descendants=set(); parents={pid}
    while parents:
        children={p for p,info in processes.items() if info['ppid'] in parents}-descendants
        descendants |= children; parents=children
    return [processes[p] for p in descendants if processes[p]['state'] not in ('Z','X')]


def pause_controller(record):
    actual=same_process(record)
    if actual is None or actual['state'] in ('Z','X'):
        raise RuntimeError('Controller exited before its transition was prepared')
    if actual['state'] in ('T','t'):
        raise RuntimeError('Controller was already paused; refusing to take ownership')
    os.kill(record['pid'],signal.SIGSTOP)
    for _ in range(50):
        actual=same_process(record)
        if actual and actual['state'] in ('T','t'):return
        time.sleep(.02)
    raise RuntimeError('Controller did not enter a paused state')


def restore_controller(record):
    actual=same_process(record)
    if actual and actual['state'] in ('T','t'):
        os.kill(record['pid'],signal.SIGCONT)


def retire_drained(record, require_paused=True):
    if live_descendants(record['pid']):return False
    actual=same_process(record)
    if actual and actual['state'] not in ('Z','X'):
        if require_paused and actual['state'] not in ('T','t'):
            raise RuntimeError('Old controller resumed unexpectedly; preserved it')
        # There are no living children. Only the old controller is retired.
        os.kill(record['pid'],signal.SIGKILL)
        for _ in range(50):
            actual=same_process(record)
            if actual is None or actual['state'] in ('Z','X'):return True
            time.sleep(.02)
        raise RuntimeError('Drained controller did not exit')
    return True


def atomic(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    os.replace(temp,path)


def state(plan,**extra):
    atomic(STATUS,{'checked_at':dt.datetime.now(ZONE).isoformat(),
                  'controller_pid':os.getpid(),'training_cutoff':training_cutoff().isoformat(),
                  'groups':plan['groups'],**extra})


def controllers():
    found={}
    for record in process_table().values():
        args=record['command']
        if not args or not Path(args[0]).name.startswith('python'):continue
        for kind,name in (('gpu','run_a.py'),('cpu','queue_gbdt_a.py'),('gpu_parent','queue_core_memory_next_a.py')):
            if any(Path(x).name==name for x in args[1:]):
                if kind in found:raise RuntimeError('More than one '+kind+' controller')
                found[kind]=record
    if not {'gpu','cpu','gpu_parent'}<=found.keys():
        raise RuntimeError('Expected current GPU, CPU and GPU parent controllers')
    if found['gpu']['ppid']!=found['gpu_parent']['pid']:
        raise RuntimeError('GPU controller no longer belongs to the verified parent')
    return found


def prepare_transition():
    require_branch_a()
    if PLAN.exists():raise RuntimeError('Existing renewal plan; do not prepare a duplicate')
    if dt.datetime.now(ZONE)>=training_cutoff():raise RuntimeError('Verified rental deadline has passed')
    found=controllers(); paused=[]
    try:
        # tmux automatically resumes its direct foreground process. Keep that
        # healthy parent supervising while only pausing its subordinate queue.
        for kind in ('gpu','cpu'):
            paused.append(found[kind]);pause_controller(found[kind])
        plan={'prepared_at':dt.datetime.now(ZONE).isoformat(),'groups':{}}
        for kind in ('gpu','cpu'):
            plan['groups'][kind]={'state':'draining_old_workers','old':found[kind],
                'parent':found.get('gpu_parent') if kind=='gpu' else None,
                'initial_workers':live_descendants(found[kind]['pid']),
                'command':found[kind]['command']}
        atomic(PLAN,plan);state(plan,state='draining_old_workers')
    except BaseException:
        for record in reversed(paused):restore_controller(record)
        raise


def launch_when_drained(kind,group,launcher=None):
    if group['state']=='running':
        current=same_process(group['new'])
        if current is None or current['state'] in ('Z','X'):
            group['state']='exited';group['exit_note']='Check run status and actual logs for success/failure'
        return
    if group['state']=='exited':return
    workers={x['pid']:x for x in live_descendants(group['old']['pid'])}
    # Keep the original worker identities even if a terminal or parent exits
    # and Linux reparents independent training sessions.
    for record in group.get('initial_workers', []):
        actual=same_process(record)
        if actual and actual['state'] not in ('Z','X'):
            workers[actual['pid']]=actual
            workers.update({x['pid']:x for x in live_descendants(actual['pid'])})
    workers=list(workers.values())
    group['current_workers']=workers
    if workers:return
    if not retire_drained(group['old']):return
    if group.get('parent'):
        if not retire_drained(group['parent'], require_paused=False):return
    names=['run_a.lock','run_a_fill.lock','run_a_supplement.lock'] if kind=='gpu' else ['gbdt_queue.lock']
    handles=[]
    try:
        for name in names:
            stream=(RESULTS/'logs'/name).open('a');handles.append(stream)
            fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        group['state']='waiting_for_original_locks';return
    finally:
        for stream in handles:stream.close()
    log=RESULTS/'logs'/f'renewed_{kind}_pipeline.log'
    with log.open('a') as stream:
        stream.write('\nRenewal handoff: old workers naturally finished; verified deadline '+training_cutoff().isoformat()+'\n');stream.flush()
        child=(launcher or subprocess.Popen)(group['command'],cwd=ROOT,stdin=subprocess.DEVNULL,
            stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    for _ in range(50):
        actual=process_info(child.pid)
        if actual is not None:break
        time.sleep(.02)
    else:raise RuntimeError('New controller could not be observed')
    group.update(state='running',new=actual,launched_at=dt.datetime.now(ZONE).isoformat(),log=str(log.relative_to(ROOT)))


def daemon():
    require_branch_a()
    with (RESULTS/'logs/renewal_transition.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=json.loads(PLAN.read_text())
        while dt.datetime.now(ZONE)<training_cutoff() and not (RESULTS/'logs/MONITOR_STOP').exists():
            for kind,group in plan['groups'].items():launch_when_drained(kind,group)
            finished=all(x['state']=='exited' for x in plan['groups'].values())
            atomic(PLAN,plan);state(plan,state='controllers_exited' if finished else 'continuing_with_verified_rental')
            if finished:return
            time.sleep(5)
        # Updated controllers implement the same deadline. Unfinished old controllers
        # resume their own final-stop logic only at the new authorized cutoff.
        for group in plan['groups'].values():
            if group['state'] in ('draining_old_workers','waiting_for_original_locks'):
                restore_controller(group['old'])
                if group.get('parent'):restore_controller(group['parent'])
        state(plan,state='deadline_reached')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    args=parser.parse_args()
    if args.prepare:prepare_transition()
    else:daemon()


if __name__=='__main__':main()
