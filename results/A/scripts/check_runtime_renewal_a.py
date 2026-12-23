"""Verify deadline reload and a real controller handoff preserving a live child."""
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

import renew_runtime_a as renewal
import runtime_policy_a as policy


def check_policy():
    with tempfile.TemporaryDirectory() as temporary:
        root=Path(temporary);path=root/'results/A/logs/runtime_policy.json';path.parent.mkdir(parents=True)
        assert policy.training_cutoff(root)==policy.DEFAULT_CUTOFF
        value={'instance_uuid':'4f6a469bd1-6aa292b7','stop_new_training_at':'2026-12-24T12:00:00+08:00',
            'instance_expires_at':'2026-12-24T12:10:21+08:00'}
        path.write_text(json.dumps(value));assert policy.training_cutoff(root).day==24
        value['stop_new_training_at']='2026-12-25T12:00:00+08:00';value['instance_expires_at']='2026-12-25T12:10:21+08:00'
        path.write_text(json.dumps(value));assert policy.training_cutoff(root).day==25
        value['instance_uuid']='wrong';path.write_text(json.dumps(value))
        try:policy.training_cutoff(root)
        except ValueError:pass
        else:raise AssertionError('Different instance policy accepted')


def wait_for(predicate,seconds=5):
    end=time.monotonic()+seconds
    while time.monotonic()<end:
        if predicate():return
        time.sleep(.03)
    raise AssertionError('Fixture timed out')


def check_handoff():
    saved_root,saved_results=renewal.ROOT,renewal.RESULTS
    controller=None;new=None
    try:
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);logs=root/'results/A/logs';logs.mkdir(parents=True)
            renewal.ROOT=root;renewal.RESULTS=root/'results/A'
            counter=root/'counter';child_done=root/'child_done';new_done=root/'new_done'
            child_code='import pathlib,time,sys; p=pathlib.Path(sys.argv[1]); [(p.write_text(str(i)),time.sleep(.04)) for i in range(35)];pathlib.Path(sys.argv[2]).touch()'
            parent_code='import subprocess,sys,time;subprocess.Popen([sys.executable,"-c",sys.argv[1],sys.argv[2],sys.argv[3]]);time.sleep(60)'
            controller=subprocess.Popen([sys.executable,'-c',parent_code,child_code,str(counter),str(child_done)],
                stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            wait_for(counter.exists);old=renewal.process_info(controller.pid)
            bad=dict(old,start_ticks='invalid');assert renewal.same_process(bad) is None
            renewal.pause_controller(old);first=counter.read_text();time.sleep(.15)
            assert counter.read_text()!=first, 'Healthy child was paused with its controller'
            assert renewal.retire_drained(old) is False, 'Controller retired while healthy child alive'
            group={'state':'draining_old_workers','old':old,'parent':None,
                'command':[sys.executable,'-c','from pathlib import Path;import sys;Path(sys.argv[1]).touch()',str(new_done)]}
            renewal.launch_when_drained('cpu',group);assert not new_done.exists()
            wait_for(child_done.exists);wait_for(lambda:not renewal.live_descendants(old['pid']))
            with (logs/'gbdt_queue.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                renewal.launch_when_drained('cpu',group);assert group['state']=='waiting_for_original_locks' and not new_done.exists()
            renewal.launch_when_drained('cpu',group);assert group['state']=='running'
            wait_for(new_done.exists);new=group['new'];first_pid=new['pid']
            renewal.launch_when_drained('cpu',group);assert group['new']['pid']==first_pid
            controller.wait(timeout=5)
    finally:
        if controller and controller.poll() is None:
            record=renewal.process_info(controller.pid)
            if record is not None:renewal.restore_controller(record)
            controller.terminate();controller.wait(timeout=5)
        if new:
            info=renewal.same_process(new)
            if info and info['state'] not in ('Z','X'):os.kill(new['pid'],signal.SIGTERM)
        renewal.ROOT=saved_root;renewal.RESULTS=saved_results


if __name__=='__main__':
    check_policy()
    if Path('/proc/self/stat').exists():
        check_handoff()
        print('PASS: policy reload without restart, wrong-instance rejection, real healthy-child progress during controller pause, natural drain, original-lock collision and single replacement')
    else:
        print('PASS: dynamic policy and wrong-instance rejection; real process handoff must be verified on the Linux server')
