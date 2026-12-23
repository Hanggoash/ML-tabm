"""Wait for both GPUs idle for one uninterrupted minute, then start once."""
import os
import argparse
from pathlib import Path
import signal
import subprocess
import sys
import time
from common import HERE,read,write,sha,lock,environment,server_only
from gpu import snapshot,wait_loop,idle


def verify():
    for name,expected in read(HERE/'manifest.json')['files'].items():
        path=(HERE/name).resolve()
        if not path.is_relative_to(HERE) or sha(path)!=expected:raise ValueError('Bundle mismatch: '+name)
    # Mac provenance references are audit metadata, not server runtime dependencies.
    # Training code/configuration/library copies are already covered by the payload manifest.


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--now',action='store_true',help='Start immediately after a fresh two-GPU idle check')
    args=parser.parse_args()
    server_only();verify()
    for name in ['runtime','logs','results','configs']:(HERE/name).mkdir(parents=True,exist_ok=True)
    with lock(HERE/'runtime/waiter.lock') as held:
        if held is None:print('ALREADY_ACTIVE: waiter/campaign exists; nothing started',flush=True);return
        if (HERE/'results/ALL_DONE').exists():print('ALREADY_COMPLETE: no training restarted',flush=True);return
        stopped=False
        def stop(signum,frame):
            nonlocal stopped
            stopped=True
        signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
        last=[0]
        def log(value):
            value.update(time=time.time(),pid=os.getpid());write(HERE/'runtime/wait-status.json',value)
            if time.monotonic()-last[0]>=15:
                print(value['status'],'both_idle_seconds='+str(round(value['idle_seconds'],1)),value.get('error') or '',flush=True)
                last[0]=time.monotonic()
        def launch():
            verify();write(HERE/'runtime/device-map.json',snapshot())
            write(HERE/'runtime/wait-status.json',dict(status='launching',time=time.time(),pid=os.getpid(),idle_seconds=0 if args.now else 60))
            print('GPUS_IDLE_START_NOW: starting campaign' if args.now else 'BOTH_GPUS_IDLE_60S: starting campaign',flush=True)
            with (HERE/'logs/supervisor.log').open('a') as f:
                p=subprocess.Popen([sys.executable,'-B',str(HERE/'src/supervisor.py')],cwd=HERE,
                    env=environment(),stdout=f,stderr=subprocess.STDOUT,pass_fds=(held.fileno(),))
            write(HERE/'runtime/launch.json',dict(pid=p.pid,time=time.time(),gpus=[0,1]))
            # Keep the waiting lock for the campaign lifetime; child inherits it if waiter exits.
            code=p.wait();write(HERE/'runtime/wait-status.json',dict(status='campaign_exited',returncode=code,time=time.time()))
            print('CAMPAIGN_EXIT',code,flush=True);return code
        if args.now:
            if (HERE/'runtime/STOP').exists():raise SystemExit('STOP exists; explicitly remove it before resuming')
            if not idle(snapshot()):raise SystemExit('GPUs are occupied; no campaign launched')
            code=launch()
        else:
            code=wait_loop(snapshot,launch,log,seconds=60,poll=5,
                           stop=lambda:stopped or (HERE/'runtime/STOP').exists())
        if code:raise SystemExit(code)
        if stopped:print('WAITER_STOPPED',flush=True)


if __name__=='__main__':main()
