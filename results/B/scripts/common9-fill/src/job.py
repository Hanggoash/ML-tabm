"""One isolated task attempt. A durable receipt lets the supervisor recover safely."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from common import HERE,read,write,sha,safe_output,server_only


def needs_heads(spec):
    return False  # 本次不做子模型分析


def validate(spec):
    out=safe_output(spec['output'])
    if spec['kind'] in ('train','timing'):
        if not (out/'DONE').is_file():raise ValueError('Training DONE is missing')
        report=read(out/'report.json')
        if report['config']!=spec['config']:raise ValueError('Training configuration mismatch')
        parts=['val'] if spec['role']=='tune' else ['val','test']
        for part in parts:
            if not math.isfinite(float(report['metrics'][part]['score'])):raise ValueError('Invalid score')
        if not (out/'checkpoint.pt').is_file() or not (out/'profile.json').is_file():raise ValueError('Missing weights/profile')
        if needs_heads(spec) and not (out/'heads-val.npy').exists():
            # A successfully completed downstream CPU analysis may already have removed these temporary files.
            analysis=HERE/'results/heads'/(spec['tid']+'.json')
            if not analysis.is_file():raise ValueError('Missing member predictions')
    else:
        result=read(out)
        if not result:raise ValueError('Missing analysis/benchmark result')
        if result.get('device')!='CPU':raise ValueError('Analysis must be CPU-only')


def execute(spec,fd=None):
    started=time.time();out=safe_output(spec['output']);error=None
    try:
        if spec['kind'] in ('train','timing'):
            out.parent.mkdir(parents=True,exist_ok=True)
            env=os.environ.copy();env['COURSE_ROLE']='tune' if spec['role']=='tune' else 'formal';env['CAPACITY_SAVE_HEADS']='1' if needs_heads(spec) else '0';env['CAPACITY_EXCLUSIVE']='1' if spec['kind']=='timing' else '0'
            command=[sys.executable,'-B',str(HERE/'src/model_train.py'),str(safe_output(spec['config_path'])),'--output',str(out)]
            process=subprocess.Popen(command,cwd=HERE/'paper',env=env,pass_fds=() if fd is None else (fd,))
            write(HERE/'runtime/pids'/(spec['tid']+'.json'),dict(wrapper=os.getpid(),training=process.pid))
            if process.wait()!=0:raise RuntimeError('Training process failed; see task log')
        elif spec['kind']=='heads':
            os.nice(10)
            from heads import run
            run(safe_output(spec['source']),spec['group'],out)
        else:
            os.nice(10)
            from ensemble import run
            run({int(s):safe_output(p) for s,p in spec['source'].items()},spec['group'],out)
        validate(spec);success=True
    except Exception as e:
        import traceback
        traceback.print_exc();error=str(e);success=False
    write(safe_output(spec['receipt']),dict(task=spec['tid'],attempt=spec['attempt'],success=success,
          error=error,started=started,finished=time.time(),process_wall_seconds=time.time()-started,
          gpu=spec.get('gpu'),kind=spec['kind']))
    return 0 if success else 1


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('spec');p.add_argument('--hold-fd',type=int);args=p.parse_args()
    server_only();sys.exit(execute(read(safe_output(args.spec)),args.hold_fd))
