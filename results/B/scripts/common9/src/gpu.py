"""nvidia-smi telemetry; invalid/missing observations never count as idle."""
import csv
import io
import subprocess
import time


def snapshot():
    def query(flag):
        r=subprocess.run(['nvidia-smi',flag,'--format=csv,noheader,nounits'],
                         capture_output=True,text=True,timeout=10,check=True)
        return list(csv.reader(io.StringIO(r.stdout)))
    rows=query('--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total,power.draw')
    result={int(r[0]):dict(uuid=r[1].strip(),util=float(r[2]),used_mib=float(r[3]),
                          total_mib=float(r[4]),power_watts=float(r[5]),processes=[]) for r in rows}
    # Some containers hide process rows; memory/utilization gates remain mandatory.
    for r in query('--query-compute-apps=gpu_uuid,pid,used_gpu_memory'):
        if not r: continue
        for item in result.values():
            if item['uuid']==r[0].strip():item['processes'].append(int(r[1]))
    if not {0,1}<=set(result):raise RuntimeError('Both physical GPU0 and GPU1 must be visible')
    return result


def idle(snap):
    return all(i in snap and not snap[i]['processes'] and snap[i]['used_mib']<=256
               and snap[i]['util']<=5 for i in [0,1])


class IdleGate:
    def __init__(self,seconds=60):self.seconds=seconds;self.since=None
    def update(self,now,is_idle):
        if not is_idle:self.since=None;return False
        if self.since is None:self.since=now
        return now-self.since>=self.seconds


def wait_loop(observe,launch,log,seconds=60,poll=5,clock=time.monotonic,sleep=time.sleep,stop=lambda:False):
    gate=IdleGate(seconds)
    while not stop():
        try:snap=observe();ok=idle(snap);error=None
        except Exception as e:snap={};ok=False;error=str(e)
        ready=gate.update(clock(),ok)
        log(dict(status='idle_countdown' if ok else 'waiting',snapshot=snap,error=error,
                 idle_seconds=0 if gate.since is None else clock()-gate.since))
        if ready:
            # Fresh observation immediately before launch, not a stale idle snapshot.
            try:confirmed=idle(observe())
            except Exception:confirmed=False
            if confirmed:return launch()
            gate.update(clock(),False)
        sleep(poll)
    return None
