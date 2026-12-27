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


def idle(snap,gpus=(0,1)):
    return all(i in snap and not snap[i]['processes'] and snap[i]['used_mib']<=256
               and snap[i]['util']<=5 for i in gpus)


def occupied(item):
    return bool(item['processes']) or item['used_mib']>256


def intruder(item,own_peak_bytes=None,margin_mib=800):
    """独占计时时判断卡上有没有别人：进程多于一个，或显存明显超过我们自己的用量。

    margin 是 CUDA 上下文的固定开销，在这台服务器上实测约 450 MiB。
    """
    if len(item['processes'])>1:return f"processes={item['processes']}"
    if own_peak_bytes is not None and item['used_mib']>own_peak_bytes/2**20+margin_mib:
        return f"used_mib={item['used_mib']}"
    return None


class IdleGate:
    def __init__(self,seconds=60):self.seconds=seconds;self.since=None
    def update(self,now,is_idle):
        if not is_idle:self.since=None;return False
        if self.since is None:self.since=now
        return now-self.since>=self.seconds


def wait_loop(observe,launch,log,seconds=30,poll=5,clock=time.monotonic,sleep=time.sleep,stop=lambda:False):
    """两张卡各自计时；任意一张连续空闲满 seconds 秒就启动，并告诉调度程序是哪几张。"""
    gates={g:IdleGate(seconds) for g in (0,1)}
    while not stop():
        try:snap=observe();error=None
        except Exception as e:snap={};error=str(e)
        now=clock();ready=[g for g in gates if gates[g].update(now,idle(snap,(g,)))]
        waited={str(g):0 if gates[g].since is None else round(now-gates[g].since,1) for g in gates}
        log(dict(status='idle_countdown' if any(gates[g].since is not None for g in gates) else 'waiting',
                 snapshot=snap,error=error,idle_seconds=waited))
        if ready:
            # 启动前再看一次，避免用过期的状态。
            try:fresh=observe();confirmed=[g for g in ready if idle(fresh,(g,))]
            except Exception:confirmed=[]
            if confirmed:return launch(confirmed)
            for g in ready:gates[g].update(now,False)
        sleep(poll)
    return None
