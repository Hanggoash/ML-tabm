"""Inventory ledger and one-purchase guard for this chat's AutoDL monitor.

The current application chat reads the logged-in browser with cua_repl and supplies
full AX snapshots. This helper does not export cookies or submit payments.
"""
import argparse
import datetime as dt
import fcntl
import json
import os
import re
import subprocess
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
POLICY = ROOT/'results/A/scripts/autodl_watch_policy.json'
RUNTIME = ROOT/'paper/local/autodl-watch'
STOPPED = {'rented','experiments_running','completed','blocked','cancelled','purchase_submitting'}

def now():
    return dt.datetime.now().astimezone().isoformat(timespec='seconds')

def write_json(path, data):
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    os.chmod(temporary,0o600)
    temporary.replace(path)

def stock_from_snapshot(text):
    counts = {(int(a),int(b)) for a,b in re.findall(
        r'(?:Description:\s*|\btext\s+)RTX\s+4090\s*\(\s*(\d+)\s*/\s*(\d+)\s*\)',text)}
    if len(counts)!=1:
        raise ValueError('Expected one exact, unambiguous RTX 4090 inventory label')
    free,total=counts.pop()
    if not 0<=free<=total:
        raise ValueError('Invalid inventory')
    return {'free':free,'total':total}

def candidates_from_snapshot(snapshot,policy):
    text='\n'.join(m[1].strip() for line in snapshot.splitlines()
                   if (m:=re.match(r'\s*\d+\s+text\s+(.*)',line)))
    starts=list(re.finditer(r'^([^/\n]+?)\s*/\s*(\S+机)\s+([a-z0-9]{8,})$',text,re.M))
    items=[]
    patterns={'vram_gb':r'^RTX\s+4090\s*/\s*(\d+)\s*GB$',
              'free':r'空闲/总量\s+(\d+)\s*/\s*\d+',
              'cpu_cores':r'CPU:\s*(\d+)\s*核','ram_gb':r'内存:\s*(\d+)\s*GB',
              'driver_cuda':r'CUDA版本:\s*[≤<]?\s*([\d.]+)',
              'listed_daily_cny':r'^￥\s*([\d.]+)\s*/日$'}
    for i,start in enumerate(starts):
        block=text[start.end():starts[i+1].start() if i+1<len(starts) else len(text)]
        matches={k:re.search(p,block,re.M) for k,p in patterns.items()}
        disk=re.search(r'数据盘:\s*(\d+)\s*GB\s*[，,]\s*可扩容\s*([\d.]+)\s*GB',block)
        if not disk or not all(matches.values()):
            continue
        item={k:(m[1] if k=='driver_cuda' else float(m[1])) for k,m in matches.items()}
        item.update(region=start[1].strip(),machine=start[2],machine_id=start[3],
                    gpu_model='RTX 4090',data_disk_gb=int(disk[1]),expandable_gb=float(disk[2]))
        cuda=tuple(int(x) for x in item['driver_cuda'].split('.'))
        minimum=tuple(int(x) for x in policy['minimum_driver_cuda'].split('.'))
        if (item['free']>=1 and item['cpu_cores']>=policy['minimum_cpu_cores']
            and item['ram_gb']>=policy['minimum_ram_gb'] and item['vram_gb']>=24
            and item['data_disk_gb']>=50
            and item['data_disk_gb']+item['expandable_gb']>=policy['minimum_total_data_disk_gb']
            and minimum<=cuda<(15,) and 0<item['listed_daily_cny']<=80):
            items.append(item)
    return sorted(items,key=lambda x:(x['listed_daily_cny'],-x['cpu_cores'],-x['ram_gb']))

def load_policy(path):
    p=json.loads(path.read_text())
    expected={'gpu_model':'RTX 4090','gpu_count':1,'billing':'day','days':1,
              'max_total_cny':80,'auto_renew':False}
    if any(p.get(k)!=v for k,v in expected.items()):
        raise ValueError('Policy differs from the user-authorized purchase')
    return p

class Ledger:
    def __init__(self,runtime,policy):
        self.runtime,self.policy=runtime,policy
        runtime.mkdir(parents=True,exist_ok=True,mode=0o700)
        os.chmod(runtime,0o700)
        self.lock=(runtime/'ledger.lock').open('a')
        fcntl.flock(self.lock,fcntl.LOCK_EX)
        self.path=runtime/'state.json'
        self.state=json.loads(self.path.read_text()) if self.path.exists() else {}
    def save(self,**changes):
        self.state.update(changes,updated_at=now())
        write_json(self.path,self.state)
        return self.state
    def event(self,event,**values):
        with (self.runtime/'events.jsonl').open('a') as f:
            f.write(json.dumps({'at':now(),'event':event,**values},ensure_ascii=False)+'\n')
    def arm(self,thread_id):
        if not thread_id or self.state.get('status') in STOPPED or (self.runtime/'STOP').exists():
            raise ValueError('Missing chat ID, prior purchase, or stop marker; review before arming')
        self.event('armed')
        return self.save(status='watching',thread_id=thread_id,started_at=now(),
                         policy=self.policy,checks=0,purchase_count=0)
    def observe(self,snapshot,region=None):
        if not self.state:
            raise ValueError('Run arm first')
        if (self.runtime/'STOP').exists():
            return self.save(status='cancelled')
        if self.state.get('status') in STOPPED:
            return self.state
        inventory=stock_from_snapshot(snapshot)
        candidates=candidates_from_snapshot(snapshot,self.policy)
        if region and region not in self.policy['preferred_regions']:
            raise ValueError('Region was not part of the authorized monitor')
        if region and any(x['region']!=region for x in candidates):
            raise ValueError('Candidate and selected region disagree; refresh')
        if not inventory['free'] and candidates:
            raise ValueError('Model and machine inventory disagree; refresh')
        observed_at=now()
        inventories=dict(self.state.get('inventories',{}))
        previous=inventories.get(region,{}) if region else self.state.get('inventory',{})
        if inventory!={k:previous.get(k) for k in ('free','total')}:
            self.event('inventory',region=region,**inventory)
        if region:
            inventories[region]={**inventory,'checked_at':observed_at}
        return self.save(status='candidate_available' if candidates else 'watching',
                         inventory=inventory,region=region,inventories=inventories,
                         candidates=candidates,last_check_at=observed_at,
                         checks=self.state.get('checks',0)+1)
    def claim(self,machine_id,total):
        if ((self.runtime/'STOP').exists() or self.state.get('status')!='candidate_available'
            or self.state.get('purchase_count',0)):
            raise ValueError('No fresh candidate, or a purchase/stop already exists')
        checked=dt.datetime.fromisoformat(self.state['last_check_at'])
        if (dt.datetime.now().astimezone()-checked).total_seconds()>180:
            raise ValueError('Candidate is stale; refresh')
        if not 0<total<=80:
            raise ValueError('Final checkout exceeds the authorized budget')
        item=next((x for x in self.state['candidates'] if x['machine_id']==machine_id),None)
        if item is None:
            raise ValueError('Machine was not a verified eligible RTX 4090 candidate')
        claim_id=str(uuid.uuid4())
        self.event('purchase_guard_claimed',machine_id=machine_id,total_cny=total)
        return self.save(status='purchase_submitting',claim_id=claim_id,candidate=item,
                         total_cny=total,purchase_count=1,claimed_at=now(),
                         instance_name='ML-tabm-A-4090-'+claim_id[:8])
    def receipt(self,receipt):
        if not receipt.get('claim_id') or receipt['claim_id']!=self.state.get('claim_id'):
            raise ValueError('Receipt does not match the purchase claim')
        status=receipt.get('status')
        if status not in {'rented','experiments_running','completed','blocked'}:
            raise ValueError('Invalid receipt status')
        if status!='blocked':
            expected={'gpu_model':'RTX 4090','gpu_count':1,'days':1,'auto_renew':False,'billing':'day'}
            if (any(receipt.get(k)!=v for k,v in expected.items()) or not receipt.get('instance_id')
                or not 0<receipt.get('total_cny',0)<=80):
                raise ValueError('Receipt does not confirm the authorized purchase')
            if dt.datetime.fromisoformat(receipt['expires_at']).tzinfo is None:
                raise ValueError('Expiry requires a timezone')
        self.event('purchase_receipt',status=status)
        return self.save(status=status,receipt=receipt)
    def close(self):
        self.lock.close()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('arm','observe','claim','receipt','status','stop'))
    p.add_argument('--policy',type=Path,default=POLICY)
    p.add_argument('--runtime',type=Path,default=RUNTIME)
    p.add_argument('--thread-id',default=os.environ.get('CODEX_THREAD_ID'))
    p.add_argument('--snapshot',type=Path)
    p.add_argument('--region',choices=load_policy(POLICY)['preferred_regions'])
    p.add_argument('--machine-id')
    p.add_argument('--total-cny',type=float)
    p.add_argument('--receipt',type=Path)
    args=p.parse_args()
    ledger=Ledger(args.runtime,load_policy(args.policy))
    try:
        if args.action=='arm':
            if subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()!='A':
                raise ValueError('Expected branch A')
            result=ledger.arm(args.thread_id)
        elif args.action=='observe':
            if not args.snapshot:p.error('observe requires --snapshot with a full AX snapshot')
            result=ledger.observe(args.snapshot.read_text(),args.region)
        elif args.action=='claim':
            if not args.machine_id or args.total_cny is None:p.error('claim requires machine ID and checkout total')
            result=ledger.claim(args.machine_id,args.total_cny)
        elif args.action=='receipt':
            if not args.receipt:p.error('receipt requires --receipt JSON_FILE')
            result=ledger.receipt(json.loads(args.receipt.read_text()))
        elif args.action=='stop':
            (args.runtime/'STOP').touch(mode=0o600)
            result=ledger.save(status='cancelled')
            ledger.event('cancelled')
        else:result=ledger.state or {'status':'not_started'}
        print(json.dumps(result,ensure_ascii=False,indent=2))
    finally:ledger.close()

if __name__=='__main__':main()
