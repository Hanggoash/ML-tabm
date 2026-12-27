"""Memory admission and modest throughput feedback; no changes to scientific settings."""
import os
from pathlib import Path
from common import GIB


def host_memory():
    data={}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key,value=line.split(':',1);data[key]=int(value.strip().split()[0])*1024
    return data['MemAvailable'],data['MemTotal']


def host_ok(available,total,policy,additional=0):
    return available-additional>=max(policy['host_free_min_gib']*GIB,total*policy['host_free_fraction'])


def budget(group,dataset,peak,policy):
    if peak:
        return int(peak*policy['memory_peak_factor']+policy['process_margin_mib']*1024**2)
    # Cold estimate includes resident data, per-member epoch permutations, materialized inputs,
    # activations, weights/gradients/Adam state. Live first-step/validation peaks replace it.
    n,d,k=group['n'],group['d'],group['k'];b=dataset['batch_size'];width=dataset['encoded_width']
    parameters=width*d+max(0,n-1)*d*d+8*k*n*d
    if group.get('family') in ('packed','packed-same'):parameters*=k  # 不共享权重
    estimate=(dataset['gpu_dataset_bytes']*1.5 + k*dataset['train_size']*16
              + b*k*(width+3*n*d)*4 + parameters*20)
    return int(estimate*policy['memory_peak_factor']+policy['process_margin_mib']*1024**2)


def fits(active_budgets,candidate,snapshot,policy):
    used=snapshot['used_mib']*1024**2;free=(snapshot['total_mib']-snapshot['used_mib'])*1024**2
    return (sum(active_budgets)+candidate<=policy['gpu_budget_gib']*GIB
            and used<policy['gpu_stop_dispatch_gib']*GIB
            and free>=candidate+policy['gpu_free_safety_gib']*GIB)


class Feedback:
    def __init__(self,policy):
        self.policy=policy;self.target=policy['initial_slots'];self.previous=None;self.bad=0;self.cooldown=0

    def adjust(self,rates,headroom):
        reason='insufficient comparable work';ratio=None
        previous=self.previous
        if previous and rates:
            old=previous['rates'];common=[g for g in rates if g in old and old[g]>0 and rates[g]>0]
            coverage=min(sum(rates[g] for g in common)/max(sum(rates.values()),1e-9),
                         sum(old[g] for g in common)/max(sum(old.values()),1e-9))
            if common and coverage>=0.5:
                weights=[old[g] for g in common]
                ratio=sum((rates[g]/old[g])*w for g,w in zip(common,weights))/sum(weights)
        old_target=self.target
        if self.cooldown:
            self.cooldown-=1;reason='observe after reduction'
        elif ratio is not None and ratio<0.9:
            self.bad+=1;reason='comparable throughput fell; confirmation pending'
            if self.bad>=2:
                self.target=max(1,self.target-self.policy['slot_increment']);self.bad=0;self.cooldown=1
                reason='confirmed comparable throughput decrease'
        elif ratio is not None and ratio<=1.05:
            self.bad=0;reason='comparable throughput near plateau'
        elif headroom and rates:
            self.bad=0;self.target=min(self.policy['max_slots'],self.target+self.policy['slot_increment'])
            reason='measured improvement' if ratio is not None else 'resource-bounded exploration; optimum not established'
        self.previous=dict(rates=dict(rates),target=old_target)
        return dict(before=old_target,after=self.target,ratio=ratio,reason=reason)
