"""Low-overhead operational records; concurrent timings are never benchmark data."""
import json
import os
from pathlib import Path
import statistics
import time
import torch
from common import write


EXCLUSIVE=os.environ.get('CAPACITY_EXCLUSIVE')=='1'


class CapacityProfile:
    def __init__(self,device,output):
        self.device=device;self.output=Path(output);self.started=time.perf_counter()
        self.epochs=[];self.steps=0;self.last_live=0;self.admitted=False
        self.training_peak_allocated=0;self.training_peak_reserved=0
        self.validation_peak_allocated=0;self.validation_peak_reserved=0
        self.round_steps=0

    def peaks(self,training=True):
        prefix='training' if training else 'validation'
        for suffix,fn in [('allocated',torch.cuda.max_memory_allocated),('reserved',torch.cuda.max_memory_reserved)]:
            key=prefix+'_peak_'+suffix
            setattr(self,key,max(getattr(self,key),fn()))

    def live(self,force=False):
        if force or time.perf_counter()-self.last_live>=5:
            self.last_live=time.perf_counter()
            write(self.output/'live.json',dict(pid=os.getpid(),time=time.time(),steps=self.steps,
                 elapsed=time.perf_counter()-self.started,memory_ready=self.admitted,
                 peak_reserved_bytes=max(self.training_peak_reserved,self.validation_peak_reserved,
                                         torch.cuda.max_memory_reserved()),
                 current_allocated_bytes=torch.cuda.memory_allocated(),
                 current_reserved_bytes=torch.cuda.memory_reserved()))

    def begin_epoch(self):
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        self.epoch_started=time.perf_counter();self.round_steps=0

    def begin_step(self):pass

    def end_step(self,model,dataset,apply_model,eval_batch_size):
        self.steps+=1;self.round_steps+=1
        if not self.admitted:
            # One validation batch checks workspace needs without optimizing or consuming RNG.
            self.peaks();model.eval()
            with torch.inference_mode():
                result=apply_model('val',torch.arange(min(eval_batch_size,dataset.size('val')),device=self.device))
                if not torch.isfinite(result).all():raise ValueError('Non-finite initial validation prediction')
            del result;model.train();torch.cuda.synchronize();self.peaks(False)
            self.admitted=True
        self.live()

    def end_training(self):
        torch.cuda.synchronize();self.train_seconds=time.perf_counter()-self.epoch_started
        self.peaks();torch.cuda.reset_peak_memory_stats()

    def end_epoch(self,epoch,loss,metrics):
        torch.cuda.synchronize();self.peaks(False)
        row=dict(epoch=epoch,train_loss=loss,val=metrics['val'],steps=self.round_steps,
                 train_seconds=self.train_seconds,epoch_seconds=time.perf_counter()-self.epoch_started,
                 concurrent_timing=not EXCLUSIVE)
        self.epochs.append(row)
        with (self.output/'epochs.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        self.live(True)

    def finish_loop(self):
        torch.cuda.synchronize();self.loop_seconds=time.perf_counter()-self.started

    def save(self,n_parameters):
        self.peaks(False)
        profile=dict(gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),gpu_name=torch.cuda.get_device_name(0),
             epochs=len(self.epochs),steps=self.steps,n_parameters=n_parameters,
             train_loop_wall_seconds=self.loop_seconds,
             summed_epoch_train_seconds=sum(x['train_seconds'] for x in self.epochs),
             timing_scope='GPU-exclusive complete training; excludes final export' if EXCLUSIVE else
                          'observed concurrent execution; excludes final export; not standalone speed',
             training_peak_allocated_bytes=self.training_peak_allocated,
             training_peak_reserved_bytes=self.training_peak_reserved,
             validation_peak_allocated_bytes=self.validation_peak_allocated,
             validation_peak_reserved_bytes=self.validation_peak_reserved)
        write(self.output/'profile.json',profile);self.live(True);return profile
