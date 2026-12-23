"""Server-only data validation/cache warmup and small CUDA functional check."""
import argparse
import json
import platform
from pathlib import Path
import sys
from common import HERE,PROJECT,read,write,sha,server_only


def data_check():
    import numpy as np
    import lib.data
    templates=read(HERE/'assets/datasets.json');manifest=read(HERE/'assets/data-files.json')
    summary={}
    for ds,template in templates.items():
        base=PROJECT/'vendor/tabm/paper/data'/ds
        if base.is_symlink():raise ValueError('Dataset directory must be inside the project: '+ds)
        for name,expected in manifest.items():
            if name.split('/')[0]!=ds:continue
            p=PROJECT/'vendor/tabm/paper/data'/name
            if not p.resolve().is_relative_to(PROJECT):raise ValueError('Dataset file escaped project')
            if not p.is_file() or p.stat().st_size!=expected['bytes'] or sha(p)!=expected['sha256']:
                raise ValueError('Dataset verification failed: '+name)
        dataset=lib.data.build_dataset(**template['data'])
        for part,size in [('train',template['info']['train_size']),('val',template['info']['val_size']),('test',template['info']['test_size'])]:
            if dataset.size(part)!=size:raise ValueError('Dataset size mismatch: '+ds+'/'+part)
        for key,parts in dataset.data.items():
            for p,v in parts.items():
                if np.issubdtype(v.dtype,np.number) and not np.isfinite(v).all():raise ValueError('Non-finite data: '+ds+'/'+key+'/'+p)
        sizes={key:sum(v.nbytes for v in parts.values()) for key,parts in dataset.data.items()}
        cats=dataset.compute_cat_cardinalities()
        summary[ds]=dict(train_size=dataset.size('train'),total_size=dataset.size(None),
             host_array_bytes=sum(sizes.values()),
             gpu_dataset_bytes=sum(dataset.size(p)*(4*dataset.n_num_features+8*(dataset.n_bin_features+dataset.n_cat_features)+8) for p in ['train','val','test']),
             encoded_width=dataset.n_num_features+sum(cats)+2*dataset.n_bin_features,
             n_classes=dataset.task.try_compute_n_classes(),data=template['data'])
        print('DATA_OK',ds,flush=True);del dataset
    write(HERE/'runtime/datasets.json',summary)


def cuda_check(gpu):
    import os
    import numpy as np
    import torch
    import lib
    from model_train import Model
    from heads import metrics
    from sklearn.metrics import roc_auc_score
    expected=read(HERE/'runtime/device-map.json',{}).get(str(gpu),{}).get('uuid',str(gpu))
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=expected or torch.cuda.device_count()!=1:raise ValueError('GPU isolation failed')
    if not torch.cuda.is_bf16_supported():raise ValueError('BF16 is required; no precision fallback')
    lib.configure_libraries()
    for classes in [None,3]:
        model=Model(n_num_features=3,cat_cardinalities=[3],n_classes=classes,bins=None,
                    arch_type='tabm',k=4,share_training_batches=False,
                    backbone=dict(type='MLP',n_blocks=2,d_block=16,dropout=0.1)).cuda()
        optimizer=torch.optim.AdamW(model.parameters(),lr=0.001)
        x=torch.randn(32,3,device='cuda');cat=torch.randint(3,(32,1),device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):p=model(x,cat).squeeze(-1).float()
        target=torch.randn(32,device='cuda') if classes is None else torch.arange(32,device='cuda')%classes
        loss=torch.nn.functional.mse_loss(p.flatten(),target) if classes is None else torch.nn.functional.cross_entropy(p.flatten(0,1),target)
        loss.backward();optimizer.step()
        if not torch.isfinite(loss):raise ValueError('CUDA arithmetic check failed')
        expected=(8,4) if classes is None else (8,4,3)
        if tuple(p.shape)!=expected:raise ValueError('Unexpected ensemble shape')
    for arch in [dict(arch_type='plain'),dict(arch_type='tabm-packed',k=4,share_training_batches=False)]:
        model=Model(n_num_features=3,cat_cardinalities=[],n_classes=None,bins=None,
                    backbone=dict(type='MLP',n_blocks=2,d_block=16,dropout=0.1),**arch).cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16):p=model(torch.randn(32,3,device='cuda')).squeeze(-1).float()
        p.square().mean().backward()
        if tuple(p.shape)!=((32,1) if arch['arch_type']=='plain' else (8,4)):raise ValueError('Unexpected shape: '+arch['arch_type'])
    y=np.array([0,1,1,0,1,0]);p=np.array([.1,.4,.4,.8,.9,.2])
    actual=metrics(y,p,dict(task_type='binclass',score='roc-auc'))['score']
    if abs(actual-roc_auc_score(y,p))>1e-12:raise ValueError('CPU ROC-AUC disagrees with sklearn')
    write(HERE/f'runtime/preflight-gpu{gpu}.json',dict(passed=True,gpu=gpu,python=sys.version,
          torch=torch.__version__,numpy=np.__version__,cuda=torch.version.cuda,
          gpu_name=torch.cuda.get_device_name(0),platform=platform.platform(),formal_training=False))
    print('CUDA_PREFLIGHT_OK',gpu,flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--gpu',type=int,choices=[0,1],required=True)
    parser.add_argument('--data',action='store_true');args=parser.parse_args();server_only()
    if args.data:data_check()
    cuda_check(args.gpu)


if __name__=='__main__':main()
