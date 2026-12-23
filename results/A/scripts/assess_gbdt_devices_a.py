"""Compare bounded CPU/GPU prefixes using official GBDT transformations, outside baseline outputs."""
import argparse
import copy
import csv
import datetime as dt
import fcntl
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
STAGE=ROOT/'paper/local/gbdt-device-assessment-20261223'
DATASETS=('california','higgs-small','tabred/cooking-time')


def worker(args):
    rows=list(csv.DictReader((ROOT/'results/A/gbdt_manifest.csv').open()))
    row=next(r for r in rows if r['model']==args.model and r['dataset_split']==args.dataset)
    kind=row['repository'];project=ROOT/'paper/local'/f'a-gbdt-{kind}'
    if kind=='tabred':project=project/'paper'
    os.environ['PROJECT_DIR']=str(project)
    os.environ['CUDA_VISIBLE_DEVICES']='0' if args.device=='gpu' else ''
    sys.path.insert(0,str(project));os.chdir(ROOT/'paper')
    import lib
    lib.configure_libraries()
    from gbdt_worker_a import install_split_reader
    if kind=='tabred':install_split_reader(lib)
    cache=STAGE/'cache'/kind;cache.mkdir(parents=True,exist_ok=True)
    lib.CACHE_DIR=cache
    if kind=='tabr':lib.env.CACHE_DIR=cache
    else:lib.util.CACHE_DIR=cache
    lib.backup_output=lambda *_:None
    lib.util.backup_output=lambda *_:None
    module=importlib.import_module(f'bin.{args.model}_')
    original=lib.load_config((ROOT/row['config']).with_suffix(''))
    output=STAGE/'outputs'/args.model/args.dataset.replace('/','__')/args.device
    output.parent.mkdir(parents=True,exist_ok=True)
    config=copy.deepcopy(original)
    key='iterations' if args.model=='catboost' else 'n_estimators'
    config['model'][key]=args.rounds
    if args.model=='xgboost':
        import xgboost
        config['model']['n_jobs']=8 if args.device=='cpu8' else 1
        if args.device=='gpu':
            if int(xgboost.__version__.split('.')[0])>=2:
                config['model'].update(tree_method='hist',device='cuda')
            else:config['model'].update(tree_method='gpu_hist',gpu_id=0)
    else:
        config['model']['task_type']='GPU' if args.device=='gpu' else 'CPU'
        config['model']['thread_count']=4
        if args.device=='gpu':config['model']['devices']='0'
    config['fit']['verbose' if args.model=='xgboost' else 'logging_level']=False if args.model=='xgboost' else 'Silent'
    warm=copy.deepcopy(config);warm['model'][key]=8
    module.main(warm,output.with_name(output.name+'-warm'))
    start=time.monotonic();report=module.main(copy.deepcopy(config),output)
    sys.path.insert(0,str(ROOT/'paper/tools'));from course_metrics import _seconds
    info=json.loads((ROOT/'paper'/row['data_directory']/'info.json').read_text())
    result={'model':args.model,'dataset':args.dataset,'device':args.device,'rounds':args.rounds,
            'warmup_rounds':8,'train_rows':info['train_size'],
            'n_features':sum(info.get(k,0) for k in ('n_num_features','n_bin_features','n_cat_features')),
            'training_seconds':_seconds(report['time']),'wall_seconds':time.monotonic()-start,
            'best_iteration':report.get('best_iteration'),'cpu_threads':config['model'].get('n_jobs',4),
            'source_config':row['config'],'original_iterations':original['model'][key],
            'status':'completed','error':''}
    print('DEVICE_RESULT '+json.dumps(result),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--model',choices=('xgboost','catboost'))
    parser.add_argument('--dataset')
    parser.add_argument('--device',choices=('cpu','cpu8','gpu'))
    parser.add_argument('--rounds',type=int,default=128)
    args=parser.parse_args()
    if args.worker:worker(args);return
    if args.rounds!=128:parser.error('Assessment is bounded to 128 rounds')
    STAGE.mkdir(parents=True,exist_ok=True)
    locks=[]
    try:
        for name in ('gbdt_device_assessment.lock','run_a_supplement.lock','run_a_fill.lock','run_a.lock'):
            stream=(ROOT/'results/A/logs'/name).open('a');locks.append(stream)
            fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        results=[]
        manifest=list(csv.DictReader((ROOT/'results/A/gbdt_manifest.csv').open()))
        for model in ('xgboost','catboost'):
            for dataset in DATASETS:
                kind=next(r['repository'] for r in manifest if r['model']==model and r['dataset_split']==dataset)
                python=ROOT/f'paper/local/a-gbdt-{kind}-env/bin/python'
                for device in (('cpu','cpu8','gpu') if model=='xgboost' else ('cpu','gpu')):
                    print('ASSESSING',model,dataset,device,flush=True)
                    command=[str(python),'-u',str(Path(__file__).resolve()),'--worker','--model',model,
                             '--dataset',dataset,'--device',device,'--rounds','128']
                    environment=os.environ|{'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
                    log=STAGE/(model+'__'+dataset.replace('/','__')+'__'+device+'.log')
                    try:
                        proc=subprocess.run(command,cwd=ROOT,env=environment,text=True,
                                            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=180)
                        log.write_text(proc.stdout)
                        lines=[s for s in proc.stdout.splitlines() if s.startswith('DEVICE_RESULT ')]
                        result=json.loads(lines[-1][14:]) if proc.returncode==0 and lines else {
                            'model':model,'dataset':dataset,'device':device,'rounds':128,
                            'status':'failed','error':proc.stdout[-1500:]}
                    except subprocess.TimeoutExpired as error:
                        log.write_bytes(error.stdout or b'')
                        result={'model':model,'dataset':dataset,'device':device,'rounds':128,
                                'status':'timed_out','error':'180-second bounded test'}
                    results.append(result)
                    (STAGE/'results.json').write_text(json.dumps({'checked_at':dt.datetime.now().isoformat(),
                        'context':'existing CPU CatBoost worker kept running; prefixes are not baseline results',
                        'results':results},indent=2)+'\n')
                    print('RESULT',json.dumps(result),flush=True)
        fields=['model','dataset','device','rounds','warmup_rounds','train_rows','n_features','cpu_threads',
                'training_seconds','wall_seconds','best_iteration','original_iterations','status','error']
        with (ROOT/'results/A/gbdt_cpu_gpu_assessment.csv').open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(results)
    finally:
        for stream in reversed(locks):stream.close()


if __name__=='__main__':main()
