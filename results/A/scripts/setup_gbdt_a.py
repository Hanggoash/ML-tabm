"""Create isolated GBDT environments and validate real official CPU model paths."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess

from prepare_a import ROOT,PAPER,RESULTS,require_branch_a
from prepare_deferred_a import atomic


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--install',action='store_true')
    args=parser.parse_args();require_branch_a()
    training=PAPER/'local/a-blackwell-env/bin/python'
    environment=os.environ|{'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1',
        'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1'}
    site=subprocess.check_output([str(training),'-c','import sysconfig;print(sysconfig.get_path("purelib"))'],text=True).strip()
    versions={}
    for kind in ('tabr','tabred'):
        target=PAPER/'local'/f'a-gbdt-{kind}-env';python=target/'bin/python'
        if not python.exists():subprocess.run([str(training),'-m','venv','--system-site-packages',str(target)],check=True)
        own_site=subprocess.check_output([str(python),'-c','import sysconfig;print(sysconfig.get_path("purelib"))'],text=True).strip()
        (Path(own_site)/'a_prepared_training_environment.pth').write_text(site+'\n')
        requirements=RESULTS/'scripts'/f'requirements-gbdt-{kind}.txt'
        if args.install:
            subprocess.run([str(python),'-m','pip','install','--disable-pip-version-check','-r',str(requirements)],check=True,env=environment)
        expected=dict(line.strip().split('==') for line in requirements.read_text().splitlines() if line.strip() and not line.startswith('#'))
        command='import importlib.metadata as m,json; print(json.dumps({p:m.version(p) for p in '+repr(list(expected))+'}))'
        actual=json.loads(subprocess.check_output([str(python),'-c',command],text=True,env=environment))
        if actual!=expected:raise ValueError(f'{kind} dependency versions differ: {actual} != {expected}')
        imported=json.loads(subprocess.check_output([str(python),'-c',
            'import xgboost,lightgbm,catboost,torch,numpy,json;print(json.dumps({"torch":torch.__version__,"numpy":numpy.__version__,"gpu_visible":torch.cuda.is_available()}))'],text=True,env=environment))
        if imported['gpu_visible']:raise ValueError('GBDT validation unexpectedly exposes GPU')
        versions[kind]={'packages':actual,'inherited':imported}
    atomic(RESULTS/'logs/gbdt_environment.json',json.dumps({'ready':True,'environments':versions},indent=2)+'\n')
    rows=list(csv.DictReader((RESULTS/'gbdt_manifest.csv').open()))
    selected=[r for r in rows if r['dataset_split'] in ('churn','california','tabred/sberbank-housing','tabred/ecom-offers')]
    if len(selected)!=12:raise ValueError(f'Expected 12 smoke cases, got {len(selected)}')
    evidence=[]
    for row in selected:
        python=PAPER/'local'/f'a-gbdt-{row["repository"]}-env/bin/python'
        log=RESULTS/'logs'/f'gbdt_smoke_{row["repository"]}_{row["model"]}_{row["dataset_split"].replace("/","__")}.log'
        command=[str(python),str(RESULTS/'scripts/gbdt_worker_a.py'),row['model'],row['repository'],
                 str((ROOT/row['config']).parent),'--seeds','1','--smoke']
        with log.open('a') as stream:
            subprocess.run(command,cwd=ROOT,env=environment,stdout=stream,stderr=subprocess.STDOUT,check=True)
        output=PAPER/'exp/course/A/preparation-smoke'/row['repository']/row['model']/Path(row['dataset_split']).name/'trial/0'
        if not all((output/file).is_file() for file in ('DONE','report.json','predictions.npz')):
            raise ValueError('Smoke output is incomplete')
        report=json.loads((output/'report.json').read_text())
        evidence.append({'repository':row['repository'],'model':row['model'],'dataset_split':row['dataset_split'],
                         'report_sha256':hashlib.sha256((output/'report.json').read_bytes()).hexdigest(),
                         'primary_metrics':report['metrics']['test'],
                         'note':'8-tree preparation smoke; excluded from formal experiments.'})
    python=PAPER/'local/a-gbdt-tabred-env/bin/python'
    subprocess.run([str(python),str(RESULTS/'scripts/check_deferred_a.py')],cwd=ROOT,env=environment,check=True)
    atomic(RESULTS/'logs/gbdt_smoke.json',json.dumps({'ready':True,'n_cases':12,'cases':evidence},indent=2)+'\n')
    subprocess.run([str(python),str(RESULTS/'scripts/queue_gbdt_a.py'),'--preflight-only'],cwd=ROOT,env=environment,
                   stdout=subprocess.DEVNULL,check=True)
    print('PASS: both isolated environments, 12 real official CPU smoke cases, split identity and queue preflight',flush=True)


if __name__=='__main__':main()
