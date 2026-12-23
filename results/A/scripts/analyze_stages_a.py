"""Audit completed stages, call the shared statistics tool, and produce result figures."""
import argparse
from runtime_policy_a import training_cutoff
import csv
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

from prepare_a import ROOT, PAPER, RESULTS, MODELS, PRIORITY, load_config
from prepare_deferred_a import atomic, csv_write
from gbdt_worker_a import decode_nulls
from gbdt_execution_a import report_matches
sys.path.insert(0, str(PAPER/'tools'))
import course_metrics as cm


def audit_group(row):
    evaluation = (ROOT/row['config']).parent
    expected = decode_nulls(load_config(evaluation/'0.toml'))
    files, issues = [evaluation/'0.toml'], []
    for stage, count in (('0-evaluation', 15), ('0-ensemble-5', int(row.get('n_ensembles', 3)))):
        directory = evaluation if stage == '0-evaluation' else evaluation.with_name(stage)
        for seed in range(count):
            report_path = directory/str(seed)/'report.json'
            done = report_path.with_name('DONE')
            if not report_path.is_file() or not done.is_file():
                issues.append(f'{stage}/{seed}: missing report or DONE')
                continue
            try:
                report = json.loads(report_path.read_text())
                config = report['config']
                baseline = expected | {'seed': seed}
                matches = (report_matches(report, baseline, row['model'])
                           if row['model'] in ('xgboost','lightgbm','catboost') else config == baseline)
                if stage == '0-evaluation' and not matches:
                    raise ValueError('Prepared configuration/seed mismatch')
                if stage == '0-ensemble-5' and (config['seeds'] != list(range(seed*5,seed*5+5))
                        or config['data']['path'] != row['data_directory']):
                    raise ValueError('Ensemble members/data mismatch')
                for part in ('val', 'test'):
                    metrics = report['metrics'][part]
                    if not {'accuracy', 'rmse'} & metrics.keys():
                        raise ValueError('No valid primary metric')
                    for key in ('score', 'rmse', 'accuracy', 'roc-auc', 'r2'):
                        if key in metrics and (isinstance(metrics[key], bool)
                                or not isinstance(metrics[key], (int,float)) or not math.isfinite(metrics[key])):
                            raise ValueError(f'Nonfinite metric {part}/{key}')
                files.extend((report_path, done))
            except (KeyError, ValueError) as error:
                issues.append(f'{stage}/{seed}: {error}')
    return files, issues


def projection(rows, destination, official=False):
    roots = {}
    for row in rows:
        model = row['model']
        root = destination/model
        roots[model] = root
        for stage in ('0-evaluation','0-ensemble-5'):
            parent = root/row['dataset_split']
            parent.mkdir(parents=True, exist_ok=True)
            if official:
                if model in ('xgboost','lightgbm','catboost'):
                    source = (ROOT/row['source_config']).parent
                    if stage != '0-evaluation':
                        continue
                else:
                    source = PAPER/'exp'/model/row['dataset_split']/stage
            else:
                source = (ROOT/row['config']).parent.with_name(stage)
            if source.exists():
                if official and model in ('xgboost','lightgbm','catboost') and row['dataset_split']=='house':
                    target=parent/stage;target.mkdir()
                    for seed in range(15):
                        report=json.loads((source/str(seed)/'report.json').read_text())
                        for metrics in report['metrics'].values():
                            for key in ('rmse','mae'):
                                if key in metrics:metrics[key]/=10000
                            if 'score' in metrics:metrics['score']/=10000
                        output=target/str(seed);output.mkdir()
                        (output/'report.json').write_text(json.dumps(report))
                        (output/'DONE').write_text('')
                else:
                    (parent/stage).symlink_to(source, target_is_directory=True)
    return roots


def shared_compare(rows, destination, scope, ensemble=False, official=False):
    roots = projection(rows, destination, official)
    stage = '@0-ensemble-5' if ensemble else ''
    specs = [f'{model}={roots[model]}{stage}' for model in MODELS if model in roots]
    specs += [f'{model}={roots[model]}' for model in ('xgboost','lightgbm','catboost') if model in roots]
    fallback = [f'tabm-mini-piecewiselinear={roots["tabm-mini"]}{stage}'] if 'tabm-mini' in roots else []
    return cm.compare(specs, 'mlp', scope, 15, fallback, False)


def figures(directory, summary, overall, comparison):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = [cm.MODEL_STYLE.get(r['model'], (r['model'],))[0] for r in overall]
    colors = [cm.MODEL_STYLE.get(r['model'], ('','#777777'))[1] for r in overall]
    fig, axes = plt.subplots(1,2, figsize=(10,4))
    axes[0].barh(labels, [r['rank_mean'] for r in overall], color=colors)
    axes[0].set_xlabel('Average rank (same models and datasets)')
    axes[1].barh(labels, [r['improvement_mean_pct'] for r in overall], color=colors)
    axes[1].set_xlabel('Relative gain over MLP (%)')
    fig.tight_layout()
    outputs = []
    for suffix in ('png','pdf'):
        path = directory/f'figures/rank_and_gain.{suffix}'
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=180)
        outputs.append(path)
    plt.close(fig)
    if comparison:
        fig, ax = plt.subplots(figsize=(6,5))
        for model in sorted({r['model'] for r in comparison}):
            selected = [r for r in comparison if r['model']==model]
            # Standardized differences avoid pooling incompatible RMSE/accuracy units.
            ax.scatter(range(len(selected)), [r['difference_in_official_sd'] for r in selected],
                       label=cm.MODEL_STYLE.get(model,(model,))[0], s=18)
        ax.axhline(1, color='#999999',linestyle='--')
        ax.axhline(-1,color='#999999',linestyle='--')
        ax.set_xlabel('Dataset index (alphabetical)')
        ax.set_ylabel('(Our mean - official mean) / official SD')
        ax.legend(fontsize=8)
        fig.tight_layout()
        for suffix in ('png','pdf'):
            path = directory/f'figures/vs_official.{suffix}'
            fig.savefig(path,dpi=180);outputs.append(path)
        plt.close(fig)
    return outputs


def run_stage(id, rows, scope, ensemble=False):
    directory = RESULTS/id
    files, missing = [], []
    for row in rows:
        evidence, issues = audit_group(row)
        files.extend(evidence)
        if issues:
            missing.append({'model':row['model'],'dataset_split':row['dataset_split'],'issues':issues})
    if missing:
        return {'stage':id,'state':'waiting','configs':len(rows),'unfinished_configs':missing}
    digest = hashlib.sha256()
    for path in sorted(set(files)):
        digest.update(str(path.relative_to(ROOT)).encode());digest.update(path.read_bytes())
    fingerprint = digest.hexdigest()
    metadata = directory/'metadata.json'
    if metadata.exists() and json.loads(metadata.read_text()).get('evidence_sha256') == fingerprint:
        return {'stage':id,'state':'completed','configs':len(rows),'reused':True}
    with tempfile.TemporaryDirectory(dir=PAPER/'local',prefix='a-analysis-') as temporary:
        base = Path(temporary)
        runs, summary, overall = shared_compare(rows, base/'ours', scope, ensemble)
        cm.write_csv(directory/'runs.csv',[dataclasses.asdict(r) for r in runs])
        cm.write_csv(directory/'summary.csv',summary);cm.write_csv(directory/'overall.csv',overall)
        comparison, ranks, official_errors = [], [], []
        try:
            _, official_summary, official_overall = shared_compare(rows,base/'official',scope,ensemble,True)
            lookup = {(r['model'],r['dataset']):r for r in official_summary}
            for actual in summary:
                ref=lookup[(actual['model'],actual['dataset'])]
                difference=actual['test_mean']-ref['test_mean']
                sd=ref['test_std']
                comparison.append({'model':actual['model'],'dataset':actual['dataset'], 'metric':actual['metric'],
                    'our_mean':actual['test_mean'],'our_std':actual['test_std'],
                    'official_mean':ref['test_mean'],'official_std':sd,
                    'difference':difference,'difference_in_official_sd':difference/max(sd,1e-12),
                    'over_one_official_sd':abs(difference)>sd,'scope':scope})
            ref_ranks={r['model']:r for r in official_overall}
            ranks=[{'model':r['model'],'n_models':len(overall),'n_datasets':r['n_datasets'],
                    'our_rank':r['rank_mean'],'official_recomputed_rank':ref_ranks[r['model']]['rank_mean']}
                   for r in overall]
            cm.write_csv(directory/'vs_official.csv',comparison)
            cm.write_csv(directory/'ranks_vs_paper.csv',ranks)
        except (Exception,SystemExit) as error:
            official_errors.append(str(error))
        generated=figures(directory,summary,overall,comparison)
    result={'stage':id,'status':'completed','n_datasets':overall[0]['n_datasets'],
            'n_models':len(overall),'seeds':list(range(15)), 'n_configs':len(rows),
            'evidence_sha256':fingerprint, 'n_runs':len(runs),'ensemble':ensemble,
            'official_comparison_errors':official_errors,
            'statistics_tool':'paper/tools/course_metrics.py',
            'note':'Parallel training time is not a hardware efficiency benchmark.'}
    atomic(metadata,json.dumps(result,indent=2)+'\n')
    atomic(directory/'README.md',f'# A {id}\n\n范围：{scope}；{result["n_datasets"]}个数据集、'
           f'{result["n_models"]}个模型；训练种子0–14。统计由公共course_metrics.py计算。\n\n'
           '源证据和覆盖范围见metadata.json；排名只与同模型、同数据集的官方重算结果比较。'
           '并行训练时间不作为效率实验结果。\n')
    atomic(directory/'DONE','')
    artifacts=[p for p in directory.rglob('*') if p.is_file()]
    declaration={'id':id,'title':f'{id} 对比汇总完成：{result["n_datasets"]}个数据集、{len(overall)}个模型',
                 'status':'completed','groups':rows,
                 'files':[p.relative_to(ROOT).as_posix() for p in artifacts if p.name!='DONE']}
    atomic(RESULTS/f'milestones/declarations/{id}.json',json.dumps(declaration,indent=2)+'\n')
    with (RESULTS/'LOG.md').open('a') as stream:
        stream.write(f'\n## {time.strftime("%Y-%m-%d %H:%M:%S")} {id} 分析完成\n\n'
                     f'- {result["n_datasets"]}个数据集、{len(overall)}个模型；15个训练种子。\n'
                     f'- 命令：`python results/A/scripts/analyze_stages_a.py --once`。\n'
                     f'- 统计工具：paper/tools/course_metrics.py；证据摘要：{fingerprint}。\n'
                     f'- 输出：results/A/{id}；官方比较问题：{official_errors}。\n')
    return {'stage':id,'state':'completed','configs':len(rows),'reused':False}


def check_stages():
    core=list(csv.DictReader((RESULTS/'experiment_manifest.csv').open()))
    stages=[('common9-baselines',[r for r in core if r['model'] in MODELS[:2]
               and r['dataset_split'].split('/')[-1] in PRIORITY],'common9',False),
            ('common9',[r for r in core if r['model'] in MODELS
               and r['dataset_split'].split('/')[-1] in PRIORITY],'common9',False),
            ('common9-ensemble5',[r for r in core if r['model'] in MODELS
               and r['dataset_split'].split('/')[-1] in PRIORITY],'common9',True),
            ('main43',core,'main43',False), ('main43-ensemble5',core,'main43',True)]
    gbdt=RESULTS/'gbdt_manifest.csv'
    if gbdt.exists():
        rows=list(csv.DictReader(gbdt.open()))
        selected=[r for r in rows if r['dataset_split'].split('/')[-1] in PRIORITY]
        if len(selected)==27:
            stages.append(('common9-with-gbdt',[r for r in core if r['dataset_split'].split('/')[-1] in PRIORITY]+selected,'common9',False))
        if len(rows)==249:
            stages.append(('main43-with-gbdt',core+rows,'main43',False))
    states=[]
    for id,rows,scope,ensemble in stages:
        try:
            states.append(run_stage(id,rows,scope,ensemble))
        except (Exception,SystemExit) as error:
            states.append({'stage':id,'state':'failed','error':str(error)})
    atomic(RESULTS/'logs/analysis_status.json',json.dumps({'checked_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'stages':states},indent=2)+'\n')
    return states


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once',action='store_true')
    args=parser.parse_args()
    import datetime as dt
    import fcntl
    from prepare_a import require_branch_a
    require_branch_a()
    with (RESULTS/'logs/analysis.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            states=check_stages()
            print(json.dumps([{k:v for k,v in state.items() if k!='unfinished_configs'} |
                              {'unfinished_configs':len(state.get('unfinished_configs',[]))}
                              for state in states]),flush=True)
            zone=dt.timezone(dt.timedelta(hours=8))
            if args.once or dt.datetime.now(zone)>=training_cutoff() or (RESULTS/'logs/MONITOR_STOP').exists():
                return
            time.sleep(60)


if __name__ == '__main__':
    main()
