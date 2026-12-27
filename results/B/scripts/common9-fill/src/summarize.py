"""汇总结果，并生成与小组仓库相同的目录结构，打成一个下载包。只读训练输出。"""
import csv
import json
import re
import shutil
import tarfile
from pathlib import Path
from common import HERE, read, write

COURSE = 'paper/exp/course/B'
VARIANTS = dict(best='0-best-head-evaluation', greedy='0-greedy-heads-evaluation')


def folder(group):
    k, ds = group['k'], group['dataset']
    return {'sweep': f"k-sweep/n={group['n']},d={group['d']}/k={k}/{ds}",
            'tabm-official': f'tabm-official-k/k={k}/{ds}',
            'packed': f'tabm-packed-k/k={k}/{ds}',
            'mlp': f'mlp-96seeds/{ds}',
            'packed-same': f'tabm-packed-n=3,d=512/k={k}/{ds}',
            'mlp-same': f'mlp-n=3,d=512/{ds}'}[group['family']]


def seconds(text):
    d, h, m, s = re.match(r'(?:(\d+) days?, )?(\d+):(\d+):([\d.]+)$', text).groups()
    return int(d or 0)*86400 + int(h)*3600 + int(m)*60 + float(s)


def export(db, plan, destination=None):
    out = Path(destination or HERE/'results')
    info = {k: v['info'] for k, v in read(HERE/'assets/datasets.json').items()}
    metric = {k: v.get('score', 'rmse' if v['task_type'] == 'regression' else 'accuracy') for k, v in info.items()}
    tree = out/'repo'
    if tree.exists():
        shutil.rmtree(tree)
    course = tree/COURSE

    def save(path, report, toml=None):
        path.mkdir(parents=True)
        (path/'report.json').write_text(json.dumps(report, indent=4, ensure_ascii=False)+'\n')
        (path/'DONE').touch()
        if toml:
            shutil.copyfile(toml, path.with_name(path.name+'.toml'))

    def table(name, rows):
        if rows:
            with (out/name).open('w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, rows[0].keys(), lineterminator='\n')
                w.writeheader()
                w.writerows(rows)

    runs, variants, ensembles, timing, selections = [], [], [], [], []
    for g in plan['groups']:
        ds, m = g['dataset'], metric[g['dataset']]
        key = dict(family=g['family'], dataset=ds, n=g['n'], d=g['d'], k=g['k'])
        base = course/folder(g)
        chosen = read(HERE/'results/selections'/(g['id']+'.json'))
        if chosen:
            scores = {}
            for t in db.execute("SELECT * FROM tasks WHERE gid=? AND role='tune' ORDER BY tid", (g['id'],)):
                scores[f"val_score_lr={t['lr']:g}"] = (read(Path(t['output'])/'report.json')['metrics']['val']['score']
                                                       if t['status'] == 'done' else t['status'])
            selections.append(dict(key, lr=chosen['lr'], **scores))
        reports = {}
        for t in db.execute("SELECT * FROM tasks WHERE gid=? AND kind IN ('train','timing') AND status='done' ORDER BY kind,role,seed,tid", (g['id'],)):
            path = Path(t['output'])
            r, p = read(path/'report.json'), read(path/'profile.json')
            toml = HERE/'configs/realized'/(t['tid']+'.toml')
            val, test, lr = r['metrics']['val'], r['metrics'].get('test', {}), r['config']['optimizer']['lr']
            if t['kind'] == 'timing':
                save(course/'timing'/folder(g)/'0-evaluation'/str(t['seed']), r, toml)
                timing.append(dict(key, seed=t['seed'], lr=lr, gpu=t['gpu'], n_parameters=r['n_parameters'], time_s=seconds(r['time']),
                                   epochs=p['epochs'], steps=p['steps'], train_s_per_epoch=p['summed_epoch_train_seconds']/p['epochs'],
                                   peak_allocated_mib=p['training_peak_allocated_bytes']/2**20,
                                   peak_reserved_mib=p['training_peak_reserved_bytes']/2**20, exclusive=1))
                continue
            save(base/('0-tuning' if t['role'] == 'tune' else '0-evaluation')/(f'lr={lr:g}' if t['role'] == 'tune' else str(t['seed'])), r, toml)
            runs.append(dict(key, role=t['role'], seed=t['seed'], lr=lr, metric=m, val=val[m], test=test.get(m),
                             test_r2=test.get('r2'), n_parameters=r['n_parameters'], epochs=p['epochs'], best_step=r['best_step']))
            if t['role'] == 'formal':
                reports[t['seed']] = r
        for t in db.execute("SELECT * FROM tasks WHERE gid=? AND kind='heads' AND status='done' ORDER BY seed", (g['id'],)):
            result = read(t['output'])['results']
            for name, x in result.items():
                variants.append(dict(key, seed=t['seed'], variant=name, n_members=x['n_members'], metric=m, val=x['val'][m],
                                     test=x['test'][m], test_r2=x['test'].get('r2')))
                if name in VARIANTS:
                    save(base/VARIANTS[name]/str(t['seed']), reports[t['seed']] | dict(heads=x['members'], metrics=dict(val=x['val'], test=x['test'])))
        for t in db.execute("SELECT * FROM tasks WHERE gid=? AND kind='ensemble' AND status='done'", (g['id'],)):
            first = reports[g['seeds'][0]]
            for x in read(t['output'])['ensembles']:
                ensembles.append(dict(family=g['family'], dataset=ds, k=x['k'], group=x['group'], n_groups=96//x['k'], metric=m, val=x['val'][m],
                                      test=x['test'][m], test_r2=x['test'].get('r2')))
                name = 'mlp-ensemble' if g['family'] == 'mlp' else 'mlp-ensemble-n=3,d=512'
                save(course/name/f"k={x['k']}"/ds/'0-evaluation'/str(x['group']),
                     dict(config=dict(data=first['config']['data'], seeds=x['seeds'], k=x['k']),
                          n_parameters=first['n_parameters']*x['k'], metrics=dict(val=x['val'], test=x['test'])))
    for name, rows in [('training_runs.csv', runs), ('heads.csv', variants), ('mlp_ensembles.csv', ensembles),
                       ('timing.csv', timing), ('lr_selection.csv', selections)]:
        table(name, rows)
    bad = [dict(t) for t in db.execute("SELECT tid,kind,status,lr,error FROM tasks WHERE status NOT IN ('done')")]
    write(out/'completion.json', dict(complete=not any(t['status'] != 'invalid' for t in bad), counts=plan['counts'],
          not_done=len(bad), problems=[t for t in bad if t['status'] in ('failed', 'blocked', 'invalid')]))
    bundle = out/f'{HERE.name}-results.tar.gz'
    with tarfile.open(bundle, 'w:gz') as tar:
        for p in sorted(out.iterdir()):
            if p.name in ('repo', 'selections', 'heads', 'ensemble') or p.suffix in ('.csv', '.json'):
                tar.add(p, arcname=f'{HERE.name}-results/{p.name}', filter=lambda x: None if x.name.endswith('.npz') else x)
    if read(out/'completion.json')['complete']:
        (out/'ALL_DONE').touch()


if __name__ == '__main__':
    from common import connect
    export(connect(), read(HERE/'plan.json'))
    print('已导出：', HERE/f'results/{HERE.name}-results.tar.gz')
