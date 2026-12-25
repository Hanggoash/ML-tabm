"""补种子：设置与 common9-v1 完全相同，学习率沿用种子 0 选出的，不重新选，也不重测时间。"""
import hashlib
import json
from copy import deepcopy
from common import HERE, read, write

DATASETS = ['churn', 'california', 'house', 'adult', 'diamond', 'otto', 'higgs-small',
            'sberbank-housing', 'ecom-offers']
BACKBONES = [(3, 64), (3, 128), (3, 256), (3, 512), (1, 512), (2, 512)]
KS = [1, 2, 4, 8, 16, 32, 64, 128]
CONTROL_KS = [4, 8, 16, 32]
SEEDS = list(range(5, 15))
VERSION = f'common9-seeds{SEEDS[0]}-{SEEDS[-1]}'
FAMILIES = {'sweep': 'tabm', 'tabm-official': 'tabm', 'packed': 'tabm-packed'}


def configuration(group, seed, lr):
    """官方配置原样取出；sweep 只改要研究的参数。"""
    config = deepcopy(read(HERE/'assets/official.json')[FAMILIES[group['family']]][group['dataset']])
    config['seed'] = seed
    config['optimizer']['lr'] = lr
    if group['family'] == 'sweep':
        config['model']['backbone'].update(n_blocks=group['n'], d_block=group['d'], dropout=0.1)
    config['model']['k'] = group['k']
    # 只影响显存、日志和 B/G 的执行位置，不影响训练。
    config.update(eval_batch_size=1024, parameter_statistics=False, head_selection=False)
    return config


def build():
    official = read(HERE/'assets/official.json')
    selected = read(HERE/'assets/selected_lr.json')
    groups = []
    for ds in DATASETS:
        for n, d in BACKBONES:
            for k in KS:
                gid = f'{ds}__n{n}d{d}__k{k:03d}'
                groups.append(dict(id=gid, family='sweep', dataset=ds, n=n, d=d, k=k, lr=selected[gid],
                                   seeds=SEEDS, timing=False))
        for family, ks in [('tabm-official', CONTROL_KS), ('packed', CONTROL_KS)]:
            c = official[FAMILIES[family]][ds]
            b = c['model']['backbone']
            for k in ks:
                groups.append(dict(id=f'{ds}__{family}__k{k:03d}', family=family, dataset=ds, n=b['n_blocks'],
                                   d=b['d_block'], k=k, lr=c['optimizer']['lr'],
                                   seeds=SEEDS, timing=False))
    sweep = [g for g in groups if g['family'] == 'sweep']
    counts = dict(groups=len(groups), tuning=0, formal=sum(len(g['seeds']) for g in groups),
                  heads=len(sweep)*len(SEEDS), ensemble=0, timing=0)
    counts['training'] = counts['tuning'] + counts['formal']
    return dict(version=VERSION, datasets=DATASETS, learning_rates=[], tuning_seed=None, formal_seeds=SEEDS,
                groups=groups, counts=counts,
                selection='learning rates fixed by common9-v1: validation only, seed 0')


def initialize(db, plan):
    db.executescript('''
      CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT);
      CREATE TABLE IF NOT EXISTS groups(gid TEXT PRIMARY KEY,config TEXT,lr REAL,selection TEXT);
      CREATE TABLE IF NOT EXISTS tasks(
        tid TEXT PRIMARY KEY,gid TEXT,kind TEXT,role TEXT,seed INTEGER,lr REAL,
        status TEXT DEFAULT 'pending',attempt INTEGER DEFAULT 0,gpu INTEGER,pid INTEGER,
        output TEXT,started REAL,finished REAL,error TEXT);
      CREATE INDEX IF NOT EXISTS task_status ON tasks(status,kind);
      CREATE INDEX IF NOT EXISTS task_group ON tasks(gid);
    ''')
    fingerprint = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    old = db.execute("SELECT value FROM meta WHERE key='plan'").fetchone()
    if old and old[0] != fingerprint:
        raise ValueError('Existing campaign has a different frozen design')
    if old:
        return
    add = 'INSERT INTO tasks(tid,gid,kind,role,seed,lr) VALUES (?,?,?,?,?,?)'
    with db:
        for g in plan['groups']:
            gid = g['id']
            db.execute('INSERT INTO groups VALUES (?,?,?,?)',
                       (gid, json.dumps(g), g['lr'], 'common9-v1 seed 0' if g['family'] == 'sweep' else 'official-config'))
            if g['family'] == 'sweep':
                for i, lr in enumerate(plan['learning_rates']):
                    db.execute(add, (f'{gid}__tune{i}', gid, 'train', 'tune', plan['tuning_seed'], lr))
            for seed in g['seeds']:
                db.execute(add, (f'{gid}__seed{seed}', gid, 'train', 'formal', seed, None))
                if g['family'] == 'sweep':
                    db.execute(add, (f'heads__{gid}__seed{seed}', gid, 'heads', 'analysis', seed, None))
            if g['family'] == 'mlp':
                db.execute(add, (f'ensemble__{gid}', gid, 'ensemble', 'analysis', None, None))
            if g['timing']:
                db.execute(add, (f'timing__{gid}', gid, 'timing', 'timing', 0, None))
        db.execute('INSERT INTO meta VALUES (?,?)', ('plan', fingerprint))


if __name__ == '__main__':
    p = build()
    write(HERE/'plan.json', p)
    print(p['counts'])
