"""补齐对比：同一网络（3 层×512）的 TabM_packed 与 MLP、官方配置 MLP 补种子、独占计时补种子。"""
import hashlib
import json
from copy import deepcopy
from common import HERE, read, write

DATASETS = ['churn', 'california', 'house', 'adult', 'diamond', 'otto', 'higgs-small',
            'sberbank-housing', 'ecom-offers']
KS = [1, 2, 4, 8, 16, 32, 64, 128]
CONTROL_KS = [4, 8, 16, 32]
LRS = [0.0001, 0.0003, 0.001, 0.003]
# 同一网络的两种方法从 TabM 的官方配置出发，只换集成方式，其余与 common9-v1 的 k 扫描相同。
BASE = {'sweep': 'tabm', 'tabm-official': 'tabm', 'packed': 'tabm-packed', 'mlp': 'mlp',
        'packed-same': 'tabm', 'mlp-same': 'tabm'}
SAME = ('sweep', 'packed-same', 'mlp-same')


def configuration(group, seed, lr):
    config = deepcopy(read(HERE/'assets/official.json')[BASE[group['family']]][group['dataset']])
    config['seed'] = seed
    config['optimizer']['lr'] = lr
    model = config['model']
    if group['family'] in SAME:
        model['backbone'].update(n_blocks=group['n'], d_block=group['d'], dropout=0.1)
    if group['family'] == 'packed-same':
        model['arch_type'] = 'tabm-packed'
    if group['family'] == 'mlp-same':
        config['model'] = dict(arch_type='plain', backbone=model['backbone'])
    elif group['family'] != 'mlp':
        model['k'] = group['k']
    # 只影响显存、日志和 B/G 的执行位置，不影响训练。
    config.update(eval_batch_size=1024, parameter_statistics=False, head_selection=False)
    return config


def build():
    official = read(HERE/'assets/official.json')
    selected = read(HERE/'assets/selected_lr.json')
    groups = []

    def add(ds, family, k, n, d, lr, seeds, timing_seeds, gid=None):
        groups.append(dict(id=gid or f'{ds}__{family}__k{k:03d}', family=family, dataset=ds, n=n, d=d, k=k, lr=lr,
                           seeds=list(seeds), timing_seeds=list(timing_seeds)))

    for ds in DATASETS:
        for k in CONTROL_KS:
            add(ds, 'packed-same', k, 3, 512, None, range(15), range(3))
        add(ds, 'mlp-same', 1, 3, 512, None, range(96), range(32))
        c = official['mlp'][ds]
        b = c['model']['backbone']
        # 种子 0–31 的训练、种子 0 的计时已在 common9-v1 完成。
        add(ds, 'mlp', 1, b['n_blocks'], b['d_block'], c['optimizer']['lr'], range(32, 96), range(1, 32))
        # 以下只补计时。
        for k in KS:
            gid = f'{ds}__n3d512__k{k:03d}'
            add(ds, 'sweep', k, 3, 512, selected[gid], [], [1, 2], gid)
        for family in ('tabm-official', 'packed'):
            c = official[BASE[family]][ds]
            b = c['model']['backbone']
            for k in CONTROL_KS:
                add(ds, family, k, b['n_blocks'], b['d_block'], c['optimizer']['lr'], [], [1, 2])
    counts = dict(groups=len(groups), tuning=sum(g['lr'] is None for g in groups)*len(LRS),
                  formal=sum(len(g['seeds']) for g in groups), ensemble=2*len(DATASETS),
                  timing=sum(len(g['timing_seeds']) for g in groups))
    counts['training'] = counts['tuning'] + counts['formal']
    return dict(version='common9-fill', datasets=DATASETS, learning_rates=LRS, tuning_seed=0, groups=groups,
                counts=counts, selection='validation only, seed 0; earliest LR on ties',
                timing='GPU-exclusive complete training, one process per GPU')


def task_ids(plan):
    """每个任务的编号，供建库、耗时估计和测试共用。"""
    for g in plan['groups']:
        if g['lr'] is None:
            for i, lr in enumerate(plan['learning_rates']):
                yield f"{g['id']}__tune{i}", g, 'train', 'tune', plan['tuning_seed'], lr
        for seed in g['seeds']:
            yield f"{g['id']}__seed{seed}", g, 'train', 'formal', seed, None
        if g['family'] in ('mlp', 'mlp-same'):
            yield f"ensemble__{g['id']}", g, 'ensemble', 'analysis', None, None
        for seed in g['timing_seeds']:
            yield f"timing__{g['id']}__seed{seed}", g, 'timing', 'timing', seed, None


def initialize(db, plan):
    db.executescript('''
      CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT);
      CREATE TABLE IF NOT EXISTS groups(gid TEXT PRIMARY KEY,config TEXT,lr REAL,selection TEXT);
      CREATE TABLE IF NOT EXISTS tasks(
        tid TEXT PRIMARY KEY,gid TEXT,kind TEXT,role TEXT,seed INTEGER,lr REAL,
        status TEXT DEFAULT 'pending',attempt INTEGER DEFAULT 0,failures INTEGER DEFAULT 0,gpu INTEGER,pid INTEGER,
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
    with db:
        for g in plan['groups']:
            source = None if g['lr'] is None else ('common9-v1 seed 0' if g['family'] == 'sweep' else 'official-config')
            db.execute('INSERT INTO groups VALUES (?,?,?,?)', (g['id'], json.dumps(g), g['lr'], source))
        for tid, g, kind, role, seed, lr in task_ids(plan):
            db.execute('INSERT INTO tasks(tid,gid,kind,role,seed,lr) VALUES (?,?,?,?,?,?)', (tid, g['id'], kind, role, seed, lr))
        db.execute('INSERT INTO meta VALUES (?,?)', ('plan', fingerprint))


if __name__ == '__main__':
    p = build()
    write(HERE/'plan.json', p)
    print(p['counts'])
