"""两步训练：第一步用 1000 条标签训好 TabM（已有的 start 模型）；第二步载入参数，在没标签样本上优化 D。
在 repo_e/paper/ 下运行：python two_stage.py smoke | run <输出目录>

D          第二步只优化没标签样本的 D，学习率不变；优化器状态先在固定参数下用有标签样本的 L_ind 累积 300 步
D-new      同上，但用新的优化器状态
D-lr0.01   同 D-new，学习率为官方的 0.01 倍
L+4D       第二步仍保留有标签样本的 L_ind，再加 4 倍的没标签样本的 D
L          第二步只用有标签样本继续训练（对照）
"""
import gc
import importlib.util
import json
import multiprocessing as mp
import pathlib
import sys
import textwrap
import time
from concurrent.futures import ProcessPoolExecutor

sys.path[:0] = ['bin', '.']
import numpy as np
import torch

spec = importlib.util.spec_from_file_location('tabm_model', 'bin/model.py')
M = importlib.util.module_from_spec(spec)
sys.modules['tabm_model'] = M
spec.loader.exec_module(M)
src = open('bin/model.py').read()
BUILD = textwrap.dedent(src[src.index('    # >>> Data\n') : src.index('    # >>> Training\n')])
START = pathlib.Path('exp/course/E/label/start')
DS = {'california': 'california', 'house': 'house', 'diamond': 'diamond',
      'superconduct': 'why/regression-num-medium-0-superconduct'}
# L_ind 权重、D 权重、学习率倍数、是否先累积优化器状态
# 不直接载入第一步保存的状态：官方代码把偏置放在无序集合里，保存的顺序每次不同，对不上
VARIANTS = {'D': (0, 1, 1, True), 'D-new': (0, 1, 1, False), 'D-lr0.01': (0, 1, 0.01, False),
            'L+4D': (1, 4, 1, True), 'L': (1, 0, 1, True)}
EVAL = [0, 1, 3, 10, 30, 100, 200, 300, 500, 700, 1000]


GPU = 0


def init(gpus):
    global GPU
    GPU = gpus.get()  # 每个进程固定用一张卡


def job(args):
    steps, folder, key = args[3], args[4], '{}-{}-{}.json'.format(*args[:3])
    if folder and (folder / key).exists():
        return json.loads((folder / key).read_text())
    out = train(*args[:4])
    gc.collect()
    torch.cuda.empty_cache()
    if folder:
        (folder / key).write_text(json.dumps(out))
    return out


def train(d, s, v, steps):
    t0 = time.time()
    path = START / DS[d] / '0-evaluation' / str(s)
    config = json.loads((path / 'report.json').read_text())['config']
    device = torch.device(f'cuda:{GPU}')
    torch.manual_seed(1000 + s)
    g = dict(vars(M))
    g.update(config=config, device=device, report={},
             logger=type('L', (), {'info': staticmethod(lambda *x: None), 'warning': staticmethod(lambda *x: None)}))
    exec(BUILD, g)
    model, ds, stats, Y = g['model'], g['dataset'], g['regression_label_stats'], g['Y_train']
    model.load_state_dict(torch.load(path / 'checkpoint.pt', map_location=device, weights_only=False)['model'])
    w_ind, w_d, lr, warm = VARIANTS[v]
    optimizer = M.lib.deep.make_optimizer(**config['optimizer'], params=M.lib.deep.make_parameter_groups(model))

    def apply(part, idx):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            y = model(*(ds.data[x][part][idx] if x in ds.data else None for x in ('x_num', 'x_cat')))
        return y.squeeze(-1).float()

    rng = torch.Generator(device).manual_seed(s)
    sub = torch.randperm(ds.size('pool'), generator=rng, device=device)[:4096]

    @torch.inference_mode()
    def heads(part, idx):
        model.eval()
        y = torch.cat([apply(part, i) for i in idx.split(4096)]).double().cpu().numpy()
        return y * float(stats.std) + float(stats.mean)

    label = {k: np.asarray(ds.task.labels[k], 'float64') for k in ('val', 'test')}
    rmse = lambda p, y: float(np.sqrt(((p - y) ** 2).mean()))
    rows, first = [], None
    def record(step):
        nonlocal first
        t, va, u = (heads(*x) for x in (('test', torch.arange(ds.size('test'), device=device)),
                                        ('val', torch.arange(ds.size('val'), device=device)), ('pool', sub)))
        first = t.mean(1) if first is None else first
        sd = label['test'].std()
        rows.append({'step': step, 'test': rmse(t.mean(1), label['test']), 'val': rmse(va.mean(1), label['val']),
                     'single': float(np.mean([rmse(t[:, i], label['test']) for i in range(t.shape[1])])),
                     'd_test': float(t.var(1).mean() / sd**2), 'd_pool': float(u.var(1).mean() / sd**2),
                     'moved': rmse(t.mean(1), first) / sd, 'spread': float(t.mean(1).std() / first.std())})

    def update(w_ind, w_d):
        model.train()
        optimizer.zero_grad()
        loss = 0.0
        if w_ind:
            i = torch.randint(ds.size('train'), (128,), generator=rng, device=device)
            y = apply('train', i)
            loss = loss + w_ind * torch.nn.functional.mse_loss(y, Y[i][:, None].expand_as(y))
        if w_d:
            i = torch.randint(ds.size('pool'), (256,), generator=rng, device=device)
            loss = loss + w_d * apply('pool', i).var(1, correction=0).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clipping_norm'])
        optimizer.step()

    def set_lr(x):
        for group in optimizer.param_groups:
            group['lr'] = x

    if warm:
        set_lr(0.0)  # 学习率为 0，参数不变，只累积状态
        for _ in range(300):
            update(1, 0)
    record(0)
    saved = np.load(path / 'head_predictions.npz')['test'].astype('float64').mean(1)
    gap = abs(rows[0]['test'] / rmse(saved, label['test']) - 1)
    assert gap < 1e-3, (d, s, v, gap)
    set_lr(config['optimizer']['lr'] * lr)
    for step in range(1, steps + 1):
        update(w_ind, w_d)
        if step in EVAL:
            record(step)
    return {'dataset': d, 'seed': s, 'variant': v, 'gap': gap, 'constant': rmse(float(Y.double().mean()) * float(stats.std) + float(stats.mean), label['test']), 'seconds': time.time() - t0, 'rows': rows}


if __name__ == '__main__':
    smoke = sys.argv[1] == 'smoke'
    jobs = [(d, s, v) for v in VARIANTS for d in DS for s in range(5, 10)]
    if smoke:
        jobs = [('california', 5, v) for v in VARIANTS] + [('diamond', 6, 'L+4D')]  # 只看能否跑通
    folder = None if smoke else pathlib.Path(sys.argv[2])
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
    jobs = [(*x, 30 if smoke else 1000, folder) for x in jobs]
    t = time.time()
    context = mp.get_context('fork')
    workers = 6 if smoke else 12
    gpus = context.Queue()
    for i in range(workers):
        gpus.put(i % 2)
    with ProcessPoolExecutor(workers, mp_context=context, initializer=init, initargs=(gpus,)) as ex:
        out = list(ex.map(job, jobs))
    if smoke:
        for x in out:
            print({k: x[k] for k in ('dataset', 'seed', 'variant', 'gap', 'seconds')})
            for r in x['rows']:
                print('  ', {k: round(float(z), 4) for k, z in r.items()})
    else:
        (folder / 'two_stage.json').write_text(json.dumps(out))
        print('完成', len(out), '次，用时 %.0f 秒' % (time.time() - t))
