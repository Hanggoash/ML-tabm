"""MLP×k：32 个独立 MLP 分成互不重叠的组，组内平均预测。只用 CPU。"""
from pathlib import Path
import numpy as np
from common import HERE, PROJECT, read, write
from heads import metrics

KS = [1, 2, 4, 8, 16, 32]


def run(sources, group, destination):
    seeds = sorted(sources)
    if seeds != group['seeds']:
        raise ValueError('MLP seeds are incomplete')
    info = read(HERE/'assets/datasets.json')[group['dataset']]['info']
    data = PROJECT/'vendor/tabm/paper/data'/group['dataset']
    labels, predictions = {}, {}
    for part in ['val', 'test']:
        y = np.load(data/f'Y_{part}.npy')
        labels[part] = y.astype('float32') if info['task_type'] == 'regression' else y
        predictions[part] = []
    for seed in seeds:
        with np.load(Path(sources[seed])/'predictions.npz') as z:
            for part in predictions:
                if len(z[part]) != len(labels[part]):
                    raise ValueError('Prediction size mismatch')
                predictions[part].append(z[part].astype(np.float64))
    rows = []
    for k in KS:
        for i in range(len(seeds)//k):
            chosen = seeds[i*k:(i+1)*k]
            rows.append(dict(k=k, group=i, seeds=chosen, **{
                part: metrics(labels[part], np.mean([predictions[part][seeds.index(s)] for s in chosen], axis=0), info)
                for part in predictions}))
    write(destination, dict(group=group, ensembles=rows, device='CPU', aggregation='mean probability / raw label'))
