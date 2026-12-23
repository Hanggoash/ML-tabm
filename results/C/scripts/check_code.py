"""检查 C 新增的模型开关是否符合定义。不需要数据集和 GPU，几秒钟跑完。

在 paper/ 下运行：python ../results/C/scripts/check_code.py
"""

import sys
from pathlib import Path

assert Path('pixi.toml').exists(), '请在 paper/ 目录下运行'
sys.path.append(str(Path.cwd()))

import numpy as np
import torch

import lib
import lib.data
import lib.deep
from bin.course_c_dynamics import compute_dead_neurons, individual_and_collective_loss
from bin.model import Model, _init_first_adapter
from lib.diversity import compute_diversity

K, N_NUM, CATS = 32, 5, [3, 4]


def make(seed: int = 0, n_blocks: int = 3, dropout: float = 0.0, **kwargs) -> Model:
    torch.manual_seed(seed)
    return Model(
        n_num_features=N_NUM,
        cat_cardinalities=CATS,
        n_classes=3,
        backbone={'type': 'MLP', 'n_blocks': n_blocks, 'd_block': 64, 'dropout': dropout},
        bins=None,
        **({'arch_type': 'tabm', 'k': K} | kwargs),
    )


def is_signs(x: torch.Tensor) -> bool:
    return bool((x.abs() == 1).all() and (x == 1).any() and (x == -1).any())


def is_ones(x: torch.Tensor) -> bool:
    return bool((x == 1).all())


def linears(model: Model) -> list:
    return [block[0] for block in model.backbone.blocks]


def check_ablation() -> None:
    tabm, naive, bad, mini = (
        make(arch_type=x) for x in ('tabm', 'tabm-naive', 'tabm-bad', 'tabm-mini')
    )
    # TabM：只有第一个 R 随机
    assert is_signs(linears(tabm)[0].r)
    assert all(is_ones(x.r) for x in linears(tabm)[1:])
    assert all(is_ones(x.s) for x in linears(tabm))
    # naive：3N 个适配器，所有 R、S 都是随机 ±1
    assert all(is_signs(x.r) and is_signs(x.s) for x in linears(naive))
    # bad：只去掉第一个 R，其余 3N - 1 个与 naive 完全相同
    assert linears(bad)[0].r is None and 'backbone.blocks.0.0.r' not in bad.state_dict()
    a, b = naive.state_dict(), bad.state_dict()
    assert a.keys() - b.keys() == {'backbone.blocks.0.0.r'} and not b.keys() - a.keys()
    adapters = [x for x in b if x.startswith('backbone') and x[-2:] in ('.r', '.s')]
    assert len(adapters) == 5 and all(torch.equal(a[x], b[x]) for x in adapters)
    # mini：只有第一个 R
    assert is_signs(mini.minimal_ensemble_adapter.weight)
    assert all(isinstance(x, torch.nn.Linear) for x in linears(mini))
    # 只有一层时也能构建（ecom-offers）
    x_num, x_cat = torch.randn(K * 4, N_NUM), torch.zeros(K * 4, 2, dtype=torch.long)
    for arch_type in ('tabm-naive', 'tabm-bad'):
        for shared in (False, True):
            model = make(arch_type=arch_type, n_blocks=1, share_training_batches=shared)
            assert model(x_num, x_cat).shape == (K * 4 if shared else 4, K, 3)


def check_init() -> None:
    n = 4000
    for distribution in ('random-signs', 'normal', 'uniform'):
        w = torch.empty(n, 3)
        torch.manual_seed(0)
        _init_first_adapter(w, distribution, [1, 2])
        # 均值 0，方差 1；同一个特征的各列取值相同
        assert abs(w.mean()) < 0.05 and abs(w.std() - 1) < 0.03, distribution
        assert torch.equal(w[:, 1], w[:, 2]) and not torch.equal(w[:, 0], w[:, 1])
        for sigma in (0.0, 0.1, 1.0):
            v = torch.empty(n, 3)
            torch.manual_seed(0)
            _init_first_adapter(v, distribution, [1, 2], sigma)
            assert torch.allclose(v, 1 + sigma * w)  # 与不带 sigma 时使用同一组随机数
    # 开关能传到模型
    assert is_ones(linears(make(first_adapter_sigma=0.0))[0].r)
    r = linears(make(first_adapter_sigma=1.0))[0].r
    assert set(r.unique().tolist()) == {0.0, 2.0}
    assert is_ones(make(arch_type='tabm-mini', first_adapter_sigma=0.0)
                   .minimal_ensemble_adapter.weight)  # fmt: skip
    # sigma 只改变第一个 R，其余参数与默认模型完全相同
    a, b = make().state_dict(), make(first_adapter_sigma=0.1).state_dict()
    assert [x for x in a if not torch.equal(a[x], b[x])] == ['backbone.blocks.0.0.r']
    # share_output_init 只改变输出头，且取值等于默认模型的第一个头
    b = make(share_output_init=True).state_dict()
    assert {x for x in a if not torch.equal(a[x], b[x])} == {'output.weight', 'output.bias'}
    assert all((b[x] == a[x][:1]).all() for x in ('output.weight', 'output.bias'))


def train_briefly(dropout: float, **kwargs) -> float:
    """训练 50 步，返回子模型预测之间的最大差异。"""
    model = make(dropout=dropout, **kwargs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    shared = model.share_training_batches
    n = 64
    for _ in range(50):
        m = n if shared else n * K
        x_num, x_cat = torch.randn(m, N_NUM), torch.randint(0, 3, (m, 2))
        y = (x_num[:, 0] > 0).long() + (x_num[:, 1] > 0).long()
        y = y.repeat_interleave(K) if shared else y
        loss = torch.nn.functional.cross_entropy(model(x_num, x_cat).flatten(0, 1), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.inference_mode():
        p = model(torch.randn(256, N_NUM), torch.randint(0, 3, (256, 2)))
    return (p - p[:, :1]).abs().max().item()


def check_diversity_sources() -> None:
    off = {
        'first_adapter_sigma': 0.0,
        'share_training_batches': True,
        'share_output_init': True,
    }
    # 四个来源全部去掉时，子模型始终相同（只有浮点误差）
    baseline = train_briefly(0.0, **off)
    assert baseline < 1e-3, baseline
    # 单独恢复任何一个来源，子模型就会不同
    for name, value in [
        ('first_adapter_sigma', None),
        ('share_training_batches', False),
        ('share_output_init', False),
    ]:
        assert train_briefly(0.0, **(off | {name: value})) > 100 * max(baseline, 1e-5), name
    assert train_briefly(0.2, **off) > 100 * max(baseline, 1e-5), 'dropout'


def check_metrics() -> None:
    rng = np.random.default_rng(0)
    n, k = 500, 8
    # 多分类：与 ⑧ 中直接从 logits 计算的结果一致
    logits, y = rng.normal(size=(n, k, 4)), rng.integers(0, 4, n)
    p = np.exp(logits) / np.exp(logits).sum(-1, keepdims=True)
    labels = {'train': y, 'test': y}
    task = lib.data.Task(labels, lib.TaskType.MULTICLASS, lib.Score.ACCURACY)
    d = compute_diversity({'test': p}, task)['test']
    individual, collective = individual_and_collective_loss(
        torch.from_numpy(logits), torch.from_numpy(y), False
    )
    assert np.isclose(d['loss_individual'], individual.mean().item())
    assert np.isclose(d['loss_collective'], collective.mean().item())
    votes = p.argmax(-1)
    pairs = [(votes[:, i] != votes[:, j]).mean() for i in range(k) for j in range(i)]
    assert np.isclose(d['disagreement'], np.mean(pairs))
    # 二分类与等价的两类多分类一致
    y2 = y % 2
    p2 = p[..., 0]
    a = compute_diversity(
        {'test': p2},
        lib.data.Task({'train': y2, 'test': y2}, lib.TaskType.BINCLASS, lib.Score.ACCURACY),
    )['test']
    b = compute_diversity(
        {'test': np.stack([1 - p2, p2], -1)},
        lib.data.Task({'train': y2, 'test': y2}, lib.TaskType.MULTICLASS, lib.Score.ACCURACY),
    )['test']
    assert all(np.isclose(a[x], b[x]) for x in a)
    # 回归：多样性恰好等于子模型预测的方差
    y = rng.normal(size=n).astype('float32') * 3
    p = y[:, None] + rng.normal(size=(n, k))
    task = lib.data.Task({'train': y, 'test': y}, lib.TaskType.REGRESSION, lib.Score.RMSE)
    d = compute_diversity({'test': p}, task)['test']
    assert np.isclose(d['diversity'], (p.var(1).mean() / y.std() ** 2))
    # 所有子模型相同时为 0
    same = compute_diversity({'test': np.repeat(p[:, :1], k, 1)}, task)['test']
    assert abs(same['diversity']) < 1e-12 and same['pred_std'] < 1e-12


def check_dead_neurons() -> None:
    model = make(arch_type='tabm-mini', k=2)
    with torch.no_grad():
        for linear in linears(model):
            linear.weight.zero_()
            linear.bias.fill_(1.0)  # 输出恒为 1，全部激活
        linears(model)[1].bias[:16] = -1.0  # 第 2 层的 16 个神经元从不激活
    x_num, x_cat = torch.randn(300, N_NUM), torch.zeros(300, 2, dtype=torch.long)
    result = compute_dead_neurons(model, x_num, x_cat)
    assert result['dead_ratio_per_layer'] == [0.0, 16 / 64, 0.0]
    assert np.isclose(result['dead_ratio'], 16 / 192)
    assert np.isclose(result['dead_ratio_single_submodel'], 16 / 192)
    # 只有一个子模型激活过的神经元：不算死，但计入单个子模型的指标
    with torch.no_grad():
        layer = linears(model)[0]
        layer.weight[0, 0] = 1.0
        layer.bias[0] = 0.0
        model.minimal_ensemble_adapter.weight[:, 0] = torch.tensor([1.0, -1.0])
    result = compute_dead_neurons(model, x_num.abs(), x_cat)
    assert result['dead_ratio_per_layer'][0] == 0.0
    assert np.isclose(result['dead_ratio_single_submodel'], (16 + 0.5) / 192)


if __name__ == '__main__':
    lib.configure_libraries()
    for check in (
        check_ablation, check_init, check_diversity_sources, check_metrics,
        check_dead_neurons,
    ):  # fmt: skip
        check()
        print(f'通过：{check.__name__}')
