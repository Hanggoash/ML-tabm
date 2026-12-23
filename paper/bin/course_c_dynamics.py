"""课程项目 C，实验 ⑧：训练曲线与死神经元（论文 5.1 节、5.4 节、图 5、附录 D.5）。

与 bin/model.py 使用相同的 Model、数据处理和损失函数，不同之处：
- 固定轮数，不早停；
- 每轮记录训练集、测试集上的损失（track_losses = true 时）：
    individual   k 个子模型各自损失的平均，即训练时优化的目标（图 5 的 k = 32[i]）；
    collective   先平均 k 个子模型的预测，再算损失（图 5 的 k = 32）；
- 训练结束后，在验证集最优的检查点上统计死神经元比例。

死神经元：在固定的 2048 个训练样本上从不激活（ReLU 输出恒为 0）的神经元。
TabM_mini 的主干由 k 个子模型共享，对任何一个子模型激活过就不算死。

正常情况下由 bin/course_c.py 调用；单独运行：
    python bin/course_c_dynamics.py exp/course/C/dynamics/.../0-evaluation/0.toml
"""

import math
import sys
from pathlib import Path

import delu
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from typing_extensions import NotRequired, TypedDict

if __name__ == '__main__':
    _cwd = Path.cwd()
    assert _cwd.joinpath(
        'pixi.toml'
    ).exists(), 'The script must be run from the `paper/` directory'
    sys.path.append(str(_cwd))
    del _cwd

import lib
import lib.data
import lib.deep
from bin.model import Model
from lib import KWArgs, PartKey

N_DEAD_NEURON_OBJECTS = 2048


class Config(TypedDict):
    seed: int
    data: KWArgs
    model: KWArgs  # arch_type 应为 tabm-mini，dropout 应为 0
    optimizer: KWArgs  # weight_decay 应为 0
    batch_size: int
    n_epochs: int
    track_losses: bool
    gradient_clipping_norm: NotRequired[float]
    amp: NotRequired[bool]


def individual_and_collective_loss(
    y_pred: Tensor, y_true: Tensor, is_regression: bool
) -> tuple[Tensor, Tensor]:
    """输入 y_pred：回归 (B, K)，分类 (B, K, C) 的 logits。返回逐样本的两种损失。"""
    if is_regression:
        individual = (y_pred - y_true[:, None]).square().mean(1)
        collective = (y_pred.mean(1) - y_true).square()
    else:
        k = y_pred.shape[1]
        # 对数空间中操作，避免 log(0)。
        idx = torch.arange(len(y_true), device=y_true.device)
        log_p = F.log_softmax(y_pred, -1)[idx, :, y_true]  # (B, K)
        individual = -log_p.mean(1)
        collective = -(log_p.logsumexp(1) - math.log(k))
    return individual, collective


@torch.inference_mode()
def compute_dead_neurons(model: Model, x_num, x_cat) -> dict:
    """在给定样本上统计从不激活的 ReLU 神经元。"""
    model.eval()
    active = []  # 每层一个 (K, d_block) 的布尔矩阵

    def hook(_module, _input, output: Tensor) -> None:
        assert output.ndim == 3  # (B, K, D)
        active.append((output > 0).any(0))

    handles = [
        m.register_forward_hook(hook)
        for m in model.backbone.modules()
        if isinstance(m, torch.nn.ReLU)
    ]
    try:
        model(x_num, x_cat)
    finally:
        for handle in handles:
            handle.remove()
    assert len(active) == len(model.backbone.blocks)
    return {
        # 论文的指标：对所有子模型都不激活
        'dead_ratio': torch.cat([~x.any(0) for x in active]).double().mean().item(),
        'dead_ratio_per_layer': [(~x.any(0)).double().mean().item() for x in active],
        # 补充指标：单看一个子模型时不激活的比例，对 k 个子模型取平均
        'dead_ratio_single_submodel': torch.cat([~x for x in active], 1)
        .double()
        .mean()
        .item(),
    }


def main(
    config: Config | str | Path,
    output: None | str | Path = None,
    *,
    force: bool = False,
) -> None | lib.JSONDict:
    config, output = lib.check(config, output, config_type=Config)
    model_config = config['model']
    assert model_config['arch_type'] == 'tabm-mini'
    assert model_config['backbone']['dropout'] == 0.0
    assert config['optimizer']['weight_decay'] == 0.0
    if not lib.start(output, force=force):
        return None

    lib.print_config(config)  # type: ignore[code]
    delu.random.seed(config['seed'])
    device = lib.get_device()
    report = lib.create_report(main, config)

    # >>> 数据：与 bin/model.py 相同
    dataset = lib.data.build_dataset(**config['data'])
    task = dataset.task
    if task.is_regression:
        dataset.data['y'], label_stats = lib.data.standardize_labels(dataset.data['y'])
    else:
        label_stats = None
    if dataset.n_bin_features > 0:
        x_bin = dataset.data.pop('x_bin')
        good = [
            i
            for i in range(x_bin['train'].shape[1])
            if len(np.unique(x_bin['train'][:, i])) > 1
        ]
        for part in x_bin:
            x = x_bin[part][:, good].astype(np.int64)
            if 'x_cat' in dataset.data and part in dataset.data['x_cat']:
                x = np.column_stack([dataset.data['x_cat'][part], x])
            dataset.data.setdefault('x_cat', {})[part] = x
    dataset = dataset.to_torch(device)
    Y = {
        part: y.to(torch.long if task.is_classification else torch.float)
        for part, y in dataset.data['y'].items()
    }

    # >>> 模型
    model = Model(
        n_num_features=dataset.n_num_features,
        cat_cardinalities=dataset.compute_cat_cardinalities(),
        n_classes=task.try_compute_n_classes(),
        **model_config,
        bins=None,
    ).to(device)
    report['n_parameters'] = lib.deep.get_n_parameters(model)
    report['prediction_type'] = 'labels' if task.is_regression else 'probs'
    optimizer = lib.deep.make_optimizer(
        **config['optimizer'], params=lib.deep.make_parameter_groups(model)
    )
    amp_enabled = (
        config.get('amp', False)
        and torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
    )

    def get_x(part: PartKey, idx: Tensor) -> tuple[None | Tensor, None | Tensor]:
        return tuple(  # type: ignore[code]
            dataset.data[x][part][idx] if x in dataset.data else None
            for x in ('x_num', 'x_cat')
        )

    @torch.autocast(device.type, enabled=amp_enabled, dtype=torch.bfloat16)
    def apply_model(part: PartKey, idx: Tensor) -> Tensor:
        return model(*get_x(part, idx)).squeeze(-1).float()

    @torch.inference_mode()
    def predict(part: PartKey) -> Tensor:
        model.eval()
        idx = torch.arange(dataset.size(part), device=device)
        return torch.cat([apply_model(part, x) for x in idx.split(8192)])

    def score(part: PartKey, y_pred: Tensor) -> dict:
        """集成预测的指标，与 bin/model.py 的 evaluate() 相同。"""
        if task.is_regression:
            assert label_stats is not None
            p = (y_pred * label_stats.std + label_stats.mean).mean(1)
        else:
            p = y_pred.softmax(-1).mean(1)
            if task.is_binclass:
                p = p[..., 1]
        prediction = {part: p.cpu().numpy()}
        if not lib.are_valid_predictions(prediction):
            return {'score': lib.WORST_SCORE}
        return task.calculate_metrics(prediction, report['prediction_type'])[part]

    # >>> 训练
    k = model_config['k']
    share_training_batches = model_config['share_training_batches']
    batch_size = config['batch_size']
    n_train = dataset.size('train')
    report['epoch_size'] = math.ceil(n_train / batch_size)
    batch_generator = torch.Generator(device).manual_seed(config['seed'])
    loss_fn = F.mse_loss if task.is_regression else F.cross_entropy
    curves: dict[str, list[float]] = {}
    best_val_score = -math.inf
    best_state = None
    timer = delu.tools.Timer()
    timer.run()

    for epoch in range(config['n_epochs']):
        model.train()
        if share_training_batches:
            batches = torch.randperm(
                n_train, generator=batch_generator, device=device
            ).split(batch_size)
        else:
            batches = [
                x.transpose(0, 1).flatten()
                for x in torch.rand(
                    (k, n_train), generator=batch_generator, device=device
                )
                .argsort(dim=1)
                .split(batch_size, dim=1)
            ]
        for idx in batches:
            optimizer.zero_grad()
            y_pred = apply_model('train', idx).flatten(0, 1)
            y_true = Y['train'][idx]
            if share_training_batches:
                y_true = y_true.repeat_interleave(k)
            loss_fn(y_pred, y_true).backward()
            if 'gradient_clipping_norm' in config:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config['gradient_clipping_norm']
                )
            optimizer.step()

        # 每轮结束后，在 eval 模式下计算
        y_pred_val = predict('val')
        val_metrics = score('val', y_pred_val)
        row = {'val_score': val_metrics['score']}
        if config['track_losses']:
            for part in ('train', 'test'):
                losses = individual_and_collective_loss(
                    predict(part), Y[part], task.is_regression
                )
                for name, x in zip(('individual', 'collective'), losses):
                    row[f'{part}_{name}'] = x.double().mean().item()
        for key, value in row.items():
            curves.setdefault(key, []).append(float(f'{value:.6g}'))
        if val_metrics['score'] == lib.WORST_SCORE:
            print(f'第 {epoch} 轮预测出现 NaN/Inf，提前终止')
            break
        if val_metrics['score'] > best_val_score:
            best_val_score = val_metrics['score']
            report['best_epoch'] = epoch
            best_state = {key: x.clone() for key, x in model.state_dict().items()}
        if epoch % 10 == 0 or epoch + 1 == config['n_epochs']:
            print(f'epoch {epoch}  ' + '  '.join(f'{a} {b:.5f}' for a, b in row.items()))

    report['time'] = str(timer)
    report['n_completed_epochs'] = len(curves['val_score'])
    report['curves'] = curves

    # >>> 验证集最优的检查点：指标与死神经元
    if best_state is None:
        report['metrics'] = {x: {'score': lib.WORST_SCORE} for x in ('val', 'test')}
    else:
        model.load_state_dict(best_state)
        report['metrics'] = {x: score(x, predict(x)) for x in ('val', 'test')}
        idx = torch.from_numpy(
            np.random.default_rng(0).permutation(n_train)[:N_DEAD_NEURON_OBJECTS]
        ).to(device)
        report['dead_neurons'] = {
            'n_objects': len(idx),
            **compute_dead_neurons(model, *get_x('train', idx)),
        }

    lib.dump_summary(output, lib.summarize(report))
    lib.finish(output, report)
    return report


if __name__ == '__main__':
    lib.configure_libraries()
    lib.run(main)
