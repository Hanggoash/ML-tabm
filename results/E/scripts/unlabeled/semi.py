"""用没标签的样本（'pool'）帮助训练（课程拓展二，第十轮试点）。

配置里有 [semi] 一节时才会用到；没有这一节时，训练与官方代码相同。

kind = "pseudo"    伪标签：把起点模型的平均预测固定下来，当作没标签样本的标签；
                   rows = all / low / high，low、high 是起点模型的 D 最小、最大的一半
kind = "perturb"   每个子模型看到同一个样本的不同扰动版本，减小 32 个预测的 D
                   （VIME 的一致性损失，扰动概率和权重用其官方仓库的默认值 0.3、1.0）
kind = "pretrain"  先用全部训练样本的特征做重构预训练，再按官方方式训练
                   （Rubachev 等 2022，两个阶段的学习率相同）
"""

from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from . import deep

BATCH_SIZE = 256


class Unlabeled:
    def __init__(
        self, model: Any, data: Any, label_stats: Any, config: dict, seed: int, amp: bool
    ) -> None:
        self.model, self.config, self.kind, self.amp = model, config, config['kind'], amp
        assert model.k is not None and model.share_training_batches
        assert model.num_module is None and label_stats is not None
        x = {key: data[key] for key in ('x_num', 'x_cat') if key in data}
        self.pool = {key: value['pool'] for key, value in x.items()}
        # 有标签和没标签的训练样本，只用特征
        self.all = {k: torch.cat([v['train'], v['pool']]) for k, v in x.items()}
        self.n_pool = len(next(iter(self.pool.values())))
        self.device = next(iter(self.pool.values())).device
        self.rng = torch.Generator(self.device).manual_seed(seed + 12345)

        rows = np.arange(self.n_pool)
        if self.kind == 'pseudo':
            heads = np.load(config['teacher'])['pool'].astype('float64')
            assert len(heads) == self.n_pool
            order = np.argsort(heads.var(1), kind='stable')
            half = self.n_pool // 2
            rows = {'all': order, 'low': order[:half], 'high': order[half:]}[
                config['rows']
            ]
            self.target = torch.tensor(
                (heads.mean(1) - label_stats.mean) / label_stats.std,
                dtype=torch.float32,
                device=self.device,
            )
        self.rows = torch.tensor(rows, device=self.device)

    def _autocast(self) -> Any:
        return torch.autocast('cuda', enabled=self.amp, dtype=torch.bfloat16)

    def _corrupt(self, x: dict[str, Tensor], rng: torch.Generator) -> dict[str, Tensor]:
        """每个特征以概率 p 换成另一条随机训练样本的同一个特征。"""
        result = {}
        for key, value in x.items():
            source = self.all[key]
            rows = torch.randint(
                len(source), value.shape, generator=rng, device=self.device
            )
            mask = torch.rand(value.shape, generator=rng, device=self.device)
            result[key] = torch.where(
                mask < self.config['p'], source.gather(0, rows), value
            )
        return result

    def loss(self, apply_model: Callable, loss_fn: Callable) -> Tensor | float:
        """训练的每一步，在有标签样本的损失之外再加上的一项。"""
        if self.kind == 'pretrain':
            return 0.0
        idx = self.rows[
            torch.randint(
                len(self.rows), (BATCH_SIZE,), generator=self.rng, device=self.device
            )
        ]
        if self.kind == 'pseudo':
            return loss_fn(apply_model('pool', idx), self.target[idx])
        assert self.kind == 'perturb'
        x = {
            key: value[idx].repeat_interleave(self.model.k, 0)
            for key, value in self.pool.items()
        }
        x = self._corrupt(x, self.rng)
        # 让 32 个子模型各用一份样本：(B * K, D) -> (B, K, D)
        self.model.share_training_batches = False
        with self._autocast():
            y = self.model(x.get('x_num'), x.get('x_cat')).squeeze(-1).float()
        self.model.share_training_batches = True
        return self.config['weight'] * y.var(1, correction=0).mean()

    def pretrain(self, optimizer_config: dict, clip: None | float) -> dict:
        """从扰动后的特征重构原来的特征。结束后保留主干参数，输出层仍是初始值。"""
        model, k = self.model, self.model.k
        sizes = [] if model.cat_module is None else model.cat_module._cardinalities
        d_num = self.all['x_num'].shape[1] if 'x_num' in self.all else 0
        d_block = model.output.weight.shape[1]
        head = nn.Sequential(
            nn.Linear(d_block, 512), nn.ReLU(), nn.Linear(512, d_num + sum(sizes))
        ).to(self.device)
        modules = nn.ModuleList([model.backbone, head])
        optimizer = deep.make_optimizer(
            **optimizer_config, params=deep.make_parameter_groups(modules)
        )

        def get_loss(idx: Tensor, rng: torch.Generator) -> Tensor:
            clean = {k_: v[idx].repeat_interleave(k, 0) for k_, v in self.all.items()}
            x = self._corrupt(clean, rng)
            blocks = [x['x_num']] if d_num else []
            if sizes:
                blocks.append(model.cat_module(x['x_cat']).float())
            with self._autocast():
                z = model.backbone(torch.column_stack(blocks).reshape(len(idx), k, -1))
                out = head(z)
            out = out.flatten(0, 1).float()
            losses = []
            if d_num:
                losses.append(((out[:, :d_num] - clean['x_num']) ** 2).mean(0))
            start = d_num
            for i, size in enumerate(sizes):
                losses.append(
                    F.cross_entropy(
                        out[:, start : start + size],
                        clean['x_cat'][:, i],
                        ignore_index=size,  # 1000 条有标签样本里没出现过的类别
                    )[None]
                )
                start += size
            return torch.cat(losses).mean()

        n = len(next(iter(self.all.values())))
        order = torch.randperm(n, generator=self.rng, device=self.device)
        held, fit = order[: min(n // 10, 1024)], order[min(n // 10, 1024) :]

        def evaluate() -> float:
            modules.eval()
            rng = torch.Generator(self.device).manual_seed(0)  # 每次用相同的扰动
            with torch.no_grad():
                losses = [get_loss(idx, rng) for idx in held.split(BATCH_SIZE)]
            return float(torch.stack(losses).mean())

        best, best_step, state, history = float('inf'), 0, None, [evaluate()]
        step = 0
        while step < self.config['steps']:
            modules.train()
            for _ in range(self.config['eval_every']):
                idx = fit[
                    torch.randint(
                        len(fit), (BATCH_SIZE,), generator=self.rng, device=self.device
                    )
                ]
                optimizer.zero_grad()
                loss = get_loss(idx, self.rng)
                loss.backward()
                if clip is not None:
                    nn.utils.clip_grad.clip_grad_norm_(modules.parameters(), clip)
                optimizer.step()
                step += 1
            history.append(evaluate())
            if history[-1] < best:
                best, best_step = history[-1], step
                state = {k_: v.clone() for k_, v in model.backbone.state_dict().items()}
            elif step - best_step >= self.config['patience'] * self.config['eval_every']:
                break
        assert state is not None
        model.backbone.load_state_dict(state)
        return {'best_step': best_step, 'steps': step, 'loss': history}
