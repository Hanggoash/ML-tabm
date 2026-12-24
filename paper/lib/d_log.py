"""课程拓展二：训练时记录 L_ind = L_col + D 两部分的梯度和更新。

在配置中加入 [d_log] 后由 bin/model.py 调用，要求子模型共享训练批次。
记录时只读取模型和优化器状态，不改参数，也不消耗全局随机数。
drop_d 和 weighted_loss 会改变训练：前者把所选参数的梯度换成 L_col 的梯度，
后者把训练损失换成 L_col + weight * D。
"""

import datetime
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


def individual_loss(y_pred: Tensor, y_true: Tensor, is_regression: bool) -> Tensor:
    """L_ind，与官方 loss_fn 相同（共享训练批次）。"""
    loss_fn = F.mse_loss if is_regression else F.cross_entropy
    return loss_fn(y_pred.flatten(0, 1), y_true.repeat_interleave(y_pred.shape[1]))


def collective_loss(y_pred: Tensor, y_true: Tensor, is_regression: bool) -> Tensor:
    """L_col：先平均 k 个子模型的预测（分类时平均概率，与官方推理一致），再算损失。"""
    if is_regression:  # (B, K)
        return F.mse_loss(y_pred.mean(1), y_true)
    # (B, K, C)。在对数空间中平均概率，避免 log(0)。
    log_probs = F.log_softmax(y_pred, -1).logsumexp(1) - math.log(y_pred.shape[1])
    return F.nll_loss(log_probs, y_true)


def weighted_loss(
    y_pred: Tensor, y_true: Tensor, is_regression: bool, weight: float
) -> Tensor:
    """L_col + weight * D。weight = 1 时等于 L_ind，weight = 0 时等于 L_col。"""
    loss_col = collective_loss(y_pred, y_true, is_regression)
    loss_ind = individual_loss(y_pred, y_true, is_regression)
    return loss_col + weight * (loss_ind - loss_col)


class DLogger:
    """记录 L_ind = L_col + D 中两部分的大小、梯度方向，以及各自对参数更新的贡献。

    d_steps.npz   每一步：训练批次和固定探针样本上的 L_ind、L_col、D。
                  回归任务中探针上的 D 每一步严格满足 dD = A + B：
                  A = 2 * mean(delta_i * d_delta_i),  B = mean(d_delta_i^2)。
    d_grads.npz   诊断步（前 dense_steps 步逐步，之后每 diag_every 步）：
                  对每个参数张量，保存 VECTORS 中各向量的两两内积 gram。
    d_epochs.npz  每轮：官方 evaluate() 给出的平均预测和各子模型的验证、测试指标。

    epochs_only=True 时不记录梯度，d_steps.npz 每轮只记一行（该轮结束时）。
    """

    VECTORS = (
        # 更新前，探针样本上的梯度（关闭 dropout，float32）
        'train_col',
        'train_d',
        'val_col',
        'val_d',
        # 当前训练批次的梯度，梯度裁剪之后
        'batch_col',
        'batch_d',
        # AdamW 实际更新中来自两部分梯度的部分（不含 weight decay）
        'update_col',
        'update_d',
        # 参数的实际变化（含 weight decay）
        'update',
    )
    # control=True 时追加：区分动量与自适应缩放的影响，并以“前一半 / 后一半子模型”
    # 的损失作为对照拆分（L_ind 同样等于这两部分之和）。
    CONTROL_VECTORS = (
        'm_col',  # 一阶动量，未除以 sqrt(v)
        'm_d',
        'scaled_batch_col',  # 当前批次梯度，除以 sqrt(v)，不含动量
        'scaled_batch_d',
        'update_half1',
        'update_half2',
    )

    def __init__(
        self,
        output: Path,
        model: torch.nn.Module,
        data: dict,
        is_regression: bool,
        clip_norm: None | float,
        *,
        probe_size: int = 1024,
        dense_steps: int = 200,
        diag_every: int = 50,
        control: bool = False,
        epochs_only: bool = False,
        snapshot_epochs: tuple | list = (0, 1, 5, 10, 20, 50, 100, 150, 200),
    ) -> None:
        self.output = output
        self.model = model
        self.is_regression = is_regression
        self.clip_norm = clip_norm
        self.dense_steps = dense_steps
        self.diag_every = diag_every
        self.control = control
        self.epochs_only = epochs_only
        if control:
            self.VECTORS = self.VECTORS + self.CONTROL_VECTORS
        self.snapshot_epochs = frozenset(snapshot_epochs)
        self.names, self.parameters = zip(*model.named_parameters())
        self.probe = {}
        for part in ('train', 'val'):
            y = data['y'][part]
            idx = torch.randperm(len(y), generator=torch.Generator().manual_seed(0))
            idx = idx[:probe_size].to(y.device)
            self.probe[part] = (
                data['x_num'][part][idx] if 'x_num' in data else None,
                data['x_cat'][part][idx] if 'x_cat' in data else None,
                y[idx].to(torch.float64 if is_regression else torch.long),
            )
        self.step_keys: list[str] = []
        self.step_rows: list[Tensor] = []  # 尚未转存到内存的行
        self.step_chunks: list[np.ndarray] = []
        self.grads: dict[str, list] = {}
        self.epochs: dict[str, list] = {}
        self._m_col = [torch.zeros_like(p) for p in self.parameters]
        self._m_half = [torch.zeros_like(p) for p in self.parameters]
        self._batch_col = self._batch_half = None
        self._batch_losses = (math.nan, math.nan)
        self._before = None
        self._write_meta(probe_size)
        self._previous = self._predict()
        self._log_step(self._previous, grad_norm=math.nan)

    def _forward(self, part: str) -> Tensor:
        x_num, x_cat, _ = self.probe[part]
        return self.model(x_num, x_cat).squeeze(-1).double()  # 不使用 AMP

    @torch.no_grad()
    def _predict(self) -> dict[str, Tensor]:
        training = self.model.training
        self.model.eval()
        predictions = {part: self._forward(part) for part in self.probe}
        self.model.train(training)
        return predictions

    def _col_and_d(self, y_pred: Tensor, part: str) -> tuple[Tensor, Tensor]:
        y = self.probe[part][2]
        loss_col = collective_loss(y_pred, y, self.is_regression)
        d = (
            y_pred.var(1, unbiased=False).mean()
            if self.is_regression
            else individual_loss(y_pred, y, False) - loss_col
        )
        return loss_col, d

    def _log_step(self, predictions: dict, grad_norm) -> None:
        row = {
            'grad_norm': grad_norm,
            'batch_l_ind': self._batch_losses[0],
            'batch_l_col': self._batch_losses[1],
        }
        for part, new in predictions.items():
            loss_col, d = self._col_and_d(new, part)
            loss_ind = individual_loss(new, self.probe[part][2], self.is_regression)
            row |= {f'{part}_l_ind': loss_ind, f'{part}_l_col': loss_col}
            row[f'{part}_d'] = d
            if self.is_regression:
                old = self._previous[part]
                delta = old - old.mean(1, keepdim=True)
                d_delta = new - new.mean(1, keepdim=True) - delta
                row[f'{part}_a'] = 2 * (delta * d_delta).mean()
                row[f'{part}_b'] = d_delta.square().mean()
        device = self.parameters[0].device
        self.step_keys = list(row)
        self.step_rows.append(
            torch.stack(
                [
                    torch.as_tensor(x, dtype=torch.float64, device=device).detach()
                    for x in row.values()
                ]
            )
        )

    def after_forward(self, y_pred: Tensor, y_true: Tensor) -> None:
        """在 loss.backward() 之前调用；复用同一次前向，因此 dropout 掩码相同。"""
        if self.epochs_only:
            return
        loss_col = collective_loss(y_pred, y_true, self.is_regression)
        loss_ind = individual_loss(y_pred, y_true, self.is_regression)
        self._batch_losses = (loss_ind.detach(), loss_col.detach())
        self._batch_col = torch.autograd.grad(
            loss_col, self.parameters, retain_graph=True
        )
        if self.control:
            half = y_pred.shape[1] // 2
            loss_half = individual_loss(y_pred[:, :half], y_true, self.is_regression)
            self._batch_half = torch.autograd.grad(
                loss_half * half / y_pred.shape[1], self.parameters, retain_graph=True
            )

    def drop_d(self, params: str) -> None:
        """去掉所选参数上 D 的梯度，只留 L_col 的梯度。在梯度裁剪之前调用。

        params: shared 为各层共享的 W；member 为 R、S、B 和输出头；all 为全部。
        """
        assert params in ('all', 'shared', 'member') and not self.epochs_only
        for name, p, g_col in zip(self.names, self.parameters, self._batch_col):
            shared = name.startswith('backbone.') and name.endswith('.weight')
            if params == 'all' or shared == (params == 'shared'):
                p.grad.copy_(g_col)

    def before_step(self, step: int) -> None:
        """在梯度裁剪之后、optimizer.step() 之前调用。"""
        if self.epochs_only or (step >= self.dense_steps and step % self.diag_every):
            return
        training = self.model.training
        self.model.eval()
        vectors, row = {}, {'step': step}
        with torch.enable_grad():
            for part in self.probe:
                y_pred = self._forward(part)
                loss_col, d = self._col_and_d(y_pred, part)
                inputs = (y_pred, *self.parameters)
                u_col, *g_col = torch.autograd.grad(loss_col, inputs, retain_graph=True)
                u_d, *g_d = torch.autograd.grad(d, inputs)
                vectors |= {f'{part}_col': g_col, f'{part}_d': g_d}
                # 预测空间中的梯度；MSE 时应有 dot = 0，d_sq / col_sq = D / L_col
                row |= {
                    f'{part}_pred_dot': (u_col * u_d).sum(),
                    f'{part}_pred_col_sq': u_col.square().sum(),
                    f'{part}_pred_d_sq': u_d.square().sum(),
                }
        self.model.train(training)
        self._before = (row, vectors, [p.detach().clone() for p in self.parameters])

    @torch.no_grad()
    def after_step(self, grad_norm, optimizer) -> None:
        if self.epochs_only:
            return
        predictions = self._predict()
        self._log_step(predictions, grad_norm)
        self._previous = predictions

        # AdamW 的一阶动量对梯度是线性的：m = m_col + m_d，两部分共用同一个分母。
        assert isinstance(optimizer, torch.optim.AdamW)
        clip = (
            1.0
            if self.clip_norm is None
            else (self.clip_norm / (grad_norm + 1e-6)).clamp(max=1.0)
        )
        batch_col = [g * clip for g in self._batch_col]
        beta1 = optimizer.param_groups[0]['betas'][0]
        if optimizer.state[self.parameters[0]]['step'] == 1:
            torch._foreach_zero_(self._m_col)
            torch._foreach_zero_(self._m_half)
        torch._foreach_mul_(self._m_col, beta1)
        torch._foreach_add_(self._m_col, batch_col, alpha=1 - beta1)
        if self.control:
            batch_half = [g * clip for g in self._batch_half]
            torch._foreach_mul_(self._m_half, beta1)
            torch._foreach_add_(self._m_half, batch_half, alpha=1 - beta1)

        if self._before is None:
            return
        row, vectors, old = self._before
        self._before = None
        groups = {p: g for g in optimizer.param_groups for p in g['params']}
        vectors |= {k: [] for k in self.VECTORS if k not in vectors}
        residual_sq = update_sq = 0.0
        for p, p_old, g_col, m_col, m_half in zip(
            self.parameters, old, batch_col, self._m_col, self._m_half
        ):
            state, group = optimizer.state[p], groups[p]
            t, lr, (beta1, beta2) = float(state['step']), group['lr'], group['betas']
            denominator = state['exp_avg_sq'].sqrt() / math.sqrt(1 - beta2**t)
            scale = -lr / (1 - beta1**t) / (denominator + group['eps'])
            update = p - p_old
            vectors['batch_col'].append(g_col)
            vectors['batch_d'].append(p.grad - g_col)
            vectors['update_col'].append(scale * m_col)
            vectors['update_d'].append(scale * (state['exp_avg'] - m_col))
            vectors['update'].append(update)
            if self.control:
                vectors['m_col'].append(m_col)
                vectors['m_d'].append(state['exp_avg'] - m_col)
                vectors['scaled_batch_col'].append(scale * g_col)
                vectors['scaled_batch_d'].append(scale * (p.grad - g_col))
                vectors['update_half1'].append(scale * m_half)
                vectors['update_half2'].append(scale * (state['exp_avg'] - m_half))
            expected = scale * state['exp_avg'] - lr * group['weight_decay'] * p_old
            residual_sq += (update - expected).double().square().sum()
            update_sq += update.double().square().sum()
        gram = []
        for i in range(len(self.parameters)):
            x = torch.stack([vectors[k][i].flatten() for k in self.VECTORS]).double()
            gram.append(x @ x.T)
        row |= {
            'gram': torch.stack(gram),
            # 重构的更新与实际更新的相对误差，应接近 0
            'update_error': (residual_sq / update_sq).sqrt(),
        }
        for key, value in row.items():
            self.grads.setdefault(key, []).append(value)

    def on_epoch(self, epoch: int, step: int, y: dict, head_predictions: dict) -> None:
        """head_predictions 来自官方 evaluate()：原始单位的预测或正类概率，(n, k)。"""
        if self.epochs_only and epoch > 0:
            predictions = self._predict()
            self._log_step(predictions, grad_norm=math.nan)
            self._previous = predictions
        row = {'epoch': epoch, 'step': step}
        for part, p in head_predictions.items():
            p, target = p.astype('float64'), y[part]
            mean = p.mean(1)
            if self.is_regression:
                row[f'{part}_ensemble'] = np.sqrt(np.mean((mean - target) ** 2))
                row[f'{part}_heads'] = np.sqrt(np.mean((p - target[:, None]) ** 2, 0))
                row[f'{part}_d'] = p.var(1).mean()
            elif p.ndim == 2:
                row[f'{part}_ensemble'] = np.mean((mean > 0.5) == target)
                row[f'{part}_heads'] = np.mean((p > 0.5) == target[:, None], 0)
            else:
                row[f'{part}_ensemble'] = np.mean(mean.argmax(-1) == target)
                row[f'{part}_heads'] = np.mean(p.argmax(-1) == target[:, None], 0)
        for key, value in row.items():
            self.epochs.setdefault(key, []).append(value)
        if epoch in self.snapshot_epochs:
            path = self.output / 'snapshots'
            path.mkdir(exist_ok=True)
            self.save_heads(path / f'epoch_{epoch:04d}.npz', head_predictions)
            torch.save(self.model.state_dict(), path / f'epoch_{epoch:04d}.pt')
        if epoch % 10 == 0:
            self.flush()

    @staticmethod
    def save_heads(path: Path, head_predictions: dict) -> None:
        np.savez(path, **{k: v.astype('float32') for k, v in head_predictions.items()})

    def flush(self) -> None:
        if self.step_rows:
            self.step_chunks.append(torch.stack(self.step_rows).cpu().numpy())
            self.step_rows = []
        steps = np.concatenate(self.step_chunks)
        np.savez(self.output / 'd_steps.npz', **dict(zip(self.step_keys, steps.T)))
        self.grads = {
            k: [torch.as_tensor(x).cpu() for x in v] for k, v in self.grads.items()
        }
        if self.grads:
            np.savez(
                self.output / 'd_grads.npz',
                names=self.names,
                sizes=[p.numel() for p in self.parameters],
                vectors=self.VECTORS,
                **{k: torch.stack(v).numpy() for k, v in self.grads.items()},
            )
        np.savez(self.output / 'd_epochs.npz', **self.epochs)

    def _write_meta(self, probe_size: int) -> None:
        def git(*args: str) -> None | str:
            try:
                return subprocess.run(
                    ['git', *args], capture_output=True, text=True, check=True
                ).stdout.strip()
            except (OSError, subprocess.CalledProcessError):
                return None

        meta = {
            'started': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'argv': sys.argv,
            'python': sys.version.split()[0],
            'torch': torch.__version__,
            'numpy': np.__version__,
            'cuda': torch.version.cuda,
            'commit': git('rev-parse', 'HEAD'),
            'probe_size': probe_size,
            'dense_steps': self.dense_steps,
            'diag_every': self.diag_every,
        }
        (self.output / 'd_meta.json').write_text(json.dumps(meta, indent=4))
