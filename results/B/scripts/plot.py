"""用 results/B/*.csv 画报告和 PPT 用的图，写入 results/B/figures/（pdf 和 png）。

先运行 summarize.py，再在 paper/ 下运行：
    python ../results/B/scripts/plot.py
图中文字为中文，需要系统里有中文字体。
"""

import csv
import statistics
import sys
from pathlib import Path

assert Path('pixi.toml').exists(), '请在 paper/ 目录下运行'
sys.path.insert(0, str(Path.cwd() / 'tools'))

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from course_metrics import COMMON_9, MODEL_STYLE
from matplotlib import font_manager
from matplotlib.patheffects import withStroke

OUT = Path('../results/B')
INK, INK_2, GRID = '#191919', '#666666', '#e4e4e4'
BLUE, NEUTRAL = MODEL_STYLE['tabm'][1], '#a8a8a8'
RAMP = ['#93bff0', '#5a9fe8', '#257de0', '#0c3f7a']  # 同一蓝色由浅到深：网络由小到大
MARKERS = ['v', 's', 'D', 'o']
KS = [1, 2, 4, 8, 16, 32, 64, 128]
FONTS = ('Heiti TC', 'STHeiti', 'Arial Unicode MS', 'Noto Sans CJK SC', 'SimHei')
METRIC = {'rmse': 'RMSE ↓', 'accuracy': '准确率 ↑', 'roc-auc': 'ROC-AUC ↑'}


def setup() -> None:
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((x for x in FONTS if x in available), None)
    if font is None:
        raise SystemExit('没有找到中文字体，请在本机画图')
    plt.rcParams.update({
        'font.family': [font, 'DejaVu Sans'], 'axes.unicode_minus': False,
        'mathtext.fontset': 'cm', 'font.size': 9, 'pdf.fonttype': 42,
        'text.color': INK, 'axes.labelcolor': INK, 'axes.titlesize': 9.5,
        'xtick.color': INK_2, 'ytick.color': INK_2, 'axes.edgecolor': NEUTRAL,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.8,
        'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': GRID, 'grid.linewidth': 0.8,
        'axes.axisbelow': True, 'lines.linewidth': 1.8, 'lines.markersize': 6,
        'legend.frameon': False, 'savefig.bbox': 'tight', 'savefig.dpi': 200,
    })  # fmt: skip


def load(name: str) -> list[dict]:
    with (OUT / f'{name}.csv').open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def save(fig, name: str) -> None:
    for suffix in ('pdf', 'png'):
        fig.savefig(OUT / 'figures' / f'{name}.{suffix}')
    plt.close(fig)
    print(f'已写入 figures/{name}.pdf 和 .png')


def k_axis(ax, ks=KS) -> None:
    ax.set_xscale('log', base=2)
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.minorticks_off()
    ax.set_xlabel(r'子模型数 $k$')


def baseline(ax) -> None:
    ax.axhline(0, color=INK_2, lw=1.2, ls=(0, (5, 3)), zorder=1.5, label='MLP')


def main() -> None:
    setup()
    overall = {(int(r['n']), int(r['d']), int(r['k']), r['variant']): float(r['improvement_mean_pct'])
               for r in load('k_sweep_overall')}  # fmt: skip
    sweep = {(int(r['n']), int(r['d']), int(r['k']), r['variant'], r['dataset']): r for r in load('k_sweep')}

    # ① 提升随 k 的变化（类似论文图 7）
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3), sharey=True)
    fig.subplots_adjust(wspace=0.08)
    panels = [
        ('(a) 改变宽度（3 层）', [(3, d, f'宽度 {d}') for d in (64, 128, 256, 512)], RAMP, MARKERS),
        ('(b) 改变深度（宽度 512）', [(n, 512, f'{n} 层') for n in (1, 2, 3)],
         [RAMP[0], RAMP[2], RAMP[3]], [MARKERS[0], MARKERS[2], MARKERS[3]]),
    ]  # fmt: skip
    for ax, (title, series, colors, markers) in zip(axes, panels):
        for (n, d, label), color, marker in zip(series, colors, markers):
            ax.plot(KS, [overall[n, d, k, 'full'] for k in KS], color=color, marker=marker,
                    mec='white', mew=1, label=label)  # fmt: skip
        baseline(ax)
        k_axis(ax)
        ax.set_title(title, loc='left')
        ax.legend(loc='lower right', ncols=2, fontsize=8)
    axes[0].set_ylabel('相对 MLP 的平均提升（%）')
    save(fig, 'k_sweep_improvement')

    # ② 整体、贪心子集和最佳单个子模型
    variants = [('full', '整体', BLUE, 'o', '-'), ('greedy', '贪心子集 TabM[G]', RAMP[0], 's', '--'),
                ('best', '最佳单个 TabM[B]', '#f47230', 'v', '-')]  # fmt: skip
    fig, axes = plt.subplots(2, 3, figsize=(7.8, 4.6), sharex=True, sharey=True)
    fig.subplots_adjust(wspace=0.08, hspace=0.24)
    order = [(3, 64), (3, 128), (3, 256), (1, 512), (2, 512), (3, 512)]
    for ax, (n, d) in zip(axes.flat, order):
        for v, label, color, marker, ls in variants:
            ax.plot(KS, [overall[n, d, k, v] for k in KS], color=color, marker=marker, ls=ls,
                    mec='white', mew=0.8, ms=5, lw=1.6, label=label)  # fmt: skip
        baseline(ax)
        k_axis(ax)
        ax.set_title(f'{n} 层 × {d}', loc='left')
    for ax in axes[0]:
        ax.set_xlabel('')
    fig.supylabel('相对 MLP 的平均提升（%）', fontsize=9, x=0.055)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center', ncols=4, bbox_to_anchor=(0.5, 1.02))
    save(fig, 'k_sweep_submodels')

    # ② 每个数据集：整体与最佳单个子模型，3 层 × 512
    mlp = {r['dataset']: float(r['test_mean']) for r in load('mlp_baseline')}
    fig, axes = plt.subplots(3, 3, figsize=(7.8, 6.2), sharex=True)
    fig.subplots_adjust(wspace=0.36, hspace=0.3)
    for ax, ds in zip(axes.flat, COMMON_9):
        for v, label, color, marker, ls in (variants[0], variants[2]):
            r = [sweep[3, 512, k, v, ds] for k in KS]
            ax.errorbar(KS, [float(x['test_mean']) for x in r], [float(x['test_std']) for x in r],
                        color=color, marker=marker, ls=ls, mec='white', mew=0.8, ms=5, lw=1.5,
                        elinewidth=0.9, label=label)  # fmt: skip
        ax.axhline(mlp[ds], color=INK_2, lw=1.2, ls=(0, (5, 3)), zorder=1.5, label='MLP')
        k_axis(ax)
        ax.set_title(f'{ds}（{METRIC[r[0]["metric"]]}）', loc='left', fontsize=8.5)
        ax.tick_params(labelsize=7.5)
    for ax in axes[:2].flat:
        ax.set_xlabel('')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncols=3, bbox_to_anchor=(0.5, 0.975))
    save(fig, 'k_sweep_by_dataset')

    # ③ TabM、TabM_packed、MLP×k
    rows = load('ensemble_comparison')
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.4), sharex=True, sharey=True)
    fig.subplots_adjust(wspace=0.08, hspace=0.2)
    panels = [('(a) 官方配置', 'official', None), ('(b) 同一网络（3 层 × 512）', 'n=3,d=512', None),
              ('(c) 官方配置，去掉 sberbank-housing', 'official', 'sberbank-housing'),
              ('(d) 同一网络，去掉 sberbank-housing', 'n=3,d=512', 'sberbank-housing')]  # fmt: skip
    for ax, (title, network, skip) in zip(axes.flat, panels):
        for model in ('tabm', 'tabm-packed', 'mlp-ensemble'):
            label, color, marker = MODEL_STYLE[model]
            mine = [r for r in rows if (r['network'], r['model']) == (network, model)]
            ks = [k for k in KS if any(int(r['k']) == k for r in mine)]
            y = [statistics.mean(float(r['improvement_pct']) for r in mine
                                 if int(r['k']) == k and r['dataset'] != skip)
                 for k in ks]  # fmt: skip
            ax.plot(ks, y, color=color, marker=marker, ms=7, mec='white', mew=0.7, label=label)
        baseline(ax)
        k_axis(ax, KS[:6])
        ax.set_title(title, loc='left')
    for ax in axes[0]:
        ax.set_xlabel('')
    fig.supylabel('相对 MLP 的平均提升（%）', fontsize=9, x=0.055)
    axes[1, 0].legend(loc='upper left', fontsize=8)
    save(fig, 'shared_vs_independent')

    # ④ 开销随 k 的变化，3 层 × 512，相对 k=1；粗线为 9 个数据集的几何平均
    cost = {}
    for r in load('timing'):
        if (r['network'], r['model']) == ('n=3,d=512', 'tabm'):
            cost.setdefault((r['dataset'], int(r['k'])), []).append(r)
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.2), sharex=True)
    fig.subplots_adjust(wspace=0.2, hspace=0.24)
    panels = [('train_ms_per_step', '(a) 每步训练时间'), ('time_s', '(b) 完整训练时间'),
              ('peak_allocated_mib', '(c) 训练显存峰值'), ('n_parameters', '(d) 参数量')]  # fmt: skip
    for ax, (column, title) in zip(axes.flat, panels):
        value = {key: statistics.mean(float(r[column]) for r in runs) for key, runs in cost.items()}  # 3 个种子平均
        ratio = {ds: [value[ds, k] / value[ds, 1] for k in KS] for ds in COMMON_9}
        for i, y in enumerate(ratio.values()):
            ax.plot(KS, y, color='#c4c4c4', lw=1, zorder=2, label='各数据集' if i == 0 else None)
        mean = [statistics.geometric_mean(y[i] for y in ratio.values()) for i in range(len(KS))]
        ax.plot(KS, mean, color=BLUE, marker='o', mec='white', mew=1, zorder=3, label='几何平均')
        for k in (32, 128):
            v = mean[KS.index(k)]
            ax.annotate(f'{v:.2f}×' if v < 10 else f'{v:.1f}×', (k, v), xytext=(-5, 6), ha='right',
                        textcoords='offset points', fontsize=8,
                        path_effects=[withStroke(linewidth=2.5, foreground='white')])  # fmt: skip
        ax.set_yscale('log', base=2)
        ax.yaxis.set_major_formatter(lambda v, _: f'{v:g}×')
        k_axis(ax)
        ax.set_title(title, loc='left')
    for ax in axes[0]:
        ax.set_xlabel('')
    fig.supylabel('相对 k=1 的倍数（对数刻度）', fontsize=9, x=0.045)
    axes[0, 0].legend(loc='upper left', fontsize=8)
    save(fig, 'cost_vs_k')


if __name__ == '__main__':
    main()
