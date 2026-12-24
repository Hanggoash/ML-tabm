"""用 results/C/*.csv 画报告和 PPT 用的图，写入 results/C/figures/（pdf 和 png）。

先运行 summarize.py，再在 paper/ 下运行：
    python ../results/C/scripts/plot.py                      # 画全部已有数据的图
    python ../results/C/scripts/plot.py --only ablation      # 只画一张

图中文字为中文，需要系统里有中文字体；云服务器上通常没有，建议把 CSV 拉回本机后再画。
"""

import argparse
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
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FixedLocator, NullLocator

INK, INK_2, GRID = '#191919', '#666666', '#e4e4e4'
NEUTRAL = '#a8a8a8'
BLUE, ORANGE = '#257de0', '#f47230'
MLP_COLOR = MODEL_STYLE['mlp'][1]
# 不用 Songti SC：matplotlib 只能读到其中的特粗字重
FONTS = ('Heiti TC', 'STHeiti', 'Arial Unicode MS', 'Noto Serif CJK SC',
         'Noto Sans CJK SC', 'SimSun', 'SimHei', 'WenQuanYi Micro Hei')  # fmt: skip


def setup_style() -> None:
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((x for x in FONTS if x in available), None)
    if font is None:
        raise SystemExit('没有找到中文字体。请在本机画图，或安装 fonts-noto-cjk。')
    plt.rcParams.update({
        'font.family': [font, 'DejaVu Sans'], 'axes.unicode_minus': False,
        'mathtext.fontset': 'cm', 'font.size': 9, 'pdf.fonttype': 42,
        'text.color': INK, 'axes.labelcolor': INK, 'axes.titlesize': 9.5,
        'xtick.color': INK_2, 'ytick.color': INK_2, 'axes.edgecolor': NEUTRAL,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.linewidth': 0.8, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
        'axes.axisbelow': True, 'lines.linewidth': 1.8, 'lines.markersize': 6,
        'lines.solid_capstyle': 'round', 'legend.frameon': False,
        'savefig.bbox': 'tight', 'savefig.dpi': 200,
    })  # fmt: skip


def load(path: Path) -> list[dict]:
    def convert(x: str):
        try:
            return float(x)
        except ValueError:
            return x

    with path.open(encoding='utf-8') as f:
        return [{k: convert(v) for k, v in row.items()} for row in csv.DictReader(f)]


def save(fig, args, name: str) -> None:
    (args.data / 'figures').mkdir(parents=True, exist_ok=True)
    for suffix in ('pdf', 'png'):
        fig.savefig(args.data / 'figures' / f'{name}.{suffix}')
    plt.close(fig)
    print(f'已写入 figures/{name}.pdf 和 .png')


def reference_line(ax, y: float, text: str, va: str = 'bottom', ha: str = 'right') -> None:
    ax.axhline(y, color=INK_2, lw=1.2, ls=(0, (5, 3)), zorder=1.5)
    ax.annotate(
        text, (0.02 if ha == 'left' else 1, y), xycoords=('axes fraction', 'data'),
        ha=ha, va=va,
        xytext=(0, 2 if va == 'bottom' else -2), textcoords='offset points',
        fontsize=8, color=INK_2,
    )  # fmt: skip


def plot_ablation(args) -> None:
    """⑤ 相对 MLP 的平均提升，及每个数据集的提升。"""
    summary = load(args.data / 'ablation.csv')
    overall = {r['model']: r for r in load(args.data / 'ablation_overall.csv')}
    models = [
        ('tabm', 'TabM\n（只有第一个 R 随机）', BLUE),
        ('tabm-mini', r'TabM$_{\mathrm{mini}}$' + '\n（只保留第一个 R）', MODEL_STYLE['tabm-mini'][1]),
        ('tabm-naive', r'TabM$_{\mathrm{naive}}$' + '\n（全部适配器随机）', NEUTRAL),
        ('tabm-bad', r'TabM$_{\mathrm{bad}}$' + '\n（去掉第一个 R）', NEUTRAL),
    ]  # fmt: skip
    fig, ax = plt.subplots(figsize=(5.6, 2.7))
    for y, (m, _, color) in enumerate(models):
        mean = overall[m]['improvement_mean_pct']
        ax.barh(y, mean, height=0.46, color=color, zorder=2)
        x = [r['improvement_pct'] for r in summary if r['model'] == m]
        ax.scatter(x, [y] * len(x), s=20, color=INK, alpha=0.55, lw=0.6,
                   edgecolor='white', zorder=3)  # fmt: skip
        ax.annotate(f'平均 {mean:+.2f}%', (1.01, y), xycoords=('axes fraction', 'data'),
                    va='center', fontsize=9)  # fmt: skip
    ax.axvline(0, color=INK_2, lw=0.8)
    ax.set_yticks(range(len(models)), [x[1] for x in models])
    ax.tick_params(axis='y', length=0, labelcolor=INK)
    ax.invert_yaxis()
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('相对 MLP 的提升（%），每个点为一个数据集')
    save(fig, args, 'ablation')


def plot_init_sigma(args) -> None:
    """⑥ (a) 分布；(b) 性能随 sigma 的变化；(c) 多样性随 sigma 的变化。

    (a) 用 15 个种子的结果；(b)(c) 的扰动幅度实验只有 5 个种子，参考线也用 5 个种子。
    """
    rows = {r['model']: r for r in load(args.data / 'init_sigma_overall.csv')}
    key = {r['model']: r for r in load(args.data / 'init_sigma_15seeds_overall.csv')}
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 2.6), gridspec_kw={'width_ratios': [2.3, 3, 3]})
    fig.subplots_adjust(wspace=0.36)
    ax = axes[0]
    names = [('tabm', '±1\n（默认）'), ('dist:normal', '正态'), ('dist:uniform', '均匀')]
    y = [key[m]['improvement_mean_pct'] for m, _ in names]
    ax.bar(range(3), y, width=0.42, color=BLUE, zorder=2)
    for i, v in enumerate(y):
        ax.annotate(f'{v:+.2f}', (i, v), ha='center', va='bottom' if v >= 0 else 'top',
                    xytext=(0, 2 if v >= 0 else -2), textcoords='offset points', fontsize=8)  # fmt: skip
    ax.axhline(0, color=INK_2, lw=0.8)
    ax.set_xticks(range(3), [x[1] for x in names])
    ax.margins(y=0.15)
    ax.grid(axis='x', visible=False)
    ax.set_xlabel('15 个种子')
    ax.set_title('(a) 均值为 0 的三种分布', loc='left')
    ax.set_ylabel('相对 MLP 的提升（%）')

    sigmas = ['0', '0.1', '0.3', '1']
    for ax, column, control, title in [
        (axes[1], 'improvement_mean_pct', 'tabm', r'(b) $r = 1 + \sigma\varepsilon$：性能'),
        (axes[2], 'diversity_pct', 'tabm (C)', r'(c) $r = 1 + \sigma\varepsilon$：多样性'),
    ]:
        for eps, label, color, marker in [
            ('signs', r'$\varepsilon$ 为 ±1', BLUE, 'o'),
            ('normal', r'$\varepsilon$ 为正态', ORANGE, 's'),
        ]:
            y = [
                rows['sigma:0' if s == '0' else f'eps:{eps},sigma:{s}'][column] for s in sigmas
            ]
            ax.plot(range(4), y, color=color, marker=marker, mec='white', mew=1, label=label)
        # (c) 中参考线右端与数据点重合，因此标在左侧线下
        reference_line(
            ax, rows[control][column], f'默认 TabM {rows[control][column]:.2f}',
            **({'va': 'top', 'ha': 'left'} if column == 'diversity_pct' else {}),
        )  # fmt: skip
        ax.set_xticks(range(4), sigmas)
        ax.set_xlabel(r'扰动幅度 $\sigma$（5 个种子）')
        ax.margins(x=0.08, y=0.16)
        ax.grid(axis='x', visible=False)
        ax.set_title(title, loc='left')
    axes[1].set_ylabel('相对 MLP 的提升（%）')
    axes[2].set_ylabel(r'$1 - L_{\mathrm{col}} / L_{\mathrm{ind}}$（%）')
    axes[2].legend(loc='best', fontsize=8)
    save(fig, args, 'init_sigma')


def plot_diversity(args) -> None:
    """⑦ 2x2 热力图：上排为性能，下排为多样性。"""
    rows = {
        (r['r_init'], r['batches'], r['head_init'], str(r['dropout'])): r
        for r in load(args.data / 'diversity_2x2_overall.csv')
        if r['r_init'] != ''
    }
    columns = [
        ('indep', 'tuned', '输出头独立初始化（默认）'),
        ('same', 'tuned', '输出头初始化相同'),
        ('indep', '0.0', 'dropout = 0（输出头独立）'),
    ]
    metrics = [
        ('improvement_mean_pct', '相对 MLP 的\n提升（%）', '{:+.2f}'),
        ('diversity_pct', '多样性\n' + r'$1 - L_{\mathrm{col}}/L_{\mathrm{ind}}$（%）', '{:.2f}'),
    ]
    cmap = LinearSegmentedColormap.from_list('blue', ['#eef5fd', '#257de0', '#0f3f78'])
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.0), layout='constrained')
    for i, (metric, metric_label, fmt) in enumerate(metrics):
        cells = {
            (head, dropout): [
                [rows[r, b, head, dropout][metric] for b in ('indep', 'shared')]
                for r in ('signs', 'ones')
            ]
            for head, dropout, _ in columns
        }
        values = [x for m in cells.values() for row in m for x in row]
        lo, hi = min(values), max(values)
        for j, (head, dropout, title) in enumerate(columns):
            ax = axes[i, j]
            image = ax.imshow(cells[head, dropout], cmap=cmap, vmin=lo, vmax=hi, aspect='auto')
            for a in range(2):
                for b in range(2):
                    v = cells[head, dropout][a][b]
                    dark = hi > lo and (v - lo) / (hi - lo) > 0.42
                    ax.text(b, a, fmt.format(v), ha='center', va='center', fontsize=11,
                            color='white' if dark else INK)  # fmt: skip
            ax.set_xticks([0, 1], ['独立批次', '共享批次'] if i == 1 else ['', ''])
            ax.set_yticks([0, 1], ['R 随机 ±1', 'R 全为 1'] if j == 0 else ['', ''])
            ax.set_xticks([0.5], minor=True)
            ax.set_yticks([0.5], minor=True)
            ax.grid(False)
            ax.grid(which='minor', color='white', lw=2)
            ax.tick_params(which='both', length=0, labelcolor=INK)
            ax.spines[:].set_visible(False)
            if i == 0:
                ax.set_title(title)
        bar = fig.colorbar(image, ax=axes[i], shrink=0.85, aspect=14)
        bar.set_label(metric_label)
        bar.outline.set_visible(False)
    fig.supxlabel('每格为 9 个数据集的平均，5 个种子', fontsize=8, color=INK_2)
    save(fig, args, 'diversity_2x2')


def plot_curves(args) -> None:
    """⑧ 训练曲线，对应论文图 5。对种子取平均。"""
    rows = load(args.data / 'curves.csv')
    datasets = [d for d in COMMON_9 if any(r['dataset'] == d for r in rows)]
    series = [
        # (k, 损失, 图例, 颜色)
        (1, 'collective', r'$k=1$', MLP_COLOR),
        (32, 'collective', r'$k=32$（集成）', BLUE),
        (32, 'individual', r'$k=32$（子模型平均）', ORANGE),
    ]
    data: dict = {}
    for r in rows:
        for part in ('train', 'test'):
            for name in ('individual', 'collective'):
                key = r['dataset'], r['k'], name, part
                data.setdefault(key, {}).setdefault(r['epoch'], []).append(r[f'{part}_{name}'])
    fig, axes = plt.subplots(
        2, len(datasets), figsize=(2.35 * len(datasets), 4.3), squeeze=False,
        layout='constrained',
    )  # fmt: skip
    for j, d in enumerate(datasets):
        top, bottom = axes[0, j], axes[1, j]
        for k, name, label, color in series:
            train, test = (
                {e: statistics.mean(v) for e, v in data[d, k, name, part].items()}
                for part in ('train', 'test')
            )
            epochs = sorted(train)
            y_train, y_test = [train[e] for e in epochs], [test[e] for e in epochs]
            top.plot(epochs, y_test, color=color, lw=1.6, label=label)
            top.plot(epochs, y_train, color=color, lw=1.2, ls=(0, (1.5, 1.5)))
            bottom.plot(y_train, y_test, color=color, marker='o', ms=2.6, lw=0, label=label)
        top.set_title(d)
        top.set_xlabel('训练轮数')
        bottom.set_xlabel('训练损失（训练方向 →）')
        bottom.invert_xaxis()
        top.set_ylim(bottom=0)
    axes[0, 0].set_ylabel('损失')
    axes[1, 0].set_ylabel('测试损失')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles += [
        plt.Line2D([], [], color=INK, lw=1.6),
        plt.Line2D([], [], color=INK, lw=1.2, ls=(0, (1.5, 1.5))),
    ]
    fig.legend(handles, [*labels, '测试集', '训练集'], loc='outside upper center', ncols=5)
    save(fig, args, 'training_curves')


def plot_dead_neurons(args) -> None:
    """⑧ 每个数据集上 k=1 与 k=32 的死神经元比例。"""
    rows = load(args.data / 'dead_neurons.csv')

    def mean(d: str, k: int) -> None | float:
        x = [r['dead_ratio'] for r in rows if (r['dataset'], r['k']) == (d, k)]
        return statistics.mean(x) if x else None

    pairs = {d: (mean(d, 1), mean(d, 32)) for d in COMMON_9}
    pairs = {d: x for d, x in pairs.items() if None not in x}
    order = sorted(pairs, key=lambda d: -pairs[d][0])
    average = tuple(statistics.mean(x[i] for x in pairs.values()) for i in (0, 1))
    items = [*((d, pairs[d]) for d in order), ('平均', average)]
    fig, ax = plt.subplots(figsize=(5.4, 0.29 * len(items) + 0.9))
    for y, (_, (a, b)) in enumerate(items):
        ax.plot([a, b], [y, y], color=NEUTRAL, lw=1.4, zorder=2)
        for x, color, marker, label in [
            (a, MLP_COLOR, 'o', r'$k=1$'), (b, BLUE, 's', r'$k=32$')
        ]:  # fmt: skip
            ax.scatter(x, y, s=46, color=color, marker=marker, edgecolor='white', lw=1,
                       zorder=3, label=label if y == 0 else None)  # fmt: skip
    ax.axhline(len(items) - 1.5, color=NEUTRAL, lw=0.8)
    ax.set_yticks(range(len(items)), [x[0] for x in items])
    ax.tick_params(axis='y', length=0, labelcolor=INK)
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('死神经元比例')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1), ncols=2)
    save(fig, args, 'dead_neurons')


def plot_lr_batch(args) -> None:
    """⑨ 最优学习率与等效批大小 k * B 的关系。竖线为与最优值相差 1 个标准差以内的范围。"""
    rows = load(args.data / 'lr_batch_best.csv')
    datasets = [d for d in COMMON_9 if any(r['dataset'] == d for r in rows)]
    styles = [
        ('mlp', 1, 'MLP', MLP_COLOR, 'o'),
        ('tabm', 1, r'TabM $k=1$', '#8fbdf0', '^'),
        ('tabm', 8, r'TabM $k=8$', BLUE, 's'),
        ('tabm', 32, r'TabM $k=32$', '#0f3f78', 'D'),
    ]
    fig, axes = plt.subplots(
        1, len(datasets), figsize=(2.3 * len(datasets), 2.7), sharey=True, squeeze=False,
        layout='constrained',
    )  # fmt: skip
    ticks = [1, 8, 32, 256]
    for ax, d in zip(axes[0], datasets):
        for i, (model, k, label, color, marker) in enumerate(styles):
            group = sorted(
                (r for r in rows if (r['dataset'], r['model'], r['k']) == (d, model, k)),
                key=lambda r: r['batch_multiplier'],
            )
            x = [r['k'] * r['batch_multiplier'] * 1.12 ** (i - 1.5) for r in group]
            ax.vlines(x, [r['lr_near_best_min'] for r in group],
                      [r['lr_near_best_max'] for r in group], color=color, lw=1.2, alpha=0.6)  # fmt: skip
            ax.plot(x, [r['lr'] for r in group], color=color, marker=marker, mec='white',
                    mew=0.8, lw=1.2, label=label)  # fmt: skip
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([f'{x}B' for x in ticks])
        ax.set_ylim(8e-5, 2.5e-2)  # 学习率网格的范围
        ax.yaxis.set_major_locator(FixedLocator([1e-4, 3e-4, 1e-3, 3e-3, 1e-2]))
        ax.yaxis.set_major_formatter(lambda x, _: f'{x:.0e}'.replace('e-0', 'e-'))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_title(d)
        ax.set_xlabel(r'等效批大小 $k \times$ 批大小')
    axes[0, 0].set_ylabel('验证集最优学习率')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside upper center', ncols=4)
    save(fig, args, 'lr_batch')


PLOTS = {
    'ablation': (plot_ablation, 'ablation.csv'),
    'init_sigma': (plot_init_sigma, 'init_sigma_overall.csv'),
    'diversity_2x2': (plot_diversity, 'diversity_2x2_overall.csv'),
    'training_curves': (plot_curves, 'curves.csv'),
    'dead_neurons': (plot_dead_neurons, 'dead_neurons.csv'),
    'lr_batch': (plot_lr_batch, 'lr_batch_best.csv'),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--only', nargs='+', choices=list(PLOTS))
    parser.add_argument('--data', type=Path, default=Path('../results/C'))
    args = parser.parse_args()
    setup_style()
    for name in args.only or PLOTS:
        function, source = PLOTS[name]
        if (args.data / source).exists():
            function(args)
        else:
            print(f'跳过 {name}：没有 {source}')


if __name__ == '__main__':
    main()
