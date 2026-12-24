"""画“用 D 挑选要标注的样本”的图。数据来自 analyze_label.py 的输出。

python results/E/scripts/plot_label.py --data results/E/label --out results/E/figures

label_map.png      加州数据集：D（不用标签）与真实误差（要用标签）的地理分布
label_curve.png    标注量曲线，4 个数据集平均，相对使用全部标签的 TabM
label_curves.png   同上，每个数据集一张小图
label_saving.png   达到按 D 选 4000 条时的误差，随机选需要多少条
label_decile.png   随机多加 1000 条标签，误差的下降来自 D 大的样本还是 D 小的样本
label_where.png    20 个数据集：没标签与有标签样本的 D 之比，与多加标签、按 D 选的效果
label_picks.png    几种选法加到 2000 条标签时，相对随机选的变化
label_unlabeled.png  不加标签只减小 D，与随机加标签相比，D 和误差各下降多少
label_why.png      训练时有没有 D，对“按 D 选”的影响
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

TEXT, MUTED, GRID = '#191919', '#666666', '#e4e4e4'
BLUE, ORANGE, GRAY = '#257de0', '#f47230', '#9aa3ad'
DASH = (0, (6, 4))
RAMP = LinearSegmentedColormap.from_list(
    'blue', ['#e3effd', '#b6d5f8', '#84b9f3', '#519ced', '#2370cd', '#0e3d7e']
)
plt.rcParams.update(
    {
        'font.sans-serif': ['Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei'],
        'axes.unicode_minus': False,
        'mathtext.fontset': 'stix',
        'font.size': 13,
        'text.color': TEXT,
        'axes.labelcolor': MUTED,
        'xtick.color': MUTED,
        'ytick.color': MUTED,
        'axes.edgecolor': GRID,
        'savefig.dpi': 200,
    }
)
CITIES = {  # 文字的位置和对齐方式，避开数据点
    '旧金山': (-122.95, 37.6, 'right'),
    '洛杉矶': (-119.0, 33.45, 'right'),
    '圣迭戈': (-117.6, 32.65, 'right'),
    '弗雷斯诺': (-118.95, 37.0, 'left'),
}


def save(fig: plt.Figure, path: Path) -> None:
    """同时保存 .png（给 PPT）和 .pdf（给 LaTeX）。"""
    for suffix in ('.png', '.pdf'):
        fig.savefig(path.with_suffix(suffix))


def read(path: Path) -> dict[str, np.ndarray]:
    with path.open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def rank(x: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(x)) / (len(x) - 1)


MAIN = {
    'california': 'california',
    'house': 'house',
    'diamond': 'diamond',
    'regression-num-medium-0-superconduct': 'superconduct',
}
CHINESE = {
    'california': '加州房价',
    'house': '美国房价',
    'diamond': '钻石价格',
    'superconduct': '超导温度',
}
SEEDS = range(5, 10)


def load_runs(path: Path) -> dict[tuple[str, str, int], dict[str, float]]:
    with path.open(encoding='utf-8') as f:
        return {
            (r['arm'], r['dataset'], int(r['seed'])): {
                k: float(v) for k, v in r.items() if k not in ('arm', 'dataset') and v
            }
            for r in csv.DictReader(f)
        }


def values(runs: dict, arm: str, dataset: str, key: str = 'test_rmse') -> np.ndarray:
    return np.array([runs[arm, dataset, s][key] for s in SEEDS])


def clean(ax: plt.Axes, grid: str = 'y') -> None:
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def curve(runs: dict, prefix: str, dataset: str) -> tuple[np.ndarray, np.ndarray]:
    """标签数，以及测试 RMSE 比使用全部标签的 TabM 高百分之多少（同种子配对后平均）。"""
    names = {a for a, d, _ in runs if d == dataset and a.startswith(prefix + '-')}
    points = sorted((int(a.rsplit('-', 1)[1]), a) for a in names)
    points = [(1000, 'start'), *points]
    full = values(runs, 'full', dataset)
    return (
        np.array([n for n, _ in points]),
        np.array([100 * (values(runs, a, dataset) / full - 1).mean() for _, a in points]),
    )


def note(ax: plt.Axes, x: float, y: float, text: str, offset: tuple, **kwargs) -> None:
    ax.annotate(text, (x, y), xytext=offset, textcoords='offset points', **kwargs)


def percent(value: float, _=None) -> str:
    return f'{value:+.0f}%' if value else '0'


def plot_curve(runs: dict, out: Path) -> None:
    counts = np.array([1000, 2000, 3000, 4000, 6000, 8000])
    fig, ax = plt.subplots(figsize=(9.6, 5.6), constrained_layout=True)
    ax.plot(counts[[0, -1]], [0, 0], color=MUTED, linewidth=1.5, linestyle=DASH)
    note(ax, 1000, 0, '使用全部标签（10000 到 34521 条）', (0, -8), va='top',
         fontsize=13, color=MUTED)  # fmt: skip
    for prefix, color, name in (('random', ORANGE, '随机选'), ('d', BLUE, '按 $D$ 选')):
        mean = []
        for dataset in MAIN:
            n, y = curve(runs, prefix, dataset)
            mean.append(y[np.isin(n, counts)])
        mean = np.mean(mean, 0)
        ax.plot(counts, mean, color=color, linewidth=2.5, marker='o', markersize=9,
                markeredgecolor='white', markeredgewidth=1.5)  # fmt: skip
        note(ax, counts[-1], mean[-1], name, (14, 0), va='center', fontsize=16)
        for i in (3, 5):  # 只注明 4000 条和 8000 条
            below = prefix == 'd' and i == 3
            note(ax, counts[i], mean[i], f'{mean[i]:.1f}%', (0, -21 if below else 11),
                 ha='center', fontsize=13.5)  # fmt: skip
    ax.set_xticks(counts, [str(x) for x in counts])
    ax.set_xlim(700, 9100)
    ax.set_ylim(-3.5, None)
    ax.yaxis.set_major_formatter(lambda v, _: f'{v:.0f}%')
    ax.set_xlabel('有标签的训练样本数')
    ax.set_title('测试误差比使用全部标签时高多少（RMSE，4 个数据集平均）', fontsize=16,
                 loc='left', pad=14)  # fmt: skip
    clean(ax)
    save(fig, out / 'label_curve.png')
    plt.close(fig)


def plot_curves(runs: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.8), constrained_layout=True)
    for ax, (dataset, title) in zip(axes, MAIN.items()):
        n_full = int(runs['full', dataset, SEEDS[0]]['n_labels'])
        for prefix, color, name in (('random', ORANGE, '随机选'), ('d', BLUE, '按 $D$ 选')):
            n, y = curve(runs, prefix, dataset)
            ax.plot(n, y, color=color, linewidth=2.2, marker='o', markersize=7,
                    markeredgecolor='white', markeredgewidth=1.2, label=name)  # fmt: skip
        ax.axhline(0, color=MUTED, linewidth=1.5, linestyle=DASH, label='使用全部标签')
        ax.set_title(f'{title}（全部标签 {n_full} 条）', fontsize=14, loc='left')
        ax.set_xscale('log')
        ticks = [1000, 2000, 4000, 8000] + ([24000] if n_full > 20000 else [])
        ax.set_xticks(ticks, [str(x) for x in ticks])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.yaxis.set_major_formatter(lambda v, _: f'{v:.0f}%')
        clean(ax)
    axes[0].legend(frameon=False, fontsize=13)
    fig.suptitle('测试误差（RMSE）比使用全部标签时高多少', x=0.004, ha='left', fontsize=16)
    fig.supxlabel('有标签的训练样本数', fontsize=13, color=MUTED)
    save(fig, out / 'label_curves.png')
    plt.close(fig)


def plot_saving(path: Path, out: Path, n: int = 4000) -> None:
    with path.open(encoding='utf-8') as f:
        need = {
            MAIN[r['dataset']]: float(r['random_needs'])
            for r in csv.DictReader(f)
            if int(r['n_labels']) == n
        }
    need = dict(sorted(need.items(), key=lambda x: -x[1]))
    fig, ax = plt.subplots(figsize=(9.6, 5.2), constrained_layout=True)
    y = np.arange(len(need))
    for shift, color, name, counts in (
        (-0.2, ORANGE, '随机选', list(need.values())),
        (0.2, BLUE, '按 $D$ 选', [n] * len(need)),
    ):
        ax.barh(y + shift, counts, height=0.37, color=color, label=name)
        for i, v in enumerate(counts):
            note(ax, v, i + shift, f'{round(v, -2):.0f} 条', (7, 0), va='center',
                 fontsize=13.5)  # fmt: skip
    ax.set_yticks(y, [f'{CHINESE[d]}\n{d}' for d in need], fontsize=14, color=TEXT)
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_xlim(0, max(need.values()) * 1.13)
    ax.legend(frameon=False, fontsize=14, loc='lower right')
    ax.set_title('达到同样的误差，需要多少条标签', fontsize=17, loc='left', pad=14)
    ax.set_xlabel('随机选需要的条数由误差曲线插值得到', loc='left', fontsize=12)
    ax.spines[['top', 'right', 'bottom']].set_visible(False)
    ax.tick_params(length=0)
    save(fig, out / 'label_saving.png')
    plt.close(fig)


def plot_decile(path: Path, out: Path) -> None:
    total = {(d, i): np.zeros(2) for d in MAIN for i in range(1, 11)}
    with path.open(encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['arm'] == 'random-2000' and r['dataset'] in MAIN:
                total[r['dataset'], int(r['decile'])] += float(r['before']), float(r['after'])
    share = []
    for d in MAIN:
        drop = np.array([total[d, i] @ (1, -1) for i in range(1, 11)])
        share.append(100 * drop / drop.sum())
    print('D 最大的 10% 样本占误差下降量：', {d: round(x[-1], 1) for d, x in zip(MAIN.values(), share)})
    share = np.mean(share, 0)
    fig, ax = plt.subplots(figsize=(9.6, 5.2), constrained_layout=True)
    ax.bar(range(1, 11), share, width=0.72, color=['#b9c0c8'] * 9 + [BLUE])
    for i in (8, 9):
        note(ax, i + 1, share[i], f'{share[i]:.0f}%', (0, 5), ha='center', fontsize=15)
    ax.set_xticks([1, 10], ['$D$ 最小的 10%', '$D$ 最大的 10%'], fontsize=14, color=TEXT)
    ax.set_xlabel('测试样本按起点模型的 $D$ 从小到大分成 10 组', fontsize=13)
    ax.yaxis.set_major_formatter(lambda v, _: f'{v:.0f}%')
    ax.set_title('随机多加 1000 条标签，误差的下降来自哪些样本（4 个数据集平均）', fontsize=16,
                 loc='left', pad=14)  # fmt: skip
    clean(ax)
    save(fig, out / 'label_decile.png')
    plt.close(fig)


def plot_where(runs: dict, out: Path) -> None:
    limit = 8  # isolet 的比值约为 600，画在右端并注明
    datasets = list(dict.fromkeys(d for _, d, _ in runs))
    ratio = np.array([
        (values(runs, 'start', d, 'd_pool') / values(runs, 'start', d, 'd_train')).mean()
        for d in datasets
    ])  # fmt: skip
    x, large = np.minimum(ratio, limit), ratio > 1.5
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), constrained_layout=True)
    for ax, (arm, base), title, offsets in (
        (
            axes[0], ('random-2000', 'start'), '随机多加 1000 条标签，误差的变化',
            {'pol': (0, 11), 'isolet': (4, 11), 'Brazilian_houses': (0, -23), 'year': (0, -23)},
        ),
        (
            axes[1], ('d-2000', 'random-2000'), '同样 2000 条标签，按 $D$ 选比随机选的变化',
            {'pol': (0, 11), 'isolet': (4, 11), 'Brazilian_houses': (12, -2), 'year': (0, 10)},
        ),
    ):  # fmt: skip
        y = np.array([
            100 * (values(runs, arm, d) / values(runs, base, d) - 1).mean() for d in datasets
        ])  # fmt: skip
        ax.axhline(0, color=MUTED, linewidth=1.5, linestyle=DASH)
        for mask, color, name in (
            (large, BLUE, f'比值大于 1.5（{large.sum()} 个数据集）'),
            (~large, GRAY, f'比值小于 1.5（{(~large).sum()} 个数据集）'),
        ):
            ax.scatter(x[mask], y[mask], s=110, color=color, edgecolors='white',
                       linewidths=1.5, zorder=3, label=name)  # fmt: skip
        for i, dataset in enumerate(datasets):
            name = dataset.rsplit('-', 1)[-1]
            if name in offsets:
                text = name + (f'（{ratio[i]:.0f}）' if ratio[i] > limit else '')
                ha = 'left' if offsets[name][0] == 12 else 'center'
                note(ax, x[i], y[i], text, offsets[name], ha=ha, fontsize=12)
        ax.set_xscale('log')
        ax.set_xticks([1, 1.5, 2, 3, 5, limit], ['1', '1.5', '2', '3', '5', '更大'])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xlim(0.9, 10)
        ax.yaxis.set_major_formatter(percent)
        ax.set_title(title, fontsize=15, loc='left', pad=12)
        clean(ax)
    axes[1].legend(frameon=False, fontsize=13, loc='lower left')
    fig.supxlabel('没标签样本的 $D$ ÷ 有标签样本的 $D$', fontsize=14, color=MUTED)
    save(fig, out / 'label_where.png')
    plt.close(fig)


def plot_picks(runs: dict, out: Path) -> None:
    arms = {
        'd-2000': '$D$ 最大',
        'no-d-2000': '$D$ 最大，但训练时去掉 $D$',
        'cover-2000': '特征上离已有标签最远',
        'value-2000': '预测值最大',
        'error-2000': '真实误差最大（需要标签）',
    }
    change = [
        np.mean([
            100 * (values(runs, a, d) / values(runs, 'random-2000', d) - 1).mean()
            for d in MAIN
        ])
        for a in arms
    ]  # fmt: skip
    fig, ax = plt.subplots(figsize=(9.6, 4.6), constrained_layout=True)
    y = np.arange(len(arms))
    ax.barh(y, change, height=0.5, color=[BLUE] + ['#b9c0c8'] * (len(arms) - 1))
    for i, v in enumerate(change):
        note(ax, v, i, f'{v:+.1f}%', (7 if v > 0 else -7, 0), va='center',
             ha='left' if v > 0 else 'right', fontsize=14)  # fmt: skip
    ax.axvline(0, color=MUTED, linewidth=1.2)
    ax.text(0, -0.52, '随机选', ha='center', va='bottom', fontsize=13, color=MUTED)
    ax.set_yticks(y, list(arms.values()), fontsize=14, color=TEXT)
    ax.set_ylim(len(arms) - 0.5, -0.5)
    ax.set_xlim(min(change) - 1.6, max(change) + 1.6)
    ax.set_xticks([])
    fig.suptitle('同样 2000 条标签，误差比随机选高或低多少（4 个数据集平均）', x=0.01,
                 ha='left', fontsize=16)  # fmt: skip
    ax.spines[['top', 'right', 'left', 'bottom']].set_visible(False)
    ax.tick_params(length=0)
    save(fig, out / 'label_picks.png')
    plt.close(fig)


def plot_map(data: dict[str, np.ndarray], out: Path) -> None:
    """每个六边形是该处样本的平均值，再换成在所有位置中的排名，两张图用同一把尺子。"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.2), constrained_layout=True)
    x, y = data['longitude'], data['latitude']
    for ax, values, title, note in (
        (axes[0], data['sqrt_d'], '子模型的分歧 $D$', '不需要标签'),
        (axes[1], data['error'], '真实的预测误差', '要知道真实房价才能算'),
    ):
        cells = ax.hexbin(
            x, y, C=values, gridsize=42, mincnt=3, cmap=RAMP, linewidths=0.6,
            edgecolors='white',
        )  # fmt: skip
        cells.set_array(rank(np.asarray(cells.get_array())))
        cells.set_clim(0, 1)
        ax.set_title(title, fontsize=17, loc='left', pad=26)
        ax.text(0, 1.015, note, transform=ax.transAxes, fontsize=12.5, color=MUTED)
    bar = fig.colorbar(cells, ax=axes[:2], shrink=0.6, aspect=28, pad=0.01)
    bar.set_ticks([0.02, 0.98], labels=['小', '大'])
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)

    ax, picked = axes[2], data['picked_by_d'] == 1
    ax.scatter(x, y, s=3, c='#d9d9d9', linewidths=0)
    ax.scatter(x[picked], y[picked], s=9, c=ORANGE, linewidths=0)
    ax.set_title('$D$ 最大的 1000 个样本', fontsize=17, loc='left', pad=26)
    ax.text(
        0, 1.015, '灰色是其余没有标签的样本', transform=ax.transAxes, fontsize=12.5, color=MUTED
    )  # fmt: skip
    for ax in axes:
        for name, (lon, lat, side) in CITIES.items():
            ax.text(lon, lat, name, ha=side, va='center', fontsize=11.5, color=TEXT)
        ax.set_aspect(1 / np.cos(np.deg2rad(37)))
        ax.set_xlim(-125.6, -113.9)
        ax.set_ylim(32.2, 42.3)
        ax.axis('off')
    save(fig, out / 'label_map.png')
    plt.close(fig)


def plot_pair(panels: tuple, title: str, foot: str, path: Path) -> None:
    """左右两幅柱状图。柱子是 4 个数据集的平均，旁边的圆点是各个数据集。"""
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.2), constrained_layout=True)
    fig.get_layout_engine().set(h_pad=0.09)
    for ax, (subtitle, bars, form) in zip(axes, panels):
        low = min(min(x[2]) for x in bars)
        high = max(max(x[2]) for x in bars)
        for i, (_, color, points) in enumerate(bars):
            mean = np.mean(points)
            ax.bar(i - 0.1, mean, width=0.42, color=color)
            note(ax, i - 0.1, mean, form.format(mean), (0, 6), ha='center', fontsize=19)
            ax.scatter([i + 0.2] * len(points), points, s=42, zorder=3, color='white',
                       edgecolor=MUTED, linewidth=1.4)  # fmt: skip
        ax.set_ylim(low - 0.06 * high if low < 0 else 0, 1.12 * high)
        ax.axhline(0, color=MUTED, linewidth=1.2)
        ax.set_xlim(-0.45, 1.45)
        ax.set_xticks(range(2), [x[0] for x in bars], fontsize=14, color=TEXT)
        ax.set_yticks([])
        ax.set_title(subtitle, fontsize=15, loc='left', color=TEXT)
        ax.spines[['top', 'right', 'left', 'bottom']].set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle(title, x=0.004, ha='left', fontsize=17)
    fig.supxlabel(foot, x=0.004, ha='left', fontsize=12, color=MUTED)
    save(fig, path)
    plt.close(fig)


def plot_unlabeled(path: Path, out: Path) -> None:
    drop = {}
    with path.open(encoding='utf-8') as f:
        for r in csv.DictReader(f):
            for key in ('d_test', 'test_rmse'):
                change = 100 * (1 - float(r[key]) / float(r['base_' + key]))
                drop.setdefault((r['method'], key, r['dataset']), []).append(change)
    bars = {
        key: [
            (label, color, [np.mean(drop[method, key, d]) for d in MAIN.values()])
            for method, label, color in (
                ('joint-4', '不加标签，减小\n没标签样本的 $D$', '#b9c0c8'),
                # 与 joint-4 同为种子 0 到 4
                ('pilot-random-2000', '随机选 1000 条\n加标签', ORANGE),
            )
        ]
        for key in ('d_test', 'test_rmse')
    }
    plot_pair(
        (
            ('$D$ 下降了多少', bars['d_test'], '{:.0f}%'),
            ('测试误差下降了多少', bars['test_rmse'], '{:.1f}%'),
        ),
        '从 1000 条标签出发，$D$ 和测试误差各下降多少',
        '柱子是 4 个数据集的平均，圆点是各个数据集',
        out / 'label_unlabeled.png',
    )


def plot_why(runs: dict, out: Path) -> None:
    ratio, better = [], []
    for start, pick, label, color in (
        ('start', 'd-2000', '官方训练', BLUE),
        ('start-no-d', 'no-d-2000', '训练时去掉 $D$', '#b9c0c8'),
    ):
        ratio.append((label, color, [
            (values(runs, start, d, 'd_pool') / values(runs, start, d, 'd_train')).mean()
            for d in MAIN
        ]))  # fmt: skip
        better.append((label, color, [
            100 * (1 - values(runs, pick, d) / values(runs, 'random-2000', d)).mean()
            for d in MAIN
        ]))  # fmt: skip
    print('没标签样本的 D ÷ 有标签样本的 D：', [np.round(x[2], 2).tolist() for x in ratio])
    print('按 D 选比随机选低 %：', [np.round(x[2], 2).tolist() for x in better])
    plot_pair(
        (
            ('没标签样本的 $D$ 是有标签样本的几倍', ratio, '{:.2f} 倍'),
            ('按 $D$ 选，误差比随机选低多少', better, '{:.1f}%'),
        ),
        '训练时有没有 $D$，对“按 $D$ 选样本”的影响',
        '柱子是 4 个数据集的平均，圆点是各个数据集；右图零线以下表示比随机选差',
        out / 'label_why.png',
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plot_map(read(args.data / 'california_map.csv'), args.out)
    runs = load_runs(args.data / 'runs.csv')
    plot_curve(runs, args.out)
    plot_curves(runs, args.out)
    plot_saving(args.data / 'saving.csv', args.out)
    plot_decile(args.data / 'deciles.csv', args.out)
    plot_where(runs, args.out)
    plot_picks(runs, args.out)
    plot_unlabeled(args.data / 'unlabeled.csv', args.out)
    plot_why(runs, args.out)


if __name__ == '__main__':
    main()
