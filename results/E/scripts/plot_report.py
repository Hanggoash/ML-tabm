"""画汇报用的图，数据来自 analyze_label.py 和 analyze_unlabeled.py 的输出。

python results/E/scripts/plot_report.py --data results/E/label --out results/E/figures

label_saving     (a) california 的误差曲线  (b) 达到相同 RMSE 所需的训练样本数
label_why        筛选模型用官方损失训练或去掉 D 训练：(a) D 的比值  (b) RMSE 比随机选择低多少
label_unlabeled  只减小候选样本的 D，与随机增加 1000 个有标签样本：RMSE 的降幅
error_by_d       测试样本按 D 从小到大分 10 组，各组的误差
label_result     随机选择与按 D 选择：(a) 不同标签数下的平均 RMSE 降幅  (b) 同样误差所需的标签数
label_datasets   4000 个标签时，20 个回归数据集上按 D 选择相对随机选择的 RMSE 降幅
label_need       达到同样误差所需的标签数，即 label_result 的 (b)，单独成图
d_ratio          候选样本与训练样本的平均 D 之比，保留 D 训练与去掉 D 训练
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.patheffects import withStroke  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

INK, INK_2, GRID = '#191919', '#595959', '#e8e8e8'
BLUE, GRAY, RED, TEAL = '#2b6cb0', '#8a8f98', '#cf6a4a', '#2a8c82'
CHINESE = {
    'california': '加州房价',
    'house': '美国房价',
    'diamond': '钻石价格',
    'superconduct': '超导温度',
}
SUPERCONDUCT = 'regression-num-medium-0-superconduct'
DATASETS = {
    'california': 'california',
    'house': 'house',
    'diamond': 'diamond',
    SUPERCONDUCT: 'superconduct',
}
SEEDS = range(5, 10)
WIDTH = 7.2  # 英寸，与报告的版心相近

CJK = next(
    x for x in ('Microsoft YaHei', 'Noto Sans CJK SC', 'Heiti TC', 'SimHei')
    if x in font_manager.get_font_names()
)
plt.rcParams.update({
    'font.family': ['Arial', CJK],
    'mathtext.fontset': 'cm', 'pdf.fonttype': 42,
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9.5, 'legend.fontsize': 9,
    'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
    'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK_2, 'ytick.color': INK_2,
    'xtick.labelcolor': INK, 'ytick.labelcolor': INK, 'axes.edgecolor': INK_2,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.8,
    'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
    'xtick.major.size': 3, 'ytick.major.size': 3,
    'grid.color': GRID, 'grid.linewidth': 0.7, 'axes.axisbelow': True,
    'legend.frameon': False, 'legend.handlelength': 1.6, 'savefig.dpi': 300,
})  # fmt: skip


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def save(fig: plt.Figure, out: Path, name: str, cjk: str = CJK) -> None:
    # 含公式的文字只会用第一个字体，这里换成中文字体
    for text in fig.findobj(matplotlib.text.Text):
        if '$' in text.get_text():
            text.set_fontfamily(cjk)
    for suffix in ('pdf', 'png'):
        fig.savefig(out / f'{name}.{suffix}')
    plt.close(fig)


def title(ax: plt.Axes, text: str) -> None:
    ax.set_title(text, loc='left', pad=8)


def plot_saving(runs: dict, need: dict[str, float], out: Path, n: int = 4000) -> None:
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(WIDTH, 3.2), layout='constrained', width_ratios=[1.12, 1]
    )
    fig.get_layout_engine().set(wspace=0.06)

    def points(prefix: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        arms = {a for a, d, _ in runs if d == 'california' and a.startswith(prefix + '-')}
        arms = [(1000, 'start'), *sorted((int(a.rsplit('-', 1)[1]), a) for a in arms)]
        y = np.array([[runs[a, 'california', s]['test_rmse'] for s in SEEDS] for _, a in arms])
        return np.array([x for x, _ in arms]), y.mean(1), y.std(1, ddof=1)

    for prefix, color, marker, name in (
        ('random', GRAY, 's', '随机选择'),
        ('d', BLUE, 'o', '按 $D$ 筛选'),
    ):
        x, mean, std = points(prefix)
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.16, linewidth=0)
        ax.plot(x, mean, color=color, marker=marker, markersize=4.5, linewidth=1.6, label=name)
        if prefix == 'd':
            target = mean[list(x).index(n)]
    full = np.mean([runs['full', 'california', s]['test_rmse'] for s in SEEDS])
    ax.axhline(full, color=INK_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(960, full - 0.003, f'全部 13209 个样本：{full:.4f}', va='top', fontsize=8.5,
            color=INK_2)  # fmt: skip
    # 在同一 RMSE 处读出两种方式所需的样本数
    m, bottom, dots = need['california'], 0.43, {'color': INK, 'linewidth': 0.9, 'linestyle': ':'}
    ax.plot([900, n], [target, target], **dots)
    ax.plot([n, n], [bottom, target], **dots)
    ax.plot([m, m], [bottom, target], **dots)
    ax.annotate('', (m, target), (n, target),
                arrowprops={'arrowstyle': '->', 'color': INK, 'linewidth': 1.1,
                            'shrinkA': 3, 'shrinkB': 0})  # fmt: skip
    ax.text(960, target + 0.002, f'RMSE = {target:.4f}', va='bottom', fontsize=8.5)
    ax.text(m * 1.03, bottom + 0.002, f'{round(m, -2):.0f}', va='bottom', fontsize=8.5)
    ax.set_xscale('log')
    ax.set_xticks([1000, 2000, 4000, 8000], ['1000', '2000', '4000', '8000'])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlim(900, 11000)
    ax.set_ylim(bottom, 0.6)
    ax.yaxis.set_major_locator(MultipleLocator(0.04))
    ax.grid(axis='y')
    ax.set_xlabel('有标签的训练样本数')
    ax.set_ylabel('测试 RMSE（10 万美元）')
    fig.legend(*ax.get_legend_handles_labels(), loc='outside upper center', ncols=2)
    title(ax, '(a) 加州房价')

    order = sorted(need, key=need.get, reverse=True)
    for i, d in enumerate(order):
        bx.plot([n, need[d]], [i, i], color='#c9ccd1', linewidth=2.2, zorder=1)
        bx.scatter(n, i, s=38, color=BLUE, zorder=2)
        bx.scatter(need[d], i, s=34, color=GRAY, marker='s', zorder=2)
        bx.annotate(f'{round(need[d], -2):.0f}', (need[d], i), (7, 0),
                    textcoords='offset points', va='center')  # fmt: skip
        bx.annotate(f'减少 {100 * (1 - n / need[d]):.0f}%', ((n + need[d]) / 2, i), (0, 8),
                    textcoords='offset points', ha='center', color=BLUE, fontsize=8.5)  # fmt: skip
    bx.set_yticks(range(len(order)), [f'{CHINESE[d]}\n{d}' for d in order])
    bx.set_ylim(len(order) - 0.5, -0.6)
    bx.set_xlim(2000, 19500)
    bx.set_xticks([4000, 8000, 12000, 16000])
    bx.grid(axis='x')
    bx.tick_params(axis='y', length=0)
    bx.spines['left'].set_visible(False)
    bx.set_xlabel('达到相同 RMSE 所需的训练样本数')
    title(bx, '(b) 四个数据集')
    save(fig, out, 'label_saving')


def grouped(ax: plt.Axes, groups: list[tuple], form) -> None:
    """每个数据集一组柱子（5 个种子的平均）并标出数值；最右一组是 4 个数据集的平均。"""
    x, gap = np.array([0, 1, 2, 3, 4.35]), np.array([0.42] * 4 + [0.6])
    for i, (name, color, values) in enumerate(groups):  # values: 数据集 × 种子
        mean = values.mean(1)
        height, at = np.append(mean, mean.mean()), x + (i - 0.5) * gap
        ax.bar(at, height, width=0.38, color=color, label=name)
        for j, (u, v) in enumerate(zip(at, height)):
            ax.annotate(form(v), (u, v), (0, 2 if v >= 0 else -2), textcoords='offset points',
                        ha='center', va='bottom' if v >= 0 else 'top',
                        fontsize=9 if j == 4 else 8,
                        fontweight='bold' if j == 4 else 'normal',
                        path_effects=[withStroke(linewidth=2.5, foreground='white')])  # fmt: skip
    ax.axvline(3.65, color='#c9ccd1', linewidth=0.8)
    ax.set_xticks(x, [*CHINESE.values(), '平均'])
    ax.tick_params(axis='x', length=0)
    ax.grid(axis='y')
    ax.margins(y=0.1)


def percent(v: float) -> str:
    return f'{v:.1f}%'.replace('-', '\N{MINUS SIGN}')


def plot_why(runs: dict, out: Path) -> None:
    def get(arm: str, key: str) -> np.ndarray:
        return np.array([[runs[arm, d, s][key] for s in SEEDS] for d in DATASETS])

    ratio, change = [], []
    for start, pick, name, color in (
        ('start', 'd-2000', '筛选模型用官方损失训练', BLUE),
        ('start-no-d', 'no-d-2000', '筛选模型训练时去掉 $D$', RED),
    ):
        ratio.append((name, color, get(start, 'd_pool') / get(start, 'd_train')))
        rmse = get(pick, 'test_rmse') / get('random-2000', 'test_rmse')
        change.append((name, color, 100 * (1 - rmse)))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDTH, 3.2), layout='constrained')
    fig.get_layout_engine().set(wspace=0.06)
    grouped(ax, ratio, lambda v: f'{v:.2f}')
    grouped(bx, change, lambda v: percent(v)[:-1])  # 单位写在纵轴上
    ax.set_ylabel('候选样本 / 训练样本')
    bx.set_ylabel('RMSE 比随机选择低多少（%）')
    title(ax, '(a) 平均 $D$ 之比')
    title(bx, '(b) 测试误差的降幅（2000 个训练样本）')
    fig.legend(*ax.get_legend_handles_labels(), loc='outside upper center', ncols=2)
    ax.axhline(1, color=INK_2, linewidth=1, linestyle=(0, (4, 3)), zorder=1.5)
    bx.axhline(0, color=INK_2, linewidth=0.8)
    bx.spines['bottom'].set_visible(False)
    bx.yaxis.set_major_locator(MultipleLocator(4))
    save(fig, out, 'label_why')
    for x in (ratio, change):
        print([np.round(v.mean(1), 2).tolist() for _, _, v in x])


def plot_unlabeled(path: Path, out: Path) -> None:
    data = {(r['method'], r['dataset'], int(r['seed'])): r for r in rows(path)}

    def drop(method: str, key: str) -> np.ndarray:
        return np.array([
            [100 * (1 - float(r[key]) / float(r['base_' + key]))
             for r in (data[method, d, s] for s in range(5))]
            for d in DATASETS.values()
        ])  # fmt: skip

    fig, ax = plt.subplots(figsize=(5.6, 3.2), layout='constrained')
    grouped(ax, [
        ('只减小候选样本的 $D$', TEAL, drop('joint-4', 'test_rmse')),
        ('随机增加 1000 个有标签样本', GRAY, drop('pilot-random-2000', 'test_rmse')),
    ], percent)  # fmt: skip
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.spines['bottom'].set_visible(False)
    ax.set_ylabel('测试 RMSE 的降幅（%）')
    title(ax, '与只用 1000 个有标签样本训练相比')
    fig.legend(*ax.get_legend_handles_labels(), loc='outside upper center', ncols=2)
    save(fig, out, 'label_unlabeled')
    for m in ('joint-4', 'pilot-random-2000'):
        print(m, [np.round(drop(m, k).mean(1), 2).tolist() for k in ('d_test', 'test_rmse')])


def plot_error_by_d(path: Path, out: Path) -> None:
    """测试样本按 D 从小到大分 10 组，画各组 RMSE 与全部测试样本 RMSE 之比。

    模型只用 1000 个有标签样本训练。before 是该组平方误差占总平方误差的比例，
    各组样本数相同，所以比值等于 sqrt(10 * before)。
    """
    share = {
        (r['dataset'], int(r['seed']), int(r['decile'])): float(r['before'])
        for r in rows(path)
        if r['arm'] == 'd-2000'
    }
    x = np.arange(1, 11)
    ratio = np.array([
        np.mean([[np.sqrt(10 * share[d, s, i]) for i in x] for s in SEEDS], axis=0)
        for d in DATASETS
    ])  # fmt: skip
    with plt.rc_context(SERIF):
        fig, ax = plt.subplots(figsize=(1.89, 1.3))
        fig.subplots_adjust(left=0.175, right=0.985, bottom=0.27, top=0.975)
        for i, y in enumerate(ratio):
            ax.plot(x, y, color='#aebbd0', linewidth=0.9, label=None if i else '各数据集')
        ax.plot(x, ratio.mean(0), color=NAVY, linewidth=1.4, marker='o', markersize=4.6,
                markeredgecolor='white', markeredgewidth=0.9, label='平均', zorder=3)  # fmt: skip
        ax.set_xlim(0.6, 10.4)
        ax.set_ylim(0, 2.75)
        ax.set_xticks(x)
        ax.set_yticks([0, 1, 2])
        ax.grid(axis='y', color=DASH, linewidth=0.5, linestyle=(0, (4, 2.5)))
        ax.set_xlabel('按 $D$ 从小到大分为 10 组', labelpad=2)
        ax.set_ylabel('RMSE (全部样本为 1)', labelpad=3, fontsize=7.6)
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labels[::-1], loc='upper left', fontsize=8, borderaxespad=0.1,
                  frameon=True, framealpha=1, facecolor='white', edgecolor='none', borderpad=0.15)  # fmt: skip
        save(fig, out, 'error_by_d', SONG)
    print('error_by_d', np.round(ratio.mean(0), 2).tolist(), np.round(ratio[:, -1] / ratio[:, 0], 1))


def pairs(ax: plt.Axes, labels: list, groups: list[tuple], form, bold=()) -> np.ndarray:
    """PPT 用的成对条形图，返回每根柱子的横坐标。"""
    x = np.arange(len(labels))
    at = np.stack([x - 0.205, x + 0.205])
    for i, (name, color, height) in enumerate(groups):
        ax.bar(at[i], height, width=0.38, color=color, label=name)
        for j, v in enumerate(height):
            strong = (i, j) in bold
            ax.annotate(form(v), (at[i, j], v), (-2.2 if strong and not i else 0, 1.5), textcoords='offset points', ha='center',
                        va='bottom', fontsize=6.9 if strong else 6.4, color=INK if strong else INK_2,
                        fontweight='bold' if strong else 'normal',
                        path_effects=[withStroke(linewidth=1.8, foreground='white')])  # fmt: skip
    ax.set_xticks(x, labels)
    ax.tick_params(axis='x', length=0, labelsize=7)
    ax.tick_params(axis='y', length=0, labelsize=6.5)
    ax.spines['left'].set_visible(False)
    ax.grid(axis='y')
    return at


# 结果页的柱状图与论文插图同一套样式：衬线字体、深蓝坐标轴、无描边的柱子
NAVY, BAND, DASH = '#051a40', '#e4f8fb', '#b8d9ee'
PAIR = {'random': '#cc883d', 'd': BLUE}
SONG = next((x for x in ('SimSun', 'STSong', 'Noto Serif CJK SC') if x in font_manager.get_font_names()), CJK)
SERIF = {
    'font.family': ['Times New Roman', SONG], 'mathtext.fontset': 'stix', 'font.size': 8.4,
    'text.color': NAVY, 'axes.labelcolor': NAVY, 'axes.edgecolor': NAVY, 'axes.linewidth': 0.7,
    'xtick.color': NAVY, 'ytick.color': NAVY, 'xtick.labelcolor': NAVY, 'ytick.labelcolor': NAVY,
    'xtick.labelsize': 8.2, 'ytick.labelsize': 8.2, 'axes.labelsize': 8.4, 'axes.titlesize': 9,
    'xtick.major.size': 2.2, 'ytick.major.size': 2.2, 'xtick.major.width': 0.7,
    'ytick.major.width': 0.7, 'xtick.major.pad': 2, 'ytick.major.pad': 2,
}  # fmt: skip


def plot_result(runs: dict, out: Path) -> None:
    """随机选择与按 D 选择，4 个数据集的平均。

    (a) 标签数相同时，RMSE 比只用 1000 个标签低多少
    (b) 达到同样误差需要的标签数：按 D 选 2000、3000、4000 个，各找误差不低于它的随机选择里
        标签最多的一个，只用实际训练过的标签数，不插值
    底色标出按 D 选 4000 个标签的一组，与 label_datasets 对应。
    """
    def drop(arm: str) -> float:
        ratio = [
            np.mean([runs[arm, d, s]['test_rmse'] for s in SEEDS])
            / np.mean([runs['start', d, s]['test_rmse'] for s in SEEDS])
            for d in DATASETS
        ]
        return 100 * (1 - float(np.mean(ratio)))

    random = {n: drop(f'random-{n}') for n in (2000, 3000, 4000, 6000, 8000)}
    sizes = (2000, 4000, 8000)
    same_size = {'random': [random[n] for n in sizes], 'd': [drop(f'd-{n}') for n in sizes]}
    chosen = (2000, 3000, 4000)
    needs = [max(k for k, v in random.items() if v <= drop(f'd-{n}')) for n in chosen]
    same_error = {'random': needs, 'd': list(chosen)}

    with plt.rc_context(SERIF):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(5.51, 1.17))
        fig.subplots_adjust(left=0.088, right=0.997, bottom=0.293, top=0.857, wspace=0.24)
        for a, data, ticks, mark, form in (
            (ax, same_size, sizes, 1, '{:.1f}'),
            (bx, same_error, [f'{random[k]:.1f}' for k in needs], 2, '{:.0f}'),
        ):
            a.axvspan(mark - 0.4, mark + 0.4, color=BAND, linewidth=0, zorder=0)
            for arm, x in (('random', -0.125), ('d', 0.125)):
                a.bar(np.arange(3) + x, data[arm], width=0.22, color=PAIR[arm], zorder=2)
                for k, v in enumerate(data[arm]):
                    a.annotate(form.format(v), (k + x, v), (16 * x, 1.2), textcoords='offset points',
                               ha='center', va='bottom', fontsize=7.8)  # fmt: skip
            a.set_xlim(-0.5, 2.5)
            a.set_xticks(range(3), ticks)
            a.get_xticklabels()[mark].set_fontweight('bold')
            a.grid(axis='y', color=DASH, linewidth=0.5, linestyle=(0, (4, 2.5)))
        ax.set_ylim(0, 34)
        ax.yaxis.set_major_locator(MultipleLocator(10))
        ax.set_xlabel('标签数 (4 个数据集平均)', labelpad=2)
        ax.set_ylabel('相对起点的\n误差降低 (%)', labelpad=2, linespacing=1.05)
        ax.set_title('(a) 标签数相同，误差更低', pad=4)
        bx.set_ylim(0, 9600)
        bx.yaxis.set_major_locator(MultipleLocator(2000))
        bx.set_xlabel('误差降低 (%，4 个数据集平均)', labelpad=2)
        bx.set_ylabel('所需标签数', labelpad=2)
        bx.set_title('(b) 误差相同，更省标签', pad=4)
        handles = [Patch(color=PAIR['random'], label='随机选择'), Patch(color=PAIR['d'], label='按$D$选择')]
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.547, 0.997), ncols=2,
                  fontsize=7.6, columnspacing=1, frameon=True, framealpha=1, edgecolor='#aaceea', fancybox=True, borderaxespad=0,
                  borderpad=0.25, labelspacing=0.25, handlelength=1.1, handleheight=0.7,
                  handletextpad=0.45).get_frame().set_linewidth(0.6)  # fmt: skip
        save(fig, out, 'label_result', SONG)
    print('label_result', {k: np.round(v, 2).tolist() for k, v in same_size.items()}, same_error)


SHORT = {
    'Brazilian_houses': 'Brazilian', 'MiamiHousing2016': 'Miami', 'OnlineNewsPopularity': 'OnlineNews',
    'medical_charges': 'medical', 'nyc-taxi-green-dec-2016': 'nyc-taxi',
    'particulate-matter-ukair-2017': 'particulate', 'sberbank-housing': 'sberbank',
}  # fmt: skip


def plot_datasets(runs: dict, out: Path, n: int = 4000) -> None:
    """20 个回归数据集上，按 D 选择相对随机选择的 RMSE 降幅，先对 5 个种子取平均再比较。

    只按平均 RMSE 更低、更高分成两组。各种子是否一致见 summary.csv。
    """
    values = []
    for d in {d for a, d, _ in runs if a == f'd-{n}'}:
        ours, base = (np.mean([runs[f'{a}-{n}', d, s]['test_rmse'] for s in SEEDS]) for a in ('d', 'random'))
        name = d.split('-0-')[-1]
        values.append((100 * (1 - ours / base), SHORT.get(name, name)))
    values.sort(reverse=True)
    y = np.array([v for v, _ in values])
    low = int((y > 0).sum())
    x = np.arange(len(y)) + np.where(y > 0, 0, 0.3 + 0.26 * (np.arange(len(y)) - low))
    with plt.rc_context(SERIF):
        fig, ax = plt.subplots(figsize=(3.5, 2.2))
        fig.subplots_adjust(left=0.1, right=0.995, bottom=0.235, top=0.985)
        for part, text, ink, shade in (
            (x[:low], f'{low} 个误差更低', BLUE, BAND),
            (x[low:], f'{len(y) - low} 个更高', '#a8661a', '#fbf1e4'),
        ):
            ax.axvspan(part[0] - 0.6, part[-1] + 0.7, color=shade, linewidth=0, zorder=0)
            # 宋体没有粗体，用同色描边加粗
            ax.text((part[0] + part[-1]) / 2 + (1.1 if len(part) > 6 else 0), 24, text, ha='center',
                    va='center', fontsize=10.2, color=ink, zorder=4,
                    bbox={'facecolor': shade, 'edgecolor': 'none', 'pad': 1},
                    path_effects=[withStroke(linewidth=0.45, foreground=ink)])  # fmt: skip
        ax.bar(x, y, width=0.58, color=np.where(y > 0, PAIR['d'], PAIR['random']), zorder=2)
        shift = np.zeros(len(y))  # 两位数的标签较宽，高度接近时左右错开
        for k in range(low - 1):
            if y[k + 1] >= 10 and y[k] - y[k + 1] < 1.5:
                shift[k] -= 1
                shift[k + 1] += 1.6
        for u, v, dx in zip(x, y, shift):
            ax.annotate(f'{v:.1f}'.replace('-', '\N{MINUS SIGN}'), (u, v), (dx, 1.3 if v > 0 else -1.5),
                        textcoords='offset points', ha='center', va='bottom' if v > 0 else 'top',
                        fontsize=6.6, zorder=5)  # fmt: skip
        ax.axhline(0, color=NAVY, linewidth=0.7, zorder=2.5)
        ax.set_xlim(x[0] - 0.6, x[-1] + 0.7)
        ax.set_ylim(-8, 35.5)
        ax.set_yticks([0, 10, 20, 30])
        ax.set_xticks(x, [name for _, name in values], rotation=45, ha='right', rotation_mode='anchor',
                      fontsize=7.2)  # fmt: skip
        ax.tick_params(axis='x', length=0, pad=1.5)
        ax.grid(axis='y', color=DASH, linewidth=0.5, linestyle=(0, (4, 2.5)))
        ax.spines['bottom'].set_visible(False)
        ax.set_ylabel('误差降低 (%)', labelpad=2)
        save(fig, out, 'label_datasets', SONG)
    print('label_datasets', low, len(y) - low, [(round(float(v), 2), name) for v, name in values])


def plot_need(runs: dict, out: Path) -> None:
    """达到同样误差所需的标签数，4 个数据集的平均，算法与 plot_result 的 (b) 相同。"""
    def drop(arm: str) -> float:
        return 100 * (1 - float(np.mean([
            np.mean([runs[arm, d, s]['test_rmse'] for s in SEEDS])
            / np.mean([runs['start', d, s]['test_rmse'] for s in SEEDS])
            for d in DATASETS
        ])))  # fmt: skip

    random = {n: drop(f'random-{n}') for n in (2000, 3000, 4000, 6000, 8000)}
    chosen = (2000, 3000, 4000)
    needs = [max(k for k, v in random.items() if v <= drop(f'd-{n}')) for n in chosen]
    with plt.rc_context(SERIF):
        fig, ax = plt.subplots(figsize=(1.93, 2.2))
        fig.subplots_adjust(left=0.24, right=0.995, bottom=0.205, top=0.985)
        ax.axvspan(1.6, 2.4, color=BAND, linewidth=0, zorder=0)
        for arm, x, values in (('random', -0.15, needs), ('d', 0.15, chosen)):
            ax.bar(np.arange(3) + x, values, width=0.26, color=PAIR[arm], zorder=2)
            for k, v in enumerate(values):
                ax.annotate(f'{v}', (k + x, v), (13 * x, 1.4), textcoords='offset points', ha='center',
                            va='bottom', fontsize=7.8)  # fmt: skip
        ax.set_xlim(-0.5, 2.5)
        ax.set_xticks(range(3), [f'{random[k]:.1f}' for k in needs])
        ax.get_xticklabels()[2].set_fontweight('bold')
        ax.set_ylim(0, 9200)
        ax.yaxis.set_major_locator(MultipleLocator(2000))
        ax.grid(axis='y', color=DASH, linewidth=0.5, linestyle=(0, (4, 2.5)))
        ax.set_xlabel('相对起点的误差降低 (%)\n4 个数据集平均', labelpad=2, linespacing=1.15)
        ax.set_ylabel('所需标签数', labelpad=2)
        handles = [Patch(color=PAIR['random'], label='随机选择'), Patch(color=PAIR['d'], label='按$D$选择')]
        ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.03, 0.985), fontsize=8.5, frameon=True,
                  framealpha=1, edgecolor='#aaceea', fancybox=True, borderaxespad=0, borderpad=0.4,
                  labelspacing=0.3, handlelength=1.1, handleheight=0.7,
                  handletextpad=0.45).get_frame().set_linewidth(0.6)  # fmt: skip
        save(fig, out, 'label_need', SONG)
    print('label_need', needs, chosen, [round(random[k], 2) for k in needs])


def plot_ratio(runs: dict, out: Path) -> None:
    """候选样本与训练样本的平均 D 之比，只用 1000 个有标签样本训练。"""
    def ratio(arm: str) -> np.ndarray:
        return np.array([
            np.mean([runs[arm, d, s]['d_pool'] / runs[arm, d, s]['d_train'] for s in SEEDS])
            for d in DATASETS
        ])  # fmt: skip

    values = {arm: ratio(arm) for arm in ('start-no-d', 'start')}
    fig, ax = plt.subplots(figsize=(2.5, 0.92), layout='constrained')
    groups = [('去掉 $D$ 训练', '#b9bdc4', values['start-no-d']), ('保留 $D$ 训练', BLUE, values['start'])]
    pairs(ax, list(DATASETS.values()), groups, lambda v: f'{v:.2f}')
    ax.axhline(1, color=INK, linewidth=0.8, linestyle=(0, (4, 2.5)), zorder=2.5)
    ax.set_ylim(0, 4.3)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_ylabel('$D$ 之比', fontsize=7)
    ax.legend(loc='upper right', fontsize=6.5, ncols=2, borderaxespad=0, handlelength=1.1,
              columnspacing=1.2)  # fmt: skip
    save(fig, out, 'd_ratio')
    print('d_ratio', {k: np.round(v, 2).tolist() for k, v in values.items()})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--only', nargs='*', help='只画指定的图，默认全部')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = {
        (r['arm'], r['dataset'], int(r['seed'])): {
            k: float(v) for k, v in r.items() if k not in ('arm', 'dataset') and v
        }
        for r in rows(args.data / 'runs.csv')
    }
    need = {
        DATASETS[r['dataset']]: float(r['random_needs'])
        for r in rows(args.data / 'saving.csv')
        if r['n_labels'] == '4000'
    }
    jobs = {
        'label_saving': lambda: plot_saving(runs, need, args.out),
        'label_why': lambda: plot_why(runs, args.out),
        'label_unlabeled': lambda: plot_unlabeled(args.data / 'unlabeled.csv', args.out),
        'error_by_d': lambda: plot_error_by_d(args.data / 'deciles.csv', args.out),
        'label_result': lambda: plot_result(runs, args.out),
        'label_datasets': lambda: plot_datasets(runs, args.out),
        'label_need': lambda: plot_need(runs, args.out),
        'd_ratio': lambda: plot_ratio(runs, args.out),
    }
    for name in args.only or jobs:
        jobs[name]()


if __name__ == '__main__':
    main()
