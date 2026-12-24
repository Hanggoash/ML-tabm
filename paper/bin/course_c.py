"""课程项目 C（初始化与多样性）：生成配置、批量运行、查看进度。在 paper/ 下运行。

    python bin/course_c.py make                       # 生成全部配置（已存在且一致的跳过）
    python bin/course_c.py plan                       # 查看进度和剩余的训练次数
    python bin/course_c.py run --exp 5 6 7            # 运行，自动跳过已完成的种子
    python bin/course_c.py run --exp 8                # ⑧ 分两步：先搜学习率，再补种子
    python bin/course_c.py run --exp 9                # ⑨ 选做

常用选项：
    --workers 4        同一张卡上同时跑几个进程（只影响速度，不影响指标；但 time 会偏大）
    --shard 0/2        双卡时使用：两张卡各开一个终端，分别设
                       CUDA_VISIBLE_DEVICES=0 ... --shard 0/2
                       CUDA_VISIBLE_DEVICES=1 ... --shard 1/2
    --datasets churn   只跑部分数据集
    --name sigma=0.1   只跑路径中含有该文字的配置
    --n-seeds 15       给 ⑤⑥⑦ 的关键对比补种子
    --smoke            冒烟测试：每次只训练 2 轮，输出到 local/course_c_smoke，不影响正式结果

中断后重新运行同一条命令即可续跑。每个评估目录的日志在 local/course_c_logs/。
"""

import argparse
import fcntl
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path

if __name__ == '__main__':
    _cwd = Path.cwd()
    assert _cwd.joinpath(
        'pixi.toml'
    ).exists(), 'The script must be run from the `paper/` directory'
    sys.path.append(str(_cwd))
    del _cwd

import lib

# ======================================================================================
# 实验定义
# ======================================================================================
DATASETS = (
    'churn', 'california', 'house', 'adult', 'diamond', 'otto', 'higgs-small',
    'sberbank-housing', 'ecom-offers',
)  # fmt: skip
TABRED = ('sberbank-housing', 'ecom-offers')

ROOT = Path('exp/course/C')
SMOKE_ROOT = Path('local/course_c_smoke')
LOG_DIR = Path('local/course_c_logs')
MODEL_FUNCTION = 'bin.model.main'
DYNAMICS_FUNCTION = 'bin.course_c_dynamics.main'

# ⑧：画训练曲线的数据集（论文图 5 为 Churn、House、Otto、Microsoft，这里用 California
# 代替 Microsoft）。其余数据集只统计死神经元，不需要训练到过拟合，因此轮数较少。
CURVE_DATASETS = ('churn', 'california', 'house', 'otto')
CURVE_EPOCHS = 300
OTHER_EPOCHS = 100
# 论文附录 D.5 的 25 点网格 logspace(1e-5, 5e-3, 25) 中的 6 个点，约 8e-5 到 5e-3。
DYNAMICS_LRS = tuple(1e-5 * 500 ** (i / 24) for i in (8, 12, 15, 18, 21, 24))
DYNAMICS_SEEDS = 3

# ⑨：批大小以官方值 B 为单位。作者猜想 TabM 的等效批大小是 k * B，因此
# 用“批大小为 k * B 的 MLP”与“批大小为 B、集成规模为 k 的 TabM”比较最优学习率。
LR_BATCH_DATASETS = ('california', 'house', 'adult', 'otto')
LR_BATCH_CELLS = (
    # (k，None 表示 MLP；批大小倍数)
    (None, 1), (None, 8), (None, 32),
    (1, 1), (1, 8),
    (8, 1), (8, 8),
    (32, 1), (32, 8),
)  # fmt: skip
LR_BATCH_LRS = tuple(1e-4 * 200 ** (i / 7) for i in range(8))  # 1e-4 到 2e-2


@dataclass(frozen=True)
class Job:
    exp: int  # 实验编号 5-9
    name: str  # 相对根目录的路径，不含数据集
    dataset: str
    config: dict  # 0.toml 的内容
    n_seeds: int
    function: str = MODEL_FUNCTION

    def path(self, root: Path) -> Path:
        return root / self.name / self.dataset / '0-evaluation'


def load_official_config(model: str, dataset: str) -> dict:
    prefix = Path('exp') / model / ('tabred' if dataset in TABRED else '')
    return lib.load_config(prefix / dataset / '0-evaluation' / '0')


def base_config(dataset: str) -> dict:
    """官方调好的 TabM 配置。C 的 ⑤⑥⑦⑨ 都在此基础上每次只改一处。"""
    config = load_official_config('tabm', dataset)
    assert config['seed'] == 0 and config['model']['arch_type'] == 'tabm'
    # 官方默认 32768，单个进程评估时最多占 13 GB 显存，多进程并发会显存不足。
    # 只影响评估时一次送入多少样本，不影响训练。
    config['eval_batch_size'] = 4096
    # 以下两项只影响训练结束后的额外输出，不影响训练和指标。
    config['head_selection'] = False  # 不需要 TabM[B]、TabM[G]；与 A 的设置一致
    config['report_diversity'] = True
    return config


def ablation_jobs() -> Iterator[Job]:
    """⑤ 适配器消融。对照组 TabM 用 A 的结果。"""
    for arch_type in ('tabm-naive', 'tabm-bad', 'tabm-mini'):
        for d in DATASETS:
            config = base_config(d)
            config['model']['arch_type'] = arch_type
            yield Job(5, f'ablation/{arch_type}', d, config, 15)


INIT_VARIANTS: dict[str, dict] = {
    # 分布：均值都是 0，方差都是 1。默认的 ±1 即 A 的 TabM。
    'dist=normal': {'first_adapter_init': 'normal'},
    'dist=uniform': {'first_adapter_init': 'uniform'},
    # 幅度：r = 1 + sigma * eps。sigma = 0 时与 eps 的分布无关。
    'sigma=0': {'first_adapter_init': 'random-signs', 'first_adapter_sigma': 0.0},
    **{
        f'eps={eps},sigma={sigma}': {
            'first_adapter_init': init,
            'first_adapter_sigma': float(sigma),
        }
        for eps, init in [('signs', 'random-signs'), ('normal', 'normal')]
        for sigma in ('0.1', '0.3', '1')
    },
}


def init_jobs() -> Iterator[Job]:
    """⑥ 第一个适配器的初始化分布与扰动幅度。"""
    for name, options in INIT_VARIANTS.items():
        for d in DATASETS:
            config = base_config(d)
            config['model'].update(options)
            yield Job(6, f'init/{name}', d, config, 5)


def diversity_name(r: str, batch: str, head: str, dropout: str) -> str:
    """⑦ 中每一格对应的目录。

    r=ones + 独立批次 + 独立输出头 与 ⑥ 的 sigma=0 完全相同，直接复用。
    """
    if (r, batch, head, dropout) == ('ones', 'indep', 'indep', 'tuned'):
        return 'init/sigma=0'
    return f'diversity/r={r},batch={batch},head={head},dropout={dropout}'


DIVERSITY_CELLS = (
    # (R 的初始化, 训练批次, 输出头的初始化, dropout)
    *((r, batch, head, 'tuned')
      for r in ('signs', 'ones')
      for batch in ('indep', 'shared')
      for head in ('indep', 'same')),
    # 去掉 dropout
    *((r, batch, 'indep', '0')
      for r in ('signs', 'ones')
      for batch in ('indep', 'shared')),
    # 去掉全部来源：所有子模型始终相同，应得到 diversity = 0
    ('ones', 'shared', 'same', '0'),
)  # fmt: skip


def diversity_jobs() -> Iterator[Job]:
    """⑦ 多样性来源：R 的初始化 x 训练批次 x 输出头的初始化，以及 dropout。"""
    for cell in DIVERSITY_CELLS:
        name = diversity_name(*cell)
        if not name.startswith('diversity/'):
            continue
        r, batch, head, dropout = cell
        for d in DATASETS:
            config = base_config(d)
            if r == 'ones':
                config['model']['first_adapter_init'] = 'random-signs'
                config['model']['first_adapter_sigma'] = 0.0
            config['model']['share_training_batches'] = batch == 'shared'
            if head == 'same':
                config['model']['share_output_init'] = True
            if dropout == '0':
                if config['model']['backbone']['dropout'] == 0.0:
                    # 调好的 dropout 本来就是 0，与 dropout=tuned 完全相同，
                    # 不重复跑，汇总时直接复用。
                    continue
                config['model']['backbone']['dropout'] = 0.0
            yield Job(7, name, d, config, 5)


def dynamics_config(dataset: str, k: int, lr: float) -> dict:
    official = base_config(dataset)
    is_curve = dataset in CURVE_DATASETS
    return {
        'seed': 0,
        'batch_size': official['batch_size'],
        'n_epochs': CURVE_EPOCHS if is_curve else OTHER_EPOCHS,
        'track_losses': is_curve,
        'gradient_clipping_norm': official['gradient_clipping_norm'],
        'amp': official['amp'],
        'data': official['data'],
        'optimizer': {'type': 'AdamW', 'lr': lr, 'weight_decay': 0.0},
        'model': {
            'arch_type': 'tabm-mini',
            'k': k,
            'share_training_batches': False,
            'backbone': {'type': 'MLP', 'n_blocks': 3, 'd_block': 512, 'dropout': 0.0},
        },
    }


def dynamics_name(k: int, lr: float) -> str:
    return f'dynamics/k={k}/lr={lr:.2e}'


def dynamics_jobs() -> Iterator[Job]:
    """⑧ 训练曲线与死神经元。第一步：每个学习率跑种子 0。"""
    for k in (1, 32):
        for lr in DYNAMICS_LRS:
            for d in DATASETS:
                yield Job(
                    8, dynamics_name(k, lr), d, dynamics_config(d, k, lr), 1,
                    DYNAMICS_FUNCTION,
                )  # fmt: skip


def select_dynamics_lr(root: Path, dataset: str, k: int) -> None | float:
    """按种子 0 的验证集指标选学习率。网格没跑完时返回 None。"""
    scores = {}
    for lr in DYNAMICS_LRS:
        output = root / dynamics_name(k, lr) / dataset / '0-evaluation' / '0'
        if not output.joinpath('DONE').exists():
            return None
        scores[lr] = lib.load_report(output)['metrics']['val']['score']
    return max(scores, key=scores.__getitem__)


def dynamics_final_jobs(root: Path) -> Iterator[Job]:
    """⑧ 第二步：最优学习率补到 DYNAMICS_SEEDS 个种子。"""
    for k in (1, 32):
        for d in DATASETS:
            lr = select_dynamics_lr(root, d, k)
            if lr is not None:
                yield Job(
                    8, dynamics_name(k, lr), d, dynamics_config(d, k, lr),
                    DYNAMICS_SEEDS, DYNAMICS_FUNCTION,
                )  # fmt: skip


def lr_batch_name(k: None | int, batch_multiplier: int, lr: float) -> str:
    model = 'mlp' if k is None else f'k={k}'
    return f'lr-batch/{model},batch={batch_multiplier}B/lr={lr:.2e}'


def lr_batch_jobs() -> Iterator[Job]:
    """⑨ 学习率、批大小与 k。除 k、学习率、批大小外都沿用 TabM 的配置，包括 MLP。"""
    for k, multiplier in LR_BATCH_CELLS:
        for lr in LR_BATCH_LRS:
            for d in LR_BATCH_DATASETS:
                config = base_config(d)
                config['optimizer']['lr'] = lr
                config['batch_size'] *= multiplier
                if k is None:
                    config['report_diversity'] = False
                    config['model'] = {
                        'arch_type': 'plain',
                        'backbone': config['model']['backbone'],
                    }
                else:
                    config['model']['k'] = k
                yield Job(9, lr_batch_name(k, multiplier, lr), d, config, 3)


JOB_BUILDERS = {
    5: ablation_jobs,
    6: init_jobs,
    7: diversity_jobs,
    8: dynamics_jobs,
    9: lr_batch_jobs,
}


def make_jobs(exps: list[int], datasets: None | list[str], smoke: bool) -> list[Job]:
    jobs = [job for exp in exps for job in JOB_BUILDERS[exp]()]
    return prepare_jobs(jobs, datasets, smoke)


def prepare_jobs(jobs: list[Job], datasets: None | list[str], smoke: bool) -> list[Job]:
    if datasets is not None:
        jobs = [job for job in jobs if job.dataset in datasets]
    if smoke:
        jobs = [
            replace(
                job,
                config=deepcopy(job.config) | {'n_epochs': 2},
                n_seeds=min(job.n_seeds, 2),
            )
            for job in jobs
        ]
    return jobs


# ======================================================================================
# 配置
# ======================================================================================
def write_config(job: Job, root: Path) -> bool:
    """写入 0.toml。返回是否新建。已存在但内容不同时报错，避免新旧配置的结果混在一起。"""
    path = job.path(root) / '0.toml'
    if path.exists():
        # 写出再读入后比较，消除 TOML 往返造成的类型差异。
        import tomli
        import tomli_w

        if lib.load_config(path) != tomli.loads(tomli_w.dumps(job.config)):
            raise SystemExit(
                f'{path} 已存在，但与代码中的定义不同。\n'
                '如果确实要改实验设置，请先移走这个目录及其结果，再重新生成。'
            )
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    lib.dump_config(path, job.config)
    return True


# ======================================================================================
# 进度
# ======================================================================================
def n_done(job: Job, root: Path) -> int:
    path = job.path(root)
    return sum((path / str(s) / 'DONE').exists() for s in range(job.n_seeds))


def print_plan(jobs: list[Job], root: Path) -> None:
    print(f'{"实验":<4}{"配置":<58}{"数据集":>6}{"完成/总数":>12}')
    groups: dict[tuple[int, str], list[Job]] = {}
    for job in jobs:
        # ⑧⑨ 按学习率展开后太长，合并显示。
        name = job.name.split('/lr=')[0]
        groups.setdefault((job.exp, name), []).append(job)
    totals: dict[int, list[int]] = {}
    for (exp, name), group in groups.items():
        done = sum(n_done(job, root) for job in group)
        total = sum(job.n_seeds for job in group)
        totals.setdefault(exp, [0, 0])
        totals[exp][0] += done
        totals[exp][1] += total
        n_datasets = len({job.dataset for job in group})
        print(f'{exp:<6}{name:<60}{n_datasets:>6}{done:>10}/{total}')
    print()
    for exp, (done, total) in totals.items():
        print(f'实验 {exp}：{done}/{total} 次训练已完成')
    if 8 in totals:
        extra = (DYNAMICS_SEEDS - 1) * 2 * len({j.dataset for j in jobs if j.exp == 8})
        print(f'  （实验 8 在学习率搜索完成后，还要用最优学习率补 {extra} 次）')
    done, total = (sum(x[i] for x in totals.values()) for i in (0, 1))
    print(f'合计：{done}/{total}')


# ======================================================================================
# 运行
# ======================================================================================
_children: set[subprocess.Popen] = set()
_children_lock = threading.Lock()
_stopping = threading.Event()


def run_job(job: Job, root: Path, keep_checkpoints: bool) -> str:
    """在子进程中用官方的 bin/evaluate.py 跑完一个评估目录的所有种子。"""
    if _stopping.is_set():
        return 'stopped'
    path = job.path(root)
    slug = f'{"smoke__" if root == SMOKE_ROOT else ""}{job.name}/{job.dataset}'
    slug = slug.replace('/', '__')
    log_path = LOG_DIR / f'{slug}.log'

    # 防止两个终端同时跑同一个目录：evaluate.py 会删除未完成的输出。
    # 锁由子进程继承，因此即使本脚本意外退出，只要训练还在运行，锁就有效。
    with open(LOG_DIR / f'{slug}.lock', 'w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 'locked'
        env = os.environ | {
            'OMP_NUM_THREADS': '1',
            'MKL_NUM_THREADS': '1',
            # PyTorch 2.6 起 torch.load 默认 weights_only=True，官方代码会因此报错。
            # 这里只加载自己刚保存的检查点。
            'TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD': '1',
            'PYTHONUNBUFFERED': '1',
        }
        command = [
            sys.executable, 'bin/evaluate.py', str(path),
            '--function', job.function, '--n_seeds', str(job.n_seeds),
        ]  # fmt: skip
        with open(log_path, 'a') as log:
            log.write(f'\n##### {time.strftime("%F %T")} {" ".join(command)}\n')
            log.flush()
            with _children_lock:
                if _stopping.is_set():
                    return 'stopped'
                process = subprocess.Popen(
                    command, env=env, stdout=log, stderr=subprocess.STDOUT,
                    pass_fds=[lock.fileno()],
                )  # fmt: skip
                _children.add(process)
            process.wait()
            with _children_lock:
                _children.discard(process)

        if not keep_checkpoints:
            # 检查点包含优化器状态，全部保留约需几十 GB。只删除本次实验中已完成的种子的
            # 检查点；预测（predictions.npz）和 report.json 保留。
            for seed in range(job.n_seeds):
                if (path / str(seed) / 'DONE').exists():
                    (path / str(seed) / 'checkpoint.pt').unlink(missing_ok=True)

    if _stopping.is_set():
        return 'stopped'
    return 'ok' if process.returncode == 0 and n_done(job, root) == job.n_seeds else 'failed'


def check_scores(jobs: list[Job], root: Path) -> list[str]:
    """列出预测出现 NaN/Inf 的运行。它们有 DONE，但结果无效。"""
    return [
        str(job.path(root) / str(seed))
        for job in jobs
        for seed in range(job.n_seeds)
        if (job.path(root) / str(seed) / 'DONE').exists()
        and lib.load_report(job.path(root) / str(seed))['metrics']['test']['score']
        == lib.WORST_SCORE
    ]


def run_jobs(jobs: list[Job], root: Path, workers: int, keep_checkpoints: bool) -> bool:
    pending = [job for job in jobs if n_done(job, root) < job.n_seeds]
    n_runs = sum(job.n_seeds - n_done(job, root) for job in pending)
    print(f'共 {len(jobs)} 个评估目录，待跑 {len(pending)} 个（{n_runs} 次训练）')
    if not pending:
        return True
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    # 官方的数据缓存没有加锁，多进程同时首次读取会读到写了一半的文件，因此先逐个建好。
    import lib.data

    for data in {str(job.config['data']): job.config['data'] for job in pending}.values():
        lib.data.build_dataset(**data)

    # 收到 kill 或终端关闭的信号时，与 Ctrl-C 一样先停掉子进程
    def interrupt(*_) -> None:
        raise KeyboardInterrupt

    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, interrupt)

    start = time.time()
    results: dict[str, list[str]] = {}
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(run_job, job, root, keep_checkpoints): job for job in pending}
        try:
            for i, future in enumerate(as_completed(futures), 1):
                job, status = futures[future], future.result()
                results.setdefault(status, []).append(str(job.path(root)))
                hours = (time.time() - start) / 3600
                print(
                    f'[{i}/{len(pending)}] {status:<7} {job.name}/{job.dataset}'
                    f'  已用 {hours:.2f} h',
                    flush=True,
                )
        except KeyboardInterrupt:
            print('\n正在停止本脚本启动的训练进程……重新运行同一条命令即可续跑。')
            _stopping.set()
            with _children_lock:
                for process in _children:
                    process.terminate()
            pool.shutdown(cancel_futures=True)
            raise SystemExit(130) from None

    for status, text in [
        ('failed', '失败，原因见 local/course_c_logs/ 中的同名日志'),
        ('locked', '已有其他进程在跑，本次跳过'),
    ]:
        if results.get(status):
            print(f'\n{text}：', *results[status], sep='\n  ')
    invalid = check_scores(jobs, root)
    if invalid:
        print('\n预测出现 NaN/Inf，结果无效，须写入 LOG：', *invalid, sep='\n  ')
    return set(results) <= {'ok'}


def check_gpu(allow_cpu: bool) -> None:
    import torch

    n = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n == 0 and not allow_cpu:
        raise SystemExit('没有可用的 GPU。只想在 CPU 上测试流程时，加 --allow-cpu。')
    if n > 1:
        raise SystemExit(
            f'当前能看到 {n} 张卡，官方代码可能因此启用多卡并行。\n'
            '请设置 CUDA_VISIBLE_DEVICES=0（或 1），双卡用 --shard 分配任务。'
        )


def select_shard(jobs: list[Job], index: int, count: int) -> list[Job]:
    """按（配置序号 + 数据集序号）分片，使每一片都均匀包含大小数据集。"""
    names = {name: i for i, name in enumerate(dict.fromkeys(job.name for job in jobs))}
    return [
        job
        for job in jobs
        if (names[job.name] + DATASETS.index(job.dataset)) % count == index
    ]


def parse_shard(text: str) -> tuple[int, int]:
    index, count = map(int, text.split('/'))
    if not 0 <= index < count:
        raise argparse.ArgumentTypeError('--shard 应写成 0/2、1/2 这样的形式')
    return index, count


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('command', choices=['make', 'plan', 'run'])
    parser.add_argument('--exp', type=int, nargs='+', choices=list(JOB_BUILDERS))
    parser.add_argument('--datasets', nargs='+', choices=DATASETS)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--shard', type=parse_shard, default=(0, 1), metavar='I/N')
    parser.add_argument(
        '--n-seeds', type=int, help='改变 ⑤⑥⑦ 的种子数，例如给关键对比补到 15 个种子'
    )
    parser.add_argument(
        '--name', nargs='+', help='只跑路径中含有这些文字的配置，例如 --name sigma=0.1'
    )
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--keep-checkpoints', action='store_true')
    parser.add_argument('--allow-cpu', action='store_true')
    args = parser.parse_args()

    if args.command == 'run' and args.exp is None:
        parser.error('run 需要指定 --exp，例如 --exp 5 6 7')
    exps = args.exp or list(JOB_BUILDERS)
    root = SMOKE_ROOT if args.smoke else ROOT
    if args.n_seeds is not None and (args.smoke or not set(exps) <= {5, 6, 7}):
        parser.error('--n-seeds 只能用于正式的 --exp 5、6、7')
    if args.name is not None and 8 in exps:
        parser.error('--name 不能用于实验 8，它的第二步依赖完整的学习率网格')
    jobs = make_jobs(exps, args.datasets, args.smoke)
    if args.name is not None:
        jobs = [job for job in jobs if any(x in job.name for x in args.name)]
        if not jobs:
            parser.error('没有配置匹配 --name')
    if args.n_seeds is not None:
        jobs = [replace(job, n_seeds=args.n_seeds) for job in jobs]

    if args.command == 'plan':
        print_plan(jobs, root)
        return

    n_new = sum(write_config(job, root) for job in jobs)
    print(f'配置：新建 {n_new} 个，已存在 {len(jobs) - n_new} 个，根目录 {root}')
    if args.command == 'make':
        return

    check_gpu(args.allow_cpu)
    index, count = args.shard
    ok = run_jobs(select_shard(jobs, index, count), root, args.workers, args.keep_checkpoints)
    if 8 in exps:
        final = prepare_jobs(list(dynamics_final_jobs(root)), args.datasets, args.smoke)
        # 按（k, 数据集）分片。另一张卡的网格还没跑完时，这里只会拿到一部分任务，
        # 两边都结束后再运行一次同样的命令即可补齐。
        n_expected = 2 * len(args.datasets or DATASETS)
        print(f'\n实验 8 第二步：最优学习率补种子（{len(final)}/{n_expected} 组已选出）')
        ok &= run_jobs(select_shard(final, index, count), root, args.workers, args.keep_checkpoints)
        if len(final) < n_expected:
            print('学习率搜索尚未全部完成，请在完成后重新运行本命令。')
            ok = False
    print('\n全部完成' if ok else '\n有未完成的任务，见上')
    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
