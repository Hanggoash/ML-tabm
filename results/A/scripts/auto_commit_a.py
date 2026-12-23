"""Observe completed Task A artifacts and commit each run/group without training restarts."""
import argparse
from runtime_policy_a import backup_deadline
import csv
import datetime as dt
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
try:
    import tomllib
except ImportError:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'paper/tools'))
from course_metrics import mean_std, _seconds as seconds
from gbdt_execution_a import report_matches

MAX_BYTES = 10_000_000
ANALYSIS_SCOPES = ('common9-baselines','common9','common9-ensemble5','common9-with-gbdt',
                   'main43','main43-ensemble5','main43-with-gbdt')
DEFERRED_GROUPS = (
    ('按用户要求拆分服务器GPU与外置盘本机CPU的GBDT队列', (
        'results/A/scripts/gbdt_execution_a.py','results/A/scripts/gbdt_hybrid_worker_a.py',
        'results/A/scripts/queue_gbdt_gpu_a.py','results/A/scripts/coordinate_gbdt_a.py','results/A/scripts/receive_gbdt_cpu_a.py',
        'results/A/GBDT_DEVICES.md','results/A/gbdt_execution_plan.json',
        'results/A/logs/gbdt_device_environment.json')),
    ('取消选做阶段并保留核心与GBDT运行范围', (
        'results/A/NEXT_STAGE_PLAN.md','results/A/DEFERRED_PREPARATION.md',
        'results/A/logs/runtime_policy.json')),
    ('评估GBDT在当前CPU与RTX4090D上的固定轮数耗时', (
        'results/A/scripts/assess_gbdt_devices_a.py','results/A/GBDT_CPU_GPU.md',
        'results/A/gbdt_cpu_gpu_assessment.csv')),
    ('提前维护RAM余量并轮换已完成checkpoint缓存范围', (
        'results/A/scripts/watch_gpu_ram_a.py','results/A/RUNTIME_STABILITY.md',
        'results/A/GPU_RAM_RECOVERY.md')),
    ('隔离单模型失败并保留其他数据集继续执行', ('results/A/scripts/run_a.py',)),
    ('新增唯一队列健康巡检与有限次数断点接续', (
        'results/A/scripts/watch_gpu_queue_a.py','results/A/scripts/check_runtime_stability_a.py')),
    ('修复磁盘等待中断核心队列并接续剩余实验', (
        'results/A/scripts/run_a.py','results/A/scripts/watch_gpu_ram_a.py',
        'results/A/GPU_RAM_RECOVERY.md')),
    ('修复已完成文件缓存导致GPU队列等待RAM', (
        'results/A/scripts/watch_gpu_ram_a.py','results/A/GPU_RAM_RECOVERY.md',
        'results/A/logs/gpu_ram_cache_recovery_20261223.json')),
    ('接入用户续费后的动态截止与无中断接续', (
        'results/A/scripts/runtime_policy_a.py','results/A/scripts/renew_runtime_a.py',
        'results/A/scripts/check_runtime_renewal_a.py','results/A/logs/runtime_policy.json',
        'results/A/logs/renewal_validation.json','results/A/RENEWAL_20261223.md',
        'results/A/scripts/queue_core_memory_next_a.py',
        'results/A/scripts/watch_checkpoint_compaction_a.py',
        'results/A/scripts/publish_a.py')),
    ('准备Mercedes替代配置与GBDT官方配置审计', (
        'results/A/scripts/prepare_a.py','results/A/scripts/run_a.py',
        'results/A/scripts/prepare_deferred_a.py','results/A/experiment_manifest.csv',
        'results/A/gbdt_manifest.csv','results/A/logs/mercedes_prepared.json',
        'results/A/logs/mercedes_preflight.json','results/A/logs/gbdt_reference_audit.json')),
    ('接入官方GBDT读取适配与CPU执行', (
        'results/A/scripts/gbdt_worker_a.py','results/A/scripts/queue_gbdt_a.py',
        'results/A/scripts/setup_gbdt_a.py',
        'results/A/scripts/requirements-gbdt-tabr.txt','results/A/scripts/requirements-gbdt-tabred.txt',
        'results/A/logs/gbdt_environment.json','results/A/logs/gbdt_preflight.json',
        'results/A/logs/gbdt_smoke.json')),
    ('接入分阶段统计与图表生成', ('results/A/scripts/analyze_stages_a.py',)),
    ('更新小时记录器与六小时里程碑覆盖', (
        'results/A/scripts/auto_commit_a.py','results/A/scripts/milestone_a.py',
        'results/A/scripts/check_deferred_a.py','results/A/scripts/check_auto_commit_a.py')),
    ('记录后续实验准备与队列安排', (
        'results/A/DEFERRED_PREPARATION.md','results/A/NEXT_STAGE_PLAN.md')),
)
DEFERRED_FILES = {name for _, names in DEFERRED_GROUPS for name in names}
FIELDS = ['model', 'dataset_split', 'status', 'n_seeds_completed',
          'n_five_model_ensemble_reports', 'mean_validation_score',
          'mean_test_score', 'sample_std_test_score', 'mean_test_rmse',
          'mean_test_accuracy', 'mean_test_roc_auc',
          'mean_five_model_ensemble_test_score', 'sample_std_ensemble_test_score',
          'mean_seed_report_seconds', 'total_seed_report_seconds',
          'n_parameters', 'timing_context', 'report_directory']


def git(root, *args, env=None, check=True):
    return subprocess.run(['git', *args], cwd=root, env=env, check=check,
                          text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def atomic(path, content):
    if path.exists() and path.read_text() == content:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as stream:
        stream.write(content)
        name = stream.name
    os.replace(name, path)


def csv_text(rows, fields):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def metric(report, split, key):
    value = report.get('metrics', {}).get(split, {}).get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'Invalid {split}/{key}: {value!r}')
    return value


def average(values):
    values = [value for value in values if value is not None]
    return mean_std(values)[0] if values else ''


def std(values):
    return mean_std(values)[1] if len(values) > 1 else ''


class Recorder:
    def __init__(self, root, settle=2):
        self.root = root.resolve()
        self.results = self.root / 'results/A'
        self.course = self.root / 'paper/exp/course/A'
        self.state_dir = self.root / 'paper/local/a-stage-recorder'
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.settle = settle
        self.last_errors = []
        self.tracked = {}

    def relative(self, path):
        return path.relative_to(self.root).as_posix()

    def allowed(self, path):
        relative = self.relative(path)
        if path.is_symlink() or path.resolve() != path.absolute():
            raise ValueError(f'Symlink is not an artifact: {relative}')
        if path.stat().st_size > MAX_BYTES:
            raise ValueError(f'Artifact exceeds 10 MB: {relative}')
        if relative.startswith('paper/exp/course/A/'):
            valid = path.name in ('report.json', 'DONE') or path.suffix == '.toml'
        else:
            valid = (relative.startswith('results/A/stages/') and path.suffix in ('.csv', '.md')) or relative in (
                'results/A/LOG.md', 'results/A/auto_progress_results.csv', 'results/A/main_results.csv')
            valid = valid or relative in DEFERRED_FILES or any(relative.startswith(f'results/A/{scope}/')
                and path.suffix in ('.csv','.json','.md','.png','.pdf') for scope in ANALYSIS_SCOPES)
            valid = valid or (relative.startswith('results/A/milestones/declarations/') and path.suffix == '.json')
        if not valid:
            raise ValueError(f'Not on the commit whitelist: {relative}')
        return relative

    def commit(self, paths, subject, body):
        """Dedicated index + compare-and-swap ref; keep unrelated staged changes intact."""
        names = list(dict.fromkeys(self.allowed(path) for path in paths))
        if git(self.root, 'branch', '--show-current').stdout.strip() != 'A':
            raise RuntimeError('Recorder only commits branch A')
        for key in ('user.name', 'user.email'):
            if not git(self.root, 'config', key, check=False).stdout.strip():
                raise RuntimeError(f'Missing Git {key}')
        head = git(self.root, 'rev-parse', 'HEAD').stdout.strip()
        if git(self.root, 'diff', '--cached', '--name-only', '--', *names).stdout.strip():
            raise RuntimeError('Selected artifacts have externally staged changes; retry after review')
        with tempfile.TemporaryDirectory(dir=self.state_dir) as temporary:
            env = os.environ | {'GIT_INDEX_FILE': str(Path(temporary) / 'index')}
            git(self.root, 'read-tree', head, env=env)
            git(self.root, 'add', '--', *names, env=env)
            if not git(self.root, 'diff', '--cached', '--name-only', head, env=env).stdout.strip():
                return None
            tree = git(self.root, 'write-tree', env=env).stdout.strip()
            message = f'{subject}\n\n{body}\n\nTask-A-Automation: stage-recorder-v1\n'
            result = subprocess.run(['git', 'commit-tree', tree, '-p', head], cwd=self.root,
                                    input=message, text=True, capture_output=True, check=True)
            commit = result.stdout.strip()
            git(self.root, 'update-ref', '-m', subject, 'refs/heads/A', commit, head)
            # Update only the committed paths in the normal index; leave worktree untouched.
            git(self.root, 'reset', '-q', 'HEAD', '--', *names)
            self.refresh_tracked(names)
        print(f'{commit[:12]} {subject}', flush=True)
        return commit

    def changed(self, path):
        content = path.read_bytes()
        digest = hashlib.sha1(f'blob {len(content)}\0'.encode() + content).hexdigest()
        if self.relative(path) in DEFERRED_FILES and path.suffix == '.csv':
            # Respect Git's CRLF/text normalization for externally generated manifests.
            digest = subprocess.run(['git','hash-object','--path',self.relative(path),'--stdin'],
                cwd=self.root,input=content,capture_output=True,check=True).stdout.decode().strip()
        return self.tracked.get(self.relative(path)) != digest

    def refresh_tracked(self, names=None):
        if names is None:
            self.tracked = {}
            names = ['results/A', 'paper/exp/course/A']
        for line in git(self.root, 'ls-tree', '-r', 'HEAD', '--', *names).stdout.splitlines():
            info, name = line.split('\t', 1)
            self.tracked[name] = info.split()[2]

    def log(self, title, body):
        path = self.results / 'LOG.md'
        stamp = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec='seconds')
        entry = f'\n## {stamp} {title}\n\n{body}\n'
        with path.open('a') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            stream.write(entry)
            stream.flush()
        return path

    def reports(self):
        groups, errors = {}, []
        data_paths = {}
        for manifest in (self.results/'experiment_manifest.csv', self.results/'gbdt_manifest.csv'):
          if manifest.is_file():
            with manifest.open() as stream:
                for row in csv.DictReader(stream):
                    key = (row['model'], row['dataset_split'])
                    if key in data_paths and data_paths[key] != row['data_directory']:
                        raise ValueError(f'Conflicting data directories in manifest: {key}')
                    data_paths[key] = row['data_directory']
        for path in sorted(self.course.rglob('report.json')):
            parts = path.relative_to(self.course).parts
            if len(parts) < 5 or parts[-3] not in ('0-evaluation', '0-ensemble-5'):
                continue
            done = path.with_name('DONE')
            if not done.is_file() or time.time() - max(path.stat().st_mtime, done.stat().st_mtime) < self.settle:
                continue
            try:
                self.allowed(path)
                self.allowed(done)
                model, dataset, stage, run = parts[0], '/'.join(parts[1:-3]), parts[-3], int(parts[-2])
                report = json.loads(path.read_text())
                if metric(report, 'test', 'score') is None or metric(report, 'val', 'score') is None:
                    raise ValueError('Missing validation/test score')
                if not {'rmse', 'accuracy'} & report['metrics']['test'].keys():
                    raise ValueError('Missing valid primary metric; failed prediction reports are excluded')
                config = report['config']
                # Output groups such as tabred/ and why/ are not data directories.
                expected_data = data_paths.get((model, dataset), f'data/{dataset}')
                if config['data']['path'] != expected_data:
                    raise ValueError('Report dataset does not match output directory')
                if stage == '0-evaluation':
                    if not 0 <= run < 15 or config['seed'] != run:
                        raise ValueError('Seed does not match output directory')
                    expected = tomllib.loads((path.parent.parent/'0.toml').read_text()) | {'seed': run}
                    if model in ('xgboost','lightgbm','catboost'):
                        from gbdt_worker_a import decode_nulls
                        expected = decode_nulls(expected)
                    if (not report_matches(report, expected, model) if model in ('xgboost','lightgbm','catboost')
                            else config != expected):
                        raise ValueError('Completed report differs from prepared configuration')
                    seconds(report.get('time'))
                elif not 0 <= run < 3 or config['seeds'] != list(range(5 * run, 5 * run + 5)):
                    raise ValueError('Five-model ensemble seed membership is incorrect')
                for key in ('rmse', 'accuracy', 'roc-auc'):
                    metric(report, 'test', key)
                group = groups.setdefault((model, dataset), {'seeds': {}, 'ensembles': {}})
                group['seeds' if stage == '0-evaluation' else 'ensembles'][run] = (report, path)
            except Exception as error:
                errors.append(f'{self.relative(path)}: {error}')
        self.last_errors = errors
        return groups

    def row(self, key, group):
        model, dataset = key
        reports = [item[0] for _, item in sorted(group['seeds'].items())]
        ensembles = [item[0] for _, item in sorted(group['ensembles'].items())]
        scores = [metric(report, 'test', 'score') for report in reports]
        ensemble_scores = [metric(report, 'test', 'score') for report in ensembles]
        times = [seconds(report.get('time')) for report in reports]
        parameters = {report.get('n_parameters') for report in reports}
        complete = set(group['seeds']) == set(range(15))
        return dict(zip(FIELDS, [model, dataset,
            'completed' if complete and len(ensembles) == 3 else '15_seeds_completed' if complete else 'partial',
            len(reports), len(ensembles), average([metric(r, 'val', 'score') for r in reports]),
            average(scores), std(scores), *[average([metric(r, 'test', m) for r in reports])
                                           for m in ('rmse', 'accuracy', 'roc-auc')],
            average(ensemble_scores), std(ensemble_scores), average(times),
            sum(v for v in times if v is not None) if any(v is not None for v in times) else '',
            next(iter(parameters)) if len(parameters) == 1 and None not in parameters else '',
            'parallel_queue_not_exclusive_benchmark',
            f'paper/exp/course/A/{model}/{dataset}']))

    def run(self, commit=True):
        with (self.state_dir / 'commit.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.refresh_tracked()
            groups = self.reports()
            commits = []
            for (model, dataset), group in sorted(groups.items()):
                for kind, stage in (('seeds', '0-evaluation'), ('ensembles', '0-ensemble-5')):
                    for run, (report, path) in sorted(group[kind].items()):
                        # A completed ensemble is published only after all its seed evidence is valid.
                        if kind == 'ensembles' and not set(report['config']['seeds']) <= set(group['seeds']):
                            continue
                        record = self.results / f'stages/runs/{model}/{dataset}/{stage}/{run}.csv'
                        row = {'model': model, 'dataset_split': dataset, 'stage': stage, 'run': run,
                               'seeds': str(run) if kind == 'seeds' else ','.join(map(str, report['config']['seeds'])),
                               'validation_score': metric(report, 'val', 'score'),
                               'test_score': metric(report, 'test', 'score'),
                               'test_rmse': metric(report, 'test', 'rmse'),
                               'test_accuracy': metric(report, 'test', 'accuracy'),
                               'test_roc_auc': metric(report, 'test', 'roc-auc'),
                               'report_seconds': seconds(report.get('time')),
                               'n_parameters': report.get('n_parameters'), 'source': self.relative(path)}
                        atomic(record, csv_text([row], list(row)))
                        files = [path, path.with_name('DONE'), record]
                        configs = [path.parent.with_suffix('.toml')]
                        if kind == 'seeds':
                            configs.append(path.parent.parent / '0.toml')
                        files.extend(p for p in configs if p.is_file())
                        label = f'seed {run}' if kind == 'seeds' else f'ensemble {run} (seeds {row["seeds"]})'
                        if commit and any(self.changed(p) for p in files):
                            body = (f'- 阶段：{stage}；模型：{model}；数据集/划分：{dataset}；{label}。\n'
                                    f'- 实际验证 score={row["validation_score"]}；test score={row["test_score"]}。\n'
                                    f'- 报告秒数={row["report_seconds"]}；参数量={row["n_parameters"]}；并行队列耗时不能作独占训练效率对比。\n'
                                    f'- 来源：{row["source"]} 与同目录 DONE；本次提交仅此运行及其配置/汇总。\n'
                                    f'- 执行设备与环境：{report.get("execution", "原始运行；设备见报告gpus字段")}。\n'
                                    '- score 越高越好；回归 score 为负 RMSE；单次结果不是15种子均值。')
                            files.append(self.log(f'{model} / {dataset} / {label} 完成', body))
                            commits.append(self.commit(files, f'[A] exp: {model} on {dataset}, {label} completed', body))
                row = self.row((model, dataset), group)
                if len(group['seeds']) == 15:
                    variants = [('seeds', {**group, 'ensembles': {}})]
                    if len(group['ensembles']) == 3:
                        variants.append(('ensemble', group))
                    for variant, selected in variants:
                        selected_row = self.row((model, dataset), selected)
                        summary = self.results / f'stages/models/{model}/{dataset}/{variant}.csv'
                        atomic(summary, csv_text([selected_row], FIELDS))
                        if commit and self.changed(summary):
                            body = (f'- 模型/数据集：{model} / {dataset}；15种子全部完成。\n'
                                    f'- test score均值={selected_row["mean_test_score"]}；样本标准差={selected_row["sample_std_test_score"]}。\n'
                                    f'- 五模型集成组数={selected_row["n_five_model_ensemble_reports"]}；集成均值={selected_row["mean_five_model_ensemble_test_score"]}。\n'
                                    f'- 平均每种子报告秒数={selected_row["mean_seed_report_seconds"]}（report.time；并行队列，不可用于效率对比）。\n'
                                    f'- 来源：{selected_row["report_directory"]}；汇总：{self.relative(summary)}。')
                            log = self.log(f'{variant} 模型汇总完成', body)
                            commits.append(self.commit([summary, log], f'[A] result: summarize {model} on {dataset}, {variant}', body))
            rows = [self.row(key, group) for key, group in sorted(groups.items()) if group['seeds']]
            progress = self.results / 'auto_progress_results.csv'
            main = self.results / 'main_results.csv'
            atomic(progress, csv_text(rows, FIELDS))
            atomic(main, csv_text([r for r in rows if r['n_seeds_completed'] == 15], FIELDS))
            if commit and any(self.changed(p) for p in (progress, main)):
                body = (f'- 实际已完成种子={sum(r["n_seeds_completed"] for r in rows)}；'
                        f'15种子完整模型/数据集={sum(r["n_seeds_completed"] == 15 for r in rows)}；'
                        f'集成组={sum(r["n_five_model_ensemble_reports"] for r in rows)}。\n'
                        '- auto_progress_results.csv 保留partial；main_results.csv仅列15种子完整组，集成完成数单列。\n'
                        '- 不计算未完成全任务的排名或论文复现结论。')
                commits.append(self.commit([progress, main, self.log('更新阶段数据总表', body)],
                                           '[A] result: refresh completed and partial baseline tables', body))
            manifest = self.results / 'experiment_manifest.csv'
            if manifest.exists():
                with manifest.open() as stream:
                    planned = list(csv.DictReader(stream))
                available = [r for r in planned if (self.root/'paper'/r['data_directory']).is_dir()]
                for phase in ('priority', 'core'):
                    selected = [r for r in available if phase == 'core' or r['phase'] == 'priority']
                    keys = {(r['model'], r['dataset_split']) for r in selected}
                    actual = [r for r in rows if (r['model'], r['dataset_split']) in keys]
                    if keys and len(actual) == len(keys) and all(r['status'] == 'completed' for r in actual):
                        summary = self.results / f'stages/phases/{phase}.csv'
                        note = summary.with_suffix('.md')
                        atomic(summary, csv_text(actual, FIELDS))
                        text = (f'# A {phase} 可用数据阶段完成\n\n'
                                f'- 完整模型/数据集：{len(keys)}；训练种子：{len(keys)*15}；五模型集成组：{len(keys)*3}。\n'
                                '- 本阶段只覆盖已准备的数据，缺失TabReD与缺官方配置项仍未完成。\n'
                                '- 指标、样本标准差、训练时间和参数量见同名CSV；原始来源逐行列出。\n'
                                '- 不等同于任务A全部实验或论文结论完成。\n')
                        atomic(note, text)
                        if commit and (self.changed(summary) or self.changed(note)):
                            commits.append(self.commit([summary, note, self.log(f'{phase} 可用数据阶段完成', text)],
                                                       f'[A] result: complete {phase} stage on available datasets', text))
            if commit:
                for label, relative_names in DEFERRED_GROUPS:
                    paths = [self.root/name for name in relative_names if (self.root/name).is_file()]
                    if paths and any(self.changed(path) for path in paths):
                        body = f'- 完成内容：{label}。\n- 文件：' + ', '.join(relative_names) + '。\n- 准备与部署证据见results/A/DEFERRED_PREPARATION.md。'
                        commits.append(self.commit([*paths,self.log(label,body)],f'[A] code: {label}',body))
                for manifest_name in ('experiment_manifest.csv','gbdt_manifest.csv'):
                    manifest=self.results/manifest_name
                    if not manifest.exists():
                        continue
                    by_model={}
                    for row in csv.DictReader(manifest.open()):
                        if row['model'] in ('tabm-mini','xgboost','lightgbm','catboost'):
                            by_model.setdefault(row['model'],[]).append(self.root/row['config'])
                    for model,paths in by_model.items():
                        if any(self.changed(path) for path in paths):
                            body=f'- 准备内容：{model}的{len(paths)}份官方来源配置；15种子。\n- 尚未训练的配置不记作实验完成；来源审计见DEFERRED_PREPARATION.md。'
                            commits.append(self.commit([*paths,self.log(model+'配置准备',body)],f'[A] exp: prepare {len(paths)} {model} official-source configurations',body))
                for scope in ANALYSIS_SCOPES:
                    directory=self.results/scope
                    metadata=directory/'metadata.json'
                    declaration=self.results/f'milestones/declarations/{scope}.json'
                    if not metadata.exists() or not declaration.exists() or not (directory/'DONE').exists():
                        continue
                    paths=[p for p in directory.rglob('*') if p.is_file() and p.suffix in ('.csv','.json','.md','.png','.pdf')]
                    paths.append(declaration)
                    if any(self.changed(path) for path in paths):
                        body=f'- 完成内容：{scope}统计、官方对比和图表；覆盖范围与证据见metadata.json。\n- 使用paper/tools/course_metrics.py，保留缺项与官方来源差异。'
                        commits.append(self.commit([*paths,self.log(scope+'分析结果归档',body)],f'[A] result: complete {scope} analysis and figures',body))
            status = {'checked_at': dt.datetime.now().astimezone().isoformat(),
                      'commit_cycle': commit,
                      'new_commits': [c for c in commits if c], 'errors': self.last_errors,
                      'completed_seeds': sum(r['n_seeds_completed'] for r in rows),
                      'completed_groups': sum(r['status'] == 'completed' for r in rows),
                      'head': git(self.root, 'rev-parse', 'HEAD').stdout.strip()}
            atomic(self.state_dir / 'status.json', json.dumps(status, ensure_ascii=False, indent=2)+'\n')
            return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--interval', type=float, default=30)
    parser.add_argument('--commit-interval', type=float, default=3600,
                        help='Seconds between commit batches (default: 3600 / 1h)')
    parser.add_argument('--force', action='store_true', help='Commit immediately for explicit manual/final backup')
    parser.add_argument('--settle', type=float, default=2)
    args = parser.parse_args()
    if args.interval < 1 or args.settle < 0 or args.commit_interval < 1:
        parser.error('Invalid interval/settle')
    if args.force and not args.once:
        parser.error('--force requires --once')
    recorder = Recorder(args.root, args.settle)
    # A second daemon refuses to start; --once waits safely for the shared commit lock.
    with (recorder.state_dir / 'daemon.lock').open('a') as daemon:
        if not args.once:
            fcntl.flock(daemon, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                schedule_path = recorder.state_dir/'schedule.json'
                now = dt.datetime.now().astimezone()
                if schedule_path.exists():
                    schedule = json.loads(schedule_path.read_text())
                else:
                    previous = dt.datetime.fromisoformat(git(recorder.root, 'log', '-1', '--format=%cI').stdout.strip())
                    schedule = {'next_commit_at': (previous + dt.timedelta(seconds=args.commit_interval)).isoformat(),
                                'last_commit_at': previous.isoformat()}
                due = args.force or now >= dt.datetime.fromisoformat(schedule['next_commit_at'])
                status = recorder.run(commit=due)
                if due:
                    finished = dt.datetime.now().astimezone()
                    schedule['next_commit_at'] = (finished+dt.timedelta(seconds=args.commit_interval)).isoformat()
                    if status['new_commits']:
                        schedule['last_commit_at'] = finished.isoformat()
                schedule['commit_interval_seconds'] = args.commit_interval
                atomic(schedule_path, json.dumps(schedule, ensure_ascii=False, indent=2)+'\n')
                status.update(schedule)
                atomic(recorder.state_dir/'status.json', json.dumps(status, ensure_ascii=False, indent=2)+'\n')
                print(json.dumps(status, ensure_ascii=False), flush=True)
            except Exception as error:
                atomic(recorder.state_dir/'error.json', json.dumps({'error': str(error)}, ensure_ascii=False)+'\n')
                print(f'Recorder error: {error}', flush=True)
                if args.once:
                    raise
            deadline = backup_deadline()
            if args.once or (recorder.state_dir/'STOP').exists() or dt.datetime.now(dt.timezone.utc) >= deadline:
                return
            time.sleep(args.interval)


if __name__ == '__main__':
    main()
