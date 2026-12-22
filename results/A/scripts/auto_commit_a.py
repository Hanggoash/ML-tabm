"""Observe completed Task A artifacts and commit each run/group without training restarts."""
import argparse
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

MAX_BYTES = 10_000_000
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
                if config['data']['path'] != f'data/{dataset}':
                    raise ValueError('Report dataset does not match output directory')
                if stage == '0-evaluation':
                    if not 0 <= run < 15 or config['seed'] != run:
                        raise ValueError('Seed does not match output directory')
                    expected = tomllib.loads((path.parent.parent/'0.toml').read_text()) | {'seed': run}
                    if config != expected:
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

    def run(self):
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
                        if any(self.changed(p) for p in files):
                            body = (f'- 阶段：{stage}；模型：{model}；数据集/划分：{dataset}；{label}。\n'
                                    f'- 实际验证 score={row["validation_score"]}；test score={row["test_score"]}。\n'
                                    f'- 报告秒数={row["report_seconds"]}；参数量={row["n_parameters"]}；并行队列耗时不能作独占训练效率对比。\n'
                                    f'- 来源：{row["source"]} 与同目录 DONE；本次提交仅此运行及其配置/汇总。\n'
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
                        if self.changed(summary):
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
            if any(self.changed(p) for p in (progress, main)):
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
                        if self.changed(summary) or self.changed(note):
                            commits.append(self.commit([summary, note, self.log(f'{phase} 可用数据阶段完成', text)],
                                                       f'[A] result: complete {phase} stage on available datasets', text))
            status = {'checked_at': dt.datetime.now().astimezone().isoformat(),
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
    parser.add_argument('--settle', type=float, default=2)
    args = parser.parse_args()
    if args.interval < 1 or args.settle < 0:
        parser.error('Invalid interval/settle')
    recorder = Recorder(args.root, args.settle)
    # A second daemon refuses to start; --once waits safely for the shared commit lock.
    with (recorder.state_dir / 'daemon.lock').open('a') as daemon:
        if not args.once:
            fcntl.flock(daemon, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                print(json.dumps(recorder.run(), ensure_ascii=False), flush=True)
            except Exception as error:
                atomic(recorder.state_dir/'error.json', json.dumps({'error': str(error)}, ensure_ascii=False)+'\n')
                print(f'Recorder error: {error}', flush=True)
                if args.once:
                    raise
            deadline = dt.datetime(2026, 12, 23, 12, 10, 21, tzinfo=dt.timezone(dt.timedelta(hours=8)))
            if args.once or (recorder.state_dir/'STOP').exists() or dt.datetime.now(dt.timezone.utc) >= deadline:
                return
            time.sleep(args.interval)


if __name__ == '__main__':
    main()
