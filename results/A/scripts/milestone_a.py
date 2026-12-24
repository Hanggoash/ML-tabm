"""Build a separate, auditable GitHub history from completed Task A milestones."""
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import tempfile
from gbdt_execution_a import report_matches
try:
    import tomllib
except ImportError:
    import tomli as tomllib

MAX_BYTES = 10_000_000
MODELS = ('mlp', 'tabm', 'mlp-piecewiselinear', 'tabm-mini-piecewiselinear')
COMMON9 = ('churn', 'california', 'house', 'adult', 'diamond', 'otto',
           'higgs-small', 'sberbank-housing', 'ecom-offers')
TABRED = {'cooking-time', 'delivery-eta', 'ecom-offers', 'homecredit-default',
          'homesite-insurance', 'maps-routing', 'sberbank-housing'}
INDEX = 'results/A/milestones/index.json'
REPRO = {'run_a.py', 'prepare_a.py', 'official_worker.py', 'auto_commit_a.py',
         'monitor_a.py', 'check_training.py', 'summarize_a_progress.py',
         'supervise_a.py', 'wait_shared_tabred.py', 'fetch_shared_tabred.py',
         'setup_blackwell.sh', 'requirements-blackwell.txt', 'assess_phase1.py',
         'publish_a.py', 'milestone_a.py', 'check_milestone_publish.py', 'queue_next_fill_a.py',
         'verified_metadata_a.py', 'check_verified_metadata_a.py', 'compact_completed_checkpoints.py'}
REPRO.update({'prepare_deferred_a.py','gbdt_worker_a.py','queue_gbdt_a.py','setup_gbdt_a.py','analyze_stages_a.py',
              'requirements-gbdt-tabr.txt','requirements-gbdt-tabred.txt','check_deferred_a.py'})
REPRO.update({'runtime_policy_a.py','renew_runtime_a.py','check_runtime_renewal_a.py',
              'queue_core_memory_next_a.py','watch_checkpoint_compaction_a.py','watch_gpu_ram_a.py',
              'watch_gpu_queue_a.py','check_runtime_stability_a.py'})
REPRO.add('assess_gbdt_devices_a.py')
REPRO.update({'prepare_dual_mac_a.py', 'queue_gbdt_dual_a.py', 'coordinate_dual_mac_a.py',
              'start_dual_mac_a.py', 'check_dual_mac_a.py', 'verify_dual_mac_a.py'})
REPRO.update({'gbdt_execution_a.py','gbdt_hybrid_worker_a.py','queue_gbdt_gpu_a.py','coordinate_gbdt_a.py','receive_gbdt_cpu_a.py'})
REPRO.update({'prepare_local_resume_a.py', 'queue_gbdt_local_a.py', 'check_local_resume_a.py',
              'record_local_a.py', 'publish_local_a.py', 'start_local_a.py', 'patrol_local_a.py'})


def git(repository, *args, data=None, env=None):
    result = subprocess.run(['git', *args], cwd=repository, input=data,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            env=env, timeout=90)
    if result.returncode:
        raise RuntimeError(f'git {args[0]} failed: {result.stderr.decode(errors="replace").strip()}')
    return result.stdout


def safe_path(name):
    path = PurePosixPath(name)
    if (path.is_absolute() or any(part in ('..', '.') for part in path.parts)
            or path.as_posix() != name or '\n' in name or '\0' in name):
        raise ValueError(f'Unsafe evidence path: {name}')
    return name


class Tree:
    def __init__(self, repository, revision):
        self.repository, self.revision = repository, revision
        raw = git(repository, 'ls-tree', '-rz', revision, '--', 'results/A', 'paper/exp/course/A')
        self.entries, self.cache = {}, {}
        for record in raw.split(b'\0'):
            if not record:
                continue
            info, name = record.split(b'\t', 1)
            mode, kind, oid = info.decode().split()
            name = name.decode()
            self.entries[name] = (mode, kind, oid)

    def read(self, name):
        safe_path(name)
        mode, kind, oid = self.entries[name]
        if kind != 'blob' or mode not in ('100644', '100755'):
            raise ValueError(f'Not a regular evidence file: {name}')
        if oid not in self.cache:
            size = int(git(self.repository, 'cat-file', '-s', oid))
            if size > MAX_BYTES:
                raise ValueError(f'Evidence exceeds 10 MB: {name}')
            self.cache[oid] = git(self.repository, 'cat-file', 'blob', oid)
        return self.cache[oid]

    def preload_reports(self):
        names = [name for name in self.entries if name.startswith('paper/exp/course/A/')
                 and (name.endswith('/report.json') or name.endswith('.toml'))]
        oids = list(dict.fromkeys(self.entries[name][2] for name in names
                                 if self.entries[name][0] in ('100644', '100755')))
        if not oids:
            return
        output = io.BytesIO(git(self.repository, 'cat-file', '--batch',
                                data=('\n'.join(oids)+'\n').encode()))
        for oid in oids:
            actual, kind, size = output.readline().decode().strip().split()
            size = int(size)
            if actual != oid or kind != 'blob' or size > MAX_BYTES:
                raise ValueError('Invalid or oversized report/configuration blob')
            self.cache[oid] = output.read(size)
            if output.read(1) != b'\n':
                raise ValueError('Invalid Git batch response')

    def json(self, name):
        return json.loads(self.read(name))


def valid_metrics(report):
    def finite_values(value, path):
        # Classification reports contain per-class and averaged metric dictionaries.
        if isinstance(value, dict):
            for key, nested in value.items():
                finite_values(nested, f'{path}.{key}')
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f'Non-finite milestone metric: {path}')

    for split in ('val', 'test'):
        metrics = report.get('metrics', {}).get(split, {})
        score = metrics.get('score')
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError('Missing or non-finite milestone score')
        finite_values(metrics, split)
    if not {'rmse', 'accuracy', 'roc-auc'}.intersection(report['metrics']['test']):
        raise ValueError('Milestone report has no primary metric')


def completed_group(source, row):
    model, dataset = row['model'], safe_path(row['dataset_split'])
    expected_path = f'paper/exp/course/A/{model}/{dataset}/0-evaluation/0.toml'
    if row['config'] != expected_path:
        raise ValueError('Milestone configuration does not match its output directory')
    n_seeds, n_ensembles = int(row.get('n_seeds', 15)), int(row.get('n_ensembles', 3))
    if n_seeds != 15 or n_ensembles not in (0, 3):
        raise ValueError('Milestones require 15 seeds and zero or three ensemble reports')
    evaluation = str(PurePosixPath(expected_path).parent)
    required = [expected_path]
    for seed in range(n_seeds):
        required.extend(f'{evaluation}/{seed}/{name}' for name in ('report.json', 'DONE'))
    ensemble = str(PurePosixPath(evaluation).parent/'0-ensemble-5')
    for index in range(n_ensembles):
        required.extend(f'{ensemble}/{index}/{name}' for name in ('report.json', 'DONE'))
    if any(name not in source.entries for name in required):
        return None
    expected = tomllib.loads(source.read(expected_path).decode())
    if model in ('xgboost','lightgbm','catboost'):
        def decode(value):
            if isinstance(value, dict):
                return {k:decode(v) for k,v in value.items()}
            if isinstance(value, list):
                return [decode(v) for v in value]
            return None if value == '__null__' else value
        expected = decode(expected)
    if expected['data']['path'] != row['data_directory']:
        raise ValueError('Milestone manifest and configuration data paths differ')
    for seed in range(n_seeds):
        report = source.json(f'{evaluation}/{seed}/report.json')
        baseline = expected | {'seed': seed}
        if (not report_matches(report, baseline, model) if model in ('xgboost','lightgbm','catboost')
                else report['config'] != baseline):
            raise ValueError(f'Wrong seed/configuration in {model}/{dataset}/{seed}')
        valid_metrics(report)
        config = f'{evaluation}/{seed}.toml'
        if config in source.entries:
            required.append(config)
    for index in range(n_ensembles):
        report = source.json(f'{ensemble}/{index}/report.json')
        if (report['config']['seeds'] != list(range(index*5, index*5+5))
                or report['config']['data']['path'] != row['data_directory']):
            raise ValueError('Wrong ensemble membership or data path')
        valid_metrics(report)
        config = f'{ensemble}/{index}.toml'
        if config in source.entries:
            required.append(config)
    prefixes = (f'results/A/stages/runs/{model}/{dataset}/',
                f'results/A/stages/models/{model}/{dataset}/')
    required.extend(name for name in source.entries if name.startswith(prefixes)
                    and PurePosixPath(name).suffix in ('.csv', '.md'))
    return set(required)


def candidates(source, final=False):
    source.preload_reports()
    manifest_path = 'results/A/experiment_manifest.csv'
    rows = list(csv.DictReader(io.StringIO(source.read(manifest_path).decode())))
    keys = [(row['model'], row['dataset_split']) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate milestone manifest entries')
    complete = {key: completed_group(source, row) for key, row in zip(keys, rows)}
    original_rows = dict(zip(keys, rows))
    events = []

    def add(id, title, selected=(), extras=(), details=None):
        selected = list(selected)
        if any(complete[(row['model'], row['dataset_split'])] is None for row in selected):
            return
        if any(name not in source.entries for name in extras):
            return
        files = set(extras)
        for row in selected:
            files.update(complete[(row['model'], row['dataset_split'])])
        groups = [{'model':r['model'], 'dataset_split':r['dataset_split'],
                   'n_seeds':15, 'n_ensembles':int(r.get('n_ensembles', 3))} for r in selected]
        evidence = {name: source.entries[name][2] for name in sorted(files)}
        for name in files:
            source.read(name)
        semantic = {'id':id, 'groups':groups, 'evidence':evidence, 'details':details or {}}
        digest = hashlib.sha256(json.dumps(semantic, sort_keys=True).encode()).hexdigest()
        events.append({'id':id, 'title':title, 'files':files, 'groups':groups,
                       'details':details or {}, 'digest':digest})

    receipt = 'results/A/logs/shared_tabred_prepared.json'
    if receipt in source.entries:
        data = source.json(receipt)
        if data.get('completed_at') and set(data.get('datasets', {})) == TABRED:
            add('tabred-data-ready', '7个TabReD数据集准备与校验完成',
                extras=(receipt, 'results/A/TABRED_DATA_PREPARATION.md'),
                details={'datasets':sorted(TABRED), 'completed_at':data['completed_at'],
                         'available_dataset_splits':data.get('available_dataset_splits'),
                         'available_model_configs':data.get('available_model_configs'),
                         'note':'数据准备完成，不代表训练完成。'})

    def scope(datasets, models):
        selected = [r for r in rows if r['model'] in models
                    and r['dataset_split'].split('/')[-1] in datasets]
        return selected if len(selected) == len(datasets)*len(models) else []

    public = scope(COMMON9[:7], MODELS[:2])
    if public:
        add('phase1-public7', '阶段一首批7个数据集完成：MLP/TabM，210次训练及42份集成', public)
    shared = scope(COMMON9, MODELS[:2])
    if shared:
        phase_files = [name for name in ('results/A/stages/phases/priority.csv',
                                        'results/A/stages/phases/priority.md') if name in source.entries]
        add('common9-baselines', 'common9对照完成：MLP/TabM，270次训练及54份集成', shared, phase_files,
            details={'note':'此阶段完成不代表任务A全部完成。'})

    audit = 'results/A/phase1_assessment/metadata.json'
    if audit in source.entries and public:
        metadata = source.json(audit)
        if (metadata.get('n_datasets') == 7 and metadata.get('n_models') == 2
                and metadata.get('seeds') == list(range(15))
                and metadata.get('audited_training_reports') == 210
                and metadata.get('audited_ensemble_reports') == 42):
            extras = [name for name in source.entries if name.startswith('results/A/phase1_assessment/')
                      and (PurePosixPath(name).suffix in ('.csv', '.md', '.json') or name.endswith('/DONE'))]
            if all(f'results/A/phase1_assessment/{name}' in extras
                   for name in ('comparison.csv', 'summary.csv', 'overall.csv', 'report_audit.csv')):
                audit_rows = list(csv.DictReader(io.StringIO(source.read('results/A/phase1_assessment/report_audit.csv').decode())))
                if len(audit_rows) != 252 or any(row.get(key) != 'True' for row in audit_rows
                                               for key in ('config_matches','metadata_matches','metrics_finite')):
                    raise ValueError('Phase-one comparison audit is incomplete or invalid')
                add('phase1-paper-comparison', '首批7个数据集与论文结果的一致性对比完成', public, extras,
                    {'note':'对比完成不等同于所有指标精确复现；结论和偏差见评估文档。'})

    four = scope(COMMON9, MODELS)
    if four:
        add('common9-four-models', 'common9四深度模型对照实验完成：540次训练及108份集成', four)
    if len({r['dataset_split'] for r in rows}) == 83 and len(rows) == 327:
        add('main43-core', 'main43现有核心配置完成：327组、4905次训练及981份集成', rows,
            details={'note':'尚需核对Mercedes的5份TabM_mini替代配置及GBDT等后续任务，不能称任务A全部完成。'})
    if len({r['dataset_split'] for r in rows}) == 83 and len(rows) == 332:
        add('main43-core', 'main43四模型及Mercedes替代实验完成：332组、4980次训练及996份集成', rows,
            details={'note':'四模型核心完成；GBDT与选做实验单独验收。'})

    # Subsequent GBDT/analysis scopes can declare a reviewed milestone explicitly.
    for name in sorted(source.entries):
        if not name.startswith('results/A/milestones/declarations/') or not name.endswith('.json'):
            continue
        declaration = source.json(name)
        if declaration.get('status') != 'completed':
            continue
        id, title = declaration['id'], declaration['title']
        if not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,79}', id) or '\n' in title or not 1 <= len(title) <= 160:
            raise ValueError('Invalid declared milestone identity/title')
        selected = declaration['groups']
        if not selected or not declaration.get('files'):
            raise ValueError('Declared milestones require completed groups and result evidence')
        for row in selected:
            key = (row['model'], row['dataset_split'])
            if key in original_rows:
                original = original_rows[key]
                if (row['config'] != original['config'] or row['data_directory'] != original['data_directory']
                        or int(row.get('n_seeds',15)) != int(original.get('n_seeds',15))
                        or int(row.get('n_ensembles',3)) != int(original.get('n_ensembles',3))):
                    raise ValueError('Declared milestone changes an existing group scope')
            if key not in complete:
                complete[key] = completed_group(source, row)
            if complete[key] is None:
                raise ValueError('Declared milestone contains unfinished experiments')
        extras = [name, *declaration['files']]
        for file in extras:
            safe_path(file)
            if not file.startswith('results/A/') or PurePosixPath(file).suffix not in ('.json','.csv','.md','.png','.pdf'):
                raise ValueError('Invalid declared milestone result file')
        add('declared-'+id, title, selected, extras)

    if final:
        done = [r for r in rows if complete[(r['model'],r['dataset_split'])] is not None]
        unfinished = [{'model':r['model'],'dataset_split':r['dataset_split']} for r in rows
                      if complete[(r['model'],r['dataset_split'])] is None]
        add('final-backup', '实验收尾：归档已完成结果与未完成清单', done,
            details={'unfinished_configs':unfinished, 'note':'收尾备份不是全部实验完成声明。'})
    return events


def write_commit(repository, parent, source, event, index):
    artifacts = {name:source.entries[name] for name in event['files']}
    for name, entry in source.entries.items():
        if name.startswith('results/A/scripts/') and PurePosixPath(name).name in REPRO:
            source.read(name)
            artifacts[name] = entry
    for name in ('results/A/experiment_manifest.csv', 'results/A/AUTO_COMMIT.md',
                 'results/A/PUBLISH_MILESTONES.md', 'results/A/logs/public_metadata_exceptions.json',
                 'results/A/logs/public_data_receipt.json', 'results/A/CORE_RECOVERY.md',
                 'results/A/gbdt_manifest.csv','results/A/DEFERRED_PREPARATION.md',
                 'results/A/logs/gbdt_reference_audit.json','results/A/logs/mercedes_prepared.json',
                 'results/A/logs/runtime_policy.json','results/A/RENEWAL_20261223.md',
                 'results/A/RUNTIME_STABILITY.md','results/A/GPU_RAM_RECOVERY.md',
                 'results/A/GBDT_CPU_GPU.md','results/A/gbdt_cpu_gpu_assessment.csv',
                 'results/A/GBDT_DEVICES.md','results/A/gbdt_execution_plan.json',
                 'results/A/logs/gbdt_device_environment.json'):
        if name in source.entries:
            artifacts[name] = source.entries[name]
    info = {'id':event['id'], 'title':event['title'], 'source_head':source.revision,
            'evidence_digest':event['digest'], 'groups':event['groups'],
            'evidence_files':{name:source.entries[name][2] for name in sorted(event['files'])},
            'details':event['details'], 'n_training_reports':sum(g['n_seeds'] for g in event['groups']),
            'n_ensemble_reports':sum(g['n_ensembles'] for g in event['groups'])}
    index['events'][event['id']] = {'digest':event['digest'], 'title':event['title'],
                                 'source_head':source.revision,
                                 'evidence':f'results/A/milestones/{event["id"]}.json'}
    parent_tree = Tree(repository, parent)
    old_log = parent_tree.read('results/A/LOG.md').decode() if 'results/A/LOG.md' in parent_tree.entries else '# A：里程碑记录\n'
    note = (f'\n## {event["title"]}\n\n- 本地来源：`{source.revision}`。\n'
            f'- 训练报告：{info["n_training_reports"]}；集成报告：{info["n_ensemble_reports"]}。\n'
            f'- 可复查证据：`results/A/milestones/{event["id"]}.json`。\n'
            '- 本地细粒度历史保留，GitHub以里程碑组织新增提交。\n')
    generated = {INDEX:json.dumps(index,ensure_ascii=False,sort_keys=True,indent=2)+'\n',
                 f'results/A/milestones/{event["id"]}.json':json.dumps(info,ensure_ascii=False,sort_keys=True,indent=2)+'\n',
                 'results/A/LOG.md':old_log+note}
    for name, content in generated.items():
        if len(content.encode()) > MAX_BYTES:
            raise ValueError('Generated milestone evidence exceeds 10 MB')
        oid=git(repository,'hash-object','-w','--stdin',data=content.encode()).decode().strip()
        artifacts[name]=('100644','blob',oid)
    with tempfile.TemporaryDirectory(dir=Path(repository).parent) as temporary:
        env=os.environ|{'GIT_INDEX_FILE':str(Path(temporary)/'index')}
        git(repository,'read-tree',parent,env=env)
        records = []
        for name,(mode,kind,oid) in sorted(artifacts.items()):
            if kind!='blob' or mode not in ('100644','100755'):
                raise ValueError('Milestone contains non-regular evidence')
            safe_path(name)
            records.append(f'{mode} {oid}\t{name}\0'.encode())
        git(repository,'update-index','-z','--index-info',data=b''.join(records),env=env)
        tree=git(repository,'write-tree',env=env).decode().strip()
    message=(f'[A] result: {event["title"]}\n\n'
             f'完成范围：{len(event["groups"])}个模型配置，{info["n_training_reports"]}份训练报告，'
             f'{info["n_ensemble_reports"]}份集成报告。\n'
             f'证据：results/A/milestones/{event["id"]}.json；含对应配置、DONE、报告和阶段汇总。\n'
             f'Source-Head: {source.revision}\nMilestone-Id: {event["id"]}\n'
             f'Evidence-Digest: {event["digest"]}\n')
    return git(repository,'commit-tree',tree,'-p',parent,data=message.encode()).decode().strip()


def prepare(repository, source_head, parent, final=False):
    source, base = Tree(repository,source_head), Tree(repository,parent)
    index=base.json(INDEX) if INDEX in base.entries else {'version':1,'events':{}}
    events=candidates(source,final=final)
    head, prepared=parent,[]
    for event in events:
        if index['events'].get(event['id'],{}).get('digest')==event['digest']:
            continue
        head=write_commit(repository,head,source,event,index)
        prepared.append({'id':event['id'],'title':event['title'],'commit':head,
                         'source_head':source_head,'evidence_files':len(event['files']),
                         'model_configs':len(event['groups'])})
    return {'version':1,'source_head':source_head,'base_head':parent,
            'prepared_head':head,'milestones':prepared,'final_backup':final}
