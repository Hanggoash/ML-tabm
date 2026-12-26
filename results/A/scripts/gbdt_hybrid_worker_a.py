"""Run one original seed on its assigned device, then publish a complete directory."""
import argparse
import copy
import datetime as dt
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import socket
import sys

# Avoid recreating disposable bytecode on the constrained training volume.
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
import uuid

from gbdt_execution_a import atomic_json, digest, execution_config, report_matches, task_id
from gbdt_worker_a import configure_project

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--task', required=True)
    parser.add_argument('--device', choices=('cpu', 'gpu'), required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--gpu-ram-part', type=float, choices=(0.4,0.8), default=0.4)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    task = next(t for t in plan['tasks'] if t['id'] == args.task)
    row, seed = task['row'], task['seed']
    import hashlib
    if hashlib.sha256((ROOT/row['source_config']).read_bytes()).hexdigest() != row['source_sha256']:
        raise ValueError('Pinned original configuration changed')
    lib = configure_project(row['repository'])
    os.environ['CUDA_VISIBLE_DEVICES'] = '0' if args.device == 'gpu' else ''
    cache = ROOT/'paper/local/a-hybrid/cache'/row['repository']
    cache.mkdir(parents=True, exist_ok=True)
    lib.CACHE_DIR = cache
    if row['repository'] == 'tabr':
        lib.env.CACHE_DIR = cache
    else:
        lib.util.CACHE_DIR = cache
    lib.backup_output = lambda *_: None
    lib.util.backup_output = lambda *_: None
    base = lib.load_config((ROOT/row['config']).with_suffix(''))
    base['seed'] = seed
    target = (ROOT/row['config']).parent/str(seed)
    if not target.is_relative_to(ROOT/'paper/exp/course/A'):
        raise ValueError('Output must remain under course/A')
    if (target/'DONE').exists() and not args.smoke:
        report = json.loads((target/'report.json').read_text())
        if not report_matches(report, base, row['model']):
            raise ValueError('Existing completed result has unexpected settings')
        print('REUSED '+task_id(row, seed), flush=True)
        return
    if target.exists() and not args.smoke:
        raise ValueError('Incomplete result retained; inspect before restarting')
    config = execution_config(base, row['model'], row['repository'], args.device,args.gpu_ram_part)
    if args.smoke:
        config['model']['iterations' if row['model'] == 'catboost' else 'n_estimators'] = 8
        for section in ('model', 'fit'):
            for key in ('early_stopping_rounds', 'stopping_rounds'):
                if key in config[section]:
                    config[section][key] = 2
    directory = ROOT/'paper/local/a-hybrid'/('smoke' if args.smoke else 'attempts')
    output = directory/row['model']/row['dataset_split']/f'{seed}-{args.device}-{uuid.uuid4().hex[:8]}'
    output.parent.mkdir(parents=True, exist_ok=True)
    module = importlib.import_module(f'bin.{row["model"]}_')
    if row['model'] == 'lightgbm' and args.device == 'gpu':
        # The old official validation only knows the OpenCL name "gpu".
        # Validate the CUDA alias as GPU, while training retains "cuda".
        if row['repository'] == 'tabred':
            original_check = module._check_config
            def check(value):
                checked = copy.deepcopy(value)
                checked['model']['device_type'] = 'gpu'
                original_check(checked)
            module._check_config = check
        else:
            original_check = module.Config.__post_init__
            def check(value):
                value.model['device_type'] = 'gpu'
                try:
                    original_check(value)
                finally:
                    value.model['device_type'] = 'cuda'
            module.Config.__post_init__ = check
    training_config = copy.deepcopy(config)
    xgboost_threads = None
    worker_id = os.environ.get('TABM_WORKER_ID')
    if (args.device == 'cpu' and worker_id in ('primary', 'mini111')
            and row['model'] == 'xgboost' and row['repository'] == 'tabred'):
        host_config = ROOT / 'paper/local/a-dual-host' / worker_id / 'host.json'
        xgboost_threads = json.loads(host_config.read_text()).get('xgboost_threads')
        if xgboost_threads is not None:
            if type(xgboost_threads) is not int or not 1 <= xgboost_threads <= 4:
                raise ValueError('Expected one to four XGBoost CPU threads')
            training_config['model']['n_jobs'] = xgboost_threads
    report = module.main(copy.deepcopy(training_config), output)
    if report is None or report['config'] != training_config:
        raise ValueError('Official function changed the executed configuration')
    for part in ('val', 'test'):
        score = report['metrics'][part]['score']
        if not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError('Nonfinite primary score')
    if not all((output/name).is_file() for name in ('DONE', 'report.json', 'predictions.npz')):
        raise ValueError('Official function did not finish all required artifacts')
    report['execution'] = {
        'schema': 'gbdt-devices-v1', 'device': args.device, 'host': socket.gethostname(),
        'worker_id': worker_id,
        'platform': platform.platform(), 'repository': row['repository'],
        'task': args.task, 'base_config_sha256': digest(base),
        'executed_config_sha256': digest(config), 'source_sha256': row['source_sha256'],
        'packages': {name: importlib.metadata.version(name)
                     for name in (row['model'], 'numpy', 'scikit-learn', 'scipy', 'pandas')},
        'finished_at': dt.datetime.now().astimezone().isoformat(),
        'note': 'Device-adapted remaining seed; earlier completed CPU results are preserved.'}
    if xgboost_threads is not None:
        # The running v1 queue verifies the pinned configuration. Keep it in
        # report.config and record the applied CPU-only resource override.
        report['config'] = config
        report['execution']['xgboost_cpu_threads'] = xgboost_threads
        report['execution']['effective_config_sha256'] = digest(training_config)
    atomic_json(output/'report.json', report)
    if args.smoke:
        print('SMOKE_COMPLETED '+json.dumps({'task': args.task, 'output': str(output)}), flush=True)
    else:
        if not report_matches(report, base, row['model']):
            raise ValueError('Provenance validation failed')
        target.parent.mkdir(parents=True, exist_ok=True)
        os.rename(output, target)
        print('COMPLETED '+args.task, flush=True)


if __name__ == '__main__':
    main()
