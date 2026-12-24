"""Verify exact missing-seed coverage, preserved reports, CPU settings and live locks."""
import collections
import hashlib
import json
from pathlib import Path
import subprocess

from gbdt_execution_a import atomic_json, execution_config, report_matches
from gbdt_worker_a import decode_nulls
from prepare_a import load_config
from queue_gbdt_local_a import completed, ordered
from start_local_a import locked

ROOT = Path(__file__).resolve().parents[3]


def main():
    plan = json.loads((ROOT / 'results/A/gbdt_local_execution_plan.json').read_text())
    snapshot = Path(plan['source_snapshot'])
    tasks = plan['tasks']
    assert len(tasks) == 3690 and len({t['id'] for t in tasks}) == 3690
    preserved = [t for t in tasks if t['status'] == 'preserved']
    pending = [t for t in tasks if t['status'] == 'pending']
    assert len(preserved) == 1679 and len(pending) == 2011
    assert {t['id'] for t in pending} == set(plan['initial_remaining_seed_ids'])
    configs = {}
    for task in tasks:
        row = task['row']
        if row['config'] not in configs:
            assert hashlib.sha256((ROOT / row['source_config']).read_bytes()).hexdigest() == row['source_sha256']
            config = decode_nulls(load_config(ROOT / row['config']))
            configs[row['config']] = config
            assert execution_config(config, row['model'], row['repository'], 'cpu') == config
            thread_key = {'lightgbm': 'n_jobs', 'xgboost': 'n_jobs', 'catboost': 'thread_count'}[row['model']]
            assert config['model'][thread_key] == (1 if row['model'] == 'xgboost' else 4)
        if task['status'] == 'preserved':
            target = (ROOT / row['config']).parent / str(task['seed'])
            source = (snapshot / row['config']).parent / str(task['seed'])
            assert completed(task)
            for name in ('report.json', 'DONE'):
                assert (target / name).read_bytes() == (source / name).read_bytes()
            assert (source / 'predictions.npz').is_file()
    assert len(configs) == 246
    sequence = ordered(pending)
    assert len(sequence) == 2011 and {t['id'] for t in sequence} == {t['id'] for t in pending}
    assert sequence[0]['row']['model'] == 'lightgbm'
    assert locked(ROOT / 'paper/local/a-local-runner/queue.lock')
    assert locked(Path('/Volumes/Jason512/TabM/ML-tabm/paper/local/a-hybrid/cpu.lock'))
    # A real competing controller must fail its exclusive lock before training.
    result = subprocess.run([str(ROOT / 'paper/local/a-gbdt-tabr-env/bin/python'),
        str(ROOT / 'results/A/scripts/queue_gbdt_local_a.py')], cwd=ROOT,
        text=True, capture_output=True, timeout=30)
    assert result.returncode != 0 and 'BlockingIOError' in result.stderr
    assert 'LOCAL_STARTED' not in result.stdout
    status = {'preserved_reports_verified': 1679, 'pending_seeds_verified': 2011,
        'source_configs_verified': 246, 'cpu_configs_unchanged': True,
        'cpu_threads_by_model': {'xgboost': 1, 'lightgbm': 4, 'catboost': 4},
        'second_controller_rejected': True, 'old_and_new_cpu_locks_held': True,
        'pending_by_model': dict(collections.Counter(t['row']['model'] for t in pending)),
        'optional_experiments': False, 'server_required': False}
    atomic_json(ROOT / 'results/A/logs/local_resume_validation.json', status)
    print(json.dumps(status, ensure_ascii=False))


if __name__ == '__main__':
    main()
