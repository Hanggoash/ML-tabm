"""Summarize local CPU completions promptly and commit source evidence once an hour."""
import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import json
from pathlib import Path
import time

import auto_commit_a as ac
from gbdt_execution_a import atomic_json

ROOT = Path(__file__).resolve().parents[3]
LOCAL_GROUPS = (
    ('将1574个已核验缺失种子无重叠分配至两台Mac并接收完整原始输出', (
        'results/A/scripts/prepare_dual_mac_a.py', 'results/A/scripts/queue_gbdt_dual_a.py',
        'results/A/scripts/coordinate_dual_mac_a.py', 'results/A/scripts/start_dual_mac_a.py',
        'results/A/scripts/check_dual_mac_a.py', 'results/A/gbdt_dual_assignments.json',
        'results/A/scripts/verify_dual_mac_a.py',
        'results/A/DUAL_MAC_RUN.md', 'results/A/logs/gbdt_dual_preparation.json')),
    ('汇总双机CPU结果并保留原始设备来源与未完成项', (
        'results/A/logs/gbdt_dual_status.json',)),
    ('接续最终备份中的2011个缺失GBDT种子到本机CPU并验证原始数据与环境', (
        'results/A/scripts/prepare_local_resume_a.py', 'results/A/scripts/queue_gbdt_local_a.py',
        'results/A/scripts/check_local_resume_a.py', 'results/A/gbdt_local_execution_plan.json',
        'results/A/logs/gbdt_local_preparation.json', 'results/A/logs/gbdt_local_runtime_policy.json',
        'results/A/LOCAL_CPU_RUN.md')),
    ('保留源历史并恢复本机小时细粒度提交与六小时里程碑发布', (
        'results/A/scripts/record_local_a.py', 'results/A/scripts/publish_local_a.py',
        'results/A/scripts/start_local_a.py', 'results/A/scripts/milestone_a.py',
        'results/A/scripts/patrol_local_a.py', 'results/A/logs/local_resume_validation.json')),
    ('更新本机CPU接续进度并明确CPU与GPU结果来源', (
        'results/A/local_cpu_results.csv', 'results/A/logs/gbdt_local_cpu_status.json')),
)
ac.DEFERRED_GROUPS = (*ac.DEFERRED_GROUPS, *LOCAL_GROUPS)
ac.DEFERRED_FILES |= {name for _, names in LOCAL_GROUPS for name in names}


def declare_completed(recorder, plan):
    """A formerly incomplete model/split becomes a milestone only after all 15 seeds."""
    initial = {(t['row']['model'], t['row']['dataset_split']) for t in plan['tasks']
               if t['status'] == 'pending'}
    rows = {(r['model'], r['dataset_split']): r for r in csv.DictReader(
        (ROOT / 'results/A/gbdt_manifest.csv').open())}
    groups = recorder.reports()
    devices = []
    for key, group in sorted(groups.items()):
        if key not in rows:
            continue
        counts = {}
        for report, _ in group['seeds'].values():
            device = report.get('execution', {}).get('device', 'cpu')
            counts[device] = counts.get(device, 0) + 1
        devices.append({'model': key[0], 'dataset_split': key[1],
                        'completed_seeds': len(group['seeds']), 'target_seeds': 15,
                        'cpu_seeds': counts.get('cpu', 0), 'gpu_seeds': counts.get('gpu', 0),
                        'status': 'completed' if len(group['seeds']) == 15 else 'partial'})
        if key not in initial or set(group['seeds']) != set(range(15)):
            continue
        model, split = key
        id_ = f'gbdt-{model}-' + hashlib.sha256(split.encode()).hexdigest()[:12]
        path = ROOT / f'results/A/milestones/declarations/{id_}.json'
        summary = f'results/A/stages/models/{model}/{split}/seeds.csv'
        declaration = {'id': id_, 'title': f'GBDT对照完成：{model} / {split}，15种子',
            'status': 'completed', 'groups': [rows[key]], 'files': [summary],
            'execution_device_counts': counts,
            'note': 'Preserved completed CPU/GPU seeds and filled missing seeds on Mac CPU; no timing experiment.'}
        ac.atomic(path, json.dumps(declaration, ensure_ascii=False, indent=2) + '\n')
    ac.atomic(ROOT / 'results/A/local_cpu_results.csv', ac.csv_text(devices,
        ['model', 'dataset_split', 'completed_seeds', 'target_seeds', 'cpu_seeds', 'gpu_seeds', 'status']))


def cycle(recorder, force=False):
    state = recorder.state_dir
    schedule_path = state / 'schedule.json'
    schedule = json.loads(schedule_path.read_text())
    now = dt.datetime.now().astimezone()
    due = force or now >= dt.datetime.fromisoformat(schedule['next_commit_at'])
    plan = json.loads((ROOT / 'results/A/gbdt_local_execution_plan.json').read_text())
    recorder.run(commit=False)
    declare_completed(recorder, plan)
    status = recorder.run(commit=True) if due else json.loads((state / 'status.json').read_text())
    if due:
        for path in sorted((ROOT / 'results/A/milestones/declarations').glob('gbdt-*.json')):
            if recorder.changed(path):
                declaration = json.loads(path.read_text())
                body = (f'- {declaration["title"]}。\n'
                        f'- 原始报告逐种子归档，汇总：{declaration["files"][0]}。\n'
                        f'- 执行设备种子数：{declaration["execution_device_counts"]}；保留已完成结果，只补原缺项。\n'
                        '- 本组完成不代表完整GBDT排名或所有baseline完成。')
                result = recorder.commit([path, recorder.log(declaration['title'], body)],
                    '[A] result: ' + declaration['title'], body)
                if result:
                    status['new_commits'].append(result)
        status['head'] = ac.git(ROOT, 'rev-parse', 'HEAD').stdout.strip()
        finished = dt.datetime.now().astimezone()
        schedule['next_commit_at'] = (finished + dt.timedelta(hours=1)).isoformat()
        if status['new_commits']:
            schedule['last_commit_at'] = finished.isoformat()
    schedule['commit_interval_seconds'] = 3600
    atomic_json(schedule_path, schedule)
    atomic_json(state / 'status.json', status | schedule | {'local_cpu_source': True})
    return status | schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if ROOT != Path('/Volumes/Jason512/TabM/ML-tabm-local-cpu'):
        raise RuntimeError('Use dedicated external-disk checkout')
    if ac.git(ROOT, 'branch', '--show-current').stdout.strip() != 'A':
        raise RuntimeError('Expected A')
    recorder = ac.Recorder(ROOT)
    with (recorder.state_dir / 'daemon.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        last_signature = None
        while True:
            queue = json.loads((ROOT / 'paper/local/a-local-runner/status.json').read_text())
            signature = (queue['new_completed_seeds'], len(queue['failed']), queue['state'])
            schedule = json.loads((recorder.state_dir / 'schedule.json').read_text())
            due = dt.datetime.now().astimezone() >= dt.datetime.fromisoformat(schedule['next_commit_at'])
            if args.once or signature != last_signature or due:
                try:
                    status = cycle(recorder)
                    print(json.dumps(status, ensure_ascii=False), flush=True)
                    last_signature = signature
                except Exception as error:
                    atomic_json(recorder.state_dir / 'error.json', {'error': str(error),
                        'checked_at': dt.datetime.now().astimezone().isoformat()})
                    raise
            if args.once or (recorder.state_dir / 'STOP').exists():
                return
            if queue['state'] in ('completed', 'completed_with_failures', 'stopped'):
                # Final evidence still waits for the next authorized hourly batch.
                if not due:
                    time.sleep(30)
                    continue
                return
            time.sleep(30)


if __name__ == '__main__':
    main()
