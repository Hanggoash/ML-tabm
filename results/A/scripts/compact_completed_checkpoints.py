"""Preview completed-checkpoint compaction; application requires user approval."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / 'paper'
RESULTS = ROOT / 'results/A'
COURSE = PAPER / 'exp/course/A'
POLICY = RESULTS / 'logs/checkpoint_retention_policy.json'


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def validate_ready(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError('Checkpoint must be a regular self-generated file')
    path = path.resolve()
    if not path.is_relative_to(COURSE.resolve()) or path.name != 'checkpoint.pt':
        raise ValueError('Checkpoint must be under paper/exp/course/A')
    seed = int(path.parent.name)
    evaluation = path.parent.parent
    if not 0 <= seed < 15 or evaluation.name != '0-evaluation':
        raise ValueError('Expected a Task A evaluation seed 0–14')
    for number in range(15):
        directory = evaluation / str(number)
        if not all((directory / name).is_file() for name in ('DONE', 'report.json', 'predictions.npz')):
            raise ValueError('All 15 seeds must be complete before compaction')
    for number in range(3):
        directory = evaluation.parent / '0-ensemble-5' / str(number)
        if not all((directory / name).is_file() for name in ('DONE', 'report.json')):
            raise ValueError('All three five-model ensembles must be complete')
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib
    expected = tomllib.loads((evaluation / '0.toml').read_text()) | {'seed': seed}
    report = json.loads((path.parent / 'report.json').read_text())
    if report['config'] != expected or expected.get('head_selection') is not False:
        raise ValueError('Completed configuration differs from the prepared Task A configuration')
    return path


def prepare(path, target_directory):
    path = validate_ready(path)
    info = path.stat()
    source_hash = digest(path)
    sys.path.insert(0, str(PAPER))
    import torch
    torch.set_num_threads(1)
    # Only the project's own completed checkpoints pass validate_ready above.
    original = torch.load(path, map_location='cpu', weights_only=False)
    if 'optimizer' not in original:
        return {'status': 'already_compacted', 'source': str(path), 'source_bytes': info.st_size}
    model = original.get('model')
    if not isinstance(model, dict) or not all(isinstance(value, torch.Tensor) for value in model.values()):
        raise ValueError('Unexpected model state schema')
    compact = {key: value for key, value in original.items() if key != 'optimizer'}
    target_directory.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(prefix='.checkpoint-compact-', suffix='.pt', dir=target_directory)
    os.close(handle)
    target = Path(temporary_name)
    try:
        torch.save(compact, target)
        restored = torch.load(target, map_location='cpu', weights_only=False)
        if set(restored) != set(original) - {'optimizer'} or set(restored['model']) != set(model):
            raise ValueError('Compacted checkpoint schema changed unexpectedly')
        if not all(torch.equal(model[key], restored['model'][key]) for key in model):
            raise ValueError('Model weights or buffers changed during compaction')
        current = path.stat()
        if current.st_size != info.st_size or current.st_mtime_ns != info.st_mtime_ns or digest(path) != source_hash:
            raise ValueError('Source checkpoint changed during preparation')
        with target.open('rb') as stream:
            os.fsync(stream.fileno())
        return {'status': 'prepared', 'source': str(path), 'source_bytes': info.st_size,
                'source_mtime_ns': info.st_mtime_ns, 'source_sha256': source_hash,
                'prepared': str(target), 'prepared_bytes': target.stat().st_size,
                'prepared_sha256': digest(target), 'weights_and_buffers_identical': True,
                'removed_key': 'optimizer'}
    except BaseException:
        target.unlink(missing_ok=True)
        raise


def apply(plan):
    if not POLICY.exists() or json.loads(POLICY.read_text()).get('compact_optimizer_after_done') is not True:
        raise PermissionError('User approval is required before discarding optimizer state')
    if plan['status'] != 'prepared':
        return plan
    source = validate_ready(Path(plan['source']))
    target = Path(plan['prepared'])
    info = source.stat()
    if (info.st_size != plan['source_bytes'] or info.st_mtime_ns != plan['source_mtime_ns']
            or digest(source) != plan['source_sha256'] or digest(target) != plan['prepared_sha256']):
        raise ValueError('Checkpoint fingerprint changed; refusing replacement')
    os.replace(target, source)
    directory = os.open(source.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return plan | {'status': 'compacted', 'saved_bytes': plan['source_bytes'] - plan['prepared_bytes']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path, nargs='?')
    parser.add_argument('--all-completed', action='store_true')
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    if subprocess.check_output(['git', '-C', str(ROOT), 'branch', '--show-current'], text=True).strip() != 'A':
        raise RuntimeError('Expected branch A')
    if args.all_completed and not args.apply:
        parser.error('Bulk mode requires --apply and an explicit user-approved policy')
    if not args.all_completed and args.checkpoint is None:
        parser.error('Provide one completed checkpoint for a preview')
    if args.apply and (not POLICY.exists() or json.loads(POLICY.read_text()).get('compact_optimizer_after_done') is not True):
        raise PermissionError('User approval is required before discarding optimizer state')
    files = sorted(COURSE.rglob('checkpoint.pt')) if args.all_completed else [args.checkpoint]
    records = []
    for path in files:
        try:
            validate_ready(path)
        except (ValueError, OSError) as error:
            if not args.all_completed:
                raise
            records.append({'source': str(path), 'status': 'skipped', 'reason': str(error)})
            continue
        directory = path.parent if args.apply else RESULTS / 'logs/checkpoint_compaction_preview'
        plan = prepare(path, directory)
        record = apply(plan) if args.apply else plan
        records.append(record)
        if not args.all_completed:
            print(json.dumps(record, ensure_ascii=False))
    logs = RESULTS / 'logs'
    logs.mkdir(exist_ok=True)
    with (logs / 'checkpoint_compaction.jsonl').open('a') as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
    if args.all_completed:
        print(json.dumps({'compacted': sum(r['status'] == 'compacted' for r in records),
                          'saved_bytes': sum(r.get('saved_bytes', 0) for r in records),
                          'skipped_or_already_compacted': sum(r['status'] != 'compacted' for r in records)}))


if __name__ == '__main__':
    # Hourly patrols and the disk-reserve helper share one writer lock.
    (RESULTS / 'logs').mkdir(parents=True, exist_ok=True)
    with (RESULTS / 'logs/checkpoint_compaction.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main()
