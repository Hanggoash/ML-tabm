"""Queue available Task A core experiments after the existing bootstrap finishes."""
import csv
import datetime as dt
import fcntl
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import signal
import subprocess
import tarfile
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / 'results/A'
LOGS = RESULTS / 'logs'
ZONE = dt.timezone(dt.timedelta(hours=8))
CUTOFF = dt.datetime(2026, 12, 23, 12, 0, tzinfo=ZONE)


def now():
    return dt.datetime.now(ZONE)


def status(state, **details):
    record = {'timestamp': now().isoformat(), 'state': state, **details}
    (LOGS / 'supervisor_status.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record), flush=True)


def other_training():
    output = subprocess.check_output(['ps', '-eo', 'args'], text=True)
    return any(('autodl_bootstrap.sh' in line or 'run_a.py' in line or 'official_worker.py' in line)
               and not line.startswith(('ps ', 'grep ', 'ssh ', 'tmux ', 'bash -c', 'sh -c'))
               for line in output.splitlines())


def prepare_remaining_public_data(rows):
    """Reuse the verified archive without downloading or touching existing datasets."""
    archive = ROOT / 'paper/local/tabm-data.tar'
    receipt = LOGS / 'public_data_receipt.json'
    if not archive.exists() or not receipt.exists():
        return
    evidence = json.loads(receipt.read_text())
    if archive.stat().st_size != evidence['archive_bytes']:
        raise ValueError('Public archive size differs from its verified receipt')
    digest = hashlib.sha256()
    with archive.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != evidence['archive_sha256']:
        raise ValueError('Public archive SHA256 differs from its verified receipt')
    data = ROOT / 'paper/data'
    required = ('info.json', 'Y_train.npy', 'Y_val.npy', 'Y_test.npy')
    wanted = {str((ROOT / 'paper' / row['data_directory']).relative_to(data)) for row in rows}
    wanted = {name for name in wanted if '/' not in name and not all((data / name / file).is_file() for file in required)}
    if shutil.disk_usage(ROOT).free / 2**30 < 12:
        status('skipped_extra_data', reason='Less than 12 GiB free disk')
        return
    prepared = []
    with tempfile.TemporaryDirectory(prefix='a-extra-public-', dir=ROOT / 'paper/local') as temporary:
        staging = Path(temporary)
        with tarfile.open(archive) as contents:
            members = []
            for member in contents:
                path = PurePosixPath(member.name)
                if not path.parts or path.parts[0] not in wanted:
                    continue
                if path.is_absolute() or '..' in path.parts or not (member.isfile() or member.isdir()):
                    raise ValueError(f'Unsafe archive member: {member.name}')
                members.append(member)
            contents.extractall(staging, members=members)
        for name in sorted(wanted):
            if not all((staging / name / file).is_file() for file in required):
                continue
            if (data / name).exists():
                status('skipped_incomplete_existing_data', dataset=name)
                continue
            (staging / name).rename(data / name)
            prepared.append(name)
    status('additional_public_data_prepared', datasets=prepared)


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    with (LOGS / 'supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        branch = subprocess.check_output(['git', '-C', str(ROOT), 'branch', '--show-current'], text=True).strip()
        if branch != 'A':
            raise RuntimeError(f'Expected branch A, found {branch}')
        bootstrap = LOGS / 'bootstrap.log'
        while True:
            if now() >= CUTOFF or (LOGS / 'MONITOR_STOP').exists():
                status('stopped_before_core')
                return
            running = other_training()
            completed = (bootstrap.exists() and 'Priority experiments completed:'
                         in bootstrap.read_text(errors='replace'))
            if not running and completed:
                break
            if running:
                status('waiting_for_existing_pipeline')
            else:
                status('waiting_for_pipeline_recovery',
                       reason='Bootstrap has not completed successfully; keep the handoff alive without restarting training.')
            time.sleep(30)
        if now() >= CUTOFF or (LOGS / 'MONITOR_STOP').exists():
            status('stopped_before_core')
            return
        with (RESULTS / 'experiment_manifest.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        prepare_remaining_public_data(rows)
        available = sorted({row['dataset_split'] for row in rows if all(
            (ROOT / 'paper' / row['data_directory'] / name).is_file()
            for name in ('info.json', 'Y_train.npy', 'Y_val.npy', 'Y_test.npy'))})
        if not available or shutil.disk_usage(ROOT).free / 2**30 < 10:
            status('blocked', reason='No available datasets or less than 10 GiB free disk')
            return
        control = LOGS / 'monitor_workers.txt'
        workers = int(control.read_text().strip()) if control.exists() else 4
        if not 1 <= workers <= 4:
            raise ValueError('monitor_workers.txt must contain 1–4')
        python = ROOT / 'paper/local/a-blackwell-env/bin/python'
        command = [str(python), str(RESULTS / 'scripts/run_a.py'), '--phase', 'core', '--datasets', *available, '--workers', str(workers)]
        status('starting_core', datasets=available, workers=workers, command=command)
        with (LOGS / 'core_pipeline.log').open('a') as stream:
            process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            while process.poll() is None:
                if now() >= CUTOFF or (LOGS / 'MONITOR_STOP').exists():
                    process.send_signal(signal.SIGINT)
                    try:
                        process.wait(timeout=45)
                    except subprocess.TimeoutExpired:
                        status('stop_timeout', pid=process.pid, reason='Inspect child processes; no forced deletion or overwrite')
                        return
                    status('stopped_for_backup', returncode=process.returncode)
                    return
                time.sleep(15)
        status('core_completed' if process.returncode == 0 else 'core_failed', returncode=process.returncode)


if __name__ == '__main__':
    main()
