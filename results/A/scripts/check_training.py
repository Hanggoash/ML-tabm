"""Connect using the task SSH key, inspect training, and back up small evidence."""
import argparse
import datetime as dt
import json
from pathlib import Path
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[3]
LOCAL = ROOT / 'paper/local/experiment-monitor'
REMOTE = '/root/autodl-tmp/ML-tabm'
SSH = ['ssh', '-i', str(LOCAL / 'id_ed25519'), '-p', '21931',
       '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
       '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=2',
       'root@connect.cqa1.seetacloud.com']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backup', action='store_true')
    args = parser.parse_args()
    LOCAL.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(SSH + [f'cd {REMOTE} && /root/miniconda3/bin/python results/A/scripts/monitor_a.py --save'],
                            capture_output=True, text=True, timeout=90)
    if result.returncode:
        sys.stderr.write(result.stderr)
        raise SystemExit(result.returncode)
    state = json.loads(result.stdout)
    (LOCAL / 'latest.json').write_text(json.dumps(state, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(state, indent=2, ensure_ascii=False))
    if args.backup:
        stamp = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime('%Y%m%d-%H%M%S')
        archive = LOCAL / f'evidence-{stamp}.tar.gz'
        source = """import pathlib, sys, tarfile
root=pathlib.Path('/root/autodl-tmp/ML-tabm')
with tarfile.open(fileobj=sys.stdout.buffer, mode='w|gz') as out:
    for directory in ('paper/exp/course/A', 'results/A'):
        for path in sorted((root/directory).rglob('*')):
            if not path.is_file() or path.is_symlink(): continue
            allowed=(path.name in ('DONE','report.json') or path.suffix in ('.toml','.csv','.md','.py','.sh','.json','.jsonl','.log','.txt'))
            if allowed and path.stat().st_size <= 10*1024*1024:
                out.add(path, arcname=str(path.relative_to(root)), recursive=False)
"""
        with archive.open('wb') as stream:
            process = subprocess.run(SSH + ['/root/miniconda3/bin/python -'], input=source.encode(),
                                     stdout=stream, stderr=subprocess.PIPE, timeout=180)
        if process.returncode:
            sys.stderr.write(process.stderr.decode(errors='replace'))
            raise SystemExit(process.returncode)
        with tarfile.open(archive) as contents:
            for member in contents.getmembers():
                path = Path(member.name)
                if path.is_absolute() or '..' in path.parts or not member.isfile():
                    raise ValueError(f'Unexpected backup member: {member.name}')
        print(f'Backup: {archive} ({archive.stat().st_size} bytes)', file=sys.stderr)


if __name__ == '__main__':
    main()
