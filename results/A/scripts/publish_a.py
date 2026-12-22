"""Fetch server A commits into an isolated local bare repository and push GitHub A."""
import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
REMOTE = 'ssh://root@connect.cqa1.seetacloud.com:21931/root/autodl-tmp/ML-tabm'
DEADLINE = dt.datetime(2026, 12, 23, 12, 10, 21, tzinfo=dt.timezone(dt.timedelta(hours=8)))


def command(args, cwd, env=None):
    try:
        return subprocess.run(args, cwd=cwd, env=env, check=True, text=True,
                              capture_output=True, timeout=90).stdout.strip()
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f'{args[0]} {args[1]} failed: {error.stderr.strip()}') from None


def publish(root=ROOT, http_proxy=None):
    state = root / 'paper/local/a-stage-publisher'
    state.mkdir(parents=True, exist_ok=True)
    repository = state / 'repository.git'
    origin = command(['git', 'remote', 'get-url', 'origin'], root)
    if origin not in ('https://github.com/Hanggoash/ML-tabm.git', 'git@github.com:Hanggoash/ML-tabm.git'):
        raise RuntimeError('Unexpected GitHub origin; refusing automatic publication')
    key = root / 'paper/local/experiment-monitor/id_ed25519'
    if not key.is_file():
        raise RuntimeError('Existing experiment-monitor SSH key is required')
    env = os.environ | {
        'GIT_SSH_COMMAND': shlex.join(['ssh', '-i', str(key), '-o', 'BatchMode=yes',
                                     '-o', 'ConnectTimeout=15', '-o', 'ServerAliveInterval=15']),
        'GIT_TERMINAL_PROMPT': '0', 'GIT_HTTP_LOW_SPEED_LIMIT': '100', 'GIT_HTTP_LOW_SPEED_TIME': '20'}
    if http_proxy:
        env.update(HTTPS_PROXY=http_proxy, HTTP_PROXY=http_proxy)
    with (state/'publish.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not repository.exists():
            command(['git', 'init', '--bare', str(repository)], root)
        command(['git', 'fetch', REMOTE, 'refs/heads/A:refs/remotes/autodl/A'], repository, env)
        head = command(['git', 'rev-parse', 'refs/remotes/autodl/A'], repository)
        status_path = state / 'status.json'
        previous = json.loads(status_path.read_text()) if status_path.exists() else {}
        status = {'checked_at': dt.datetime.now().astimezone().isoformat(),
                  'fetched_head': head, 'published_head': previous.get('published_head'),
                  'destination': 'GitHub origin/A', 'workspace_updated': False,
                  'push_status': 'published' if previous.get('published_head') == head else 'pending'}
        pending = status_path.with_suffix('.tmp')
        pending.write_text(json.dumps(status, ensure_ascii=False, indent=2)+'\n')
        os.replace(pending, status_path)
        if previous.get('published_head') != head:
            # Normal push rejects divergence; no force option is ever used.
            credentials = []
            gh = shutil.which('gh')
            if gh and origin.startswith('https://github.com/'):
                credentials = ['-c', 'credential.helper=', '-c',
                               f'credential.helper=!{shlex.quote(gh)} auth git-credential']
            command(['git', *credentials, 'push', origin, 'refs/remotes/autodl/A:refs/heads/A'], repository, env)
        status.update(published_head=head, push_status='published')
        pending.write_text(json.dumps(status, ensure_ascii=False, indent=2)+'\n')
        os.replace(pending, status_path)
        print(json.dumps(status, ensure_ascii=False), flush=True)
        return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--interval', type=float, default=30)
    parser.add_argument('--http-proxy', help='Optional existing local HTTP proxy for GitHub')
    args = parser.parse_args()
    if args.interval < 1:
        parser.error('interval must be at least one second')
    state = ROOT/'paper/local/a-stage-publisher'
    state.mkdir(parents=True, exist_ok=True)
    with (state/'daemon.lock').open('a') as lock:
        if not args.once:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                publish(http_proxy=args.http_proxy)
            except Exception as error:
                (state/'error.json').write_text(json.dumps({'error': str(error)}, ensure_ascii=False)+'\n')
                print(f'Publish error: {error}', flush=True)
                if args.once:
                    raise
            if args.once or (state/'STOP').exists() or dt.datetime.now(dt.timezone.utc) >= DEADLINE:
                return
            time.sleep(args.interval)


if __name__ == '__main__':
    main()
