"""Back up every server commit locally and publish only verified milestone commits."""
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
from milestone_a import prepare

ROOT = Path(__file__).resolve().parents[3]
REMOTE = 'ssh://root@connect.cqa1.seetacloud.com:21931/root/autodl-tmp/ML-tabm'
DEADLINE = dt.datetime(2026, 12, 23, 12, 10, 21, tzinfo=dt.timezone(dt.timedelta(hours=8)))
PUSH_INTERVAL = 6 * 60 * 60


def publication_due(previous, now, interval=PUSH_INTERVAL, force=False):
    """Retain the due time across polls/restarts; migrate the last published snapshot."""
    scheduled = previous.get('next_push_at')
    if scheduled:
        next_push = dt.datetime.fromisoformat(scheduled)
    elif previous.get('published_head') and previous.get('checked_at'):
        last_push = previous.get('last_push_at') or previous['checked_at']
        next_push = dt.datetime.fromisoformat(last_push) + dt.timedelta(seconds=interval)
    else:
        next_push = now
    return force or now >= next_push, next_push


def command(args, cwd, env=None):
    try:
        return subprocess.run(args, cwd=cwd, env=env, check=True, text=True,
                              capture_output=True, timeout=90).stdout.strip()
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f'{args[0]} {args[1]} failed: {error.stderr.strip()}') from None


def atomic_json(path, value):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    os.replace(pending, path)


def credentials_for(origin):
    gh = shutil.which('gh')
    return (['-c', 'credential.helper=', '-c',
             f'credential.helper=!{shlex.quote(gh)} auth git-credential']
            if gh and origin.startswith('https://github.com/') else [])


def preview_text(plan):
    lines = ['# A：下一批GitHub里程碑预览', '',
             f'- 本地完整来源：`{plan["source_head"]}`。',
             f'- GitHub接续基点：`{plan["base_head"]}`。',
             '- 以下为本机准备的提交；是否已发布以status.json为准。', '']
    for item in plan['milestones']:
        lines.append(f'- `{item["commit"][:12]}` {item["title"]}；'
                     f'{item["model_configs"]}份模型配置，{item["evidence_files"]}个证据文件。')
    if not plan['milestones']:
        lines.append('- 没有新增、验证完成的里程碑，跳过空提交。')
    return '\n'.join(lines)+'\n'


def publish(root=ROOT, http_proxy=None, push_interval=PUSH_INTERVAL, force=False, preview=False):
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
        for key_name in ('user.name', 'user.email'):
            value = command(['git', 'config', key_name], root)
            command(['git', 'config', key_name, value], repository)
        command(['git', 'fetch', REMOTE, 'refs/heads/A:refs/remotes/autodl/A'], repository, env)
        head = command(['git', 'rev-parse', 'refs/remotes/autodl/A'], repository)
        command(['git', 'update-ref', 'refs/heads/source-A', head], repository)
        status_path = state / 'status.json'
        previous = json.loads(status_path.read_text()) if status_path.exists() else {}
        now = dt.datetime.now().astimezone()
        due, next_push = publication_due(previous, now, push_interval, force)
        credentials = credentials_for(origin)
        parent = previous.get('published_head')
        if (due and not preview) or not parent:
            command(['git', *credentials, 'fetch', origin,
                     'refs/heads/A:refs/remotes/github/A'], repository, env)
            parent = command(['git', 'rev-parse', 'refs/remotes/github/A'], repository)
        plan_path = state / 'prepared_plan.json'
        plan = json.loads(plan_path.read_text()) if plan_path.exists() else {}
        if (plan.get('source_head') != head or plan.get('base_head') != parent
                or plan.get('final_backup') != force):
            plan = prepare(repository, head, parent, final=force)
            command(['git', 'update-ref', 'refs/heads/github-milestones-A', plan['prepared_head']], repository)
            atomic_json(plan_path, plan)
            (state / 'PREVIEW.md').write_text(preview_text(plan))
        status = {'checked_at': now.isoformat(),
                  'fetched_head': head, 'published_head': parent,
                  'published_source_head': previous.get('published_source_head') or previous.get('published_head'),
                  'destination': 'GitHub origin/A', 'workspace_updated': False,
                  'publication_policy': 'milestones-v1',
                  'source_backup_ref': 'refs/heads/source-A',
                  'prepared_head': plan['prepared_head'],
                  'pending_milestones': plan['milestones'],
                  'push_status': 'pending' if plan['milestones'] else 'no_new_milestone',
                  'last_push_at': previous.get('last_push_at') or (previous.get('checked_at') if previous.get('published_head') else None),
                  'next_push_at': next_push.isoformat(), 'push_interval_seconds': push_interval}
        atomic_json(status_path, status)
        if not due or preview:
            print(json.dumps(status, ensure_ascii=False), flush=True)
            return status
        if plan['milestones']:
            # The prepared chain descends from the live GitHub A head, never the fine-grained source head.
            command(['git', 'merge-base', '--is-ancestor', parent, plan['prepared_head']], repository)
            command(['git', *credentials, 'push', origin, 'refs/heads/github-milestones-A:refs/heads/A'], repository, env)
            actual = command(['git', *credentials, 'ls-remote', origin, 'refs/heads/A'], repository, env).split()[0]
            if actual != plan['prepared_head']:
                raise RuntimeError('GitHub head differs after milestone push; inspect before retrying')
            status['last_push_at'] = dt.datetime.now().astimezone().isoformat()
            status.update(published_head=actual, published_source_head=head,
                          push_status='published', published_milestones=plan['milestones'], pending_milestones=[])
        status['next_push_at'] = (dt.datetime.now().astimezone() + dt.timedelta(seconds=push_interval)).isoformat()
        atomic_json(status_path, status)
        print(json.dumps(status, ensure_ascii=False), flush=True)
        return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--interval', type=float, default=30)
    parser.add_argument('--push-interval', type=float, default=PUSH_INTERVAL,
                        help='Seconds between GitHub publications (default: 21600 / 6h)')
    parser.add_argument('--force', action='store_true', help='Publish immediately for explicit manual/final backup')
    parser.add_argument('--preview', action='store_true', help='Prepare a local milestone preview without pushing')
    parser.add_argument('--http-proxy', help='Optional existing local HTTP proxy for GitHub')
    args = parser.parse_args()
    if args.interval < 1 or args.push_interval < 1:
        parser.error('intervals must be at least one second')
    if args.force and not args.once:
        parser.error('--force requires --once')
    if args.preview and (args.force or not args.once):
        parser.error('--preview requires --once and cannot be combined with --force')
    state = ROOT/'paper/local/a-stage-publisher'
    state.mkdir(parents=True, exist_ok=True)
    with (state/'daemon.lock').open('a') as lock:
        if not args.once:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                publish(http_proxy=args.http_proxy, push_interval=args.push_interval,
                        force=args.force, preview=args.preview)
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
