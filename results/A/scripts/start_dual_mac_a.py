"""Launch one Task A service through launchd, with no automatic failure retry."""
import argparse
import json
import os
from pathlib import Path
import plistlib
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', choices=('primary', 'mini111'), required=True)
    parser.add_argument('--service', choices=('queue', 'coordinator', 'recorder', 'publisher'), default='queue')
    parser.add_argument('--backend', choices=('launchd', 'subprocess'), default='launchd')
    args = parser.parse_args()
    config_path = ROOT / f'paper/local/a-dual-host/{args.host}/host.json'
    config = json.loads(config_path.read_text())
    if ROOT != Path(config['execution_root']) or subprocess.check_output(
            ['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip() != 'A':
        raise RuntimeError('Expected configured Task A root')
    if args.host != 'primary' and args.service != 'queue':
        raise RuntimeError('Only primary may synchronize or commit')
    stage = config_path.parent
    if (stage / 'STOP').exists():
        raise RuntimeError('STOP requires inspection')
    if args.service == 'queue':
        processes = subprocess.check_output(['ps', '-axo', 'pid,command'], text=True)
        if any('gbdt_hybrid_worker_a.py --plan ' + str(ROOT) in line for line in processes.splitlines()):
            raise RuntimeError('Existing training worker; inspect ownership before launching')
    script = {'queue': 'queue_gbdt_dual_a.py', 'coordinator': 'coordinate_dual_mac_a.py',
              'recorder': 'record_local_a.py', 'publisher': 'publish_local_a.py'}[args.service]
    command = [str(ROOT / 'paper/local/a-gbdt-tabr-env/bin/python'), '-u',
               str(ROOT / 'results/A/scripts' / script)]
    if args.service == 'queue':
        command += ['--config', str(config_path)]
    if args.service in ('queue', 'coordinator'):
        command = ['/usr/bin/caffeinate', '-i', *command]
    label = f'com.tabm.a.dual.{args.host}.{args.service}'
    domain = f'gui/{os.getuid()}'
    if args.backend == 'launchd' and subprocess.run(['launchctl', 'print', domain + '/' + label], capture_output=True).returncode == 0:
        raise RuntimeError('Service registered; inspect before restarting')
    agents = Path.home() / 'Library/LaunchAgents'
    agents.mkdir(parents=True, exist_ok=True)
    plist = agents / (label + '.plist')
    environment = {'PATH': '/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin',
                   'PYTHONDONTWRITEBYTECODE': '1', **config['environment']}
    if args.backend == 'subprocess':
        from gbdt_execution_a import atomic_json
        from start_local_a import locked
        lock = {'queue': stage / 'queue.lock', 'coordinator': ROOT / 'paper/local/a-dual-host/coordinator.lock',
                'recorder': ROOT / 'paper/local/a-stage-recorder/daemon.lock',
                'publisher': ROOT / 'paper/local/a-stage-publisher/daemon.lock'}[args.service]
        if locked(lock):
            raise RuntimeError('Existing service owns its lock')
        with (stage / (args.service + '.stdout.log')).open('a') as out, \
                (stage / (args.service + '.stderr.log')).open('a') as err:
            process = subprocess.Popen(command, cwd=ROOT, env=os.environ | environment,
                stdin=subprocess.DEVNULL, stdout=out, stderr=err, start_new_session=True)
        record = {'backend': args.backend, 'pid': process.pid, 'command': command,
                  'state': 'started_pending_validation'}
        atomic_json(stage / (args.service + '.launch.json'), record)
        print(json.dumps(record))
        return
    value = {'Label': label, 'ProgramArguments': command, 'WorkingDirectory': str(ROOT),
             'RunAtLoad': True, 'KeepAlive': False, 'ProcessType': 'Background',
             'EnvironmentVariables': environment,
             'StandardOutPath': str(stage / (args.service + '.stdout.log')),
             'StandardErrorPath': str(stage / (args.service + '.stderr.log'))}
    plist.write_bytes(plistlib.dumps(value))
    subprocess.run(['launchctl', 'bootstrap', domain, str(plist)], check=True)
    print(subprocess.check_output(['launchctl', 'print', domain + '/' + label], text=True))


if __name__ == '__main__':
    main()
