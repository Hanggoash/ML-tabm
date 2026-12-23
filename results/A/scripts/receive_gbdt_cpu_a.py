"""Validate one external-disk CPU result and atomically add it to the server evidence."""
import argparse
import datetime as dt
import json
from pathlib import Path
import sys
import tarfile
import tempfile
try:
    import tomllib
except ImportError:
    import tomli as tomllib

from gbdt_execution_a import atomic_json, report_matches
from gbdt_worker_a import decode_nulls

ROOT = Path(__file__).resolve().parents[3]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', required=True)
    a = p.parse_args()
    plan = json.loads((ROOT/'results/A/gbdt_execution_plan.json').read_text())
    task = next(t for t in plan['tasks'] if t['id'] == a.task)
    row = task['row']
    stage = ROOT/'paper/local/a-hybrid/inbox'
    stage.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=stage) as temporary:
        directory = Path(temporary)
        with tarfile.open(fileobj=sys.stdin.buffer, mode='r|gz') as archive:
            for member in archive:
                if member.name not in ('report.json', 'predictions.npz', 'DONE') or not member.isfile():
                    raise ValueError('Unexpected transferred member')
                source = archive.extractfile(member)
                with (directory/member.name).open('wb') as target:
                    import shutil
                    shutil.copyfileobj(source, target)
        if not all((directory/name).is_file() for name in ('report.json','predictions.npz','DONE')):
            raise ValueError('Transferred result is incomplete')
        report = json.loads((directory/'report.json').read_text())
        base = decode_nulls(tomllib.loads((ROOT/row['config']).read_text())) | {'seed':task['seed']}
        if report.get('execution', {}).get('device') != 'cpu' or not report_matches(report,base,row['model']):
            raise ValueError('Transferred CPU result failed configuration/provenance checks')
        target = (ROOT/row['config']).parent/str(task['seed'])
        if target.exists():
            if not (target/'DONE').is_file() or json.loads((target/'report.json').read_text()) != report:
                raise ValueError('Conflicting server result; refusing overwrite')
        else:
            import os
            os.rename(directory, target)
            # TemporaryDirectory cleanup tolerates the directory having been moved.
        receipts = ROOT/'results/A/logs/gbdt_cpu_received.json'
        previous = json.loads(receipts.read_text()) if receipts.exists() else {}
        previous[a.task] = {'received_at':dt.datetime.now().astimezone().isoformat(),
                            'source_host':report['execution']['host'], 'output':str(target.relative_to(ROOT))}
        atomic_json(receipts,previous)
        print('RECEIVED '+a.task)


if __name__ == '__main__':
    main()
