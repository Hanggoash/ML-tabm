"""Read fresh two-host ownership, process and log evidence without restarting jobs."""
import collections
import datetime as dt
import json
from pathlib import Path

from coordinate_dual_mac_a import local_status, remote_status
from queue_gbdt_local_a import completed

ROOT = Path(__file__).resolve().parents[3]


def main():
    ledger = json.loads((ROOT / 'results/A/gbdt_dual_assignments.json').read_text())
    plan = json.loads((ROOT / 'results/A/gbdt_local_execution_plan.json').read_text())
    owners = {h: set(v) for h, v in ledger['assignments'].items()}
    assert owners['primary'].isdisjoint(owners['mini111'])
    assert owners['primary'] | owners['mini111'] == set(ledger['remaining_seed_ids'])
    done = [t for t in plan['tasks'] if completed(t)]
    result = {'checked_at': dt.datetime.now().astimezone().isoformat(), 'overlap': 0,
        'completed_seeds': len(done), 'pending_seeds': len(plan['tasks']) - len(done),
        'completed_by_model': dict(collections.Counter(t['row']['model'] for t in done)), 'hosts': {}}
    for host, reader in [('primary', local_status), ('mini111', remote_status)]:
        try:
            status = reader()
            assert set(status.get('completed_seed_ids', [])) <= owners[host]
            workers = status.get('active') or []
            if isinstance(workers, dict):
                workers = [workers]
            for worker in workers:
                assert worker['task'] in owners[host]
            result['hosts'][host] = {k: v for k, v in status.items() if k != 'completed_seed_ids'}
        except Exception as error:
            result['hosts'][host] = {'error': str(error)}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
