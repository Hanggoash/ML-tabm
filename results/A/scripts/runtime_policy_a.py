"""Read the verified Task A rental deadline without restarting updated daemons."""
import datetime as dt
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ZONE = dt.timezone(dt.timedelta(hours=8))
DEFAULT_CUTOFF = dt.datetime(2026, 12, 23, 12, 0, tzinfo=ZONE)
DEFAULT_EXPIRY = dt.datetime(2026, 12, 23, 12, 10, 21, tzinfo=ZONE)


def deadlines(root=ROOT):
    path = Path(root)/'results/A/logs/runtime_policy.json'
    if not path.exists():
        return DEFAULT_CUTOFF, DEFAULT_EXPIRY
    value = json.loads(path.read_text())
    if value.get('instance_uuid') != '4f6a469bd1-6aa292b7':
        raise ValueError('Runtime policy refers to a different instance')
    cutoff = dt.datetime.fromisoformat(value['stop_new_training_at'])
    expiry = dt.datetime.fromisoformat(value['instance_expires_at'])
    if (cutoff.utcoffset() != dt.timedelta(hours=8)
            or expiry.utcoffset() != dt.timedelta(hours=8)
            or not dt.timedelta(minutes=5) <= expiry-cutoff <= dt.timedelta(hours=1)):
        raise ValueError('Runtime policy requires timezone and a bounded backup reserve')
    return cutoff, expiry


def training_cutoff(root=ROOT):
    return deadlines(root)[0]


def backup_deadline(root=ROOT):
    return deadlines(root)[1]
