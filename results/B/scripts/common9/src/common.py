"""Shared helpers; all writes stay in this experiment folder."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import time

HERE = Path(__file__).resolve().parents[1]
PROJECT = HERE.parents[1]
SERVER = Path('/path/to/TabM')
GIB = 1024 ** 3


def read(path, default=None):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else default


def write(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.' + str(os.getpid()) + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(p)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()


@contextmanager
def lock(path):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('a+') as f:
        try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: yield None
        else:
            # Closing the parent's descriptor must not unlock an inherited child descriptor.
            # flock is released when the last owner closes the shared open-file description.
            try: yield f
            finally: pass


def server_only():
    if not sys.platform.startswith('linux') or PROJECT != SERVER:
        raise SystemExit('Execution allowed only in /path/to/TabM on Linux')


def environment(gpu=None):
    env = os.environ.copy()
    for key in ['SNAPSHOT_PATH', 'TMP_OUTPUT_PATH', 'JSON_OUTPUT_FILE']: env.pop(key, None)
    for key, folder in {'TMPDIR':'tmp', 'TMP':'tmp', 'TEMP':'tmp',
                        'XDG_CACHE_HOME':'cache/xdg', 'TORCH_HOME':'cache/torch',
                        'TORCH_EXTENSIONS_DIR':'cache/extensions', 'CUDA_CACHE_PATH':'cache/cuda',
                        'PYTHONPYCACHEPREFIX':'cache/pycache', 'MPLCONFIGDIR':'cache/matplotlib',
                        'NUMBA_CACHE_DIR':'cache/numba', 'XDG_CONFIG_HOME':'config'}.items():
        p = HERE / 'runtime' / folder; p.mkdir(parents=True, exist_ok=True); env[key] = str(p)
    mapping=read(HERE/'runtime/device-map.json',{})
    visible='' if gpu is None else mapping.get(str(gpu),{}).get('uuid',str(gpu))
    env.update(CUDA_VISIBLE_DEVICES=visible,CUDA_DEVICE_ORDER='PCI_BUS_ID',
               PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
               PYTHONPATH=str(HERE/'src') + os.pathsep + str(HERE/'paper'))
    return env


def connect(path=None):
    p = Path(path or HERE/'runtime/tasks.sqlite3'); p.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(p, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA journal_mode=WAL'); db.execute('PRAGMA synchronous=FULL')
    return db


def event(event_name, **values):
    p = HERE/'logs/events.jsonl'; p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('a') as f: f.write(json.dumps(dict(time=time.time(), event=event_name, **values), allow_nan=False)+'\n')


def toml(config):
    lines = []
    def emit(value, prefix=''):
        if prefix: lines.append('[' + prefix + ']')
        for k, v in value.items():
            if not isinstance(v, dict): lines.append(k + ' = ' + json.dumps(v))
        lines.append('')
        for k, v in value.items():
            if isinstance(v, dict): emit(v, prefix + '.' + k if prefix else k)
    emit(config)
    return '\n'.join(lines)


def safe_output(path):
    p = Path(path).resolve()
    if not p.is_relative_to(HERE): raise ValueError('Output escaped experiment folder: ' + str(p))
    return p
