"""Permit only byte-verified metadata discrepancies in four original public splits."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import tarfile

ROOT = Path(__file__).resolve().parents[3]
ISSUES = {
    'classif-cat-medium-0-KDDCup09_upselling': {'val': (461, 459), 'test': (1078, 1076)},
    'classif-cat-medium-2-KDDCup09_upselling': {'val': (461, 460), 'test': (1078, 1077)},
    'regression-cat-large-0-nyc-taxi-green-dec-2016': {'val': (50000, 49999), 'test': (50000, 49999)},
    'regression-cat-medium-4-Mercedes_Benz_Greener_Manufacturing': {'test': (885, 884)},
}
FILE = re.compile(r'(?:info\.json|(?:Y|X_num|X_bin|X_cat)_(?:train|val|test)\.npy)\Z')


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            result.update(block)
    return result.hexdigest()


def audit_path():
    return ROOT/'results/A/logs/public_metadata_exceptions.json'


def allows_metadata_mismatch(directory, part, observed, declared):
    """Keep array checks strict; exceptions require unchanged archived files."""
    try:
        relative = directory.relative_to(ROOT/'paper').as_posix()
        known = ISSUES.get(directory.name, {}).get(part)
        if known != (declared, observed):
            return False
        audit = json.loads(audit_path().read_text())
        receipt = json.loads((ROOT/'results/A/logs/public_data_receipt.json').read_text())
        if audit.get('status') != 'archive_verified' or audit['archive_sha256'] != receipt['archive_sha256']:
            return False
        entry = audit['datasets'][relative]
        if entry['exceptions'][part] != {'metadata_size': declared, 'array_size': observed}:
            return False
        files = entry['files']
        if not {'info.json', 'Y_train.npy', 'Y_val.npy', 'Y_test.npy'}.issubset(files):
            return False
        for name, expected in files.items():
            if not FILE.fullmatch(name):
                return False
            path = directory/name
            if path.is_symlink() or not path.is_file() or digest(path) != expected:
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def build_audit():
    import numpy as np
    receipt = json.loads((ROOT/'results/A/logs/public_data_receipt.json').read_text())
    archive = ROOT/'paper/local/tabm-data.tar'
    if archive.stat().st_size != receipt['archive_bytes'] or digest(archive) != receipt['archive_sha256']:
        raise ValueError('Public archive differs from its verified download receipt')
    verified = {name: {} for name in ISSUES}
    with tarfile.open(archive) as contents:
        for member in contents:
            parts = Path(member.name).parts
            if len(parts) != 2 or parts[0] not in ISSUES or not FILE.fullmatch(parts[1]):
                continue
            if not member.isfile():
                raise ValueError('Unexpected archive evidence type')
            stream = contents.extractfile(member)
            checksum = hashlib.sha256(stream.read()).hexdigest()
            path = ROOT/'paper/data'/member.name
            if path.is_symlink() or digest(path) != checksum:
                raise ValueError('Installed public data differs from archive: '+member.name)
            verified[parts[0]][parts[1]] = checksum
    datasets = {}
    for name, exceptions in ISSUES.items():
        directory = ROOT/'paper/data'/name
        files = verified[name]
        if not {'info.json','Y_train.npy','Y_val.npy','Y_test.npy'}.issubset(files):
            raise ValueError('Missing archived evidence for '+name)
        installed = {path.name for path in directory.iterdir() if FILE.fullmatch(path.name)}
        if installed != set(files):
            raise ValueError('Extra or missing public array files for '+name)
        info = json.loads((directory/'info.json').read_text())
        observed = {}
        for part, (declared, actual) in exceptions.items():
            size = len(np.load(directory/f'Y_{part}.npy', mmap_mode='r', allow_pickle=False))
            if (info[part+'_size'], size) != (declared, actual):
                raise ValueError('Unexpected metadata discrepancy for '+name+'/'+part)
            observed[part] = {'metadata_size':declared, 'array_size':actual}
        datasets['data/'+name] = {'exceptions':observed,'files':files}
    result = {'version':1,'status':'archive_verified',
              'verified_at':dt.datetime.now(dt.timezone.utc).isoformat(),
              'archive_sha256':receipt['archive_sha256'],'datasets':datasets,
              'note':'Original arrays and metadata are unchanged; only these byte-verified size discrepancies are permitted.'}
    audit_path().write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return result


if __name__ == '__main__':
    result = build_audit()
    print(json.dumps({'status':result['status'],'datasets':len(result['datasets']),
                      'exceptions':sum(len(row['exceptions']) for row in result['datasets'].values())}))
