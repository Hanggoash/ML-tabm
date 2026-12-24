"""Verify the copied official datasets and CPU library stack before accepting work."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-only', action='store_true')
    args = parser.parse_args()
    inventory = json.loads((ROOT / 'paper/local/a-dual-host/transfer/data-inventory.json').read_text())
    count = 0
    for relative, files in inventory.items():
        for name, expected in files.items():
            path = ROOT / 'paper' / relative / name
            if path.stat().st_size != expected['size']:
                raise RuntimeError('Dataset size differs: ' + str(path))
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(4 * 1024**2), b''):
                    digest.update(block)
            if digest.hexdigest() != expected['sha256']:
                raise RuntimeError('Dataset checksum differs: ' + str(path))
            count += 1
    result = {'data_directories': len(inventory), 'verified_files': count, 'platform': platform.platform()}
    if not args.data_only:
        result['packages'] = {}
        for repository in ('tabr', 'tabred'):
            python = ROOT / f'paper/local/a-gbdt-{repository}-env/bin/python'
            code = "import xgboost,lightgbm,catboost,json,importlib.metadata as m;print(json.dumps({n:m.version(n) for n in ('xgboost','lightgbm','catboost','numpy','scipy','pandas','scikit-learn')}))"
            result['packages'][repository] = json.loads(subprocess.check_output([str(python), '-c', code], text=True))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
