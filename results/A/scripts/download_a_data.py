"""Download and verify the public TabM archive before extracting Task A data."""
import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[3]
DATASETS = ('churn', 'california', 'house', 'adult', 'diamond', 'otto', 'higgs-small')
# Public Hugging Face Git LFS object, confirmed against the repository metadata.
SHA256 = 'd8038250c20a83f241bab822c32b71c622c032b8c25559e9ab26caeafca5385d'
SIZE = 1034147840
PATH = '/datasets/rototoHF/tabm-data/resolve/main/data.tar'


def verified(path):
    if not path.is_file() or path.stat().st_size != SIZE:
        return False
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest() == SHA256


def complete(directory):
    return all((directory / name).is_file() for name in
               ('info.json', 'Y_train.npy', 'Y_val.npy', 'Y_test.npy'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mirror-first', action='store_true')
    parser.add_argument('--all-public', action='store_true',
                        help='Also prepare non-TabReD datasets in the Task A manifest')
    args = parser.parse_args()
    datasets = DATASETS
    if args.all_public:
        with (ROOT / 'results/A/experiment_manifest.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        datasets = tuple(sorted({row['data_directory'].removeprefix('data/')
                                 for row in rows if not row['dataset_split'].startswith('tabred/')}))
        if any('/' in name or name in ('', '.', '..') for name in datasets):
            raise ValueError('Unexpected data directory in Task A manifest')
    local = ROOT / 'paper/local'
    data = ROOT / 'paper/data'
    local.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    with (local / 'public-data.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if all(complete(data / name) for name in datasets):
            print(f'All {len(datasets)} requested public dataset directories are present.', flush=True)
            return
        archive = local / 'tabm-data.tar'
        used_url = None
        if not verified(archive):
            if shutil.disk_usage(local).free < 3 * 2**30:
                raise RuntimeError('Less than 3 GiB free for staging public data')
            domains = ['huggingface.co', 'hf-mirror.com']
            if args.mirror_first:
                domains.reverse()
            for domain in domains:
                url = 'https://' + domain + PATH
                partial = archive.with_suffix('.tar.part')
                print(f'Downloading {url}', flush=True)
                result = subprocess.run(['curl', '-fL', '--retry', '2', '--retry-delay', '2',
                                         '--connect-timeout', '15', '--max-time', '1800',
                                         '--output', str(partial), url])
                if result.returncode == 0 and verified(partial):
                    partial.replace(archive)
                    used_url = url
                    break
            else:
                raise RuntimeError('Public archive download or SHA256 verification failed')
        print(f'Archive verified: {SHA256}; {SIZE} bytes', flush=True)
        with tempfile.TemporaryDirectory(prefix='a-public-data-', dir=local) as temporary:
            staging = Path(temporary)
            with tarfile.open(archive) as tar:
                members = []
                for member in tar:
                    path = PurePosixPath(member.name)
                    if not path.parts or path.parts[0] not in datasets:
                        continue
                    if path.is_absolute() or '..' in path.parts or not (member.isfile() or member.isdir()):
                        raise RuntimeError(f'Unsafe archive member: {member.name}')
                    members.append(member)
                tar.extractall(staging, members=members)
            for name in datasets:
                if not complete(staging / name):
                    raise RuntimeError(f'Incomplete dataset in verified archive: {name}')
            for name in datasets:
                destination = data / name
                if complete(destination):
                    continue
                if destination.exists():
                    raise RuntimeError(f'Existing incomplete dataset requires inspection: {destination}')
                (staging / name).rename(destination)
        logs = ROOT / 'results/A/logs'
        logs.mkdir(parents=True, exist_ok=True)
        receipt_name = 'all_public_data_receipt.json' if args.all_public else 'public_data_receipt.json'
        (logs / receipt_name).write_text(json.dumps({
            'timestamp': dt.datetime.now().astimezone().isoformat(),
            'archive_sha256': SHA256, 'archive_bytes': SIZE,
            'download_url': used_url or 'previously verified local archive',
            'datasets': datasets,
        }, indent=2) + '\n')
        print(f'{len(datasets)} public dataset directories prepared.', flush=True)


if __name__ == '__main__':
    main()
