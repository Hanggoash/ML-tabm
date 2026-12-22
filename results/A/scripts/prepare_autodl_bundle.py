"""Package the actual A checkout and its experiment overlay for a new AutoDL server."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[3]
RUNTIME = ROOT / 'paper/local/autodl-watch'
ALLOWED_SUFFIXES = {'.py', '.sh', '.md', '.json', '.toml', '.csv', '.txt'}


def git(*arguments):
    return subprocess.check_output(['git', *arguments], cwd=ROOT, text=True).strip()


def main():
    if git('branch', '--show-current') != 'A':
        raise RuntimeError('Expected branch A')
    RUNTIME.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(RUNTIME, 0o700)
    destination = RUNTIME / 'ML-tabm-A.tar.gz'
    selected = []
    for directory in (ROOT / 'results/A', ROOT / 'paper/exp/course/A'):
        for path in sorted(directory.rglob('*')):
            relative = path.relative_to(ROOT)
            if path.is_symlink():
                raise RuntimeError(f'Review symlink before packaging: {relative}')
            if not path.is_file() or any(
                part.startswith('.') or part in {'__pycache__', 'logs'}
                for part in relative.parts
            ):
                continue
            if path.suffix not in ALLOWED_SUFFIXES:
                continue
            if path.stat().st_size > 10_000_000:
                raise RuntimeError(f'Overlay file exceeds 10 MB: {relative}')
            selected.append(path)
    with tempfile.TemporaryDirectory(prefix='a-bundle-', dir=RUNTIME) as directory:
        working = Path(directory)
        base = working / 'A.bundle'
        subprocess.run(['git', 'bundle', 'create', str(base), 'A'], cwd=ROOT,
                       check=True, stdout=subprocess.DEVNULL)
        subprocess.run(['git', 'bundle', 'verify', str(base)], cwd=ROOT,
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        manifest = working / 'manifest.json'
        manifest.write_text(json.dumps({
            'branch': 'A', 'head': git('rev-parse', 'HEAD'),
            'created_at': dt.datetime.now().astimezone().isoformat(),
            'overlay': [p.relative_to(ROOT).as_posix() for p in selected],
            'note': 'Actual Git history plus current A files; no data, local environments or credentials.',
        }, ensure_ascii=False, indent=2) + '\n')
        installer = working / 'install.sh'
        installer.write_text('''#!/usr/bin/env bash
set -euo pipefail
BUNDLE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TARGET_DIR="${1:-/root/autodl-tmp/ML-tabm}"
if [[ -e "$TARGET_DIR" ]]; then
  echo 'Target exists. Inspect it before updating; no files were overwritten.' >&2
  exit 1
fi
git clone -b A "$BUNDLE_DIR/A.bundle" "$TARGET_DIR"
cp -a "$BUNDLE_DIR/overlay/." "$TARGET_DIR/"
echo "Prepared A checkout: $TARGET_DIR"
''')
        installer.chmod(0o700)
        temporary = working / 'package.tar.gz'
        with tarfile.open(temporary, 'w:gz') as archive:
            for path in (base, manifest, installer):
                archive.add(path, arcname=path.name, recursive=False)
            for path in selected:
                archive.add(path, arcname='overlay/' + path.relative_to(ROOT).as_posix(),
                            recursive=False)
        temporary.chmod(0o600)
        temporary.replace(destination)
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    checksum = destination.with_suffix(destination.suffix + '.sha256')
    checksum.write_text(f'{digest}  {destination.name}\n')
    checksum.chmod(0o600)
    print(json.dumps({'package': str(destination), 'bytes': destination.stat().st_size,
                      'overlay_files': len(selected), 'sha256': digest}, indent=2))


if __name__ == '__main__':
    main()
