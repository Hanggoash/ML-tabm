"""Download the user-supplied archive and inspect its TabReD dataset folders."""

import argparse
import csv
import fcntl
import hashlib
import http.cookiejar
import io
import json
import shutil
import shlex
import stat
import struct
import subprocess
import threading
import time
import urllib.parse
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[3]
FILE_ID = '1ipxRrl5rRBrOGnJxjzDHcut0EWb6ZHH7'
DATASETS = ('cooking-time', 'delivery-eta', 'ecom-offers',
            'homecredit-default', 'homesite-insurance', 'maps-routing',
            'sberbank-housing')


class DownloadForm(HTMLParser):
    def __init__(self):
        super().__init__()
        self.action = None
        self.fields = {}
        self.active = False

    def handle_starttag(self, tag, attributes):
        attrs = dict(attributes)
        if tag == 'form' and attrs.get('id') == 'download-form':
            self.action = attrs.get('action')
            self.active = True
        if self.active and tag == 'input' and attrs.get('name'):
            self.fields[attrs['name']] = attrs.get('value', '')

    def handle_endtag(self, tag):
        if tag == 'form':
            self.active = False


def download(path, proxy):
    if path.exists():
        return
    if shutil.disk_usage(ROOT).free < (5 + 10) * 2**30:
        raise RuntimeError('Need at least 15 GiB free before downloading')
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({'http': proxy, 'https': proxy} if proxy else {}),
        urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    url = 'https://drive.usercontent.google.com/download?' + urllib.parse.urlencode(
        {'id': FILE_ID, 'export': 'download'})
    response = opener.open(url, timeout=60)
    if 'text/html' in response.headers.get('Content-Type', ''):
        form = DownloadForm()
        form.feed(response.read(1024 * 1024).decode('utf-8'))
        response.close()
        if (form.action != 'https://drive.usercontent.google.com/download'
                or form.fields.get('id') != FILE_ID):
            raise RuntimeError('Expected public Google Drive download confirmation')
        response = opener.open(form.action + '?' + urllib.parse.urlencode(form.fields), timeout=60)
    if 'text/html' in response.headers.get('Content-Type', ''):
        raise RuntimeError('Google returned HTML instead of the archive')
    partial = path.with_suffix('.zip.part')
    if partial.exists():
        raise RuntimeError(f'An incomplete download already exists: {partial}')
    length = response.headers.get('Content-Length')
    print(json.dumps({'state': 'downloading', 'content_length': length,
                      'destination': str(path)}), flush=True)
    started = last = time.monotonic()
    written = 0
    with response, partial.open('xb') as stream:
        while chunk := response.read(1024 * 1024):
            written += len(chunk)
            if written > 5 * 2**30:
                raise RuntimeError('Archive exceeded the 5 GiB download limit')
            stream.write(chunk)
            if time.monotonic() - last >= 20:
                print(json.dumps({'state': 'downloading', 'bytes': written,
                                  'elapsed_seconds': round(time.monotonic() - started)}), flush=True)
                last = time.monotonic()
    if length and written != int(length):
        raise RuntimeError('Incomplete response body')
    with zipfile.ZipFile(partial) as archive:
        archive.infolist()
    partial.rename(path)


def inspect(path):
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            checksum.update(chunk)
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        found = []
        for name in DATASETS:
            selected = [entry for entry in members if name in PurePosixPath(entry.filename).parts]
            infos = [entry.filename for entry in selected if PurePosixPath(entry.filename).name == 'info.json']
            found.append({'dataset': name, 'files': len(selected),
                          'uncompressed_bytes': sum(entry.file_size for entry in selected),
                          'metadata_paths': infos})
        inventory = {'timestamp': datetime.now(timezone.utc).isoformat(),
                     'source_file_id': FILE_ID, 'archive_bytes': path.stat().st_size,
                     'archive_sha256': checksum.hexdigest(), 'members': len(members),
                     'total_uncompressed_bytes': sum(entry.file_size for entry in members),
                     'datasets': found}
    receipt = ROOT / 'results/A/logs/shared_tabred_inventory.json'
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps(inventory, indent=2) + '\n')
    print(json.dumps(inventory, indent=2), flush=True)


def range_install(proxy, workers):
    """Fetch only prepared TabReD members, verify CRC and arrays, then publish atomically."""
    from prepare_a import check_dataset
    import sys
    sys.path.insert(0, str(ROOT / 'paper/tools'))
    from convert_tabred import PAPER_TABLE_5

    directory = ROOT / 'paper/local/shared-tabred'
    logs = ROOT / 'results/A/logs'
    logs.mkdir(parents=True, exist_ok=True)
    lock = (logs / 'shared_tabred_install.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    url = 'https://drive.usercontent.google.com/download?' + urllib.parse.urlencode(
        {'id': FILE_ID, 'export': 'download', 'confirm': 't'})

    def request(start, end):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler(
            {'http': proxy, 'https': proxy} if proxy else {}))
        value = str(start) if end == '' else f'{start}-{end}'
        response = opener.open(urllib.request.Request(url, headers={
            'Range': f'bytes={value}'}), timeout=60)
        content_range = response.headers.get('Content-Range', '')
        if response.status != 206:
            response.close()
            raise RuntimeError('Google did not honor the byte range')
        return response, content_range

    with request('-65557', '')[0] as response:
        tail = response.read()
        total = int(response.headers['Content-Range'].split('/')[-1])
    index = tail.rfind(b'PK\x05\x06')
    if index < 0:
        raise RuntimeError('ZIP end-of-directory record is absent')
    signature, disk, cd_disk, n_disk, n_total, cd_size, cd_offset, comment = struct.unpack_from(
        '<4s4H2IH', tail, index)
    if disk or cd_disk or n_disk != n_total or n_total == 65535:
        raise RuntimeError('Only ordinary single-disk ZIP archives are supported')
    with request(cd_offset, total - 1)[0] as response:
        central = response.read()
    (directory / 'central-directory.bin').write_bytes(central)
    archive = zipfile.ZipFile(io.BytesIO(central))
    members = archive.infolist()
    entries = {}
    prefix = 'tabm-data/'
    for name in DATASETS:
        base = prefix + name + '/'
        selected = [member for member in members if member.filename.startswith(base)
                    and not member.is_dir()]
        filenames = set()
        for member in selected:
            relative = PurePosixPath(member.filename).relative_to(base)
            if (len(relative.parts) != 1 or relative.name in filenames
                    or member.flag_bits & 1
                    or stat.S_ISLNK(member.external_attr >> 16)
                    or member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                    or not (relative.name in ('info.json', 'READY')
                            or relative.name.endswith('.npy'))):
                raise RuntimeError(f'Unexpected member: {member.filename}')
            filenames.add(relative.name)
        if not {'info.json', 'Y_train.npy', 'Y_val.npy', 'Y_test.npy'}.issubset(filenames):
            raise RuntimeError(f'Prepared TabM data missing for {name}')
        entries[name] = selected
    required = sum(member.file_size for group in entries.values() for member in group)
    if required > 20 * 2**30 or shutil.disk_usage(ROOT).free < required + 10 * 2**30:
        raise RuntimeError('Insufficient disk reserve for the seven datasets')
    staging = directory / 'prepared'
    staging.mkdir(exist_ok=True)
    print(json.dumps({'state': 'range_install', 'archive_bytes': total,
                      'selected_compressed_bytes': sum(i.compress_size for g in entries.values() for i in g),
                      'selected_uncompressed_bytes': required, 'workers': workers}), flush=True)
    receipt_path = logs / 'shared_tabred_prepared.json'
    receipt = {'source_file_id': FILE_ID, 'archive_bytes': total,
               'central_directory_sha256': hashlib.sha256(central).hexdigest(),
               'method': 'HTTP byte ranges; ZIP CRC32 and NumPy/schema validation',
               'datasets': {}}
    if receipt_path.exists():
        previous = json.loads(receipt_path.read_text())
        if (previous.get('source_file_id') != FILE_ID
                or previous.get('central_directory_sha256') != receipt['central_directory_sha256']):
            raise RuntimeError('Existing data receipt belongs to a different archive')
        receipt['datasets'].update(previous.get('datasets', {}))
    mutex = threading.Lock()

    def save_receipt():
        temporary = receipt_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(receipt, indent=2) + '\n')
        temporary.replace(receipt_path)

    def fetch(member, destination):
        offset = member.header_offset + cd_offset
        end = min(total - 1, offset + 30 + len(member.filename.encode('utf-8'))
                  + 65535 + member.compress_size - 1)
        expected_prefix = f'bytes {offset}-{end}/'
        for attempt in range(3):
            try:
                response, content_range = request(offset, end)
                with response:
                    if not content_range.startswith(expected_prefix):
                        raise RuntimeError('Response byte range differs from request')
                    header = response.read(30)
                    fields = struct.unpack('<4s5H3I2H', header)
                    if fields[0] != b'PK\x03\x04' or fields[2] & 1 or fields[3] != member.compress_type:
                        raise RuntimeError('ZIP local header differs from central directory')
                    name_bytes = response.read(fields[-2])
                    name = name_bytes.decode('utf-8' if fields[2] & 2048 else 'cp437')
                    if name != member.filename:
                        raise RuntimeError('ZIP member name differs from central directory')
                    if len(response.read(fields[-1])) != fields[-1]:
                        raise RuntimeError('Truncated ZIP extra field')
                    decoder = zlib.decompressobj(-15) if member.compress_type == zipfile.ZIP_DEFLATED else None
                    digest, crc, written, remaining = hashlib.sha256(), 0, 0, member.compress_size
                    temporary = destination.with_suffix(destination.suffix + '.part')
                    with temporary.open('wb') as stream:
                        while remaining:
                            chunk = response.read(min(1024 * 1024, remaining))
                            if not chunk:
                                raise RuntimeError('Truncated compressed ZIP member')
                            remaining -= len(chunk)
                            data = decoder.decompress(chunk) if decoder else chunk
                            written += len(data)
                            if written > member.file_size:
                                raise RuntimeError('ZIP member exceeds declared size')
                            stream.write(data)
                            digest.update(data)
                            crc = zlib.crc32(data, crc)
                        if decoder:
                            data = decoder.flush()
                            stream.write(data)
                            digest.update(data)
                            crc = zlib.crc32(data, crc)
                            written += len(data)
                    if written != member.file_size or crc != member.CRC or (decoder and not decoder.eof):
                        raise RuntimeError('ZIP size/CRC verification failed')
                    temporary.replace(destination)
                    return {'bytes': written, 'crc32': f'{crc:08x}', 'sha256': digest.hexdigest()}
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2)

    def prepare(name):
        destination = ROOT / 'paper/data' / name
        if destination.exists():
            recorded = receipt['datasets'].get(name)
            if not recorded:
                raise RuntimeError(f'Refusing to overwrite existing dataset: {destination}')
            if check_dataset(destination) != recorded['validation']:
                raise RuntimeError(f'Previously prepared dataset changed: {name}')
            for filename, evidence in recorded['files'].items():
                digest = hashlib.sha256()
                with (destination / filename).open('rb') as stream:
                    while chunk := stream.read(8 * 1024 * 1024):
                        digest.update(chunk)
                if digest.hexdigest() != evidence['sha256']:
                    raise RuntimeError(f'Previously prepared file changed: {name}/{filename}')
            print(json.dumps({'state': 'verified_existing_dataset', 'dataset': name}), flush=True)
            return
        target = staging / name
        target.mkdir(exist_ok=True)
        hashes = {}
        for member in entries[name]:
            filename = PurePosixPath(member.filename).name
            hashes[filename] = fetch(member, target / filename)
        summary = check_dataset(target)
        actual = (*summary['sizes'].values(), *summary['feature_columns'].values())
        if actual != PAPER_TABLE_5[name]:
            raise RuntimeError(f'{name}: dimensions differ from the paper: {actual}')
        info = json.loads((target / 'info.json').read_text())
        for key, value in zip(('n_num_features', 'n_bin_features', 'n_cat_features'),
                              summary['feature_columns'].values()):
            if info.get(key) != value:
                raise RuntimeError(f'{name}: metadata {key} differs from arrays')
        (target / 'READY').touch()
        if destination.exists():
            raise RuntimeError(f'Dataset appeared during preparation: {destination}')
        target.rename(destination)
        with mutex:
            receipt['datasets'][name] = {'prepared_at': datetime.now(timezone.utc).isoformat(),
                                          'validation': summary, 'files': hashes,
                                          'destination': destination.relative_to(ROOT).as_posix()}
            save_receipt()
        print(json.dumps({'state': 'dataset_prepared', 'dataset': name,
                          'validation': summary}), flush=True)

    # Publish the two shared baseline datasets first; keep one owner per dataset.
    ordered = ('ecom-offers', 'sberbank-housing', 'homesite-insurance',
               'cooking-time', 'delivery-eta', 'homecredit-default', 'maps-routing')
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(prepare, name): name for name in ordered}
        for future in as_completed(futures):
            future.result()
    with (ROOT / 'results/A/experiment_manifest.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    covered = [r for r in rows if all((ROOT / 'paper' / r['data_directory'] / name).is_file()
                                     for name in ('info.json', 'Y_train.npy', 'Y_val.npy', 'Y_test.npy'))]
    receipt.update({'completed_at': datetime.now(timezone.utc).isoformat(),
                    'available_dataset_splits': len({r['dataset_split'] for r in covered}),
                    'available_model_configs': len(covered)})
    save_receipt()
    print(json.dumps({'state': 'all_seven_prepared', 'available_dataset_splits': receipt['available_dataset_splits'],
                      'available_model_configs': len(covered)}), flush=True)


def commit_preparation_once():
    """Join the next hourly commit batch without changing the experiment recorder."""
    from auto_commit_a import Recorder

    receipt = ROOT / 'results/A/logs/shared_tabred_prepared.json'
    evidence = json.loads(receipt.read_text())
    if not evidence.get('completed_at') or set(evidence['datasets']) != set(DATASETS):
        raise RuntimeError('All seven datasets must be verified before recording completion')
    script = Path(__file__).resolve()
    gate_script = ROOT / 'results/A/scripts/wait_shared_tabred.py'
    document = ROOT / 'results/A/TABRED_DATA_PREPARATION.md'
    paths = (script, gate_script, document, receipt)
    fingerprints = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    state_dir = ROOT / 'paper/local/a-stage-recorder'
    scheduled = json.loads((state_dir / 'schedule.json').read_text())
    due = datetime.fromisoformat(scheduled['next_commit_at'])
    status_path = ROOT / 'results/A/logs/shared_tabred_commit_status.json'
    status_path.write_text(json.dumps({'state': 'waiting_for_hourly_batch',
                                       'scheduled_at': due.isoformat()}, indent=2) + '\n')
    print(f'Waiting for the hourly commit batch at {due.isoformat()}', flush=True)
    while datetime.now(timezone.utc) < due:
        if (state_dir / 'STOP').exists() or (ROOT / 'results/A/logs/MONITOR_STOP').exists():
            return
        time.sleep(min(30, max(1, (due - datetime.now(timezone.utc)).total_seconds())))

    class PreparationRecorder(Recorder):
        def allowed(self, path):
            if path not in paths:
                return super().allowed(path)
            if path.is_symlink() or path.resolve() != path.absolute() or path.stat().st_size > 10 * 1024**2:
                raise RuntimeError('Preparation artifact failed the commit safety checks')
            return self.relative(path)

    recorder = PreparationRecorder(ROOT, settle=2)
    commits = []
    with (state_dir / 'commit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for path, fingerprint in fingerprints.items():
            if hashlib.sha256(path.read_bytes()).hexdigest() != fingerprint:
                raise RuntimeError(f'Preparation artifact changed before commit: {path.name}')
        recorder.refresh_tracked()
        if any(recorder.changed(path) for path in (script, gate_script)):
            body = ('实现用户提供Google Drive ZIP的分段读取，最多5个数据集并发；'
                    '只读取7个TabReD数据集。核验ZIP CRC32、文件SHA256、NumPy结构和论文维度，'
                    '通过后原子安装到paper/data；保留已有数据，不修改训练配置。'
                    '支持校验后续跑，并提供下一小时批次的一次性提交入口。'
                    '仅替换等待中的task-a-plan控制器，7份数据就绪后接续原supervise_a.py；'
                    '首批训练继续运行，保持12:00备份截止。')
            commits.append(recorder.commit([script, gate_script, recorder.log('TabReD准备脚本完成', body)],
                                            '[A] code: prepare shared TabReD data with verified ZIP ranges', body))
        if any(recorder.changed(path) for path in (document, receipt)):
            body = (f'已验证并安装全部7个TabReD数据集；main43可用数据划分'
                    f'{evidence["available_dataset_splits"]}、官方模型配置'
                    f'{evidence["available_model_configs"]}。'
                    '提交数据来源、目录清单、数组维度及文件哈希；数据和下载文件保持Git忽略。'
                    '数据准备完成不代表这些数据上的训练已完成。'
                    '保持每1小时提交、每6小时推送的既定频率。')
            commits.append(recorder.commit([document, receipt, recorder.log('7个TabReD数据准备完成', body)],
                                            '[A] doc: record seven validated TabReD datasets and provenance', body))
    status_path.write_text(json.dumps({'state': 'committed', 'commits': commits,
                                       'completed_at': datetime.now(timezone.utc).isoformat()}, indent=2) + '\n')


def record_preparation_when_ready():
    zone = timezone(timedelta(hours=8))
    cutoff = datetime(2026, 12, 23, 12, 0, tzinfo=zone)
    logs = ROOT / 'results/A/logs'
    receipt_path = logs / 'shared_tabred_prepared.json'
    while datetime.now(zone) < cutoff and not (logs / 'MONITOR_STOP').exists():
        evidence = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
        if evidence.get('completed_at') and set(evidence.get('datasets', {})) == set(DATASETS):
            break
        time.sleep(30)
    else:
        return
    size = sum(file['bytes'] for data in evidence['datasets'].values() for file in data['files'].values())
    document = ROOT / 'results/A/TABRED_DATA_PREPARATION.md'
    lines = ['# A：共享TabReD数据准备', '',
             f'- 完成时间：{datetime.fromisoformat(evidence["completed_at"]).astimezone(zone).isoformat()}。',
             f'- 来源：用户提供的Google Drive文件 `{FILE_ID}`（`tabm-data.zip`）。',
             '- 文件已经转换为TabM格式；按ZIP成员只读取任务A所需的7个TabReD目录。',
             f'- 7个目录已安装到服务器 `paper/data/`，文件总量 {size} 字节（{size / 2**30:.2f} GiB）。',
             f'- main43可用数据划分：{evidence["available_dataset_splits"]}；现有官方模型配置：{evidence["available_model_configs"]}。',
             '- ZIP CRC32和文件SHA256已验证；NumPy结构、标签、元数据及所有样本数/特征数与论文表5一致。',
             '- 完整文件哈希、来源和逐数据集验证结果：`logs/shared_tabred_prepared.json`。', '',
             '| 数据集 | 训练 | 验证 | 测试 | 数值特征 | 二值特征 | 类别特征 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name in DATASETS:
        validation = evidence['datasets'][name]['validation']
        numbers = [*validation['sizes'].values(), *validation['feature_columns'].values()]
        lines.append('| ' + name + ' | ' + ' | '.join(map(str, numbers)) + ' |')
    lines += ['', '## 自动衔接', '',
              '原首批7个公开数据集完成后，先补跑ecom-offers和sberbank-housing的MLP/TabM，各15个种子和三份五模型集成。'
              '补跑与剩余下载重叠。7份数据齐备且补跑成功后，门禁接续原supervise_a.py，扫描完整可用数据并运行core。', '',
              '执行脚本：`scripts/fetch_shared_tabred.py --range-install --workers 5 --http-proxy <已授权代理>`；'
              '计划门禁：`scripts/wait_shared_tabred.py`。', '',
              '数据与下载文件保持Git忽略；准备脚本和来源证据纳入下一小时提交批次，GitHub仍每6小时推送。'
              '队列仍以2026-12-23 12:00为停止与备份时间。数据准备完成只表示可开始训练。', '']
    temporary = document.with_suffix('.md.tmp')
    temporary.write_text('\n'.join(lines))
    temporary.replace(document)
    commit = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    marker = 'Shared-TabReD-Preparation: validated-seven-v1'
    entry = (f'\n## {datetime.now(zone).isoformat()} 7个TabReD数据准备完成\n\n'
             f'- 目的：补齐任务A的main43数据；来源为用户提供的Google Drive `{FILE_ID}`。\n'
             f'- 代码版本：{commit}（分支A）；新增数据脚本在下一小时批次提交。\n'
             f'- 已核验并安装7个数据集，文件总量{size}字节；CRC32、SHA256、NumPy和论文表5维度校验通过。\n'
             f'- 现有可用范围：{evidence["available_dataset_splits"]}个数据划分、{evidence["available_model_configs"]}份官方配置。\n'
             '- 数据准备完成，尚未将这些数据上的训练标为完成；共同对照补跑及core由门禁衔接。\n'
             '- 来源与证据：TABRED_DATA_PREPARATION.md、logs/shared_tabred_prepared.json、logs/shared_tabred_prepare.log。\n'
             '- 保持每1小时提交、每6小时推送、12:00停止备份；数据和下载文件保持Git忽略。\n'
             f'- {marker}\n')
    with (ROOT / 'results/A/LOG.md').open('a+') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        if marker not in stream.read():
            stream.seek(0, 2)
            stream.write(entry)
    if subprocess.run(['tmux', 'has-session', '-t', 'task-a-data-commit'], capture_output=True).returncode:
        command = shlex.join(['/root/miniconda3/bin/python', '-u', str(Path(__file__).resolve()),
                              '--commit-preparation-once']) + ' > results/A/logs/shared_tabred_commit.log 2>&1'
        subprocess.run(['tmux', 'new-session', '-d', '-s', 'task-a-data-commit', '-c', str(ROOT), command], check=True)
    status = {'state': 'recorded_and_hourly_commit_queued', 'document': str(document.relative_to(ROOT)),
              'file_bytes': size, 'recorded_at': datetime.now(zone).isoformat()}
    (logs / 'shared_tabred_metadata_status.json').write_text(json.dumps(status, indent=2) + '\n')
    print(json.dumps(status), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--http-proxy')
    parser.add_argument('--range-install', action='store_true')
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--commit-preparation-once', action='store_true')
    parser.add_argument('--record-preparation-when-ready', action='store_true')
    args = parser.parse_args()
    branch = subprocess.check_output(['git', '-C', str(ROOT), 'branch', '--show-current'], text=True).strip()
    if branch != 'A':
        raise RuntimeError(f'Expected branch A, found {branch}')
    if args.commit_preparation_once:
        commit_preparation_once()
        return
    if args.record_preparation_when_ready:
        record_preparation_when_ready()
        return
    path = ROOT / 'paper/local/shared-tabred/tabm-data.zip'
    path.parent.mkdir(parents=True, exist_ok=True)
    if args.range_install:
        if not 1 <= args.workers <= 5:
            parser.error('Use between one and five download workers')
        range_install(args.http_proxy, args.workers)
        return
    download(path, args.http_proxy)
    inspect(path)


if __name__ == '__main__':
    main()
