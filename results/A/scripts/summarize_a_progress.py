"""Summarize completed Task A reports from a verified small evidence archive."""
import argparse
import csv
import json
import math
from pathlib import Path, PurePosixPath
import statistics
import tarfile

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / 'results/A'


def seconds(value):
    if not isinstance(value, str):
        return None
    days = 0
    if ', ' in value:
        prefix, value = value.split(', ', 1)
        days = int(prefix.split()[0])
    hours, minutes, secs = value.split(':')
    return days * 86400 + int(hours) * 3600 + int(minutes) * 60 + float(secs)


def summarize(archive):
    groups = {}
    with tarfile.open(archive) as contents:
        members = {member.name: member for member in contents if member.isfile()}
        for name, member in members.items():
            path = PurePosixPath(name)
            if (path.is_absolute() or '..' in path.parts
                    or path.parts[:4] != ('paper', 'exp', 'course', 'A')
                    or path.name != 'report.json'
                    or str(path.with_name('DONE')) not in members):
                continue
            parts = path.parts
            stage = next((part for part in ('0-evaluation', '0-ensemble-5') if part in parts), None)
            if stage is None:
                continue
            index = parts.index(stage)
            if index < 6 or len(parts) != index + 3:
                raise ValueError(f'Unexpected report path: {name}')
            key = (parts[4], '/'.join(parts[5:index]))
            group = groups.setdefault(key, {'seeds': {}, 'ensembles': {}})
            with contents.extractfile(member) as stream:
                report = json.load(stream)
            value = report['metrics']['test']['score']
            if not isinstance(value, (float, int)) or not math.isfinite(value):
                raise ValueError(f'Invalid completed test score: {name}')
            run = int(parts[index + 1])
            if stage == '0-evaluation':
                if report['config']['seed'] != run or not 0 <= run < 15:
                    raise ValueError(f'Unexpected seed in {name}')
                group['seeds'][run] = report
            else:
                group['ensembles'][run] = report
    rows = []
    for (model, dataset), group in sorted(groups.items()):
        seeds = group['seeds']
        reports = [seeds[seed] for seed in sorted(seeds)]
        if not reports:
            continue
        scores = [report['metrics']['test']['score'] for report in reports]
        validation = [report['metrics']['val']['score'] for report in reports]
        if not all(math.isfinite(value) for value in validation):
            raise ValueError(f'Invalid validation score for {model}/{dataset}')
        times = [seconds(report.get('time')) for report in reports]
        times = [value for value in times if value is not None]
        parameters = {report.get('n_parameters') for report in reports}
        ensemble_scores = [report['metrics']['test']['score'] for report in group['ensembles'].values()]
        complete = set(seeds) == set(range(15))
        rows.append({'model': model, 'dataset_split': dataset,
                     'status': '15_seeds_completed' if complete else 'partial',
                     'n_seeds_completed': len(seeds), 'n_seeds_requested': 15,
                     'mean_validation_score': statistics.mean(validation),
                     'mean_test_score': statistics.mean(scores),
                     'sample_std_test_score': statistics.stdev(scores) if len(scores) > 1 else '',
                     'n_five_model_ensemble_reports': len(ensemble_scores),
                     'mean_five_model_ensemble_test_score': statistics.mean(ensemble_scores) if ensemble_scores else '',
                     'mean_seed_training_seconds': statistics.mean(times) if times else '',
                     'n_parameters': next(iter(parameters)) if len(parameters) == 1 else '',
                     'evidence_archive': archive.name,
                     'report_directory': f'paper/exp/course/A/{model}/{dataset}/0-evaluation'})
    if not rows:
        raise ValueError('No completed seed reports in the archive')
    for filename, selected in (
            ('progress_results.csv', rows),
            ('completed_results.csv', [row for row in rows if row['status'] == '15_seeds_completed'])):
        with (RESULTS / filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(selected)
    return {'completed_seed_reports': sum(row['n_seeds_completed'] for row in rows),
            'completed_model_dataset_groups': sum(row['status'] == '15_seeds_completed' for row in rows),
            'five_model_ensemble_reports': sum(row['n_five_model_ensemble_reports'] for row in rows),
            'evidence_archive': str(archive)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.archive), ensure_ascii=False))
