"""Exercise stage commits, idempotency, invalid artifacts and concurrent writers in temporary Git."""
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import tempfile
from auto_commit_a import Recorder, git


def main():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary).resolve()
        git(root, 'init', '-b', 'A')
        git(root, 'config', 'user.name', 'Task A test')
        git(root, 'config', 'user.email', 'test@example.invalid')
        results = root/'results/A'
        results.mkdir(parents=True)
        (results/'LOG.md').write_text('# Test log\n')
        (root/'.gitignore').write_text('paper/local/\n*.npz\n*.pt\n')
        (root/'unrelated.txt').write_text('base\n')
        git(root, 'add', '.')
        git(root, 'commit', '-m', '[A] code: temporary test fixture')
        (root/'unrelated.txt').write_text('external staged work\n')
        git(root, 'add', 'unrelated.txt')
        evaluation = root/'paper/exp/course/A/mlp/california/0-evaluation'
        evaluation.mkdir(parents=True)
        (evaluation/'0.toml').write_text('[data]\npath = "data/california"\n')

        def seed(index, done=True, score=None):
            output = evaluation/str(index)
            output.mkdir(exist_ok=True)
            report = {'config': {'seed': index, 'data': {'path': 'data/california'}},
                      'metrics': {'val': {'score': -0.5}, 'test': {'score': score if score is not None else -0.4-index/1000,
                                                               'rmse': 0.4+index/1000}},
                      'time': '0:00:10.500000', 'n_parameters': 123}
            (output/'report.json').write_text(json.dumps(report))
            (output/'model.pt').write_text('must not be committed')
            if done:
                (output/'DONE').touch()

        seed(0)
        seed(1, done=False)
        recorder = Recorder(root, settle=0)
        first = recorder.run()
        assert first['completed_seeds'] == 1
        assert len(first['new_commits']) == 2
        assert not recorder.run()['new_commits'], 'Repeat created duplicate commits'
        assert git(root, 'diff', '--cached', '--name-only').stdout.strip() == 'unrelated.txt'
        seed(1, score=float('nan'))
        invalid = recorder.run()
        assert len(invalid['errors']) == 1 and invalid['completed_seeds'] == 1
        for index in range(1, 15):
            seed(index)
        ensemble = evaluation.parent/'0-ensemble-5'
        for index in range(3):
            output = ensemble/str(index)
            output.mkdir(parents=True)
            report = {'config': {'seeds': list(range(index*5, index*5+5)), 'data': {'path': 'data/california'}},
                      'metrics': {'val': {'score': -0.45}, 'test': {'score': -0.39, 'rmse': 0.39}}}
            (output/'report.json').write_text(json.dumps(report))
            (output/'DONE').touch()
        (root/'paper/data/california').mkdir(parents=True)
        with (results/'experiment_manifest.csv').open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=['model', 'dataset_split', 'phase', 'data_directory'])
            writer.writeheader()
            writer.writerow({'model': 'mlp', 'dataset_split': 'california', 'phase': 'priority', 'data_directory': 'data/california'})
        with ThreadPoolExecutor(2) as pool:
            results_pair = list(pool.map(lambda _: Recorder(root, 0).run(), range(2)))
        assert sum(len(status['new_commits']) for status in results_pair) == 22
        assert (results/'stages/phases/priority.csv').is_file()
        assert (results/'stages/phases/core.csv').is_file()
        with (results/'main_results.csv').open() as stream:
            row = next(csv.DictReader(stream))
        assert row['status'] == 'completed' and float(row['mean_seed_report_seconds']) == 10.5
        tracked = git(root, 'ls-tree', '-r', '--name-only', 'HEAD').stdout
        assert 'model.pt' not in tracked and 'paper/local/' not in tracked
        assert git(root, 'diff', '--cached', '--name-only').stdout.strip() == 'unrelated.txt'
        assert 'external staged work' not in git(root, 'show', 'HEAD:unrelated.txt').stdout
        seed_commit = git(root, 'log', '--format=%B', '--all').stdout
        assert 'seed 14 completed' in seed_commit and 'ensemble 2 (seeds 10,11,12,13,14)' in seed_commit
        assert not Recorder(root, 0).run()['new_commits']
        print('PASS: partial/full aggregation, 24 fine-grained commits, repeat/concurrent dedup, '
              'NaN rejection, no weights, unrelated staging preserved')


if __name__ == '__main__':
    main()
