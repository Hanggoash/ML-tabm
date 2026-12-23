"""Fault injection for cache pressure, failure isolation and bounded queue recovery."""
import datetime as dt
import fcntl
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import run_a as runner
import watch_gpu_ram_a as cache
import watch_gpu_queue_a as health


class Stability(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.logs = self.root/'results/A/logs'
        self.logs.mkdir(parents=True)
        (self.root/'paper').mkdir()
        for module in (cache, health):
            override = patch.object(module, 'ROOT', self.root)
            override.start()
            self.addCleanup(override.stop)

    def test_disk_wait_preserves_healthy_stop(self):
        stop = threading.Event()
        sizes = [type('Disk', (), {'free':size*2**30})() for size in (9, 11)]
        with patch.object(runner.shutil, 'disk_usage', side_effect=sizes):
            runner.wait_for_disk_reserve(self.root, 10, stop, self.logs, 'test', interval=0)
        self.assertFalse(stop.is_set())
        events = [json.loads(line)['state'] for line in (self.logs/'disk_reserve_waits.jsonl').read_text().splitlines()]
        self.assertEqual(events, ['waiting_for_disk_reserve', 'disk_reserve_restored'])
        stop.set()
        with self.assertRaises(RuntimeError):
            runner.wait_for_disk_reserve(self.root, 10, stop, self.logs, 'test', interval=0)

    def test_one_model_failure_keeps_other_dataset_running(self):
        rows = []
        for dataset in ('california', 'house'):
            config = self.root/f'paper/exp/course/A/mlp/{dataset}/0-evaluation/0.toml'
            config.parent.mkdir(parents=True)
            config.write_text('seed = 0\n')
            rows.append({'model':'mlp', 'dataset_split':dataset, 'config':str(config.relative_to(self.root))})
        (self.root/'results/A/LOG.md').write_text('# Test\n')
        calls = []

        class Process:
            def __init__(self, command, **kwargs):
                calls.append(command)
                self.pid = 1000+len(calls)
                self.code = 1 if '/california/' in command[3] else 0
            def wait(self, **kwargs):
                return self.code
            def poll(self):
                return self.code

        with patch.object(runner, 'ROOT', self.root), patch.object(runner, 'PAPER', self.root/'paper'), \
                patch.object(runner, 'RESULTS', self.root/'results/A'), \
                patch.object(runner, 'require_branch_a'), patch.object(runner, 'selected_rows', return_value=rows), \
                patch.object(runner, 'preflight', return_value={'ready':True, 'environment':{}}), \
                patch.object(runner.shutil, 'disk_usage', return_value=type('Disk', (), {'free':20*2**30})()), \
                patch.object(runner.subprocess, 'Popen', Process), \
                patch.object(runner.subprocess, 'check_output', return_value='a'*40), \
                patch.object(runner.sys, 'argv', ['run_a.py', '--phase', 'core', '--seeds', '1', '--workers', '2']):
            with self.assertRaises(SystemExit) as error:
                runner.main()
            self.assertEqual(error.exception.code, 1)
        report = json.loads(next((self.root/'results/A').glob('run_status_core_*.json')).read_text())
        self.assertEqual({row['dataset_split']:row['status'] for row in report['outcomes']},
                         {'california':'failed', 'house':'completed'})
        self.assertEqual(len(calls), 2)

    def pressure_fixture(self, extra_worker=False):
        now = dt.datetime.now(cache.ZONE)
        controller = {'pid':101, 'ppid':1, 'state':'S', 'command':['python', 'run_a.py']}
        processes = {101:controller}
        active = {}
        for pid in (102, 103, 104):
            processes[pid] = {'pid':pid, 'ppid':101, 'state':'R', 'command':['python', 'official_worker.py']}
            active[str(pid)] = {'pid':pid}
        if extra_worker:
            processes[105] = {'pid':105, 'ppid':999, 'state':'R', 'command':['python', 'official_worker.py']}
        (self.logs/'gpu_admission_status.json').write_text(json.dumps(
            {'timestamp':now.isoformat(), 'active':active, 'waiting':{}}))
        return now, processes

    def test_high_gpu_load_allows_proactive_cache_maintenance(self):
        now, processes = self.pressure_fixture()
        with patch.object(cache, 'process_table', return_value=processes), \
                patch.object(cache, 'resources', return_value={'available_ram_gib':18, 'file_cache_gib':40}), \
                patch.object(cache.subprocess, 'check_output', return_value='95, 10000'), \
                patch.object(cache, 'recover', return_value={'after':{'available_ram_gib':24}}) as recover:
            first = cache.cycle(self.logs)
            self.assertEqual(first['state'], 'confirming_persistent_ram_pressure')
            self.assertFalse(recover.called)
            first['idle_since'] = (now-dt.timedelta(seconds=30)).isoformat()
            (self.logs/'gpu_ram_cache_guard_status.json').write_text(json.dumps(first))
            self.assertEqual(cache.cycle(self.logs)['state'], 'completed_checkpoint_cache_advised')
            self.assertEqual(recover.call_count, 1)

    def test_foreign_worker_blocks_cache_action(self):
        _, processes = self.pressure_fixture(extra_worker=True)
        with patch.object(cache, 'process_table', return_value=processes), \
                patch.object(cache, 'resources', return_value={'available_ram_gib':18, 'file_cache_gib':40}), \
                patch.object(cache, 'recover') as recover:
            self.assertEqual(cache.cycle(self.logs)['state'], 'worker_admission_mismatch')
            self.assertFalse(recover.called)

    def test_cache_history_resumes_partial_ranges_without_repeating_them(self):
        checkpoint = self.root/'paper/exp/course/A/mlp/test/0-evaluation/0/checkpoint.pt'
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b'x'*64)
        with patch.object(cache, 'resources', return_value={'available_ram_gib':0}), \
                patch.object(cache, 'validate_ready', side_effect=lambda path:path), \
                patch.object(cache.os, 'POSIX_FADV_DONTNEED', 4, create=True), \
                patch.object(cache.os, 'posix_fadvise', create=True) as advise:
            self.assertEqual(cache.recover(self.logs, {}, max_bytes=32)['advised_bytes'], 32)
            self.assertEqual(cache.recover(self.logs, {}, max_bytes=32)['advised_bytes'], 32)
            self.assertEqual(cache.recover(self.logs, {}, max_bytes=32)['advised_bytes'], 0)
            self.assertEqual([(call.args[1], call.args[2]) for call in advise.call_args_list], [(0,32), (32,32)])
        self.assertEqual(checkpoint.read_bytes(), b'x'*64)

    def test_incomplete_checkpoint_is_never_advised(self):
        checkpoint = self.root/'paper/exp/course/A/mlp/test/0-evaluation/0/checkpoint.pt'
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b'x')
        with patch.object(cache, 'resources', return_value={'available_ram_gib':0}), \
                patch.object(cache, 'validate_ready', side_effect=ValueError('not complete')), \
                patch.object(cache.os, 'posix_fadvise', create=True) as advise:
            self.assertEqual(cache.recover(self.logs, {})['advised_files'], 0)
            self.assertFalse(advise.called)

    def test_existing_queue_blocks_relaunch(self):
        with patch.object(health, 'owners', return_value=[{'pid':101}]), \
                patch.object(health.subprocess, 'Popen') as launch:
            self.assertEqual(health.cycle(self.logs)['state'], 'queue_or_worker_present')
            self.assertFalse(launch.called)

    def test_unknown_error_and_retry_limit_block_relaunch(self):
        with patch.object(health, 'owners', return_value=[]), \
                patch.object(health, 'remaining', return_value=([{'dataset_split':'test'}], [])), \
                patch.object(health, 'recovery_reason', return_value=(False, 'unknown')), \
                patch.object(health.subprocess, 'Popen') as launch:
            self.assertEqual(health.cycle(self.logs)['state'], 'needs_attention')
            self.assertFalse(launch.called)
        (self.logs/'gpu_queue_health_status.json').write_text(json.dumps({'automatic_restarts':2}))
        with patch.object(health, 'owners', return_value=[]), \
                patch.object(health, 'remaining', return_value=([{'dataset_split':'test'}], [])), \
                patch.object(health, 'recovery_reason', return_value=(True, 'disk')), \
                patch.object(health.subprocess, 'Popen') as launch:
            self.assertEqual(health.cycle(self.logs)['state'], 'restart_limit_reached')
            self.assertFalse(launch.called)

    def test_original_lock_prevents_overlap(self):
        with (self.logs/'run_a.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertFalse(health.original_locks_free(self.logs))
        self.assertTrue(health.original_locks_free(self.logs))

    def test_confirmed_idle_launches_once_then_backs_off(self):
        python = self.root/'paper/local/a-blackwell-env/bin/python'
        python.parent.mkdir(parents=True)
        python.touch()
        previous = {'state':'confirming_missing_queue',
                    'missing_since':(dt.datetime.now(health.ZONE)-dt.timedelta(seconds=50)).isoformat()}
        with patch.object(health, 'owners', return_value=[]), \
                patch.object(health, 'remaining', return_value=([{'dataset_split':'test'}], [])), \
                patch.object(health, 'recovery_reason', return_value=(True, 'disk')), \
                patch.object(health, 'gpu_idle', return_value=(True, {})), \
                patch.object(health, 'resources', return_value={'available_ram_gib':24, 'file_cache_gib':40}), \
                patch.object(health.shutil, 'disk_usage', return_value=type('Disk', (), {'free':12*2**30})()), \
                patch.object(health.subprocess, 'Popen', return_value=type('Child', (), {'pid':5001})()) as launch:
            self.assertEqual(health.cycle(self.logs)['state'], 'confirming_missing_queue')
            self.assertFalse(launch.called)
            (self.logs/'gpu_queue_health_status.json').write_text(json.dumps(previous))
            self.assertEqual(health.cycle(self.logs)['state'], 'launch_requested')
            self.assertEqual(health.cycle(self.logs)['state'], 'restart_backoff')
            self.assertEqual(launch.call_count, 1)
            self.assertEqual(launch.call_args.args[0][-5:], ['--seeds', '15', '--workers', '4', '--memory-guard'])

    def test_resource_failure_classification_is_narrow(self):
        status = self.root/'results/A/run_status_core_test.json'
        status.write_text(json.dumps({'outcomes':[
            {'status':'failed', 'error':'Disk reserve reached', 'log':'results/A/logs/test.log'},
            {'status':'failed', 'error':'GPU admission stopped for draining or final backup', 'log':'results/A/logs/test2.log'}]}))
        self.assertTrue(health.recovery_reason()[0])
        status.write_text(json.dumps({'outcomes':[
            {'status':'failed', 'error':'configuration mismatch', 'log':'results/A/logs/test.log'}]}))
        self.assertFalse(health.recovery_reason()[0])

    def test_completed_core_and_stop_marker_do_not_launch(self):
        with patch.object(health, 'owners', return_value=[]), patch.object(health, 'remaining', return_value=([], [])):
            self.assertEqual(health.cycle(self.logs)['state'], 'core_completed')
        (self.logs/'MONITOR_STOP').touch()
        self.assertEqual(health.cycle(self.logs)['state'], 'stopped')


if __name__ == '__main__':
    unittest.main()
