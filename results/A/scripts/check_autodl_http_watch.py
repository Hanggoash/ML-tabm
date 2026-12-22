"""Exercise concurrency and ambiguous payments without sending any network traffic."""
import copy
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
from pathlib import Path
import tempfile
import threading
import time
import unittest

from autodl_http_watch import (ApiError, AutoDL, creation_body, eligible,
                               load_policy, Monitor, price_body, RequestUnknown, Runtime)


def machine(identity='test-machine'):
    return {'machine_id': identity, 'gpu_name': 'RTX 4090D', 'region_sign': 'cq-A1',
            'gpu_idle_num': 1, 'pay_daily': True, 'chip_corp': 'nvidia', 'cpu_arch': 'x86',
            'on_line': 1, 'binding_instance_num': 0, 'max_instance_num': 20,
            'cpu_per_gpu': 16, 'mem_per_gpu': 64 * 2**30, 'gpu_memory': 24 * 2**30,
            'max_instance_disk_size': 50 * 2**30, 'highest_cuda_version': '12.8',
            'machine_sku_info': [{'type': 'daily', 'current_price': 45_000}]}


class FakeAPI:
    def __init__(self, failure=None, price=45_000):
        self.failure, self.price = failure, price
        self.created = self.payments = 0
        self.paid = False
        self.settings = 1
        self.concurrent = self.maximum = 0
        self.guard = threading.Lock()
        self.regions = []
        self.machines_by_id = {}

    def inventory(self, signs):
        with self.guard:
            self.concurrent += 1
            self.maximum = max(self.maximum, self.concurrent)
            self.regions.append(tuple(signs))
        time.sleep(0.02)
        with self.guard:
            self.concurrent -= 1
        return {'RTX 4090D': {'free': 1, 'total': 10}}

    def machines(self, signs, machine_id=None, page=1):
        value = machine(machine_id or signs[0])
        value['region_sign'] = signs[0]
        self.machines_by_id[value['machine_id']] = value
        return {'list': [value], 'max_page': 1}

    def instances(self):
        if not self.paid or self.failure == 'payment-timeout':
            return []
        return [{'uuid': 'test-instance', 'machine_id': self.body['instance_info']['machine_id'],
                 'charge_type': 'daily', 'req_gpu_amount': 1,
                 'snapshot_gpu_alias_name': 'RTX 4090D', 'auto_trans_to_payg': self.settings,
                 'expired_at': {'Valid': True, 'Time': (dt.datetime.now(dt.timezone.utc)
                              + dt.timedelta(hours=24)).isoformat()}}]

    def request(self, method, path, payload=None, query=None):
        if path.endswith('image/all'):
            return [{'label': 'Miniconda', 'children': [{'label': 'conda3', 'children': [
                {'label': '3.10(ubuntu22.04)', 'children': [{'label': '11.8',
                 'label_name': {'uuid': load_policy()['preferred_image_uuid']}}]}]}]}]
        if path.endswith('price/preview'):
            return {**payload, 'deal_price': self.price}
        if path.endswith('wallet/balance'):
            return {'assets': 100_000}
        if path.endswith('create/prepay'):
            self.created += 1
            self.body = copy.deepcopy(payload)
            if self.failure == 'create-timeout':
                raise RequestUnknown('simulated lost create response')
            if self.failure == 'stock-race':
                raise ApiError('MachineGpuNumUpdateFailed')
            time.sleep(0.03)
            return {'uuid': 'test-order'}
        if path.endswith('order/pay'):
            self.payments += 1
            self.paid = True
            if self.failure == 'payment-timeout':
                raise RequestUnknown('simulated lost paid response')
            return 'test-instance'
        if path.endswith('instance/setting'):
            self.settings = payload['settings']['auto_trans_to_payg']
            return None
        if path.endswith('instance/detail'):
            return {'instance_uuid': 'test-instance', 'machine_id': self.body['instance_info']['machine_id'],
                    'charge_type': 'daily', 'req_gpu_amount': 1,
                    'snapshot_gpu_alias_name': 'RTX 4090D', 'auto_trans_to_payg': self.settings,
                    'expired_at': {'Valid': True, 'Time': (dt.datetime.now(dt.timezone.utc)
                                 + dt.timedelta(hours=24)).isoformat()}}
        if path.endswith('/order'):
            return {'order': {'uuid': 'test-order', 'machine_id': self.body['instance_info']['machine_id'],
                             'order_type': 'create_instance', 'charge_type': 'daily',
                             'price_info': self.body['price_info'], 'deal_price': self.price,
                             'machine_info': {'gpu_type': {'name': 'RTX 5090D' if self.failure == 'wrong-order-gpu'
                                                           else 'RTX 4090D'}},
                             'runtime_info': {'base_image_uuid': self.body['instance_info']['base_image_uuid']},
                             'status': 'paid' if self.paid else 'unpaid',
                             'product_uuid': 'test-instance'}}
        raise AssertionError('Unanticipated API call: ' + path)


class Notifications:
    def __init__(self):
        self.messages = []

    def send(self, text):
        self.messages.append(text)


class MonitorTests(unittest.TestCase):
    def setup_monitor(self, failure=None, price=45_000, rent=True):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        runtime = Runtime(Path(temporary.name))
        self.addCleanup(runtime.close)
        api, notify = FakeAPI(failure, price), Notifications()
        monitor = Monitor(api, runtime, load_policy(), notify, rent)
        return monitor, api, notify

    def test_five_workers_cover_all_six_regions(self):
        monitor, api, notify = self.setup_monitor(rent=False)
        monitor.run(once=True)
        self.assertEqual(len(set(api.regions)), 6)
        self.assertEqual(api.maximum, 5)
        self.assertEqual(api.created, 0)

    def test_concurrent_candidates_make_one_order_and_one_payment(self):
        monitor, api, notify = self.setup_monitor()
        monitor.preflight()
        barrier = threading.Barrier(5)
        def attempt(index):
            barrier.wait()
            monitor.try_purchase('重庆A区', ['cq-A1'], 'test-machine-' + str(index))
        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(attempt, range(5)))
        self.assertEqual((api.created, api.payments), (1, 1))
        self.assertEqual(monitor.runtime.state['status'], 'rented')
        self.assertEqual(api.settings, 0)
        self.assertEqual(monitor.runtime.state['receipt']['total_cny'], 45)
        monitor.notify()
        monitor.notify()
        self.assertEqual(len(notify.messages), 1)

    def test_payment_timeout_stops_and_restart_cannot_repurchase(self):
        monitor, api, notify = self.setup_monitor('payment-timeout')
        monitor.preflight()
        monitor.try_purchase('重庆A区', ['cq-A1'], 'test-machine')
        self.assertEqual(monitor.runtime.state['status'], 'payment_unknown')
        monitor.try_purchase('重庆A区', ['cq-A1'], 'another-machine')
        self.assertEqual((api.created, api.payments), (1, 1))
        with self.assertRaises(ValueError):
            monitor.preflight()
        result = monitor.reconcile()
        self.assertEqual(result['order']['status'], 'paid')
        self.assertEqual(api.payments, 1)

    def test_create_timeout_never_retries(self):
        monitor, api, notify = self.setup_monitor('create-timeout')
        monitor.preflight()
        monitor.try_purchase('重庆A区', ['cq-A1'], 'test-machine')
        monitor.try_purchase('重庆A区', ['cq-A1'], 'other')
        self.assertEqual((api.created, api.payments), (1, 0))
        self.assertEqual(monitor.runtime.state['status'], 'purchase_unknown')

    def test_actual_order_gpu_mismatch_prevents_payment(self):
        monitor, api, notify = self.setup_monitor('wrong-order-gpu')
        monitor.preflight()
        monitor.try_purchase('重庆A区', ['cq-A1'], 'test-machine')
        self.assertEqual((api.created, api.payments), (1, 0))
        self.assertEqual(monitor.runtime.state['status'], 'purchase_unknown')

    def test_known_stock_race_returns_to_watch_without_payment(self):
        monitor, api, notify = self.setup_monitor('stock-race')
        monitor.preflight()
        monitor.try_purchase('重庆A区', ['cq-A1'], 'test-machine')
        self.assertEqual(monitor.runtime.state['status'], 'watching')
        self.assertEqual(monitor.runtime.state['purchase_count'], 0)
        self.assertEqual(api.payments, 0)

    def test_budget_blocks_order_creation(self):
        for price in (80_001, -100, 0):
            monitor, api, notify = self.setup_monitor(price=price)
            monitor.preflight()
            monitor.try_purchase('重庆A区', ['cq-A1'], 'test-machine')
            self.assertEqual(api.created, 0)

    def test_wrong_gpu_low_disk_and_non_daily_are_rejected(self):
        for change in ({'gpu_name': 'RTX 5090D'}, {'gpu_name': 'RTX 4090 Pro'},
                       {'gpu_idle_num': 0}, {'max_instance_disk_size': 40 * 2**30},
                       {'pay_daily': False}, {'on_line': 6}):
            self.assertFalse(eligible({**machine(), **change}, ['cq-A1'], load_policy()))
        self.assertTrue(eligible(machine(), ['cq-A1'], load_policy()))

    def test_process_lock_and_stop_marker(self):
        monitor, api, notify = self.setup_monitor()
        with self.assertRaises(ValueError):
            Runtime(monitor.runtime.directory)
        (monitor.runtime.directory / 'STOP').touch()
        with self.assertRaises(ValueError):
            monitor.preflight()
        monitor.try_purchase('重庆A区', ['cq-A1'], 'test-machine')
        self.assertEqual(api.created, 0)

    def test_notification_failure_cannot_trigger_another_purchase(self):
        monitor, api, notify = self.setup_monitor()
        monitor.run(once=True)
        def failed(text):
            raise RequestUnknown('simulated webhook failure')
        notify.send = failed
        monitor.runtime.save(notification_status='pending')
        monitor.notify()
        self.assertEqual(monitor.runtime.state['status'], 'rented')
        self.assertEqual(monitor.runtime.state['notification_status'], 'pending')
        with self.assertRaises(ValueError):
            monitor.preflight()
        self.assertEqual((api.created, api.payments), (1, 1))

    def test_readonly_transport_refuses_mutations_and_other_origins(self):
        api = AutoDL({'base_url': 'https://www.autodl.com'})
        with self.assertRaises(ValueError):
            api.request('POST', '/api/v1/order/instance/create/prepay', {})
        with self.assertRaises(ValueError):
            AutoDL({'base_url': 'https://other.example'})
        self.assertEqual(creation_body('m', 'i', 'n')['price_info'], price_body('m'))


if __name__ == '__main__':
    unittest.main(verbosity=2)
