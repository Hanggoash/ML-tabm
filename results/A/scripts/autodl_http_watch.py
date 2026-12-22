"""Five-worker AutoDL monitor with a durable, single-purchase transaction.

Endpoints and bodies were observed in the logged-in official website or its
loaded JavaScript on 2026-12-22. No automatic retries of monetary requests.
Only Python's standard library is required. Default commands are read-only.
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import fcntl
import hashlib
import hmac
import json
import os
from pathlib import Path
import random
import re
import signal
import socket
import stat
import subprocess
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import build_opener, HTTPRedirectHandler, Request
import uuid

ROOT = Path(__file__).resolve().parents[3]
RUNTIME = ROOT / 'paper/local/autodl-watch'
POLICY = ROOT / 'results/A/scripts/autodl_watch_policy.json'
MODELS = ('RTX 4090', 'RTX 4090D')
REGIONS = {
    '西北B区': ['west-B', 'west-C', 'west-D', 'west-E'],
    '北京B区': ['bj-B1', 'bj-B2', 'bj-B3'],
    '重庆A区': ['cq-A1'],
    '内蒙B区': ['nm-B1', 'nm-B2'],
    '北京A区': ['beijing-A', 'beijing-B', 'beijing-D', 'beijing-E'],
    '佛山区': ['foshan-A'],
}
READ_APIS = {
    ('GET', '/api/v1/common'), ('POST', '/api/v1/machine/region/gpu_type'),
    ('POST', '/api/v1/user/machine/list'), ('POST', '/api/v1/instance'),
    ('POST', '/api/v1/image/all'), ('POST', '/api/v1/order/price/preview'),
    ('GET', '/api/v1/wallet/balance'), ('GET', '/api/v1/order'),
    ('GET', '/api/v1/instance/detail'),
}
WRITE_APIS = {
    ('POST', '/api/v1/order/instance/create/prepay'),
    ('PUT', '/api/v1/order/pay'), ('POST', '/api/v1/instance/setting'),
}
TERMINAL = {'purchase_submitting', 'order_created', 'payment_submitting',
            'payment_unknown', 'purchase_unknown', 'paid', 'rented',
            'experiments_running', 'completed', 'blocked', 'cancelled'}


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')


def durable_json(path, value):
    """Persist intent before any request can leave the process."""
    path = Path(path)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def private_config(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError('Private configuration is missing or is a symlink')
    if stat.S_IMODE(path.stat().st_mode) & 0o077:
        raise ValueError('Private configuration requires permissions 600')
    return json.loads(path.read_text())


class ApiError(Exception):
    def __init__(self, code):
        self.code = str(code)
        super().__init__('AutoDL rejected request: ' + self.code)


class RequestUnknown(Exception):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RequestUnknown('Redirect refused; credentials were not forwarded')


class AutoDL:
    def __init__(self, auth, allow_purchase=False):
        if auth.get('base_url') != 'https://www.autodl.com':
            raise ValueError('Only the verified AutoDL origin is allowed')
        self.auth, self.allow_purchase = auth, allow_purchase
        self.local = threading.local()

    def request(self, method, path, payload=None, query=None):
        api = (method, path)
        if api not in READ_APIS and not (self.allow_purchase and api in WRITE_APIS):
            raise ValueError('Endpoint or mutation is not permitted')
        if not hasattr(self.local, 'opener'):
            self.local.opener = build_opener(NoRedirect())
        url = self.auth['base_url'] + path
        if query:
            url += '?' + urlencode(query)
        headers = {'Authorization': self.auth['authorization'],
                   'AppVersion': self.auth['app_version'],
                   'Content-Type': 'application/json',
                   'Referer': self.auth['base_url'] + '/market/list'}
        data = None if payload is None else json.dumps(payload).encode()
        request = Request(url, data=data, headers=headers, method=method)
        try:
            with self.local.opener.open(request, timeout=15) as response:
                result = json.load(response)
        except HTTPError as error:
            if api in WRITE_APIS:
                raise RequestUnknown('Monetary or settings HTTP result is uncertain') from None
            raise ApiError('HTTP_' + str(error.code)) from None
        except (URLError, socket.timeout, TimeoutError, OSError, ValueError):
            raise RequestUnknown('Request did not return a verifiable response') from None
        if not isinstance(result, dict) or 'code' not in result:
            raise RequestUnknown('Unexpected API response schema')
        if result['code'] != 'Success':
            raise ApiError(result['code'])
        return result.get('data')

    def inventory(self, signs):
        data = self.request('POST', '/api/v1/machine/region/gpu_type',
                            {'region_sign_list': signs})
        result = {}
        for entry in data:
            for name in MODELS:
                if name in entry:
                    item = entry[name]
                    free, total = item['idle_gpu_num'], item['total_gpu_num']
                    if not isinstance(free, int) or not 0 <= free <= total:
                        raise ValueError('Invalid inventory count')
                    result[name] = {'free': free, 'total': total}
        return result

    def machines(self, signs, machine_id=None, page=1):
        body = {'charge_type': 'daily', 'region_sign': '',
                'gpu_type_name': list(MODELS), 'machine_tag_name': [],
                'gpu_idle_num': 1, 'mount_net_disk': False,
                'instance_disk_size_order': '', 'date_range': '',
                'date_from': '', 'date_to': '', 'page_index': page,
                'page_size': 90, 'pay_price_order': '', 'gpu_idle_type': '',
                'default_order': True, 'region_sign_list': signs,
                'cpu_arch': [], 'chip_corp': []}
        if machine_id:
            body['machine_id'] = machine_id
        return self.request('POST', '/api/v1/user/machine/list', body)

    def instances(self):
        values, page = [], 1
        while True:
            data = self.request('POST', '/api/v1/instance',
                                {'page_size': 100, 'page_index': page})
            values.extend(data['list'])
            if page >= data['max_page']:
                return values
            page += 1


def load_policy(path=POLICY):
    policy = json.loads(path.read_text())
    expected = {'gpu_count': 1, 'billing': 'day', 'days': 1,
                'max_total_cny': 80, 'auto_renew': False,
                'poll_seconds': 30, 'query_workers': 5}
    if any(policy.get(k) != v for k, v in expected.items()):
        raise ValueError('Purchase policy differs from user authorization')
    if policy.get('gpu_models') != list(MODELS):
        raise ValueError('Only the two exact authorized GPU models are allowed')
    if set(policy['preferred_regions']) != set(REGIONS):
        raise ValueError('Review changed region selection')
    return policy


def eligible(machine, signs, policy):
    try:
        cuda = tuple(int(v) for v in machine['highest_cuda_version'].split('.'))
        minimum = tuple(int(v) for v in policy['minimum_driver_cuda'].split('.'))
        price = next(v['current_price'] for v in machine['machine_sku_info']
                     if v['type'] == 'daily')
        deadline = machine.get('rent_deadline')
        deadline_ok = True
        if deadline and not str(deadline).startswith('0001-'):
            parsed = dt.datetime.fromisoformat(deadline.replace('Z', '+00:00'))
            deadline_ok = parsed.tzinfo is not None and parsed > (
                dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=1, minutes=5))
        return (machine['gpu_name'] in MODELS and machine['region_sign'] in signs
                and machine['gpu_idle_num'] >= 1 and machine['pay_daily'] is True
                and machine.get('chip_corp') == 'nvidia'
                and machine.get('cpu_arch') == 'x86'
                and machine.get('on_line') not in (3, 4, 5, 6)
                and machine['binding_instance_num'] < machine['max_instance_num']
                and machine['cpu_per_gpu'] >= policy['minimum_cpu_cores']
                and machine['mem_per_gpu'] >= policy['minimum_ram_gb'] * 2**30
                and machine['gpu_memory'] >= policy['minimum_vram_gb'] * 2**30
                and machine['max_instance_disk_size'] >=
                policy['minimum_total_data_disk_gb'] * 2**30
                and cuda >= minimum and 0 < price <= 80_000 and deadline_ok)
    except (KeyError, ValueError, TypeError, StopIteration):
        return False


def price_body(machine_id):
    return {'charge_type': 'daily', 'coupon_id_list': [], 'duration': 1,
            'expand_data_disk': 0, 'machine_id': machine_id, 'num': 1}


def verify_price(price, machine_id):
    expected = {'machine_id': machine_id, 'charge_type': 'daily',
                'duration': 1, 'num': 1, 'expand_data_disk': 0}
    if any(price.get(k) != v for k, v in expected.items()):
        raise ValueError('Price preview differs from the authorized configuration')
    total = price.get('deal_price')
    if isinstance(total, bool) or not isinstance(total, int) or not 0 < total <= 80_000:
        raise ValueError('Final total is invalid or exceeds CNY 80')
    if price.get('expand_system_disk', 0) or price.get('prepay_expand_data_disk'):
        raise ValueError('Unexpected paid disk option')
    return total


def creation_body(machine_id, image_id, name):
    return {'instance_info': {
        'machine_id': machine_id, 'charge_type': 'daily', 'req_gpu_amount': 1,
        'base_image_uuid': image_id, 'private_image_uuid': '',
        'reproduction_uuid': '', 'cg_application_uuid': '',
        'cg_application_info': {'image_name': '', 'current_version_id': 0,
                                'current_version': '', 'image_id': 0},
        'instance_name': name, 'expand_data_disk': 0, 'reproduction_id': 0,
    }, 'price_info': price_body(machine_id)}


class Runtime:
    def __init__(self, directory):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(directory, 0o700)
        self.file_lock = (directory / 'ledger.lock').open('a')
        os.chmod(directory / 'ledger.lock', 0o600)
        try:
            fcntl.flock(self.file_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.file_lock.close()
            raise ValueError('Another monitor owns the process purchase lock') from None
        self.path = directory / 'state.json'
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.state_lock = threading.RLock()

    def save(self, **changes):
        with self.state_lock:
            self.state.update(changes, updated_at=now())
            durable_json(self.path, self.state)

    def event(self, kind, **data):
        with self.state_lock:
            path = self.directory / 'events.jsonl'
            with path.open('a') as stream:
                os.chmod(path, 0o600)
                stream.write(json.dumps({'at': now(), 'event': kind, **data},
                                        ensure_ascii=False) + '\n')

    def stopped(self):
        return (self.directory / 'STOP').exists()

    def close(self):
        self.file_lock.close()


class Feishu:
    def __init__(self, config):
        url = urlparse(config.get('webhook', ''))
        if (url.scheme != 'https' or url.netloc != 'open.feishu.cn'
                or not re.fullmatch(r'/open-apis/bot/v2/hook/[a-f0-9-]{36}', url.path)
                or url.query or url.fragment):
            raise ValueError('Expected the user-provided Feishu custom bot webhook')
        self.config = config

    def send(self, text):
        body = {'msg_type': 'text', 'content': {'text': text}}
        if self.config.get('secret'):
            timestamp = str(int(time.time()))
            key = (timestamp + '\n' + self.config['secret']).encode()
            body.update(timestamp=timestamp, sign=base64.b64encode(
                hmac.new(key, b'', hashlib.sha256).digest()).decode())
        request = Request(self.config['webhook'], json.dumps(body).encode(),
                          {'Content-Type': 'application/json'}, method='POST')
        try:
            with build_opener(NoRedirect()).open(request, timeout=15) as response:
                result = json.load(response)
        except (OSError, ValueError, RequestUnknown):
            raise RequestUnknown('Feishu delivery was not confirmed') from None
        if result.get('code', result.get('StatusCode')) != 0:
            raise ApiError('FEISHU_' + str(result.get('code', result.get('StatusCode'))))


class Monitor:
    def __init__(self, api, runtime, policy, notifier=None, rent=False):
        self.api, self.runtime, self.policy = api, runtime, policy
        self.notifier, self.rent = notifier, rent
        self.purchase_lock = threading.Lock()
        self.stop = threading.Event()
        self.pause_lock = threading.Lock()
        self.not_before = 0

    def preflight(self):
        if (self.runtime.stopped() or self.runtime.state.get('purchase_count', 0)
                or self.runtime.state.get('status') in TERMINAL):
            raise ValueError('Prior purchase, uncertain result, or stop marker; use status/reconcile')
        if self.rent and self.notifier is None:
            raise ValueError('Configure and test notifications before renting')
        if self.api.instances():
            raise ValueError('Account already has an instance; review it before renting another')
        images = self.api.request('POST', '/api/v1/image/all',
                                  {'cpu_arch': ['x86'], 'chip_corp': ['nvidia']})
        def find(items, path=()):
            for item in items:
                label = item.get('label_name')
                if isinstance(label, dict) and label.get('uuid') == self.policy['preferred_image_uuid']:
                    return path, label
                value = find(item.get('children', []), path + (item['label'],))
                if value:
                    return value
        found = find(images)
        if not found or found[0][:3] != ('Miniconda', 'conda3', '3.10(ubuntu22.04)'):
            raise ValueError('Preferred image UUID no longer maps to the verified image')
        self.runtime.save(status='watching', monitor_mode='http', pid=os.getpid(),
                          policy=self.policy, purchase_count=0, last_started_at=now())

    def notify(self):
        state = self.runtime.state
        if state.get('notification_status') == 'sent':
            return
        receipt = state.get('receipt')
        if receipt:
            text = ('AutoDL / 机器学习任务A：租用成功\n'
                    f"实例：{receipt['instance_id']}\n"
                    f"地区：{receipt['region']}；GPU：{receipt['gpu_model']} × 1\n"
                    f"包日1天；实付 ¥{receipt['total_cny']:.2f}（上限¥80）\n"
                    f"到期：{receipt['expires_at']}\n到期转按量：关闭；无付费扩容\n"
                    '库存监控已结束。请回到当前会话继续部署任务A实验。')
        else:
            text = ('AutoDL / 机器学习任务A：监控停止，需要核实\n'
                    f"状态：{state.get('status')}；原因：{state.get('error', 'unknown')}\n"
                    f"订单：{state.get('order_id', '尚未核实')}\n"
                    '程序没有重发租用或支付请求。请查看本机状态与平台控制台。')
        durable_json(self.runtime.directory / 'notification_pending.json',
                     {'at': now(), 'text': text})
        try:
            self.notifier.send(text)
        except (ApiError, RequestUnknown):
            self.runtime.save(notification_status='pending')
        else:
            self.runtime.save(notification_status='sent', notified_at=now())

    def fail(self, status, error):
        self.stop.set()
        self.runtime.save(status=status, error=str(error))

    def check_region(self, region, signs):
        if self.stop.is_set() or self.runtime.stopped() or time.monotonic() < self.not_before:
            return
        try:
            inventory = self.api.inventory(signs)
            with self.runtime.state_lock:
                inventories = dict(self.runtime.state.get('inventories', {}))
                inventories[region] = {'models': inventory, 'checked_at': now()}
                self.runtime.save(inventories=inventories,
                                  checks=self.runtime.state.get('checks', 0) + 1)
            if not any(item['free'] >= 1 for item in inventory.values()):
                return
            page = 1
            while not self.stop.is_set():
                data = self.api.machines(signs, page=page)
                candidates = [m for m in data['list'] if eligible(m, signs, self.policy)]
                candidates.sort(key=lambda m: next(v['current_price'] for v in m['machine_sku_info']
                                                    if v['type'] == 'daily'))
                self.runtime.event('candidates', region=region,
                                   machines=[m['machine_id'] for m in candidates])
                for machine in candidates:
                    if self.rent:
                        self.try_purchase(region, signs, machine['machine_id'])
                if page >= data['max_page']:
                    return
                page += 1
        except ApiError as error:
            self.runtime.event('query_error', region=region, code=error.code)
            if error.code in {'HTTP_401', 'HTTP_403', 'Unauthorized', 'TokenExpired'}:
                self.fail('blocked', error)
            elif error.code == 'HTTP_429':
                with self.pause_lock:
                    self.not_before = max(self.not_before, time.monotonic() + 60)
        except (RequestUnknown, ValueError, KeyError, TypeError):
            self.runtime.event('query_error', region=region, code='READ_UNVERIFIED')

    def try_purchase(self, region, signs, machine_id):
        if not self.purchase_lock.acquire(blocking=False):
            return
        try:
            if self.stop.is_set() or self.runtime.stopped() or self.runtime.state.get('purchase_count'):
                return
            fresh = self.api.machines(signs, machine_id)['list']
            machine = next((m for m in fresh if m['machine_id'] == machine_id
                            and eligible(m, signs, self.policy)), None)
            if machine is None or self.api.instances():
                return
            price = self.api.request('POST', '/api/v1/order/price/preview', price_body(machine_id))
            total = verify_price(price, machine_id)
            wallet = self.api.request('GET', '/api/v1/wallet/balance', query={
                'charge_type': 'daily', 'product_type': 'instance', 'machine_id': machine_id})
            if wallet['assets'] - wallet.get('blocked_asset', 0) < total:
                self.fail('blocked', 'Insufficient usable balance')
                return
            if self.runtime.stopped():
                return
            claim = str(uuid.uuid4())
            name = 'ML-tabm-A-' + claim[:8]
            self.runtime.save(status='purchase_submitting', purchase_count=1, claim_id=claim,
                              instance_name=name, claimed_at=now(), machine_id=machine_id,
                              region=region, gpu_model=machine['gpu_name'], quote_milli_cny=total)
            try:
                order = self.api.request('POST', '/api/v1/order/instance/create/prepay',
                                         creation_body(machine_id, self.policy['preferred_image_uuid'], name))
            except ApiError as error:
                # This explicit response is the official UI's stock-race failure.
                # There is no order/payment call to retry in this branch.
                if error.code == 'MachineGpuNumUpdateFailed' and not self.api.instances():
                    self.runtime.event('stock_race_rejected', claim_id=claim)
                    self.runtime.save(status='watching', purchase_count=0, claim_id=None)
                    return
                raise
            self.runtime.save(status='order_created', order_id=order['uuid'])
            self.stop.set()  # Reservation created: all other work becomes read-only completion.
            self.complete_order(order['uuid'])
        except (RequestUnknown, ApiError, ValueError, KeyError, TypeError) as error:
            if self.runtime.state.get('purchase_count'):
                status = ('payment_unknown' if self.runtime.state.get('status') in
                          {'payment_submitting', 'paid'} else 'purchase_unknown')
                self.fail(status, error if isinstance(error, (ApiError, RequestUnknown, ValueError))
                          else 'Unexpected transaction schema')
            else:
                self.runtime.event('candidate_rejected', machine_id=machine_id,
                                   reason=str(error) if isinstance(error, ValueError) else type(error).__name__)
        finally:
            self.purchase_lock.release()

    def complete_order(self, order_id):
        detail = self.api.request('GET', '/api/v1/order', query={'order_uuid': order_id})['order']
        s = self.runtime.state
        p = detail['price_info']
        if (detail['uuid'] != order_id or detail['order_type'] != 'create_instance'
                or detail['machine_id'] != s['machine_id'] or detail['charge_type'] != 'daily'
                or p['num'] != 1 or p['duration'] != 1 or p['expand_data_disk'] != 0
                or detail['deal_price'] != s['quote_milli_cny']
                or detail['machine_info']['gpu_type']['name'] != s['gpu_model']
                or detail['runtime_info']['base_image_uuid'] != self.policy['preferred_image_uuid']
                or not 0 < detail['deal_price'] <= 80_000):
            raise ValueError('Order details differ from the verified quote')
        if detail['status'] not in {'paid', 'success'}:
            if self.runtime.stopped():
                raise ValueError('STOP received; reserved order left unpaid')
            if detail['status'] != 'unpaid':
                raise ValueError('Order is not payable; review its platform status')
            self.runtime.save(status='payment_submitting')
            instance_id = self.api.request('PUT', '/api/v1/order/pay', {'order_uuid': order_id})
            if not isinstance(instance_id, str) or not instance_id:
                raise RequestUnknown('Payment did not return an instance identifier')
            self.runtime.save(status='paid', instance_id=instance_id)
        else:
            instance_id = detail['product_uuid']
            self.runtime.save(status='paid', instance_id=instance_id)
        self.verify_instance(instance_id)

    def verify_instance(self, instance_id):
        deadline = time.monotonic() + 120
        instance = None
        while time.monotonic() < deadline:
            try:
                instance = self.api.request('GET', '/api/v1/instance/detail',
                                            query={'instance_uuid': instance_id})
                if instance and instance.get('instance_uuid') == instance_id:
                    break
            except (ApiError, RequestUnknown):
                pass
            time.sleep(2)
        if not instance or instance.get('instance_uuid') != instance_id:
            raise RequestUnknown('Paid instance not visible yet; no repeat payment')
        # The UI exposes this setting independently from creating/paying an order.
        self.api.request('POST', '/api/v1/instance/setting',
                         {'instance_uuid': instance_id, 'settings': {'auto_trans_to_payg': 0}})
        # Detail and list have different schemas: the list holds the GPU snapshot
        # and expiry setting; detail identifies the instance as instance_uuid.
        instance = next((item for item in self.api.instances()
                         if item.get('uuid') == instance_id), None)
        if instance is None:
            raise RequestUnknown('Paid instance is absent from the instance list')
        expiration = instance.get('expired_at')
        if not isinstance(expiration, dict) or expiration.get('Valid') is not True:
            raise ValueError('Instance expiry is missing or invalid')
        expired = expiration['Time']
        expiry = dt.datetime.fromisoformat(expired.replace('Z', '+00:00'))
        remaining = (expiry - dt.datetime.now(dt.timezone.utc)).total_seconds()
        if (instance.get('charge_type') != 'daily' or instance.get('req_gpu_amount') != 1
                or instance.get('snapshot_gpu_alias_name') != self.runtime.state['gpu_model']
                or instance.get('machine_id') != self.runtime.state['machine_id']
                or instance.get('auto_trans_to_payg') != 0 or expiry.tzinfo is None
                or not 0 < remaining <= 24 * 3600 + 600):
            raise ValueError('Instance does not confirm the authorized purchase and expiry setting')
        paid = self.api.request('GET', '/api/v1/order',
                                query={'order_uuid': self.runtime.state['order_id']})['order']
        if (paid['status'] not in {'paid', 'success'} or paid['product_uuid'] != instance_id
                or paid['deal_price'] != self.runtime.state['quote_milli_cny']):
            raise ValueError('Paid order and created instance do not match')
        receipt = {'claim_id': self.runtime.state['claim_id'], 'instance_id': instance_id,
                   'order_id': self.runtime.state['order_id'], 'gpu_model': self.runtime.state['gpu_model'],
                   'gpu_count': 1, 'billing': 'day', 'days': 1, 'auto_renew': False,
                   'auto_trans_to_payg': False, 'paid_disk_expansion_gb': 0,
                   'region': self.runtime.state['region'], 'expires_at': expired,
                   'total_cny': self.runtime.state['quote_milli_cny'] / 1000,
                   'status': 'rented', 'confirmed_at': now()}
        durable_json(self.runtime.directory / 'receipt.json', receipt)
        self.runtime.save(status='rented', receipt=receipt)
        self.runtime.event('rented', instance_id=instance_id, total_cny=receipt['total_cny'])
        self.stop.set()

    def reconcile(self):
        """Read only: never retry creation or payment after an unknown outcome."""
        s = self.runtime.state
        result = {'status': s.get('status'), 'instances': []}
        if s.get('order_id'):
            detail = self.api.request('GET', '/api/v1/order', query={'order_uuid': s['order_id']})['order']
            result['order'] = {k: detail.get(k) for k in ('uuid', 'status', 'product_uuid', 'deal_price')}
        for item in self.api.instances():
            result['instances'].append({k: item.get(k) for k in (
                'uuid', 'instance_name', 'machine_id', 'charge_type', 'req_gpu_amount',
                'snapshot_gpu_alias_name', 'expired_at', 'auto_trans_to_payg')})
        durable_json(self.runtime.directory / 'reconciliation.json', result)
        return result

    def run(self, once=False):
        self.preflight()
        with ThreadPoolExecutor(max_workers=5, thread_name_prefix='autodl-region') as pool:
            while not self.stop.is_set() and not self.runtime.stopped():
                started = time.monotonic()
                futures = [pool.submit(self.check_region, name, signs) for name, signs in REGIONS.items()]
                for future in as_completed(futures):
                    future.result()
                    if self.stop.is_set():
                        for pending in futures:
                            pending.cancel()
                        break
                if once:
                    break
                delay = max(0, 30 - (time.monotonic() - started), self.not_before - time.monotonic())
                # Short interruptible waits allow STOP, SIGTERM and SIGINT to end idle polling.
                deadline = time.monotonic() + delay + random.uniform(0, 1)
                while not self.stop.is_set() and not self.runtime.stopped() and time.monotonic() < deadline:
                    self.stop.wait(min(1, max(0, deadline - time.monotonic())))
        if self.runtime.stopped() and not self.runtime.state.get('purchase_count'):
            self.runtime.save(status='cancelled')
        if self.notifier and (self.runtime.state.get('receipt') or self.runtime.state.get('error')):
            self.notify()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('once', 'run', 'status', 'stop', 'reconcile', 'notify', 'test-notify'))
    parser.add_argument('--rent', action='store_true', help='Enable the explicitly authorized single purchase')
    parser.add_argument('--runtime', type=Path, default=RUNTIME)
    args = parser.parse_args()
    if args.command == 'stop':
        args.runtime.mkdir(parents=True, exist_ok=True, mode=0o700)
        (args.runtime / 'STOP').touch(mode=0o600)
        print('STOP recorded. No instance was released or deleted.')
        return
    if args.command == 'status':
        state = json.loads((args.runtime / 'state.json').read_text())
        print(json.dumps(state, ensure_ascii=False, indent=2))
        return
    if args.rent and args.command != 'run':
        parser.error('--rent is only allowed with run')
    if subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip() != 'A':
        raise ValueError('Expected the task A branch')
    notifier = Feishu(private_config(args.runtime / 'notify.json'))
    if args.command == 'test-notify':
        notifier.send('AutoDL / 机器学习任务A：飞书通知测试成功。此消息仅验证通知通道，尚未租用或扣费。')
        durable_json(args.runtime / 'notify_test.json', {
            'status': 'sent', 'at': now(), 'config_hash': hashlib.sha256(
                (args.runtime / 'notify.json').read_bytes()).hexdigest()})
        print('Feishu accepted the test message. No AutoDL purchase was submitted.')
        return
    runtime = Runtime(args.runtime)
    try:
        if args.rent:
            test_path = args.runtime / 'notify_test.json'
            tested = json.loads(test_path.read_text()) if test_path.exists() else {}
            current_hash = hashlib.sha256((args.runtime / 'notify.json').read_bytes()).hexdigest()
            if tested.get('status') != 'sent' or tested.get('config_hash') != current_hash:
                raise ValueError('Notification test has not succeeded')
        api = AutoDL(private_config(args.runtime / 'auth.json'), allow_purchase=args.rent)
        monitor = Monitor(api, runtime, load_policy(), notifier, args.rent)
        if args.command == 'reconcile':
            print(json.dumps(monitor.reconcile(), ensure_ascii=False, indent=2))
        elif args.command == 'notify':
            if not runtime.state.get('receipt') and not runtime.state.get('error'):
                raise ValueError('No real receipt or failure exists to notify')
            monitor.notify()
        else:
            def shutdown(signum, frame):
                (args.runtime / 'STOP').touch(mode=0o600)
                # An in-flight monetary request must finish recording its response.
            signal.signal(signal.SIGTERM, shutdown)
            signal.signal(signal.SIGINT, shutdown)
            monitor.run(once=args.command == 'once')
            print(json.dumps({'status': runtime.state.get('status'),
                              'checks': runtime.state.get('checks'),
                              'receipt': runtime.state.get('receipt')}, ensure_ascii=False))
    finally:
        runtime.close()


if __name__ == '__main__':
    try:
        main()
    except (ValueError, ApiError, RequestUnknown, OSError) as error:
        # Avoid traceback/request headers and never print private configurations.
        print('Monitor stopped:', str(error) if not isinstance(error, OSError) else type(error).__name__)
        raise SystemExit(1)
