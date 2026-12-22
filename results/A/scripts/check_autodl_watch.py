"""Synthetic checks for budget, exact model, stale data and duplicate purchase guards."""
import datetime as dt
import tempfile
from pathlib import Path
from autodl_watch import Ledger, load_policy, POLICY, stock_from_snapshot

policy=load_policy(POLICY)
snapshot='''1 checkbox Description: RTX 4090 (1/1736), Value: 1
2 text 西北B区 / 404机 fc6b409c16
3 text RTX 4090 / 24 GB
4 text 空闲/总量 1 / 8
5 text CPU: 25 核，Xeon
6 text 内存: 92 GB
7 text 数据盘: 50 GB ，可扩容 2350 GB
8 text CUDA版本: ≤ 13.0
9 text ￥ 42.75 /日
'''
def rejects(function):
    try:function()
    except ValueError:return
    raise AssertionError('Expected rejection')

rejects(lambda:stock_from_snapshot('1 text RTX 4090D (1/100)'))
rejects(lambda:stock_from_snapshot('1 text RTX 4090 (2/1)'))
rejects(lambda:stock_from_snapshot('1 text RTX 4090 (0/2)\n2 text RTX 4090 (1/2)'))
with tempfile.TemporaryDirectory(prefix='a-stock-test-') as temp:
    ledger=Ledger(Path(temp),policy)
    try:
        ledger.arm('synthetic-test-thread')
        assert ledger.observe(snapshot,'西北B区')['status']=='candidate_available'
        assert ledger.observe('1 text RTX 4090 (0/1344)','北京B区')['status']=='watching'
        assert ledger.state['inventories']['西北B区']['free']==1
        assert ledger.state['inventories']['北京B区']['free']==0
        rejects(lambda:ledger.observe(snapshot,'北京B区'))
        ledger.observe(snapshot,'西北B区')
        rejects(lambda:ledger.claim('fc6b409c16',80.01))
        rejects(lambda:ledger.claim('other-machine',42.75))
        ledger.state['last_check_at']=(dt.datetime.now().astimezone()-dt.timedelta(minutes=4)).isoformat()
        rejects(lambda:ledger.claim('fc6b409c16',42.75))
        ledger.observe(snapshot)
        claim=ledger.claim('fc6b409c16',80)
        rejects(lambda:ledger.claim('fc6b409c16',80))
        rejects(lambda:ledger.arm('synthetic-test-thread'))
        rejects(lambda:ledger.receipt({'claim_id':'wrong','status':'rented'}))
        assert ledger.observe(snapshot)['status']=='purchase_submitting'
        receipt={'claim_id':claim['claim_id'],'status':'rented','instance_id':'synthetic-only',
                 'gpu_model':'RTX 4090','gpu_count':1,'billing':'day','days':1,
                 'auto_renew':False,'total_cny':80,
                 'expires_at':(dt.datetime.now().astimezone()+dt.timedelta(days=1)).isoformat()}
        assert ledger.receipt(receipt)['status']=='rented'
        rejects(lambda:ledger.claim('fc6b409c16',80))
    finally:ledger.close()
print('PASS synthetic inventory/authorization/deduplication checks; no browser or purchase actions.')
