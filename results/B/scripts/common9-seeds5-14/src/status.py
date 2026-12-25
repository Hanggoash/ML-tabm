"""查看进度。只读，不接触 GPU。"""
import sqlite3
import time
from common import HERE, read

PARTS = [('①② 正式训练', "kind='train' AND gid NOT LIKE '%official%' AND gid NOT LIKE '%packed%'"),
         ('② 子模型分析', "kind='heads'"),
         ('③ 对照组训练', "kind='train' AND (gid LIKE '%official%' OR gid LIKE '%packed%')")]


def main():
    p = read(HERE/'runtime/progress.json', {})
    if not (HERE/'runtime/tasks.sqlite3').exists() or not p:
        print('还没开始，启动状态：', read(HERE/'runtime/wait-status.json', '无'))
        return
    db = sqlite3.connect(f"file:{HERE/'runtime/tasks.sqlite3'}?mode=ro", uri=True, timeout=60)
    print('时间', time.strftime('%m-%d %H:%M'), '| 阶段', p['phase'], '| 心跳', round(time.time()-p['time']), '秒前')
    cards = (p.get('extra') or {}).get('opened', [])
    for name, where in PARTS:
        c = dict(db.execute(f'SELECT status,count(*) FROM tasks WHERE {where} GROUP BY status').fetchall())
        extra = '，'.join(f'{k} {c[k]}' for k in ('running', 'failed', 'blocked', 'invalid') if c.get(k))
        print(f"{name}：{c.get('done', 0)+c.get('invalid', 0)}/{sum(c.values())}" + (f'（{extra}）' if extra else ''))
    print('每卡并发：', {f'GPU{g}': f"{v['active']}/{v['target']}"+('' if int(g) in cards or v['active'] or p['phase'] != 'training' else ' 等待空出') for g, v in p['gpus'].items()})
    weights = read(HERE/'assets/weights.json')
    rows = db.execute("SELECT tid,status,started,finished,gpu FROM tasks WHERE kind='train'").fetchall()
    left = sum(weights[r[0]] for r in rows if r[1] in ('pending', 'running'))
    done = [r for r in rows if r[1] == 'done']
    if left:
        speed = 1.0
        if len(done) >= 100:
            spans = [[r for r in done if r[4] == g] for g in (0, 1)]
            used = sum(max(r[3] for r in x)-min(r[2] for r in x) for x in spans if x)
            speed = min(3, max(.3, used/sum(weights[r[0]] for r in done)))
        n = max(1, len(cards))
        h = left*speed/3600/n
        print(f'按现在用 {n} 张卡粗估还需 {h:.1f} 小时（大致 {h*.7:.1f}–{h*1.4:.1f}）')
    bad = db.execute("SELECT tid,status,attempt,substr(error,1,100) FROM tasks WHERE status IN ('failed','blocked') OR (status='pending' AND attempt>0) LIMIT 10").fetchall()
    print('失败或等待重试：', bad or '无')
    if (HERE/'results/ALL_DONE').exists():
        print('SEEDS_ALL_DONE  结果包：', HERE/f'results/{HERE.name}-results.tar.gz')


if __name__ == '__main__':
    main()
