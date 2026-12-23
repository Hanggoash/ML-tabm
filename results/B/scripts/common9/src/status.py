"""查看进度。只读，不接触 GPU。"""
import sqlite3
import time
from common import HERE, read

PARTS = [('①② 选学习率', "kind='train' AND role='tune'"),
         ('①② 正式训练', "kind='train' AND role='formal' AND gid NOT LIKE '%official%' AND gid NOT LIKE '%packed%' AND gid NOT LIKE '%mlp%'"),
         ('② 子模型分析', "kind='heads'"),
         ('③ 对照组训练', "kind='train' AND role='formal' AND (gid LIKE '%official%' OR gid LIKE '%packed%' OR gid LIKE '%mlp%')"),
         ('③ MLP×k 汇总', "kind='ensemble'"),
         ('④ 独占计时', "kind='timing'")]


def main():
    p = read(HERE/'runtime/progress.json', {})
    if not (HERE/'runtime/tasks.sqlite3').exists() or not p:
        print('还没开始，启动状态：', read(HERE/'runtime/wait-status.json', '无'))
        return
    db = sqlite3.connect(f"file:{HERE/'runtime/tasks.sqlite3'}?mode=ro", uri=True, timeout=60)
    print('时间', time.strftime('%m-%d %H:%M'), '| 阶段', p['phase'], '| 心跳', round(time.time()-p['time']), '秒前')
    for name, where in PARTS:
        c = dict(db.execute(f'SELECT status,count(*) FROM tasks WHERE {where} GROUP BY status').fetchall())
        extra = '，'.join(f'{k} {c[k]}' for k in ('running', 'failed', 'blocked', 'invalid') if c.get(k))
        print(f"{name}：{c.get('done', 0)+c.get('invalid', 0)}/{sum(c.values())}" + (f'（{extra}）' if extra else ''))
    print('每卡并发：', {f'GPU{g}': f"{v['active']}/{v['target']}" for g, v in p['gpus'].items()})
    weights = read(HERE/'assets/weights.json')
    rows = db.execute("SELECT tid,kind,status,started,finished FROM tasks WHERE kind IN ('train','timing')").fetchall()
    left = sum(weights[r[0]] for r in rows if r[1] == 'train' and r[2] in ('pending', 'running'))
    exact = sum(weights[r[0]] for r in rows if r[1] == 'timing' and r[2] in ('pending', 'running'))
    done = [r for r in rows if r[1] == 'train' and r[2] == 'done']
    if left+exact:
        speed = 1.0
        if len(done) >= 100:
            used = max(r[4] for r in done)-min(r[3] for r in done)
            speed = min(3, max(.3, used*2/sum(weights[r[0]] for r in done)))
        h = (left*speed+exact)/7200
        print(f'粗估还需 {h:.1f} 小时（大致 {h*.7:.1f}–{h*1.4:.1f}）' + ('' if len(done) >= 100 else '，完成 100 个训练后会按实测速度修正'))
    bad = db.execute("SELECT tid,status,attempt,substr(error,1,100) FROM tasks WHERE status IN ('failed','blocked') OR (status='pending' AND attempt>0) LIMIT 10").fetchall()
    print('失败或等待重试：', bad or '无')
    if (HERE/'results/ALL_DONE').exists():
        print('COMMON9_ALL_DONE  结果包：', HERE/'results/common9-v1-results.tar.gz')


if __name__ == '__main__':
    main()
