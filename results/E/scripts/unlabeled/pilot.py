"""试点：D 不需要标签，能否用来 (1) 在无标签数据上训练，(2) 挑选要标注的样本。
在 pilot/paper/ 下运行：python pilot.py prep1 | prep2 | analyze"""
import json, re, sys
from pathlib import Path
import numpy as np
SRC=Path('../../repo_e/paper'); N0,ADD,NVAL=1000,1000,500
DS={'california':'california','house':'house','diamond':'diamond','superconduct':'regression-num-medium-0-superconduct'}
SEEDS=range(5)
def arrays(d):
    p=SRC/'data'/DS[d]; return {f.stem:np.load(f,allow_pickle=True) for f in p.glob('*.npy')}, json.loads((p/'info.json').read_text())
def split(d,s,n):
    r=np.random.default_rng(1000+s); perm=r.permutation(n); return perm[:N0],perm[N0:]
def make_data(d,s,name,lab):
    A,info=arrays(d); n=len(A['Y_train']); _,pool=split(d,s,n)
    v=np.random.default_rng(2000+s).permutation(len(A['Y_val']))[:NVAL]
    out=Path('data')/f'{d}-{s}-{name}'; out.mkdir(parents=True,exist_ok=True)
    for k,a in A.items():
        b,part=k.rsplit('_',1)
        if part=='train': np.save(out/f'{k}.npy',a[lab])
        elif part=='val': np.save(out/f'{k}.npy',a[v])
        elif part=='test': np.save(out/f'{k}.npy',np.concatenate([a,A[b+'_train'][pool]]))
    info.update(name=out.name,id=out.name+'--default',train_size=len(lab),val_size=NVAL,test_size=len(A['Y_test'])+len(pool))
    (out/'info.json').write_text(json.dumps(info)); (out/'READY').touch()
    return len(A['Y_test'])
def make_cfg(d,s,arm,data,ntest,extra=''):
    c=[f for f in (SRC/'exp/course/E/d-weight/2').glob(f'**/0-evaluation/{s}.toml') if f.parent.parent.name.endswith(d)]
    assert len(c)==1,c; t=c[0].read_text()
    t=re.sub(r'(?m)^d_weight = .*\n','',t); t=re.sub(r'(?m)^patience = .*','patience = 40',t); t=re.sub(r'(?m)^batch_size = .*','batch_size = 128\\neval_batch_size = 4096',t)
    t=re.sub(r'(?m)^path = .*',f'path = "data/{data}"',t); t=re.sub(r'(?m)^cache = .*','cache = false',t)
    if extra: t=t.replace('\n[data]',f'\n{extra}\n[data]',1)
    p=Path(f'exp/pilot/{arm}/{d}/{s}.toml'); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(t); return str(p)
def load(arm,d,s):
    A,_=arrays(d); y=A['Y_test'].astype(float); h=np.load(f'exp/pilot/{arm}/{d}/{s}/head_predictions.npz')['test'].astype(float); return h[:len(y)],y,h[len(y):]
def prep1():
    L=[]
    for d in DS:
        for s in SEEDS:
            A,_=arrays(d); lab,_p=split(d,s,len(A['Y_train'])); nt=make_data(d,s,'base',lab)
            L.append(make_cfg(d,s,'base',f'{d}-{s}-base',nt))
            for w in (1.0,4.0): L.append(make_cfg(d,s,f'semi{w:g}',f'{d}-{s}-base',nt,f'[unlabeled]\nweight = {w}\nstart = {nt}\n'))
    Path('list1').write_text('\n'.join(L)+'\n'); print(len(L))
def prep2():
    L=[]
    for d in DS:
        for s in SEEDS:
            A,_=arrays(d); lab,pool=split(d,s,len(A['Y_train'])); _,_,h=load('base',d,s); D=h.var(1); assert len(D)==len(pool)
            r=np.random.default_rng(3000+s)
            P={'al-random':r.permutation(len(pool))[:ADD],'al-topD':np.argsort(-D)[:ADD],'al-probD':r.choice(len(pool),ADD,replace=False,p=D/D.sum()),'al-topvalue':np.argsort(-h.mean(1))[:ADD]}
            for a,i in P.items():
                nt=make_data(d,s,a,np.concatenate([lab,pool[i]])); L.append(make_cfg(d,s,a,f'{d}-{s}-{a}',nt))
    Path('list2').write_text('\n'.join(L)+'\n'); print(len(L))
def prep3():
    # 看到 semi1、semi4 的结果后追加：更大的权重，以及只在有标签数据上加同样权重的对照
    L=[]
    for d in DS:
        for s in SEEDS:
            nt=len(np.load(SRC/'data'/DS[d]/'Y_test.npy'))
            L.append(make_cfg(d,s,'semi16',f'{d}-{s}-base',nt,f'[unlabeled]\nweight = 16.0\nstart = {nt}\n'))
            L.append(make_cfg(d,s,'lab4',f'{d}-{s}-base',nt,'d_weight = 5.0\n'))
    Path('list3').write_text('\n'.join(L)+'\n'); print(len(L))
def analyze():
    arms=[a for a in ['base','semi1','semi4','semi16','lab4','al-random','al-topD','al-probD','al-topvalue'] if Path(f'exp/pilot/{a}').exists()]
    for d in DS:
        print('##',d); R={}
        for a in arms:
            x=[]
            for s in SEEDS:
                if not Path(f'exp/pilot/{a}/{d}/{s}/DONE').exists(): x.append((np.nan,np.nan)); continue
                h,y,_=load(a,d,s); x.append((np.sqrt(((h.mean(1)-y)**2).mean()),h.var(1).mean()))
            R[a]=np.array(x)
        for a in arms:
            b=R['al-random' if a.startswith('al-') else 'base'][:,0]; r=R[a][:,0]
            print(f'  {a:12s} RMSE {r.mean():.4f}±{r.std(ddof=1):.4f}  相对对照 {100*(r/b-1).mean():+.2f}%  更好 {(r<b).sum()}/5  D {R[a][:,1].mean():.4g}')
globals()[sys.argv[1]]()
