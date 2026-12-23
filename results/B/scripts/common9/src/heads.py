"""CPU-only B/G selection. This module never imports torch or creates a CUDA context."""
import json
import math
from pathlib import Path
import numpy as np
from common import HERE,PROJECT,read,write


def auc(y,p):
    y=np.asarray(y);p=np.asarray(p)
    n1=int((y==1).sum());n0=len(y)-n1
    if n1==0 or n0==0:raise ValueError('ROC-AUC requires both classes')
    order=np.argsort(p,kind='mergesort');s=p[order]
    starts=np.r_[0,np.flatnonzero(s[1:]!=s[:-1])+1];ends=np.r_[starts[1:],len(s)]
    ranks=np.repeat((starts+1+ends)/2,ends-starts)
    return float((ranks[y[order]==1].sum()-n1*(n1+1)/2)/(n1*n0))


def metrics(y,p,info):
    y=np.asarray(y);p=np.asarray(p)
    if not np.isfinite(p).all():raise ValueError('Non-finite member prediction')
    if info['task_type']=='regression':
        target=y.astype(np.float64);diff=p.astype(np.float64)-target;mse=float(np.mean(diff**2))
        result=dict(rmse=math.sqrt(mse),mae=float(np.mean(np.abs(diff))))
        denom=float(np.sum((target-target.mean())**2))
        result['r2']=1-float(np.sum(diff**2))/denom if denom else (1.0 if mse==0 else 0.0)
        result['score']=-result['rmse'];return result
    labels=np.rint(p).astype(np.int64) if info['task_type']=='binclass' else p.argmax(-1)
    result=dict(accuracy=float(np.mean(labels==y)))
    if info['task_type']=='binclass':result['roc-auc']=auc(y,p)
    key=info.get('score','accuracy');result['score']=result[key]
    return result


def select(predictions,y,info):
    k=predictions.shape[1]
    primary=info.get('score','rmse' if info['task_type']=='regression' else 'accuracy')
    def score(p):
        if primary=='rmse':return -float(np.sqrt(np.mean((p-y)**2)))
        if primary=='roc-auc':return auc(y,p)
        labels=np.rint(p) if info['task_type']=='binclass' else p.argmax(-1)
        return float(np.mean(labels==y))
    individual=[score(predictions[:,i].astype(np.float64)) for i in range(k)]
    best=max(range(k),key=lambda i:(individual[i],-i))
    full=score(predictions.mean(1,dtype=np.float64))
    chosen=[best];total=predictions[:,best].astype(np.float64);current=individual[best];trace=[]
    # Regression uses exact quadratic sufficient statistics, avoiding repeated full-array RMSE scans.
    gram=py=y2=None
    if primary=='rmse' and k>1:
        gram=np.zeros((k,k),dtype=np.float64);py=np.zeros(k,dtype=np.float64);y2=0.0
        for begin in range(0,len(y),8192):
            p=np.asarray(predictions[begin:begin+8192],dtype=np.float64)
            target=np.asarray(y[begin:begin+8192],dtype=np.float64)
            gram+=p.T@p;py+=p.T@target;y2+=float(target@target)
    while len(chosen)<k:
        remaining=[i for i in range(k) if i not in chosen]
        if gram is not None:
            q=len(chosen)+1;squared=float(gram[np.ix_(chosen,chosen)].sum())
            sy=float(py[chosen].sum())
            scores={i:-math.sqrt(max(0.0,((squared+2*gram[chosen,i].sum()+gram[i,i])/q**2-2*(sy+py[i])/q+y2)/len(y))) for i in remaining}
        else:scores={i:score((total+predictions[:,i])/(len(chosen)+1)) for i in remaining}
        candidate=max(remaining,key=lambda i:(scores[i],-i));value=scores[candidate]
        if value<=current and current>full:
            trace.append(dict(size=len(chosen),score=current,best_addition=value,action='stop'));break
        trace.append(dict(size=len(chosen),score=current,best_addition=value,added=candidate))
        chosen.append(candidate);total+=predictions[:,candidate];current=score(total/len(chosen))
    return dict(best=[best],greedy=chosen,full=list(range(k)),trace=trace,individual_val_scores=individual,
                full_val_score=full,greedy_val_score=current,aggregation='float64 probability/raw-label mean',
                stopping='paper D.6: no improving addition AND current score better than full; unique members')


def run(output,group,destination):
    output=Path(output);info=read(HERE/'assets/datasets.json')[group['dataset']]['info']
    data=PROJECT/'vendor/tabm/paper/data'/group['dataset']
    val=np.load(output/'heads-val.npy',mmap_mode='r');test=np.load(output/'heads-test.npy',mmap_mode='r')
    yval=np.load(data/'Y_val.npy');ytest=np.load(data/'Y_test.npy')
    # Match upstream Task.from_dir float32 regression labels.
    if info['task_type']=='regression':yval=yval.astype('float32');ytest=ytest.astype('float32')
    selection=select(val,yval,info);results={};aggregates={}
    for name in ['full','best','greedy']:
        indices=selection[name]
        predictions={part:np.mean(p[:,indices],axis=1,dtype=np.float64) for part,p in [('val',val),('test',test)]}
        results[name]=dict(members=indices,n_members=len(indices),
                          val=metrics(yval,predictions['val'],info),test=metrics(ytest,predictions['test'],info))
        if name!='full':
            for part,p in predictions.items():aggregates[name+'_'+part]=p
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(destination.with_suffix('.npz'),**aggregates)
    write(destination,dict(group=group,selection=selection,results=results,device='CPU',
                           source=str(output.relative_to(HERE)),test_used_for_selection=False))
    # Only temporary member predictions are removed after successful durable export.
    del val,test
    for part in ['val','test']:(output/f'heads-{part}.npy').unlink()
    return results
