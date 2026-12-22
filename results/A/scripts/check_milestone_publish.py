"""Exercise milestone curation and publication against real, disposable Git remotes."""
import csv
import datetime as dt
import io
import json
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch

import milestone_a as ms
import publish_a as pub


def run(root, *args):
    result = subprocess.run(['git',*args],cwd=root,capture_output=True,text=True)
    if result.returncode:
        raise AssertionError(result.stderr)
    return result.stdout.strip()


def commit(root, subject):
    run(root,'add','.')
    run(root,'commit','-m',subject)
    return run(root,'rev-parse','HEAD')


def write(root, name, content):
    path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(content)


def main():
    nested = {'score': .8, 'accuracy': .8,
              '0': {'precision': .87, 'recall': .96, 'f1-score': .92, 'support': 1274.0},
              'macro avg': {'precision': .82, 'support': 1600.0}}
    ms.valid_metrics({'metrics': {'val': nested, 'test': nested}})
    for invalid in ({'score': float('nan')}, {'0': {'precision': float('inf')}}):
        try:
            ms.valid_metrics({'metrics': {'val': nested | invalid, 'test': nested}})
        except ValueError:
            pass
        else:
            raise AssertionError('Non-finite nested/required metric accepted')
    with tempfile.TemporaryDirectory() as temporary:
        root=Path(temporary)/'work';root.mkdir()
        run(root,'init','-b','A');run(root,'config','user.name','A test');run(root,'config','user.email','a@example.invalid')
        write(root,'.gitignore','paper/local/\n')
        write(root,'README.md','shared baseline\n');write(root,'results/B/keep.md','B baseline\n')
        write(root,'results/A/LOG.md','# A log\n')
        base=commit(root,'base already on GitHub')
        remote=Path(temporary)/'github.git';run(root,'init','--bare',str(remote))
        run(root,'push',str(remote),'A:A');run(root,'remote','add','origin',str(remote))
        rows=[]
        for dataset in ms.COMMON9:
            split='tabred/'+dataset if dataset in ms.TABRED else dataset
            for model in ms.MODELS:
                evaluation=f'paper/exp/course/A/{model}/{split}/0-evaluation'
                config={'data':{'path':'data/'+dataset}}
                write(root,evaluation+'/0.toml','[data]\npath="data/'+dataset+'"\n')
                rows.append({'model':model,'dataset_split':split,'data_directory':'data/'+dataset,
                             'config':evaluation+'/0.toml','n_seeds':15})
                if model in ms.MODELS[:2]:
                    for seed in range(15):
                        report={'config':config|{'seed':seed},'metrics':{'val':{'score':.7},'test':{'score':.8,'accuracy':.8}}}
                        write(root,f'{evaluation}/{seed}/report.json',json.dumps(report))
                        write(root,f'{evaluation}/{seed}/DONE','')
                    for index in range(3):
                        out=f'paper/exp/course/A/{model}/{split}/0-ensemble-5/{index}'
                        report={'config':{'data':config['data'],'seeds':list(range(index*5,index*5+5))},
                                'metrics':{'val':{'score':.7},'test':{'score':.8,'accuracy':.8}}}
                        write(root,out+'/report.json',json.dumps(report));write(root,out+'/DONE','')
        stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        write(root,'results/A/experiment_manifest.csv',stream.getvalue())
        write(root,'results/A/TABRED_DATA_PREPARATION.md','# verified data\n')
        write(root,'results/A/logs/shared_tabred_prepared.json',json.dumps({'completed_at':'2026-12-22T06:44:00+00:00',
              'datasets':dict.fromkeys(ms.TABRED,{}),'available_dataset_splits':83,'available_model_configs':327}))
        write(root,'results/A/scripts/run_a.py','# reviewed reproduction runner\n')
        write(root,'results/A/AUTO_COMMIT.md','# local detailed commits\n')
        write(root,'paper/exp/course/A/mlp/adult/0-evaluation/0/model.pt','weights must stay local')
        write(root,'paper/data/private.npy','data must stay local')
        write(root,'results/B/keep.md','unrelated source update\n')
        fine1=commit(root,'[A] exp: a fine-grained seed update')
        partial='paper/exp/course/A/tabm-mini-piecewiselinear/adult/0-evaluation/0'
        write(root,partial+'/report.json',json.dumps({'config':{'seed':0},'metrics':{}}))
        write(root,partial+'/DONE','')
        write(root,'results/A/auto_progress_results.csv','partial progress\n')
        source=commit(root,'[A] exp: partial ongoing experiment')

        state=root/'paper/local/a-stage-publisher';state.mkdir(parents=True)
        key=root/'paper/local/experiment-monitor/id_ed25519';key.parent.mkdir();key.write_text('fixture: not used for local transport')
        next_push=(dt.datetime.now().astimezone()+dt.timedelta(hours=6)).isoformat()
        pub.atomic_json(state/'status.json',{'published_head':base,'last_push_at':dt.datetime.now().astimezone().isoformat(),'next_push_at':next_push})
        original_command=pub.command;calls=[]
        def transport(args,cwd,env=None):
            calls.append(args)
            if args==['git','remote','get-url','origin']:
                return 'https://github.com/Hanggoash/ML-tabm.git'
            args=[str(remote) if value=='https://github.com/Hanggoash/ML-tabm.git' else value for value in args]
            return original_command(args,cwd,env)
        with patch.object(pub,'REMOTE',str(root)),patch.object(pub,'command',side_effect=transport):
            preview=pub.publish(root=root,preview=True)
            assert preview['next_push_at']==next_push and preview['published_head']==base
            assert len(preview['pending_milestones'])==3
            assert not any('push' in args for args in calls)
            assert run(remote,'rev-parse','refs/heads/A')==base
            published_candidate=preview['prepared_head']
            repository=state/'repository.git'
            assert subprocess.run(['git','merge-base','--is-ancestor',source,published_candidate],cwd=repository).returncode==1
            assert run(repository,'show',published_candidate+':results/B/keep.md')=='B baseline'
            files=run(repository,'ls-tree','-r','--name-only',published_candidate).splitlines()
            assert not any(name.endswith('model.pt') or name.startswith('paper/data/') for name in files)
            assert partial+'/report.json' not in files and 'results/A/auto_progress_results.csv' not in files
            assert 'paper/exp/course/A/mlp/tabred/ecom-offers/0-evaluation/14/report.json' in files
            assert 'paper/exp/course/A/tabm/tabred/sberbank-housing/0-ensemble-5/2/DONE' in files
            message=run(repository,'log','--format=%B',base+'..'+published_candidate)
            assert 'Milestone-Id:' in message and 'Source-Head: '+source in message
            assert message.count('[A] result:') == 3
            assert '[A] exp: partial ongoing experiment' not in message
            status=json.loads((state/'status.json').read_text());status['next_push_at']=(dt.datetime.now().astimezone()-dt.timedelta(seconds=1)).isoformat()
            pub.atomic_json(state/'status.json',status)
            published=pub.publish(root=root)
            assert published['push_status']=='published' and published['published_source_head']==source
            assert run(remote,'rev-parse','refs/heads/A')==published_candidate
            assert run(remote,'rev-list','--count',base+'..refs/heads/A')=='3'
            assert any('refs/heads/github-milestones-A:refs/heads/A' in args for args in calls)
            assert not any('--force' in args or 'refs/remotes/autodl/A:refs/heads/A' in args for args in calls)
            repeat=pub.publish(root=root)
            assert not repeat['pending_milestones'] and repeat['prepared_head']==published_candidate

            # A new fine-grained progress commit is backed up, but produces no milestone.
            write(root,'results/A/auto_progress_results.csv','more partial progress\n')
            later=commit(root,'[A] result: refresh progress only')
            repeat=pub.publish(root=root)
            assert repeat['fetched_head']==later and not repeat['pending_milestones']
            assert run(repository,'rev-parse','refs/heads/source-A')==later

            # A reviewed comparison declaration includes complete prerequisite evidence.
            selected=[r for r in rows if r['model'] in ms.MODELS[:2] and r['dataset_split'] in ms.COMMON9[:7]]
            write(root,'results/A/review/summary.csv','comparison,completed\n')
            declaration={'id':'review7','status':'completed','title':'首批对比分析完成',
                         'groups':selected,'files':['results/A/review/summary.csv']}
            write(root,'results/A/milestones/declarations/review7.json',json.dumps(declaration))
            reviewed=commit(root,'[A] result: comparison complete')
            status=json.loads((state/'status.json').read_text());status['next_push_at']=(dt.datetime.now().astimezone()-dt.timedelta(seconds=1)).isoformat()
            pub.atomic_json(state/'status.json',status)
            last_push=status['last_push_at'];old_head=status['published_head'];due=status['next_push_at']
            def fail_push(args,cwd,env=None):
                if 'push' in args:raise RuntimeError('simulated network outage')
                return transport(args,cwd,env)
            with patch.object(pub,'command',side_effect=fail_push):
                try:pub.publish(root=root)
                except RuntimeError as error:assert 'network outage' in str(error)
                else:raise AssertionError('Failure was hidden')
            pending=json.loads((state/'status.json').read_text())
            assert pending['last_push_at']==last_push and pending['next_push_at']==due and pending['published_head']==old_head
            assert len(pending['pending_milestones'])==1
            retry=pub.publish(root=root)
            assert retry['published_source_head']==reviewed and len(retry['published_milestones'])==1
            assert run(remote,'rev-list','--count',base+'..refs/heads/A')=='4'

        # Invalid completed reports block publication instead of creating false milestones.
        bad=root/'paper/exp/course/A/mlp/adult/0-evaluation/0/report.json'
        old=bad.read_text();report=json.loads(old);report['config']['seed']=9;bad.write_text(json.dumps(report))
        broken=commit(root,'bad fixture')
        run(repository,'fetch',str(root),'refs/heads/A:refs/remotes/autodl/A')
        try:ms.prepare(repository,broken,retry['published_head'])
        except ValueError as error:assert 'seed/configuration' in str(error)
        else:raise AssertionError('Invalid seed accepted')
        bad.write_text(old)
        declaration['groups']=[next(r for r in rows if r['model']=='tabm-mini-piecewiselinear' and r['dataset_split']=='adult')]
        write(root,'results/A/milestones/declarations/review7.json',json.dumps(declaration))
        unfinished=commit(root,'unfinished declaration fixture')
        run(repository,'fetch',str(root),'refs/heads/A:refs/remotes/autodl/A')
        try:ms.prepare(repository,unfinished,retry['published_head'])
        except ValueError as error:assert 'unfinished' in str(error)
        else:raise AssertionError('Unfinished declaration accepted')
        print('PASS: real fast-forward milestone pushes, local full-history backup, nested evidence, no fine-grained ancestry, '
              'no partial/weights/data/B changes, dedup/progress skipping, six-hour schedule, failure retry, invalid evidence rejection')


if __name__=='__main__':
    main()
