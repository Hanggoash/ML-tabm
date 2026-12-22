"""Verify split-reader identity and that missing/altered evidence cannot finish a stage."""
import copy
import json
from pathlib import Path
import tempfile

import analyze_stages_a as analysis
from gbdt_worker_a import configure_project, decode_nulls


def check_audit_gate():
    saved=analysis.ROOT
    try:
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);analysis.ROOT=root
            evaluation=root/'paper/exp/course/A/xgboost/california/0-evaluation'
            evaluation.mkdir(parents=True)
            (evaluation/'0.toml').write_text('seed = 0\nneighbors = "__null__"\n[data]\npath = "data/california"\n')
            row={'model':'xgboost','dataset_split':'california','data_directory':'data/california',
                 'config':str((evaluation/'0.toml').relative_to(root)), 'n_ensembles':0}
            expected={'seed':0,'neighbors':None,'data':{'path':'data/california'}}
            for seed in range(15):
                output=evaluation/str(seed);output.mkdir()
                report={'config':dict(expected,seed=seed),'metrics':{
                    'val':{'score':-.4,'rmse':.4},'test':{'score':-.5,'rmse':.5,'r2':.3}}}
                (output/'report.json').write_text(json.dumps(report));(output/'DONE').touch()
            _,issues=analysis.audit_group(row);assert not issues
            (evaluation/'14/DONE').unlink()
            _,issues=analysis.audit_group(row);assert issues and '14' in issues[0]
            (evaluation/'14/DONE').touch()
            report=json.loads((evaluation/'14/report.json').read_text())
            report['config']['seed']=13;(evaluation/'14/report.json').write_text(json.dumps(report))
            _,issues=analysis.audit_group(row);assert issues and 'mismatch' in issues[0]
            report['config']['seed']=14;report['metrics']['test']['score']=float('nan')
            (evaluation/'14/report.json').write_text(json.dumps(report))
            _,issues=analysis.audit_group(row);assert issues and 'Nonfinite' in issues[0]
    finally:analysis.ROOT=saved


def check_real_reader():
    import numpy as np
    from prepare_a import PAPER
    lib=configure_project('tabred')
    paths=[PAPER/'data/tabred/sberbank-housing',PAPER/'data/sberbank-housing']
    directory=next(p for p in paths if (p/'info.json').exists())
    task=lib.data.Task.from_dir(directory)
    data=lib.data.load_data(directory,'default')
    for part in ('train','val','test'):
        raw=np.load(directory/f'Y_{part}.npy',allow_pickle=False)
        assert np.array_equal(task.labels[part],raw)
        assert np.array_equal(data['y'][part],raw)
        for key in ('X_num','X_bin','X_cat'):
            path=directory/f'{key}_{part}.npy'
            if path.exists():assert np.array_equal(data[key.lower()][part],np.load(path,allow_pickle=False),equal_nan=key!='X_cat')


if __name__=='__main__':
    check_audit_gate()
    check_real_reader()
    print('PASS: official TabReD reader preserves all original split arrays; '
          'null-sentinel configurations match reports; missing DONE, wrong seed and NaN block stage completion')
