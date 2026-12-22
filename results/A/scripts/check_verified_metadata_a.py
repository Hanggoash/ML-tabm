"""Check original-file exceptions and reject altered arrays or metadata."""
import hashlib
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np
import prepare_a
import verified_metadata_a as verified


def main():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        logs = root/'results/A/logs'; logs.mkdir(parents=True)
        directory = root/'paper/data/regression-cat-medium-4-Mercedes_Benz_Greener_Manufacturing'
        directory.mkdir(parents=True)
        info = {'task_type':'regression','train_size':8,'val_size':4,'test_size':885}
        (directory/'info.json').write_text(json.dumps(info))
        for part, n in [('train',8),('val',4),('test',884)]:
            np.save(directory/f'Y_{part}.npy',np.arange(n,dtype=np.float32))
            np.save(directory/f'X_num_{part}.npy',np.ones((n,1),dtype=np.float32))
        receipt = {'archive_sha256':'fixture archive checksum'}
        (logs/'public_data_receipt.json').write_text(json.dumps(receipt))
        with patch.object(verified,'ROOT',root):
            try:prepare_a.check_dataset(directory)
            except ValueError as error:assert 'Metadata size differs' in str(error)
            else:raise AssertionError('Unverified discrepancy accepted')
            files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.iterdir()}
            audit={'status':'archive_verified','archive_sha256':receipt['archive_sha256'],
                   'datasets':{'data/'+directory.name:{'exceptions':{'test':{'metadata_size':885,'array_size':884}},'files':files}}}
            verified.audit_path().write_text(json.dumps(audit))
            assert prepare_a.check_dataset(directory)['sizes']['test']==884
            path=directory/'Y_test.npy';original=path.read_bytes()
            np.save(path,np.arange(884,dtype=np.float32)+1)
            assert not verified.allows_metadata_mismatch(directory,'test',884,885)
            try:prepare_a.check_dataset(directory)
            except ValueError as error:assert 'Metadata size differs' in str(error)
            else:raise AssertionError('Altered array accepted')
            path.write_bytes(original)
            info['test_size']=886;(directory/'info.json').write_text(json.dumps(info))
            assert not verified.allows_metadata_mismatch(directory,'test',884,886)
            info['test_size']=885;(directory/'info.json').write_text(json.dumps(info))
            np.save(directory/'X_num_val.npy',np.ones((3,1),dtype=np.float32))
            try:prepare_a.check_dataset(directory)
            except ValueError as error:assert 'Invalid shape' in str(error)
            else:raise AssertionError('Shape checks bypassed')
            assert not verified.allows_metadata_mismatch(directory,'train',8,9)
        print('PASS: unverified/altered metadata rejected, verified original arrays accepted, altered arrays and invalid shapes rejected, train discrepancy rejected')


if __name__ == '__main__':
    main()
