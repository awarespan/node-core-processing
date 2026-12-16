import hashlib
import io
from pathlib import Path
from unittest.mock import patch
import tempfile
import unittest
from ml_pipeline.training import acquire_airtlab as a


def item(label, view, n, data=b'clip'):
    return {'type':'blob', 'path':f'{a.PREFIX}/{label}/{view}/{n}.mp4',
            'size':len(data), 'sha':hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()}


class AcquisitionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_select_retains_paired_views(self):
        tree=[item(l, v, n) for l in ('violent','non-violent') for v in ('cam1','cam2') for n in range(5)]
        picked=a.select(tree,3)
        assert len(picked)==12 and picked==a.select(list(reversed(tree)),3)
        assert len({(Path(x['path']).parts[1], Path(x['path']).stem) for x in picked})==6
        with self.assertRaises(ValueError):
            a.select(tree[:-1],3)


    def test_hash_validation_and_resume(self):
        tmp_path = self.root
        entry=item('violent','cam1',1)
        with patch.object(a,'request',return_value=io.BytesIO(b'clip')) as fetch:
            with patch.object(a,'RESERVE',0):
                a.acquire(tmp_path,[entry]); a.acquire(tmp_path,[entry])
            assert fetch.call_count==1
        target=tmp_path/'raw'/'airtlab'/entry['path']
        assert a.verify(target,entry)
        target.write_bytes(b'junk')
        with self.assertRaises(ValueError):
            a.acquire(tmp_path,[entry])
        assert target.read_bytes()==b'junk'


    def test_incomplete_download_not_promoted(self):
        tmp_path = self.root
        entry=item('violent','cam1',1)
        with patch.object(a,'request',return_value=io.BytesIO(b'x')), patch.object(a,'RESERVE',0):
            with self.assertRaises(ValueError):
                a.acquire(tmp_path,[entry])
        assert not (tmp_path/'raw'/'airtlab'/entry['path']).exists()


    def test_storage_requires_matching_uuid(self):
        tmp_path = self.root
        with patch.object(a.subprocess,'check_output',return_value='actual\n'):
            with self.assertRaises(ValueError):
                a.storage(tmp_path/'data','wrong',0)

    def test_encoder_download_checks_full_sha256(self):
        data = b'pretrained-encoder-test'
        sha = hashlib.sha256(data).hexdigest()
        with patch.object(a, 'ENCODER_SIZE', len(data)), patch.object(
                a, 'ENCODER_SHA256', sha), patch.object(a, 'RESERVE', 0), patch.object(
                a, 'request', return_value=io.BytesIO(data)) as fetch:
            a.acquire_encoder(self.root)
            a.acquire_encoder(self.root)
            self.assertEqual(fetch.call_count, 1)
            weight = self.root / 'weights' / a.ENCODER_NAME
            self.assertTrue(a.verify_encoder(weight))
            weight.write_bytes(b'x' * len(data))
            with self.assertRaises(ValueError):
                a.acquire_encoder(self.root)
