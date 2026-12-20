"""Synthetic metadata fixtures only; no external media required."""
import tempfile
import unittest
from pathlib import Path

from ml_pipeline.training.prepare_temporal_data import audit, index_airtlab


class TemporalDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for label in ('violent', 'non-violent'):
            for camera in ('cam1', 'cam2'):
                folder = self.root / label / camera
                folder.mkdir(parents=True)
                for i in range(10):
                    (folder / f'{i}.mp4').write_bytes(f'{label}-{camera}-{i}'.encode())

    def test_index_and_audit(self):
        rows = index_airtlab(self.root)
        self.assertEqual(rows, index_airtlab(self.root))
        report = audit(self.root, rows, 'human')
        self.assertEqual(report['clip_count'], 40)
        self.assertEqual(report['source_groups'], 20)
        self.assertFalse(report['training_authorized'])

    def test_rejects_paired_view_split_leakage(self):
        rows = index_airtlab(self.root)
        rows[0]['split'] = 'test' if rows[1]['split'] != 'test' else 'train'
        with self.assertRaisesRegex(ValueError, 'leakage'):
            audit(self.root, rows, 'human')

    def test_rejects_modified_media(self):
        rows = index_airtlab(self.root)
        (self.root / rows[0]['path']).write_bytes(b'modified')
        with self.assertRaisesRegex(ValueError, 'Checksum mismatch'):
            audit(self.root, rows, 'human')

    def test_rejects_unreviewed_rights(self):
        rows = index_airtlab(self.root)
        rows[0]['rights'] = 'unknown'
        with self.assertRaisesRegex(ValueError, 'permission'):
            audit(self.root, rows, 'human')

    def test_rejects_missing_view(self):
        (self.root / 'violent' / 'cam1' / '0.mp4').unlink()
        with self.assertRaisesRegex(ValueError, 'both camera views'):
            index_airtlab(self.root)


if __name__ == '__main__':
    unittest.main()
