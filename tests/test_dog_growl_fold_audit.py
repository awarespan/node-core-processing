import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

MODULE = Path(__file__).resolve().parents[1] / "ml_pipeline" / "training" / "audit_dog_growl_folds.py"
SPEC = importlib.util.spec_from_file_location("audit_dog_growl_folds", MODULE)
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def report(train, val, test, cm, archive_md5=AUDIT.DOG_PLAY_PANT_ARCHIVE_MD5):
    n = sum(sum(row) for row in cm)
    return {
        "archive_md5": archive_md5,
        "split_dog_ids": {"train": train, "val": val, "test": test},
        "test_by_dog": {test[0]: {"n": n}},
        "test_once": {"n": n, "confusion_matrix": cm},
        "best_epoch": 3,
    }


class DogGrowlFoldAuditTests(unittest.TestCase):
    def write_report(self, folder, name, data):
        path = Path(folder) / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def test_three_distinct_dog_heldout_folds_aggregate(self):
        with tempfile.TemporaryDirectory() as tmp:
            reports = [
                self.write_report(tmp, "a.json", report(["b","c"],["v"],["a"],[[16,7],[4,19]])),
                self.write_report(tmp, "b.json", report(["a","c"],["v"],["b"],[[18,21],[3,36]])),
                self.write_report(tmp, "c.json", report(["a","b"],["v"],["c"],[[22,83],[3,102]])),
            ]
            result = AUDIT.audit_reports(reports)
            self.assertEqual(result["unique_heldout_test_dogs"], 3)
            self.assertEqual(result["out_of_fold_aggregate"]["confusion_matrix"], [[56,111],[10,157]])
            self.assertAlmostEqual(result["out_of_fold_aggregate"]["specificity"], 56/167)
            self.assertAlmostEqual(result["out_of_fold_aggregate"]["growl_recall"], 157/167)

    def test_train_validation_test_overlap_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self.write_report(tmp,"a.json",report(["a","b"],["b"],["c"],[[1,0],[0,1]]))
            with self.assertRaisesRegex(ValueError,"overlap"):
                AUDIT.audit_reports([p,p])

    def test_reused_test_dog_across_runs_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = self.write_report(tmp,"a.json",report(["b","c"],["v"],["a"],[[1,0],[0,1]]))
            b = self.write_report(tmp,"b.json",report(["b","c"],["v"],["a"],[[1,0],[0,1]]))
            with self.assertRaisesRegex(ValueError,"same dog"):
                AUDIT.audit_reports([a,b])

    def test_archive_hash_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self.write_report(tmp,"a.json",report(["b","c"],["v"],["a"],[[1,0],[0,1]],"0"*32))
            with self.assertRaisesRegex(ValueError,"archive MD5"):
                AUDIT.audit_reports([p,p])

    def test_confusion_matrix_n_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            data=report(["b","c"],["v"],["a"],[[1,0],[0,1]])
            data["test_once"]["n"]=3
            p=self.write_report(tmp,"a.json",data)
            with self.assertRaisesRegex(ValueError,"does not sum"):
                AUDIT.audit_reports([p,p])

if __name__ == "__main__":
    unittest.main()
