import unittest

from ml_pipeline.training.temporal_finetune import binary_metrics, score


class RefineMetricsTests(unittest.TestCase):
    def test_confusion_matrix_and_specificity(self):
        import torch
        targets=torch.tensor([0,0,1,1])
        logits=torch.tensor([[2.,0.],[0.,2.],[0.,2.],[0.,2.]])
        r=binary_metrics(logits,targets)
        self.assertEqual(r['confusion_matrix'],[[1,1],[0,2]])
        self.assertEqual(r['ordinary_specificity'],0.5)
        self.assertEqual(r['action_recall'],1.0)
        self.assertEqual(r['balanced_accuracy'],0.75)

    def test_selection_prefers_specificity_on_equal_balanced_accuracy(self):
        a={'clip':{'balanced_accuracy':0.75,'ordinary_specificity':0.5,'loss':0.4}}
        b={'clip':{'balanced_accuracy':0.75,'ordinary_specificity':1.0,'loss':0.5}}
        self.assertGreater(score(b),score(a))

    def test_both_classes_required(self):
        import torch
        with self.assertRaises(ValueError):
            binary_metrics(torch.tensor([[1.,0.],[1.,0.]]),torch.tensor([0,0]))
