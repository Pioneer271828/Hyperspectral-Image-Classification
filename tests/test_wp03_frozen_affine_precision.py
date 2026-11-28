"""Check the bounded FP64 accumulator and refusal to cross feature bases."""

from copy import deepcopy
import unittest

import torch
import torch.nn.functional as F

from scripts.verify_wp03_frozen_affine_precision import FoldedHead, class_panel, error


def fixture(classes):
    torch.manual_seed(512)
    bind = {"role": "generated", "state": "frozen", "features": "released", "width": 64,
            "feature_axis": "native_0.8_fused_64", "classes": list(range(1, classes+1))}
    return torch.randn(5*classes,64), dict(weight=torch.randn(classes,64), bias=torch.randn(classes)), bind


class AffinePrecisionTests(unittest.TestCase):
    def test_output_has_original_dtype_and_expected_accumulation(self):
        for count in (9,22):
            x, state, bind = fixture(count)
            reader = FoldedHead(state, bind, bind)
            expected = F.linear(x.double(), state["weight"].double(), state["bias"].double())
            actual = reader(x)
            self.assertEqual(actual.dtype, torch.float32)
            self.assertTrue(torch.equal(actual, expected.float()))
            self.assertEqual(error(actual, expected)["outliers"], 0)
            labels = torch.arange(count).repeat_interleave(5)
            rows = class_panel(labels, actual, expected, count)
            self.assertTrue(all(row["n"]==5 and row["corrected"]==row["harmed"]==0 for row in rows))

    def test_same_width_foreign_basis_and_permuted_classes_rejected(self):
        x,state,bind = fixture(9)
        for change in ({"features": "other"}, {"state": "other"}, {"classes": list(range(9,0,-1))}):
            invalid = {**bind, **change}
            with self.assertRaisesRegex(ValueError, "basis differ"):
                FoldedHead(state, invalid, bind)
        with self.assertRaisesRegex(ValueError, "class dictionary"):
            FoldedHead(state, invalid, invalid)
        reader = FoldedHead(state,bind,bind)
        for wrong in (x[:, :-1], x.double(), x.fill_(float("nan"))):
            with self.assertRaisesRegex(ValueError, "FP32 features"):
                reader(wrong)

    def test_no_silent_coefficient_cast_or_missing_class(self):
        x, state, bind = fixture(22)
        wrong = deepcopy(state)
        wrong["bias"] = wrong["bias"].double()
        with self.assertRaisesRegex(ValueError, "Invalid affine"):
            FoldedHead(wrong, bind, bind)
        logits = FoldedHead(state, bind, bind)(x)
        with self.assertRaisesRegex(ValueError, "denominator"):
            class_panel(torch.zeros(x.shape[0], dtype=torch.int64), logits, logits, 22)


if __name__ == "__main__":
    unittest.main()
