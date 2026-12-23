"""Small, deterministic regression tests; no dataset or trained weights needed."""
import unittest

import numpy as np

from model import CNNModel
from train import get_batches, cross_entropy_loss, delta_cross_entropy


class CNNTests(unittest.TestCase):
    def test_validation_batches_preserve_label_order(self):
        X = np.arange(12).reshape(6, 2)
        y = np.arange(6)
        batches = list(get_batches(X, y, batch_size=4, shuffle=False))
        np.testing.assert_array_equal(np.concatenate([x for x, _ in batches]), X)
        np.testing.assert_array_equal(np.concatenate([labels for _, labels in batches]), y)

    def test_training_batches_keep_features_and_labels_aligned(self):
        X = np.arange(6).reshape(6, 1)
        y = np.arange(6)
        batches = list(get_batches(X, y, batch_size=4))
        for x, labels in batches:
            np.testing.assert_array_equal(x[:, 0], labels)

    def test_forward_and_backward_shapes_are_finite(self):
        rng = np.random.default_rng(42)
        X = rng.random((2, 1, 28, 28))
        y = np.array([1, 7])
        model = CNNModel()
        _, probs = model.forward(X)
        self.assertEqual(probs.shape, (2, 10))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0)
        self.assertTrue(np.isfinite(cross_entropy_loss(probs, y)))
        before = model.dense.W.copy()
        model.backward(delta_cross_entropy(probs, y), 0.01)
        self.assertTrue(np.isfinite(model.dense.W).all())
        self.assertFalse(np.array_equal(before, model.dense.W))


if __name__ == "__main__":
    unittest.main()
