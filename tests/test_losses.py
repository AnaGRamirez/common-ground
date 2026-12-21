
"""Test neural network loss functions."""

import unittest
import numpy as np

from src.losses import SoftmaxCrossEntropy
from test_layers import numerical_gradient


class TestSoftmaxCrossEntropy(unittest.TestCase):

    def setUp(self):
        self.loss_fn = SoftmaxCrossEntropy()

        self.logits = np.array([
            [1, 2, 3],
            [4, 1, -2]
        ], dtype=np.float64)

        self.labels = np.array([2, 0])

    def test_forward(self):
        loss = self.loss_fn.forward(
            self.logits, self.labels
        )

        expected = -np.mean(np.log([
            0.66524096,
            0.95033021
        ]))

        np.testing.assert_allclose(
            loss, expected, atol=1e-7
        )

    def test_backward(self):
        self.loss_fn.forward(self.logits, self.labels)

        analytical_gradient = self.loss_fn.backward()

        def loss_fn():
            return self.loss_fn.forward(
                self.logits, self.labels
            )

        numerical = numerical_gradient(
            self.logits, loss_fn
        )

        np.testing.assert_allclose(
            analytical_gradient,
            numerical,
            atol=1e-7
        )

    def test_numerical_stability(self):
        logits = np.array([
            [1000, 1001, 1002],
            [1000, 0, -1000]
        ], dtype=np.float64)

        labels = np.array([2, 2])

        loss = self.loss_fn.forward(logits, labels)
        gradients = self.loss_fn.backward()

        self.assertTrue(np.isfinite(loss))
        self.assertTrue(np.all(np.isfinite(gradients)))

        expected = (0.40760596 + 2000) / 2

        np.testing.assert_allclose(
            loss, expected, atol=1e-7
        )


if __name__ == "__main__":
    unittest.main()
