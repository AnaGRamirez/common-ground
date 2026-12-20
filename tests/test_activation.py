
"""Test neural network activation functions."""

import unittest
import numpy as np

from src.activations import ReLU
from src.activations import ReLU, Softmax

class TestReLU(unittest.TestCase):

    def setUp(self):
        self.relu = ReLU()

        self.X = np.array(
            [-2, 3, -1, 4, 0],
            dtype=np.float32
        )

    def test_forward(self):
        result = self.relu.forward(self.X)

        expected = np.array(
            [0, 3, 0, 4, 0],
            dtype=np.float32
        )

        np.testing.assert_array_equal(result, expected)

    def test_backward(self):
        self.relu.forward(self.X)

        grad_output = np.array(
            [1, 2, 3, 4, 5],
            dtype=np.float32
        )

        result = self.relu.backward(grad_output)

        expected = np.array(
            [0, 2, 0, 4, 0],
            dtype=np.float32
        )

        np.testing.assert_array_equal(result, expected)

class TestSoftmax(unittest.TestCase):

    def setUp(self):
        self.softmax = Softmax()

    def test_forward(self):
        X = np.array([
            [-1, 0.5, 2]
        ], dtype=np.float32)

        result = self.softmax.forward(X)

        expected = np.array([
            [0.03911257, 0.17529039, 0.78559703]
        ], dtype=np.float32)

        np.testing.assert_allclose(
            result, expected, atol=1e-6
        )

    def test_probabilities_sum_to_one(self):
        X = np.array([
            [1, 2, 3],
            [4, 1, -2]
        ], dtype=np.float32)

        result = self.softmax.forward(X)

        np.testing.assert_allclose(
            result.sum(axis=1),
            np.ones(2),
            atol=1e-6
        )

    def test_numerical_stability(self):
        X = np.array([
            [1000, 1001, 1002]
        ], dtype=np.float32)

        result = self.softmax.forward(X)

        self.assertTrue(np.all(np.isfinite(result)))

        np.testing.assert_allclose(
            result,
            [[0.09003057, 0.24472847, 0.66524096]],
            atol=1e-6
        )

    def test_equal_logits(self):
        X = np.array([
            [0, 0, 0]
        ], dtype=np.float32)

        result = self.softmax.forward(X)

        np.testing.assert_allclose(
            result,
            [[1/3, 1/3, 1/3]],
            atol=1e-6
        )

if __name__ == "__main__":
    unittest.main()

