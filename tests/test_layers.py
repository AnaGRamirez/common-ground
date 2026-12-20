
"""Test neural network layers using numerical gradient checking."""

import unittest
import numpy as np

from src.layers import Linear


def numerical_gradient(parameter, loss_fn, epsilon=1e-5):
    """Approximate gradients using central finite differences."""
    gradients = np.zeros_like(parameter)

    for index in np.ndindex(parameter.shape):
        original_value = parameter[index]

        parameter[index] = original_value + epsilon
        loss_plus = loss_fn()

        parameter[index] = original_value - epsilon
        loss_minus = loss_fn()

        gradients[index] = (
            loss_plus - loss_minus
        ) / (2 * epsilon)

        parameter[index] = original_value

    return gradients


class TestLinear(unittest.TestCase):

    def setUp(self):
        self.layer = Linear(3, 2)

        self.layer.W = np.array([
            [0.2, 0.5],
            [-0.3, 0.4],
            [0.8, -0.6]
        ], dtype=np.float64)

        self.layer.b = np.array(
            [0.1, 0.2], dtype=np.float64
        )

        self.X = np.array([
            [1, 0, 1],
            [0, 1, 1]
        ], dtype=np.float64)

    def test_backward(self):
        Z = self.layer.forward(self.X)

        grad_output = np.ones_like(Z)
        grad_input = self.layer.backward(grad_output)

        def loss_fn():
            return self.layer.forward(self.X).sum()

        numerical_dW = numerical_gradient(
            self.layer.W, loss_fn
        )

        numerical_db = numerical_gradient(
            self.layer.b, loss_fn
        )

        numerical_dX = numerical_gradient(
            self.X, loss_fn
        )

        np.testing.assert_allclose(
            self.layer.dW, numerical_dW, atol=1e-7
        )

        np.testing.assert_allclose(
            self.layer.db, numerical_db, atol=1e-7
        )

        np.testing.assert_allclose(
            grad_input, numerical_dX, atol=1e-7
        )


if __name__ == "__main__":
    unittest.main()
