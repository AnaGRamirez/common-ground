"""Implement neural network activation functions from scratch."""

import numpy as np


class ReLU:
    """Rectified Linear Unit activation function."""

    def __init__(self):
        self.X = None

    def forward(self, X):
        """Apply the ReLU activation function."""
        self.X = X
        return np.maximum(0, X)

    def backward(self, grad_output):
        """Propagate gradients through ReLU."""
        return grad_output * (self.X > 0)


class Softmax:
    """Convert logits into a probability distribution."""

    def __init__(self):
        self.output = None

    def forward(self, X):
        """Compute numerically stable Softmax probabilities."""
        shifted = X - np.max(X, axis=1, keepdims=True)

        exp_values = np.exp(shifted)

        self.output = exp_values / np.sum(
            exp_values,
            axis=1,
            keepdims=True
        )

        return self.output