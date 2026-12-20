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