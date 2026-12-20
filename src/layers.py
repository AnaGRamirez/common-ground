
"""Implement neural network layers from scratch."""

import numpy as np


class Linear:
    """A fully connected neural network layer."""

    def __init__(self, input_size, output_size, initialization="he"):
        self.input_size = input_size
        self.output_size = output_size

        if initialization == "he":
            std = np.sqrt(2 / input_size)

        elif initialization == "xavier":
            std = np.sqrt(2 / (input_size + output_size))

        else:
            raise ValueError("Unsupported initialization method.")

        self.W = np.random.normal(
            loc=0,
            scale=std,
            size=(input_size, output_size)
        ).astype(np.float32)

        self.b = np.zeros(output_size, dtype=np.float32)

        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

        self.X = None

    def forward(self, X):
        """Compute the linear transformation of the input."""
        self.X = X

        return X @ self.W + self.b

    def backward(self, grad_output):
        """Compute parameter and input gradients."""
        self.dW = self.X.T @ grad_output
        self.db = np.sum(grad_output, axis=0)

        grad_input = grad_output @ self.W.T

        return grad_input


if __name__ == "__main__":
    layer = Linear(3, 2)

    layer.W = np.array([
        [0.2, 0.5],
        [-0.3, 0.4],
        [0.8, -0.6]
    ], dtype=np.float32)

    layer.b = np.array([0.1, 0.2], dtype=np.float32)

    X = np.array([
        [1, 0, 1],
        [0, 1, 1]
    ], dtype=np.float32)

    Z = layer.forward(X)

    print("Forward propagation:")
    print("Input shape:", X.shape)
    print("Weight shape:", layer.W.shape)
    print("Bias shape:", layer.b.shape)
    print("Output shape:", Z.shape)
    print("Output:")
    print(Z)

    grad_output = np.array([
        [1, 2],
        [3, 4]
    ], dtype=np.float32)

    grad_input = layer.backward(grad_output)

    print("\nBackward propagation:")

    print("Weight gradient shape:", layer.dW.shape)
    print("Weight gradients:")
    print(layer.dW)

    print("\nBias gradient shape:", layer.db.shape)
    print("Bias gradients:")
    print(layer.db)

    print("\nInput gradient shape:", grad_input.shape)
    print("Input gradients:")
    print(grad_input)
