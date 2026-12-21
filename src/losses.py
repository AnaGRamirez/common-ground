"""Implement neural network loss functions from scratch."""

import numpy as np


def cross_entropy(probabilities, labels):
    """Calculate mean categorical cross-entropy loss."""
    batch_size = len(labels)

    correct_probabilities = probabilities[
        np.arange(batch_size), labels
    ]

    correct_probabilities = np.clip(
        correct_probabilities, 1e-12, 1.0
    )

    losses = -np.log(correct_probabilities)

    return np.mean(losses)

class SoftmaxCrossEntropy:
    """Combine Softmax and cross-entropy loss."""

    def __init__(self):
        self.probabilities = None
        self.labels = None

    def forward(self, logits, labels):
        """Compute numerically stable mean cross-entropy loss."""
        self.labels = labels

        shifted = logits - np.max(
            logits, axis=1, keepdims=True
        )

        exp_values = np.exp(shifted)

        sum_exp = np.sum(
            exp_values, axis=1, keepdims=True
        )

        self.probabilities = exp_values / sum_exp

        log_probs = shifted - np.log(sum_exp)

        batch_size = len(labels)

        losses = -log_probs[
            np.arange(batch_size), labels
        ]

        return np.mean(losses)

    def backward(self):
        """Compute the gradient with respect to logits."""
        batch_size = len(self.labels)

        grad = self.probabilities.copy()

        grad[np.arange(batch_size), self.labels] -= 1

        return grad / batch_size

    
if __name__ == "__main__":
    loss_fn = SoftmaxCrossEntropy()

    logits = np.array([
        [1, 2, 3],
        [4, 1, -2]
    ], dtype=np.float32)

    labels = np.array([2, 0])

    loss = loss_fn.forward(logits, labels)

    gradients = loss_fn.backward()

    print("Probabilities:")
    print(loss_fn.probabilities)

    print("\nLoss:", loss)

    print("\nGradients:")
    print(gradients)

    print("\nGradient shape:", gradients.shape)