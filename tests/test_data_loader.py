import unittest
import numpy as np

from src.data_loader import one_hot_encode 


class TestDataLoader(unittest.TestCase):

    def test_one_hot_encode(self):
        destination_ids = np.array([2, 0, 4])

        result = one_hot_encode(destination_ids, 5)

        expected = np.array([
            [0, 0, 1, 0, 0],
            [1, 0, 0, 0, 0],
            [0, 0, 0, 0, 1]
        ], dtype=np.float32)

        np.testing.assert_array_equal(result, expected)


if __name__ == "__main__":
    unittest.main()