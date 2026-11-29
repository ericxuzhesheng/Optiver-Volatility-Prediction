import unittest
from argparse import Namespace

import numpy as np
import pandas as pd
import torch

from compare_models import bootstrap_scores
from train import market_features, train_neural


class MarketContextTests(unittest.TestCase):
    def test_medians_use_only_the_same_minute_and_window(self):
        # Window 8 has a single stock; window 2 is interleaved and has two stocks.
        times = np.array([2, 8, 2])
        names = ["relative_spread", "unrelated", "wap_rv"]
        x = np.arange(18, dtype=np.float32).reshape(3, 2, 3)
        augmented = market_features(x, names, times)
        np.testing.assert_array_equal(augmented[:, :, :3], x)
        expected = np.stack([(x[0] + x[2]) / 2, x[1], (x[0] + x[2]) / 2])
        np.testing.assert_array_equal(augmented[:, :, 3:], expected[:, :, [2, 0]])
        changed = x.copy()
        changed[1] *= 100
        changed[2, 1] *= 10
        actual = market_features(changed, names, times)
        np.testing.assert_array_equal(actual[[0, 2], 0, 3:], augmented[[0, 2], 0, 3:])

    def test_paired_bootstrap_keeps_a_fixed_gain_with_unequal_window_sizes(self):
        meta = pd.DataFrame({"fold": [1, 2, 1, 2], "rows": [1, 3, 2, 5]})
        losses = np.array([0.1, 0.6, 0.9, 0.3]) * meta.rows
        scores = np.stack([losses, 0.95**2 * losses], axis=1)
        draws = bootstrap_scores([scores, scores * 1.2], meta, draws=57)
        self.assertEqual(draws.shape, (57, 2))
        np.testing.assert_allclose(1 - draws[:, 1] / draws[:, 0], 0.05)

    def test_single_checkpoint_average_matches_model_with_an_unseen_stock(self):
        rng = np.random.default_rng(42)
        features = rng.normal(size=(9, 10, 8)).astype("float32")
        targets = rng.uniform(0.001, 0.01, size=7).astype("float32")
        args = Namespace(training_seed=42, batch_size=4, epochs=1)
        inputs = ("stock_gru", features[:7], targets, features[7:], args, torch.device("cpu"))
        ids = (np.array([3, 3, 4, 4, 4, 3, 3]), np.array([4, 19]))
        plain = train_neural(*inputs, stock_ids=ids)
        averaged = train_neural(*inputs, stock_ids=ids, average_weights=True)
        self.assertTrue(np.isfinite(averaged).all())
        np.testing.assert_array_equal(plain, averaged)


if __name__ == "__main__":
    unittest.main()
