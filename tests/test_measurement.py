import unittest

from evaluation.measurement import (
    nearest_rank_percentile,
    summarize_batch_means,
    summarize_latencies,
    validate_complete_batches,
)


class MeasurementHelpersTest(unittest.TestCase):
    def test_nearest_rank_percentile(self) -> None:
        self.assertEqual(nearest_rank_percentile(range(1, 101), 0.95), 95)
        self.assertEqual(nearest_rank_percentile(range(1, 17), 0.95), 16)
        self.assertEqual(nearest_rank_percentile([3, 1, 2], 0.5), 2)

    def test_summarize_latencies(self) -> None:
        summary = summarize_latencies([1, 2, 3, 100])
        self.assertEqual(summary["n"], 4)
        self.assertAlmostEqual(summary["p50_ms"], 2.5)
        self.assertEqual(summary["p95_ms"], 100)
        self.assertAlmostEqual(summary["mean_ms"], 26.5)

    def test_batch_means_are_weighted_for_the_global_mean(self) -> None:
        summary = summarize_batch_means([60.0, 50.0], [32, 20])
        self.assertEqual(summary["n_batches"], 2)
        self.assertEqual(summary["n_queries"], 52)
        self.assertAlmostEqual(summary["mean_ms_per_query"], 110.0 / 52.0)
        self.assertAlmostEqual(summary["batch_mean_p50_ms"], 2.1875)
        self.assertEqual(summary["batch_mean_p95_ms"], 2.5)

    def test_complete_batches(self) -> None:
        validate_complete_batches([32] * 100, 3200, 32)
        with self.assertRaises(ValueError):
            validate_complete_batches([32] * 99 + [31], 3199, 32)


if __name__ == "__main__":
    unittest.main()
