import unittest

import numpy as np

from evaluation.cost_composition import (
    bootstrap_median_ratio_ci,
    linear_extrapolate,
)


class CostCompositionTest(unittest.TestCase):
    def test_linear_extrapolation_uses_2m_and_4m(self):
        self.assertAlmostEqual(linear_extrapolate(10.0, 20.0), 70.0)
        self.assertAlmostEqual(linear_extrapolate(5.0, 5.0), 5.0)

    def test_bootstrap_ratio_of_constant_arrays(self):
        system = np.full(10, 2.0)
        fusion = np.full(10, 1.0)
        low, high = bootstrap_median_ratio_ci(
            [(system, fusion)],
            n_boot=50,
            seed=1,
            chunk=10,
        )
        self.assertAlmostEqual(low, 2.0)
        self.assertAlmostEqual(high, 2.0)

    def test_bootstrap_uses_median_across_repetitions(self):
        system_a = np.full(8, 4.0)
        fusion_a = np.full(8, 2.0)
        system_b = np.full(8, 6.0)
        fusion_b = np.full(8, 2.0)
        low, high = bootstrap_median_ratio_ci(
            [(system_a, fusion_a), (system_b, fusion_b)],
            n_boot=50,
            seed=2,
            chunk=10,
        )
        # Las razones por repetición son 2 y 3; su mediana es 2.5.
        self.assertAlmostEqual(low, 2.5)
        self.assertAlmostEqual(high, 2.5)


if __name__ == "__main__":
    unittest.main()
