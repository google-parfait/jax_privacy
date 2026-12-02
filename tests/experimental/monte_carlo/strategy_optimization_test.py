# Copyright 2026 DeepMind Technologies Limited.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for Monte Carlo Toeplitz strategy optimization."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax_privacy import batch_selection
from jax_privacy.experimental.monte_carlo import strategy_optimization
from jax_privacy.matrix_factorization import toeplitz
import numpy as np
import scipy.optimize

jax.config.update('jax_enable_x64', True)
jax.config.update('jax_num_cpu_devices', 2)

_MIN_SEP_STRATEGIES = [
    batch_selection.MinSepRandomAllocation(2, 16, 1),
    batch_selection.MinSepRandomAllocation(2, 16, 4),
    batch_selection.MinSepRandomAllocation(2, 16, 4, random_rotation=True),
    batch_selection.MinSepRandomAllocation(2, 16, 4, sampling_prob=0.5),
]

_CYCLIC_STRATEGIES = [
    batch_selection.RandomAllocationSampling(2, 16, 1),
    batch_selection.RandomAllocationSampling(2, 16, 4),
    batch_selection.RandomAllocationSampling(2, 16, 4, sampling_prob=0.5),
]

_STRATEGIES = _MIN_SEP_STRATEGIES + _CYCLIC_STRATEGIES


class StrategyOptimizationTest(parameterized.TestCase):

  @parameterized.parameters(*_STRATEGIES)
  def test_optimize_shifted_harmonic_output_properties(self, strategy):
    c_col, rmse = strategy_optimization.optimize_shifted_harmonic(
        strategy, epsilon=2.0, delta=1e-2, num_samples=256, rng=0
    )
    b = getattr(strategy, 'min_sep', getattr(strategy, 'cycle_length', None))
    self.assertEqual(c_col.shape, (b,))
    self.assertTrue(np.all(np.asarray(c_col) > 0.0))
    np.testing.assert_allclose(np.linalg.norm(c_col), 1.0, atol=1e-6)
    self.assertGreater(rmse, 0.0)
    if b >= 3:
      # Any shifted harmonic c_i = alpha * (1/(i+1) + r) has constant ratio
      # (c_i - c_{b-1}) / (1/(i+1) - 1/b) == alpha across i < b - 1.
      idx = np.arange(b - 1, dtype=np.float64)
      scales = (np.asarray(c_col[:-1]) - float(c_col[-1])) / (
          1.0 / (idx + 1.0) - 1.0 / b
      )
      np.testing.assert_allclose(scales, scales[0], rtol=1e-6, atol=1e-6)

  def test_deterministic_with_seed_and_rng(self):
    kwargs = dict(epsilon=2.0, delta=1e-2, num_samples=256)
    c1, r1 = strategy_optimization.optimize_shifted_harmonic(
        _MIN_SEP_STRATEGIES[2], rng=42, **kwargs
    )
    c2, r2 = strategy_optimization.optimize_shifted_harmonic(
        _MIN_SEP_STRATEGIES[2], rng=np.random.default_rng(42), **kwargs
    )
    np.testing.assert_array_equal(c1, c2)
    self.assertEqual(r1, r2)

  def test_large_epsilon_matches_unamplified_optimum(self):
    # At large epsilon, sigma is small enough that adjacent modes barely overlap
    # and sigma(r) is nearly constant, matching unamplified Toeplitz RMSE.
    strategy = batch_selection.MinSepRandomAllocation(1, 16, 4)
    c_col, _ = strategy_optimization.optimize_shifted_harmonic(
        strategy, epsilon=15.0, delta=1e-2, num_samples=4_096, rng=0
    )

    def unamplified_rmse(shift):
      coefs = 1.0 / (np.arange(4) + 1.0) + shift
      coefs = coefs / np.linalg.norm(coefs)
      errors = toeplitz.per_query_error(strategy_coef=coefs, n=16)
      return float(np.sqrt(np.mean(errors)))

    opt = scipy.optimize.minimize_scalar(
        unamplified_rmse, bounds=(-0.25 + 1e-4, 1.0), method='bounded'
    )
    expected = 1.0 / (np.arange(4) + 1.0) + float(opt.x)
    expected = expected / np.linalg.norm(expected)
    np.testing.assert_allclose(c_col, expected, atol=0.05)

  def test_strong_amplification_shifts_toward_identity(self):
    # Smaller epsilon amplifies privacy more strongly, penalizing off-diagonal
    # correlation and pushing the optimal strategy closer to C = I.
    strategy = batch_selection.MinSepRandomAllocation(1, 16, 4)
    c_weak, _ = strategy_optimization.optimize_shifted_harmonic(
        strategy, epsilon=15.0, delta=1e-2, num_samples=4_096, rng=0
    )
    c_strong, _ = strategy_optimization.optimize_shifted_harmonic(
        strategy, epsilon=0.5, delta=1e-2, num_samples=4_096, rng=0
    )
    self.assertGreater(float(c_strong[0]), float(c_weak[0]) + 0.05)

  @parameterized.parameters(
      dict(strategy=batch_selection.CyclicPoissonSampling(0.1, 16, 4)),
      dict(strategy=batch_selection.RandomAllocationSampling(2, 16, 3)),
      dict(strategy=batch_selection.RandomAllocationSampling(0, 16, 4)),
      dict(
          strategy=batch_selection.RandomAllocationSampling(
              2, 16, 4, partition_type=batch_selection.PartitionType.EQUAL_SPLIT
          )
      ),
      dict(
          strategy=batch_selection.MinSepRandomAllocation(
              2, 16, 4, sampling_prob=0.0
          )
      ),
      dict(epsilon=-1.0),
      dict(delta=0.0),
      dict(delta=1.0),
      dict(num_samples=0),
      dict(max_memory_gb=0.0),
  )
  def test_invalid_inputs_raise(self, **kwargs):
    defaults = dict(
        strategy=_MIN_SEP_STRATEGIES[1],
        epsilon=1.0,
        delta=0.1,
        num_samples=64,
        rng=0,
    )
    with self.assertRaises(ValueError):
      strategy_optimization.optimize_shifted_harmonic(**(defaults | kwargs))


if __name__ == '__main__':
  absltest.main()
