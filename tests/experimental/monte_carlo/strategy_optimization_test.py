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

import dataclasses
import math

from absl.testing import absltest
from absl.testing import parameterized
import dp_accounting
import jax
from jax_privacy import batch_selection
from jax_privacy import execution_plan
from jax_privacy.experimental.monte_carlo import delta_calculation
from jax_privacy.experimental.monte_carlo import jax_privacy_loss_samples
from jax_privacy.experimental.monte_carlo import strategy_optimization
from jax_privacy.matrix_factorization import toeplitz
import numpy as np
import scipy.optimize

jax.config.update('jax_enable_x64', True)
jax.config.update('jax_num_cpu_devices', 2)

SamplingStrategy = execution_plan.SamplingStrategy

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

  @parameterized.parameters(
      SamplingStrategy.MIN_SEP_RANDOM_ALLOCATION,
      SamplingStrategy.CYCLIC_RANDOM_ALLOCATION,
  )
  def test_joint_optimization_selects_multiband_over_dpsgd(
      self, sampling_strategy
  ):
    config = strategy_optimization.optimize_bandmf_config(
        iterations=16,
        expected_participations=2,
        epsilon=4.0,
        delta=1e-2,
        sampling_strategy=sampling_strategy,
        candidate_bands=[1, 4],
        num_samples=2_048,
        rng=0,
    )
    self.assertIsNone(config.noise_multiplier)
    self.assertGreater(config.num_bands, 1)
    plan = dataclasses.replace(config, noise_multiplier=1.0).make()
    self.assertEqual(
        plan.batch_selection_strategy, config.batch_selection_strategy
    )

    dpsgd_cfg = dataclasses.replace(config, strategy=np.ones(1))
    sigma_hi = math.sqrt(2.0) * float(
        dp_accounting.get_sigma_gaussian(4.0, 1e-2)
    )
    key = jax.random.key(99)
    rmse_vals = []
    for cand in (config, dpsgd_cfg):
      c_col = np.asarray(cand.strategy, dtype=np.float32)
      c_col = c_col / np.linalg.norm(c_col)
      lo, hi = 0.0, sigma_hi
      for step in range(12):
        mid = 0.5 * (lo + hi)
        pos, neg = jax_privacy_loss_samples.privacy_loss_samples(
            cand.batch_selection_strategy,
            mid,
            c_col,
            jax.random.fold_in(key, step),
            num_samples=4_096,
            microbatch_size=128,
        )
        dp = delta_calculation.delta_from_epsilon_and_samples(4.0, pos)
        dn = delta_calculation.delta_from_epsilon_and_samples(4.0, neg)
        lo, hi = (lo, mid) if max(dp, dn) <= 1e-2 else (mid, hi)
      errs = toeplitz.per_query_error(strategy_coef=c_col, n=16)
      rmse_vals.append(hi * float(np.sqrt(np.mean(errs))))
    self.assertLess(rmse_vals[0], rmse_vals[1])

  @parameterized.named_parameters(
      dict(
          testcase_name='min_sep_power_of_two_iterations',
          iterations=16,
          expected_participations=2.5,
          sampling_strategy=SamplingStrategy.MIN_SEP_RANDOM_ALLOCATION,
      ),
      dict(
          testcase_name='cyclic_non_power_of_two_iterations',
          iterations=12,
          expected_participations=1.5,
          sampling_strategy=SamplingStrategy.CYCLIC_RANDOM_ALLOCATION,
      ),
  )
  def test_default_candidate_bands_with_fractional_participations(
      self, iterations, expected_participations, sampling_strategy
  ):
    config = strategy_optimization.optimize_bandmf_config(
        iterations,
        expected_participations,
        epsilon=2.0,
        delta=5e-2,
        sampling_strategy=sampling_strategy,
        num_samples=128,
        rng=0,
        l2_clip_norm=0.5,
    )
    self.assertEqual(config.l2_clip_norm, 0.5)
    self.assertIsNone(config.noise_multiplier)
    if sampling_strategy == SamplingStrategy.CYCLIC_RANDOM_ALLOCATION:
      self.assertEqual(iterations % config.num_bands, 0)

  @parameterized.parameters(
      dict(sampling_strategy=SamplingStrategy.CYCLIC_POISSON),
      dict(sampling_strategy=SamplingStrategy.MIN_SEP_POISSON),
      dict(
          sampling_strategy=SamplingStrategy.CYCLIC_RANDOM_ALLOCATION,
          candidate_bands=[3],
      ),
      dict(candidate_bands=[]),
      dict(expected_participations=0),
      dict(column_normalize=True),
      dict(noise_multiplier=1.0),
  )
  def test_invalid_config_inputs_raise(self, **kwargs):
    defaults = dict(
        iterations=16,
        expected_participations=2.0,
        epsilon=1.0,
        delta=0.1,
        num_samples=64,
        rng=0,
    )
    with self.assertRaises(ValueError):
      strategy_optimization.optimize_bandmf_config(**(defaults | kwargs))


if __name__ == '__main__':
  absltest.main()
