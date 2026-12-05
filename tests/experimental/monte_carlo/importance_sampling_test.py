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

import math

from absl.testing import absltest
from absl.testing import parameterized
import dp_accounting
from jax_privacy import batch_selection
from jax_privacy.experimental.monte_carlo import delta_calculation
from jax_privacy.experimental.monte_carlo import importance_sampling
from jax_privacy.experimental.monte_carlo import sample_generation
import numpy as np

_STRATEGY = batch_selection.BallsInBinsSampling(cycle_length=2, iterations=4)
_C_COL = np.array([1.0, 0.5])
_NOISE_MULTIPLIER = 1.0
# Modes are [1, 0.5, 1, 0.5] and [0, 1, 0.5, 1] (padded first mode only).
_KAPPA = 2.5


def _hockey_stick_estimands(epsilon, privacy_loss):
  return -np.expm1(np.minimum(epsilon - privacy_loss, 0.0))


class LogSupportBoundTest(parameterized.TestCase):

  def test_is_zero_for_unit_stretch(self):
    self.assertEqual(
        importance_sampling.log_support_bound(1.0, epsilon=2.0, kappa=3.0), 0.0
    )

  def test_matches_closed_form(self):
    # At alpha = 2, log B = ln(1 / 4) + kappa - epsilon.
    epsilon, kappa = 1.5, 0.7
    self.assertAlmostEqual(
        importance_sampling.log_support_bound(2.0, epsilon, kappa),
        -np.log(4.0) + kappa - epsilon,
    )

  def test_is_decreasing_in_epsilon(self):
    bounds = [
        importance_sampling.log_support_bound(1.5, epsilon, kappa=1.0)
        for epsilon in [0.0, 0.5, 1.0, 2.0]
    ]
    self.assertTrue(np.all(np.diff(bounds) < 0))

  @parameterized.named_parameters(
      ("alpha", dict(alpha=0.5, epsilon=1.0, kappa=1.0)),
      ("epsilon", dict(alpha=1.5, epsilon=-1.0, kappa=1.0)),
      ("kappa", dict(alpha=1.5, epsilon=1.0, kappa=-1.0)),
  )
  def test_rejects_invalid_arguments(self, kwargs):
    with self.assertRaises(ValueError):
      importance_sampling.log_support_bound(**kwargs)


class OptimalStretchTest(parameterized.TestCase):

  @parameterized.product(
      alpha=[1.05, 1.5, 3.0, 20.0], kappa_multiplier=[1.01, 2.0, 10.0]
  )
  def test_recovers_minimizer(self, alpha, kappa_multiplier):
    # alpha minimizes the log support bound exactly when the derivative is 0,
    # i.e. for epsilon = ln(1 - 1 / alpha) + kappa (2 alpha - 1) / 2, which is
    # non-negative iff kappa >= kappa_min. The root finder must recover alpha,
    # and independently of that formula, alpha must beat its neighbors.
    kappa_min = -2 * math.log1p(-1 / alpha) / (2 * alpha - 1)
    kappa = kappa_multiplier * kappa_min
    epsilon = math.log1p(-1 / alpha) + kappa * (2 * alpha - 1) / 2
    self.assertAlmostEqual(
        importance_sampling.optimal_stretch(epsilon, kappa), alpha, places=6
    )
    optimum = importance_sampling.log_support_bound(alpha, epsilon, kappa)
    for other in [max(1.0, alpha / 1.05), alpha * 1.05]:
      self.assertLess(
          optimum, importance_sampling.log_support_bound(other, epsilon, kappa)
      )

  def test_returns_one_for_huge_kappa(self):
    self.assertEqual(importance_sampling.optimal_stretch(1.0, 1e20), 1.0)

  @parameterized.named_parameters(
      ("negative_epsilon", -1.0, 1.0), ("zero_kappa", 1.0, 0.0)
  )
  def test_rejects_invalid_arguments(self, epsilon, kappa):
    with self.assertRaises(ValueError):
      importance_sampling.optimal_stretch(epsilon, kappa)

  def test_bound_improves_with_smaller_kappa(self):
    epsilon = 1.0
    bounds = [
        importance_sampling.log_support_bound(
            importance_sampling.optimal_stretch(epsilon, kappa), epsilon, kappa
        )
        for kappa in [0.01, 0.1, 1.0, 10.0]
    ]
    self.assertTrue(np.all(np.diff(bounds) > 0))
    self.assertLess(bounds[0], np.log(0.05))


class KappaTest(absltest.TestCase):

  def test_matches_hand_computation(self):
    self.assertAlmostEqual(
        importance_sampling.compute_kappa(_STRATEGY, _NOISE_MULTIPLIER, _C_COL),
        _KAPPA,
    )
    self.assertAlmostEqual(
        importance_sampling.compute_kappa(
            _STRATEGY, 2.0 * _NOISE_MULTIPLIER, _C_COL
        ),
        _KAPPA / 4,
    )

  def test_cycle_length_above_iterations(self):
    strategy = batch_selection.BallsInBinsSampling(
        cycle_length=10, iterations=3
    )
    # Modes are [1, 0.5, 0], [0, 1, 0.5], [0, 0, 1], and compressed [0, 0, 0].
    self.assertAlmostEqual(
        importance_sampling.compute_kappa(strategy, _NOISE_MULTIPLIER, _C_COL),
        1.25,
    )

  def test_rejects_other_strategies(self):
    strategy = batch_selection.CyclicPoissonSampling(
        sampling_prob=0.5, iterations=4, cycle_length=2
    )
    with self.assertRaisesRegex(ValueError, "only supported for balls-in-bins"):
      importance_sampling.compute_kappa(strategy, _NOISE_MULTIPLIER, _C_COL)

  def test_rejects_truncated_balls_in_bins(self):
    strategy = batch_selection.BallsInBinsSampling(
        cycle_length=2, iterations=4, truncated_batch_size=4
    )
    with self.assertRaisesRegex(ValueError, "truncation"):
      importance_sampling.compute_kappa(strategy, _NOISE_MULTIPLIER, _C_COL)


class ReverseDivergenceBoundTest(parameterized.TestCase):

  def test_is_exact_for_single_mode(self):
    strategy = batch_selection.BallsInBinsSampling(cycle_length=1, iterations=4)
    (mode,) = sample_generation.balls_in_bins_modes(strategy, _C_COL).T
    epsilon = 1.0
    expected = dp_accounting.get_delta_gaussian(
        epsilon, _NOISE_MULTIPLIER / np.linalg.norm(mode)
    )
    self.assertAlmostEqual(
        importance_sampling.reverse_divergence_bound(
            strategy, _NOISE_MULTIPLIER, _C_COL, epsilon
        ),
        expected,
    )

  def test_is_decreasing_in_noise(self):
    by_noise = [
        importance_sampling.reverse_divergence_bound(
            _STRATEGY, noise_multiplier, _C_COL, epsilon=1.0
        )
        for noise_multiplier in np.logspace(-1, 1, 20, base=2)
    ]
    self.assertTrue(np.all(np.diff(by_noise) < 0))

  def test_is_decreasing_in_epsilon(self):
    by_epsilon = [
        importance_sampling.reverse_divergence_bound(
            _STRATEGY, _NOISE_MULTIPLIER, _C_COL, epsilon
        )
        for epsilon in np.logspace(-1, 5, 20, base=2)
    ]
    self.assertTrue(np.all(np.diff(by_epsilon) < 0))

  def test_is_trivial_when_epsilon_below_shift(self):
    # For _STRATEGY the shift is (2.375 - 1.9375) / 2 = 0.21875.
    self.assertEqual(
        importance_sampling.reverse_divergence_bound(
            _STRATEGY, _NOISE_MULTIPLIER, _C_COL, epsilon=0.2
        ),
        1.0,
    )

  def test_cycle_length_above_iterations_weights_zero_modes(self):
    strategy = batch_selection.BallsInBinsSampling(cycle_length=6, iterations=3)
    # Uncompressed modes have columns [1, 0.5, 0], [0, 1, 0.5], [0, 0, 1], and
    # three [0, 0, 0] columns.
    uncompressed_modes = np.array([
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.5, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.5, 1.0, 0.0, 0.0, 0.0],
    ])
    sensitivity = np.linalg.norm(uncompressed_modes.mean(axis=1))
    shift = (
        np.mean(np.sum(uncompressed_modes**2, axis=0)) - sensitivity**2
    ) / (2 * _NOISE_MULTIPLIER**2)
    epsilon = 1.0
    expected = dp_accounting.get_delta_gaussian(
        epsilon - shift, _NOISE_MULTIPLIER / sensitivity
    )
    self.assertAlmostEqual(
        importance_sampling.reverse_divergence_bound(
            strategy, _NOISE_MULTIPLIER, _C_COL, epsilon
        ),
        expected,
    )

  @parameterized.named_parameters(
      ("low_noise", 0.5, 1.0), ("unit_noise", 1.0, 1.0), ("large_eps", 1.0, 3.0)
  )
  def test_upper_bounds_monte_carlo_estimate(self, noise_multiplier, epsilon):
    num_samples = 200_000
    privacy_loss, _ = sample_generation.get_privacy_loss_sample(
        _STRATEGY,
        noise_multiplier,
        _C_COL,
        seed=0xFACADE,
        positive_sample=False,
        num_samples=num_samples,
    )
    estimands = _hockey_stick_estimands(epsilon, privacy_loss)
    standard_error = estimands.std() / np.sqrt(num_samples)
    bound = importance_sampling.reverse_divergence_bound(
        _STRATEGY, noise_multiplier, _C_COL, epsilon
    )
    self.assertLess(bound, 1.0)
    self.assertLessEqual(estimands.mean(), bound + 4 * standard_error)

  def test_rejects_other_strategies(self):
    strategy = batch_selection.CyclicPoissonSampling(
        sampling_prob=0.5, iterations=4, cycle_length=2
    )
    with self.assertRaisesRegex(ValueError, "only supported for balls-in-bins"):
      importance_sampling.reverse_divergence_bound(
          strategy, _NOISE_MULTIPLIER, _C_COL, epsilon=1.0
      )


class SupportBoundTest(parameterized.TestCase):

  # At _KAPPA = 2.5 the optimal bound is about 0.69, 0.58, 0.46, 0.34 and 0.15
  # for epsilon = 0.5, 1, 1.5, 2 and 3.
  @parameterized.parameters(1.5, 2.0, 3.0)
  def test_is_optimal_bound_when_worthwhile(self, epsilon):
    bound = importance_sampling.support_bound(
        _STRATEGY, _NOISE_MULTIPLIER, _C_COL, epsilon
    )
    self.assertLess(bound, 0.5)
    self.assertAlmostEqual(
        np.log(bound),
        importance_sampling.log_support_bound(
            importance_sampling.optimal_stretch(epsilon, _KAPPA),
            epsilon,
            _KAPPA,
        ),
    )

  @parameterized.parameters(0.5, 1.0)
  def test_is_one_when_not_worthwhile(self, epsilon):
    self.assertEqual(
        importance_sampling.support_bound(
            _STRATEGY, _NOISE_MULTIPLIER, _C_COL, epsilon
        ),
        1.0,
    )


class GetImportanceSampledPrivacyLossTest(parameterized.TestCase):

  # Importance sampling is worthwhile at these epsilons, see SupportBoundTest.
  @parameterized.product(positive_sample=[True, False], epsilon=[1.5, 2.0, 3.0])
  def test_weighted_estimands_respect_support_bound(
      self, positive_sample, epsilon
  ):
    sample = importance_sampling.get_importance_sampled_privacy_loss(
        _STRATEGY,
        _NOISE_MULTIPLIER,
        _C_COL,
        epsilon,
        seed=0xBAD5EED,
        positive_sample=positive_sample,
        num_samples=100_000,
    )
    self.assertEqual(
        sample.support_bound,
        importance_sampling.support_bound(
            _STRATEGY, _NOISE_MULTIPLIER, _C_COL, epsilon
        ),
    )
    for eval_epsilon in [epsilon, epsilon + 1.0]:
      weighted = _hockey_stick_estimands(
          eval_epsilon, sample.privacy_loss
      ) * np.exp(sample.log_weights)
      self.assertGreaterEqual(weighted.min(), 0.0)
      self.assertLessEqual(weighted.max(), sample.support_bound * (1 + 1e-9))

  @parameterized.product(positive_sample=[True, False], alpha=[None, 10.0])
  def test_falls_back_to_plain_monte_carlo_when_bound_is_not_useful(
      self, positive_sample, alpha
  ):
    # Importance sampling is not worthwhile at epsilon = 0.5 (see
    # SupportBoundTest), and alpha = 10 gives a bound far above 1.
    epsilon = 0.5
    kwargs = dict(positive_sample=positive_sample, num_samples=1000)
    sample = importance_sampling.get_importance_sampled_privacy_loss(
        _STRATEGY,
        _NOISE_MULTIPLIER,
        _C_COL,
        epsilon,
        alpha=alpha,
        seed=0xFA11,
        **kwargs,
    )
    plain_privacy_loss, _ = sample_generation.get_privacy_loss_sample(
        _STRATEGY, _NOISE_MULTIPLIER, _C_COL, seed=0xFA11, **kwargs
    )
    self.assertEqual(sample.support_bound, 1.0)
    self.assertIsNone(sample.log_weights)
    np.testing.assert_array_equal(sample.privacy_loss, plain_privacy_loss)

  def test_rejects_alpha_below_one(self):
    with self.assertRaises(ValueError):
      importance_sampling.get_importance_sampled_privacy_loss(
          _STRATEGY, _NOISE_MULTIPLIER, _C_COL, epsilon=1.0, alpha=0.5
      )

  @parameterized.named_parameters(("forward", True), ("reverse", False))
  def test_unit_stretch_is_plain_monte_carlo(self, positive_sample):
    kwargs = dict(positive_sample=positive_sample, num_samples=100_000)
    sample = importance_sampling.get_importance_sampled_privacy_loss(
        _STRATEGY,
        _NOISE_MULTIPLIER,
        _C_COL,
        epsilon=1.0,
        alpha=1.0,
        seed=0xDECAF,
        **kwargs,
    )
    plain_privacy_loss, _ = sample_generation.get_privacy_loss_sample(
        _STRATEGY, _NOISE_MULTIPLIER, _C_COL, seed=0xDECAF, **kwargs
    )
    self.assertIsNone(sample.log_weights)
    self.assertEqual(sample.support_bound, 1.0)
    np.testing.assert_array_equal(sample.privacy_loss, plain_privacy_loss)

  @parameterized.named_parameters(("forward", True), ("reverse", False))
  def test_is_unbiased_and_reduces_variance(self, positive_sample):
    # At epsilon = 2 and _KAPPA = 2.5 the optimal bound is about 0.34, so
    # importance sampling is actually used.
    epsilon, num_samples = 2.0, 200_000
    sample = importance_sampling.get_importance_sampled_privacy_loss(
        _STRATEGY,
        _NOISE_MULTIPLIER,
        _C_COL,
        epsilon,
        seed=0xC0FFEE,
        positive_sample=positive_sample,
        num_samples=num_samples,
    )
    plain_privacy_loss, _ = sample_generation.get_privacy_loss_sample(
        _STRATEGY,
        _NOISE_MULTIPLIER,
        _C_COL,
        seed=0xC0FFEE,
        positive_sample=positive_sample,
        num_samples=num_samples,
    )
    weighted = _hockey_stick_estimands(epsilon, sample.privacy_loss) * np.exp(
        sample.log_weights
    )
    plain = _hockey_stick_estimands(epsilon, plain_privacy_loss)

    self.assertGreater(plain.mean(), 1e-3)
    standard_error = np.sqrt((plain.var() + weighted.var()) / num_samples)
    self.assertLess(abs(plain.mean() - weighted.mean()), 6 * standard_error)
    self.assertLess(weighted.var(), plain.var())

    # The weighted estimate is what delta_from_epsilon_and_samples computes.
    self.assertAlmostEqual(
        delta_calculation.delta_from_epsilon_and_samples(epsilon, sample),
        weighted.mean(),
    )

  @parameterized.named_parameters(("forward", True), ("reverse", False))
  def test_is_unbiased_when_cycle_length_above_iterations(
      self, positive_sample
  ):
    strategy = batch_selection.BallsInBinsSampling(cycle_length=6, iterations=3)
    # In the reverse direction, privacy loss is bounded above by
    # log(cycle_length / (cycle_length - iterations)) = log(2) ~= 0.693, so pick
    # epsilon = 0.2 < log(2) and noise_multiplier = 2.0 (kappa = 0.3125) so
    # importance sampling is active and both directions have positive mass.
    noise_multiplier, epsilon, num_samples = 2.0, 0.2, 200_000
    sample = importance_sampling.get_importance_sampled_privacy_loss(
        strategy,
        noise_multiplier,
        _C_COL,
        epsilon,
        seed=0xC0FFEE,
        positive_sample=positive_sample,
        num_samples=num_samples,
    )
    plain_privacy_loss, _ = sample_generation.get_privacy_loss_sample(
        strategy,
        noise_multiplier,
        _C_COL,
        seed=0xC0FFEE,
        positive_sample=positive_sample,
        num_samples=num_samples,
    )
    self.assertLess(sample.support_bound, 0.5)
    weighted = _hockey_stick_estimands(epsilon, sample.privacy_loss) * np.exp(
        sample.log_weights
    )
    plain = _hockey_stick_estimands(epsilon, plain_privacy_loss)
    self.assertGreater(plain.mean(), 1e-4)
    standard_error = np.sqrt((plain.var() + weighted.var()) / num_samples)
    self.assertLess(abs(plain.mean() - weighted.mean()), 6 * standard_error)
    self.assertLess(weighted.var(), plain.var())


if __name__ == "__main__":
  absltest.main()
