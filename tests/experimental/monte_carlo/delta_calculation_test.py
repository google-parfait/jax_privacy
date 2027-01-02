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

import itertools
import math

from absl.testing import absltest
from absl.testing import parameterized
import dp_accounting
from jax_privacy.experimental.monte_carlo import delta_calculation
import numpy as np

_PrivacyLossSamples = delta_calculation.PrivacyLossSamples


def _slightly_fewer(num_samples):
  """One sample fewer, or 0.001% fewer for large counts."""
  # minimum_samples_to_calibrate is minimal up to a margin of that size.
  return np.minimum(num_samples - 1, np.floor(num_samples * (1 - 1e-5)))


def _point_mass(
    privacy_loss, count=1000, log_weight=None, support_bound=1.0
) -> delta_calculation.PrivacyLossSamples:
  """Samples all equal to a single privacy loss value."""
  return _PrivacyLossSamples(
      [privacy_loss],
      [count],
      log_weights=[log_weight] if log_weight is not None else None,
      support_bound=support_bound,
  )


class PrivacyLossSamplesTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('not_1d', dict(privacy_loss=[[1.0, 2.0]])),
      ('wrong_counts_shape', dict(privacy_loss=[1.0, 2.0], counts=[1, 2, 3])),
      ('zero_counts', dict(privacy_loss=[1.0, 2.0], counts=[0, 1])),
      ('negative_counts', dict(privacy_loss=[1.0, 2.0], counts=[-1, 2])),
      ('float_counts', dict(privacy_loss=[1.0, 2.0], counts=[1.0, 2.0])),
      ('bool_counts', dict(privacy_loss=[1.0, 2.0], counts=[True, True])),
      (
          'wrong_log_weights_shape',
          dict(privacy_loss=[1.0, 2.0], log_weights=[0.0]),
      ),
  )
  def test_rejects_invalid_arguments(self, kwargs):
    with self.assertRaises(ValueError):
      delta_calculation.PrivacyLossSamples(**kwargs)

  @parameterized.parameters(([1.0, 2.0, 3.0], None, 3), ([1.0, 2.0], [2, 5], 7))
  def test_num_samples(self, privacy_loss, counts, expected):
    self.assertEqual(
        delta_calculation.PrivacyLossSamples(privacy_loss, counts).num_samples,
        expected,
    )

  def test_merge_privacy_loss_samples_unweighted(self):
    s1 = _PrivacyLossSamples([1.0, 2.0, 1.0])
    s2 = _PrivacyLossSamples([2.0, 3.0], counts=[4, 2])
    merged = delta_calculation.merge_privacy_loss_samples(s1, s2)
    np.testing.assert_array_equal(merged.privacy_loss, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(merged.counts, [2, 5, 2])
    self.assertIsNone(merged.log_weights)
    self.assertEqual(merged.support_bound, 1.0)
    self.assertEqual(merged.num_samples, 9)

  def test_merge_privacy_loss_samples_weighted_preserves_delta(self):
    s1 = _PrivacyLossSamples(
        [1.0, 2.0, 1.0],
        counts=[2, 1, 3],
        log_weights=[math.log(0.2), math.log(0.5), math.log(0.4)],
        support_bound=0.5,
    )
    s2 = _PrivacyLossSamples(
        [2.0, 3.0],
        counts=[3, 2],
        log_weights=[math.log(0.1), math.log(0.8)],
        support_bound=0.5,
    )
    merged = delta_calculation.merge_privacy_loss_samples(s1, s2)
    np.testing.assert_array_equal(merged.privacy_loss, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(merged.counts, [5, 4, 2])
    np.testing.assert_allclose(
        merged.log_weights,
        [
            math.log((2 * 0.2 + 3 * 0.4) / 5),
            math.log((1 * 0.5 + 3 * 0.1) / 4),
            math.log(0.8),
        ],
    )
    self.assertEqual(merged.support_bound, 0.5)

    for epsilon in [0.5, 1.0, 1.5, 2.5]:
      delta_1 = delta_calculation.delta_from_epsilon_and_samples(epsilon, s1)
      delta_2 = delta_calculation.delta_from_epsilon_and_samples(epsilon, s2)
      expected_delta = (
          s1.num_samples * delta_1 + s2.num_samples * delta_2
      ) / merged.num_samples
      self.assertAlmostEqual(
          delta_calculation.delta_from_epsilon_and_samples(epsilon, merged),
          expected_delta,
          places=12,
      )

  def test_merge_privacy_loss_samples_mixed_none_and_explicit_log_weights(self):
    # Samples with log_weights=None have implicit weight 1.0 (log_weight=0.0).
    s1 = _PrivacyLossSamples([2.0], counts=[1], log_weights=None)
    s2 = _PrivacyLossSamples([2.0], counts=[3], log_weights=[math.log(0.5)])
    merged = delta_calculation.merge_privacy_loss_samples(s1, s2)
    np.testing.assert_array_equal(merged.privacy_loss, [2.0])
    np.testing.assert_array_equal(merged.counts, [4])
    np.testing.assert_allclose(
        merged.log_weights, [math.log((1 * 1.0 + 3 * 0.5) / 4)]
    )

  def test_merge_privacy_loss_samples_single_instance_deduplicates(self):
    s = _PrivacyLossSamples(
        [2.0, 1.0, 2.0],
        log_weights=[math.log(0.2), math.log(0.5), math.log(0.6)],
        support_bound=0.25,
    )
    merged = delta_calculation.merge_privacy_loss_samples(s)
    np.testing.assert_array_equal(merged.privacy_loss, [1.0, 2.0])
    np.testing.assert_array_equal(merged.counts, [1, 2])
    np.testing.assert_allclose(
        merged.log_weights, [math.log(0.5), math.log(0.4)]
    )
    self.assertEqual(merged.support_bound, 0.25)

  def test_merge_privacy_loss_samples_rejects_mismatched_support_bound(self):
    s1 = _PrivacyLossSamples([1.0], support_bound=0.5)
    s2 = _PrivacyLossSamples([1.0], support_bound=0.25)
    with self.assertRaisesRegex(ValueError, 'different support_bound'):
      delta_calculation.merge_privacy_loss_samples(s1, s2)

  def test_merge_privacy_loss_samples_zero_arguments(self):
    empty = delta_calculation.merge_privacy_loss_samples()
    np.testing.assert_array_equal(empty.privacy_loss, [])
    np.testing.assert_array_equal(empty.counts, [])
    self.assertIsNone(empty.log_weights)
    self.assertEqual(empty.num_samples, 0)

  def test_merge_privacy_loss_samples_two_empty_sets(self):
    e1 = _PrivacyLossSamples([], support_bound=0.25)
    e2 = _PrivacyLossSamples([], log_weights=[], support_bound=0.5)
    merged = delta_calculation.merge_privacy_loss_samples(e1, e2)
    np.testing.assert_array_equal(merged.privacy_loss, [])
    np.testing.assert_array_equal(merged.counts, [])
    self.assertIsNone(merged.log_weights)
    self.assertEqual(merged.num_samples, 0)

  def test_merge_privacy_loss_samples_empty_is_identity_with_wildcard_bound(
      self,
  ):
    empty = delta_calculation.merge_privacy_loss_samples()

    weighted = _PrivacyLossSamples(
        [1.0, 2.0],
        counts=[2, 3],
        log_weights=[-0.5, -1.0],
        support_bound=0.25,
    )
    for to_merge in (
        [empty, weighted],
        [weighted, empty],
        [empty, weighted, empty],
    ):
      merged = delta_calculation.merge_privacy_loss_samples(*to_merge)
      np.testing.assert_array_equal(merged.privacy_loss, weighted.privacy_loss)
      np.testing.assert_array_equal(merged.counts, weighted.counts)
      np.testing.assert_allclose(merged.log_weights, weighted.log_weights)
      self.assertEqual(merged.support_bound, weighted.support_bound)

    unweighted = _PrivacyLossSamples([1.5], counts=[4], support_bound=0.4)
    merged_unweighted = delta_calculation.merge_privacy_loss_samples(
        empty, unweighted
    )
    np.testing.assert_array_equal(
        merged_unweighted.privacy_loss, unweighted.privacy_loss
    )
    np.testing.assert_array_equal(merged_unweighted.counts, unweighted.counts)
    self.assertIsNone(merged_unweighted.log_weights)
    self.assertEqual(merged_unweighted.support_bound, unweighted.support_bound)

  def test_merge_privacy_loss_samples_thousands_of_instances_is_stable(self):
    rng = np.random.default_rng(0x5EED)
    num_instances = 5000
    samples_per_instance = 10
    bucket_values = np.array([-1.0, 0.0, 0.5, 1.0, 2.0, 3.0])

    all_losses = rng.choice(
        bucket_values, size=(num_instances, samples_per_instance)
    )
    all_counts = rng.integers(1, 20, size=(num_instances, samples_per_instance))
    # Include very negative log weights to test underflow and precision in log
    # space across thousands of merges.
    all_log_weights = rng.uniform(
        -500.0, -490.0, size=(num_instances, samples_per_instance)
    )

    instances = [
        _PrivacyLossSamples(
            privacy_loss=all_losses[i],
            counts=all_counts[i],
            log_weights=all_log_weights[i],
            support_bound=0.5,
        )
        for i in range(num_instances)
    ]

    expected_counts = []
    expected_log_weights = []
    for b in bucket_values:
      mask = all_losses == b
      bucket_counts = all_counts[mask]
      bucket_log_weighted_counts = all_log_weights[mask] + np.log(bucket_counts)
      max_lw = np.max(bucket_log_weighted_counts)
      total_count = int(np.sum(bucket_counts))
      expected_counts.append(total_count)
      expected_log_weights.append(
          max_lw
          + np.log(np.sum(np.exp(bucket_log_weighted_counts - max_lw)))
          - np.log(total_count)
      )

    batch_merged = delta_calculation.merge_privacy_loss_samples(*instances)
    np.testing.assert_array_equal(batch_merged.privacy_loss, bucket_values)
    np.testing.assert_array_equal(batch_merged.counts, expected_counts)
    np.testing.assert_allclose(
        batch_merged.log_weights, expected_log_weights, rtol=1e-12
    )
    self.assertEqual(batch_merged.support_bound, 0.5)

    seq_merged = instances[0]
    for s in instances[1:]:
      seq_merged = delta_calculation.merge_privacy_loss_samples(seq_merged, s)
    np.testing.assert_array_equal(seq_merged.privacy_loss, bucket_values)
    np.testing.assert_array_equal(seq_merged.counts, expected_counts)
    np.testing.assert_allclose(
        seq_merged.log_weights, expected_log_weights, rtol=1e-12
    )
    self.assertEqual(seq_merged.support_bound, 0.5)


class DeltaCalculationTest(parameterized.TestCase):

  # At delta = 1 / (tau + 1) the KL simplifies to (tau - 1) / (tau + 1) ln tau,
  # so the bound is tau ** (-num_samples (tau - 1) / (tau + 1)).
  @parameterized.parameters(
      (100, 1, 1 / 2, 1.0),
      (1000, 1, 1 / 2, 1.0),
      (3, 2, 1 / 3, 1 / 2),
      (6, 2, 1 / 3, 1 / 4),
      (2, 3, 1 / 4, 1 / 3),
      (4, 3, 1 / 4, 1 / 9),
  )
  def test_hoeffding_bound(self, num_samples, tau, delta, expected_bound):
    self.assertAlmostEqual(
        delta_calculation._hoeffding_bound(num_samples, tau, delta),
        expected_bound,
        places=5,
    )

  @parameterized.parameters([10**-i for i in range(1, 17)])
  def test_overall_delta(self, base_delta):
    # Check that overall delta is decreasing in num_samples, and always in
    # (base_delta, 1].
    overall_delta_10000 = delta_calculation.get_overall_delta(10000, base_delta)
    overall_delta_10001 = delta_calculation.get_overall_delta(10001, base_delta)
    self.assertLessEqual(overall_delta_10000, 1.0)
    self.assertLess(overall_delta_10001, overall_delta_10000)
    self.assertLess(base_delta, overall_delta_10001)

  @parameterized.parameters(1e-8, 1e-12, 1e-15)
  def test_kl_is_precise_for_tiny_arguments(self, q):
    # KL(q || tau q) = q (tau - 1 - ln tau) + O(q^2); the two terms of the KL
    # nearly cancel, so a naive implementation loses most digits here.
    tau = 2.0
    kl = delta_calculation._kl(q, tau * q)
    self.assertAlmostEqual(kl / (q * (tau - 1 - math.log(tau))), 1.0, places=6)

  @parameterized.parameters((0.3, 0.3), (1e-12, 1e-12), (1.0, 1.0))
  def test_kl_is_zero_for_equal_arguments(self, q, p):
    self.assertEqual(delta_calculation._kl(q, p), 0.0)

  def test_kl_is_infinite_when_p_is_one(self):
    self.assertEqual(delta_calculation._kl(0.5, 1.0), math.inf)

  @parameterized.parameters([(10 ** (i + 2), 10**-i) for i in range(1, 17)])
  def test_base_delta(self, num_samples, target_delta):
    base_delta = delta_calculation.get_base_delta(num_samples, target_delta)
    overall_delta = delta_calculation.get_overall_delta(num_samples, base_delta)
    self.assertLessEqual(overall_delta, target_delta)
    self.assertGreaterEqual(overall_delta, target_delta * (1 - 1e-5))

  @parameterized.parameters([(10**i, 10**-i) for i in range(1, 17)])
  def test_num_samples_too_small(self, num_samples, target_delta):
    with self.assertRaisesRegex(
        ValueError, 'Failed to find a valid base_delta'
    ):
      delta_calculation.get_base_delta(num_samples, target_delta)

  @parameterized.product(
      base_delta_multiplier=[0.5, 0.8, 0.9],
      target_delta=[10**-i for i in range(1, 15)],
  )
  def test_minimum_samples_to_calibrate(
      self, base_delta_multiplier, target_delta
  ):
    base_delta = base_delta_multiplier * target_delta
    num_samples = delta_calculation.minimum_samples_to_calibrate(
        base_delta, target_delta
    )
    self.assertLessEqual(
        delta_calculation.get_overall_delta(num_samples, base_delta),
        target_delta,
    )
    self.assertGreaterEqual(
        delta_calculation.get_base_delta(num_samples, target_delta),
        base_delta / 1.001,
    )
    self.assertGreater(
        delta_calculation.get_overall_delta(
            _slightly_fewer(num_samples), base_delta
        ),
        target_delta,
    )

  @parameterized.parameters(
      # Rescaling delta and support_bound together leaves the bound unchanged,
      # so these are the cases of test_hoeffding_bound.
      (3, 2, 1 / 6, 0.5, 1 / 2),
      (4, 3, 1 / 8, 0.5, 1 / 9),
      (4, 3, 1 / 2, 2.0, 1 / 9),
      # tau * delta exceeds support_bound, so the true mean is impossible. This
      # is only reachable through rounding in callers.
      (3, 4, 1 / 6, 0.5, 0.0),
  )
  def test_hoeffding_bound_with_support_bound(
      self, num_samples, tau, delta, support_bound, expected_bound
  ):
    self.assertAlmostEqual(
        delta_calculation._hoeffding_bound(
            num_samples, tau, delta, support_bound
        ),
        expected_bound,
        places=5,
    )

  def test_hoeffding_bound_raises_for_tau_less_than_one(self):
    with self.assertRaises(ValueError):
      delta_calculation._hoeffding_bound(10, 0.5, 0.1)

  @parameterized.parameters([10**-i for i in range(1, 17)])
  def test_overall_delta_decreasing_in_support_bound(self, base_delta):
    overall_deltas = [
        delta_calculation.get_overall_delta(10000, base_delta, support_bound)
        for support_bound in [1.0, 0.5, 0.1, 0.01]
        if support_bound > base_delta
    ]
    self.assertEqual(
        overall_deltas[0],
        delta_calculation.get_overall_delta(10000, base_delta),
    )
    for larger, smaller in zip(overall_deltas, overall_deltas[1:]):
      self.assertLess(base_delta, smaller)
      self.assertLess(smaller, larger)

  @parameterized.named_parameters(
      ('at_most_base_delta', 0.1), ('greater_than_one', 1.5)
  )
  def test_overall_delta_raises_for_invalid_support_bound(self, support_bound):
    with self.assertRaises(ValueError):
      delta_calculation.get_overall_delta(100, 0.1, support_bound)

  @parameterized.product(
      delta=[1e-3, 1e-5, 1e-8], support_bound=[0.5, 0.05, 0.005]
  )
  def test_support_bound_is_equivalent_to_rescaling_deltas(
      self, delta, support_bound
  ):
    # Weighted samples in [0, support_bound] divided by support_bound are plain
    # samples in [0, 1] with every delta divided by support_bound.
    base_delta = delta / 2
    num_samples = delta_calculation.minimum_samples_to_calibrate(
        base_delta, delta, support_bound
    )
    self.assertAlmostEqual(
        num_samples
        / delta_calculation.minimum_samples_to_calibrate(
            base_delta / support_bound, delta / support_bound
        ),
        1.0,
        delta=1e-5,
    )
    self.assertAlmostEqual(
        delta_calculation.get_overall_delta(
            num_samples, base_delta, support_bound
        ),
        support_bound
        * delta_calculation.get_overall_delta(
            num_samples, base_delta / support_bound
        ),
        delta=1e-9 * delta,
    )
    self.assertAlmostEqual(
        delta_calculation.get_base_delta(num_samples, delta, support_bound),
        support_bound
        * delta_calculation.get_base_delta(num_samples, delta / support_bound),
        delta=1e-5 * delta,
    )

  @parameterized.product(
      target_delta=[10**-i for i in range(3, 9)],
      support_bound=[0.5, 0.05, 0.005],
  )
  def test_base_delta_with_support_bound(self, target_delta, support_bound):
    num_samples = int(100 / target_delta)
    base_delta = delta_calculation.get_base_delta(
        num_samples, target_delta, support_bound
    )
    overall_delta = delta_calculation.get_overall_delta(
        num_samples, base_delta, support_bound
    )
    self.assertLessEqual(overall_delta, target_delta)
    self.assertAlmostEqual(overall_delta, target_delta, places=5)
    # A smaller support bound is less conservative.
    self.assertGreater(
        base_delta,
        delta_calculation.get_base_delta(num_samples, target_delta),
    )

  @parameterized.product(
      base_delta_multiplier=[0.5, 0.9],
      target_delta=[10**-i for i in range(3, 9)],
      support_bound=[0.5, 0.05, 0.005],
  )
  def test_minimum_samples_to_calibrate_with_support_bound(
      self, base_delta_multiplier, target_delta, support_bound
  ):
    base_delta = base_delta_multiplier * target_delta
    num_samples = delta_calculation.minimum_samples_to_calibrate(
        base_delta, target_delta, support_bound
    )
    self.assertLessEqual(
        delta_calculation.get_overall_delta(
            num_samples, base_delta, support_bound
        ),
        target_delta,
    )
    self.assertGreater(
        delta_calculation.get_overall_delta(
            _slightly_fewer(num_samples), base_delta, support_bound
        ),
        target_delta,
    )
    self.assertLess(
        num_samples,
        delta_calculation.minimum_samples_to_calibrate(
            base_delta, target_delta
        ),
    )

  def test_overall_delta_per_verifier_matches_scalar_for_equal_entries(self):
    self.assertEqual(
        delta_calculation.get_overall_delta([1000, 1000], 1e-3, [0.5, 0.5]),
        delta_calculation.get_overall_delta(1000, 1e-3, 0.5),
    )

  def test_overall_delta_per_verifier_is_between_best_and_worst(self):
    # Per-verifier accounting is at least as good as treating every verifier as
    # the worst one, and no better than the worst verifier's own bound, since
    # the failure probability is dominated by the verifier with fewest samples
    # relative to its support bound.
    base_delta = 1e-3
    num_samples, support_bounds = [100_000, 2_000], [1.0, 0.02]
    per_verifier = delta_calculation.get_overall_delta(
        num_samples, base_delta, support_bounds
    )
    worst_case = delta_calculation.get_overall_delta(
        min(num_samples), base_delta, max(support_bounds)
    )
    self.assertLess(per_verifier, worst_case)
    for n, b in zip(num_samples, support_bounds):
      self.assertGreaterEqual(
          per_verifier, delta_calculation.get_overall_delta(n, base_delta, b)
      )

  @parameterized.product(
      target_delta=[1e-3, 1e-6, 1e-9],
      support_bounds=[[1.0, 0.5], [1.0, 0.1, 0.01], [0.3, 0.03]],
  )
  def test_minimum_samples_to_calibrate_per_verifier(
      self, target_delta, support_bounds
  ):
    base_delta = target_delta / 2
    num_samples = delta_calculation.minimum_samples_per_verification(
        base_delta, target_delta, support_bounds
    )
    self.assertEqual(num_samples.shape, (len(support_bounds),))
    self.assertLessEqual(
        delta_calculation.get_overall_delta(
            num_samples, base_delta, support_bounds
        ),
        target_delta,
    )
    # Sample counts scale with the support bound, up to the shared log factor.
    ratios = num_samples / np.asarray(support_bounds)
    self.assertLess(ratios.max() / ratios.min(), 1.5)
    # Slightly fewer samples for every verifier breaks the target.
    self.assertGreater(
        delta_calculation.get_overall_delta(
            _slightly_fewer(num_samples), base_delta, support_bounds
        ),
        target_delta,
    )
    # No verifier needs (materially) more samples than if all had the worst
    # support bound: tau is shared, so the worst verifier may be a few samples
    # off its own optimum. The ones with small support bounds need far fewer.
    worst_case = delta_calculation.minimum_samples_to_calibrate(
        base_delta, target_delta, max(support_bounds)
    )
    self.assertLessEqual(num_samples.max(), worst_case * (1 + 1e-5))
    self.assertLess(num_samples.min(), 0.75 * worst_case)


class DeltaFromEpsilonAndSamplesTest(parameterized.TestCase):

  def test_samples_at_most_epsilon_contribute_zero(self):
    self.assertEqual(
        delta_calculation.delta_from_epsilon_and_samples(
            epsilon=3, samples=_PrivacyLossSamples([1, 2, 3])
        ),
        0.0,
    )

  # At epsilon = 3, the estimands max(0, 1 - exp(3 - s)) of the samples s = 2,
  # 3, 3 + ln 2 and 1e9 are 0, 0, 1/2 and 1.
  @parameterized.named_parameters(
      ('all_greater_than_epsilon', [3 + math.log(2), 1e9], 3 / 4),
      ('some_greater_than_epsilon', [2, 3, 3 + math.log(2)], 1 / 6),
  )
  def test_averages_hockey_stick_estimands(self, privacy_loss, expected_delta):
    self.assertAlmostEqual(
        delta_calculation.delta_from_epsilon_and_samples(
            epsilon=3, samples=_PrivacyLossSamples(privacy_loss)
        ),
        expected_delta,
        places=5,
    )

  def test_counts_weight_samples_by_multiplicity(self):
    privacy_loss, counts = [3 + math.log(2), 1e9], [2, 1]
    delta = delta_calculation.delta_from_epsilon_and_samples(
        epsilon=3, samples=_PrivacyLossSamples(privacy_loss, counts)
    )
    self.assertAlmostEqual(delta, 2 / 3, places=5)
    self.assertAlmostEqual(
        delta,
        delta_calculation.delta_from_epsilon_and_samples(
            epsilon=3,
            samples=_PrivacyLossSamples(np.repeat(privacy_loss, counts)),
        ),
    )

  @parameterized.parameters(0, 3, 1000)
  def test_depends_only_on_excess_above_epsilon(self, epsilon):
    # Shifting epsilon and the samples together leaves the estimands unchanged,
    # also at epsilon = 0 and where exp(epsilon) would overflow.
    privacy_loss = epsilon + np.array([-1, 0, math.log(2)])
    self.assertAlmostEqual(
        delta_calculation.delta_from_epsilon_and_samples(
            epsilon, _PrivacyLossSamples(privacy_loss)
        ),
        1 / 6,
        places=5,
    )
    self.assertAlmostEqual(
        delta_calculation.delta_from_epsilon_and_samples(
            epsilon, _PrivacyLossSamples(privacy_loss, counts=[1, 1, 2])
        ),
        1 / 4,
        places=5,
    )

  @parameterized.named_parameters(
      ('zero_log_weights', None, [0.0, 0.0], 3 / 4),
      ('log_weights', None, [math.log(0.25), math.log(0.5)], 5 / 16),
      (
          'counts_and_log_weights',
          [2, 1],
          [math.log(3.0), math.log(0.5)],
          (2 * 0.5 * 3.0 + 1 * 1.0 * 0.5) / 3,
      ),
  )
  def test_delta_from_epsilon_and_samples_with_log_weights(
      self, counts, log_weights, expected_delta
  ):
    delta = delta_calculation.delta_from_epsilon_and_samples(
        epsilon=3,
        samples=_PrivacyLossSamples(
            [3 + math.log(2), 1e9], counts=counts, log_weights=log_weights
        ),
    )
    self.assertAlmostEqual(delta, expected_delta, places=5)

  def test_huge_log_weight_on_zero_estimand(self):
    # A sample below epsilon contributes 0 regardless of its weight, even when
    # exp(log_weight) overflows.
    delta = delta_calculation.delta_from_epsilon_and_samples(
        epsilon=3,
        samples=_PrivacyLossSamples(
            [1.0, 3 + math.log(2)], log_weights=[1000.0, 0.0]
        ),
    )
    self.assertAlmostEqual(delta, 1 / 4)

  def test_rejects_log_weights_with_other_event(self):
    with self.assertRaises(ValueError):
      delta_calculation.delta_from_epsilon_and_samples(
          epsilon=3,
          samples=_PrivacyLossSamples([1.0, 2.0], log_weights=[0.0, 0.0]),
          other_event=dp_accounting.NoOpDpEvent(),
      )

  # Samples all at most, all above and some above epsilon = 3, with and without
  # counts.
  _COMPOSITION_SAMPLES = (
      ([1, 2, 3], None),
      ([4, 5], None),
      ([2, 3, 4], None),
      ([2, 3, 4], [2, 1, 1]),
      ([2, 3, 4], [1, 1, 2]),
  )

  @parameterized.parameters(*_COMPOSITION_SAMPLES)
  def test_composition_with_no_op_event_matches_no_event(
      self, privacy_loss, counts
  ):
    samples = _PrivacyLossSamples(privacy_loss, counts)
    np.testing.assert_allclose(
        delta_calculation.delta_from_epsilon_and_samples(
            epsilon=3, samples=samples, other_event=dp_accounting.NoOpDpEvent()
        ),
        delta_calculation.delta_from_epsilon_and_samples(
            epsilon=3, samples=samples
        ),
    )

  @parameterized.parameters(*_COMPOSITION_SAMPLES)
  def test_composition_with_nonprivate_event_is_one(self, privacy_loss, counts):
    delta = delta_calculation.delta_from_epsilon_and_samples(
        epsilon=3,
        samples=_PrivacyLossSamples(privacy_loss, counts),
        other_event=dp_accounting.NonPrivateDpEvent(),
    )
    self.assertEqual(delta, 1.0)

  def test_composition_matches_per_sample_deltas(self):
    """Unsorted samples and counts match one-sample-at-a-time deltas."""
    rng = np.random.default_rng(1)
    privacy_loss = rng.normal(loc=1.0, scale=2.0, size=50)
    privacy_loss[10] = privacy_loss[3]  # Repeated losses.
    counts = rng.integers(1, 10, size=50)
    accountant = dp_accounting.pld.PLDAccountant().compose(
        dp_accounting.SelfComposedDpEvent(dp_accounting.GaussianDpEvent(1.5), 4)
    )
    epsilon = 0.5

    actual = delta_calculation.delta_from_epsilon_and_samples(
        epsilon,
        _PrivacyLossSamples(privacy_loss, counts),
        other_event=accountant,
    )

    expected = np.average(
        [accountant.get_delta(epsilon - loss) for loss in privacy_loss],
        weights=counts,
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12)

  def test_gaussian_mc_with_gaussian_pld(self):
    # Composing MC and PLD matches PLD alone.
    rng = np.random.default_rng(0)
    epsilon = 1.0
    # Samples from PLD for Gaussian mechanism with noise multiplier 1.0.
    samples = rng.normal(loc=0.5, size=100_000)
    other_event = dp_accounting.pld.PLDAccountant(
        value_discretization_interval=1e-2
    ).compose(dp_accounting.GaussianDpEvent(1.0))
    accountant = dp_accounting.pld.PLDAccountant(
        value_discretization_interval=1e-2
    )
    accountant.compose(dp_accounting.GaussianDpEvent(1 / (2**0.5)))
    delta_1 = delta_calculation.delta_from_epsilon_and_samples(
        epsilon, _PrivacyLossSamples(samples), other_event=other_event
    )
    delta_2 = accountant.get_delta(epsilon)
    self.assertAlmostEqual(delta_1, delta_2, places=3)


class PerformCalibrationFromSamplesTest(parameterized.TestCase):
  _FAILURE_DELTA = delta_calculation.get_base_delta(1000, target_delta=0.1)
  # At epsilon = 1 (see _calibrate), 1000 samples of privacy loss 1 have
  # empirical delta 0, which passes verification, and 1000 samples of privacy
  # loss 10 have empirical delta of nearly 1, which fails it.
  _PASS = _point_mass(1)
  _FAIL = _point_mass(10)

  def _calibrate(self, **kwargs):
    return delta_calculation.perform_calibration_from_samples(
        epsilon=1.0, delta=0.1, **kwargs
    )

  @parameterized.named_parameters(
      ('first_only_passes', [_PASS, _FAIL], (True, 0)),
      ('all_pass_picks_last', [_PASS, _PASS], (True, 1)),
      ('all_fail_returns_base_delta', [_FAIL, _FAIL], (False, _FAILURE_DELTA)),
      ('stops_at_first_failure', [_PASS, _FAIL, _PASS], (True, 0)),
  )
  def test_selects_last_passing_before_first_failure(
      self, positive_samples, expected_result
  ):
    self.assertEqual(
        self._calibrate(positive_samples=positive_samples), expected_result
    )

  def test_counts_match_repeated_samples(self):
    with_counts = self._calibrate(
        positive_samples=[
            self._PASS,
            _PrivacyLossSamples([1, 10], counts=[500, 500]),
        ]
    )
    self.assertEqual(with_counts, (True, 0))
    self.assertEqual(
        self._calibrate(
            positive_samples=[
                _PrivacyLossSamples([1] * 1000),
                _PrivacyLossSamples([1] * 500 + [10] * 500),
            ]
        ),
        with_counts,
    )

  @parameterized.named_parameters(
      ('negative_fails_at_1', [_PASS, _PASS], [_PASS, _FAIL], (True, 0)),
      ('positive_fails_at_1', [_PASS, _FAIL], [_PASS, _PASS], (True, 0)),
      (
          'negative_fails_at_0',
          [_PASS, _FAIL],
          [_FAIL, _FAIL],
          (False, _FAILURE_DELTA),
      ),
      (
          'each_index_fails_one_case',
          [_PASS, _FAIL],
          [_FAIL, _PASS],
          (False, _FAILURE_DELTA),
      ),
      (
          'none_entry_skips_negative_check',
          [_PASS, _PASS],
          [None, _PASS],
          (True, 1),
      ),
      (
          'none_entry_skips_negative_check_only_for_its_index',
          [_PASS, _PASS],
          [None, _FAIL],
          (True, 0),
      ),
  )
  def test_negative_samples_must_pass_too(
      self, positive_samples, negative_samples, expected_result
  ):
    self.assertEqual(
        self._calibrate(
            positive_samples=positive_samples,
            negative_samples=negative_samples,
        ),
        expected_result,
    )

  def test_base_delta_uses_minimum_number_of_samples(self):
    self.assertEqual(
        self._calibrate(
            positive_samples=[_point_mass(10, count=2000), self._FAIL]
        ),
        (False, self._FAILURE_DELTA),
    )

  def test_none_negative_entry_does_not_count_toward_minimum_samples(self):
    self.assertEqual(
        self._calibrate(
            positive_samples=[_point_mass(10, count=2000)] * 2,
            negative_samples=[None, _point_mass(1, count=2000)],
        ),
        (False, delta_calculation.get_base_delta(2000, target_delta=0.1)),
    )

  @parameterized.product(
      other_event=[
          dp_accounting.NoOpDpEvent(),
          dp_accounting.pld.PLDAccountant(),
      ],
      positive_samples=[[_PASS, _FAIL], [_PASS, _PASS], [_FAIL, _FAIL]],
  )
  def test_no_op_other_event_matches_no_event(
      self, other_event, positive_samples
  ):
    self.assertEqual(
        self._calibrate(
            positive_samples=positive_samples, other_event=other_event
        ),
        self._calibrate(positive_samples=positive_samples),
    )

  @parameterized.named_parameters(
      ('event', dp_accounting.NonPrivateDpEvent()),
      (
          'accountant',
          dp_accounting.pld.PLDAccountant().compose(
              dp_accounting.NonPrivateDpEvent()
          ),
      ),
  )
  def test_non_private_other_event_fails_everything(self, other_event):
    self.assertEqual(
        self._calibrate(
            positive_samples=[self._PASS] * 2, other_event=other_event
        ),
        (False, self._FAILURE_DELTA),
    )

  @parameterized.named_parameters(
      (
          'events',
          [dp_accounting.NoOpDpEvent(), dp_accounting.NonPrivateDpEvent()],
      ),
      (
          'accountants',
          [
              dp_accounting.pld.PLDAccountant(),
              dp_accounting.pld.PLDAccountant().compose(
                  dp_accounting.NonPrivateDpEvent()
              ),
          ],
      ),
  )
  def test_other_event_sequence_is_applied_index_by_index(self, other_events):
    self.assertEqual(
        self._calibrate(
            positive_samples=[self._PASS] * 2, other_event=other_events
        ),
        (True, 0),
    )

  def test_other_event_sequence_does_not_rescue_failing_samples(self):
    self.assertEqual(
        self._calibrate(
            positive_samples=[self._FAIL, self._PASS],
            other_event=[
                dp_accounting.NoOpDpEvent(),
                dp_accounting.NonPrivateDpEvent(),
            ],
        ),
        (False, self._FAILURE_DELTA),
    )

  def test_log_weights_apply_to_positive_samples(self):
    # Downweighting failing samples by exp(-20) makes them pass.
    downweighted = _point_mass(10, log_weight=-20)
    unit_weighted = _point_mass(10, log_weight=0)
    self.assertEqual(
        self._calibrate(positive_samples=[downweighted, unit_weighted]),
        (True, 0),
    )

  def test_log_weights_apply_to_negative_samples(self):
    # Downweighting failing samples by exp(-20) makes them pass.
    downweighted = _point_mass(10, log_weight=-20)
    unit_weighted = _point_mass(10, log_weight=0)
    self.assertEqual(
        self._calibrate(
            positive_samples=[self._PASS] * 2,
            negative_samples=[downweighted, unit_weighted],
        ),
        (True, 0),
    )

  @parameterized.named_parameters(('shared', [0.5, 0.5]), ('max', [0.2, 0.5]))
  def test_base_delta_uses_max_support_bound(self, support_bounds):
    self.assertEqual(
        self._calibrate(
            positive_samples=[
                _point_mass(10, support_bound=b) for b in support_bounds
            ]
        ),
        (
            False,
            delta_calculation.get_base_delta(
                1000, target_delta=0.1, support_bound=0.5
            ),
        ),
    )

  def test_accounts_per_verification(self):
    # 200 samples suffice with support bound 0.01 but not with support bound 1,
    # so this only passes because each verification uses its own bound.
    target_delta = 1e-3
    with self.assertRaises(ValueError):
      delta_calculation.get_base_delta(200, target_delta, 1.0)
    result = delta_calculation.perform_calibration_from_samples(
        epsilon=1.0,
        delta=target_delta,
        positive_samples=[
            _point_mass(1, count=200, support_bound=0.01),
            _point_mass(1, count=20_000),
        ],
    )
    self.assertEqual(result, (True, 1))

  def test_lazy_iterators_stop_at_first_failure(self):
    pos_evaluated = []
    neg_evaluated = []
    other_evaluated = []

    def pos_gen():
      for i, sample in enumerate([self._PASS, self._PASS, self._FAIL]):
        pos_evaluated.append(i)
        yield sample
      raise AssertionError('positive_samples evaluated past first failure')

    def neg_gen():
      for i, sample in enumerate([self._PASS, self._PASS]):
        neg_evaluated.append(i)
        yield sample
      raise AssertionError('negative_samples evaluated on failing positive')

    def other_gen():
      for i in range(3):
        other_evaluated.append(i)
        yield dp_accounting.NoOpDpEvent()
      raise AssertionError('other_event evaluated past first failure')

    result = self._calibrate(
        positive_samples=pos_gen(),
        negative_samples=neg_gen(),
        other_event=other_gen(),
        base_delta=self._FAILURE_DELTA,
    )
    self.assertEqual(result, (True, 1))
    self.assertEqual(pos_evaluated, [0, 1, 2])
    self.assertEqual(neg_evaluated, [0, 1])
    self.assertEqual(other_evaluated, [0, 1, 2])

  def test_tee_paired_iterator_evaluates_once_per_reached_candidate(self):
    evaluated = []

    def pair_gen():
      pairs = [
          (self._PASS, self._PASS),
          (self._PASS, self._FAIL),
      ]
      for i, pair in enumerate(pairs):
        evaluated.append(i)
        yield pair
      raise AssertionError('pair_gen evaluated past first failure')

    pos_pairs, neg_pairs = itertools.tee(pair_gen(), 2)
    result = self._calibrate(
        positive_samples=(pos for pos, _ in pos_pairs),
        negative_samples=(neg for _, neg in neg_pairs),
        base_delta=self._FAILURE_DELTA,
    )
    self.assertEqual(result, (True, 0))
    self.assertEqual(evaluated, [0, 1])

  def test_sequence_samples_with_lazy_other_event_infers_base_delta(self):
    result = self._calibrate(
        positive_samples=[self._PASS, self._PASS],
        other_event=iter([
            dp_accounting.NoOpDpEvent(),
            dp_accounting.NonPrivateDpEvent(),
        ]),
    )
    self.assertEqual(result, (True, 0))

  def test_lazy_iterator_with_varying_bounds_and_explicit_base_delta(self):
    target_delta = 1e-3
    support_bounds = [0.01, 0.1, 1.0]
    base_delta = target_delta / 2
    counts = delta_calculation.minimum_samples_per_verification(
        base_delta, target_delta, support_bounds
    )
    evaluated = []

    def pos_gen():
      losses = [1, 10]
      for i, loss in enumerate(losses):
        evaluated.append(i)
        yield _point_mass(
            loss, count=int(counts[i]), support_bound=support_bounds[i]
        )
      raise AssertionError('evaluated past failing candidate')

    result = delta_calculation.perform_calibration_from_samples(
        epsilon=1.0,
        delta=target_delta,
        positive_samples=pos_gen(),
        base_delta=base_delta,
    )
    self.assertEqual(result, (True, 0))
    self.assertEqual(evaluated, [0, 1])

  def test_explicit_base_delta_returned_on_first_candidate_failure(self):
    explicit_base_delta = 0.02
    result = self._calibrate(
        positive_samples=iter([self._FAIL]),
        base_delta=explicit_base_delta,
    )
    self.assertEqual(result, (False, explicit_base_delta))

  @parameterized.named_parameters(
      ('later_sample_passes', 1),
      ('later_sample_fails', 10),
  )
  def test_lazy_iterator_raises_when_later_support_bound_invalidates_earlier(
      self, later_privacy_loss
  ):
    # Each element is individually sized to meet target_delta at base_delta, but
    # introducing support_bound=1.0 on element 1 raises max_support_bound and
    # invalidates element 0's smaller sample count jointly.
    target_delta = 1e-3
    base_delta = target_delta / 2
    n0 = delta_calculation.minimum_samples_to_calibrate(
        base_delta, target_delta, support_bound=0.01
    )
    n1 = delta_calculation.minimum_samples_to_calibrate(
        base_delta, target_delta, support_bound=1.0
    )
    self.assertLessEqual(
        delta_calculation.get_overall_delta(n0, base_delta, 0.01), target_delta
    )
    self.assertLessEqual(
        delta_calculation.get_overall_delta(n1, base_delta, 1.0), target_delta
    )
    with self.assertRaisesRegex(ValueError, 'base_delta=.*too large'):
      delta_calculation.perform_calibration_from_samples(
          epsilon=1.0,
          delta=target_delta,
          positive_samples=iter([
              _point_mass(1, count=n0, support_bound=0.01),
              _point_mass(later_privacy_loss, count=n1, support_bound=1.0),
          ]),
          base_delta=base_delta,
      )

  def test_sequence_with_explicit_base_delta_validates_unreached_support_bound(
      self,
  ):
    # Index 0 already fails empirically, so index 1 would not be reached in the
    # loop, but its larger support_bound still invalidates base_delta eagerly.
    target_delta = 1e-3
    base_delta = target_delta / 2
    n0 = delta_calculation.minimum_samples_to_calibrate(
        base_delta, target_delta, support_bound=0.01
    )
    n1 = delta_calculation.minimum_samples_to_calibrate(
        base_delta, target_delta, support_bound=1.0
    )
    with self.assertRaisesRegex(ValueError, 'base_delta=.*too large'):
      delta_calculation.perform_calibration_from_samples(
          epsilon=1.0,
          delta=target_delta,
          positive_samples=[
              _point_mass(10, count=n0, support_bound=0.01),
              _point_mass(1, count=n1, support_bound=1.0),
          ],
          base_delta=base_delta,
      )

  @parameterized.named_parameters(
      ('empty_sequence', lambda: dict(positive_samples=[])),
      (
          'empty_iterator',
          lambda: dict(
              positive_samples=iter([]),
              base_delta=PerformCalibrationFromSamplesTest._FAILURE_DELTA,
          ),
      ),
      ('empty_negative_sequence', lambda: dict(negative_samples=[])),
      (
          'empty_negative_iterator',
          lambda: dict(
              negative_samples=iter([]),
              base_delta=PerformCalibrationFromSamplesTest._FAILURE_DELTA,
          ),
      ),
      ('empty_other_event_sequence', lambda: dict(other_event=[])),
      ('empty_other_event_iterator', lambda: dict(other_event=iter([]))),
      (
          'negative_samples_length',
          lambda: dict(negative_samples=[_point_mass(1)]),
      ),
      (
          'longer_negative_sequence',
          lambda: dict(negative_samples=[_point_mass(1)] * 3),
      ),
      (
          'shorter_negative_iterator',
          lambda: dict(
              positive_samples=iter([_point_mass(1)] * 2),
              negative_samples=iter([_point_mass(1)]),
              base_delta=PerformCalibrationFromSamplesTest._FAILURE_DELTA,
          ),
      ),
      (
          'longer_negative_iterator',
          lambda: dict(
              positive_samples=iter([_point_mass(1)]),
              negative_samples=iter([_point_mass(1)] * 2),
              base_delta=PerformCalibrationFromSamplesTest._FAILURE_DELTA,
          ),
      ),
      (
          'longer_negative_iterator_trailing_none',
          lambda: dict(
              positive_samples=iter([_point_mass(1)]),
              negative_samples=iter([_point_mass(1), None]),
              base_delta=PerformCalibrationFromSamplesTest._FAILURE_DELTA,
          ),
      ),
      (
          'shorter_other_event_sequence',
          lambda: dict(other_event=[dp_accounting.NoOpDpEvent()]),
      ),
      (
          'longer_other_event_sequence',
          lambda: dict(other_event=[dp_accounting.NoOpDpEvent()] * 3),
      ),
      (
          'shorter_other_event_iterator',
          lambda: dict(other_event=iter([dp_accounting.NoOpDpEvent()])),
      ),
      (
          'longer_other_event_iterator',
          lambda: dict(other_event=iter([dp_accounting.NoOpDpEvent()] * 3)),
      ),
      (
          'non_sequence_positive_without_base_delta',
          lambda: dict(positive_samples=iter([_point_mass(1)])),
      ),
      (
          'non_sequence_negative_without_base_delta',
          lambda: dict(negative_samples=iter([_point_mass(1)] * 2)),
      ),
      ('base_delta_non_positive', lambda: dict(base_delta=0.0)),
      ('base_delta_at_least_delta', lambda: dict(base_delta=0.1)),
      ('base_delta_too_large_for_samples', lambda: dict(base_delta=0.099)),
      (
          'support_bound_greater_than_one',
          lambda: dict(
              positive_samples=[_point_mass(1, support_bound=1.5)] * 2
          ),
      ),
      (
          'log_weights_with_other_event',
          lambda: dict(
              positive_samples=[_point_mass(1, log_weight=0.0)] * 2,
              other_event=dp_accounting.NoOpDpEvent(),
          ),
      ),
  )
  def test_raises(self, make_kwargs):
    with self.assertRaises(ValueError):
      self._calibrate(**{'positive_samples': [self._PASS] * 2, **make_kwargs()})

  @parameterized.named_parameters(
      ('first_only_passes', [_PASS, _FAIL], None, None),
      ('all_pass_with_none_neg', [_PASS, _PASS], [None, _PASS], None),
      ('all_fail', [_FAIL, _FAIL], [_PASS, _PASS], None),
      (
          'negative_fails',
          [_PASS, _PASS],
          [_PASS, _FAIL],
          dp_accounting.NoOpDpEvent(),
      ),
      (
          'other_event_iterable_fails',
          [_PASS, _PASS],
          None,
          [dp_accounting.NoOpDpEvent(), dp_accounting.NonPrivateDpEvent()],
      ),
  )
  def test_iterable_matches_sequence_output(
      self, positive_samples, negative_samples, other_event
  ):
    seq_result = self._calibrate(
        positive_samples=positive_samples,
        negative_samples=negative_samples,
        other_event=other_event,
    )
    iter_result = self._calibrate(
        positive_samples=iter(positive_samples),
        negative_samples=(
            iter(negative_samples) if negative_samples is not None else None
        ),
        other_event=(
            iter(other_event) if isinstance(other_event, list) else other_event
        ),
        base_delta=self._FAILURE_DELTA,
    )
    self.assertEqual(iter_result, seq_result)


if __name__ == '__main__':
  absltest.main()
