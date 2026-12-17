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

"""Tests for Monte Carlo discretized privacy-loss sample accumulation."""

from absl.testing import absltest
from absl.testing import parameterized
import dp_accounting
import jax
import jax.numpy as jnp
from jax_privacy import batch_selection
from jax_privacy.experimental.monte_carlo import delta_calculation
from jax_privacy.experimental.monte_carlo import jax_privacy_loss_samples
import numpy as np
import scipy.stats

jax.config.update('jax_enable_x64', True)
jax.config.update('jax_num_cpu_devices', 2)

_C_COL = np.array([0.5, 0.25], dtype=np.float64)
_SIGMA = 1.0

_STRATEGIES = [
    batch_selection.MinSepRandomAllocation(2, 12, 3),
    batch_selection.MinSepRandomAllocation(2, 12, 3, random_rotation=True),
    batch_selection.MinSepRandomAllocation(2, 12, 3, sampling_prob=0.5),
    batch_selection.RandomAllocationSampling(2, 12, 3),
    batch_selection.RandomAllocationSampling(2, 12, 3, sampling_prob=0.5),
]


class JaxPrivacyLossSamplesTest(parameterized.TestCase):

  @parameterized.parameters(
      batch_selection.MinSepRandomAllocation(1, 1, 1),
      batch_selection.RandomAllocationSampling(1, 1, 1),
  )
  def test_matches_gaussian_bin_probabilities(self, strategy):
    # With T=1, K=1, and c_col=[1.0], both L(y) (y ~ P) and -L(y) (y ~ Q) follow
    # N(mu, 2*mu) with mu = 1/(2*sigma^2). A 5-point grid over [-0.5, 1.5] puts
    # ~11-19% mass in every bin (lower clamp, interior bins, and +inf overflow).
    sigma = 1.0
    num_samples = 200_000
    grid_lo, grid_hi, grid_size = -0.5, 1.5, 5
    pos, neg = jax_privacy_loss_samples.privacy_loss_samples(
        strategy,
        sigma,
        np.array([1.0]),
        jax.random.PRNGKey(0),
        num_samples=num_samples,
        microbatch_size=2000,
        grid_lo=grid_lo,
        grid_hi=grid_hi,
        grid_size=grid_size,
    )
    mu = 1.0 / (2.0 * sigma**2)
    finite_grid = np.linspace(grid_lo, grid_hi, grid_size)
    cdf = scipy.stats.norm.cdf(finite_grid, loc=mu, scale=np.sqrt(2.0 * mu))
    expected_probs = np.diff(np.r_[0.0, cdf, 1.0])
    expected_grid = np.r_[finite_grid, np.inf]
    for samples in (pos, neg):
      self.assertEqual(samples.num_samples, num_samples)
      np.testing.assert_array_equal(samples.privacy_loss, expected_grid)
      np.testing.assert_allclose(
          samples.counts / num_samples, expected_probs, atol=0.01
      )

  @parameterized.parameters(*_STRATEGIES)
  def test_change_of_measure_identity(self, strategy):
    # For any dominating pair (P, Q), E_P[exp(-L)] = 1 and E_Q[exp(L)] = 1; this
    # fails if the pattern sampler and privacy-loss scorer do not match.
    num_samples = 10_000
    pos, neg = jax_privacy_loss_samples.privacy_loss_samples(
        strategy,
        _SIGMA,
        _C_COL,
        jax.random.PRNGKey(42),
        num_samples=num_samples,
        microbatch_size=1000,
    )
    for samples in (pos, neg):
      self.assertEqual(samples.num_samples, num_samples)
      self.assertTrue(np.all(samples.counts > 0))
      mean_exp_neg_loss = np.average(
          np.exp(-samples.privacy_loss), weights=samples.counts
      )
      self.assertAlmostEqual(mean_exp_neg_loss, 1.0, delta=0.03)

  def test_microbatch_invariance_and_rounding(self):
    strategy = _STRATEGIES[0]
    kwargs = dict(num_samples=256, grid_lo=-30.0, grid_hi=30.0, grid_size=601)
    ref_pos, ref_neg = jax_privacy_loss_samples.privacy_loss_samples(
        strategy, _SIGMA, _C_COL, jax.random.PRNGKey(7), **kwargs
    )
    for microbatch_size in (64, 256):
      pos, neg = jax_privacy_loss_samples.privacy_loss_samples(
          strategy,
          _SIGMA,
          _C_COL,
          jax.random.PRNGKey(7),
          microbatch_size=microbatch_size,
          **kwargs,
      )
      np.testing.assert_array_equal(pos.privacy_loss, ref_pos.privacy_loss)
      np.testing.assert_array_equal(pos.counts, ref_pos.counts)
      np.testing.assert_array_equal(neg.privacy_loss, ref_neg.privacy_loss)
      np.testing.assert_array_equal(neg.counts, ref_neg.counts)

    # Non-dividing num_samples rounds up to a whole multiple of microbatch_size,
    # and microbatch_size rounds up to a multiple of jax.device_count() (2).
    for call_kwargs, expected in (
        (dict(num_samples=100, microbatch_size=64), 128),
        (dict(num_samples=5, microbatch_size=3), 8),
        (dict(num_samples=1), 2),
    ):
      pos, neg = jax_privacy_loss_samples.privacy_loss_samples(
          strategy,
          _SIGMA,
          _C_COL,
          jax.random.PRNGKey(7),
          **(kwargs | call_kwargs),
      )
      self.assertEqual(pos.num_samples, expected)
      self.assertEqual(neg.num_samples, expected)

  @parameterized.parameters(*_STRATEGIES)
  def test_sharded_matches_single_device(self, strategy):
    self.assertEqual(jax.device_count(), 2)
    kwargs = dict(num_samples=64, grid_lo=-30.0, grid_hi=30.0, grid_size=601)
    key = jax.random.key(11)
    pos, neg = jax_privacy_loss_samples.privacy_loss_samples(
        strategy, _SIGMA, jnp.asarray(_C_COL), key, microbatch_size=16, **kwargs
    )
    single_device = jax.devices()[:1]
    with (
        absltest.mock.patch.object(jax, 'devices', return_value=single_device),
        absltest.mock.patch.object(jax, 'device_count', return_value=1),
    ):
      ref_pos, ref_neg = jax_privacy_loss_samples.privacy_loss_samples(
          strategy, _SIGMA, _C_COL, key, microbatch_size=64, **kwargs
      )
    np.testing.assert_array_equal(pos.privacy_loss, ref_pos.privacy_loss)
    np.testing.assert_array_equal(pos.counts, ref_pos.counts)
    np.testing.assert_array_equal(neg.privacy_loss, ref_neg.privacy_loss)
    np.testing.assert_array_equal(neg.counts, ref_neg.counts)

  def test_sharded_hlo_uses_all_reduce_without_all_gather(self):
    grid = np.r_[np.linspace(-30.0, 30.0, 601), np.inf]
    hlo = (
        jax_privacy_loss_samples._sample_losses_and_bin.lower(
            _STRATEGIES[0],
            _SIGMA,
            _C_COL,
            grid,
            jax.random.key(0),
            num_samples=64,
            microbatch_size=16,
        )
        .compile()
        .as_text()
    )
    self.assertIn('all-reduce(', hlo)
    self.assertNotIn('all-gather(', hlo)

  @parameterized.parameters(
      dict(num_samples=0),
      dict(microbatch_size=0),
      dict(grid_size=0),
      dict(strategy=batch_selection.CyclicPoissonSampling(0.5, 12)),
  )
  def test_invalid_inputs_raise(self, **kwargs):
    defaults = dict(
        strategy=_STRATEGIES[0],
        noise_multiplier=_SIGMA,
        c_col=_C_COL,
        key=jax.random.PRNGKey(9),
        num_samples=100,
    )
    with self.assertRaises(ValueError):
      jax_privacy_loss_samples.privacy_loss_samples(**(defaults | kwargs))


class CalibrateNoiseMultiplierTest(parameterized.TestCase):

  def _calibrate(self, **kwargs):
    # Reuse (MinSepRandomAllocation(1, 1, 1), microbatch_size=2000, grid_size=5)
    # from test_matches_gaussian_bin_probabilities to hit the XLA JIT cache.
    # At epsilon=2.0 on this grid, noise multipliers >= 4.0 have empirical
    # delta 0 and <= 0.1 have empirical delta 1.
    defaults = dict(
        epsilon=2.0,
        delta=0.1,
        strategy=batch_selection.MinSepRandomAllocation(1, 1, 1),
        noise_multipliers=[5.0, 4.0, 0.1, 0.05],
        c_col=np.array([1.0]),
        key=jax.random.PRNGKey(0),
        num_samples=2000,
        microbatch_size=2000,
        grid_lo=-0.5,
        grid_hi=3.5,
        grid_size=5,
    )
    return jax_privacy_loss_samples.calibrate_noise_multiplier(
        **(defaults | kwargs)
    )

  @parameterized.named_parameters(
      ('stops_at_first_failure', [5.0, 4.0, 0.1, 0.05], 4.0, 3),
      ('array_with_ties_all_pass', np.array([5.0, 5.0, 4.0]), 4.0, 3),
  )
  def test_lazily_evaluates_once_per_reached_candidate(
      self, noise_multipliers, expected_nm, expected_calls
  ):
    with absltest.mock.patch.object(
        jax_privacy_loss_samples,
        'privacy_loss_samples',
        wraps=jax_privacy_loss_samples.privacy_loss_samples,
        autospec=True,
    ) as spy:
      passes, best_nm = self._calibrate(noise_multipliers=noise_multipliers)
    self.assertTrue(passes)
    self.assertEqual(best_nm, expected_nm)
    self.assertEqual(spy.call_count, expected_calls)
    keys = [np.asarray(call.args[3]).tobytes() for call in spy.call_args_list]
    self.assertLen(set(keys), expected_calls)

  def test_first_candidate_fails_returns_base_delta_without_continuing(self):
    with absltest.mock.patch.object(
        jax_privacy_loss_samples,
        'privacy_loss_samples',
        wraps=jax_privacy_loss_samples.privacy_loss_samples,
        autospec=True,
    ) as spy:
      passes, fallback_delta = self._calibrate(noise_multipliers=[0.1, 0.05])
    self.assertFalse(passes)
    self.assertAlmostEqual(
        fallback_delta,
        delta_calculation.get_base_delta(2000, target_delta=0.1),
    )
    self.assertEqual(spy.call_count, 1)

  def test_rounds_num_samples_before_computing_base_delta(self):
    # 3000 with microbatch_size=2000 rounds up to 4000 (two full microbatches).
    with absltest.mock.patch.object(
        jax_privacy_loss_samples,
        'privacy_loss_samples',
        wraps=jax_privacy_loss_samples.privacy_loss_samples,
        autospec=True,
    ) as spy:
      passes, fallback_delta = self._calibrate(
          noise_multipliers=[0.1], num_samples=3000, microbatch_size=2000
      )
    self.assertFalse(passes)
    self.assertAlmostEqual(
        fallback_delta,
        delta_calculation.get_base_delta(4000, target_delta=0.1),
    )
    self.assertEqual(spy.call_args.kwargs['num_samples'], 4000)
    self.assertEqual(spy.call_args.kwargs['microbatch_size'], 2000)

  def test_forwards_other_event(self):
    with absltest.mock.patch.object(
        jax_privacy_loss_samples,
        'privacy_loss_samples',
        wraps=jax_privacy_loss_samples.privacy_loss_samples,
        autospec=True,
    ) as spy:
      passes, _ = self._calibrate(
          noise_multipliers=[5.0, 4.0],
          other_event=dp_accounting.NonPrivateDpEvent(),
      )
    self.assertFalse(passes)
    self.assertEqual(spy.call_count, 1)

    passes, best_nm = self._calibrate(
        noise_multipliers=[5.0, 4.0],
        other_event=[
            dp_accounting.NoOpDpEvent(),
            dp_accounting.NonPrivateDpEvent(),
        ],
    )
    self.assertTrue(passes)
    self.assertEqual(best_nm, 5.0)

  @parameterized.named_parameters(
      ('non_positive_num_samples', dict(num_samples=0)),
      ('non_positive_microbatch_size', dict(microbatch_size=0)),
      ('non_positive_grid_size', dict(grid_size=0)),
      ('num_samples_too_small_for_delta', dict(num_samples=10, delta=1e-5)),
      ('empty_noise_multipliers', dict(noise_multipliers=[])),
      ('non_1d_noise_multipliers', dict(noise_multipliers=[[2.0, 1.0]])),
      ('increasing_sequence', dict(noise_multipliers=[0.3, 1.0])),
      ('increasing_array', dict(noise_multipliers=np.array([0.3, 1.0]))),
      ('nan_noise_multiplier', dict(noise_multipliers=[1.0, np.nan])),
      ('infinite_noise_multiplier', dict(noise_multipliers=[np.inf, 1.0])),
      ('non_positive_noise_multiplier', dict(noise_multipliers=[1.0, 0.0])),
      ('negative_epsilon', dict(epsilon=-0.1)),
      ('invalid_delta', dict(delta=0.0)),
      (
          'unsupported_strategy',
          dict(strategy=batch_selection.CyclicPoissonSampling(0.5, 12)),
      ),
      (
          'other_event_sequence_length_mismatch',
          dict(other_event=[dp_accounting.NoOpDpEvent()]),
      ),
      ('empty_other_event_sequence', dict(other_event=[])),
  )
  def test_invalid_inputs_fail_before_sampling(self, kwargs):
    with absltest.mock.patch.object(
        jax_privacy_loss_samples, 'privacy_loss_samples', autospec=True
    ) as mock_pls:
      with self.assertRaises(ValueError):
        self._calibrate(**kwargs)
    mock_pls.assert_not_called()


if __name__ == '__main__':
  absltest.main()
