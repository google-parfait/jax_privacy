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

import dataclasses
import itertools
import math

from absl.testing import absltest
from absl.testing import parameterized
import dp_accounting
import jax
import jax.numpy as jnp
from jax_privacy import batch_selection
from jax_privacy import execution_plan
import numpy as np
import optax

BandMFConfig = execution_plan.BandMFConfig
SamplingStrategy = execution_plan.SamplingStrategy


def _blt_sensitivity(config: execution_plan.BLTConfig) -> float:
  """Returns the min-sep sensitivity of the config's float64 strategy matrix."""
  return execution_plan._blt_sensitivity(
      config.iterations, config.min_sep, config.buf_decay, config.output_scale
  )


# pylint: disable=g-bad-todo
# TODO: Improve test coverage, including correctness of the
# privacy guarantees.
class ExecutionPlanTest(parameterized.TestCase):

  @parameterized.parameters(
      {"strategy": np.array([])},
      {"truncated_batch_size": 5, "num_examples": None},
      {"normalize_by": 0},
      {"normalize_by": -1.0},
      {"normalize_by": float("nan")},
      {"normalize_by": float("inf")},
  )
  def test_bandmf_validation(self, **kwargs):
    default_kwargs = {
        "strategy": np.linspace(1, 0, 10),
        "iterations": 20,
        "expected_participations": 2,
        "noise_multiplier": 1.0,
    }
    default_kwargs.update(kwargs)
    with self.assertRaises(ValueError):
      BandMFConfig(**default_kwargs)

  @parameterized.parameters(
      {
          "noise_multiplier": 1.0,
      },
      {
          "noise_multiplier": 1.0,
          "truncated_batch_size": 5,
          "num_examples": 10,
      },
  )
  def test_bandmf_execution_plan_creation(self, **privacy_kwargs):
    iterations = 20
    config = BandMFConfig.default(
        num_bands=10,
        iterations=iterations,
        expected_participations=iterations / 10,
        **privacy_kwargs,
    )

    plan = config.make()

    self.assertIsInstance(plan, execution_plan.DPExecutionPlan)
    self.assertIsInstance(
        plan.batch_selection_strategy, batch_selection.CyclicPoissonSampling
    )
    self.assertEqual(plan.batch_selection_strategy.sampling_prob, 1.0)
    self.assertIsInstance(
        plan.noise_addition_transform,
        optax.GradientTransformation,
    )
    self.assertLen(
        list(plan.batch_selection_strategy.batch_iterator(100)), iterations
    )

    self.assertIsInstance(plan.dp_event, dp_accounting.DpEvent)
    batch_gen = plan.batch_selection_strategy.batch_iterator(100, rng=0)
    self.assertIsInstance(next(batch_gen), np.ndarray)

  def test_bandmf_calibrate(self):
    config = BandMFConfig.default(
        num_bands=10,
        iterations=20,
        expected_participations=2,
    ).calibrate(epsilon=1.0, delta=1e-06)

    self.assertIsNotNone(config.noise_multiplier)
    self.assertGreater(config.noise_multiplier, 0)
    plan = config.make()
    self.assertIsInstance(plan, execution_plan.DPExecutionPlan)
    self.assertIsInstance(plan.dp_event, dp_accounting.DpEvent)

  def test_uncalibrated_make_raises_error(self):
    config = BandMFConfig.default(
        num_bands=10,
        iterations=20,
        expected_participations=2,
    )
    with self.assertRaises(ValueError):
      config.make()

  def test_make_with_default_performance_flags(self):
    config = BandMFConfig.default(
        num_bands=10,
        iterations=20,
        expected_participations=2,
        noise_multiplier=1.0,
    )
    plan = config.make()
    self.assertIsInstance(plan, execution_plan.DPExecutionPlan)
    _, buffers = plan.noise_addition_transform.init(
        np.zeros(4, dtype=np.float32)
    )
    self.assertEqual(buffers.dtype, np.float32)

  def test_make_with_custom_performance_flags(self):
    config = BandMFConfig.default(
        num_bands=10,
        iterations=20,
        expected_participations=2,
        noise_multiplier=1.0,
    )
    flags = execution_plan.PerformanceFlags(
        dtype=np.float64,
        microbatch_size=4,
    )
    plan = config.make(flags, rng=42)
    self.assertIsInstance(plan, execution_plan.DPExecutionPlan)

  def test_make_rng_takes_precedence(self):
    config = BandMFConfig.default(
        num_bands=2,
        iterations=4,
        expected_participations=1,
        noise_multiplier=1.0,
    )
    grad = np.zeros(4, dtype=np.float32)

    def first_step_noise(plan):
      state = plan.noise_addition_transform.init(grad)
      noisy, _ = plan.noise_addition_transform.update(grad, state)
      return noisy

    with self.assertLogs(level="WARNING"):
      flags = execution_plan.PerformanceFlags(noise_seed=7)
    np.testing.assert_allclose(
        first_step_noise(config.make(flags)),
        first_step_noise(config.make(rng=7)),
    )
    np.testing.assert_allclose(
        first_step_noise(config.make(flags, rng=42)),
        first_step_noise(config.make(rng=42)),
    )
    np.testing.assert_allclose(
        first_step_noise(config.make(rng=np.random.default_rng(42))),
        first_step_noise(config.make(rng=np.random.default_rng(42))),
    )
    with self.assertLogs(level="WARNING"):
      deprecated_noise = first_step_noise(config.make(flags, noise_seed=42))
      execution_plan.NonPrivateConfig(iterations=1, batch_size=1).make(
          noise_seed=42
      )
    np.testing.assert_allclose(
        deprecated_noise, first_step_noise(config.make(rng=42))
    )
    self.assertFalse(
        np.allclose(
            first_step_noise(config.make(flags, rng=42)),
            first_step_noise(config.make(rng=7)),
        )
    )

  def test_rmse_invariant_to_strategy_scale(self):
    # Scaling the strategy scales the noise stddev up and the noising matrix
    # down, leaving the mechanism (and hence its rmse) unchanged.
    config = BandMFConfig(
        iterations=8,
        expected_participations=2,
        strategy=np.array([1.0, 0.5, 0.2]),
        noise_multiplier=1.0,
        column_normalize=False,
    )
    scaled = dataclasses.replace(
        config, strategy=2 * np.asarray(config.strategy)
    )
    self.assertAlmostEqual(scaled._max_column_norm, 2 * config._max_column_norm)
    self.assertAlmostEqual(config.rmse, scaled.rmse, places=6)

  def test_rmse_raises_on_column_normalize(self):
    config = BandMFConfig(
        iterations=8,
        expected_participations=2,
        strategy=np.array([1.0, 0.5, 0.2]),
        noise_multiplier=1.0,
        column_normalize=True,
    )
    self.assertEqual(config._max_column_norm, 1.0)
    with self.assertRaises(NotImplementedError):
      _ = config.rmse

  def test_rmse_requires_calibration(self):
    config = BandMFConfig.default(
        num_bands=1,
        iterations=10,
        expected_participations=10,
    )
    with self.assertRaises(ValueError):
      _ = config.rmse

  def test_rmse_decreases_with_participations(self):
    config1 = BandMFConfig.default(
        num_bands=2,
        iterations=16,
        expected_participations=4,
    ).calibrate(epsilon=1.0, delta=1e-06)
    config2 = BandMFConfig.default(
        num_bands=2,
        iterations=16,
        expected_participations=2,
    ).calibrate(epsilon=1.0, delta=1e-06)
    self.assertLess(config1.rmse, config2.rmse)

  def test_non_private_config(self):
    """Tests that NonPrivateConfig creates a valid non-private plan."""
    iterations = 20
    batch_size = 5
    config = execution_plan.NonPrivateConfig(
        iterations=iterations,
        batch_size=batch_size,
    )
    plan = config.make()

    self.assertIsInstance(plan, execution_plan.DPExecutionPlan)
    self.assertIsInstance(
        plan.batch_selection_strategy, batch_selection.FixedBatchSampling
    )
    self.assertEqual(plan.batch_selection_strategy.batch_size, batch_size)
    self.assertEqual(plan.batch_selection_strategy.iterations, iterations)
    self.assertIsInstance(
        plan.noise_addition_transform, optax.GradientTransformation
    )
    self.assertIsInstance(plan.dp_event, dp_accounting.DpEvent)

    # Verify that the privatizer acts as identity (no-op)
    dummy_grads = {"w": np.ones((2, 2))}
    opt_state = plan.noise_addition_transform.init(dummy_grads)
    updates, _ = plan.noise_addition_transform.update(dummy_grads, opt_state)
    np.testing.assert_equal(updates, dummy_grads)

  @parameterized.product(
      sampling_strategy=[
          SamplingStrategy.CYCLIC_RANDOM_ALLOCATION,
          SamplingStrategy.MIN_SEP_POISSON,
          SamplingStrategy.MIN_SEP_RANDOM_ALLOCATION,
      ],
      kwargs=[
          {"expected_participations": 11},
          {"truncated_batch_size": 5, "num_examples": 100},
          {"num_examples": 100},
      ],
  )
  def test_non_cyclic_poisson_validation(self, sampling_strategy, kwargs):
    defaults = {
        "strategy": np.linspace(1, 0, 2),
        "iterations": 20,
        "expected_participations": 2,
        "noise_multiplier": 1.0,
        "sampling_strategy": sampling_strategy,
    }
    with self.assertRaises(ValueError):
      BandMFConfig(**(defaults | kwargs))

  @parameterized.parameters(
      {"num_bands": 1, "iterations": 20, "expected_participations": 4},
      {"num_bands": 4, "iterations": 20, "expected_participations": 5},
      # iterations is not a multiple of num_bands.
      {"num_bands": 3, "iterations": 20, "expected_participations": 7},
  )
  def test_random_allocation_execution_plan_creation(
      self, num_bands, iterations, expected_participations
  ):
    config = BandMFConfig.default(
        num_bands=num_bands,
        iterations=iterations,
        expected_participations=expected_participations,
        noise_multiplier=1.5,
        sampling_strategy=SamplingStrategy.CYCLIC_RANDOM_ALLOCATION,
    )
    plan = config.make()

    self.assertIsInstance(plan, execution_plan.DPExecutionPlan)
    strategy = plan.batch_selection_strategy
    self.assertIsInstance(strategy, batch_selection.RandomAllocationSampling)
    self.assertEqual(strategy.total_participations, expected_participations)
    self.assertEqual(strategy.iterations, iterations)
    self.assertEqual(strategy.cycle_length, num_bands)
    self.assertLen(list(strategy.batch_iterator(100)), iterations)

    self.assertIsInstance(
        plan.dp_event, dp_accounting.dp_event.RandomAllocationDpEvent
    )
    self.assertEqual(plan.dp_event.num_selected, expected_participations)
    self.assertEqual(plan.dp_event.num_steps, math.ceil(iterations / num_bands))
    self.assertEqual(
        plan.neighboring_relation,
        dp_accounting.NeighboringRelation.ADD_OR_REMOVE_ONE,
    )

  def test_random_allocation_uncalibrated_raises(self):
    config = BandMFConfig.default(
        num_bands=1,
        iterations=10,
        expected_participations=2,
        sampling_strategy=SamplingStrategy.CYCLIC_RANDOM_ALLOCATION,
    )
    with self.assertRaises(ValueError):
      config.make()

  def test_random_allocation_calibrate(self):
    accountant_fn = lambda rel: dp_accounting.pld.PLDAccountant(
        neighboring_relation=rel, value_discretization_interval=1e-2
    )
    config = BandMFConfig.default(
        num_bands=1,
        iterations=5,
        expected_participations=1,
        sampling_strategy=SamplingStrategy.CYCLIC_RANDOM_ALLOCATION,
    ).calibrate(
        epsilon=1.0,
        delta=1e-03,
        tol=1e-2,
        accountant_fn=accountant_fn,
    )

    self.assertIsNotNone(config.noise_multiplier)
    self.assertGreater(config.noise_multiplier, 0)
    plan = config.make()
    self.assertIsInstance(plan, execution_plan.DPExecutionPlan)
    self.assertIsInstance(
        plan.dp_event, dp_accounting.dp_event.RandomAllocationDpEvent
    )

  @parameterized.parameters(
      (SamplingStrategy.CYCLIC_POISSON, 2.0),
      (SamplingStrategy.MIN_SEP_POISSON, 0.0),
      (SamplingStrategy.MIN_SEP_POISSON, 2.0),
      (SamplingStrategy.MIN_SEP_POISSON, 5.0),
      (SamplingStrategy.MIN_SEP_RANDOM_ALLOCATION, 0.0),
      (SamplingStrategy.MIN_SEP_RANDOM_ALLOCATION, 2.5),
      (SamplingStrategy.CYCLIC_RANDOM_ALLOCATION, 0.5),
      (SamplingStrategy.CYCLIC_RANDOM_ALLOCATION, 2.5),
  )
  def test_sampling_strategies(self, strategy, expected_participations):
    config = BandMFConfig.default(
        num_bands=2,
        iterations=10,
        expected_participations=expected_participations,
        sampling_strategy=strategy,
    )
    self.assertIsInstance(
        config.batch_selection_strategy, batch_selection.BatchSelectionStrategy
    )
    batches = list(config.batch_selection_strategy.batch_iterator(20, rng=0))
    self.assertLen(batches, 10)
    plan = dataclasses.replace(config, noise_multiplier=1.0).make()
    self.assertEqual(
        plan.batch_selection_strategy, config.batch_selection_strategy
    )
    if strategy != SamplingStrategy.CYCLIC_POISSON:
      self.assertIsInstance(plan.dp_event, dp_accounting.UnsupportedDpEvent)
      with self.assertRaises(dp_accounting.UnsupportedEventError):
        config.calibrate(epsilon=1.0, delta=1e-5)

  def test_poisson_is_the_default_sampling_strategy(self):
    config = BandMFConfig.default(
        num_bands=2,
        iterations=20,
        expected_participations=2,
        noise_multiplier=1.0,
    )
    self.assertEqual(config.sampling_strategy, SamplingStrategy.CYCLIC_POISSON)
    self.assertIsInstance(
        config.make().batch_selection_strategy,
        batch_selection.CyclicPoissonSampling,
    )

  def test_spmd_axis_name_alias(self):
    flags = execution_plan.PerformanceFlags(spmd_axis_name="data")
    self.assertEqual(flags.batch_axis_name, "data")
    with self.assertRaises(ValueError):
      execution_plan.PerformanceFlags(
          batch_axis_name="data", spmd_axis_name="data"
      )

  def test_bandmf_zero_noise_and_infinite_clip_guards(self):
    with self.assertRaisesRegex(ValueError, "rescale_to_unit_norm"):
      BandMFConfig.default(
          num_bands=1,
          iterations=4,
          expected_participations=1,
          noise_multiplier=0.0,
          l2_clip_norm=float("inf"),
          rescale_to_unit_norm=True,
      )

    config = BandMFConfig.default(
        num_bands=1,
        iterations=4,
        expected_participations=1,
        noise_multiplier=0.0,
        l2_clip_norm=float("inf"),
        rescale_to_unit_norm=False,
        normalize_by=2.0,
    )
    with self.assertRaisesRegex(ValueError, "Cannot calibrate"):
      config.calibrate(epsilon=1.0, delta=1e-5)
    with self.assertRaisesRegex(ValueError, "noise_multiplier > 0"):
      dataclasses.replace(config, noise_multiplier=1.0)

    plan = config.make()
    self.assertIsInstance(plan.dp_event, dp_accounting.NonPrivateDpEvent)
    grad_fn = plan.clipped_grad(lambda p, x: 0.5 * jnp.sum((p - x) ** 2))
    params = jnp.array([3.0, -1.0])
    batch = jnp.array([[1.0, 1.0], [1.0, 1.0]])
    grads = grad_fn(params, batch)
    state = plan.noise_addition_transform.init(grads)
    out_grads, _ = plan.noise_addition_transform.update(grads, state)
    self.assertTrue(np.all(np.isfinite(out_grads)))
    np.testing.assert_allclose(out_grads, np.array([2.0, -2.0]))

  def test_blt_config_default_calibrate_and_float32_streaming(self):
    config = execution_plan.BLTConfig.default(
        iterations=16,
        min_sep=8,
        sampling_strategy=execution_plan.BLTSamplingStrategy.BALLS_IN_BINS,
        max_buffers=2,
        strategy_optimization_steps=50,
    ).calibrate(epsilon=2.0, delta=1e-5)

    self.assertIsInstance(config.buf_decay, tuple)
    self.assertIsInstance(config.output_scale, tuple)
    self.assertGreater(config.noise_multiplier, 0.0)

    # Verify target epsilon accounting and float32 streaming buffer dtype.
    plan = config.make(
        execution_plan.PerformanceFlags(dtype=np.float32), rng=123
    )
    self.assertIsInstance(plan.dp_event, dp_accounting.GaussianDpEvent)
    accountant = dp_accounting.pld.PLDAccountant(plan.neighboring_relation)
    eps = accountant.compose(plan.dp_event).get_epsilon(1e-5)
    self.assertAlmostEqual(eps, 2.0, places=3)

    zero_grad = np.zeros((3,), dtype=np.float32)
    noise_state = plan.noise_addition_transform.init(zero_grad)
    _, buffers = noise_state
    self.assertEqual(buffers.dtype, np.float32)

    # Verify streaming noise covariance matches dense (sigma * sens)^2 C^-1 C^-T
    # where sens is the min-sep sensitivity of C.
    with jax.enable_x64():
      c_inv = np.asarray(
          config.strategy_blt.inverse().materialize(config.iterations)
      )
    stddev = config.noise_multiplier * _blt_sensitivity(config)
    expected_cov = stddev**2 * (c_inv @ c_inv.T)

    @jax.jit
    def draw_trajectory(key):
      zero = jnp.zeros((), dtype=jnp.float32)
      _, inner = plan.noise_addition_transform.init(zero)

      def step_fn(state, _):
        g, next_state = plan.noise_addition_transform.update(zero, state)
        return next_state, g

      _, traj = jax.lax.scan(
          step_fn, (key, inner), None, length=config.iterations
      )
      return traj

    keys = jax.random.split(jax.random.key(0), 4000)
    samples = np.asarray(jax.vmap(draw_trajectory)(keys))
    emp_cov = np.cov(samples, rowvar=False)
    np.testing.assert_allclose(emp_cov, expected_cov, atol=1.0, rtol=0.12)

  def test_blt_noise_multiplier_is_relative_to_min_sep_sensitivity(self):
    # With output_scale == 0, C is the identity, so three participations have
    # min-sep sensitivity sqrt(3).
    cfg = execution_plan.BLTConfig(
        iterations=12,
        buf_decay=(0.5,),
        output_scale=(0.0,),
        min_sep=4,
        sampling_strategy=execution_plan.BLTSamplingStrategy.BALLS_IN_BINS,
    )
    self.assertAlmostEqual(_blt_sensitivity(cfg), math.sqrt(3))
    self.assertEqual(cfg._get_dp_event(1.5), dp_accounting.GaussianDpEvent(1.5))

  @parameterized.parameters(
      ("BALLS_IN_BINS", 4), ("FIXED_ORDER", 4), ("BALLS_IN_BINS", 16)
  )
  def test_blt_default(self, strategy, min_sep):
    strategy = execution_plan.BLTSamplingStrategy[strategy]
    cfg = execution_plan.BLTConfig.default(
        iterations=8,
        min_sep=min_sep,
        sampling_strategy=strategy,
        l2_clip_norm=2.0,
        max_buffers=1,
        strategy_optimization_steps=10,
    )
    self.assertEqual(cfg.sampling_strategy, strategy)
    self.assertEqual(cfg.min_sep, min_sep)
    self.assertEqual(cfg.l2_clip_norm, 2.0)
    self.assertIsNone(cfg.noise_multiplier)
    self.assertEqual(cfg.num_buffers, 1)

  def test_blt_calibrate_only_changes_noise_multiplier(self):
    cfg = execution_plan.BLTConfig(
        iterations=12,
        buf_decay=(0.5,),
        output_scale=(0.2,),
        min_sep=4,
        sampling_strategy=execution_plan.BLTSamplingStrategy.BALLS_IN_BINS,
        noise_multiplier=100.0,
    )
    # Recalibrating a calibrated config replaces its noise_multiplier.
    calibrated = cfg.calibrate(epsilon=1.0, delta=1e-5)
    self.assertLess(calibrated.noise_multiplier, 100.0)
    restored = dataclasses.replace(calibrated, noise_multiplier=100.0)
    self.assertEqual(restored, cfg)

  @parameterized.named_parameters(
      dict(
          testcase_name="fixed_order",
          strategy=execution_plan.BLTSamplingStrategy.FIXED_ORDER,
          min_sep=4,
          expected_cls=batch_selection.CyclicPoissonSampling,
          relation=dp_accounting.NeighboringRelation.REPLACE_SPECIAL,
          event_cls=dp_accounting.GaussianDpEvent,
      ),
      dict(
          testcase_name="balls_in_bins",
          strategy=execution_plan.BLTSamplingStrategy.BALLS_IN_BINS,
          min_sep=4,
          expected_cls=batch_selection.BallsInBinsSampling,
          relation=dp_accounting.NeighboringRelation.ADD_OR_REMOVE_ONE,
          event_cls=dp_accounting.GaussianDpEvent,
      ),
      dict(
          testcase_name="balls_in_bins_partial_epoch",
          strategy=execution_plan.BLTSamplingStrategy.BALLS_IN_BINS,
          min_sep=24,
          expected_cls=batch_selection.BallsInBinsSampling,
          relation=dp_accounting.NeighboringRelation.ADD_OR_REMOVE_ONE,
          event_cls=dp_accounting.PoissonSampledDpEvent,
      ),
  )
  def test_blt_sampling_strategies(
      self, strategy, min_sep, expected_cls, relation, event_cls
  ):
    cfg = execution_plan.BLTConfig(
        iterations=12,
        buf_decay=(0.5,),
        output_scale=(0.2,),
        min_sep=min_sep,
        sampling_strategy=strategy,
        noise_multiplier=1.0,
    )
    plan = cfg.make(rng=0)
    self.assertIsInstance(plan.batch_selection_strategy, expected_cls)
    self.assertEqual(plan.neighboring_relation, relation)
    self.assertIsInstance(plan.dp_event, event_cls)

    # The min-sep sensitivity assumes at most max_participations participations
    # per example, consecutive ones at least min_sep iterations apart.
    num_examples = 40
    positions = [[] for _ in range(num_examples)]
    batches = plan.batch_selection_strategy.batch_iterator(num_examples, rng=0)
    for i, batch in enumerate(batches):
      for example in batch:
        positions[example].append(i)
    for pos in positions:
      self.assertLessEqual(len(pos), cfg.max_participations)
      if len(pos) > 1:
        self.assertGreaterEqual(np.min(np.diff(pos)), min_sep)
    if strategy == execution_plan.BLTSamplingStrategy.FIXED_ORDER:
      # num_examples % min_sep == 0, so no example is discarded and every
      # example participates once per epoch.
      self.assertTrue(all(len(pos) == 3 for pos in positions))

  def test_blt_balls_in_bins_partial_epoch_matches_bandmf(self):
    # With min_sep > iterations, balls-in-bins is single-epoch Poisson sampling
    # with probability iterations / min_sep. That is BandMF with
    # num_bands == iterations and the BLT Toeplitz coefficients as strategy, so
    # both calibrate to the same noise multiplier.
    iterations, min_sep = 20, 200
    blt_cfg = execution_plan.BLTConfig(
        iterations=iterations,
        buf_decay=(0.9, 0.5),
        output_scale=(0.3, 0.1),
        min_sep=min_sep,
        sampling_strategy=execution_plan.BLTSamplingStrategy.BALLS_IN_BINS,
    ).calibrate(epsilon=2.0, delta=1e-5)
    with jax.enable_x64():
      blt = execution_plan.buffered_toeplitz.BufferedToeplitz.build(
          blt_cfg.buf_decay, blt_cfg.output_scale, dtype=jnp.float64
      )
      coefs = np.asarray(blt.toeplitz_coefs(iterations))
    band_cfg = BandMFConfig(
        iterations=iterations,
        expected_participations=iterations / min_sep,
        strategy=coefs,
    ).calibrate(epsilon=2.0, delta=1e-5)

    self.assertAlmostEqual(
        blt_cfg.noise_multiplier, band_cfg.noise_multiplier, places=6
    )
    # Same noise stddev: both configs scale noise_multiplier by the maximum
    # column norm of the strategy matrix.
    self.assertAlmostEqual(_blt_sensitivity(blt_cfg), np.linalg.norm(coefs))

  def test_blt_partial_epoch_accounting(self):
    # iterations / min_sep == 0.1, so only part of one epoch is used.
    kwargs = dict(
        iterations=20, buf_decay=(0.9,), output_scale=(0.3,), min_sep=200
    )
    gaussian = dp_accounting.GaussianDpEvent(1.5)
    balls_in_bins = execution_plan.BLTConfig(
        **kwargs,
        sampling_strategy=execution_plan.BLTSamplingStrategy.BALLS_IN_BINS,
    )
    self.assertEqual(
        balls_in_bins._get_dp_event(1.5),
        dp_accounting.PoissonSampledDpEvent(0.1, gaussian),
    )
    # FIXED_ORDER shuffles a dataset of public size, so it is not amplified.
    fixed_order = execution_plan.BLTConfig(
        **kwargs,
        sampling_strategy=execution_plan.BLTSamplingStrategy.FIXED_ORDER,
    )
    self.assertEqual(fixed_order._get_dp_event(1.5), gaussian)
    # Amplification calibrates to less noise than one full epoch, which has
    # the same sensitivity but is not amplified.
    one_epoch = dataclasses.replace(balls_in_bins, min_sep=20)
    self.assertLess(
        balls_in_bins.calibrate(epsilon=1.0, delta=1e-5).noise_multiplier,
        one_epoch.calibrate(epsilon=1.0, delta=1e-5).noise_multiplier,
    )

  @parameterized.parameters((12, 4), (13, 4), (13, 5), (12, 12), (12, 30))
  def test_blt_sensitivity_matches_brute_force(self, iterations, min_sep):
    cfg = execution_plan.BLTConfig(
        iterations=iterations,
        buf_decay=(0.9, 0.3),
        output_scale=(0.2, 0.4),
        min_sep=min_sep,
        sampling_strategy=execution_plan.BLTSamplingStrategy.BALLS_IN_BINS,
    )
    with jax.enable_x64():
      blt = execution_plan.buffered_toeplitz.BufferedToeplitz.build(
          cfg.buf_decay, cfg.output_scale, dtype=jnp.float64
      )
      c = np.asarray(blt.materialize(iterations))
    # C is non-negative, so the worst case aligns all participating gradients:
    # maximize ||C u||^2 over 0/1 patterns u with at most max_participations
    # ones, consecutive ones at least min_sep apart.
    worst = 0.0
    for size in range(1, cfg.max_participations + 1):
      for pattern in itertools.combinations(range(iterations), size):
        if np.all(np.diff(pattern) >= min_sep):
          worst = max(worst, np.sum(c[:, pattern].sum(axis=1) ** 2))
    self.assertAlmostEqual(_blt_sensitivity(cfg) ** 2, worst, places=6)

  def test_blt_fixed_order_drops_remainder_and_bounds_participations(self):
    cfg = execution_plan.BLTConfig(
        iterations=13,
        buf_decay=(0.5,),
        output_scale=(0.2,),
        min_sep=4,
        sampling_strategy=execution_plan.BLTSamplingStrategy.FIXED_ORDER,
    )
    counts = np.zeros(42, dtype=int)
    for batch in cfg.batch_selection_strategy.batch_iterator(42, rng=0):
      counts[batch] += 1
    self.assertEqual(cfg.max_participations, 4)
    # EQUAL_SPLIT discards 42 % 4 examples. With 13 iterations, the first batch
    # slot is visited 4 times (iterations 0, 4, 8, 12) and the others 3 times.
    self.assertEqual(np.sum(counts == 0), 42 % 4)
    self.assertEqual(np.sum(counts == 4), 10)
    self.assertEqual(np.sum(counts == 3), 30)

  @parameterized.named_parameters(
      ("buf_decay_above_one", dict(buf_decay=(1.1,), output_scale=(0.1,))),
      (
          "buf_decay_below_minus_one",
          dict(buf_decay=(-1.0,), output_scale=(0.1,)),
      ),
      ("nan_output_scale", dict(buf_decay=(0.5,), output_scale=(np.nan,))),
      ("no_buffers", dict(buf_decay=(), output_scale=())),
      (
          "zero_iterations",
          dict(iterations=0, buf_decay=(0.5,), output_scale=(0.2,)),
      ),
      (
          "infinite_clip_with_noise",
          dict(
              buf_decay=(0.5,),
              output_scale=(0.2,),
              l2_clip_norm=float("inf"),
              rescale_to_unit_norm=False,
              noise_multiplier=1.0,
          ),
      ),
      (
          "zero_normalize_by",
          dict(buf_decay=(0.5,), output_scale=(0.2,), normalize_by=0.0),
      ),
      (
          "infinite_normalize_by",
          dict(
              buf_decay=(0.5,),
              output_scale=(0.2,),
              normalize_by=float("inf"),
          ),
      ),
      (
          "nan_l2_clip_norm",
          dict(
              buf_decay=(0.5,),
              output_scale=(0.2,),
              l2_clip_norm=float("nan"),
              rescale_to_unit_norm=False,
          ),
      ),
      (
          "nan_noise_multiplier",
          dict(
              buf_decay=(0.5,),
              output_scale=(0.2,),
              noise_multiplier=float("nan"),
          ),
      ),
      (
          "wrong_sampling_strategy_enum",
          dict(
              buf_decay=(0.5,),
              output_scale=(0.2,),
              sampling_strategy=SamplingStrategy.CYCLIC_POISSON,
          ),
      ),
      (
          "invalid_sampling_strategy_str",
          dict(
              buf_decay=(0.5,),
              output_scale=(0.2,),
              sampling_strategy="invalid",
          ),
      ),
  )
  def test_blt_config_invalid_parameters_raise(self, kwargs):
    balls_in_bins = execution_plan.BLTSamplingStrategy.BALLS_IN_BINS
    defaults = dict(iterations=10, min_sep=10, sampling_strategy=balls_in_bins)
    with self.assertRaises(ValueError):
      execution_plan.BLTConfig(**defaults | kwargs)

  @parameterized.parameters(jnp.bfloat16, np.float16, np.int32)
  def test_blt_make_rejects_narrow_or_non_floating_dtype(self, dtype):
    cfg = execution_plan.BLTConfig(
        iterations=8,
        buf_decay=(0.5,),
        output_scale=(0.2,),
        min_sep=4,
        sampling_strategy=execution_plan.BLTSamplingStrategy.BALLS_IN_BINS,
        noise_multiplier=1.0,
    )
    with self.assertRaises(ValueError):
      cfg.make(execution_plan.PerformanceFlags(dtype=dtype))

  def test_blt_make_cast_parameter_validation_and_sensitivity(self):
    balls_in_bins = execution_plan.BLTSamplingStrategy.BALLS_IN_BINS
    for bad_params in (
        dict(buf_decay=(1.0 - 1e-8,), output_scale=(0.2,)),
        dict(buf_decay=(-1.0 + 1e-8,), output_scale=(0.2,)),
        dict(buf_decay=(0.5,), output_scale=(1e40,)),
    ):
      cfg = execution_plan.BLTConfig(
          iterations=8,
          min_sep=4,
          sampling_strategy=balls_in_bins,
          noise_multiplier=1.0,
          **bad_params,
      )
      with self.assertRaises(ValueError):
        cfg.make(execution_plan.PerformanceFlags(dtype=np.float32))

    near_one_cfg = execution_plan.BLTConfig(
        iterations=8,
        buf_decay=(1.0 - 1e-8,),
        output_scale=(0.2,),
        min_sep=4,
        sampling_strategy=balls_in_bins,
        noise_multiplier=1.0,
    )
    with jax.enable_x64(False):
      with self.assertRaises(ValueError):
        near_one_cfg.make(execution_plan.PerformanceFlags(dtype=np.float64))
    with jax.enable_x64():
      plan_f64 = near_one_cfg.make(
          execution_plan.PerformanceFlags(dtype=np.float64)
      )
      self.assertIsInstance(plan_f64, execution_plan.DPExecutionPlan)
      _, buffers_f64 = plan_f64.noise_addition_transform.init(
          np.zeros((2,), dtype=np.float64)
      )
      self.assertEqual(buffers_f64.dtype, np.float64)

    cfg = execution_plan.BLTConfig(
        iterations=10_000,
        min_sep=100,
        buf_decay=(1.0 - 8e-8,),
        output_scale=(0.2,),
        sampling_strategy=balls_in_bins,
        noise_multiplier=1.0,
    )
    cfg_cast = dataclasses.replace(
        cfg,
        buf_decay=np.asarray(cfg.buf_decay, dtype=np.float32),
        output_scale=np.asarray(cfg.output_scale, dtype=np.float32),
    )
    self.assertGreater(_blt_sensitivity(cfg_cast), _blt_sensitivity(cfg))

    grad = np.zeros((4,), dtype=np.float32)

    def first_step_noise(plan):
      state = plan.noise_addition_transform.init(grad)
      noisy, _ = plan.noise_addition_transform.update(grad, state)
      return noisy

    flags = execution_plan.PerformanceFlags(dtype=np.float32)
    np.testing.assert_array_equal(
        first_step_noise(cfg.make(flags, rng=0)),
        first_step_noise(cfg_cast.make(flags, rng=0)),
    )


if __name__ == "__main__":
  absltest.main()
