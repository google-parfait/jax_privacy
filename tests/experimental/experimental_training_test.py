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

import contextlib
import dataclasses
import math
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import grain.python as grain
import jax
from jax.experimental import multihost_utils
import jax.numpy as jnp
from jax_privacy import _validate
from jax_privacy import batch_selection
from jax_privacy import execution_plan
from jax_privacy import noise_addition
from jax_privacy import optimizers
from jax_privacy import training
from jax_privacy.experimental import training as exp_training
import numpy as np
import optax

jax.config.update('jax_num_cpu_devices', 2)


def _quadratic_loss(params, batch, prng):
  del prng
  loss = jnp.mean((params - batch) ** 2)
  return loss, {'loss': loss}


def _stochastic_loss(params, batch, prng):
  noise = jax.random.normal(prng, shape=params.shape)
  loss = jnp.mean((params + noise - batch) ** 2)
  return loss, {'loss': loss}


def _make_config(
    iterations: int,
    num_bands: int = 1,
    noise_multiplier: float = 1.0,
    expected_participations: float | None = None,
):
  if expected_participations is None:
    expected_participations = iterations // num_bands
  return execution_plan.BandMFConfig.default(
      num_bands=num_bands,
      iterations=iterations,
      noise_multiplier=noise_multiplier,
      expected_participations=expected_participations,
  )


@dataclasses.dataclass(frozen=True)
class _FixedPlanConfig:
  plan: execution_plan.DPExecutionPlan

  def make(self, performance_flags=None, rng=None, *, noise_seed=None):
    del performance_flags, rng, noise_seed
    return self.plan


def _as_map_dataset(dataset):
  n = jax.tree.leaves(dataset)[0].shape[0]
  elements = [jax.tree.map(lambda x, i=i: x[i], dataset) for i in range(n)]
  return grain.MapDataset.source(elements)


_DATASET_TYPES = (
    ('pytree', lambda x: x),
    ('grain', _as_map_dataset),
)

_DPSGD = execution_plan.BandMFConfig(
    iterations=4,
    expected_participations=2,
    strategy=[1.0],
    noise_multiplier=0.5,
)
_BANDMF = execution_plan.BandMFConfig(
    iterations=8,
    expected_participations=2,
    strategy=[1.0, 0.5, 0.25, 0.1],
    noise_multiplier=0.5,
)
_RAND_ALLOC = execution_plan.BandMFConfig(
    iterations=6,
    expected_participations=2,
    strategy=[1.0, 0.5],
    noise_multiplier=0.5,
    sampling_strategy=execution_plan.SamplingStrategy.CYCLIC_RANDOM_ALLOCATION,
)
_NON_PRIVATE = execution_plan.NonPrivateConfig(iterations=4, batch_size=7)
_SCALED_ADAM = optimizers.scale_then_privatize(optax.adamw(0.01))


class ExperimentalDPTrainerTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name='dpsgd_pytree'),
      dict(testcase_name='dpsgd_grain', use_grain=True),
      dict(testcase_name='bandmf_4bands', config=_BANDMF, minibatch_size=2),
      dict(testcase_name='random_alloc', config=_RAND_ALLOC),
      dict(testcase_name='non_private', config=_NON_PRIVATE),
      dict(testcase_name='scale_then_privatize', optimizer=_SCALED_ADAM),
      dict(testcase_name='nested_mb', minibatch_size=4, microbatch_size=2),
      dict(
          testcase_name='nested_mb_grain',
          minibatch_size=4,
          microbatch_size=2,
          use_grain=True,
      ),
  )
  def test_matches_v1_trainer(
      self,
      config=_DPSGD,
      optimizer=optax.sgd(0.05),
      minibatch_size=3,
      microbatch_size=None,
      use_grain=False,
  ):
    raw = np.arange(24, dtype=np.float32).reshape((12, 2)) / 10.0
    dataset = _as_map_dataset(raw) if use_grain else raw
    params = jnp.array([2.0, -1.5], dtype=jnp.float32)
    flags = execution_plan.PerformanceFlags(microbatch_size=microbatch_size)

    v1 = training.DPTrainer(
        config=config,
        performance_flags=flags,
        loss_fn=_quadratic_loss,
        optimizer=optimizer,
    )
    v2 = exp_training.DPTrainer(
        config=config,
        performance_flags=flags,
        loss_fn=_quadratic_loss,
        optimizer=optimizer,
        minibatch_size=minibatch_size,
    )

    state_v1 = v1.fit(dataset, v1.init(params, rng=7))
    state_v2 = v2.fit(dataset, v2.init(params, rng=7))

    self.assertEqual(int(state_v2.step), int(state_v1.step))
    np.testing.assert_allclose(
        state_v2.params, state_v1.params, rtol=1e-5, atol=1e-5
    )

  @parameterized.parameters(jnp.bfloat16, jnp.float16)
  def test_low_precision_params_master_weights(self, param_dtype):
    params = jnp.array([5.0, 5.0], dtype=param_dtype)
    dataset = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], dtype=np.float32)
    flags = execution_plan.PerformanceFlags(dtype=np.float32)
    config = _make_config(iterations=10, noise_multiplier=0.0)

    def loss_fn(p, batch, prng):
      self.assertEqual(p.dtype, param_dtype)
      return _quadratic_loss(p, batch, prng)

    trainer = exp_training.DPTrainer(
        config=config,
        performance_flags=flags,
        loss_fn=loss_fn,
        optimizer=optax.sgd(0.001),
        minibatch_size=2,
    )
    state = trainer.fit(dataset, trainer.init(params, rng=0))

    self.assertEqual(state.params.dtype, jnp.float32)
    self.assertEqual(state.param_dtypes, jnp.dtype(param_dtype))
    self.assertTrue(jnp.all(state.params.astype(param_dtype) < params))

  def test_grad_accum_and_update_step_callable_directly(self):
    params = jnp.array([5.0, -3.0], dtype=jnp.float32)
    config = _make_config(iterations=2, noise_multiplier=0.0)
    trainer = exp_training.DPTrainer(
        config=config,
        loss_fn=_quadratic_loss,
        optimizer=optax.sgd(0.1),
        minibatch_size=2,
    )
    state = trainer.init(params, rng=0)
    accum = jax.tree.map(jnp.zeros_like, state.params)

    minibatch0 = jnp.array([[1.0, 0.0], [0.0, 1.0]])
    minibatch1 = jnp.array([[2.0, -1.0], [0.0, 0.0]])
    accum, aux0 = trainer.grad_accum(
        state, accum, minibatch0, jnp.array([False, False]), 0
    )
    accum, aux1 = trainer.grad_accum(
        state, accum, minibatch1, jnp.array([False, True]), 1
    )
    new_state = trainer.update_step(state, accum)

    self.assertEqual(int(new_state.step), 1)
    self.assertFalse(jnp.allclose(new_state.params, params))
    self.assertEqual(aux0.values.shape, (2,))
    self.assertTrue(bool(jnp.isnan(aux1.values[1])))

  def test_distinct_minibatch_and_step_give_distinct_loss_prng(self):
    params = jnp.array([1.0, 2.0], dtype=jnp.float32)
    trainer = exp_training.DPTrainer(
        config=_make_config(iterations=2, noise_multiplier=0.0),
        loss_fn=_stochastic_loss,
        optimizer=optax.sgd(0.0),
        minibatch_size=2,
    )
    state = trainer.init(params, rng=0)
    batch = jnp.zeros((2, 2), dtype=jnp.float32)
    is_pad = jnp.array([False, False])

    _, aux0 = trainer.grad_accum(
        state, jnp.zeros_like(params), batch, is_pad, 0
    )
    _, aux1 = trainer.grad_accum(
        state, jnp.zeros_like(params), batch, is_pad, 1
    )
    next_state = trainer.update_step(state, jnp.zeros_like(params))
    _, aux_next_step = trainer.grad_accum(
        next_state, jnp.zeros_like(params), batch, is_pad, 0
    )
    self.assertFalse(jnp.allclose(aux0.values, aux1.values))
    self.assertFalse(jnp.allclose(aux0.values, aux_next_step.values))

  @parameterized.named_parameters(*_DATASET_TYPES)
  def test_empty_poisson_batch_steps_with_all_padding_aux(self, to_dataset):
    raw = np.arange(10, dtype=np.float32).reshape((5, 2))
    dataset = to_dataset(raw)
    plan = dataclasses.replace(
        _make_config(iterations=2, noise_multiplier=1.0).make(),
        batch_selection_strategy=batch_selection.CyclicPoissonSampling(
            sampling_prob=0.0, iterations=2
        ),
    )
    trainer = exp_training.DPTrainer(
        config=_FixedPlanConfig(plan),
        loss_fn=_quadratic_loss,
        optimizer=optax.sgd(0.1),
        minibatch_size=2,
    )
    callback_aux = []

    def callback(step, state, aux):
      del step, state
      callback_aux.append(aux)

    params = jnp.array([1.0, 2.0], dtype=jnp.float32)
    state = trainer.fit(dataset, trainer.init(params, rng=0), callback=callback)

    self.assertEqual(int(state.step), 2)
    self.assertFalse(jnp.allclose(state.params, params))
    self.assertLen(callback_aux, 2)
    for aux in callback_aux:
      self.assertEqual(aux.values.shape, (2,))
      self.assertEqual(aux.grad_norms.shape, (2,))
      self.assertEqual(aux.aux['loss'].shape, (2,))
      self.assertTrue(bool(jnp.all(jnp.isnan(aux.values))))
      self.assertTrue(bool(jnp.all(jnp.isnan(aux.grad_norms))))

  @parameterized.named_parameters(*_DATASET_TYPES)
  def test_callback_concatenates_minibatch_aux(self, to_dataset):
    raw = np.arange(14, dtype=np.float32).reshape((7, 2))
    dataset = to_dataset(raw)
    config = execution_plan.NonPrivateConfig(iterations=2, batch_size=5)
    trainer = exp_training.DPTrainer(
        config=config,
        loss_fn=_quadratic_loss,
        optimizer=optax.sgd(0.01),
        minibatch_size=2,
    )
    steps_seen = []
    aux_seen = []

    def callback(step, state, aux):
      del state
      steps_seen.append(step)
      aux_seen.append(aux)

    trainer.fit(
        dataset,
        trainer.init(jnp.array([1.0, 1.0]), rng=0),
        callback=callback,
    )

    self.assertEqual(steps_seen, [1, 2])
    # 5 examples, minibatch_size=2 -> 3 minibatches (6 slots, last padded).
    for aux in aux_seen:
      self.assertEqual(aux.values.shape, (6,))
      self.assertEqual(aux.grad_norms.shape, (6,))
      self.assertEqual(aux.aux['loss'].shape, (6,))
      self.assertTrue(bool(jnp.all(jnp.isfinite(aux.values[:5]))))
      self.assertTrue(bool(jnp.isnan(aux.values[5])))

  @parameterized.named_parameters(*_DATASET_TYPES)
  def test_resume_from_state_yields_identical_results(self, to_dataset):
    params = jnp.array([5.0, 5.0])
    dataset = to_dataset(np.arange(16, dtype=np.float32).reshape((8, 2)))
    trainer = exp_training.DPTrainer(
        config=_make_config(5, noise_multiplier=0.1, expected_participations=2),
        loss_fn=_stochastic_loss,
        optimizer=optax.sgd(0.01),
        minibatch_size=3,
    )
    intermediate_states = []

    def callback(step, state, aux):
      del step, aux
      intermediate_states.append(jax.tree.map(jnp.copy, state))

    expected = trainer.fit(
        dataset, trainer.init(params, rng=42), callback=callback
    )
    for saved_state in intermediate_states:
      resumed = trainer.fit(dataset, saved_state)
      np.testing.assert_allclose(resumed.params, expected.params)
      self.assertEqual(int(resumed.step), int(expected.step))

  def test_single_compilation_across_variable_poisson_batches(self):
    trace_count = [0]

    def counting_loss(params, batch, prng):
      del prng
      trace_count[0] += 1
      return jnp.mean((params - batch) ** 2), {}

    # int64 dataset also checks lowering canonicalization under x64=False.
    dataset = np.arange(50).reshape((50, 1))
    plan = dataclasses.replace(
        _make_config(iterations=5).make(),
        batch_selection_strategy=batch_selection.CyclicPoissonSampling(0.5, 5),
    )
    trainer = exp_training.DPTrainer(
        config=_FixedPlanConfig(plan),
        loss_fn=counting_loss,
        optimizer=optax.sgd(0.01),
        minibatch_size=8,
    )
    state = trainer.fit(dataset, trainer.init(jnp.array([1.0]), rng=0))
    self.assertEqual(int(state.step), 5)
    self.assertEqual(trace_count[0], 1)

  def test_map_dataset_with_padding_example(self):
    class _MismatchedZeroSource(grain.RandomAccessDataSource):

      def __len__(self):
        return 3

      def __getitem__(self, idx):
        if idx == 0:
          return np.zeros((99,), dtype=np.float32)
        return np.array([float(idx), float(idx)], dtype=np.float32)

    dataset = grain.MapDataset.source(_MismatchedZeroSource())
    strategy = mock.create_autospec(
        batch_selection.BatchSelectionStrategy, instance=True
    )
    strategy.batch_iterator.side_effect = lambda n, rng=None: iter(
        [np.array([1, 2])]
    )
    plan = dataclasses.replace(
        _make_config(iterations=1).make(), batch_selection_strategy=strategy
    )
    trainer = exp_training.DPTrainer(
        config=_FixedPlanConfig(plan),
        loss_fn=_quadratic_loss,
        optimizer=optax.sgd(0.01),
        minibatch_size=4,
        padding_example=jax.ShapeDtypeStruct((2,), np.float32),
    )
    state = trainer.fit(dataset, trainer.init(jnp.array([5.0, 5.0]), rng=0))
    self.assertEqual(int(state.step), 1)

  @parameterized.named_parameters(
      dict(
          testcase_name='zero_pytree',
          num_model=2,
          batch_axis_name=None,
          use_zero=True,
      ),
      dict(testcase_name='dp_pytree', num_replicas=2),
      dict(testcase_name='dp_grain', num_replicas=2, use_grain=True),
      dict(testcase_name='mp_grain', num_model=2, use_grain=True),
      dict(testcase_name='mp_no_param_specs', num_model=2, param_specs=False),
      dict(testcase_name='mp_precompile', num_model=2, precompile=True),
  )
  def test_fit_sharded_mesh(
      self,
      num_replicas=1,
      num_model=1,
      batch_axis_name='replica',
      use_grain=False,
      use_zero=False,
      param_specs=True,
      precompile=False,
  ):
    devices = np.array(jax.devices()[: num_replicas * num_model]).reshape(
        (num_replicas, num_model)
    )
    mesh = jax.sharding.Mesh(devices, ('replica', 'model'))
    param_spec = jax.sharding.PartitionSpec('model')
    param_sharding = jax.sharding.NamedSharding(mesh, param_spec)
    strategy = (
        noise_addition.SupportedStrategies.ZERO
        if use_zero
        else noise_addition.ShardingStrategies.DEFAULT
    )

    with jax.set_mesh(mesh):
      base_w = jax.device_put(jnp.ones((4,), dtype=jnp.float32), param_sharding)
      params = jax.device_put(
          jnp.full((4,), 5.0, dtype=jnp.float32), param_sharding
      )
      raw = np.zeros((8, 4), dtype=np.float32)
      dataset = _as_map_dataset(raw) if use_grain else raw

      def loss_with_base(p, batch, prng):
        del prng
        loss = jnp.mean((p + base_w - batch) ** 2)
        return loss, {'loss': loss}

      flags = execution_plan.PerformanceFlags(
          batch_axis_name=batch_axis_name,
          intermediate_strategy=strategy,
          microbatch_size=2,
          param_specs=param_spec if param_specs else None,
      )
      num_bands = 2 if param_specs else 1
      opt = optax.adamw(0.01) if param_specs else optax.sgd(0.01)
      trainer = exp_training.DPTrainer(
          config=_make_config(iterations=2, num_bands=num_bands),
          performance_flags=flags,
          loss_fn=loss_with_base,
          optimizer=opt,
          minibatch_size=4,
      )
      state = trainer.fit(
          dataset, trainer.init(params, rng=0), precompile=precompile
      )

    self.assertEqual(int(state.step), 2)
    self.assertEqual(state.params.sharding.mesh, mesh)
    self.assertTrue(bool(jnp.all(jnp.isfinite(state.params))))

  @parameterized.named_parameters(
      ('zero_minibatch', {'minibatch_size': 0}, 'minibatch_size'),
      ('neg_minibatch', {'minibatch_size': -2}, 'minibatch_size'),
      ('zero_microbatch', {'microbatch_size': 0}, 'microbatch_size'),
      ('indivisible', {'minibatch_size': 4, 'microbatch_size': 3}, 'divisible'),
  )
  def test_config_validation_raises(self, overrides, error_regex):
    defaults = {'minibatch_size': 4, 'microbatch_size': None}
    cfg = defaults | overrides
    flags = execution_plan.PerformanceFlags(
        microbatch_size=cfg['microbatch_size']
    )
    with self.assertRaisesRegex(ValueError, error_regex):
      exp_training.DPTrainer(
          config=_make_config(iterations=2),
          performance_flags=flags,
          loss_fn=_quadratic_loss,
          optimizer=optax.sgd(0.01),
          minibatch_size=cfg['minibatch_size'],
      )

  @parameterized.named_parameters(*_DATASET_TYPES)
  def test_num_examples_validation(self, to_dataset):
    config = execution_plan.BandMFConfig.default(
        num_bands=1,
        iterations=2,
        noise_multiplier=1.0,
        expected_participations=2,
        num_examples=10,
    )
    trainer = exp_training.DPTrainer(
        config=config,
        loss_fn=_quadratic_loss,
        optimizer=optax.sgd(0.1),
        minibatch_size=4,
    )
    params = jnp.array([1.0, 2.0])
    short_ds = to_dataset(np.zeros((8, 2), dtype=np.float32))
    with self.assertRaisesRegex(ValueError, 'num_examples=8.*expected 10'):
      trainer.fit(short_ds, trainer.init(params, rng=0))

  def test_init_and_fit_raise_inside_jit(self):
    trainer = exp_training.DPTrainer(
        config=_make_config(iterations=2),
        loss_fn=_quadratic_loss,
        optimizer=optax.sgd(0.1),
        minibatch_size=2,
    )
    with self.assertRaisesRegex(RuntimeError, 'outside a jitted context'):
      jax.jit(trainer.init)(jnp.ones(2))
    state = trainer.init(jnp.ones(2), rng=0)
    with self.assertRaisesRegex(RuntimeError, 'outside a jitted context'):
      jax.jit(trainer.fit)(jnp.ones((4, 2)), state)


def _masked_seq_loss(params, batch, prng):
  del prng
  mask = batch['mask']
  sq_err = (params[0] - batch['tokens']) ** 2
  loss = jnp.sum(sq_err * mask) / jnp.maximum(jnp.sum(mask), 1.0)
  return loss, {'loss': loss}


def _masked_stochastic_loss(params, batch, prng):
  noise = jax.random.normal(prng, shape=params.shape)
  return _masked_seq_loss(params + noise, batch, prng)


_BUCKET_LENGTHS = (2, 5)
_BUCKET_SPECS = tuple(
    {
        'tokens': jax.ShapeDtypeStruct((length,), np.float32),
        'mask': jax.ShapeDtypeStruct((length,), np.float32),
    }
    for length in _BUCKET_LENGTHS
)
# Interleaved and starting with bucket 1 so first_idx[0] > 0.
_BUCKET_IDS = np.array([1, 0, 1, 0, 1, 0, 1, 0, 0, 0], dtype=np.int32)


def _make_bucketed_records():
  """Returns (records, padded_all) for 2 length buckets in _BUCKET_IDS order."""
  short_tokens = np.array(
      [[1.0, 2.0], [3.0, 0.0], [0.5, 1.5], [2.5, -1.0], [1.2, 0.8], [0.0, 4.0]],
      dtype=np.float32,
  )
  short_masks = np.array(
      [[1, 1], [1, 0], [1, 1], [1, 1], [1, 1], [1, 1]], dtype=np.float32
  )
  long_tokens = np.array(
      [
          [1.0, 2.0, 3.0, 4.0, 0.0],
          [-1.0, 0.5, 1.5, 2.0, 3.0],
          [0.2, 0.4, 0.6, 0.8, 1.0],
          [2.0, -2.0, 1.0, 0.0, 0.0],
      ],
      dtype=np.float32,
  )
  long_masks = np.array(
      [[1, 1, 1, 1, 0], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [1, 1, 1, 0, 0]],
      dtype=np.float32,
  )
  short_iter = iter(
      {'tokens': t, 'mask': m} for t, m in zip(short_tokens, short_masks)
  )
  long_iter = iter(
      {'tokens': t, 'mask': m} for t, m in zip(long_tokens, long_masks)
  )
  records = [next(long_iter if b else short_iter) for b in _BUCKET_IDS]
  # Pad short records to length 5 to build the unbucketed reference dataset.
  padded = [
      jax.tree.map(lambda x: np.pad(x, (0, 5 - len(x))), r) for r in records
  ]
  padded_all = jax.tree.map(lambda *xs: np.stack(xs), *padded)
  return records, padded_all


def _make_bucketed_dataset(dataset_kind):
  """Returns (dataset, padded_all, bucket_ids)."""
  records, padded_all = _make_bucketed_records()
  if dataset_kind == 'pytree':
    return padded_all, padded_all, _BUCKET_IDS
  if dataset_kind == 'grain_mapped':
    # Wraps a pre-padded PyTree lazily, slicing each record on the host.
    n = padded_all['tokens'].shape[0]
    ds = grain.MapDataset.range(n).map(
        lambda i: jax.tree.map(
            lambda x: x[i, : _BUCKET_LENGTHS[_BUCKET_IDS[i]]], padded_all
        )
    )
    return ds, padded_all, _BUCKET_IDS
  if dataset_kind == 'grain_uniform':
    return _as_map_dataset(padded_all), padded_all, _BUCKET_IDS
  return grain.MapDataset.source(records), padded_all, _BUCKET_IDS


def _bucket_config(
    iterations: int = 2,
    strategy: tuple[float, ...] = (1.0,),
    noise_multiplier: float = 0.5,
    expected_participations: float | None = None,
):
  if expected_participations is None:
    expected_participations = max(1, iterations // len(strategy))
  return execution_plan.BandMFConfig(
      iterations=iterations,
      expected_participations=expected_participations,
      strategy=list(strategy),
      noise_multiplier=noise_multiplier,
  )


class ExperimentalDPTrainerBucketedTest(parameterized.TestCase):

  def test_basic_bucketing(self):
    # Self-contained example: 2 records of length 2 (bucket 0) and 2 of
    # length 4 (bucket 1), with mask marking real tokens.
    records = [
        {'tokens': np.float32([1, 2]), 'mask': np.float32([1, 1])},
        {'tokens': np.float32([3, 0]), 'mask': np.float32([1, 0])},
        {'tokens': np.float32([1, 2, 3, 4]), 'mask': np.float32([1, 1, 1, 1])},
        {'tokens': np.float32([5, 6, 7, 0]), 'mask': np.float32([1, 1, 1, 0])},
    ]
    bucket_ids = [0, 0, 1, 1]

    traced_lengths = []

    def loss_fn(params, batch, prng):
      del prng
      traced_lengths.append(batch['tokens'].shape[-1])
      sq_err = (params[0] - batch['tokens']) ** 2
      return jnp.sum(sq_err * batch['mask']) / jnp.sum(batch['mask']), {}

    config = execution_plan.BandMFConfig(
        iterations=2,
        expected_participations=2,
        strategy=[1.0],
        noise_multiplier=1.0,
    )
    trainer = exp_training.DPTrainer(
        config=config,
        loss_fn=loss_fn,
        optimizer=optax.sgd(0.1),
        minibatch_size=(2, 1),  # Per-bucket minibatch sizes.
    )

    # Here we assume sample rate q=1.0, so every step samples all 4 records and
    # runs 3 minibatches:
    #   - bucket 0 (minibatch_size=2): 1 batch (2 x 2) with records 0 and 1
    #   - bucket 1 (minibatch_size=1): 2 batches (1 x 4) with records 2, 3
    bucketed = trainer.fit(
        grain.MapDataset.source(records),
        trainer.init(jnp.zeros(1), rng=0),
        bucket_ids=bucket_ids,
    )
    # Each bucket runs at its own length and is traced once.
    self.assertEqual(traced_lengths, [2, 4])

    # Padding all records to length 4 without bucket_ids gives the same result.
    padded_records = [
        jax.tree.map(lambda x: np.pad(x, (0, 4 - len(x))), record)
        for record in records
    ]
    reference_trainer = dataclasses.replace(trainer, minibatch_size=2)
    reference = reference_trainer.fit(
        grain.MapDataset.source(padded_records),
        reference_trainer.init(jnp.zeros(1), rng=0),
    )
    np.testing.assert_allclose(bucketed.params, reference.params, rtol=1e-5)

  @parameterized.named_parameters(
      dict(testcase_name='grain_var_uniform_mb', dataset_kind='grain_var'),
      dict(
          testcase_name='grain_mapped_uniform_mb', dataset_kind='grain_mapped'
      ),
      dict(
          testcase_name='grain_var_per_bucket_mb',
          dataset_kind='grain_var',
          minibatch_size=(4, 2),
      ),
      dict(
          testcase_name='grain_mapped_per_bucket_mb',
          dataset_kind='grain_mapped',
          minibatch_size=(4, 2),
      ),
      dict(
          testcase_name='grain_var_nested_mb',
          dataset_kind='grain_var',
          minibatch_size=(4, 2),
          microbatch_size=2,
          config=_BANDMF,
          optimizer=_SCALED_ADAM,
      ),
      dict(
          testcase_name='grain_uniform_explicit_pad_example',
          dataset_kind='grain_uniform',
          minibatch_size=(4, 2),
          padding_example={
              'tokens': jax.ShapeDtypeStruct((5,), np.float32),
              'mask': jax.ShapeDtypeStruct((5,), np.float32),
          },
      ),
      dict(
          testcase_name='pytree_per_bucket_mb',
          dataset_kind='pytree',
          minibatch_size=(4, 2),
      ),
      dict(
          testcase_name='scalar_mb_absent_buckets',
          dataset_kind='grain_var',
          bucket_id_map=(1, 3),
      ),
  )
  def test_bucketed_matches_unbucketed_padded(
      self,
      dataset_kind,
      minibatch_size=2,
      microbatch_size=None,
      config=_DPSGD,
      optimizer=optax.sgd(0.05),
      padding_example=None,
      bucket_id_map=None,
  ):
    dataset, padded_all, bucket_ids = _make_bucketed_dataset(dataset_kind)
    if bucket_id_map is not None:
      bucket_ids = np.asarray(bucket_id_map, dtype=np.int32)[bucket_ids]
    params = jnp.array([2.0], dtype=jnp.float32)
    flags = execution_plan.PerformanceFlags(microbatch_size=microbatch_size)

    ref_trainer = exp_training.DPTrainer(
        config=config,
        performance_flags=flags,
        loss_fn=_masked_seq_loss,
        optimizer=optimizer,
        minibatch_size=4,
    )
    bucket_trainer = exp_training.DPTrainer(
        config=config,
        performance_flags=flags,
        loss_fn=_masked_seq_loss,
        optimizer=optimizer,
        minibatch_size=minibatch_size,
        padding_example=padding_example,
    )

    ref_state = ref_trainer.fit(padded_all, ref_trainer.init(params, rng=11))
    bucket_state = bucket_trainer.fit(
        dataset,
        bucket_trainer.init(params, rng=11),
        bucket_ids=bucket_ids,
    )

    self.assertEqual(int(bucket_state.step), int(ref_state.step))
    np.testing.assert_allclose(
        bucket_state.params, ref_state.params, rtol=1e-5, atol=1e-5
    )

  @parameterized.parameters('grain_var', 'grain_mapped')
  def test_compiles_once_per_bucket_shape(self, dataset_kind):
    traced_shapes = []

    def counting_loss(params, batch, prng):
      traced_shapes.append(batch['tokens'].shape)
      return _masked_seq_loss(params, batch, prng)

    dataset, _, bucket_ids = _make_bucketed_dataset(dataset_kind)
    plan = dataclasses.replace(
        _bucket_config(iterations=6).make(),
        batch_selection_strategy=batch_selection.CyclicPoissonSampling(0.7, 6),
    )
    trainer = exp_training.DPTrainer(
        config=_FixedPlanConfig(plan),
        loss_fn=counting_loss,
        optimizer=optax.sgd(0.01),
        minibatch_size=(4, 2),
    )
    state = trainer.fit(
        dataset, trainer.init(jnp.array([1.0]), rng=0), bucket_ids=bucket_ids
    )
    self.assertEqual(int(state.step), 6)
    self.assertCountEqual(traced_shapes, [(1, 2), (1, 5)])

  def test_empty_poisson_batch_steps_with_all_padding_aux(self):
    dataset, _, bucket_ids = _make_bucketed_dataset('grain_var')
    traced_lengths = []

    def tracking_loss(params, batch, prng):
      traced_lengths.append(batch['tokens'].shape[-1])
      return _masked_seq_loss(params, batch, prng)

    plan = dataclasses.replace(
        _bucket_config(iterations=2, noise_multiplier=1.0).make(),
        batch_selection_strategy=batch_selection.CyclicPoissonSampling(
            sampling_prob=0.0, iterations=2
        ),
    )
    trainer = exp_training.DPTrainer(
        config=_FixedPlanConfig(plan),
        loss_fn=tracking_loss,
        optimizer=optax.sgd(0.1),
        minibatch_size=(4, 2),
    )
    callback_aux = []
    params = jnp.array([1.0], dtype=jnp.float32)
    state = trainer.fit(
        dataset,
        trainer.init(params, rng=0),
        callback=lambda unused_s, unused_st, aux: callback_aux.append(aux),
        bucket_ids=bucket_ids,
    )

    self.assertEqual(int(state.step), 2)
    self.assertFalse(jnp.allclose(state.params, params))
    # Index 0 is bucket 1 (len 5, mb=2), but empty step uses lowest bucket 0.
    self.assertEqual(traced_lengths, [2])
    self.assertLen(callback_aux, 2)
    for aux in callback_aux:
      self.assertEqual(aux.values.shape, (4,))
      self.assertTrue(bool(jnp.all(jnp.isnan(aux.values))))
      self.assertTrue(bool(jnp.all(jnp.isnan(aux.grad_norms))))

  @parameterized.parameters('grain_var', 'grain_mapped')
  def test_callback_concatenates_bucketed_aux(self, dataset_kind):
    dataset, _, bucket_ids = _make_bucketed_dataset(dataset_kind)
    strategy = mock.create_autospec(
        batch_selection.BatchSelectionStrategy, instance=True
    )
    # Interleaved indices regroup by bucket: [1, 3, 5, pad] + [0, 2] + [4, pad].
    strategy.batch_iterator.side_effect = lambda unused_n, rng=None: iter(
        [np.array([0, 1, 2, 3, 4, 5])]
    )
    plan = dataclasses.replace(
        _bucket_config(iterations=1).make(), batch_selection_strategy=strategy
    )
    trainer = exp_training.DPTrainer(
        config=_FixedPlanConfig(plan),
        loss_fn=_masked_seq_loss,
        optimizer=optax.sgd(0.01),
        minibatch_size=(4, 2),
    )
    params = jnp.array([1.0], dtype=jnp.float32)
    aux_seen = []
    trainer.fit(
        dataset,
        trainer.init(params, rng=0),
        callback=lambda unused_s, unused_st, aux: aux_seen.append(aux),
        bucket_ids=bucket_ids,
    )
    self.assertLen(aux_seen, 1)
    aux = aux_seen[0]
    self.assertEqual(aux.values.shape, (8,))
    self.assertEqual(aux.grad_norms.shape, (8,))
    self.assertEqual(aux.aux['loss'].shape, (8,))
    real_slots = np.array([0, 1, 2, 4, 5, 6])
    pad_slots = np.array([3, 7])
    expected = [
        _masked_seq_loss(params, dataset[i], None)[0]
        for i in (1, 3, 5, 0, 2, 4)
    ]
    np.testing.assert_allclose(aux.values[real_slots], expected, rtol=1e-5)
    self.assertTrue(bool(jnp.all(jnp.isnan(aux.values[pad_slots]))))
    self.assertTrue(bool(jnp.all(jnp.isnan(aux.grad_norms[pad_slots]))))

  def test_absent_bucket_zero_uses_present_bucket_on_empty_step(self):
    records, _ = _make_bucketed_records()
    long_records = [r for r, b in zip(records, _BUCKET_IDS) if b == 1]
    plan = dataclasses.replace(
        _bucket_config(iterations=1, noise_multiplier=0.0).make(),
        batch_selection_strategy=batch_selection.CyclicPoissonSampling(0.0, 1),
    )
    trainer = exp_training.DPTrainer(
        config=_FixedPlanConfig(plan),
        loss_fn=_masked_seq_loss,
        optimizer=optax.sgd(0.1),
        minibatch_size=(4, 2),
    )
    callback_aux = []
    state = trainer.fit(
        grain.MapDataset.source(long_records),
        trainer.init(jnp.array([1.0]), rng=0),
        callback=lambda unused_s, unused_st, aux: callback_aux.append(aux),
        bucket_ids=np.ones(len(long_records), dtype=np.int32),
    )
    self.assertEqual(int(state.step), 1)
    self.assertEqual(callback_aux[0].values.shape, (2,))
    self.assertTrue(bool(jnp.all(jnp.isnan(callback_aux[0].values))))

  def test_bucketed_resume_matches_uninterrupted(self):
    dataset, _, bucket_ids = _make_bucketed_dataset('grain_var')
    trainer = exp_training.DPTrainer(
        config=_bucket_config(
            iterations=4, noise_multiplier=0.1, expected_participations=2
        ),
        loss_fn=_masked_stochastic_loss,
        optimizer=optax.sgd(0.01),
        minibatch_size=(4, 2),
    )
    saved_states = []
    expected = trainer.fit(
        dataset,
        trainer.init(jnp.array([2.0]), rng=42),
        callback=lambda unused_s, st, unused_aux: saved_states.append(
            jax.tree.map(jnp.copy, st)
        ),
        bucket_ids=bucket_ids,
    )
    for saved in saved_states:
      resumed = trainer.fit(dataset, saved, bucket_ids=bucket_ids)
      np.testing.assert_allclose(resumed.params, expected.params)
      self.assertEqual(int(resumed.step), int(expected.step))

  @parameterized.named_parameters(
      dict(testcase_name='dp_grain_var', num_replicas=2),
      dict(testcase_name='mp_grain_var', num_model=2),
      dict(
          testcase_name='dp_grain_var_precompile',
          num_replicas=2,
          precompile=True,
      ),
      dict(
          testcase_name='mp_grain_var_precompile',
          num_model=2,
          precompile=True,
      ),
  )
  def test_bucketed_fit_sharded_mesh(
      self, num_replicas=1, num_model=1, precompile=False
  ):
    devices = np.array(jax.devices()[: num_replicas * num_model]).reshape(
        (num_replicas, num_model)
    )
    mesh = jax.sharding.Mesh(devices, ('replica', 'model'))
    param_spec = jax.sharding.PartitionSpec('model')
    param_sharding = jax.sharding.NamedSharding(mesh, param_spec)
    dataset, _, bucket_ids = _make_bucketed_dataset('grain_var')
    callback_steps = []

    with jax.set_mesh(mesh):
      params = jax.device_put(
          jnp.full((2,), 3.0, dtype=jnp.float32), param_sharding
      )
      flags = execution_plan.PerformanceFlags(
          batch_axis_name='replica',
          microbatch_size=2,
          param_specs=param_spec,
      )
      trainer = exp_training.DPTrainer(
          config=_bucket_config(iterations=2, strategy=(1.0, 0.5)),
          performance_flags=flags,
          loss_fn=_masked_seq_loss,
          optimizer=_SCALED_ADAM,
          minibatch_size=(4, 2),
      )
      state = trainer.fit(
          dataset,
          trainer.init(params, rng=0),
          callback=lambda step, unused_st, aux: callback_steps.append(
              (step, aux.values.shape)
          ),
          bucket_ids=bucket_ids,
          precompile=precompile,
      )

    self.assertEqual(int(state.step), 2)
    self.assertEqual(state.params.sharding.mesh, mesh)
    self.assertTrue(bool(jnp.all(jnp.isfinite(state.params))))
    self.assertEqual([step for step, _ in callback_steps], [1, 2])
    for _, shape in callback_steps:
      self.assertLen(shape, 1)
      self.assertGreater(shape[0], 0)
      self.assertEqual(shape[0] % 2, 0)

  @parameterized.named_parameters(
      ('seq_mb_empty', {'minibatch_size': ()}, 'non-empty'),
      ('ndarray_mb', {'minibatch_size': np.array([4, 2])}, 'ndim=1'),
      ('seq_mb_non_positive', {'minibatch_size': (2, 0)}, 'minibatch_size'),
      (
          'seq_mb_indivisible',
          {'minibatch_size': (4, 3), 'microbatch_size': 2},
          'divisible',
      ),
      (
          'both_pad_and_bucket_examples',
          {
              'padding_example': _BUCKET_SPECS[0],
              'bucket_examples': _BUCKET_SPECS,
          },
          'at most',
      ),
      (
          'bucket_examples_not_seq',
          {'bucket_examples': _BUCKET_SPECS[0]},
          'sequence',
      ),
      (
          'bucket_examples_empty',
          {'bucket_examples': ()},
          'non-empty',
      ),
      (
          'bucket_examples_len_mismatch',
          {'minibatch_size': (4, 2), 'bucket_examples': _BUCKET_SPECS[:1]},
          'num_bucket_examples',
      ),
  )
  def test_bucketed_config_validation_raises(self, overrides, error_regex):
    cfg = {
        'minibatch_size': 2,
        'microbatch_size': None,
        'padding_example': None,
        'bucket_examples': None,
    } | overrides
    flags = execution_plan.PerformanceFlags(
        microbatch_size=cfg['microbatch_size']
    )
    with self.assertRaisesRegex(ValueError, error_regex):
      exp_training.DPTrainer(
          config=_bucket_config(),
          performance_flags=flags,
          loss_fn=_masked_seq_loss,
          optimizer=optax.sgd(0.01),
          minibatch_size=cfg['minibatch_size'],
          padding_example=cfg['padding_example'],
          bucket_examples=cfg['bucket_examples'],
      )

  @parameterized.named_parameters(
      ('seq_mb_no_ids', (4, 2), None, 'requires bucket_ids'),
      dict(
          testcase_name='bucket_examples_no_ids',
          minibatch_size=2,
          bucket_ids=None,
          error_regex='bucket_examples requires bucket_ids',
          bucket_examples=_BUCKET_SPECS,
      ),
      ('float_ids', 2, np.zeros(10, dtype=np.float32), 'integer'),
      ('bool_ids', 2, np.zeros(10, dtype=bool), 'integer'),
      ('object_ids', 2, np.array([None] + [0] * 9, dtype=object), 'integer'),
      ('2d_ids', 2, np.zeros((10, 1), dtype=np.int32), 'bucket_ids_shape'),
      ('wrong_len_ids', 2, np.zeros(5, dtype=np.int32), 'bucket_ids_shape'),
      ('negative_ids', 2, np.array([-1] + [0] * 9), '>= 0'),
      ('oob_ids', (4, 2), np.full(10, 2, dtype=np.int32), r'in \[0, 2\)'),
      (
          'pad_shape_mismatch',
          (4, 2),
          _BUCKET_IDS,
          'dataset_shape_dtype',
          {
              'tokens': jax.ShapeDtypeStruct((5,), np.float32),
              'mask': jax.ShapeDtypeStruct((5,), np.float32),
          },
      ),
      ('sharded_indivisible_mb', (4, 3), _BUCKET_IDS, 'divisible', None, 2),
      ('both_ids_and_fn', (4, 2), _BUCKET_IDS, 'at most', None, 1, lambda _: 0),
      ('fn_float', 2, None, 'integer', None, 1, lambda _: 0.5),
      dict(
          testcase_name='fn_object',
          minibatch_size=2,
          bucket_ids=None,
          error_regex='integer',
          bucket_fn=lambda ex: None if len(ex['tokens']) == 2 else 0,
          sampling_prob=1.0,
      ),
      ('fn_non_scalar', 2, None, 'ndim=1', None, 1, lambda _: [0]),
      # Record 0 is valid; shorter records fail later, when a step samples them.
      (
          'fn_negative',
          2,
          None,
          '>= 0',
          None,
          1,
          lambda ex: len(ex['tokens']) - 3,
          1.0,
      ),
      ('fn_oob', (4, 2), None, r'in \[0, 2\)', None, 1, lambda _: 2),
      (
          'fn_pad_mismatch',
          (4, 2),
          None,
          'dataset_shape_dtype',
          {
              'tokens': jax.ShapeDtypeStruct((5,), np.float32),
              'mask': jax.ShapeDtypeStruct((5,), np.float32),
          },
          1,
          lambda ex: _BUCKET_LENGTHS.index(len(ex['tokens'])),
          1.0,
      ),
  )
  def test_bucketed_fit_validation_raises(
      self,
      minibatch_size,
      bucket_ids,
      error_regex,
      padding_example=None,
      num_replicas=1,
      bucket_fn=None,
      sampling_prob=0.0,
      bucket_examples=None,
  ):
    dataset, _, _ = _make_bucketed_dataset('grain_var')
    # sampling_prob=0 ensures failures happen upfront before any bucket runs.
    plan = dataclasses.replace(
        _bucket_config(iterations=1).make(),
        batch_selection_strategy=batch_selection.CyclicPoissonSampling(
            sampling_prob, 1
        ),
    )
    if num_replicas > 1:
      mesh = jax.sharding.Mesh(np.array(jax.devices()[:num_replicas]), ('r',))
      ctx = jax.set_mesh(mesh)
    else:
      ctx = contextlib.nullcontext()
    flags = execution_plan.PerformanceFlags(
        batch_axis_name='r' if num_replicas > 1 else None
    )
    with ctx:
      trainer = exp_training.DPTrainer(
          config=_FixedPlanConfig(plan),
          performance_flags=flags,
          loss_fn=_masked_seq_loss,
          optimizer=optax.sgd(0.01),
          minibatch_size=minibatch_size,
          padding_example=padding_example,
          bucket_examples=bucket_examples,
      )
      state = trainer.init(jnp.array([1.0]), rng=0)
      with self.assertRaisesRegex(ValueError, error_regex):
        trainer.fit(dataset, state, bucket_ids=bucket_ids, bucket_fn=bucket_fn)

  def test_object_bucket_ids_fail_before_multihost_hash(self):
    dataset, _, _ = _make_bucketed_dataset('grain_var')
    trainer = exp_training.DPTrainer(
        config=_bucket_config(iterations=1),
        loss_fn=_masked_seq_loss,
        optimizer=optax.sgd(0.01),
        minibatch_size=2,
    )
    state = trainer.init(jnp.array([1.0]), rng=0)
    with mock.patch.object(
        _validate,
        'equal_across_hosts',
        side_effect=[None, AssertionError('equal_across_hosts called')],
    ):
      with self.assertRaisesRegex(ValueError, 'integer'):
        trainer.fit(
            dataset,
            state,
            bucket_ids=np.array([None] + [0] * 9, dtype=object),
        )

  @parameterized.named_parameters(
      dict(testcase_name='grain_var', dataset_kind='grain_var'),
      dict(testcase_name='pytree', dataset_kind='pytree'),
      dict(
          testcase_name='scalar_mb_absent_buckets',
          dataset_kind='grain_var',
          minibatch_size=2,
          bucket_id_map=(1, 3),
      ),
      dict(
          testcase_name='dp_sharded_grain_var',
          dataset_kind='grain_var',
          num_replicas=2,
      ),
      dict(
          testcase_name='with_bucket_examples',
          dataset_kind='grain_var',
          bucket_examples=_BUCKET_SPECS,
      ),
  )
  def test_bucket_fn_matches_bucket_ids(
      self,
      dataset_kind,
      minibatch_size=(4, 2),
      bucket_id_map=None,
      num_replicas=1,
      bucket_examples=None,
  ):
    dataset, _, bucket_ids = _make_bucketed_dataset(dataset_kind)
    base_fn = (
        (lambda ex: _BUCKET_LENGTHS.index(len(ex['tokens'])))
        if dataset_kind == 'grain_var'
        else (lambda ex: int(np.sum(ex['mask']) > 2))
    )
    if bucket_id_map is not None:
      bucket_ids = np.asarray(bucket_id_map, dtype=np.int32)[bucket_ids]
      bucket_fn = lambda ex: bucket_id_map[base_fn(ex)]
    else:
      bucket_fn = base_fn
    if num_replicas > 1:
      mesh = jax.sharding.Mesh(np.array(jax.devices()[:num_replicas]), ('r',))
      ctx = jax.set_mesh(mesh)
    else:
      ctx = contextlib.nullcontext()
    flags = execution_plan.PerformanceFlags(
        batch_axis_name='r' if num_replicas > 1 else None, microbatch_size=2
    )
    with ctx:
      trainer = exp_training.DPTrainer(
          config=_bucket_config(iterations=3, expected_participations=2),
          performance_flags=flags,
          loss_fn=_masked_stochastic_loss,
          optimizer=optax.sgd(0.05),
          minibatch_size=minibatch_size,
          bucket_examples=bucket_examples,
      )
      params = jnp.array([2.0], dtype=jnp.float32)
      expected = trainer.fit(
          dataset, trainer.init(params, rng=7), bucket_ids=bucket_ids
      )
      actual = trainer.fit(
          dataset, trainer.init(params, rng=7), bucket_fn=bucket_fn
      )
    np.testing.assert_allclose(actual.params, expected.params, rtol=1e-5)

  def test_bucket_examples_set_templates_and_bound_bucket_ids(self):
    dataset, _, bucket_ids = _make_bucketed_dataset('grain_var')
    trainer = exp_training.DPTrainer(
        config=_bucket_config(iterations=1),
        loss_fn=_masked_seq_loss,
        optimizer=optax.sgd(0.01),
        minibatch_size=(4, 2),
        # Bucket 1's length-5 records cannot stack with a length-2 template.
        bucket_examples=_BUCKET_SPECS[:1] * 2,
    )
    for kwargs in (
        {'bucket_ids': bucket_ids},
        {'bucket_fn': lambda ex: _BUCKET_LENGTHS.index(len(ex['tokens']))},
    ):
      with self.assertRaisesRegex(ValueError, 'same shape'):
        trainer.fit(dataset, trainer.init(jnp.array([1.0]), rng=0), **kwargs)

    # With an int minibatch_size, len(bucket_examples) bounds the bucket IDs.
    trainer = dataclasses.replace(trainer, minibatch_size=2)
    with self.assertRaisesRegex(ValueError, r'in \[0, 2\)'):
      trainer.fit(
          dataset,
          trainer.init(jnp.array([1.0]), rng=0),
          bucket_ids=np.full(10, 2),
      )

    # bucket_examples also works with a PyTree dataset (takes the else branch).
    pytree_ds, _, pytree_ids = _make_bucketed_dataset('pytree')
    pytree_trainer = exp_training.DPTrainer(
        config=_bucket_config(iterations=1),
        loss_fn=_masked_seq_loss,
        optimizer=optax.sgd(0.01),
        minibatch_size=(4, 2),
        bucket_examples=_BUCKET_SPECS,
    )
    st = pytree_trainer.fit(
        pytree_ds,
        pytree_trainer.init(jnp.array([1.0]), rng=0),
        bucket_ids=pytree_ids,
    )
    self.assertEqual(int(st.step), 1)

  def test_bucket_examples_entries_can_be_tuple_examples(self):
    # The outer sequence indexes buckets, so a tuple entry is one example.
    spec = (
        jax.ShapeDtypeStruct((2,), np.float32),
        jax.ShapeDtypeStruct((), np.float32),
    )
    dataset = grain.MapDataset.source(
        [(np.ones(2, np.float32), np.float32(1.0))] * 2
    )
    trainer = exp_training.DPTrainer(
        config=_bucket_config(iterations=1),
        loss_fn=lambda p, xy, _: (
            jnp.mean((p - xy[0]) ** 2) + jnp.mean(xy[1]),
            {},
        ),
        optimizer=optax.sgd(0.01),
        minibatch_size=2,
        bucket_examples=[spec],
    )
    state = trainer.fit(
        dataset, trainer.init(jnp.array([1.0]), rng=0), bucket_fn=lambda _: 0
    )
    self.assertEqual(int(state.step), 1)

  def test_bucket_fn_skips_unsampled_and_handles_empty_steps(self):
    records, _ = _make_bucketed_records()
    read_counts = [0] * len(records)
    fn_calls = [0] * len(records)

    def _load(idx):
      read_counts[idx] += 1
      return {**records[idx], 'idx': np.int32(idx)}

    def _bucket_fn(ex):
      fn_calls[int(ex['idx'])] += 1
      return _BUCKET_LENGTHS.index(len(ex['tokens']))

    strategy = mock.create_autospec(
        batch_selection.BatchSelectionStrategy, instance=True
    )
    # Step 0 is empty; step 1 reads [1, 2, 3]; step 2 reads [2, 3].
    strategy.batch_iterator.side_effect = lambda unused_n, rng=None: iter([
        np.empty(0, dtype=np.int32),
        np.array([1, 2, 3]),
        np.array([2, 3]),
    ])
    plan = dataclasses.replace(
        _bucket_config(iterations=3).make(), batch_selection_strategy=strategy
    )
    trainer = exp_training.DPTrainer(
        config=_FixedPlanConfig(plan),
        loss_fn=_masked_seq_loss,
        optimizer=optax.sgd(0.01),
        minibatch_size=(4, 2),
    )
    aux_seen = []
    trainer.fit(
        grain.MapDataset.source(range(len(records))).map(_load),
        trainer.init(jnp.array([1.0]), rng=0),
        callback=lambda unused_s, unused_st, aux: aux_seen.append(aux),
        bucket_fn=_bucket_fn,
    )
    # bucket_fn runs only on sampled indices; unsampled rows are never read.
    self.assertEqual(fn_calls[1:], [1, 2, 2] + [0] * 6)
    self.assertEqual(read_counts[4:], [0] * 6)
    # Empty step 0 uses record 0's bucket (bucket 1, mb=2).
    self.assertEqual(aux_seen[0].values.shape, (2,))
    self.assertTrue(bool(jnp.all(jnp.isnan(aux_seen[0].values))))

  @parameterized.parameters((4, [0, 1, 2]), (2, [0, 1, 2, 3, 4]))
  def test_bucket_fn_multihost_sharding_and_allgather(self, n_hosts, indices):
    records, _ = _make_bucketed_records()
    bucket_fn = lambda ex: _BUCKET_LENGTHS.index(len(ex['tokens']))
    idx_arr = np.asarray(indices, dtype=np.int32)
    chunk = math.ceil(len(idx_arr) / n_hosts)
    buf_len = 1 << (chunk - 1).bit_length()
    rows = np.full((n_hosts, buf_len), -1, dtype=np.int32)
    for pid in range(n_hosts):
      sl = _BUCKET_IDS[idx_arr[pid * chunk : (pid + 1) * chunk]]
      rows[pid, : len(sl)] = sl

    def _run_host(pid):
      reads = []

      def fake_allgather(buf):
        np.testing.assert_array_equal(buf, rows[pid])
        return rows

      with (
          mock.patch.object(jax, 'process_count', return_value=n_hosts),
          mock.patch.object(jax, 'process_index', return_value=pid),
          mock.patch.object(
              multihost_utils, 'process_allgather', side_effect=fake_allgather
          ),
      ):
        batch_ids = exp_training._resolve_bucket_ids(
            idx_arr,
            lambda i: (reads.append(i), bucket_fn(records[i]))[1],
            2,
        )
      expected_slice = idx_arr[pid * chunk : (pid + 1) * chunk].tolist()
      self.assertCountEqual(reads, expected_slice)
      np.testing.assert_array_equal(batch_ids, _BUCKET_IDS[idx_arr])

    for pid in range(n_hosts):
      _run_host(pid)

    with self.assertRaisesRegex(ValueError, 'ndim=1'):
      exp_training._resolve_bucket_ids(
          np.array([0, 1], dtype=np.int32), lambda _: [0], 2
      )

  def test_bucket_fn_multihost_fit_end_to_end(self):
    dataset, _, bucket_ids = _make_bucketed_dataset('grain_var')
    params = jnp.array([2.0], dtype=jnp.float32)
    cfg = _bucket_config(iterations=3)
    trainer = exp_training.DPTrainer(
        config=cfg,
        loss_fn=_masked_seq_loss,
        optimizer=optax.sgd(0.05),
        minibatch_size=(4, 2),
    )
    expected = trainer.fit(
        dataset, trainer.init(params, rng=11), bucket_ids=bucket_ids
    )
    seed = int(trainer.init(params, rng=11).batch_seed.item())
    step_iter = iter(
        cfg.make(rng=0).batch_selection_strategy.batch_iterator(
            len(dataset), rng=np.random.default_rng(seed)
        )
    )

    def fake_allgather(buf):
      step_idx = next(step_iter)
      chunk = math.ceil(len(step_idx) / 2)
      row0 = np.full_like(buf, -1)
      row0[:chunk] = _BUCKET_IDS[step_idx[:chunk]]
      return np.stack([row0, buf])

    with (
        mock.patch.object(_validate, 'equal_across_hosts'),
        mock.patch.object(jax, 'process_count', return_value=2),
        mock.patch.object(jax, 'process_index', return_value=1),
        mock.patch.object(
            multihost_utils, 'process_allgather', side_effect=fake_allgather
        ),
    ):
      actual = trainer.fit(
          dataset,
          trainer.init(params, rng=11),
          bucket_fn=lambda ex: _BUCKET_LENGTHS.index(len(ex['tokens'])),
      )
    np.testing.assert_allclose(actual.params, expected.params, rtol=1e-5)

  @parameterized.named_parameters(
      dict(testcase_name='unbucketed', dataset_kind='pytree', bucketed=False),
      dict(testcase_name='pytree', dataset_kind='pytree'),
      dict(
          testcase_name='pytree_with_bucket_examples',
          dataset_kind='pytree',
          bucket_examples=_BUCKET_SPECS,
      ),
      dict(testcase_name='grain_var', dataset_kind='grain_var'),
      dict(
          testcase_name='scalar_mb_absent_buckets',
          dataset_kind='grain_var',
          minibatch_size=2,
          bucket_id_map=(1, 3),
      ),
      dict(
          testcase_name='bucket_fn_with_bucket_examples',
          dataset_kind='grain_var',
          use_bucket_fn=True,
          bucket_examples=_BUCKET_SPECS,
      ),
      # Record 0 is long, so only the long bucket is known before step 0.
      dict(
          testcase_name='bucket_fn_without_bucket_examples',
          dataset_kind='grain_var',
          use_bucket_fn=True,
          jit_lengths=(2,),
      ),
  )
  def test_precompile_matches_jit_and_reuses_executables(
      self,
      dataset_kind,
      bucketed=True,
      minibatch_size=None,
      bucket_id_map=None,
      use_bucket_fn=False,
      bucket_examples=None,
      jit_lengths=(),
  ):
    dataset, _, bucket_ids = _make_bucketed_dataset(dataset_kind)
    if bucket_id_map is not None:
      bucket_ids = np.asarray(bucket_id_map, dtype=np.int32)[bucket_ids]
    if minibatch_size is None:
      minibatch_size = (4, 2) if bucketed else 4
    if use_bucket_fn:
      bucketing = {
          'bucket_fn': lambda ex: _BUCKET_LENGTHS.index(len(ex['tokens']))
      }
    else:
      bucketing = {'bucket_ids': bucket_ids if bucketed else None}
    params = jnp.array([2.0], dtype=jnp.float32)

    def fit(precompile):
      trainer = exp_training.DPTrainer(
          config=_bucket_config(iterations=3),
          loss_fn=_masked_stochastic_loss,
          optimizer=optax.sgd(0.05),
          minibatch_size=minibatch_size,
          bucket_examples=bucket_examples,
      )
      return trainer.fit(
          dataset,
          trainer.init(params, rng=3),
          precompile=precompile,
          **bucketing,
      )

    expected = fit(precompile=False)
    jit_grad_accum = exp_training.DPTrainer.grad_accum
    jit_lengths_seen = set()

    def spy(trainer, state, accum, minibatch, *args):
      jit_lengths_seen.add(minibatch['tokens'].shape[1])
      return jit_grad_accum(trainer, state, accum, minibatch, *args)

    spy.lower = jit_grad_accum.lower
    with mock.patch.object(exp_training.DPTrainer, 'grad_accum', spy):
      state = fit(precompile=True)

    np.testing.assert_allclose(state.params, expected.params)
    # The loop runs the jitted method only for buckets unknown before step 0.
    self.assertEqual(jit_lengths_seen, set(jit_lengths))

  @parameterized.named_parameters(
      dict(testcase_name='bucket_ids'),
      dict(testcase_name='bucket_fn_with_bucket_examples', use_bucket_fn=True),
  )
  def test_precompile_compiles_unsampled_buckets_upfront(
      self, use_bucket_fn=False
  ):
    traced_shapes = []

    def counting_loss(params, batch, prng):
      traced_shapes.append(batch['tokens'].shape)
      return _masked_seq_loss(params, batch, prng)

    dataset, _, bucket_ids = _make_bucketed_dataset('grain_var')
    plan = dataclasses.replace(
        _bucket_config(iterations=1).make(),
        batch_selection_strategy=batch_selection.CyclicPoissonSampling(0.0, 1),
    )
    trainer = exp_training.DPTrainer(
        config=_FixedPlanConfig(plan),
        loss_fn=counting_loss,
        optimizer=optax.sgd(0.05),
        minibatch_size=(4, 2),
        bucket_examples=_BUCKET_SPECS if use_bucket_fn else None,
    )
    if use_bucket_fn:
      bucketing = {
          'bucket_fn': lambda ex: _BUCKET_LENGTHS.index(len(ex['tokens']))
      }
    else:
      bucketing = {'bucket_ids': bucket_ids}
    trainer.fit(
        dataset,
        trainer.init(jnp.array([2.0]), rng=0),
        precompile=True,
        **bucketing,
    )
    self.assertCountEqual(traced_shapes, [(1, 2), (1, 5)])


if __name__ == '__main__':
  absltest.main()
