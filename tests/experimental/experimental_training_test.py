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
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import grain.python as grain
import jax
import jax.numpy as jnp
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
  )
  def test_fit_sharded_mesh(
      self,
      num_replicas=1,
      num_model=1,
      batch_axis_name='replica',
      use_grain=False,
      use_zero=False,
      param_specs=True,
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
      state = trainer.fit(dataset, trainer.init(params, rng=0))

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


if __name__ == '__main__':
  absltest.main()
