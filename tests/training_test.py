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


import concurrent.futures
import dataclasses
from unittest import mock
from absl.testing import absltest
from absl.testing import parameterized
import grain.python as grain
import jax
import jax.numpy as jnp
from jax_privacy import _compilation
from jax_privacy import _data_loading
from jax_privacy import _validate
from jax_privacy import batch_selection
from jax_privacy import execution_plan
from jax_privacy import noise_addition
from jax_privacy import optimizers
from jax_privacy import training
import numpy as np
import optax

jax.config.update('jax_num_cpu_devices', 2)


def _quadratic_loss(params, batch, prng):
  """Per-example quadratic loss with has_aux=True convention."""
  del prng
  loss = jnp.mean((params - batch) ** 2)
  return loss, {'loss': loss}


def _make_config(
    iterations,
    noise_multiplier=1.0,
    expected_participations=None,
):
  """Creates a simple BandMF config for testing."""
  if expected_participations is None:
    expected_participations = iterations
  return execution_plan.BandMFConfig.default(
      num_bands=1,
      iterations=iterations,
      noise_multiplier=noise_multiplier,
      expected_participations=expected_participations,
  )


@dataclasses.dataclass(frozen=True)
class _FixedPlanConfig:
  """An ``ExecutionPlanConfig`` that returns a pre-built plan (for tests)."""

  plan: execution_plan.DPExecutionPlan

  def make(self, performance_flags=None, rng=None, *, noise_seed=None):
    del performance_flags, rng, noise_seed  # The plan is already built.
    return self.plan


def _as_map_dataset(dataset):
  n = jax.tree.leaves(dataset)[0].shape[0]
  elements = [jax.tree.map(lambda x, i=i: x[i], dataset) for i in range(n)]
  return grain.MapDataset.source(elements)


_DATASET_TYPES = (
    ('pytree', lambda x: x),
    ('grain', _as_map_dataset),
)


class BatchIteratorTest(parameterized.TestCase):
  """Tests for _data_loading.batch_iterator."""

  @parameterized.named_parameters(*_DATASET_TYPES)
  def test_padding_zeros_out_padded_examples(self, to_dataset):
    raw = np.array(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=np.float32
    )
    dataset = to_dataset(raw)
    strategy = batch_selection.FixedBatchSampling(batch_size=3, iterations=2)
    batches = list(
        _data_loading.batch_iterator(
            dataset,
            strategy,
            rng=np.random.default_rng(0),
            pad_to_multiple_of=4,
        )
    )
    self.assertLen(batches, 2)
    expected_indices = list(strategy.batch_iterator(4, rng=0))
    for (batch, is_padding), idx in zip(batches, expected_indices):
      self.assertEqual(batch.shape, (4, 2))
      np.testing.assert_array_equal(is_padding, [False, False, False, True])
      np.testing.assert_allclose(batch[:3], raw[idx])
      np.testing.assert_allclose(batch[3], [0.0, 0.0])

  @parameterized.named_parameters(*_DATASET_TYPES)
  def test_empty_batch(self, to_dataset):
    raw = np.arange(10, dtype=np.float32).reshape((5, 2))
    dataset = to_dataset(raw)
    strategy = batch_selection.CyclicPoissonSampling(
        sampling_prob=0.0, iterations=1
    )

    [(batch, is_padding)] = list(
        _data_loading.batch_iterator(
            dataset,
            strategy,
            rng=np.random.default_rng(0),
            pad_to_multiple_of=4,
        )
    )
    self.assertEqual(batch.shape, (0, 2))
    self.assertEqual(is_padding.shape, (0,))

  @parameterized.named_parameters(*_DATASET_TYPES)
  def test_pytree_dataset(self, to_dataset):
    raw = {
        'x': np.arange(12, dtype=np.float32).reshape((4, 3)),
        'y': np.arange(4, dtype=np.int32) + 10,
    }
    dataset = to_dataset(raw)
    strategy = batch_selection.FixedBatchSampling(batch_size=3, iterations=1)
    [(batch, is_padding)] = list(
        _data_loading.batch_iterator(
            dataset,
            strategy,
            rng=np.random.default_rng(0),
            pad_to_multiple_of=4,
        )
    )
    self.assertEqual(batch['x'].shape, (4, 3))
    self.assertEqual(batch['y'].shape, (4,))
    np.testing.assert_array_equal(is_padding, [False, False, False, True])
    np.testing.assert_allclose(batch['x'][3], np.zeros(3))
    self.assertEqual(int(batch['y'][3]), 0)

  @parameterized.named_parameters(*_DATASET_TYPES)
  def test_initial_step_fast_forwards(self, to_dataset):
    raw = np.arange(20, dtype=np.float32).reshape((10, 2))
    dataset = to_dataset(raw)
    strategy = batch_selection.FixedBatchSampling(batch_size=3, iterations=5)
    all_batches = list(
        _data_loading.batch_iterator(
            dataset,
            strategy,
            rng=np.random.default_rng(42),
            pad_to_multiple_of=4,
        )
    )
    resumed_batches = list(
        _data_loading.batch_iterator(
            dataset,
            strategy,
            rng=np.random.default_rng(42),
            pad_to_multiple_of=4,
            initial_step=2,
        )
    )
    self.assertLen(resumed_batches, 3)
    for (b1, p1), (b2, p2) in zip(all_batches[2:], resumed_batches):
      np.testing.assert_allclose(b1, b2)
      np.testing.assert_array_equal(p1, p2)

  @parameterized.named_parameters(*_DATASET_TYPES)
  def test_microbatch_size_reorders_padding(self, to_dataset):
    raw = np.arange(1, 9, dtype=np.float32).reshape((4, 2))
    dataset = to_dataset(raw)
    strategy = batch_selection.FixedBatchSampling(batch_size=2, iterations=1)
    [(batch, is_padding)] = list(
        _data_loading.batch_iterator(
            dataset,
            strategy,
            rng=np.random.default_rng(0),
            pad_to_multiple_of=4,
            microbatch_size=2,
        )
    )
    self.assertEqual(batch.shape, (4, 2))
    np.testing.assert_array_equal(is_padding, [False, True, False, True])
    np.testing.assert_allclose(batch[1], [0.0, 0.0])
    np.testing.assert_allclose(batch[3], [0.0, 0.0])

  @parameterized.named_parameters(*_DATASET_TYPES)
  def test_multihost_checks_seed_and_dataset(self, to_dataset):
    raw = np.arange(8, dtype=np.int32).reshape((4, 2))
    dataset = to_dataset(raw)
    strategy = batch_selection.FixedBatchSampling(batch_size=2, iterations=1)
    with (
        mock.patch.object(jax, 'process_count', return_value=2),
        mock.patch.object(
            _validate.multihost_utils, 'assert_equal'
        ) as mock_assert_equal,
    ):
      [(batch, _)] = list(
          _data_loading.batch_iterator(
              dataset, strategy, rng=np.random.default_rng(42)
          )
      )
    self.assertEqual(mock_assert_equal.call_count, 2)
    for call in mock_assert_equal.call_args_list:
      _validate.multihost_utils.assert_equal(*call[0])
    checked_ds = mock_assert_equal.call_args_list[0][0][0]
    checked_rng = mock_assert_equal.call_args_list[1][0][0]
    expected_crc = _validate.zlib.crc32(raw[:1].tobytes()) % 2**31
    expected_rng = np.random.default_rng(42).integers(2**31)
    expected_rng_crc = _validate.zlib.crc32(expected_rng.tobytes()) % 2**31
    self.assertEqual(checked_ds['dataset'], expected_crc)
    self.assertEqual(checked_rng['rng'], expected_rng_crc)
    expected_idx = next(strategy.batch_iterator(4, rng=42))
    np.testing.assert_allclose(batch, raw[expected_idx])

  def test_grain_padding_example_overrides_element_zero(self):
    class _MismatchedZeroSource(grain.RandomAccessDataSource):

      def __len__(self):
        return 3

      def __getitem__(self, idx):
        if idx == 0:
          return {'x': np.zeros((99,), dtype=np.float32)}
        return {'x': np.array([float(idx), float(idx)], dtype=np.float32)}

    dataset = grain.MapDataset.source(_MismatchedZeroSource())
    strategy = mock.Mock(spec=batch_selection.BatchSelectionStrategy)
    strategy.batch_iterator.return_value = iter([np.array([1, 2])])
    spec = {'x': jax.ShapeDtypeStruct((2,), np.float32)}
    [(batch, is_padding)] = list(
        _data_loading.batch_iterator(
            dataset,
            strategy,
            rng=np.random.default_rng(0),
            pad_to_multiple_of=4,
            padding_example=spec,
        )
    )
    self.assertEqual(batch['x'].shape, (4, 2))
    np.testing.assert_allclose(
        batch['x'], [[1.0, 1.0], [2.0, 2.0], [0.0, 0.0], [0.0, 0.0]]
    )
    np.testing.assert_array_equal(is_padding, [False, False, True, True])

  def test_pytree_padding_example_validation(self):
    dataset = {'x': np.zeros((4, 2), dtype=np.float32)}
    strategy = batch_selection.FixedBatchSampling(batch_size=2, iterations=1)
    valid_spec = {'x': jax.ShapeDtypeStruct((2,), np.float32)}
    self.assertLen(
        list(
            _data_loading.batch_iterator(
                dataset,
                strategy,
                rng=np.random.default_rng(0),
                padding_example=valid_spec,
            )
        ),
        1,
    )
    with self.assertRaises(ValueError):
      list(
          _data_loading.batch_iterator(
              dataset,
              strategy,
              rng=np.random.default_rng(0),
              padding_example={'x': jax.ShapeDtypeStruct((3,), np.float32)},
          )
      )
    with self.assertRaises(ValueError):
      list(
          _data_loading.batch_iterator(
              dataset,
              strategy,
              rng=np.random.default_rng(0),
              padding_example={'y': jax.ShapeDtypeStruct((2,), np.float32)},
          )
      )

  # Tests both in-memory array PyTrees and PyGrain MapDatasets.
  @parameterized.product(
      to_dataset=(lambda x: x, _as_map_dataset),
      layout=((1, 2, 3), (2, 1, 4)),
  )
  def test_sharded_batch_only_requires_replica_divisibility(
      self, to_dataset, layout
  ):
    num_replicas, num_model, batch_size = layout
    raw = np.arange(12, dtype=np.float32).reshape((6, 2))
    dataset = to_dataset(raw)
    devices = np.array(jax.devices()).reshape((num_replicas, num_model))
    mesh = jax.sharding.Mesh(devices, ('replica', 'model'))
    sharding = jax.sharding.NamedSharding(mesh, jax.P('replica'))
    strategy = batch_selection.FixedBatchSampling(
        batch_size=batch_size, iterations=1
    )
    [(batch, is_padding)] = list(
        _data_loading.batch_iterator(
            dataset, strategy, rng=0, sharding=sharding
        )
    )
    expected_idx = next(strategy.batch_iterator(6, rng=0))
    self.assertEqual(batch.shape, (batch_size, 2))
    self.assertEqual(batch.sharding, sharding)
    self.assertEqual(is_padding.sharding, sharding)
    np.testing.assert_allclose(batch, raw[expected_idx])
    np.testing.assert_array_equal(is_padding, np.zeros(batch_size, dtype=bool))

  @parameterized.named_parameters(
      ('unsharded', None, None, None),
      ('replicated', 1, 2, jax.P(None)),
      ('model_parallel', 1, 2, jax.P('replica')),
      ('data_parallel', 2, 1, jax.P('replica')),
  )
  def test_read_batch_formal_guarantees(self, num_replicas, num_model, spec):
    sharding = None
    if spec is not None:
      devices = np.array(jax.devices()).reshape((num_replicas, num_model))
      mesh = jax.sharding.Mesh(devices, ('replica', 'model'))
      sharding = jax.sharding.NamedSharding(mesh, spec)

    raw = {
        'x': np.arange(30, dtype=np.float32).reshape((5, 2, 3)) + 1.0,
        'y': np.arange(5, dtype=np.int32) + 10,
    }
    pad = {'x': np.zeros((2, 3), np.float32), 'y': np.int32(0)}
    calls = []

    def get_element(idx: int):
      calls.append(int(idx))
      return pad if idx == -1 else {'x': raw['x'][idx], 'y': raw['y'][idx]}

    rng = np.random.default_rng(0)
    index_batches = [
        np.array([], dtype=np.int32),
        np.array([-1, -1, -1, -1]),
        np.array([2, 0, 2, 4]),
        rng.choice([-1, 0, 1, 2, 3, 4], size=6),
        rng.choice([-1, 0, 1, 2, 3, 4], size=12),
    ]
    executor = self.enterContext(concurrent.futures.ThreadPoolExecutor(2))
    for indices in index_batches:
      calls.clear()
      batch, is_pad = _data_loading._read_batch(
          indices, get_element, sharding, executor
      )
      mask = indices == -1

      # Guarantee 1: exact shapes, dtypes, per-position values, and sharding.
      expected_x = np.where(mask[:, None, None], pad['x'], raw['x'][indices])
      expected_y = np.where(mask, pad['y'], raw['y'][indices])
      np.testing.assert_array_equal(batch['x'], expected_x, strict=True)
      np.testing.assert_array_equal(batch['y'], expected_y, strict=True)
      np.testing.assert_array_equal(is_pad, mask, strict=True)
      if sharding is not None:
        self.assertEqual(batch['x'].sharding, sharding)
        self.assertEqual(batch['y'].sharding, sharding)
        self.assertEqual(is_pad.sharding, sharding)

      # Guarantee 2: 1 template read (-1) + 1 read per batch position.
      self.assertCountEqual(calls, [-1, *indices.tolist()])

  @parameterized.named_parameters(*_DATASET_TYPES)
  def test_load_batch(self, to_dataset):
    raw = {
        'x': np.arange(12, dtype=np.float32).reshape((4, 3)) + 1.0,
        'y': np.arange(4, dtype=np.int32) + 10,
    }
    dataset = to_dataset(raw)
    _, padding_example = _data_loading.prepare_dataset(dataset)
    indices = np.array([2, -1, 0, -1])
    batch, is_pad = _data_loading.load_batch(
        dataset, indices, padding_example=padding_example
    )
    np.testing.assert_array_equal(is_pad, [False, True, False, True])
    np.testing.assert_allclose(batch['x'][0], raw['x'][2])
    np.testing.assert_allclose(batch['x'][2], raw['x'][0])
    np.testing.assert_allclose(batch['x'][1::2], np.zeros((2, 3)))
    np.testing.assert_array_equal(batch['y'], [raw['y'][2], 0, raw['y'][0], 0])
    if _data_loading.is_map_dataset(dataset):
      with self.assertRaisesRegex(ValueError, 'padding_example'):
        _data_loading.load_batch(dataset, indices, padding_example=None)


class DPTrainerTest(parameterized.TestCase):
  """Tests for the DPTrainer class."""

  def test_map_dataset_with_padding_example(self):
    """DPTrainer(padding_example=...) uses padding_example over dataset[0]."""

    class _MismatchedZeroSource(grain.RandomAccessDataSource):

      def __len__(self):
        return 3

      def __getitem__(self, idx):
        if idx == 0:
          return np.zeros((99,), dtype=np.float32)
        return np.array([float(idx), float(idx)], dtype=np.float32)

    dataset = grain.MapDataset.source(_MismatchedZeroSource())
    strategy = mock.Mock(spec=batch_selection.BatchSelectionStrategy)
    strategy.batch_iterator.side_effect = lambda n, rng=None: iter(
        [np.array([1, 2])]
    )
    plan = dataclasses.replace(
        _make_config(iterations=1).make(),
        batch_selection_strategy=strategy,
    )
    trainer = training.DPTrainer(
        config=_FixedPlanConfig(plan),
        loss_fn=_quadratic_loss,
        optimizer=optax.sgd(0.01),
        padding_example=jax.ShapeDtypeStruct((2,), np.float32),
    )
    state = trainer.fit(dataset, trainer.init(jnp.array([5.0, 5.0]), rng=0))
    self.assertEqual(int(state.step), 1)

  @parameterized.named_parameters(*_DATASET_TYPES)
  def test_basic_training_runs(self, to_dataset):
    """Train loop completes and returns a valid TrainingState."""
    params = jnp.array([5.0, 5.0])
    dataset = to_dataset(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))
    config = _make_config(iterations=3)
    optimizer = optax.sgd(0.01)

    trainer = training.DPTrainer(
        config=config,
        loss_fn=_quadratic_loss,
        optimizer=optimizer,
    )
    state = trainer.fit(dataset, trainer.init(params, rng=0))

    self.assertIsInstance(state, training.TrainingState)
    self.assertEqual(int(state.step), 3)

  @parameterized.named_parameters(*_DATASET_TYPES)
  def test_resume_from_state_yields_identical_results(self, to_dataset):
    """Test that resuming from intermediate steps works as intended."""
    params = jnp.array([5.0, 5.0])
    dataset = to_dataset(
        np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    )

    trainer = training.DPTrainer(
        config=_make_config(5, noise_multiplier=0.1, expected_participations=1),
        loss_fn=_quadratic_loss,
        optimizer=optax.sgd(0.01),
    )

    intermediate_states = []

    def callback(step, state, _):
      del step
      intermediate_states.append(jax.tree.map(jax.numpy.copy, state))

    expected_final_state = trainer.fit(
        dataset, trainer.init(params, rng=42), callback=callback
    )

    for state in intermediate_states:
      final_state_resumed = trainer.fit(dataset, state)
      np.testing.assert_allclose(
          final_state_resumed.params, expected_final_state.params
      )
      self.assertEqual(final_state_resumed.step, expected_final_state.step)

  def test_map_dataset_pytree_structure(self):
    """Train loop works with a Grain MapDataset yielding PyTrees."""
    params = jnp.array([1.0, 2.0])
    data = [
        {'x': np.array([1.0, 2.0]), 'y': np.array([0.5]), 'label': 1},
        {'x': np.array([3.0, 4.0]), 'y': np.array([1.5]), 'label': 2},
        {'x': np.array([5.0, 6.0]), 'y': np.array([2.5]), 'label': 3},
    ]
    dataset = grain.MapDataset.source(data)
    [(batch, is_pad)] = list(
        _data_loading.batch_iterator(
            dataset,
            batch_selection.FixedBatchSampling(batch_size=2, iterations=1),
            rng=np.random.default_rng(0),
            padding_example=dataset[0],
            pad_to_multiple_of=4,
        )
    )
    self.assertEqual(batch['label'].shape, (4,))
    np.testing.assert_array_equal(batch['label'][2:], [0, 0])
    np.testing.assert_array_equal(is_pad, [False, False, True, True])

    def pytree_loss(params, batch, prng):
      del prng
      loss = (
          jnp.mean((params - batch['x']) ** 2)
          + jnp.mean(batch['y'])
          + jnp.mean(batch['label'].astype(jnp.float32))
      )
      return loss, {'loss': loss}

    trainer = training.DPTrainer(
        config=_make_config(iterations=3),
        loss_fn=pytree_loss,
        optimizer=optax.sgd(0.01),
    )
    state = trainer.fit(dataset, trainer.init(params, rng=0))
    self.assertEqual(int(state.step), 3)

  def test_params_change_after_training(self):
    """Parameters should change from initial values after training."""
    params = jnp.array([10.0, 10.0])
    dataset = np.array([[0.0, 0.0], [0.0, 0.0]])
    config = _make_config(iterations=5)
    optimizer = optax.sgd(0.1)

    trainer = training.DPTrainer(
        config=config,
        loss_fn=_quadratic_loss,
        optimizer=optimizer,
    )
    state = trainer.fit(dataset, trainer.init(params, rng=42))

    self.assertFalse(jnp.allclose(state.params, params))

  def test_non_private_training_runs(self):
    """Verifies that DPTrainer runs successfully with NonPrivateConfig."""
    params = jnp.array([5.0, 5.0])
    dataset = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    config = execution_plan.NonPrivateConfig(iterations=3, batch_size=2)

    trainer = training.DPTrainer(
        config=config,
        loss_fn=_quadratic_loss,
        optimizer=optax.sgd(0.01),
    )
    state = trainer.fit(dataset, trainer.init(params, rng=0))

    self.assertIsInstance(state, training.TrainingState)
    self.assertEqual(int(state.step), 3)

  def test_non_private_params_change_after_training(self):
    """Parameters should change from initial values after training."""
    params = jnp.array([10.0, 10.0])
    dataset = np.array([[0.0, 0.0], [0.0, 0.0]])
    config = execution_plan.NonPrivateConfig(iterations=5, batch_size=2)

    trainer = training.DPTrainer(
        config=config,
        loss_fn=_quadratic_loss,
        optimizer=optax.sgd(0.1),
    )
    state = trainer.fit(dataset, trainer.init(params, rng=42))

    self.assertFalse(jnp.allclose(state.params, params))

  def test_callback_invoked(self):
    """Callback should be invoked once per training step."""
    params = jnp.array([1.0])
    dataset = np.array([[0.0], [1.0]])
    iterations = 3
    config = _make_config(iterations=iterations)
    optimizer = optax.sgd(0.01)
    callback_log = []

    def callback(step, state, aux):
      callback_log.append((int(step), float(state.params[0])))
      self.assertIsInstance(aux.grad_norms, jax.Array)
      self.assertIsInstance(aux.values, jax.Array)
      self.assertIsNotNone(aux.aux)

    trainer = training.DPTrainer(
        config=config,
        loss_fn=_quadratic_loss,
        optimizer=optimizer,
    )
    trainer.fit(dataset, trainer.init(params, rng=0), callback=callback)

    self.assertLen(callback_log, iterations)
    self.assertEqual([s for s, _ in callback_log], [1, 2, 3])

  def test_callback_grad_norms_use_pre_clipping_transform(self):
    def loss_fn(params, batch, prng):
      del prng
      return 0.5 * jnp.sum((params - batch) ** 2), {}

    config = execution_plan.BandMFConfig.default(
        num_bands=1,
        iterations=1,
        expected_participations=1,
        l2_clip_norm=1.0,
        noise_multiplier=0.0,
    )
    # With v_0 = 0 and eps = 0.25, scale_then_privatize multiplies step-1
    # gradients by 4.0, turning raw norms [0.2, 0.5, 3.0] into the clipped
    # norms [0.8, 2.0, 12.0]; slot 3 is padding (NaN).
    seen = []
    trainer = training.DPTrainer(
        config=config,
        loss_fn=loss_fn,
        optimizer=optimizers.scale_then_privatize(optax.adamw(1e-2), eps=0.25),
        compilation_strategy=training.PadToMultiple(multiple=4),
    )
    trainer.fit(
        np.array([[0.2, 0.0], [0.0, 0.5], [3.0, 0.0]], dtype=np.float32),
        trainer.init(jnp.zeros(2), rng=0),
        callback=lambda step, state, aux: seen.append(aux),
    )
    self.assertLen(seen, 1)
    # Batch selection permutes examples, so sort before comparing (np.sort puts
    # NaN last); assert_allclose treats NaNs in matching positions as equal.
    np.testing.assert_allclose(
        np.sort(seen[0].grad_norms), [0.8, 2.0, 12.0, np.nan], rtol=1e-6
    )

  def test_padding_multiple(self):
    """Training should work with padding_multiple set."""
    params = jnp.array([1.0])
    dataset = np.array([[0.0], [1.0], [2.0]])
    config = _make_config(iterations=2)
    optimizer = optax.sgd(0.01)

    trainer = training.DPTrainer(
        config=config,
        loss_fn=_quadratic_loss,
        optimizer=optimizer,
        compilation_strategy=training.PadToMultiple(multiple=4),
    )
    state = trainer.fit(dataset, trainer.init(params, rng=0))

    self.assertEqual(int(state.step), 2)

  def test_zero_iterations_config_raises(self):
    """BandMFConfig requires iterations >= 1."""
    with self.assertRaises(Exception):
      _make_config(iterations=0)

  def test_single_iteration(self):
    """Training with a single iteration should work correctly."""
    params = jnp.array([5.0, 5.0])
    dataset = np.array([[1.0, 0.0]])
    config = _make_config(iterations=1)
    optimizer = optax.sgd(0.01)

    trainer = training.DPTrainer(
        config=config,
        loss_fn=_quadratic_loss,
        optimizer=optimizer,
    )
    state = trainer.fit(dataset, trainer.init(params, rng=0))

    self.assertEqual(int(state.step), 1)

  def test_loss_fn_traced_once_with_equal_batches(self):
    """loss_fn should only be traced once with constant batches."""
    trace_count = [0]

    def counting_loss(params, batch, prng):
      del prng
      trace_count[0] += 1
      loss = jnp.mean((params - batch) ** 2)
      return loss, {}

    params = jnp.array([1.0])
    dataset = np.array([[0.0], [1.0]])
    config = _make_config(iterations=3)
    optimizer = optax.sgd(0.01)

    jax.clear_caches()

    trainer = training.DPTrainer(
        config=config,
        loss_fn=counting_loss,
        optimizer=optimizer,
    )
    state = trainer.fit(dataset, trainer.init(params, rng=0))

    self.assertEqual(int(state.step), 3)
    self.assertLess(trace_count[0], 3 * 2)

  def test_train_step_callable_directly(self):
    """train_step should be directly callable outside of fit()."""
    params = jnp.array([5.0, 5.0])
    config = _make_config(iterations=2, noise_multiplier=0.0)
    optimizer = optax.sgd(0.01)

    trainer = training.DPTrainer(
        config=config,
        loss_fn=_quadratic_loss,
        optimizer=optimizer,
    )

    state = training.TrainingState(
        step=jnp.array(0, dtype=jnp.int32),
        params=jnp.copy(params),
        opt_state=optimizer.init(params),
        noise_state=trainer.plan.noise_addition_transform.init(params),
        loss_key=jax.random.key(0),
        batch_seed=jnp.array(0, dtype=jnp.int32),
    )

    batch = jnp.array([[1.0, 0.0], [0.0, 1.0]])
    is_padding = jnp.array([False, False])

    new_state, _ = trainer.train_step(state, batch, is_padding)

    self.assertEqual(int(new_state.step), 1)
    self.assertFalse(jnp.allclose(new_state.params, params))

  def test_train_step_jit_compilable(self):
    """train_step should be JIT-compilable."""
    params = jnp.array([5.0])
    config = _make_config(iterations=1, noise_multiplier=0.0)
    optimizer = optax.sgd(0.01)

    trainer = training.DPTrainer(
        config=config,
        loss_fn=_quadratic_loss,
        optimizer=optimizer,
    )

    state = training.TrainingState(
        step=jnp.array(0, dtype=jnp.int32),
        params=params,
        opt_state=optimizer.init(params),
        noise_state=trainer.plan.noise_addition_transform.init(params),
        loss_key=jax.random.key(0),
        batch_seed=jnp.array(0, dtype=jnp.int32),
    )

    batch = jnp.array([[1.0], [0.0]])
    is_padding = jnp.array([False, False])

    # train_step is already @jax.jit decorated; call it directly.
    new_state, _ = trainer.train_step(state, batch, is_padding)

    self.assertEqual(int(new_state.step), 1)

  def test_fit_with_param_specs(self):
    """fit() works on an Auto mesh with ZERO strategy and param_specs."""
    devices = np.array(jax.devices()).reshape((1, -1))
    mesh = jax.sharding.Mesh(devices, ('replica', 'model'))
    param_spec = jax.sharding.PartitionSpec('model')
    param_sharding = jax.sharding.NamedSharding(mesh, param_spec)

    with jax.set_mesh(mesh):
      base_w = jax.device_put(jnp.ones((4,), dtype=jnp.float32), param_sharding)
      params = jax.device_put(
          jnp.full((4,), 5.0, dtype=jnp.float32), param_sharding
      )
      dataset = np.zeros((8, 4), dtype=np.float32)

      def loss_with_closed_over_base(p, batch, prng):
        del prng
        loss = jnp.mean((p + base_w - batch) ** 2)
        return loss, {'loss': loss}

      config = execution_plan.BandMFConfig.default(
          num_bands=2,
          iterations=2,
          noise_multiplier=1.0,
          expected_participations=1,
      )
      flags = execution_plan.PerformanceFlags(
          intermediate_strategy=noise_addition.SupportedStrategies.ZERO,
          microbatch_size=2,
          param_specs=param_spec,
      )
      trainer = training.DPTrainer(
          config=config,
          performance_flags=flags,
          loss_fn=loss_with_closed_over_base,
          optimizer=optax.adamw(0.01),
          compilation_strategy=training.PadToMultiple(multiple=4),
      )
      state = trainer.fit(dataset, trainer.init(params, rng=0))

    self.assertEqual(int(state.step), 2)
    self.assertEqual(state.params.sharding.mesh, mesh)
    self.assertTrue(jnp.all(jnp.isfinite(state.params)))

  @parameterized.product(
      to_dataset=(lambda x: x, _as_map_dataset),
      layout=((1, 1, 2), (1, 2, 3), (2, 1, 2)),
  )
  def test_fit_with_batch_axis_name(self, to_dataset, layout):
    """fit() shards batches along batch_axis_name on an active mesh."""
    num_replicas, num_model, microbatch_size = layout
    devices = np.array(jax.devices()[: num_replicas * num_model]).reshape(
        (num_replicas, num_model)
    )
    mesh = jax.sharding.Mesh(devices, ('replica', 'model'))
    param_sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec('model')
    )

    with jax.set_mesh(mesh):
      base_w = jax.device_put(jnp.ones((4,), dtype=jnp.float32), param_sharding)
      params = jax.device_put(
          jnp.full((4,), 5.0, dtype=jnp.float32), param_sharding
      )
      dataset = to_dataset(np.zeros((8, 4), dtype=np.float32))

      def loss_with_closed_over_base(p, batch, prng):
        del prng
        loss = jnp.mean((p + base_w - batch) ** 2)
        return loss, {'loss': loss}

      config = execution_plan.BandMFConfig.default(
          num_bands=2,
          iterations=2,
          noise_multiplier=1.0,
          expected_participations=1,
      )
      flags = execution_plan.PerformanceFlags(
          batch_axis_name='replica',
          microbatch_size=microbatch_size,
          param_specs=jax.sharding.PartitionSpec('model'),
      )
      trainer = training.DPTrainer(
          config=config,
          performance_flags=flags,
          loss_fn=loss_with_closed_over_base,
          optimizer=optax.sgd(0.01),
      )
      state = trainer.fit(dataset, trainer.init(params, rng=0))

    self.assertEqual(int(state.step), 2)
    self.assertEqual(state.params.sharding.mesh, mesh)
    self.assertTrue(jnp.all(jnp.isfinite(state.params)))


class DPTrainerEdgeCasesTest(parameterized.TestCase):
  """Edge case tests for the DPTrainer class."""

  def test_epsilon_zero_high_noise(self):
    """Near-zero epsilon (very high noise) should run without error."""
    params = jnp.array([1.0, 2.0])
    dataset = np.array([[0.0, 0.0], [1.0, 1.0]])
    config = _make_config(iterations=2, noise_multiplier=1e6)
    optimizer = optax.sgd(0.01)

    trainer = training.DPTrainer(
        config=config,
        loss_fn=_quadratic_loss,
        optimizer=optimizer,
    )
    state = trainer.fit(dataset, trainer.init(params, rng=0))

    self.assertEqual(int(state.step), 2)
    self.assertTrue(jnp.all(jnp.isfinite(state.params)))

  def test_epsilon_inf_no_noise(self):
    """noise_multiplier=0 should behave like non-private SGD."""
    params = jnp.array([5.0])
    dataset = np.array([[0.0], [0.0]])
    config = _make_config(iterations=3, noise_multiplier=0.0)
    optimizer = optax.sgd(0.1)

    trainer = training.DPTrainer(
        config=config,
        loss_fn=_quadratic_loss,
        optimizer=optimizer,
    )
    state = trainer.fit(dataset, trainer.init(params, rng=0))

    self.assertEqual(int(state.step), 3)
    self.assertLess(
        float(jnp.abs(state.params[0])),
        float(jnp.abs(params[0])),
    )

  def test_single_example_dataset(self):
    """Training on a single example should work correctly."""
    params = jnp.array([5.0])
    dataset = np.array([[0.0]])
    config = _make_config(iterations=2, noise_multiplier=0.0)
    optimizer = optax.sgd(0.1)

    trainer = training.DPTrainer(
        config=config,
        loss_fn=_quadratic_loss,
        optimizer=optimizer,
    )
    state = trainer.fit(dataset, trainer.init(params, rng=0))

    self.assertEqual(int(state.step), 2)
    self.assertTrue(jnp.all(jnp.isfinite(state.params)))

  def test_dict_dataset(self):
    """Training should work with dict-structured datasets."""
    params = jnp.array([1.0])
    dataset = {'x': np.array([[0.0], [1.0], [2.0]])}

    def dict_loss(params, batch, prng):
      del prng
      loss = jnp.mean((params - batch['x']) ** 2)
      return loss, {}

    config = _make_config(iterations=2)
    optimizer = optax.sgd(0.01)

    trainer = training.DPTrainer(
        config=config,
        loss_fn=dict_loss,
        optimizer=optimizer,
    )
    state = trainer.fit(dataset, trainer.init(params, rng=0))

    self.assertEqual(int(state.step), 2)

  @parameterized.parameters(jnp.bfloat16, jnp.float16)
  def test_low_precision_params_master_weights(self, param_dtype):
    """Low-precision params run loss_fn in param_dtype with float32 updates."""
    params = jnp.array([5.0, 5.0], dtype=param_dtype)
    dataset = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    flags = execution_plan.PerformanceFlags(dtype=np.float32)
    config = _make_config(iterations=20, noise_multiplier=0.0)
    optimizer = optax.sgd(0.001)

    def loss_fn(p, batch, prng):
      self.assertEqual(p.dtype, param_dtype)
      return _quadratic_loss(p, batch, prng)

    trainer = training.DPTrainer(
        config=config,
        performance_flags=flags,
        loss_fn=loss_fn,
        optimizer=optimizer,
    )
    state = trainer.fit(dataset, trainer.init(params, rng=0))

    self.assertEqual(state.params.dtype, jnp.float32)
    self.assertEqual(state.param_dtypes, jnp.dtype(param_dtype))
    self.assertTrue(jnp.all(state.params.astype(param_dtype) < params))


def _stochastic_loss(params, batch, prng):
  """Per-example quadratic loss with additive PRNG noise."""
  noise = jax.random.normal(prng, shape=params.shape)
  loss = jnp.mean((params + noise - batch) ** 2)
  return loss, {'loss': loss}


class DPTrainerInitTest(parameterized.TestCase):
  """Tests for DPTrainer.init."""

  def test_init_returns_training_state(self):
    """init() should return a TrainingState at step 0."""
    params = jnp.array([1.0, 2.0])
    config = _make_config(iterations=3)
    optimizer = optax.sgd(0.01)

    trainer = training.DPTrainer(
        config=config,
        loss_fn=_quadratic_loss,
        optimizer=optimizer,
    )
    state = trainer.init(params)

    self.assertIsInstance(state, training.TrainingState)
    self.assertEqual(int(state.step), 0)
    np.testing.assert_array_equal(state.params, params)

  @parameterized.named_parameters(
      ('noise', 1.0, 4, _quadratic_loss),
      ('batches', 0.0, 2, _quadratic_loss),
      ('loss', 0.0, 4, _stochastic_loss),
  )
  def test_init_rng_controls_noise_batches_and_loss(
      self, noise, participations, loss_fn
  ):
    """init(rng=...) seeds each stream in isolation and draws fresh on None."""
    params = jnp.array([1.0, 2.0])
    # Non-collinear examples prevent gradient clipping from collapsing distinct
    # batches onto identical updates (causing spurious fit() == fit() flakes).
    dataset = np.random.default_rng(0).normal(size=(16, 2)).astype(np.float32)
    config = _make_config(
        iterations=4,
        noise_multiplier=noise,
        expected_participations=participations,
    )
    trainer = training.DPTrainer(
        config=config, loss_fn=loss_fn, optimizer=optax.sgd(0.1)
    )

    fit = lambda rng=None: trainer.fit(dataset, trainer.init(params, rng=rng))
    np.testing.assert_allclose(fit(42).params, fit(42).params)
    gen = lambda: np.random.Generator(np.random.SFC64(42))
    np.testing.assert_allclose(fit(gen()).params, fit(gen()).params)
    self.assertFalse(jnp.allclose(fit(42).params, fit(99).params))
    self.assertFalse(jnp.allclose(fit().params, fit().params))

  def test_init_and_fit_raise_inside_jit(self):
    """DPTrainer.init and DPTrainer.fit must not be called inside jax.jit."""
    trainer = training.DPTrainer(
        config=_make_config(iterations=2),
        loss_fn=_quadratic_loss,
        optimizer=optax.sgd(0.1),
    )
    with self.assertRaises(RuntimeError):
      jax.jit(trainer.init)(jnp.ones(2))
    state = trainer.init(jnp.ones(2), rng=0)
    with self.assertRaises(RuntimeError):
      jax.jit(trainer.fit)(jnp.ones((4, 2)), state)


class DPTrainerPrecompileTest(parameterized.TestCase):
  """Tests for DPTrainer.precompile."""

  def test_precompile_returns_futures(self):
    """precompile() should return a dict of batch_size -> Future."""
    params = jnp.array([1.0, 2.0])
    dataset = np.array([[0.0, 0.0]] * 10)  # 10 examples.
    config = _make_config(iterations=5)
    optimizer = optax.sgd(0.01)

    trainer = training.DPTrainer(
        config=config,
        loss_fn=_quadratic_loss,
        optimizer=optimizer,
    )
    _, futures = _compilation.precompile(
        trainer, dataset, trainer.init(params), rng=np.random.default_rng(42)
    )

    self.assertIsInstance(futures, dict)
    self.assertNotEmpty(futures)
    for size, future in futures.items():
      self.assertIsInstance(size, int)
      self.assertGreater(size, 0)
      # Compilation should complete without error.
      future.result()

  def test_precompile_sizes_are_padded(self):
    """All precompiled sizes should be multiples of padding_multiple."""
    params = jnp.array([1.0])
    dataset = np.array([[0.0]] * 20)  # 20 examples.
    config = _make_config(iterations=10)
    optimizer = optax.sgd(0.01)
    padding_multiple = 8

    trainer = training.DPTrainer(
        config=config,
        loss_fn=_quadratic_loss,
        optimizer=optimizer,
        compilation_strategy=training.PadToMultiple(multiple=padding_multiple),
    )
    _, futures = _compilation.precompile(
        trainer, dataset, trainer.init(params), rng=np.random.default_rng(0)
    )

    for size in futures:
      self.assertEqual(size % padding_multiple, 0)

    # Wait for all compilations.
    for future in futures.values():
      future.result()

  def test_precompile_rng_not_consumed(self):
    """precompile should deep-copy the RNG, not consume the caller's."""
    params = jnp.array([1.0])
    dataset = np.array([[0.0]] * 5)  # 5 examples.
    config = _make_config(iterations=3)
    optimizer = optax.sgd(0.01)

    trainer = training.DPTrainer(
        config=config,
        loss_fn=_quadratic_loss,
        optimizer=optimizer,
    )

    rng = np.random.default_rng(42)
    state_before = rng.__getstate__()
    _, futures = _compilation.precompile(
        trainer, dataset, trainer.init(params), rng=rng
    )
    state_after = rng.__getstate__()

    # RNG should not have been consumed.
    np.testing.assert_equal(state_before, state_after)

    for future in futures.values():
      future.result()

  def test_precompile_with_shape_dtype_struct(self):
    """precompile() should work with abstract ShapeDtypeStruct inputs."""
    dataset = jax.ShapeDtypeStruct((5, 3), jnp.float32)
    config = _make_config(iterations=3)
    optimizer = optax.sgd(0.01)

    trainer = training.DPTrainer(
        config=config,
        loss_fn=_quadratic_loss,
        optimizer=optimizer,
    )
    state = trainer.init(jnp.zeros(3), rng=0)
    state = jax.tree.map(jax.ShapeDtypeStruct.like, state)
    _, futures = _compilation.precompile(
        trainer,
        dataset,
        state,
        rng=np.random.default_rng(0),
    )

    self.assertNotEmpty(futures)
    for future in futures.values():
      future.result()

  @parameterized.parameters(0, None)
  def test_fit_precompile_aot_compiles_all_sizes(self, rng):
    """precompile=True should AOT-compile once per unique batch size."""
    trace_count = [0]

    def loss_fn(params, batch, _):
      trace_count[0] += 1
      return jnp.mean((params - batch) ** 2), {}

    params = jnp.array([1.0])
    dataset = np.array([[i] for i in range(50)])

    # Use a stochastic batch strategy so precompile sees several batch sizes.
    # ``_FixedPlanConfig`` lets us inject a custom plan through the config API.
    plan = dataclasses.replace(
        _make_config(iterations=5).make(),
        batch_selection_strategy=batch_selection.CyclicPoissonSampling(0.5, 5),
    )
    trainer = training.DPTrainer(
        config=_FixedPlanConfig(plan),
        loss_fn=loss_fn,
        optimizer=optax.sgd(1),
        compilation_strategy=training.PadToMultiple(multiple=1),
    )

    with self.assertLogs(level='INFO') as logs:
      trainer.fit(dataset, trainer.init(params, rng=rng), precompile=True)
      for log in logs.output:
        self.assertIn('AOT-compiling train_step for batch size', log)
        self.assertNotIn('JIT-compiling train_step for batch size', log)
      self.assertLen(logs.output, trace_count[0])
      if rng == 0:
        self.assertEqual(trace_count[0], 5)

  def test_precompile_dedupes_shared_padded_sizes(self):
    """Steps sharing a padded size are lowered and compiled only once."""
    trace_count = [0]

    def loss_fn(params, batch, _):
      trace_count[0] += 1
      return jnp.mean((params - batch) ** 2), {}

    params = jnp.array([1.0])
    dataset = np.array([[i] for i in range(50)])

    # A padding multiple larger than any possible batch collapses every step to
    # the same padded size, so precompile must lower/compile exactly once even
    # though the run takes several (differently sized) steps.
    plan = dataclasses.replace(
        _make_config(iterations=5).make(),
        batch_selection_strategy=batch_selection.CyclicPoissonSampling(0.5, 5),
    )
    trainer = training.DPTrainer(
        config=_FixedPlanConfig(plan),
        loss_fn=loss_fn,
        optimizer=optax.sgd(1),
        compilation_strategy=training.PadToMultiple(multiple=64),
    )

    with self.assertLogs(level='INFO') as logs:
      trainer.fit(dataset, trainer.init(params, rng=0), precompile=True)

    aot = [l for l in logs.output if 'AOT-compiling train_step' in l]
    self.assertLen(aot, 1)
    self.assertEqual(trace_count[0], 1)

  @parameterized.parameters(jnp.bfloat16, jnp.float16, jnp.float32)
  def test_fit_precompile_low_precision_params(self, param_dtype):
    """precompile=True works when optax promotes low-precision moments."""
    params = jnp.ones((3,), dtype=param_dtype)
    dataset = np.zeros((10, 3), dtype=np.float32)
    trainer = training.DPTrainer(
        config=_make_config(iterations=5),
        loss_fn=_quadratic_loss,
        optimizer=optax.adamw(1e-3),
    )

    with self.assertLogs(level='INFO') as logs:
      state = trainer.fit(dataset, trainer.init(params, rng=0), precompile=True)

    self.assertEqual(int(state.step), 5)
    self.assertEqual(state.params.dtype, jnp.float32)
    self.assertEqual(state.param_dtypes, jnp.dtype(param_dtype))
    # AOT precompilation should be effective (no JIT cache misses).
    for log in logs.output:
      self.assertNotIn('Cache Miss', log)

  def test_default_pad_to_max_with_microbatch_size(self):
    """Default PadToMultiple() pads to max batch size rounded to microbatch."""
    params = jnp.ones((3,), dtype=jnp.float32)
    dataset = np.zeros((20, 3), dtype=np.float32)
    trainer = training.DPTrainer(
        config=_make_config(iterations=3),
        performance_flags=execution_plan.PerformanceFlags(microbatch_size=6),
        loss_fn=_quadratic_loss,
        optimizer=optax.sgd(0.01),
    )

    resolved, futures = _compilation.precompile(
        trainer, dataset, trainer.init(params), rng=np.random.default_rng(0)
    )
    self.assertEqual(resolved.compilation_strategy.multiple % 6, 0)
    self.assertLen(futures, 1)

    with self.assertLogs(level='INFO') as logs:
      state = trainer.fit(dataset, trainer.init(params, rng=0), precompile=True)

    self.assertEqual(int(state.step), 3)
    for log in logs.output:
      self.assertNotIn('Cache Miss', log)

  def test_incompatible_multiple_and_microbatch_size_raises(self):
    """PadToMultiple(multiple=4) with microbatch_size=6 raises ValueError."""
    params = jnp.ones((3,), dtype=jnp.float32)
    dataset = np.zeros((20, 3), dtype=np.float32)
    trainer = training.DPTrainer(
        config=_make_config(iterations=3),
        performance_flags=execution_plan.PerformanceFlags(microbatch_size=6),
        loss_fn=_quadratic_loss,
        optimizer=optax.sgd(0.01),
        compilation_strategy=training.PadToMultiple(multiple=4),
    )
    with self.assertRaisesRegex(ValueError, 'must be divisible by'):
      trainer.fit(dataset, trainer.init(params, rng=0))


class DPTrainerAutotuneTest(parameterized.TestCase):
  """CPU smoke test for microbatch_size autotuning."""

  def test_autotune_fit_runs_on_cpu(self):
    """fit() with autotuning selects a microbatch size and completes."""
    # On CPU ``memory_stats`` is unavailable, so autotuning falls back to
    # compile-success and picks the largest candidate that compiles.
    params = jnp.array([1.0, 2.0])
    dataset = np.array([[0.0, 0.0]] * 10)  # 10 examples.
    trainer = training.DPTrainer(
        config=_make_config(iterations=3),
        loss_fn=_quadratic_loss,
        optimizer=optax.sgd(0.01),
        compilation_strategy=training.AutotuneMicrobatch(),
    )

    with self.assertLogs(level='INFO') as logs:
      state = trainer.fit(dataset, trainer.init(params, rng=0))

    self.assertEqual(int(state.step), 3)
    self.assertTrue(any('fits; pad=' in log for log in logs.output))
    # Autotuning compiles the one fixed padded size ahead of time; the training
    # loop must reuse that step for every batch (no recompilation).
    for log in logs.output:
      self.assertNotIn('Cache Miss', log)


class ExtrapolateSeedTest(parameterized.TestCase):
  """Unit tests for the affine microbatch seed used by autotuning."""

  @parameterized.named_parameters(
      ('affine_exact', 1000.0, 2000.0, 8000.0, 8),
      ('zero_slope_all_fit', 0.0, 0.0, 5.0, 1024),
      ('seed_one_when_min_over_budget', 10.0, 20.0, 5.0, 1),
      ('decreasing_all_fit', 200.0, 100.0, 500.0, 1024),
  )
  def test_extrapolate_seed_cases(self, peak1, peak2, budget, expected):
    powers = [2**i for i in range(11)]
    seed = _compilation._extrapolate_seed(peak1, peak2, budget, powers)
    self.assertEqual(seed, expected)

  def test_extrapolate_seed_matches_brute_force(self):
    """Seed equals the brute-force largest power of two under the affine fit."""
    rng = np.random.default_rng(0)
    powers = [2**i for i in range(14)]
    for _ in range(1000):
      c0, c1 = rng.uniform(0, 1e6), rng.uniform(1, 1e4)
      budget = rng.uniform(0, c0 + c1 * powers[-1])
      expected = powers[0]
      for b in powers:
        if c0 + c1 * b <= budget:
          expected = b
      seed = _compilation._extrapolate_seed(
          c0 + c1, c0 + 2 * c1, budget, powers
      )
      self.assertEqual(seed, expected)


class _FakeDevice:
  """Stand-in JAX device with configurable memory_stats and topology attr."""

  def __init__(self, *, stats=None, stats_error=None, total=None):
    self._stats = stats
    self._stats_error = stats_error
    if total is not None:
      self.device_memory_bytes_limit = total

  def memory_stats(self):
    if self._stats_error is not None:
      raise self._stats_error
    return self._stats


class DeviceHbmLimitTest(parameterized.TestCase):
  """Unit tests for sourcing the per-chip HBM budget."""

  def _patch_devices(self, devices):
    self.enterContext(
        mock.patch.object(jax, 'local_devices', return_value=devices)
    )

  def test_prefers_bytes_limit_over_attribute(self):
    self._patch_devices([_FakeDevice(stats={'bytes_limit': 100}, total=999)])
    self.assertEqual(_compilation._device_hbm_limit(), 100)

  def test_falls_back_to_attribute_when_memory_stats_raises(self):
    self._patch_devices(
        [_FakeDevice(stats_error=RuntimeError('unsupported'), total=42)]
    )
    self.assertEqual(_compilation._device_hbm_limit(), 42)

  def test_falls_back_to_attribute_when_bytes_limit_missing(self):
    self._patch_devices([_FakeDevice(stats={}, total=42)])
    self.assertEqual(_compilation._device_hbm_limit(), 42)

  def test_none_when_neither_available(self):
    self._patch_devices([_FakeDevice(stats_error=RuntimeError('x'))])
    self.assertIsNone(_compilation._device_hbm_limit())

  def test_none_when_no_local_devices(self):
    self._patch_devices([])
    self.assertIsNone(_compilation._device_hbm_limit())


class DPTrainerCanaryAuditTest(parameterized.TestCase):
  """Tests for num_examples validation and empirical privacy auditing."""

  @parameterized.named_parameters(*_DATASET_TYPES)
  def test_num_examples_validation(self, to_dataset):
    params = jnp.array([1.0, 2.0])
    config = execution_plan.BandMFConfig.default(
        num_bands=1,
        iterations=2,
        noise_multiplier=1.0,
        expected_participations=2,
        num_examples=10,
    )
    trainer = training.DPTrainer(
        config=config,
        loss_fn=_quadratic_loss,
        optimizer=optax.sgd(0.1),
    )

    short_ds = to_dataset(np.zeros((8, 2), dtype=np.float32))
    with self.assertRaisesRegex(ValueError, 'num_examples=8.*expected 10'):
      trainer.fit(short_ds, trainer.init(params, rng=0))

    exact_ds = to_dataset(np.zeros((10, 2), dtype=np.float32))
    state = trainer.fit(exact_ds, trainer.init(params, rng=0))
    self.assertEqual(int(state.step), 2)

    long_ds = to_dataset(np.zeros((12, 2), dtype=np.float32))
    with self.assertRaisesRegex(ValueError, 'num_examples=12.*expected 10'):
      trainer.fit(long_ds, trainer.init(params, rng=0))

  @parameterized.parameters(True, False)
  def test_score_canaries(self, pass_untrained):
    init_params = jnp.array([0.0, 0.0])
    trained = jnp.array([2.0, 2.0])
    canaries = np.arange(10, dtype=np.float32).reshape(5, 2)
    untrained = init_params if pass_untrained else None
    kw = dict(microbatch_size=2, prng_key=jax.random.key(0))

    scores = training._score_canaries(
        _quadratic_loss, trained, canaries, untrained, **kw
    )
    l0 = np.mean((init_params - canaries) ** 2, axis=1) if pass_untrained else 0
    expected = l0 - np.mean((trained - canaries) ** 2, axis=1)
    np.testing.assert_allclose(scores, expected, rtol=1e-5, atol=1e-5)

  @parameterized.product(
      pass_untrained=[True, False],
      identical_canaries=[False, True],
  )
  def test_audit(self, pass_untrained, identical_canaries):
    init_params = jnp.array([0.0, 0.0])
    held_in = np.full((5, 2), 4.0, dtype=np.float32)
    held_out = held_in if identical_canaries else -held_in
    dataset = np.concatenate([np.zeros((4, 2), dtype=np.float32), held_in])

    trainer = training.DPTrainer(
        config=_make_config(iterations=5, noise_multiplier=0.0),
        performance_flags=execution_plan.PerformanceFlags(microbatch_size=2),
        loss_fn=_quadratic_loss,
        optimizer=optax.sgd(0.1),
    )

    state = trainer.fit(dataset, trainer.init(init_params, rng=0))
    untrained = init_params if pass_untrained else None
    auditor = training.audit(
        _quadratic_loss,
        state.params,
        held_in,
        held_out,
        untrained,
        microbatch_size=2,
    )
    expected_auroc = 0.5 if identical_canaries else 1.0
    self.assertAlmostEqual(float(auditor.attack_auroc()), expected_auroc)

  def test_audit_hoists_closed_over_constants(self):
    mesh = jax.sharding.Mesh(
        np.array(jax.devices()[:1]).reshape((1, 1)), ('replica', 'model')
    )
    sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec('model')
    )
    held_in = np.full((4, 2), 2.0, dtype=np.float32)

    with jax.set_mesh(mesh):
      frozen = jax.device_put(jnp.full((8, 2), 12345.0), sharding)
      untrained = jax.device_put(jnp.zeros((2,)), sharding)
      trained = jax.device_put(jnp.full((2,), 2.0), sharding)

      def loss_fn(params, batch, prng):
        del prng
        base = jnp.mean(frozen, axis=0) - 12345.0
        loss = jnp.mean((params + base - batch) ** 2)
        return loss, {'loss': loss}

      kw = dict(microbatch_size=2, prng_key=jax.random.key(0))
      with _compilation.hoist_closed_over_constants():
        lowered = training._score_canaries.lower(
            loss_fn, trained, held_in, untrained, **kw
        )
      self.assertNotIn('12345', lowered.as_text())

      hoist = _compilation.hoist_closed_over_constants
      with mock.patch.object(_compilation, hoist.__name__, wraps=hoist) as spy:
        auditor = training.audit(
            loss_fn, trained, held_in, -held_in, untrained, microbatch_size=2
        )
      spy.assert_called_once()
      self.assertAlmostEqual(float(auditor.attack_auroc()), 1.0)

  def test_deprecated_audit_prng_key_warns_and_matches_rng(self):
    held_in = np.full((4, 2), 2.0, dtype=np.float32)
    trained = jnp.full((2,), 2.0)

    def stochastic_loss(params, batch, prng):
      loss = jnp.mean((params - batch) ** 2) + jax.random.normal(prng)
      return loss, {'loss': loss}

    args = (stochastic_loss, trained, held_in, -held_in)
    with self.assertLogs(level='WARNING') as logs:
      auditor1 = training.audit(*args, prng_key=jax.random.key(0))
    self.assertTrue(any('deprecated' in m for m in logs.output))
    auditor2 = training.audit(*args, rng=0)
    np.testing.assert_allclose(
        auditor1._in_canary_scores, auditor2._in_canary_scores
    )
    np.testing.assert_allclose(
        auditor1._out_canary_scores, auditor2._out_canary_scores
    )


if __name__ == '__main__':
  absltest.main()
