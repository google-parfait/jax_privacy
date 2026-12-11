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

"""Experimental DP training loop with decoupled gradient accumulation.

Splits each global batch into fixed-size minibatches on the host and separates
per-minibatch clipped gradient accumulation (:meth:`DPTrainer.grad_accum`) from
noise addition and optimizer updates (:meth:`DPTrainer.update_step`).

Example Usage:

  >>> def loss_fn(params, batch, prng):
  ...   del prng
  ...   return jnp.mean((params - batch) ** 2), {}
  >>> cfg = execution_plan.BandMFConfig.default(1, 5, 5, noise_multiplier=0.0)
  >>> trainer = DPTrainer(
  ...     config=cfg, loss_fn=loss_fn, optimizer=optax.sgd(0.5),
  ...     minibatch_size=4,
  ... )
  >>> state = trainer.fit(np.ones((6, 2)), trainer.init(np.zeros(2), rng=0))
  >>> int(state.step)
  5
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import dataclasses
import functools
import itertools
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .. import _compilation
from .. import _data_loading
from .. import _random
from .. import _validate
from .. import batch_selection
from .. import execution_plan
from .. import optimizers as aug_optimizers
from .. import sharding_utils
from .. import training


def _make_accum_initializer(params: training.Params, dtype: Any) -> Any:
  """Returns a jitted zero-accumulator initializer preserving param sharding."""
  shardings = jax.tree.map(lambda p: p.sharding, params)
  zero = functools.partial(optax.tree.zeros_like, dtype=dtype)
  return jax.jit(zero, out_shardings=shardings)


def _iter_bucketed_minibatches(
    indices: np.ndarray,
    bucket_ids: np.ndarray,
    minibatch_size: int | Sequence[int],
    microbatch_size: int | None,
) -> Iterator[tuple[int, np.ndarray]]:
  """Yields (bucket_id, minibatch_indices) pairs grouped by bucket."""
  step_bucket_ids = bucket_ids[indices]
  is_seq = isinstance(minibatch_size, Sequence)
  # No sampled examples: yield one all-padding minibatch in the lowest bucket.
  for b in np.unique(step_bucket_ids).tolist() or [int(bucket_ids.min())]:
    minibatches = batch_selection.split_and_pad_global_batch(
        indices[step_bucket_ids == b],
        minibatch_size[b] if is_seq else minibatch_size,
        microbatch_size,
    )
    for minibatch_indices in minibatches:
      yield b, minibatch_indices


# Use eq=False so jax.jit hashes by object ID (BandMFConfig holds an ndarray).
@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class DPTrainer:
  """Experimental DP trainer with decoupled gradient accumulation.

  For shape bucketing, bucket lengths and their matching ``minibatch_size`` are
  fixed up front (shorter buckets can use larger minibatches), while each
  dataset's ``bucket_ids`` and padded records are prepared from those buckets
  and passed to :meth:`fit`:

  .. code-block:: python

    buckets = (512, 2048)  # Fixed bucket boundaries (for data prep).
    minibatch_size = (16, 4)  # Shorter buckets can fit larger minibatches.
    trainer = DPTrainer(..., minibatch_size=minibatch_size)

    # Scan data lengths to get bucket_ids, and pad each record to its bucket.
    bucket_ids = np.searchsorted(buckets, lengths)
    dataset = raw_dataset.map(lambda x: pad_to_bucket(x, buckets))
    trainer.fit(dataset, state, bucket_ids=bucket_ids)

  Attributes:
    config: DP mechanism configuration.
    performance_flags: Performance-only flags (if ``microbatch_size`` is set, it
      must divide every ``minibatch_size``).
    loss_fn: Per-example loss function matching ``training.LossFn``.
    optimizer: Plain Optax or ``AugmentedGradientTransformation`` optimizer.
    minibatch_size: Batch size per :meth:`grad_accum` call (one ``int``, or one
      size per bucket).
    padding_example: Optional zero-padding template (leave ``None`` for
      variable-shape buckets).
  """

  config: execution_plan.ExecutionPlanConfig
  performance_flags: execution_plan.PerformanceFlags = dataclasses.field(
      default_factory=execution_plan.PerformanceFlags
  )
  loss_fn: training.LossFn
  optimizer: (
      aug_optimizers.AugmentedGradientTransformation
      | optax.GradientTransformation
  )
  minibatch_size: int | Sequence[int]
  padding_example: Any = None

  def __post_init__(self):
    sizes = (
        self.minibatch_size
        if isinstance(self.minibatch_size, Sequence)
        else (self.minibatch_size,)
    )
    _validate.ndim(1, minibatch_size=sizes)
    _validate.non_empty(minibatch_size=sizes)
    _validate.positive(minibatch_size=sizes)
    if (mb := self.performance_flags.microbatch_size) is not None:
      for size in sizes:
        _validate.divisible(minibatch_size=size, microbatch_size=mb)
    # Build eagerly to fail fast on invalid configs and avoid tracing make().
    _ = self.plan

  @functools.cached_property
  def plan(self) -> execution_plan.DPExecutionPlan:
    """``DPExecutionPlan`` built from ``config`` and ``performance_flags``."""
    return self.config.make(self.performance_flags, rng=0)

  def init(
      self,
      params: training.Params,
      *,
      rng: np.random.Generator | int | None = None,
  ) -> training.TrainingState:
    """Initializes a ``TrainingState`` at step 0."""
    _validate.jitted(False)
    flags = self.performance_flags
    rng = _random.default_rng(flags.noise_seed if rng is None else rng)
    noise_seed, loss_seed, batch_seed = map(int, rng.integers(2**31, size=3))
    privatizer = self.config.make(flags, noise_seed).noise_addition_transform

    @jax.jit
    def _init(params):
      optimizer = aug_optimizers.as_augmented_optimizer(self.optimizer)
      if (specs := flags.param_specs) is not None:
        optimizer = sharding_utils.with_sharding_specs(optimizer, specs)
      param_dtypes = jax.tree.map(lambda x: x.dtype, params)
      master_params = optax.tree.cast(params, flags.dtype)
      return training.TrainingState(
          step=jnp.array(0, dtype=jnp.int32),
          params=master_params,
          opt_state=optimizer.init(master_params),
          noise_state=privatizer.init(master_params),
          loss_key=jax.random.key(loss_seed),
          batch_seed=jnp.array(batch_seed, dtype=jnp.int32),
          param_dtypes=param_dtypes,
      )

    return _init(params)

  @jax.jit(static_argnames=['self'], donate_argnames=['accum'])
  def grad_accum(
      self,
      state: training.TrainingState,
      accum: optax.ArrayTree,
      minibatch: training.Batch,
      is_padding_example: jax.Array,
      minibatch_idx: jax.Array | int,
  ) -> tuple[optax.ArrayTree, training.PerExampleAux]:
    """Computes clipped gradients for one minibatch and adds them to accum."""
    optimizer = aug_optimizers.as_augmented_optimizer(self.optimizer)
    pre_clip_fn = optimizer.pre_clipping_transform(state.opt_state)
    grad_fn = self.plan.clipped_grad(
        self.loss_fn,
        has_aux=True,
        return_values=True,
        return_grad_norms=True,
        pre_clipping_transform=pre_clip_fn,
        prng_argnum=2,
    )
    params = state.params
    if state.param_dtypes is not None:
      params = jax.tree.map(jnp.astype, params, state.param_dtypes)
    step_key = jax.random.fold_in(state.loss_key, state.step)
    minibatch_key = jax.random.fold_in(step_key, minibatch_idx)
    clipped_grad_sum, aux = grad_fn(
        params, minibatch, minibatch_key, is_padding_example=is_padding_example
    )
    return optax.tree.add(accum, clipped_grad_sum), aux

  @jax.jit(static_argnames=['self'], donate_argnames=['state'])
  def update_step(
      self, state: training.TrainingState, accum: optax.ArrayTree
  ) -> training.TrainingState:
    """Adds DP noise to ``accum`` and applies the optimizer update."""
    optimizer = aug_optimizers.as_augmented_optimizer(self.optimizer)
    dp_grad, new_noise_state = self.plan.noise_addition_transform.update(
        accum, state.noise_state
    )
    updates, new_opt_state = optimizer.update(
        dp_grad, state.opt_state, state.params
    )
    return training.TrainingState(
        step=state.step + 1,
        params=optax.apply_updates(state.params, updates),
        opt_state=new_opt_state,
        noise_state=new_noise_state,
        loss_key=state.loss_key,
        batch_seed=state.batch_seed,
        param_dtypes=state.param_dtypes,
    )

  def fit(
      self,
      dataset: training.Dataset,
      state: training.TrainingState,
      *,
      callback: training.CallbackFn | None = None,
      bucket_ids: np.typing.ArrayLike | None = None,
  ) -> training.TrainingState:
    """Runs the end-to-end DP training loop from ``state.step``.

    Args:
      dataset: The training dataset, either a PyTree of arrays whose first axis
        is the example dimension, or a ``grain.MapDataset`` (or
        ``grain.RandomAccessDataSource``) whose elements are single-example
        PyTrees.
      state: Initial or resumed ``TrainingState`` (e.g., from :meth:`init`).
        Training continues from ``state.step`` without loading the skipped
        batches. Its buffers are donated, so copy any arrays you want to keep
        before calling ``fit``.
      callback: Called after each step as ``callback(step, state, aux)``, where
        ``step`` is a Python int and ``aux`` concatenates the per-example
        outputs of the step's minibatches. When bucketing, ``aux`` rows are
        ordered by bucket rather than sampled order, and every leaf returned by
        ``loss_fn`` must have a bucket-independent shape.
      bucket_ids: Optional 1D array (non-negative integers of length
        ``num_examples``) indicating bucket IDs for each example. Buckets are
        pre-defined and IDs are pre-computed indexing which bucket each example
        belongs to. Records in the same bucket must share one PyTree structure,
        shape, and dtype. If given, ``minibatch_size`` can be a sequence (one
        size per bucket) or an ``int`` (same for all buckets); if omitted, all
        examples share one bucket.

    Returns:
      Final ``TrainingState``.
    """
    _validate.jitted(False)
    num_examples, default_pad = _data_loading.prepare_dataset(
        dataset, self.padding_example
    )
    public_num_examples = getattr(self.config, 'num_examples', None)
    if public_num_examples is not None:
      _validate.equal(public_num_examples, num_examples=num_examples)

    has_buckets = bucket_ids is not None
    if not has_buckets:
      if isinstance(self.minibatch_size, Sequence):
        raise ValueError('Sequence minibatch_size requires bucket_ids.')
      # Without bucket_ids, all examples share bucket 0 (a zero-memory view).
      bucket_ids = np.broadcast_to(0, num_examples)
      unique_ids = first_idx = np.zeros(1, dtype=int)
    else:
      bucket_ids = np.asarray(bucket_ids)
      if not np.issubdtype(bucket_ids.dtype, np.integer):
        raise ValueError(
            f'Expected integer bucket_ids, got dtype {bucket_ids.dtype}.'
        )
      _validate.equal((num_examples,), bucket_ids_shape=bucket_ids.shape)
      _validate.equal_across_hosts(bucket_ids=bucket_ids)
      unique_ids, first_idx = np.unique(bucket_ids, return_index=True)

    if isinstance(self.minibatch_size, Sequence):
      _validate.in_range(
          0, len(self.minibatch_size), closed='left', bucket_ids=unique_ids
      )
      sizes = self.minibatch_size
    else:
      _validate.non_negative(bucket_ids=unique_ids)
      sizes = (self.minibatch_size,)

    # MapDataset records may differ in shape across buckets: infer one zero
    # template per bucket, or verify explicit padding_example matches each one.
    pads = {}
    if has_buckets and _data_loading.is_map_dataset(dataset):
      for b, i in zip(unique_ids.tolist(), first_idx.tolist()):
        if self.padding_example is None:
          pads[b] = jax.tree.map(np.zeros_like, dataset[i])
        else:
          record = jax.tree.map(lambda x: np.expand_dims(x, 0), dataset[i])
          _validate.batched(record, self.padding_example)

    rng = _random.default_rng(int(state.batch_seed.item()))
    init_accum = _make_accum_initializer(
        state.params, self.performance_flags.dtype
    )
    axis_name = self.performance_flags.batch_axis_name
    sharding = _compilation.batch_sharding(axis_name)
    if sharding is not None and axis_name is not None:
      axes = (axis_name,) if isinstance(axis_name, str) else axis_name
      num_shards = math.prod(sharding.mesh.shape[a] for a in axes)
      for size in sizes:
        _validate.divisible(minibatch_size=size, num_batch_shards=num_shards)

    with _compilation.hoist_closed_over_constants():
      # Fast-forward to state.step on resume without loading skipped batches.
      step = int(state.step)
      index_iter = itertools.islice(
          self.plan.batch_selection_strategy.batch_iterator(
              num_examples, rng=rng
          ),
          step,
          None,
      )
      for indices in index_iter:
        # Allocate a fresh sharded zero buffer per step so Auto and Explicit
        # meshes both keep param shardings without complicating update_step.
        accum = init_accum(state.params)
        minibatch_aux_list: list[training.PerExampleAux] = []
        minibatches = _iter_bucketed_minibatches(
            indices,
            bucket_ids,
            self.minibatch_size,
            microbatch_size=self.performance_flags.microbatch_size,
        )
        for minibatch_idx, (bucket, minibatch_indices) in enumerate(
            minibatches
        ):
          minibatch, is_pad = _data_loading.load_batch(
              dataset,
              minibatch_indices,
              padding_example=pads.get(bucket, default_pad),
              sharding=sharding,
          )
          accum, minibatch_aux = self.grad_accum(
              state, accum, minibatch, is_pad, minibatch_idx
          )
          del minibatch, is_pad
          if callback is not None:
            minibatch_aux_list.append(minibatch_aux)
          else:
            del minibatch_aux

        state = self.update_step(state, accum)
        del accum
        step += 1
        if callback is not None:
          concat = lambda *xs: jnp.concatenate(xs, axis=0)
          aux = jax.tree.map(
              concat, minibatch_aux_list[0], *minibatch_aux_list[1:]
          )
          callback(step, state, aux)

    return state
