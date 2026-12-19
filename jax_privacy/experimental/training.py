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

from collections.abc import Callable, Iterator, Sequence
import concurrent.futures
import dataclasses
import functools
import itertools
import math
from typing import Any

import jax
from jax.experimental import multihost_utils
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

_BUCKET_POOL = concurrent.futures.ThreadPoolExecutor()


def _make_accum_initializer(params: training.Params, dtype: Any) -> Any:
  """Returns a jitted zero-accumulator initializer preserving param sharding."""
  shardings = jax.tree.map(lambda p: p.sharding, params)
  zero = functools.partial(optax.tree.zeros_like, dtype=dtype)
  return jax.jit(zero, out_shardings=shardings)


def _validate_bucket_ids(
    bucket_ids: np.ndarray, num_buckets: int | None
) -> None:
  """Validates integer dtype and range of bucket IDs."""
  _validate.ndim(1, bucket_ids=bucket_ids)
  if not np.issubdtype(bucket_ids.dtype, np.integer):
    raise ValueError(
        f'Expected integer bucket_ids, got dtype {bucket_ids.dtype}.'
    )
  if bucket_ids.size:
    bounds = np.array([bucket_ids.min(), bucket_ids.max()])
    if num_buckets is not None:
      _validate.in_range(0, num_buckets, closed='left', bucket_ids=bounds)
    else:
      _validate.non_negative(bucket_ids=bounds)


def _bucket_pad(example: Any, padding_example: Any, default_pad: Any) -> Any:
  """Returns zero-padding template for ``example`` or validates it."""
  if padding_example is None:
    return jax.tree.map(np.zeros_like, example)
  record = jax.tree.map(lambda x: np.expand_dims(x, 0), example)
  _validate.batched(record, padding_example)
  return default_pad


def _resolve_bucket_ids(
    indices: np.ndarray,
    get_bucket: Callable[[int], int],
    num_buckets: int | None,
) -> np.ndarray:
  """Computes and validates bucket IDs for ``indices`` across hosts."""
  if not indices.size:
    return np.empty(0, dtype=np.int32)
  n_hosts, pid = jax.process_count(), jax.process_index()
  chunk = math.ceil(len(indices) / n_hosts)
  my_indices = indices[pid * chunk : (pid + 1) * chunk].tolist()
  buckets = np.asarray(list(_BUCKET_POOL.map(get_bucket, my_indices)))
  if n_hosts > 1:
    # process_allgather recompiles per buffer length, so pad it to a power of 2.
    buf = np.full(1 << (chunk - 1).bit_length(), -1, dtype=np.int32)
    buf[: len(buckets)] = buckets
    gathered = multihost_utils.process_allgather(buf)
    buckets = gathered[:, :chunk].reshape(-1)[: len(indices)]
  _validate_bucket_ids(buckets, num_buckets)
  return buckets


def _iter_bucketed_minibatches(
    indices: np.ndarray,
    batch_bucket_ids: np.ndarray,
    minibatch_size: int | Sequence[int],
    microbatch_size: int | None,
    default_bucket: int,
) -> Iterator[tuple[int, np.ndarray]]:
  """Yields (bucket_id, minibatch_indices) pairs grouped by bucket."""
  is_seq = isinstance(minibatch_size, Sequence)
  # No sampled examples: yield one all-padding minibatch in default_bucket.
  for b in np.unique(batch_bucket_ids).tolist() or [default_bucket]:
    minibatches = batch_selection.split_and_pad_global_batch(
        indices[batch_bucket_ids == b],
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
    trainer.fit(dataset, state, bucket_ids=bucket_ids)  # or bucket_fn=...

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
    bucket_examples: Optional per-bucket padding templates (one single-example
      PyTree or ``jax.ShapeDtypeStruct`` per bucket). Mutually exclusive with
      ``padding_example``.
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
  bucket_examples: Sequence[Any] | None = None

  def __post_init__(self):
    is_seq = isinstance(self.minibatch_size, Sequence)
    sizes = self.minibatch_size if is_seq else (self.minibatch_size,)
    _validate.ndim(1, minibatch_size=sizes)
    _validate.non_empty(minibatch_size=sizes)
    _validate.positive(minibatch_size=sizes)
    if (examples := self.bucket_examples) is not None:
      if self.padding_example is not None:
        raise ValueError(
            'Specify at most one of padding_example or bucket_examples.'
        )
      if not isinstance(examples, Sequence):
        raise ValueError('bucket_examples must be a sequence of examples.')
      _validate.non_empty(bucket_examples=examples)
      if is_seq:
        _validate.equal(len(sizes), num_bucket_examples=len(examples))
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
      bucket_fn: Callable[[Any], int] | None = None,
      precompile: bool = False,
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
      bucket_fn: Optional deterministic function mapping a single-example PyTree
        to its bucket ID, called lazily on each step's sampled examples.
        Mutually exclusive with ``bucket_ids``.
      precompile: If ``True``, compiles :meth:`grad_accum` before the first step
        for every bucket whose shape is known by then, and reuses the compiled
        executables during training. ``bucket_fn`` only knows the bucket of
        ``dataset[0]`` upfront, so pass ``bucket_examples`` to cover every
        bucket; any other bucket compiles when first sampled.

    Returns:
      Final ``TrainingState``.
    """
    _validate.jitted(False)
    if bucket_ids is not None and bucket_fn is not None:
      raise ValueError('Specify at most one of bucket_ids or bucket_fn.')
    if (
        self._num_buckets is not None
        and bucket_ids is None
        and bucket_fn is None
    ):
      raise ValueError(
          'Per-bucket minibatch_size or bucket_examples requires bucket_ids'
          ' or bucket_fn.'
      )

    is_map = _data_loading.is_map_dataset(dataset)
    if self.bucket_examples is not None and is_map:
      padding_example = self.bucket_examples[0]
    else:
      padding_example = self.padding_example
    num_examples, default_pad = _data_loading.prepare_dataset(
        dataset, padding_example
    )
    if (n := getattr(self.config, 'num_examples', None)) is not None:
      _validate.equal(n, num_examples=num_examples)

    bucket_ids, pads, default_bucket, known_buckets = self._init_buckets(
        dataset, num_examples, default_pad, bucket_ids, bucket_fn
    )
    sharding = self._batch_sharding()
    rng = _random.default_rng(int(state.batch_seed.item()))
    init_accum = _make_accum_initializer(
        state.params, self.performance_flags.dtype
    )
    get_item = (
        dataset.__getitem__
        if is_map
        else lambda i: jax.tree.map(lambda x: x[i], dataset)
    )

    compiled = {}
    if precompile:
      accum_spec = jax.tree.map(
          lambda a, p: jax.ShapeDtypeStruct(
              a.shape, a.dtype, sharding=p.sharding
          ),
          jax.eval_shape(init_accum, state.params),
          state.params,
      )
      compiled = _compilation.precompile_grad_accum(
          self,
          dataset,
          state,
          accum_spec,
          {b: pads.get(b, default_pad) for b in known_buckets},
      )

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
        if bucket_fn is None:
          assert bucket_ids is not None
          batch_bucket_ids = bucket_ids[indices]
        else:
          batch_bucket_ids = _resolve_bucket_ids(
              indices, lambda i: bucket_fn(get_item(i)), self._num_buckets
          )

        # Allocate a fresh sharded zero buffer per step so Auto and Explicit
        # meshes both keep param shardings without complicating update_step.
        accum = init_accum(state.params)
        minibatch_aux_list: list[training.PerExampleAux] = []
        minibatches = _iter_bucketed_minibatches(
            indices,
            batch_bucket_ids,
            self.minibatch_size,
            microbatch_size=self.performance_flags.microbatch_size,
            default_bucket=default_bucket,
        )
        for minibatch_idx, (bucket, minibatch_indices) in enumerate(
            minibatches
        ):
          if bucket_fn is not None and is_map and bucket not in pads:
            pads[bucket] = _bucket_pad(
                dataset[int(minibatch_indices[0])],
                self.padding_example,
                default_pad,
            )
          minibatch, is_pad = _data_loading.load_batch(
              dataset,
              minibatch_indices,
              padding_example=pads.get(bucket, default_pad),
              sharding=sharding,
          )
          grad_accum = compiled.get(bucket, self.grad_accum)
          accum, minibatch_aux = grad_accum(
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

  @property
  def _num_buckets(self) -> int | None:
    """Returns the known bucket count, or None if unbounded."""
    if self.bucket_examples is not None:
      return len(self.bucket_examples)
    if isinstance(self.minibatch_size, Sequence):
      return len(self.minibatch_size)
    return None

  def _batch_sharding(self) -> jax.sharding.NamedSharding | None:
    """Returns batch sharding and validates minibatch_size divisibility."""
    axis_name = self.performance_flags.batch_axis_name
    sharding = _compilation.batch_sharding(axis_name)
    if sharding is not None and axis_name is not None:
      axes = (axis_name,) if isinstance(axis_name, str) else axis_name
      num_shards = math.prod(sharding.mesh.shape[a] for a in axes)
      for size in np.atleast_1d(self.minibatch_size):
        _validate.divisible(minibatch_size=size, num_batch_shards=num_shards)
    return sharding

  def _init_buckets(
      self,
      dataset: training.Dataset,
      num_examples: int,
      default_pad: Any,
      bucket_ids: np.typing.ArrayLike | None,
      bucket_fn: Callable[[Any], int] | None,
  ) -> tuple[np.ndarray | None, dict[int, Any], int, list[int]]:
    """Validates bucket args and returns (ids, pads, default, known)."""
    is_map = _data_loading.is_map_dataset(dataset)
    pads: dict[int, Any] = dict(enumerate(self.bucket_examples or ()))
    if bucket_ids is not None:
      bucket_ids = np.asarray(bucket_ids)
      _validate.equal((num_examples,), bucket_ids_shape=bucket_ids.shape)
      _validate_bucket_ids(bucket_ids, self._num_buckets)
      _validate.equal_across_hosts(bucket_ids=bucket_ids)
      unique_ids, first_idx = np.unique(bucket_ids, return_index=True)
      if is_map and not pads:
        pads = {
            b: _bucket_pad(dataset[i], self.padding_example, default_pad)
            for b, i in zip(unique_ids.tolist(), first_idx.tolist())
        }
      return bucket_ids, pads, int(unique_ids[0]), unique_ids.tolist()
    if bucket_fn is not None:
      ex0 = dataset[0] if is_map else jax.tree.map(lambda x: x[0], dataset)
      b0 = np.asarray([bucket_fn(ex0)])
      _validate_bucket_ids(b0, self._num_buckets)
      default_bucket = int(b0[0])
      if is_map and default_bucket not in pads:
        pads[default_bucket] = _bucket_pad(
            ex0, self.padding_example, default_pad
        )
      return None, pads, default_bucket, [default_bucket, *pads]
    return np.broadcast_to(0, num_examples), pads, 0, [0]
