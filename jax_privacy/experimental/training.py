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

import dataclasses
import functools
import itertools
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


# Use eq=False so jax.jit hashes by object ID (BandMFConfig holds an ndarray).
@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class DPTrainer:
  """Experimental DP trainer with decoupled gradient accumulation.

  Attributes:
    config: DP mechanism configuration.
    performance_flags: Performance-only flags (if ``microbatch_size`` is set, it
      must divide ``minibatch_size``).
    loss_fn: Per-example loss function matching ``training.LossFn``.
    optimizer: Plain Optax or ``AugmentedGradientTransformation`` optimizer.
    minibatch_size: Fixed batch size passed to each :meth:`grad_accum` call.
    padding_example: Optional single-example template for zero-padded slots.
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
  minibatch_size: int
  padding_example: Any = None

  def __post_init__(self):
    _validate.positive(minibatch_size=self.minibatch_size)
    if (mb := self.performance_flags.microbatch_size) is not None:
      _validate.divisible(
          minibatch_size=self.minibatch_size, microbatch_size=mb
      )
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
  ) -> training.TrainingState:
    """Runs the end-to-end DP training loop from ``state.step``."""
    _validate.jitted(False)
    num_examples, padding_example = _data_loading.prepare_dataset(
        dataset, self.padding_example
    )
    public_num_examples = getattr(self.config, 'num_examples', None)
    if public_num_examples is not None:
      _validate.equal(public_num_examples, num_examples=num_examples)

    rng = _random.default_rng(int(state.batch_seed.item()))
    init_accum = _make_accum_initializer(
        state.params, self.performance_flags.dtype
    )
    sharding = _compilation.batch_sharding(
        self.performance_flags.batch_axis_name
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
        # Allocate a fresh sharded zero buffer per step so Auto and Explicit
        # meshes both keep param shardings without complicating update_step.
        accum = init_accum(state.params)
        minibatch_aux_list: list[training.PerExampleAux] = []
        minibatches = batch_selection.split_and_pad_global_batch(
            indices,
            self.minibatch_size,
            microbatch_size=self.performance_flags.microbatch_size,
        )
        for minibatch_idx, minibatch_indices in enumerate(minibatches):
          minibatch, is_pad = _data_loading.load_batch(
              dataset,
              minibatch_indices,
              padding_example=padding_example,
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
