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

"""Module for defining DP Execution Plans.

# Writing General-Purpose DP Training Loops via DPExecutionPlan

This module introduces the :class:`~jax_privacy.execution_plan.DPExecutionPlan`,
an object designed to encapsulate the core components of a differentially
private (DP) mechanism.
The primary aim is to simplify the process of constructing and applying DP
mechanisms by packaging these components cohesively. A key benefit is the
assurance that, when used correctly, the combination of these components will
achieve the stated DP properties.

The design is framework-agnostic, specifying the essential pillars of a DP
mechanism—such as batch selection and noise addition—without tightly coupling
them to a specific training loop. Each component is exposed through a simple,
well-documented API, allowing for flexible integration into various frameworks
or direct use with JAX.

By programming against our DPExecutionPlan interface, it is easy to swap out
different components or entire mechanisms without changing the core training
loop logic. While the components are designed to work together, they can also be
used selectively. For instance, a researcher might choose to use only the noise
addition component if their dataset doesn't support the efficient random access
required by the batch selection strategy. Though this might invalidate the
formal DP guarantee, it can still be valuable for research or when a heuristic
quantification of privacy is acceptable. Ultimately, ``DPExecutionPlan`` aims to
free users to concentrate on their training pipeline setup, rather than on the
intricacies of correctly assembling DP components to achieve a desired privacy
guarantee.

# Selecting and using a DPExecutionPlan

Constructors for these plans are highly configurable, offering access to the
full capabilities of the underlying components while also providing sensible
defaults. Our primary entry point is currently
:class:`~jax_privacy.execution_plan.BandMFConfig`, with
:class:`~jax_privacy.execution_plan.BLTConfig` providing memory-efficient
streaming matrix factorization; more will become available in the future.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import enum
import functools
import math
from typing import Callable, Protocol

import dp_accounting
import jax
import numpy as np
import optax

from . import _random
from . import _validate
from . import accounting
from . import batch_selection
from . import clipping
from . import noise_addition
from . import sharding_utils
from .matrix_factorization import buffered_toeplitz
from .matrix_factorization import toeplitz

NeighboringRelation = dp_accounting.NeighboringRelation
AccountantFn = Callable[[NeighboringRelation], dp_accounting.PrivacyAccountant]


class SamplingStrategy(enum.StrEnum):
  """Specifies the batch selection strategy for ``BandMFConfig``."""

  CYCLIC_POISSON = enum.auto()
  CYCLIC_RANDOM_ALLOCATION = enum.auto()
  MIN_SEP_POISSON = enum.auto()
  MIN_SEP_RANDOM_ALLOCATION = enum.auto()


@dataclasses.dataclass(frozen=True)
class PerformanceFlags:
  """Performance-only flags that do not affect mechanism behavior or privacy.

  These flags control implementation details such as numerical precision,
  sharding strategy, and memory/compute trade-offs. Changing them should
  not alter the privacy properties or the mathematical definition of the
  DP mechanism.

  Attributes:
    dtype: The dtype to use for noise generation and gradient aggregation.
    noise_seed: Deprecated; pass ``rng`` to
      :meth:`~jax_privacy.execution_plan.ExecutionPlanConfig.make` or
      :meth:`~jax_privacy.training.DPTrainer.init` instead.
    intermediate_strategy: Strategy for generating intermediate noise, controls
      sharding behavior for noise addition.
    microbatch_size: If set, per-example gradient computation is broken into
      sequential microbatches to reduce peak memory at the cost of compute.
    batch_axis_name: Mesh axis name (or tuple of axis names) along which the
      batch dimension is sharded in SPMD settings.
    spmd_axis_name: Deprecated alias for ``batch_axis_name``.
    keep_batch_dim: Whether to keep the batch dimension when computing
      per-example gradients.
    param_specs: Optional PyTree of ``jax.sharding.PartitionSpec`` (or prefix
      thereof) matching the parameter PyTree structure. When set, wraps the
      noise addition transform with
      :func:`~jax_privacy.sharding_utils.with_sharding_specs`.
  """

  dtype: jax.typing.DTypeLike = np.float32
  # Deprecated; pass rng to config.make() or DPTrainer.init() instead.
  noise_seed: int | None = None
  intermediate_strategy: noise_addition.ShardingStrategies = (
      noise_addition.ShardingStrategies.DEFAULT
  )
  microbatch_size: int | None = None
  batch_axis_name: str | tuple[str, ...] | None = None
  # Deprecated alias for batch_axis_name; remove in next release.
  spmd_axis_name: str | tuple[str, ...] | None = None
  keep_batch_dim: bool = True
  param_specs: sharding_utils.PartitionSpecPyTree | None = None

  def __post_init__(self):
    # Logs a deprecation warning as a side effect when noise_seed is set.
    _random.resolve_rng(noise_seed=self.noise_seed)
    if self.spmd_axis_name is not None:
      if self.batch_axis_name is not None:
        raise ValueError('Cannot set both batch_axis_name and spmd_axis_name.')
      object.__setattr__(self, 'batch_axis_name', self.spmd_axis_name)


@dataclasses.dataclass(frozen=True)
class DPExecutionPlan:
  """Class for defining a DP execution plan.

  A DP execution plan consists of a collection of components which when used
  together in the expected manner determine the DP guarantee, along with a
  DpEvent which precisely quantifies it. If constructed via one of the
  ExecutionPlanConfig classes defined in this module, then the ``dp_event`` can
  be trusted as having been formally verified by the JAX Privacy authors.

  In pseudo-code, the components of this dataclass should roughly be used as
  follows:

  .. code-block:: python

    plan = ... # Plan depending on the flavor of DP training you want
    noise_state = plan.noise_addition_transform.init(...)
    batch_sampler = plan.batch_selection_strategy
    for indices in batch_sampler.batch_iterator(num_examples):
      batch = data.select(indices)
      grad_fn = plan.clipped_grad(loss_fn)
      clipped_grad_sum = grad_fn(params, batch, ...)

      dp_grad, noise_state = plan.noise_addition_transform.update(
          clipped_grad_sum, noise_state
      )
      # Sensitive, discard immediately after use.
      del indices, batch, clipped_grad_sum
      # Arbitrary post-processing of dp_grad.

  If possible, we recommend coupling the batch selection, clipped aggregation,
  and noise addition components as tightly as possible to ensure sensitive
  objects are not intercepted and used unintentionally. For example, it is
  critical that no modification is applied to the ``clipped_grad_sum`` (such as
  scaling) before the noise_addition_transform is applied, as such a
  modification could invalidate the DP guarantee because the noise is
  calibrated based on the sensitivity of the clipped_grad_sum.

  Attributes:
    clipped_grad: A function with a similar signature to
      :func:`jax.value_and_grad`, but computes a sum of per-example clipped
      gradients.
    batch_selection_strategy: Determines how batches are formed in each
      iteration.
    noise_addition_transform: Stateful transformation that adds noise to clipped
      and aggregated gradients after each iteration.
    dp_event: Characterizes the mechanism in terms of primitive building blocks
      that dp_accounting knows how to analyze.
    neighboring_relation: The DP neighboring relation assumed by this mechanism.
  """

  clipped_grad: Callable[..., clipping.BoundedSensitivityCallable]
  batch_selection_strategy: batch_selection.BatchSelectionStrategy
  noise_addition_transform: optax.GradientTransformation
  dp_event: dp_accounting.DpEvent
  neighboring_relation: NeighboringRelation


# TODO: Consider a public dp_event (and neighboring_relation) on
# calibrated configs, so callers that only need accounting (custom calibration,
# privacy reports) need not call make().
class ExecutionPlanConfig(Protocol):
  """Protocol for configs that build a ``DPExecutionPlan``.

  Any config that produces a
  :class:`~jax_privacy.execution_plan.DPExecutionPlan` from
  :class:`~jax_privacy.execution_plan.PerformanceFlags` satisfies this protocol
  (e.g. :class:`~jax_privacy.execution_plan.BandMFConfig` or
  :class:`~jax_privacy.execution_plan.BLTConfig`).
  Consuming a config rather than a pre-built plan lets callers read
  performance-only settings (such as the aggregation ``dtype``) directly from
  the :class:`~jax_privacy.execution_plan.PerformanceFlags` without
  materializing the plan.
  """

  def make(
      self,
      performance_flags: PerformanceFlags | None = None,
      rng: np.random.Generator | int | None = None,
      *,
      noise_seed: int | None = None,
  ) -> DPExecutionPlan:
    """Returns a ``DPExecutionPlan`` configured with ``performance_flags``.

    Args:
      performance_flags: Optional performance flags controlling implementation
        details such as ``dtype``, sharding, and microbatching.
      rng: Optional random seed or ``numpy.random.Generator`` for the
        noise-addition RNG. If ``None``, a fresh random seed is drawn; pass an
        explicit seed or generator for deterministic runs (and keep it secret in
        production deployments).
      noise_seed: Deprecated; use ``rng`` instead.
    """


@dataclasses.dataclass(frozen=True, kw_only=True)
class BandMFConfig:
  """Configuration for an Amplified BandMF-based DPExecutionPlan.

  This config is designed to be fully serializable, defined in terms of simple
  types. The config can be created with or without a ``noise_multiplier``. If
  created without one, call ``calibrate()`` to obtain a new config with a
  ``noise_multiplier`` calibrated to a target (epsilon, delta) guarantee.

  Example Usage (Calibrate from epsilon/delta):
    >>> config = BandMFConfig.default(  # doctest: +SKIP
    ...   num_bands=1, iterations=1000, expected_participations=100,
    ... ).calibrate(epsilon=1.0, delta=1e-5)

  Example Usage (Direct noise_multiplier):
    >>> config = BandMFConfig.default(
    ...   num_bands=1, iterations=1000, expected_participations=100,
    ...   noise_multiplier=1.0,
    ... )

  Example Usage (BandMF with custom strategy):
    >>> config = BandMFConfig(  # doctest: +SKIP
    ...   strategy=np.array([1.0, 0.5, 0.2]),
    ...   iterations=1000, expected_participations=400,
    ... ).calibrate(epsilon=1.0, delta=1e-5)

  Example Usage (DP-SGD with random allocation instead of Poisson sampling):
    >>> config = BandMFConfig.default(  # doctest: +SKIP
    ...   num_bands=1, iterations=1000, expected_participations=100,
    ...   sampling_strategy=SamplingStrategy.CYCLIC_RANDOM_ALLOCATION,
    ... ).calibrate(epsilon=1.0, delta=1e-5)

  References: `Choquette-Choo et al. (2023) <https://arxiv.org/abs/2306.08153>`_
  and `McKenna (2024) <https://arxiv.org/abs/2405.15913>`_.

  Attributes:
    iterations: The number of iterations the mechanism is defined for. Tip: Set
      this to be a multiple of ``num_bands`` for the best utility.
    expected_participations: The expected number of times each example
      participates across all iterations.
    strategy: The Toeplitz coefficients of the BandMF strategy matrix.
    noise_multiplier: The ratio of noise standard deviation to the query
      sensitivity. The actual noise stddev is determined by this value, the
      query sensitivity, and the strategy matrix column norm. If not set, use
      ``calibrate()`` to automatically determine it from target (epsilon, delta)
      privacy parameters.
    l2_clip_norm: The maximum L2 norm of the per-example gradients.
    rescale_to_unit_norm: Divide the clipped gradient by the ``l2_clip_norm``.
    normalize_by: Divide the sum-of-clipped gradients by this value.
    truncated_batch_size: If using truncated Poisson sampling, the maximum batch
      size to truncate to. If set, the ``plan.batch_selection_strategy`` will
      always return batches of size at most ``truncated_batch_size``, and
      accounting will be based on truncated Poisson sampling (`Choquette-Choo et
      al. (2025) <https://arxiv.org/abs/2508.15089>`_). Only supported with
      :attr:`~jax_privacy.execution_plan.SamplingStrategy.CYCLIC_POISSON`.
    num_examples: The number of examples in the dataset. Required when
      ``truncated_batch_size`` is set. Only set when the dataset size is
      considered public, non-sensitive information (e.g., when using zero-out
      adjacency rather than add-remove). If specified, the dataset will be
      partitioned using
      :attr:`~jax_privacy.batch_selection.PartitionType.EQUAL_SPLIT`, and
      otherwise it will be partitioned using
      :attr:`~jax_privacy.batch_selection.PartitionType.INDEPENDENT`. Only
      supported with
      :attr:`~jax_privacy.execution_plan.SamplingStrategy.CYCLIC_POISSON`,
      because accounting for other strategies assumes the add-or-remove-one
      adjacency notion.
    column_normalize: Whether to column-normalize the strategy matrix. If True,
      each column of the realized strategy matrix is rescaled to have L2 norm
      1.0, which makes the mechanism invariant to the scale of `strategy`.
    sampling_strategy: The batch selection strategy to use. Defaults to
      :attr:`~jax_privacy.execution_plan.SamplingStrategy.CYCLIC_POISSON`.
  """

  iterations: int
  expected_participations: float
  strategy: np.typing.ArrayLike
  noise_multiplier: float | None = None
  l2_clip_norm: float = 1.0
  rescale_to_unit_norm: bool = True
  normalize_by: float = 1.0
  truncated_batch_size: int | None = None
  num_examples: int | None = None
  column_normalize: bool = False
  sampling_strategy: SamplingStrategy = SamplingStrategy.CYCLIC_POISSON

  def __post_init__(self):
    _validate.non_negative(
        iterations=self.iterations,
        l2_clip_norm=self.l2_clip_norm,
        normalize_by=self.normalize_by,
    )
    if self.rescale_to_unit_norm:
      _validate.finite(
          context='l2_clip_norm must be finite when rescale_to_unit_norm=True.',
          l2_clip_norm=self.l2_clip_norm,
      )
    _validate.bounded_1d(self.strategy, self.iterations)
    if self.sampling_strategy == SamplingStrategy.CYCLIC_RANDOM_ALLOCATION:
      max_participations = math.ceil(self.iterations / self.num_bands)
    else:
      max_participations = self.iterations // self.num_bands
    _validate.in_range(
        0,
        max_participations,
        expected_participations=self.expected_participations,
    )
    if self.noise_multiplier is not None:
      _validate.non_negative(noise_multiplier=self.noise_multiplier)
      if self.noise_multiplier > 0:
        _validate.finite(
            context='Noise stddev scales with it when noise_multiplier > 0.',
            l2_clip_norm=self.l2_clip_norm,
        )
    if self.truncated_batch_size is not None:
      _validate.non_negative(truncated_batch_size=self.truncated_batch_size)
      _validate.not_none(
          context='Required when truncated_batch_size is set.',
          num_examples=self.num_examples,
      )
    if self.num_examples is not None:
      _validate.non_negative(num_examples=self.num_examples)
    if self.sampling_strategy != SamplingStrategy.CYCLIC_POISSON:
      _validate.is_none(
          context=f'Not supported with {self.sampling_strategy.name}.',
          truncated_batch_size=self.truncated_batch_size,
          num_examples=self.num_examples,
      )
    _ = self.batch_selection_strategy

  @property
  def _max_column_norm(self) -> float:
    """Maximum L2 column norm of the realized strategy matrix."""
    if self.column_normalize:
      return 1.0
    return float(np.linalg.norm(self.strategy))

  @property
  def num_bands(self) -> int:
    """The number of bands in the strategy matrix."""
    return len(self.strategy)

  # TODO: Remove this property. Error computation belongs in
  # matrix_factorization.
  @property
  def rmse(self) -> float:
    """Root mean squared error of the mechanism on the prefix-sum workload.

    Requires the config to be calibrated (``noise_multiplier`` must be set).
    The actual noise stddev is noise_multiplier * max_column_norm (see
    `make`), so the error includes the same column norm factor and is
    invariant to the scale of the strategy. This method normalizes by
    ``expected_participations`` so that you can fairly compare RMSE across
    instances with different expected participations.

    Returns:
      The RMSE per query, in units of the clipped gradient.

    Raises:
      ValueError: If ``noise_multiplier`` has not been set.
      NotImplementedError: If ``column_normalize`` is True.
    """
    self._check_calibrated()
    if self.column_normalize:
      raise NotImplementedError(
          'Exact RMSE calculation with column_normalize=True is not supported.'
      )
    strategy = np.asarray(self.strategy)
    errors = toeplitz.per_query_error(strategy_coef=strategy, n=self.iterations)
    coefficient = (
        self.noise_multiplier
        * self._max_column_norm
        / self.expected_participations
    )
    return float(coefficient * np.sqrt(np.mean(errors)))

  @property
  def _neighboring_relation(self) -> NeighboringRelation:
    """Returns the neighboring relation for the config."""
    if self.num_examples is not None:
      return NeighboringRelation.REPLACE_SPECIAL
    return NeighboringRelation.ADD_OR_REMOVE_ONE

  @property
  def _partition_type(self) -> batch_selection.PartitionType:
    """Returns the partition type for the config."""
    if self.num_examples is not None:
      return batch_selection.PartitionType.EQUAL_SPLIT
    return batch_selection.PartitionType.INDEPENDENT

  @property
  def batch_selection_strategy(self) -> batch_selection.BatchSelectionStrategy:
    """Returns the batch selection strategy for this configuration."""
    t, e, b = self.iterations, self.expected_participations, self.num_bands
    k = max(1, math.ceil(e))
    q = e / k
    match self.sampling_strategy:
      case SamplingStrategy.CYCLIC_POISSON:
        return batch_selection.CyclicPoissonSampling(
            e * b / t, t, self.truncated_batch_size, b, self._partition_type
        )
      case SamplingStrategy.MIN_SEP_POISSON:
        # Validation ensures 1 <= b <= t and e * b <= t, so denom >= max(e, 1).
        denom = t - e * (b - 1)
        assert denom >= max(e, 1)
        return batch_selection.BMinSepSampling(e / denom, t, b)
      case SamplingStrategy.CYCLIC_RANDOM_ALLOCATION:
        # TODO: b/components/1686424 - Consider unifying PartitionType and
        # SamplingStrategy, as INDEPENDENT here gives nested random allocation.
        return batch_selection.RandomAllocationSampling(
            k, t, b, partition_type=self._partition_type, sampling_prob=q
        )
      case SamplingStrategy.MIN_SEP_RANDOM_ALLOCATION:
        return batch_selection.MinSepRandomAllocation(
            k, t, b, random_rotation=True, sampling_prob=q
        )
    raise ValueError(f'Unsupported sampling_strategy: {self.sampling_strategy}')

  def _get_dp_event(self, noise_multiplier: float) -> dp_accounting.DpEvent:
    """Returns a DpEvent for the BandMF mechanism."""
    # noise_multiplier is relative to the sensitivity of one participation,
    # which is what the accounting functions below expect: they assume a
    # strategy matrix with maximum column norm one, and make() scales the
    # noise by the actual maximum column norm.
    if noise_multiplier == 0.0 or np.isinf(self.l2_clip_norm):
      return dp_accounting.NonPrivateDpEvent()
    match self.sampling_strategy:
      case SamplingStrategy.CYCLIC_RANDOM_ALLOCATION:
        if not float(self.expected_participations).is_integer():
          return dp_accounting.UnsupportedDpEvent()
        return accounting.random_allocation_bandmf_event(
            noise_multiplier=noise_multiplier,
            iterations=self.iterations,
            num_bands=self.num_bands,
            total_participations=int(self.expected_participations),
        )
      case SamplingStrategy.CYCLIC_POISSON:
        sampling_prob = (
            self.expected_participations * self.num_bands / self.iterations
        )
        if self.truncated_batch_size:
          group_size = self.num_examples // self.num_bands
          return accounting.truncated_amplified_bandmf_event(
              noise_multiplier=noise_multiplier,
              iterations=self.iterations,
              num_bands=self.num_bands,
              largest_group_size=group_size,
              sampling_prob=sampling_prob,
              truncated_batch_size=self.truncated_batch_size,
          )
        else:
          return accounting.amplified_bandmf_event(
              noise_multiplier=noise_multiplier,
              iterations=self.iterations,
              num_bands=self.num_bands,
              sampling_prob=sampling_prob,
          )
      case (
          SamplingStrategy.MIN_SEP_POISSON
          | SamplingStrategy.MIN_SEP_RANDOM_ALLOCATION
      ):
        return dp_accounting.UnsupportedDpEvent()
    raise ValueError(f'Unsupported sampling_strategy: {self.sampling_strategy}')

  def _check_calibrated(self) -> None:
    """Raises ValueError if noise_multiplier has not been set."""
    _validate.not_none(
        'Call calibrate() or provide noise_multiplier directly.',
        noise_multiplier=self.noise_multiplier,
    )

  def calibrate(
      self,
      *,
      epsilon: float,
      delta: float,
      tol: float | None = None,
      accountant_fn: AccountantFn = dp_accounting.pld.PLDAccountant,
  ) -> BandMFConfig:
    """Returns a new config with a calibrated ``noise_multiplier``.

    Only ``noise_multiplier`` changes; any value already set is replaced.

    Args:
      epsilon: The target privacy budget.
      delta: The target privacy failure probability.
      tol: The tolerance in ``noise_multiplier`` space for the calibration
        binary search. Defaults to 1e-6 if not specified.
      accountant_fn: A function that returns a fresh privacy accountant used for
        calibration given a neighboring relation. Defaults to
        :class:`~dp_accounting.pld.PLDAccountant`.

    Returns:
      A new BandMFConfig with calibrated ``noise_multiplier``.
    """
    # Design note: This method ends up being duplicated in most *Config
    # classes. This is probably fine for now; having this as a method allows
    # for nice user syntax via Config.default(...).calibrate(...), and
    # the duplication means the documentation is explicit and easy to find.
    # So for now, we accept the code duplication and just keep the
    # implementations consistent.

    _validate.finite(
        context='Cannot calibrate noise for unbounded sensitivity.',
        l2_clip_norm=self.l2_clip_norm,
    )
    noise_multiplier = dp_accounting.calibrate_dp_mechanism(
        make_fresh_accountant=lambda: accountant_fn(self._neighboring_relation),
        make_event_from_param=self._get_dp_event,
        target_epsilon=epsilon,
        target_delta=delta,
        tol=tol,
    )
    return dataclasses.replace(self, noise_multiplier=noise_multiplier)

  @classmethod
  def default(
      cls,
      num_bands: int,
      iterations: int,
      expected_participations: float,
      strategy_optimization_steps: int = 500,
      **kwargs,
  ) -> BandMFConfig:
    """Returns a BandMFConfig with an RMSE-optimized strategy.

    Note that the strategy is optimized without accounting for privacy
    amplification. See ``BandMFConfig`` for the full list of keyword arguments.

    Args:
      num_bands: The number of bands in the strategy matrix.
      iterations: The number of iterations the mechanism is defined for.
      expected_participations: The expected number of times each example
        participates across all iterations.
      strategy_optimization_steps: The number of optimization steps to use for
        the strategy matrix.
      **kwargs: Keyword arguments to pass to ``BandMFConfig``.

    Returns:
      A BandMFConfig with an RMSE-optimized strategy.
    """
    strategy = toeplitz.optimize_banded_toeplitz(
        n=iterations,
        bands=num_bands,
        max_optimizer_steps=strategy_optimization_steps,
    )
    return BandMFConfig(
        iterations=iterations,
        expected_participations=expected_participations,
        strategy=strategy,
        **kwargs,
    )

  def make(
      self,
      performance_flags: PerformanceFlags | None = None,
      rng: np.random.Generator | int | None = None,
      *,
      noise_seed: int | None = None,
  ) -> DPExecutionPlan:
    """Returns a DP execution plan for the given BandMF mechanism config.

    Args:
      performance_flags: Optional performance flags that control implementation
        details such as ``dtype``, ``sharding``, and ``microbatching``. If
        ``None``, default values are used for all performance flags.
      rng: Optional random seed or ``numpy.random.Generator`` used for noise
        addition. If ``None``, a fresh random seed is drawn; pass an explicit
        seed or generator for deterministic runs (and keep it secret in
        production deployments).
      noise_seed: Deprecated; use ``rng`` instead.

    Returns:
      A DPExecutionPlan configured from this config and the given performance
      flags.

    Raises:
      ValueError: If ``noise_multiplier`` has not been set.
    """
    self._check_calibrated()
    if performance_flags is None:
      performance_flags = PerformanceFlags()
    rng = _random.resolve_rng(rng, noise_seed=noise_seed)
    if rng is None:
      rng = performance_flags.noise_seed

    @functools.wraps(clipping.clipped_grad)
    def clipped_grad_transform(*args, **kwargs):
      return clipping.clipped_grad(
          *args,
          **kwargs,
          l2_clip_norm=self.l2_clip_norm,
          normalize_by=self.normalize_by,
          rescale_to_unit_norm=self.rescale_to_unit_norm,
          dtype=performance_flags.dtype,
          microbatch_size=performance_flags.microbatch_size,
          spmd_axis_name=performance_flags.batch_axis_name,
          keep_batch_dim=performance_flags.keep_batch_dim,
      )

    dp_event = self._get_dp_event(self.noise_multiplier)
    if self.noise_multiplier == 0.0:
      # The matrix-factorization path below does not handle the noise-free
      # case: when l2_clip_norm=inf the sensitivity is inf, so
      # stddev = 0 * inf = nan and training diverges instead of adding zero
      # noise as intended. Hence we use an identity privatizer, letting a
      # noise-free BandMF config serve as a control in experiments.
      privatizer = optax.identity()
    else:
      column_normalize_for_n = (
          self.iterations if self.column_normalize else None
      )
      # Keep closed-over Toeplitz coefficients uncommitted so shard_map in
      # with_sharding_specs does not see AxisType.Auto constants; np.asarray
      # strips any mesh sharding already attached to self.strategy.
      with jax.set_mesh(None):
        strategy = np.asarray(self.strategy, dtype=performance_flags.dtype)
        noising_matrix = toeplitz.inverse_as_streaming_matrix(
            strategy, column_normalize_for_n
        )

      query_sensitivity = clipped_grad_transform(lambda: None).sensitivity()
      privatizer = noise_addition.matrix_factorization_privatizer(
          noising_matrix,
          stddev=float(
              self.noise_multiplier * query_sensitivity * self._max_column_norm
          ),
          rng=rng,
          dtype=performance_flags.dtype,
          intermediate_strategy=performance_flags.intermediate_strategy,
      )
      if performance_flags.param_specs is not None:
        privatizer = sharding_utils.with_sharding_specs(
            privatizer, performance_flags.param_specs
        )

    return DPExecutionPlan(
        clipped_grad=clipped_grad_transform,
        batch_selection_strategy=self.batch_selection_strategy,
        noise_addition_transform=privatizer,
        dp_event=dp_event,
        neighboring_relation=self._neighboring_relation,
    )


class BLTSamplingStrategy(enum.StrEnum):
  """Specifies the batch selection strategy for ``BLTConfig``.

  This also determines the privacy accounting approach (in particular, whether
  or not privacy amplification is used). See each strategy entry for details,
  and the `batch selection summary table
  <https://jax-privacy.readthedocs.io/en/latest/batch_selection.html#summary-table>`_
  for the research background of each strategy.
  """

  FIXED_ORDER = enum.auto()
  """Shuffle once, then cycle through the same fixed order every epoch.

  Examples are shuffled into ``min_sep`` equal-size batches, which are visited
  in the same round-robin order in every epoch ("Fixed-order + multi-epoch"
  row), via :class:`~jax_privacy.batch_selection.CyclicPoissonSampling` with
  ``sampling_prob=1`` and ``partition_type=EQUAL_SPLIT``. The order is not
  reshuffled between epochs, since that could place an example's
  participations less than ``min_sep`` iterations apart. Equal-size batches
  require the dataset size to be public (``REPLACE_SPECIAL`` adjacency), and
  ``num_examples % min_sep`` examples are discarded. Uses unamplified
  Gaussian accounting.
  """

  BALLS_IN_BINS = enum.auto()
  """Assign each example to a uniformly random batch slot within each cycle.

  Each example is independently assigned to one of ``min_sep`` bins uniformly
  at random, and bins participate in round-robin order ("Balls-in-bins" row),
  via :class:`~jax_privacy.batch_selection.BallsInBinsSampling`. Batch sizes
  vary, but the dataset size need not be public (``ADD_OR_REMOVE_ONE``
  adjacency). The ``dp_event`` is the same unamplified Gaussian mechanism as
  :attr:`FIXED_ORDER`, which is a valid upper bound; tighter amplified Monte
  Carlo accounting for this strategy is available via
  :mod:`~jax_privacy.experimental.monte_carlo`.
  """

  POISSON_SINGLE_EPOCH = enum.auto()
  """Single-epoch Poisson sampling with closed-form amplified accounting.

  Requires ``min_sep == iterations``. Each example is assigned to one
  uniformly random iteration and included in that batch independently with
  probability ``sampling_prob`` ("Cyclic Poisson (BandMF)" row), via
  :class:`~jax_privacy.batch_selection.CyclicPoissonSampling` with
  ``cycle_length=iterations``. Every lower-triangular strategy matrix is
  ``iterations``-banded, so
  :func:`~jax_privacy.accounting.amplified_bandmf_event` applies and gives
  amplification by subsampling (`Choquette-Choo et al. (2023)
  <https://arxiv.org/abs/2306.08153>`_). Prefer this strategy when the
  dataset is too large to use every example in ``iterations`` steps, i.e.,
  when ``num_examples > iterations * batch_size``.
  """


def _optimized_blt_params(
    iterations: int, min_sep: int, max_buffers: int, error: str, steps: int
) -> tuple[np.ndarray, np.ndarray]:
  """Returns ``(buf_decay, output_scale)`` of an optimized BLT strategy."""
  _validate.positive(iterations=iterations, min_sep=min_sep)
  blt = buffered_toeplitz.optimize(
      n=iterations,
      min_sep=min_sep,
      max_participations=math.ceil(iterations / min_sep),
      error=error,
      min_buffers=1,  # BLTConfig requires at least one buffer.
      max_buffers=max_buffers,
      max_optimizer_steps=steps,
  )
  return np.asarray(blt.buf_decay), np.asarray(blt.output_scale)


@dataclasses.dataclass(frozen=True, kw_only=True)
class BLTConfig:
  # pylint: disable=line-too-long
  """Configuration for a Buffered Linear Toeplitz (BLT) DPExecutionPlan.

  Wraps
  :class:`~jax_privacy.matrix_factorization.buffered_toeplitz.BufferedToeplitz`
  for streaming matrix factorization, requiring only ``len(buf_decay)``
  streaming state buffers. Each example participates at most
  ``ceil(iterations / min_sep)`` times with consecutive participations at least
  ``min_sep`` iterations apart.

  Prefer the classmethod constructors, which optimize the BLT strategy:
  :meth:`~jax_privacy.execution_plan.BLTConfig.default` and
  :meth:`~jax_privacy.execution_plan.BLTConfig.poisson_single_epoch`. Construct
  a ``BLTConfig`` directly only to supply precomputed ``buf_decay`` and
  ``output_scale``. See
  :class:`~jax_privacy.execution_plan.BLTSamplingStrategy` for the privacy
  accounting of each batch selection strategy.

  Example Usage (Multi-epoch BLT with balls-in-bins sampling):
    >>> config = BLTConfig.default(  # doctest: +SKIP
    ...     iterations=1000,
    ...     min_sep=250,
    ...     sampling_strategy=BLTSamplingStrategy.BALLS_IN_BINS,
    ... ).calibrate(epsilon=1.0, delta=1e-5)

  Example Usage (Single-epoch BLT with amplified Poisson sampling):
    >>> config = BLTConfig.poisson_single_epoch(  # doctest: +SKIP
    ...     iterations=1000, sampling_prob=0.1,
    ... ).calibrate(epsilon=1.0, delta=1e-5)

  Example Usage (Direct BLT parameters):
    >>> config = BLTConfig(
    ...     iterations=10,
    ...     buf_decay=(0.9, 0.5),
    ...     output_scale=(0.2, 0.1),
    ...     min_sep=10,
    ...     sampling_strategy=BLTSamplingStrategy.BALLS_IN_BINS,
    ...     noise_multiplier=1.0,
    ... )

  Example Usage (RMSE on prefix sums, in units of the clipped gradient):
    >>> with jax.enable_x64():
    ...   loss_fn = buffered_toeplitz.LossFn.build_min_sep(
    ...       n=config.iterations,
    ...       error='mean',
    ...       min_sep=config.min_sep,
    ...       max_participations=config.max_participations,
    ...   )
    ...   mse = float(loss_fn.loss(config.strategy_blt))
    >>> rmse = config.noise_multiplier * mse**0.5

  References: `Dvijotham et al. (2024) <https://arxiv.org/abs/2404.16706>`_ and
  `McMahan et al. (2024) <https://arxiv.org/abs/2408.08868>`_.

  .. rubric:: Batch sizes

  Like :class:`~jax_privacy.execution_plan.BandMFConfig`, this config does not
  store a batch size. Batch sizes follow from the batch selection strategy and
  the dataset size ``num_examples`` passed to ``batch_iterator``, where
  ``min_sep`` is the number of batches per epoch:

  * ``BALLS_IN_BINS`` gives variable batch sizes with mean ``num_examples /
    min_sep``.
  * ``FIXED_ORDER`` gives batches of exactly ``num_examples // min_sep``
    examples.
  * ``POISSON_SINGLE_EPOCH`` gives variable batch sizes with mean
    ``sampling_prob * num_examples / iterations``.

  In practice, when the ``BLTConfig`` is chosen with knowledge of the dataset
  size, the user will generally want to specify a batch size and iterations as
  training hyperparameters, in which case ``min_sep`` (or ``sampling_prob``)
  should be inferred before constructing the ``BLTConfig``. Use ``min_sep =
  num_examples // batch_size`` for ``BALLS_IN_BINS`` and ``FIXED_ORDER``, and
  ``sampling_prob = iterations * batch_size / num_examples`` for
  ``POISSON_SINGLE_EPOCH``. The strategies then behave as follows:

  .. list-table::
     :header-rows: 1

     * - ``iterations * batch_size``
       - ``BALLS_IN_BINS`` and ``FIXED_ORDER``
       - ``POISSON_SINGLE_EPOCH``
     * - Equals ``num_examples`` (one epoch)
       - ``min_sep == iterations``, so each example participates once.
       - ``sampling_prob == 1``, which is the same as ``BALLS_IN_BINS``.
     * - Exceeds ``num_examples`` (multiple epochs)
       - ``min_sep < iterations``, so each example participates up to
         ``ceil(iterations / min_sep)`` times.
       - Not supported.
     * - Less than ``num_examples`` (part of one epoch)
       - ``min_sep > iterations``, so only ``iterations`` of the ``min_sep``
         batches are used. Examples in the other batches never participate,
         and the accounting is not amplified.
       - ``sampling_prob < 1``, so each example participates at most once,
         with amplified accounting.

  Attributes:
    iterations: Total number of training iterations. Must be positive.
    buf_decay: Buffer decay parameters of the BLT strategy matrix ``C``. Must be
      non-empty.
    output_scale: Buffer readout scale parameters of the BLT strategy matrix
      ``C``.
    min_sep: Minimum separation between any two participations of an example,
      i.e., the number of batches per epoch.
    sampling_strategy: The batch selection strategy.
    sampling_prob: Probability of including each example in its assigned
      iteration. Required for, and only supported with,
      :attr:`~jax_privacy.execution_plan.BLTSamplingStrategy.POISSON_SINGLE_EPOCH`.
    noise_multiplier: Ratio of the Gaussian noise standard deviation to the
      sensitivity of the mechanism, i.e., the clipped-gradient sensitivity times
      the min-sep sensitivity of ``C`` over all ``max_participations``
      participations. This is the noise multiplier of the ``dp_event``. (For
      :class:`~jax_privacy.execution_plan.BandMFConfig`, whose ``dp_event``
      composes one event per participation, it is relative to a single
      participation instead, so the values are not comparable.) Usually set by
      calling :meth:`~jax_privacy.execution_plan.BLTConfig.calibrate` after
      constructing with an initial ``None`` value.
    l2_clip_norm: Maximum L2 norm of per-example gradients.
    rescale_to_unit_norm: Whether to divide clipped gradients by
      ``l2_clip_norm``.
    normalize_by: Divisor applied to summed clipped gradients.
  """
  # pylint: enable=line-too-long

  iterations: int
  buf_decay: Sequence[float]
  output_scale: Sequence[float]
  min_sep: int
  # TODO: Once batch selection strategies are JSON-serializable,
  # consider storing the strategy itself in place of sampling_strategy and
  # sampling_prob.
  sampling_strategy: BLTSamplingStrategy
  sampling_prob: float | None = None
  noise_multiplier: float | None = None
  l2_clip_norm: float = 1.0
  rescale_to_unit_norm: bool = True
  normalize_by: float = 1.0

  def __post_init__(self):
    _validate.non_negative(
        l2_clip_norm=self.l2_clip_norm, normalize_by=self.normalize_by
    )
    _validate.positive(iterations=self.iterations, min_sep=self.min_sep)
    if self.rescale_to_unit_norm:
      _validate.finite(
          context='l2_clip_norm must be finite when rescale_to_unit_norm=True.',
          l2_clip_norm=self.l2_clip_norm,
      )
    decay_arr = np.asarray(self.buf_decay, dtype=np.float64)
    scale_arr = np.asarray(self.output_scale, dtype=np.float64)
    _validate.ndim(1, buf_decay=decay_arr, output_scale=scale_arr)
    _validate.non_empty(buf_decay=decay_arr)
    _validate.same_shape(buf_decay=decay_arr, output_scale=scale_arr)
    # |buf_decay| >= 1 gives exponentially growing Toeplitz coefficients (an
    # unstable strategy that BLT optimization never produces).
    _validate.in_range(-1, 1, closed='neither', buf_decay=decay_arr)
    _validate.finite(output_scale=scale_arr)
    object.__setattr__(self, 'buf_decay', tuple(float(x) for x in decay_arr))
    object.__setattr__(self, 'output_scale', tuple(float(x) for x in scale_arr))

    if self.sampling_strategy == BLTSamplingStrategy.POISSON_SINGLE_EPOCH:
      # min_sep == iterations makes every example participate at most once, so
      # the (dense) BLT strategy matrix is trivially min_sep-banded and the
      # amplified accounting in _get_dp_event is valid.
      _validate.equal(self.iterations, min_sep=self.min_sep)
      _validate.not_none(
          context=f'Required with {self.sampling_strategy.name}.',
          sampling_prob=self.sampling_prob,
      )
      _validate.in_range(0, 1, closed='right', sampling_prob=self.sampling_prob)
    else:
      _validate.is_none(
          context=f'Not supported with {self.sampling_strategy.name}.',
          sampling_prob=self.sampling_prob,
      )
    if self.noise_multiplier is not None:
      _validate.non_negative(noise_multiplier=self.noise_multiplier)
      if self.noise_multiplier > 0:
        _validate.finite(
            context='Noise stddev scales with it when noise_multiplier > 0.',
            l2_clip_norm=self.l2_clip_norm,
        )

  # There are two constructors because the strategies take different
  # arguments: BALLS_IN_BINS and FIXED_ORDER take min_sep, whereas
  # POISSON_SINGLE_EPOCH fixes min_sep == iterations and takes sampling_prob.
  @classmethod
  def default(
      cls,
      *,
      iterations: int,
      min_sep: int,
      sampling_strategy: BLTSamplingStrategy,
      max_buffers: int = 4,
      error: str = 'mean',
      strategy_optimization_steps: int = 600,
      noise_multiplier: float | None = None,
      l2_clip_norm: float = 1.0,
      rescale_to_unit_norm: bool = True,
      normalize_by: float = 1.0,
  ) -> BLTConfig:
    """Returns a config with a BLT strategy optimized for ``min_sep``.

    Args:
      iterations: Total number of training iterations.
      min_sep: Number of batches per epoch. Each example participates at most
        ``ceil(iterations / min_sep)`` times.
      sampling_strategy: Either
        :attr:`~jax_privacy.execution_plan.BLTSamplingStrategy.BALLS_IN_BINS` or
        :attr:`~jax_privacy.execution_plan.BLTSamplingStrategy.FIXED_ORDER`. For
        single-epoch Poisson sampling, use
        :meth:`~jax_privacy.execution_plan.BLTConfig.poisson_single_epoch`.
      max_buffers: Maximum number of BLT buffers to optimize for.
      error: Either ``'mean'`` or ``'max'`` prefix-sum squared error objective.
      strategy_optimization_steps: Maximum L-BFGS steps per buffer count.
      noise_multiplier: See :class:`~jax_privacy.execution_plan.BLTConfig`.
      l2_clip_norm: Maximum L2 norm of per-example gradients.
      rescale_to_unit_norm: Whether to divide clipped gradients by
        ``l2_clip_norm``.
      normalize_by: Divisor applied to summed clipped gradients.

    Returns:
      A :class:`~jax_privacy.execution_plan.BLTConfig` with optimized
      ``buf_decay`` and ``output_scale``.
    """
    buf_decay, output_scale = _optimized_blt_params(
        iterations, min_sep, max_buffers, error, strategy_optimization_steps
    )
    return cls(
        iterations=iterations,
        buf_decay=buf_decay,
        output_scale=output_scale,
        min_sep=min_sep,
        sampling_strategy=sampling_strategy,
        noise_multiplier=noise_multiplier,
        l2_clip_norm=l2_clip_norm,
        rescale_to_unit_norm=rescale_to_unit_norm,
        normalize_by=normalize_by,
    )

  @classmethod
  def poisson_single_epoch(
      cls,
      *,
      iterations: int,
      sampling_prob: float,
      max_buffers: int = 4,
      error: str = 'mean',
      strategy_optimization_steps: int = 600,
      noise_multiplier: float | None = None,
      l2_clip_norm: float = 1.0,
      rescale_to_unit_norm: bool = True,
      normalize_by: float = 1.0,
  ) -> BLTConfig:
    """Returns an optimized config that uses single-epoch Poisson sampling.

    See
    :attr:`~jax_privacy.execution_plan.BLTSamplingStrategy.POISSON_SINGLE_EPOCH`
    for the batch selection and privacy accounting.

    Args:
      iterations: Total number of training iterations.
      sampling_prob: Probability of including each example in its assigned
        iteration.
      max_buffers: Maximum number of BLT buffers to optimize for.
      error: Either ``'mean'`` or ``'max'`` prefix-sum squared error objective.
      strategy_optimization_steps: Maximum L-BFGS steps per buffer count.
      noise_multiplier: See :class:`~jax_privacy.execution_plan.BLTConfig`.
      l2_clip_norm: Maximum L2 norm of per-example gradients.
      rescale_to_unit_norm: Whether to divide clipped gradients by
        ``l2_clip_norm``.
      normalize_by: Divisor applied to summed clipped gradients.

    Returns:
      A :class:`~jax_privacy.execution_plan.BLTConfig` with optimized
      ``buf_decay`` and ``output_scale``.
    """
    buf_decay, output_scale = _optimized_blt_params(
        iterations, iterations, max_buffers, error, strategy_optimization_steps
    )
    return cls(
        iterations=iterations,
        buf_decay=buf_decay,
        output_scale=output_scale,
        min_sep=iterations,
        sampling_strategy=BLTSamplingStrategy.POISSON_SINGLE_EPOCH,
        sampling_prob=sampling_prob,
        noise_multiplier=noise_multiplier,
        l2_clip_norm=l2_clip_norm,
        rescale_to_unit_norm=rescale_to_unit_norm,
        normalize_by=normalize_by,
    )

  @property
  def num_buffers(self) -> int:
    """Returns the number of streaming buffers in the BLT strategy."""
    return len(self.buf_decay)

  @property
  def max_participations(self) -> int:
    """Maximum participations per example (the number of epochs)."""
    return math.ceil(self.iterations / self.min_sep)

  @property
  def strategy_blt(self) -> buffered_toeplitz.BufferedToeplitz:
    """The BLT strategy matrix ``C``, with ``float64`` parameters.

    A ``float64`` BLT requires ``jax_enable_x64``, so access this property and
    compute with the result inside ``with jax.enable_x64():``.
    """
    return buffered_toeplitz.BufferedToeplitz.build(
        self.buf_decay, self.output_scale
    )

  @property
  def _neighboring_relation(self) -> NeighboringRelation:
    """Returns the neighboring relation for the config."""
    if self.sampling_strategy == BLTSamplingStrategy.FIXED_ORDER:
      return NeighboringRelation.REPLACE_SPECIAL
    return NeighboringRelation.ADD_OR_REMOVE_ONE

  @property
  def batch_selection_strategy(self) -> batch_selection.BatchSelectionStrategy:
    """Returns the batch selection strategy for this configuration."""
    match self.sampling_strategy:
      case BLTSamplingStrategy.FIXED_ORDER:
        return batch_selection.CyclicPoissonSampling(
            sampling_prob=1.0,
            iterations=self.iterations,
            cycle_length=self.min_sep,
            partition_type=batch_selection.PartitionType.EQUAL_SPLIT,
        )
      case BLTSamplingStrategy.BALLS_IN_BINS:
        # Equivalent to CyclicPoissonSampling(sampling_prob=1) with an
        # INDEPENDENT partition, but experimental.monte_carlo accepts this
        # class directly for tighter amplified accounting.
        return batch_selection.BallsInBinsSampling(
            iterations=self.iterations, cycle_length=self.min_sep
        )
      case BLTSamplingStrategy.POISSON_SINGLE_EPOCH:
        return batch_selection.CyclicPoissonSampling(
            sampling_prob=self.sampling_prob,
            iterations=self.iterations,
            cycle_length=self.iterations,
            partition_type=batch_selection.PartitionType.INDEPENDENT,
        )
    raise ValueError(f'Unsupported sampling_strategy: {self.sampling_strategy}')

  def _check_calibrated(self) -> None:
    """Raises ValueError if noise_multiplier has not been set."""
    _validate.not_none(
        'Call calibrate() or provide noise_multiplier directly.',
        noise_multiplier=self.noise_multiplier,
    )

  @functools.cached_property
  def _sensitivity(self) -> float:
    """Returns the min-sep sensitivity of ``C`` over all participations."""
    # Cached because make() is called several times per training run. Computed
    # in float64, which TPUs do not support.
    with (
        jax.enable_x64(),
        jax.set_mesh(None),
        jax.default_device(buffered_toeplitz._gpu_or_cpu_device()),  # pylint: disable=protected-access
    ):
      sens_squared = toeplitz.minsep_sensitivity_squared(
          self.strategy_blt.toeplitz_coefs(self.iterations),
          self.min_sep,
          n=self.iterations,
          max_participations=self.max_participations,
      )
    return math.sqrt(float(sens_squared))

  def _get_dp_event(self, noise_multiplier: float) -> dp_accounting.DpEvent:
    """Returns the tightest available DpEvent for the BLT mechanism."""
    # noise_multiplier is relative to the sensitivity of the whole mechanism
    # (see make()), so it is the noise multiplier of each event below.
    if noise_multiplier == 0.0 or np.isinf(self.l2_clip_norm):
      return dp_accounting.NonPrivateDpEvent()
    if self.sampling_strategy == BLTSamplingStrategy.POISSON_SINGLE_EPOCH:
      # With at most a single participation, the min-sep sensitivity is the
      # maximum column norm of C, which is what amplified_bandmf_event assumes.
      return accounting.amplified_bandmf_event(
          noise_multiplier=noise_multiplier,
          iterations=self.iterations,
          num_bands=self.iterations,
          sampling_prob=self.sampling_prob,
      )
    # Given the batch assignment, this is a single Gaussian mechanism.
    # TODO: Return an amplified event for BALLS_IN_BINS.
    return dp_accounting.GaussianDpEvent(noise_multiplier)

  def calibrate(
      self,
      *,
      epsilon: float,
      delta: float,
      tol: float | None = None,
      accountant_fn: AccountantFn = dp_accounting.pld.PLDAccountant,
  ) -> BLTConfig:
    """Returns a new config with a calibrated ``noise_multiplier``.

    Only ``noise_multiplier`` changes; any value already set is replaced.

    Args:
      epsilon: The target privacy budget.
      delta: The target privacy failure probability.
      tol: Optional tolerance in ``noise_multiplier`` space for binary search.
      accountant_fn: Function returning a fresh privacy accountant given a
        neighboring relation. Defaults to
        :class:`~dp_accounting.pld.PLDAccountant`.

    Returns:
      A new :class:`~jax_privacy.execution_plan.BLTConfig` with calibrated
      ``noise_multiplier``.
    """
    # See design note on BandMFConfig.calibrate.
    _validate.finite(
        context='Cannot calibrate noise for unbounded sensitivity.',
        l2_clip_norm=self.l2_clip_norm,
    )
    noise_multiplier = dp_accounting.calibrate_dp_mechanism(
        make_fresh_accountant=lambda: accountant_fn(self._neighboring_relation),
        make_event_from_param=self._get_dp_event,
        target_epsilon=epsilon,
        target_delta=delta,
        tol=tol,
    )
    return dataclasses.replace(self, noise_multiplier=noise_multiplier)

  def make(
      self,
      performance_flags: PerformanceFlags | None = None,
      rng: np.random.Generator | int | None = None,
      *,
      noise_seed: int | None = None,
  ) -> DPExecutionPlan:
    """Returns a DP execution plan for the given BLT mechanism config.

    Args:
      performance_flags: Optional performance flags that control implementation
        details such as ``dtype``, ``sharding``, and ``microbatching``. If
        ``None``, default values are used for all performance flags.
      rng: Optional random seed or ``numpy.random.Generator`` used for noise
        addition. If ``None``, a fresh random seed is drawn; pass an explicit
        seed or generator for deterministic runs (and keep it secret in
        production deployments).
      noise_seed: Deprecated; use ``rng`` instead.

    Returns:
      A DPExecutionPlan configured from this config and the given performance
      flags.

    Raises:
      ValueError: If ``noise_multiplier`` has not been set.
    """
    self._check_calibrated()
    if performance_flags is None:
      performance_flags = PerformanceFlags()
    rng = _random.resolve_rng(rng, noise_seed=noise_seed)
    if rng is None:
      rng = performance_flags.noise_seed

    @functools.wraps(clipping.clipped_grad)
    def clipped_grad_transform(*args, **kwargs):
      return clipping.clipped_grad(
          *args,
          **kwargs,
          l2_clip_norm=self.l2_clip_norm,
          normalize_by=self.normalize_by,
          rescale_to_unit_norm=self.rescale_to_unit_norm,
          dtype=performance_flags.dtype,
          microbatch_size=performance_flags.microbatch_size,
          spmd_axis_name=performance_flags.batch_axis_name,
          keep_batch_dim=performance_flags.keep_batch_dim,
      )

    dp_event = self._get_dp_event(self.noise_multiplier)
    if self.noise_multiplier == 0.0:
      privatizer = optax.identity()
    else:
      # As in BandMFConfig.make, keep the closed-over BLT parameters
      # uncommitted so shard_map in with_sharding_specs does not see
      # AxisType.Auto constants.
      with jax.set_mesh(None):
        # StreamingMatrixBuilder parameterizes C; build_inverse() implements
        # Algorithm 3 of McMahan et al. (2024) to multiply by C^{-1} directly.
        dtype = performance_flags.dtype
        noising_matrix = buffered_toeplitz.StreamingMatrixBuilder(
            buf_decay=np.asarray(self.buf_decay, dtype=dtype),
            output_scale=np.asarray(self.output_scale, dtype=dtype),
        ).build_inverse()

      query_sensitivity = clipped_grad_transform(lambda: None).sensitivity()
      privatizer = noise_addition.matrix_factorization_privatizer(
          noising_matrix,
          stddev=float(
              self.noise_multiplier * query_sensitivity * self._sensitivity
          ),
          rng=rng,
          dtype=performance_flags.dtype,
          intermediate_strategy=performance_flags.intermediate_strategy,
      )
      if performance_flags.param_specs is not None:
        privatizer = sharding_utils.with_sharding_specs(
            privatizer, performance_flags.param_specs
        )

    return DPExecutionPlan(
        clipped_grad=clipped_grad_transform,
        batch_selection_strategy=self.batch_selection_strategy,
        noise_addition_transform=privatizer,
        dp_event=dp_event,
        neighboring_relation=self._neighboring_relation,
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class NonPrivateConfig:
  """Configuration for a non-private execution plan (no clipping, no noise).

  This config is designed for standard training, bypassing privacy safeguards
  (clipping norm is set to infinity, and noise stddev is zero).

  Attributes:
    iterations: The number of iterations to train for.
    batch_size: The batch size to use for training.
  """

  iterations: int
  batch_size: int

  def make(
      self,
      performance_flags: PerformanceFlags | None = None,
      rng: np.random.Generator | int | None = None,
      *,
      noise_seed: int | None = None,
  ) -> DPExecutionPlan:
    """Returns a DPExecutionPlan configured for non-private training."""
    # Validates args and logs a deprecation warning if noise_seed is set.
    _random.resolve_rng(rng, noise_seed=noise_seed)
    if performance_flags is None:
      performance_flags = PerformanceFlags()

    @functools.wraps(clipping.clipped_grad)
    def clipped_grad_transform(*args, **kwargs):
      return clipping.clipped_grad(
          *args,
          **kwargs,
          l2_clip_norm=float('inf'),
          normalize_by=float(self.batch_size),
          rescale_to_unit_norm=False,
          dtype=performance_flags.dtype,
          microbatch_size=performance_flags.microbatch_size,
          spmd_axis_name=performance_flags.batch_axis_name,
          keep_batch_dim=performance_flags.keep_batch_dim,
      )

    batch_selection_strategy = batch_selection.FixedBatchSampling(
        batch_size=self.batch_size,
        iterations=self.iterations,
    )

    # Use optax.identity to avoid adding any noise
    noise_addition_transform = optax.identity()

    return DPExecutionPlan(
        clipped_grad=clipped_grad_transform,
        batch_selection_strategy=batch_selection_strategy,
        noise_addition_transform=noise_addition_transform,
        dp_event=dp_accounting.NonPrivateDpEvent(),
        neighboring_relation=NeighboringRelation.ADD_OR_REMOVE_ONE,
    )
