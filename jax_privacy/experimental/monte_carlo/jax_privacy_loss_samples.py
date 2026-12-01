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

"""Monte Carlo discretized privacy-loss sample accumulation and calibration."""

from collections.abc import Iterable, Sequence
import itertools
import math

import jax
import jax.numpy as jnp
from jax_privacy import _validate
from jax_privacy import batch_selection
from jax_privacy.experimental.monte_carlo import delta_calculation
from jax_privacy.experimental.monte_carlo import jax_sample_generation
from jax_privacy.experimental.monte_carlo import jax_scoring
import numpy as np

__all__ = [
    'calibrate_noise_multiplier',
    'privacy_loss_samples',
]

# Strategies whose scoring is supported by jax_scoring.compute_privacy_loss.
_Strategy = (
    batch_selection.MinSepRandomAllocation
    | batch_selection.RandomAllocationSampling
)


def _make_pattern_sampler(strategy: _Strategy):
  """Returns ``key -> (positions, poisson_mask)`` for ``strategy``."""
  if isinstance(strategy, batch_selection.RandomAllocationSampling):
    return lambda key: jax_sample_generation.sample_random_allocation(
        key,
        strategy.cycle_length,
        strategy.total_participations,
        strategy.iterations,
        sampling_prob=strategy.sampling_prob,
    )
  if isinstance(strategy, batch_selection.MinSepRandomAllocation):
    return lambda key: jax_sample_generation.sample_min_sep_random_allocation(
        key,
        strategy.min_sep,
        strategy.total_participations,
        strategy.iterations,
        random_rotation=strategy.random_rotation,
        sampling_prob=strategy.sampling_prob,
    )
  raise ValueError(f'Unsupported strategy: {type(strategy).__name__}')


def _to_samples(
    counts: jax.Array, grid: np.ndarray
) -> delta_calculation.PrivacyLossSamples:
  """Packages nonzero bin counts into a ``PrivacyLossSamples``."""
  counts = np.asarray(counts)
  nonzero = counts > 0
  return delta_calculation.PrivacyLossSamples(
      privacy_loss=grid[nonzero], counts=counts[nonzero]
  )


def _accumulate_bincounts(
    per_sample, num_samples, num_bins, *, microbatch_size
):
  """Sums per-sample bin indices into histograms of length ``num_bins``."""
  # A fori_loop over microbatches derives sample indices from the loop counter,
  # so no length-num_samples buffer is materialized and peak memory is
  # O(num_bins + microbatch_size).

  # Uses an Auto-axis mesh directly without set_mesh; assumes no Explicit mesh
  # is active, as offline accounting runs outside model training meshes.
  mesh = jax.sharding.Mesh(jax.devices(), ('devices',))
  sharding = jax.NamedSharding(mesh, jax.P('devices'))

  def block(start):
    indices = start + jnp.arange(microbatch_size, dtype=jnp.uint32)
    indices = jax.lax.with_sharding_constraint(indices, sharding)
    bins = jax.vmap(per_sample)(indices)
    return jax.tree.map(lambda b: jnp.bincount(b, length=num_bins), bins)

  def body(i, carry):
    return jax.tree.map(jnp.add, carry, block(i * microbatch_size))

  num_microbatches = num_samples // microbatch_size
  return jax.lax.fori_loop(1, num_microbatches, body, block(0))


# Compile the entire pipeline (sampling, scoring, and histogram accumulation)
# into a single jitted function for efficiency.
@jax.jit(
    static_argnums=(0,),
    static_argnames=('microbatch_size',),
)
def _sample_losses_and_bin(
    strategy: _Strategy,
    noise_multiplier: float,
    c_col: jax.typing.ArrayLike,
    grid: jax.typing.ArrayLike,
    key: jax.Array,
    *,
    num_samples: int,
    microbatch_size: int,
) -> tuple[jax.Array, jax.Array]:
  """Jitted sampling + scoring + histogram accumulation (see public wrapper)."""
  iterations = strategy.iterations
  sample_pattern = _make_pattern_sampler(strategy)
  grid = jnp.asarray(grid)

  def per_sample(index: jax.Array) -> tuple[jax.Array, jax.Array]:
    # Algorithm 3 of https://arxiv.org/abs/2610.12712: draw a participation
    # pattern, form positive/negative observations, and score both directions.
    sample_key = jax.random.fold_in(key, index)
    pattern_key, pos_key, neg_key = jax.random.split(sample_key, 3)
    pattern, keep = sample_pattern(pattern_key)
    mode = jax_sample_generation.banded_c_times_pattern(
        c_col, pattern, iterations, keep
    )
    noise_pos = jax.random.normal(pos_key, (iterations,), dtype=c_col.dtype)
    noise_neg = jax.random.normal(neg_key, (iterations,), dtype=c_col.dtype)
    # Positive: y ~ P (mode + noise); negative: y ~ Q (noise), loss negated.
    loss_pos = jax_scoring.compute_privacy_loss(
        strategy, mode + noise_multiplier * noise_pos, noise_multiplier, c_col
    )
    loss_neg = -jax_scoring.compute_privacy_loss(
        strategy, noise_multiplier * noise_neg, noise_multiplier, c_col
    )
    # side='left' returns the first index i with grid[i] >= loss, rounding each
    # loss up to the next grid point (or the trailing +inf bin on overflow).
    return (
        jnp.searchsorted(grid, loss_pos, side='left'),
        jnp.searchsorted(grid, loss_neg, side='left'),
    )

  return _accumulate_bincounts(
      per_sample, num_samples, grid.size, microbatch_size=microbatch_size
  )


def _resolve_sample_counts(
    num_samples: int, microbatch_size: int | None, grid_size: int
) -> tuple[int, int]:
  """Validates and rounds ``(num_samples, microbatch_size)`` to full batches."""
  if microbatch_size is None:
    microbatch_size = num_samples
  _validate.positive(
      num_samples=num_samples,
      microbatch_size=microbatch_size,
      grid_size=grid_size,
  )
  num_devices = jax.device_count()
  microbatch_size = min(microbatch_size, num_samples)
  microbatch_size = math.ceil(microbatch_size / num_devices) * num_devices
  # Round up so every microbatch is full; treats num_samples as a minimum.
  num_samples = math.ceil(num_samples / microbatch_size) * microbatch_size
  return num_samples, microbatch_size


def privacy_loss_samples(
    strategy: _Strategy,
    noise_multiplier: float,
    c_col: jax.typing.ArrayLike,
    key: jax.Array,
    *,
    num_samples: int,
    microbatch_size: int | None = None,
    grid_lo: float = -20.0,
    grid_hi: float = 30.0,
    grid_size: int = 50_000,
) -> tuple[
    delta_calculation.PrivacyLossSamples, delta_calculation.PrivacyLossSamples
]:
  """Accumulates discretized privacy-loss samples for a strategy and noise.

  Draws ``num_samples`` dominating-pair observations in each direction (Section
  3.4, Algorithm 3 of https://arxiv.org/abs/2610.12712) and rounds the privacy
  losses up onto a uniform grid of ``grid_size`` points over ``[grid_lo,
  grid_hi]`` (losses above ``grid_hi`` map to ``+inf``). Following
  ``dp_accounting``'s PLD convention, rounding up makes each stored loss an
  over-estimate of the true loss.

  Example:
    >>> import jax
    >>> import numpy as np
    >>> from jax_privacy import batch_selection
    >>> strategy = batch_selection.MinSepRandomAllocation(1, 1, 1)
    >>> pos, neg = privacy_loss_samples(
    ...     strategy, 1.0, np.array([1.0]), jax.random.key(0), num_samples=1000
    ... )
    >>> int(pos.num_samples), int(neg.num_samples)
    (1000, 1000)

  Args:
    strategy: The batch selection strategy. Supported:
      ``MinSepRandomAllocation`` and ``RandomAllocationSampling``.
    noise_multiplier: Standard deviation ``sigma`` of the Gaussian noise.
    c_col: The nonzero first-column band of the Toeplitz matrix ``C``, with
      ``len(c_col) <= b`` so participation bands do not overlap.
    key: JAX PRNG key.
    num_samples: Minimum number of samples per direction; rounded up to a whole
      multiple of ``microbatch_size``.
    microbatch_size: Samples processed across devices per batch, rounded up to a
      multiple of :func:`jax.device_count` (larger values run faster but use
      more device memory); defaults to ``num_samples``.
    grid_lo: Lowest grid point.
    grid_hi: Highest finite grid point.
    grid_size: Number of finite grid points spanning ``[grid_lo, grid_hi]``.

  Returns:
    A pair ``(positive_samples, negative_samples)`` of
    :class:`~.delta_calculation.PrivacyLossSamples` holding the nonzero bin
    grid points and counts for ``L(y)`` (``y ~ P``) and ``-L(y)`` (``y ~ Q``).
  """
  num_samples, microbatch_size = _resolve_sample_counts(
      num_samples, microbatch_size, grid_size
  )
  grid = np.r_[np.linspace(grid_lo, grid_hi, grid_size), np.inf]
  counts_pos, counts_neg = _sample_losses_and_bin(
      strategy,
      noise_multiplier,
      c_col,
      grid,
      key,
      num_samples=num_samples,
      microbatch_size=microbatch_size,
  )
  return _to_samples(counts_pos, grid), _to_samples(counts_neg, grid)


def calibrate_noise_multiplier(
    epsilon: float,
    delta: float,
    *,
    strategy: _Strategy,
    noise_multipliers: np.typing.ArrayLike,
    c_col: jax.typing.ArrayLike,
    key: jax.Array,
    num_samples: int,
    microbatch_size: int | None = None,
    grid_lo: float = -20.0,
    grid_hi: float = 30.0,
    grid_size: int = 50_000,
    other_event: (
        delta_calculation.DpEventOrAccountant
        | Iterable[delta_calculation.DpEventOrAccountant]
        | None
    ) = None,
) -> tuple[bool, float]:
  r"""Calibrates the lowest passing noise multiplier via lazy MC verification.

  Steps through ``noise_multipliers`` from highest privacy (largest ``sigma``)
  to lowest privacy (smallest ``sigma``), calling :func:`privacy_loss_samples`
  at most once per candidate and passing ``(positive_samples,
  negative_samples)`` lazily to
  :func:`~.delta_calculation.perform_calibration_from_samples`. Sampling stops
  as soon as a candidate fails verification, so remaining candidates in
  ``noise_multipliers`` are never evaluated.

  Example:
    >>> import jax
    >>> import numpy as np
    >>> from jax_privacy import batch_selection
    >>> strategy = batch_selection.MinSepRandomAllocation(1, 1, 1)
    >>> passes, best_nm = calibrate_noise_multiplier(
    ...     2.0,
    ...     0.1,
    ...     strategy=strategy,
    ...     noise_multipliers=[2.0, 1.0, 0.3],
    ...     c_col=np.array([1.0]),
    ...     key=jax.random.key(0),
    ...     num_samples=10_000,
    ...     grid_size=500,
    ... )
    >>> passes, best_nm
    (True, 1.0)

  Args:
    epsilon: Target epsilon parameter of the DP guarantee.
    delta: Target delta parameter of the DP guarantee.
    strategy: The batch selection strategy. Supported:
      ``MinSepRandomAllocation`` and ``RandomAllocationSampling``.
    noise_multipliers: 1D sequence or array of finite positive candidate noise
      multipliers ordered from highest to lowest privacy (non-increasing).
    c_col: The nonzero first-column band of the Toeplitz matrix ``C``, with
      ``len(c_col) <= b`` so participation bands do not overlap.
    key: JAX PRNG key, split sequentially across evaluated candidates.
    num_samples: Minimum number of samples per direction for each candidate;
      rounded up to a whole multiple of ``microbatch_size``. To target a
      specific ``base_delta``, pass
      :func:`~.delta_calculation.minimum_samples_to_calibrate`.
    microbatch_size: Samples processed across devices per batch, rounded up to a
      multiple of :func:`jax.device_count`; defaults to ``num_samples``.
    grid_lo: Lowest grid point.
    grid_hi: Highest finite grid point.
    grid_size: Number of finite grid points spanning ``[grid_lo, grid_hi]``.
    other_event: Optional ``DpEvent``, ``PLDAccountant``, or iterable thereof
      passed through to
      :func:`~.delta_calculation.perform_calibration_from_samples`.

  Returns:
    ``(True, best_noise_multiplier)`` where ``best_noise_multiplier`` is the
    smallest passing candidate before the first failure, or
    ``(False, base_delta)`` if even the first candidate fails verification (in
    which case the caller should fall back to a mechanism known to satisfy
    :math:`(\varepsilon, \text{base\_delta})`-DP).
  """
  _make_pattern_sampler(strategy)

  nms = np.asarray(noise_multipliers, dtype=float)
  _validate.ndim(1, noise_multipliers=nms)
  _validate.non_empty(noise_multipliers=nms)
  _validate.in_range(0, np.inf, closed='neither', noise_multipliers=nms)
  if np.any(nms[:-1] < nms[1:]):
    raise ValueError(
        'noise_multipliers must be in non-increasing'
        ' (highest to lowest privacy) order.'
    )
  if isinstance(other_event, Sequence) and len(other_event) != len(nms):
    raise ValueError(
        'other_event must have the same length as noise_multipliers.'
    )

  num_samples, microbatch_size = _resolve_sample_counts(
      num_samples, microbatch_size, grid_size
  )
  base_delta = delta_calculation.get_base_delta(num_samples, delta)

  def _sample_pairs():
    current_key = key
    for nm in nms:
      current_key, subkey = jax.random.split(current_key)
      yield privacy_loss_samples(
          strategy,
          float(nm),
          c_col,
          subkey,
          num_samples=num_samples,
          microbatch_size=microbatch_size,
          grid_lo=grid_lo,
          grid_hi=grid_hi,
          grid_size=grid_size,
      )

  # Split paired (pos, neg) stream without buffering past the active candidate.
  pos_pairs, neg_pairs = itertools.tee(_sample_pairs(), 2)
  passes, index_or_base_delta = (
      delta_calculation.perform_calibration_from_samples(
          epsilon,
          delta,
          positive_samples=(pos for pos, _ in pos_pairs),
          negative_samples=(neg for _, neg in neg_pairs),
          other_event=other_event,
          base_delta=base_delta,
      )
  )
  if passes:
    return True, float(nms[int(index_or_base_delta)])
  return False, float(index_or_base_delta)
