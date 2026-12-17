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

"""Monte Carlo Toeplitz strategy optimization for amplified DP-BandMF."""

import dataclasses
import functools
import math

import dp_accounting
import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize

from ... import _random
from ... import _validate
from ... import batch_selection
from ...matrix_factorization import toeplitz
from . import delta_calculation
from . import jax_privacy_loss_samples

__all__ = [
    'optimize_shifted_harmonic',
]

SupportedStrategy = (
    batch_selection.MinSepRandomAllocation
    | batch_selection.RandomAllocationSampling
)


def _get_num_bands(strategy: batch_selection.BatchSelectionStrategy) -> int:
  """Validates strategy invariants and returns its separation bandwidth."""
  if isinstance(strategy, batch_selection.MinSepRandomAllocation):
    _validate.positive(sampling_prob=strategy.sampling_prob)
    return strategy.min_sep
  if isinstance(strategy, batch_selection.RandomAllocationSampling):
    _validate.positive(
        total_participations=strategy.total_participations,
        sampling_prob=strategy.sampling_prob,
    )
    _validate.equal(
        batch_selection.PartitionType.INDEPENDENT,
        partition_type=strategy.partition_type,
    )
    _validate.divisible(
        iterations=strategy.iterations, cycle_length=strategy.cycle_length
    )
    return strategy.cycle_length
  raise ValueError(f'Unsupported strategy: {type(strategy).__name__}.')


def _shifted_harmonic(num_bands: int, shift: float) -> jax.Array:
  """Returns unit-norm Toeplitz coefficients proportional to 1/(i+1) + shift."""
  coefs = 1.0 / (jnp.arange(num_bands) + 1.0) + shift
  return coefs / jnp.linalg.norm(coefs)


def optimize_shifted_harmonic(
    strategy: SupportedStrategy,
    *,
    epsilon: float,
    delta: float,
    num_samples: int | None = None,
    max_memory_gb: float = 1.0,
    rng: np.random.Generator | int | None = None,
) -> tuple[jax.Array, float]:
  r"""Optimizes shifted-harmonic Toeplitz coefficients for ``strategy``.

  Heuristic search over shift parameters :math:`r > -1 / b` in
  :math:`\theta_i \propto 1 / (i + 1) + r` of
  `McKenna and Ganesh (2026) <https://arxiv.org/abs/2610.12712>`_ minimizing
  coarse Monte Carlo prefix-sum RMSE. When ``num_samples < 1 / delta``, the
  bisection effectively tracks the max sample privacy loss rather than resolving
  the ``delta``-tail; formally calibrate ``noise_multiplier`` separately before
  training on sensitive data.

  Examples:
    >>> from jax_privacy import batch_selection
    >>> s = batch_selection.MinSepRandomAllocation(2, 16, 4, True)
    >>> c_col, _ = optimize_shifted_harmonic(
    ...     s, epsilon=4.0, delta=1e-2, num_samples=256, rng=0
    ... )
    >>> [round(float(x), 2) for x in c_col]
    [0.87, 0.4, 0.24, 0.17]

  Args:
    strategy: Batch selection strategy with ``INDEPENDENT`` partitioning.
    epsilon: Target privacy parameter :math:`\varepsilon \ge 0`.
    delta: Target privacy parameter :math:`\delta \in (0, 1)`.
    num_samples: Samples per step; defaults to ``min(100_000, ceil(1/delta))``.
    max_memory_gb: Approximate per-device memory budget in GB for microbatching.
    rng: Optional random seed or ``numpy.random.Generator``.

  Returns:
    ``(c_col, estimated_rmse)`` with unit-norm ``c_col`` of length ``b``.
  """
  num_bands = _get_num_bands(strategy)
  _validate.non_negative(epsilon=epsilon)
  _validate.in_range(0, 1, closed='neither', delta=delta)
  _validate.positive(max_memory_gb=max_memory_gb)
  if num_samples is not None:
    _validate.positive(num_samples=num_samples)

  # Rotated min-sep scoring is O(b * T * K) in jax_scoring vs. O(T * K) without
  # rotation, so optimize heuristically against the non-rotated surrogate.
  if isinstance(strategy, batch_selection.MinSepRandomAllocation):
    strategy = dataclasses.replace(strategy, random_rotation=False)
  if num_samples is None:
    num_samples = min(100_000, math.ceil(1.0 / delta))
  # Peak per-sample memory in jax_scoring scales as ~128 * iterations bytes.
  per_device = max(1, int(max_memory_gb * 1e9 // (128 * strategy.iterations)))
  microbatch_size = per_device * jax.device_count()
  key = _random.default_prng_key(rng)

  sigma_1 = dp_accounting.get_sigma_gaussian(epsilon, delta)
  sigma_hi = math.sqrt(strategy.total_participations) * float(sigma_1)
  sigma_lo = 1e-6 * sigma_hi

  sample_fn = functools.partial(
      jax_privacy_loss_samples.privacy_loss_samples,
      strategy,
      key=key,
      num_samples=num_samples,
      microbatch_size=microbatch_size,
  )
  bisect_fn = functools.partial(
      scipy.optimize.bisect,
      a=sigma_lo,
      b=sigma_hi,
      rtol=1e-3,
      maxiter=10,
      disp=False,
  )

  def eval_shift(shift: float) -> float:
    c_col = _shifted_harmonic(num_bands, shift)
    errors = toeplitz.per_query_error(
        strategy_coef=c_col, n=strategy.iterations
    )
    factor = float(jnp.sqrt(jnp.mean(errors)))

    def delta_gap(sigma: float) -> float:
      pos, neg = sample_fn(sigma, c_col)
      pos_delta = delta_calculation.delta_from_epsilon_and_samples(epsilon, pos)
      neg_delta = delta_calculation.delta_from_epsilon_and_samples(epsilon, neg)
      return max(pos_delta, neg_delta) - delta

    if delta_gap(sigma_hi) >= 0:
      sigma_hat = sigma_hi
    elif delta_gap(sigma_lo) <= 0:
      sigma_hat = sigma_lo
    else:
      sigma_hat = bisect_fn(delta_gap)
    return factor * sigma_hat

  if num_bands == 1:
    return jnp.ones(1), eval_shift(0.0)

  opt = scipy.optimize.minimize_scalar(
      eval_shift,
      bounds=(-1.0 / num_bands + 1e-4, 1.0),
      method='bounded',
      options={'xatol': 5e-3, 'maxiter': 12},
  )
  return _shifted_harmonic(num_bands, float(opt.x)), float(opt.fun)
