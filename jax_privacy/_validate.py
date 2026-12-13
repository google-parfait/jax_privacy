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

"""Centralized input validation utilities for jax_privacy.

Generic validators accept named values via **kwargs so error messages include
both the parameter name and offending value:

  >>> from jax_privacy import _validate
  >>> iterations, clip_norm, delta, num_examples = 10, 1.0, 1e-5, None
  >>> _validate.positive(iterations=iterations, clip_norm=clip_norm)
  >>> _validate.in_range(0, 1, closed='right', delta=delta)
  >>> _validate.not_none('Required for truncation.', num_examples=num_examples)
  Traceback (most recent call last):
    ...
  ValueError: Expected num_examples to not be None. Required for truncation.
"""

import zlib

import jax
from jax.experimental import multihost_utils
import jax.numpy as jnp
import numpy as np

# ---------------------------------------------------------------------------
# Generic validators
# ---------------------------------------------------------------------------


def non_negative(**kwargs):
  """Validates that all values are non-negative."""
  for name, value in kwargs.items():
    if not np.all(np.asarray(value) >= 0):
      raise ValueError(f'Expected {name}={value} >= 0.')


def positive(**kwargs):
  """Validates that all values are positive."""
  for name, value in kwargs.items():
    if not np.all(np.asarray(value) > 0):
      raise ValueError(f'Expected {name}={value} > 0.')


def divisible(**kwargs):
  """Validates that the first keyword argument is divisible by the second."""
  items = list(kwargs.items())
  if len(items) != 2:
    raise ValueError(f'Expected 2 keyword arguments, got {len(items)}.')
  (a_name, a), (b_name, b) = items[0], items[1]
  positive(**{b_name: b})
  if a % b != 0:
    raise ValueError(f'{a_name}={a} must be divisible by {b_name}={b}.')


def finite(context: str = '', **kwargs):
  """Validates that all values are finite (not inf or nan)."""
  for name, value in kwargs.items():
    if not np.all(np.isfinite(np.asarray(value))):
      raise ValueError(f'Expected {name}={value} to be finite. {context}')


def in_range(lo, hi, closed='both', **kwargs):
  """Validates that all values are in the interval from lo to hi.

  Args:
    lo: The lower endpoint of the interval.
    hi: The upper endpoint of the interval.
    closed: Which endpoints are included: ``'both'`` for ``[lo, hi]``,
      ``'left'`` for ``[lo, hi)``, ``'right'`` for ``(lo, hi]``, or
      ``'neither'`` for ``(lo, hi)``.
    **kwargs: The named values to validate.
  """
  if closed not in ('both', 'left', 'right', 'neither'):
    raise ValueError(f'Unknown closed={closed!r}.')
  lo_closed = closed in ('both', 'left')
  hi_closed = closed in ('both', 'right')
  for name, value in kwargs.items():
    arr = np.asarray(value)
    lo_ok = (lo <= arr) if lo_closed else (lo < arr)
    hi_ok = (arr <= hi) if hi_closed else (arr < hi)
    if not np.all(lo_ok & hi_ok):
      interval = (
          f"{'[' if lo_closed else '('}{lo}, {hi}{']' if hi_closed else ')'}"
      )
      raise ValueError(f'Expected {name}={value} in {interval}.')


def equal(expected, **kwargs):
  """Validates that all values equal ``expected``."""
  for name, value in kwargs.items():
    if value != expected:
      raise ValueError(
          f'Provided {name}={value} does not match expected {expected}.'
      )


def ndim(expected: int, **kwargs):
  """Validates that all values have ``expected`` dimensions."""
  for name, value in kwargs.items():
    actual = np.ndim(value)
    if actual != expected:
      raise ValueError(
          f'Expected {name} to have ndim={expected}, got {actual}.'
      )


def non_empty(**kwargs):
  """Validates that all values are non-empty."""
  for name, value in kwargs.items():
    size = value.size if hasattr(value, 'size') else len(value)
    if size == 0:
      raise ValueError(f'Expected {name} to be non-empty.')


def same_shape(**kwargs):
  """Validates that all values have the same shape."""
  shapes = {name: np.shape(value) for name, value in kwargs.items()}
  if len(set(shapes.values())) > 1:
    names = ', '.join(kwargs)
    got = ', '.join(f'{name}={shape}' for name, shape in shapes.items())
    raise ValueError(
        f'Expected all of ({names}) to have the same shape, got {got}.'
    )


def same_tree_structure(reference, **kwargs):
  """Validates that all values have the same PyTree structure as reference."""
  expected = jax.tree.structure(reference)
  for name, value in kwargs.items():
    actual = jax.tree.structure(value)
    if actual != expected:
      raise ValueError(
          f'Expected {name} to have PyTree structure {expected}, got {actual}.'
      )


def is_int(context: str = '', **kwargs):
  """Validates that all values are integers."""
  suffix = f' {context}' if context else ''
  for name, value in kwargs.items():
    if value != int(value):
      raise ValueError(f'Expected {name}={value} to be an integer.{suffix}')


def is_none(context: str = '', **kwargs):
  """Validates that all values are None."""
  suffix = f' {context}' if context else ''
  for name, value in kwargs.items():
    if value is not None:
      raise ValueError(f'Expected {name}={value} to be None.{suffix}')


def not_none(context: str = '', **kwargs):
  """Validates that all values are not None."""
  suffix = f' {context}' if context else ''
  for name, value in kwargs.items():
    if value is None:
      raise ValueError(f'Expected {name} to not be None.{suffix}')


def batched(pytree, padding_example=None) -> int:
  """Validates a batch pytree and returns the batch size.

  Checks that the pytree has at least one leaf, all leaves are arrays with
  at least one dimension, and all leaves have the same size along axis 0.
  If ``padding_example`` is provided, also checks that ``pytree`` matches its
  PyTree structure, per-example shapes, and dtypes.

  Args:
    pytree: A pytree of arrays representing a batch of data.
    padding_example: Optional single-example PyTree specification to validate
      against.

  Returns:
    The batch size (size of the first dimension).

  Raises:
    ValueError: If the pytree is empty, contains non-array leaves, leaves
      with zero dimensions, leaves with inconsistent first-axis sizes, or
      does not match ``padding_example``.
  """
  leaves = jax.tree.leaves(pytree)
  if not leaves:
    raise ValueError('Batch pytree is empty or contains no leaves.')
  for i, leaf in enumerate(leaves):
    if not hasattr(leaf, 'shape'):
      raise ValueError(
          f'Expected all batch leaves to be arrays, but leaf {i} has type '
          f'{type(leaf).__name__}.'
      )
    if leaf.ndim == 0:
      raise ValueError(
          'Expected all batch leaves to have at least one dimension, but '
          f'leaf {i} is a scalar.'
      )
  sizes = {leaf.shape[0] for leaf in leaves}
  if len(sizes) != 1:
    raise ValueError(
        'All batch leaves must have the same size along axis 0, '
        f'got sizes: {sorted(sizes)}.'
    )
  if padding_example is not None:
    same_tree_structure(padding_example, dataset=pytree)
    data_meta = [(x.shape[1:], x.dtype) for x in leaves]
    pad_meta = [(x.shape, x.dtype) for x in jax.tree.leaves(padding_example)]
    equal(pad_meta, dataset_shape_dtype=data_meta)
  return sizes.pop()


def equal_across_hosts(**kwargs):
  """Validates that all provided array PyTrees match across JAX processes."""
  if jax.process_count() > 1:
    crc = lambda x: zlib.crc32(np.asarray(x).tobytes()) % 2**31
    hashes = jax.tree.map(crc, kwargs)
    multihost_utils.assert_equal(
        hashes, f'{list(kwargs)} must match across all JAX processes'
    )


def bounded_1d(strategy, max_size):
  """Validates BandMF strategy coefficients.

  Checks that the strategy is a 1D array with size in ``[1, max_size]``.

  Args:
    strategy: The strategy coefficients as an array-like.
    max_size: The maximum allowed size (typically the number of iterations).

  Raises:
    ValueError: If the strategy is not 1D or its size is out of range.
  """
  arr = np.asarray(strategy)
  ndim(1, strategy=arr)
  if arr.size == 0 or arr.size > max_size:
    raise ValueError(
        f'strategy size must be in [1, {max_size}], got {arr.size}.'
    )


def unique_edge_pairs(example_ids, user_ids):
  """Validates parallel edge-list arrays for a MultiOwnerGraph."""
  example_ids = np.asarray(example_ids)
  user_ids = np.asarray(user_ids)
  ndim(1, example_ids=example_ids, user_ids=user_ids)
  same_shape(example_ids=example_ids, user_ids=user_ids)
  non_empty(example_ids=example_ids)
  if _has_duplicate_pairs(example_ids, user_ids):
    raise ValueError('Duplicate (example, user) id pairs are not allowed.')


def _has_duplicate_pairs(first: np.ndarray, second: np.ndarray) -> bool:
  """Returns whether any (first[i], second[i]) pair appears more than once."""
  # (uint64 values may not fit in int64, so they take the generic path.)
  integers = all(
      np.issubdtype(x.dtype, np.integer) and x.dtype != np.uint64
      for x in (first, second)
  )
  if integers:
    first_lo, second_lo = int(first.min()), int(second.min())
    second_span = int(second.max()) - second_lo + 1
    if (int(first.max()) - first_lo + 1) * second_span < 2**63:
      # Encode each pair as one integer, so that a single 1D sort suffices.
      keys = (first.astype(np.int64) - first_lo) * second_span
      keys += second.astype(np.int64) - second_lo
      keys.sort()
      return bool(np.any(keys[1:] == keys[:-1]))
  pairs = np.stack([first, second], axis=1)
  return len(np.unique(pairs, axis=0)) < len(pairs)


def x64_enabled():
  """Validates that 64-bit mode is enabled."""
  if not jax.config.jax_enable_x64:
    raise ValueError(
        'grid_scale requires 64-bit mode. Call '
        "jax.config.update('jax_enable_x64', True) before using "
        'grid_scale, otherwise jnp.int64 is silently truncated to '
        'int32.'
    )


def discrete_clipping(
    grid_scale,
    rescale_to_unit_norm=False,
    normalize_by=1.0,
    l2_clip_norm=None,
):
  """Validates discrete Gaussian clipping parameters."""
  if grid_scale is None:
    return
  if rescale_to_unit_norm:
    raise ValueError('rescale_to_unit_norm cannot be set with grid_scale.')
  if normalize_by != 1.0:
    raise ValueError(
        'normalize_by is not compatible with grid_scale. Normalization '
        'should be applied after noise addition.'
    )
  if l2_clip_norm is not None and not jnp.isscalar(l2_clip_norm):
    raise ValueError(
        'Per-layer PyTree clipping is not compatible with grid scale. '
        'l2_clip_norm must be a Real scalar.'
    )
  x64_enabled()


def jitted(status: bool = False):
  """Validates whether execution is inside a jitted context."""
  if isinstance(jnp.array(0), jax.core.Tracer) != status:
    expected = 'within' if status else 'outside'
    raise RuntimeError(
        f'This function must be used {expected} a jitted context.'
    )


def explicit_mesh(
    status: bool = True,
    device_mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh | None = None,
):
  """Validates that all mesh axes use Explicit (or Auto) sharding."""
  if device_mesh is None:
    device_mesh = jax.sharding.get_abstract_mesh()
  axis_type = (
      jax.sharding.AxisType.Explicit if status else jax.sharding.AxisType.Auto
  )
  axis_types = device_mesh.axis_types
  if not axis_types or not all(t == axis_type for t in axis_types):
    raise ValueError(
        f'Requires a non-empty {axis_type} mesh. Please set the mesh using'
        ' jax.set_mesh().'
    )
