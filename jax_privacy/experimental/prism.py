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

"""PRISM for differentially private optimization of low-rank adapters.

The optimizer encodes each example's gradients in tangent coordinates.
Use scalar global clipping across all pairs, then add independent Gaussian
noise with the existing JAX Privacy privatizer. The optimizer consumes this
single release, computes the adaptive direction, and retracts to the adapter
rank. See `Wang and Zhang (2026) <https://arxiv.org/abs/2606.00944>`_.
"""

from __future__ import annotations

import collections.abc
import dataclasses
import typing

import jax
import jax.numpy as jnp
import jax_privacy
from jax_privacy import _validate
from jax_privacy.experimental import _prism_adaptive
from jax_privacy.experimental import _prism_geometry


class LoRAFactor(typing.NamedTuple):
  """Identifies a matrix leaf and its rank axis in one low-rank adapter.

  With the rank axis moved to the end, the product is ``A @ B.T``.

  Attributes:
    pair_id: A hashable key shared by the two leaves of this adapter.
    role: Either ``'A'`` (left column factor) or ``'B'`` (right column factor).
    rank_axis: Axis containing the rank dimension in this leaf.

  For a right matrix stored as shape ``(rank, out_features)``:

  >>> LoRAFactor('output', 'B', rank_axis=0).rank_axis
  0
  """

  pair_id: collections.abc.Hashable
  role: typing.Literal['A', 'B']
  rank_axis: int = -1


_PairFn = collections.abc.Callable[
    [jax.tree_util.KeyPath, jax.Array],
    LoRAFactor
    | tuple[collections.abc.Hashable, typing.Literal['A', 'B']]
    | None,
]


class _Leaf(typing.NamedTuple):
  """Location of a factor in a flattened PyTree."""

  index: int
  rank_axis: int

  def columns(self, leaves):
    """Returns the matrix with its rank dimension last."""
    return jnp.moveaxis(leaves[self.index], self.rank_axis, -1)

  def restore(self, columns):
    """Restores the parameter's original axis order."""
    return jnp.moveaxis(columns, -1, self.rank_axis)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class _State:
  """The registered pairs, current product frames, and adaptive moments."""

  frames: tuple
  moments: tuple
  pairs: tuple[tuple[_Leaf, _Leaf], ...] = dataclasses.field(
      metadata={'static': True}
  )
  tree: jax.tree_util.PyTreeDef = dataclasses.field(metadata={'static': True})


def _find_pairs(path_leaves, pair_fn):
  """Validates a static registration once, before processing any examples."""
  grouped = {}
  for index, (path, value) in enumerate(path_leaves):
    spec = pair_fn(path, value)
    if spec is None:
      continue
    if not isinstance(spec, LoRAFactor):
      if not isinstance(spec, tuple) or len(spec) != 2:
        raise ValueError(
            'pair_fn must return None, (pair_id, role), or LoRAFactor.'
        )
      spec = LoRAFactor(*spec)
    if spec.role not in ('A', 'B'):
      raise ValueError(f'Invalid role {spec.role!r} for pair {spec.pair_id!r}.')
    if spec.rank_axis not in (-2, -1, 0, 1):
      raise ValueError(f'Invalid matrix rank_axis {spec.rank_axis}.')
    _validate.ndim(2, factor=value)
    if not jnp.issubdtype(value.dtype, jnp.floating):
      raise ValueError('PRISM factors must have a real floating-point dtype.')
    roles = grouped.setdefault(spec.pair_id, {})
    if spec.role in roles:
      raise ValueError(f'Duplicate role {spec.role} in pair {spec.pair_id!r}.')
    roles[spec.role] = _Leaf(index, spec.rank_axis % 2)
  if not grouped:
    raise ValueError('pair_fn registered no LoRA pairs.')
  pairs = []
  for pair_id, roles in grouped.items():
    if set(roles) != {'A', 'B'}:
      raise ValueError(f'Pair {pair_id!r} needs both an A and a B factor.')
    a, b = roles['A'], roles['B']
    a_shape = path_leaves[a.index][1].shape
    b_shape = path_leaves[b.index][1].shape
    rank = a_shape[a.rank_axis]
    if rank != b_shape[b.rank_axis] or not 0 < rank <= min(
        a_shape[1 - a.rank_axis], b_shape[1 - b.rank_axis]
    ):
      raise ValueError(f'Incompatible factor shapes for pair {pair_id!r}.')
    pairs.append((a, b))
  return tuple(pairs)


def _as_leaves(tree, state):
  """Ensures that a flattened input still has the registered paths."""
  leaves, treedef = jax.tree.flatten(tree)
  if treedef != state.tree:
    raise ValueError(
        'Expected the same PyTree structure as the initial params.'
    )
  return leaves


def prism(
    learning_rate: float,
    pair_fn: _PairFn,
    *,
    noise_stddev: float,
    adaptive: bool = True,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> jax_privacy.optimizers.AugmentedGradientTransformation:
  """Builds a PRISM optimizer for a model with registered LoRA pairs.

  Args:
    learning_rate: Positive step size in product space.
    pair_fn: Static callback on ``(key_path, leaf)``. Return a
      :class:`~jax_privacy.experimental.prism.LoRAFactor` or ``(pair_id, role)``
      for each factor. A plain tuple selects a last-axis rank. Return ``None``
      to freeze a leaf and exclude its gradient from the joint clipping norm.
    noise_stddev: Actual Gaussian standard deviation per released coordinate,
      after any normalization. For a clipped mean with threshold ``C``, public
      denominator ``b``, and noise multiplier ``sigma``, pass ``sigma * C / b``.
      This parameter sets the adaptive floor. The privatizer adds the noise.
    adaptive: Apply PRISM's matrix preconditioner. Disable to take intrinsic
      gradient steps followed by rank truncation.
    beta1: Decay of the first moment.
    beta2: Decay of the rank-by-rank second moment.
    eps: Positive regularizer for the inverse square root.

  Returns:
    An :class:`~jax_privacy.optimizers.AugmentedGradientTransformation`.
    Give its transform to :func:`~jax_privacy.clipping.clipped_grad`.
    Pass the privatized result to ``update``. Registered factors must enter the
    loss through their product. The paper's fixed-rank geometry applies to
    full-column-rank factors. At a singular start, use the supported gradient
    directions until the pair reaches full rank.

  Example with a transposed right factor and a frozen base outside the tree:

  >>> import jax.numpy as jnp
  >>> import optax
  >>> from jax_privacy import clipped_grad, noise_addition, optimizers
  >>> params = {'A': jnp.ones((3, 1)), 'B': jnp.ones((1, 2))}
  >>> def register(path, leaf):
  ...   role = path[-1].key
  ...   return LoRAFactor('adapter', role, 0 if role == 'B' else 1)
  >>> base = jnp.eye(3, 2)
  >>> def loss(p, x):
  ...   return jnp.mean((x @ (base + p['A'] @ p['B'])) ** 2)
  >>> opt = optimizers.prism(0.01, register, noise_stddev=0.25)
  >>> state = opt.init(params)
  >>> transform = opt.pre_clipping_transform(state)
  >>> grad = clipped_grad(loss, l2_clip_norm=1., normalize_by=2.,
  ...                     pre_clipping_transform=transform)
  >>> stddev = 0.5 * grad.sensitivity()
  >>> noise = noise_addition.gaussian_privatizer(stddev=stddev, rng=42)
  >>> clipped = grad(params, jnp.eye(2, 3))
  >>> private_grad, _ = noise.update(clipped, noise.init(params))
  >>> updates, state = opt.update(private_grad, state, params)
  >>> new_params = optax.apply_updates(params, updates)
  >>> (new_params['A'] @ new_params['B']).shape
  (3, 2)
  """
  _validate.finite(
      learning_rate=learning_rate, noise_stddev=noise_stddev, eps=eps
  )
  _validate.positive(learning_rate=learning_rate, eps=eps)
  _validate.non_negative(noise_stddev=noise_stddev)
  _validate.in_range(0, 1, closed='left', beta1=beta1, beta2=beta2)

  def init(params):
    path_leaves, tree = jax.tree_util.tree_flatten_with_path(params)
    pairs = _find_pairs(path_leaves, pair_fn)
    leaves = [value for _, value in path_leaves]
    frames = tuple(
        _prism_geometry.geometry(a.columns(leaves), b.columns(leaves))
        for a, b in pairs
    )
    moments = (
        tuple(_prism_adaptive.init_moments(f) for f in frames)
        if adaptive
        else ()
    )
    return _State(frames, moments, pairs, tree)

  def pre_clipping_transform(state):
    def transform(gradients, inverse=False):
      leaves = _as_leaves(gradients, state)
      result = [jnp.zeros_like(g) for g in leaves]
      for (a, b), frame in zip(state.pairs, state.frames):
        x, y = a.columns(leaves), b.columns(leaves)
        if inverse:
          x, y = _prism_geometry.project(frame, x, y)
          left, right = frame.left.value, frame.right.value
          gx = x @ (frame.qb.T @ right) + frame.qa @ (y.T @ right)
          gy = y @ (frame.qa.T @ left) + frame.qb @ (x.T @ left)
        else:
          gx, gy = _prism_geometry.encode(frame, x, y)
        result[a.index], result[b.index] = a.restore(gx), b.restore(gy)
      return state.tree.unflatten(result)

    return transform

  def update(updates, state, params=None):
    _validate.not_none('Pass current model parameters to PRISM.', params=params)
    leaves = _as_leaves(params, state)
    privatized = _as_leaves(updates, state)
    result = [jnp.zeros_like(p) for p in leaves]
    frames, moments = [], []
    for i, ((a, b), frame) in enumerate(zip(state.pairs, state.frames)):
      x, y = a.columns(privatized), b.columns(privatized)
      if adaptive:
        new_a, new_b, moment = _prism_adaptive.step(
            frame,
            x,
            y,
            state.moments[i],
            learning_rate=learning_rate,
            noise_stddev=noise_stddev,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
        )
        moments.append(moment)
      else:
        x, y = _prism_geometry.project(frame, x, y)
        new_a, new_b = _prism_geometry.retract(
            frame, -learning_rate * x, -learning_rate * y
        )
      old_a, old_b = a.columns(leaves), b.columns(leaves)
      da, db = new_a - old_a, new_b - old_b
      result[a.index], result[b.index] = a.restore(da), b.restore(db)
      frames.append(
          _prism_geometry.geometry(
              (old_a + da).astype(old_a.dtype), (old_b + db).astype(old_b.dtype)
          )
      )
    return state.tree.unflatten(result), _State(
        tuple(frames), tuple(moments), state.pairs, state.tree
    )

  return jax_privacy.optimizers.AugmentedGradientTransformation(
      init, update, pre_clipping_transform
  )
