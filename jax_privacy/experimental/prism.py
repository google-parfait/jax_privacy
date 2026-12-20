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
Use scalar global clipping across all pairs, then add Gaussian noise with
the JAX Privacy privatizer. The optimizer consumes this single release,
computes the adaptive direction, and retracts to the adapter rank.
See `Wang and Zhang (2026) <https://arxiv.org/abs/2606.00944>`_.
"""

from __future__ import annotations

import collections.abc
import dataclasses
import typing

import jax
import jax.numpy as jnp
import jax_privacy
from jax_privacy import _validate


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


class _Factor(typing.NamedTuple):
  """Thin SVD of one column factor and its numerical support."""

  value: jax.Array
  basis: jax.Array
  active: jax.Array
  coefficients: jax.Array
  inverse: jax.Array
  rotation: jax.Array

  @property
  def support(self) -> jax.Array:
    """Left singular vectors with null directions set to zero."""
    return self.basis * self.active


class _Frame(typing.NamedTuple):
  """Bases and small coordinate maps for a single LoRA module."""

  left: _Factor
  right: _Factor

  @property
  def qa(self) -> jax.Array:
    """Orthonormal basis of the column space, padded with zero columns."""
    return self.left.support

  @property
  def qb(self) -> jax.Array:
    """Orthonormal basis of the row space, padded with zero columns."""
    return self.right.support

  @property
  def core(self) -> jax.Array:
    """Product in the two unmasked thin bases, including small components."""
    return self.left.coefficients @ self.right.coefficients.T


def _to_polar(frame, x, y):
  return x @ frame.right.rotation, y @ frame.left.rotation


def _from_polar(frame, x, y):
  return x @ frame.right.rotation.T, y @ frame.left.rotation.T


def _factor(value):
  """Builds supported coordinates without squaring the condition number."""
  basis, singular, vh = jnp.linalg.svd(value, full_matrices=False)
  tol = jnp.finfo(value.dtype).eps * max(value.shape) * singular[0]
  active = singular > tol
  reciprocal = active / jnp.where(active, singular, 1)
  rotation = jnp.where(
      jnp.all(active), vh, jnp.eye(vh.shape[0], dtype=vh.dtype)
  )
  return _Factor(
      value, basis, active, singular[:, None] * vh, vh.T * reciprocal, rotation
  )


def _geometry(a: jax.Array, b: jax.Array) -> _Frame:
  """Builds a frame for Z = A B-transpose, keeping the rank axis last."""
  dtype = jnp.result_type(a, b, jnp.float32)
  return _Frame(_factor(a.astype(dtype)), _factor(b.astype(dtype)))


def _project(
    frame: _Frame, x: jax.Array, y: jax.Array
) -> tuple[jax.Array, jax.Array]:
  """Orthogonally projects coordinates onto the range of the tangent encoder."""
  qa = frame.qa
  x = x - qa @ (qa.T @ x)
  return x * frame.right.active, y * frame.left.active


def _encode(
    frame: _Frame, grad_a: jax.Array, grad_b: jax.Array
) -> tuple[jax.Array, jax.Array]:
  """Encodes an intrinsic per-example gradient into two isometric blocks.

  With column factors, the chain rule gives grad_a = G B and grad_b = G.T A.
  Undoing each factor's small right coefficient matrix recovers G Qb and
  G.T Qa. Removing the column space of A from the first block makes their
  decoded contributions Frobenius-orthogonal. Leading batch axes are allowed.
  """
  return _project(
      frame, grad_a @ frame.right.inverse, grad_b @ frame.left.inverse
  )


def _alignment(
    a: jax.Array, b: jax.Array, ref_a: jax.Array, ref_b: jax.Array
) -> jax.Array:
  """Returns the shared orthogonal rotation closest to the reference factors."""
  u, _, vh = jnp.linalg.svd(a.T @ ref_a + b.T @ ref_b, full_matrices=False)
  return u @ vh


def _retract(
    frame: _Frame,
    dx: jax.Array,
    dy: jax.Array,
    *,
    align_to: tuple[jax.Array, jax.Array] | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Truncates Z + dx Qb.T + Qa dy.T to rank r using at most a 2r core."""
  dx = dx * frame.right.active
  dy = dy * frame.left.active

  def take_step():
    left = jnp.concatenate((frame.left.basis, dx), axis=1)
    base = frame.right.basis @ frame.core.T
    right = jnp.concatenate((base + dy, frame.right.basis), axis=1)
    ql, rl = jnp.linalg.qr(left)
    qr, rr = jnp.linalg.qr(right)
    u, s, vh = jnp.linalg.svd(rl @ rr.T, full_matrices=False)
    rank = frame.qa.shape[1]
    root = jnp.sqrt(s[:rank])
    a, b = (ql @ u[:, :rank]) * root, (qr @ vh[:rank].T) * root
    if align_to is not None:
      rotation = _alignment(a, b, *align_to)
      a, b = a @ rotation, b @ rotation
    return a, b

  return jax.lax.cond(
      jnp.any(dx != 0) | jnp.any(dy != 0),
      take_step,
      lambda: (frame.left.value, frame.right.value),
  )


class _Moments(typing.NamedTuple):
  """First and rank-by-rank second moments in aligned factor coordinates."""

  count: jax.Array
  first_a: jax.Array
  first_b: jax.Array
  second_a: jax.Array
  second_b: jax.Array


def _init_moments(frame: _Frame) -> _Moments:
  """Initializes adaptive moments for one pair."""
  rank = frame.left.value.shape[1]
  second = jnp.zeros((rank, rank), dtype=frame.left.value.dtype)
  return _Moments(
      jnp.zeros((), dtype=jnp.int32),
      jnp.zeros_like(frame.left.value),
      jnp.zeros_like(frame.right.value),
      second,
      second,
  )


def _direction(grad, first, second, count, beta1, beta2, eps, floor):
  """Applies the bias-corrected, spectrally clamped right preconditioner."""
  first = beta1 * first + (1 - beta1) * grad
  gram = (grad.T @ grad) / grad.shape[0]
  second = beta2 * second + (1 - beta2) * gram
  correct_first = -jnp.expm1(count * jnp.log1p(-(1 - beta1)))
  correct_second = -jnp.expm1(count * jnp.log1p(-(1 - beta2)))
  second_hat = second / correct_second
  values, vectors = jnp.linalg.eigh(second_hat)
  values = jnp.maximum(jnp.maximum(values, 0) + eps, floor)
  values = jnp.maximum(values, values[-1] / 1e4)
  inverse_root = (vectors * jax.lax.rsqrt(values)) @ vectors.T
  return (first / correct_first) @ inverse_root, first, second


def _adaptive_step(
    frame: _Frame,
    x: jax.Array,
    y: jax.Array,
    moments: _Moments,
    *,
    learning_rate: float,
    noise_stddev: float,
    beta1: float,
    beta2: float,
    eps: float,
) -> tuple[jax.Array, jax.Array, _Moments]:
  """Lifts a private tangent in a balanced gauge and retracts an adaptive step.

  At a singular product a balanced lift can lose the accessible tangent
  directions. In that case take the projected gradient step and reset moments.
  """
  x, y = _project(frame, x, y)
  left, singular, right_t = jnp.linalg.svd(frame.core, full_matrices=False)
  rank = singular.size
  threshold = jnp.finfo(singular.dtype).eps * rank * singular[0]
  full_rank = (
      jnp.all(frame.left.active)
      & jnp.all(frame.right.active)
      & (singular[-1] > threshold)
  )

  def adaptive_step():
    u, v = frame.qa @ left, frame.qb @ right_t.T
    root = jnp.sqrt(singular)
    balanced_a, balanced_b = u * root, v * root
    rotation = _alignment(
        balanced_a, balanced_b, frame.left.value, frame.right.value
    )
    balanced_a, balanced_b = balanced_a @ rotation, balanced_b @ rotation

    y_u = y @ left
    overlap = y_u.T @ v
    weights = overlap / (singular[:, None] + singular[None, :])
    grad_a = (x @ right_t.T) / root + u @ (weights * root)
    grad_b = (y_u - v @ overlap.T) / root + v @ (weights.T * root)
    count = moments.count + 1
    floor = 0.5 * noise_stddev**2
    args = count, beta1, beta2, eps, floor
    dir_a, first_a, second_a = _direction(
        grad_a @ rotation, moments.first_a, moments.second_a, *args
    )
    dir_b, first_b, second_b = _direction(
        grad_b @ rotation, moments.first_b, moments.second_b, *args
    )
    dx = -learning_rate * (dir_a @ (frame.qb.T @ balanced_b).T)
    dy = -learning_rate * (dir_b @ (frame.qa.T @ balanced_a).T)
    new_a, new_b = _retract(frame, dx, dy, align_to=(balanced_a, balanced_b))
    return new_a, new_b, _Moments(count, first_a, first_b, second_a, second_b)

  def singular_step():
    new_a, new_b = _retract(frame, -learning_rate * x, -learning_rate * y)
    return new_a, new_b, _init_moments(frame)

  return jax.lax.cond(full_rank, adaptive_step, singular_step)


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
    polar_coordinates: bool = True,
    beta1: float = 0.9,
    beta2: float = 0.99,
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
      For BandMF, use the RMS of the per-step standard deviations.
      This parameter sets the adaptive floor. The privatizer adds the noise.
    adaptive: Apply PRISM's matrix preconditioner. Disable to take intrinsic
      gradient steps followed by rank truncation.
    polar_coordinates: Use the polar basis U @ V.T for full-rank factors.
      This cancels paired sign flips in the singular vectors across steps.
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
        _geometry(a.columns(leaves), b.columns(leaves)) for a, b in pairs
    )
    moments = tuple(_init_moments(f) for f in frames) if adaptive else ()
    return _State(frames, moments, pairs, tree)

  def pre_clipping_transform(state):
    def transform(gradients, inverse=False):
      leaves = _as_leaves(gradients, state)
      result = [jnp.zeros_like(g) for g in leaves]
      for (a, b), frame in zip(state.pairs, state.frames):
        x, y = a.columns(leaves), b.columns(leaves)
        if inverse:
          if polar_coordinates:
            x, y = _from_polar(frame, x, y)
          x, y = _project(frame, x, y)
          left, right = frame.left.value, frame.right.value
          gx = x @ (frame.qb.T @ right) + frame.qa @ (y.T @ right)
          gy = y @ (frame.qa.T @ left) + frame.qb @ (x.T @ left)
        else:
          gx, gy = _encode(frame, x, y)
          if polar_coordinates:
            gx, gy = _to_polar(frame, gx, gy)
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
      if polar_coordinates:
        x, y = _from_polar(frame, x, y)
      if adaptive:
        new_a, new_b, moment = _adaptive_step(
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
        x, y = _project(frame, x, y)
        new_a, new_b = _retract(frame, -learning_rate * x, -learning_rate * y)
      old_a, old_b = a.columns(leaves), b.columns(leaves)
      da, db = new_a - old_a, new_b - old_b
      result[a.index], result[b.index] = a.restore(da), b.restore(db)
      frames.append(
          _geometry(
              (old_a + da).astype(old_a.dtype), (old_b + db).astype(old_b.dtype)
          )
      )
    return state.tree.unflatten(result), _State(
        tuple(frames), tuple(moments), state.pairs, state.tree
    )

  return jax_privacy.optimizers.AugmentedGradientTransformation(
      init, update, pre_clipping_transform
  )
