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

"""Compact coordinates for the differential of the low-rank product."""

from __future__ import annotations

import typing

import jax
import jax.numpy as jnp


class _Factor(typing.NamedTuple):
  """Thin SVD of one column factor and its numerical support."""

  value: jax.Array
  basis: jax.Array
  active: jax.Array
  coefficients: jax.Array
  inverse: jax.Array

  @property
  def support(self) -> jax.Array:
    """Left singular vectors with null directions set to zero."""
    return self.basis * self.active


class Frame(typing.NamedTuple):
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


def _factor(value):
  """Builds supported coordinates without squaring the condition number."""
  basis, singular, vh = jnp.linalg.svd(value, full_matrices=False)
  tol = jnp.finfo(value.dtype).eps * max(value.shape) * singular[0]
  active = singular > tol
  reciprocal = active / jnp.where(active, singular, 1)
  return _Factor(
      value, basis, active, singular[:, None] * vh, vh.T * reciprocal
  )


def geometry(a: jax.Array, b: jax.Array) -> Frame:
  """Builds a frame for Z = A B-transpose, keeping the rank axis last."""
  dtype = jnp.result_type(a, b, jnp.float32)
  return Frame(_factor(a.astype(dtype)), _factor(b.astype(dtype)))


def project(
    frame: Frame, x: jax.Array, y: jax.Array
) -> tuple[jax.Array, jax.Array]:
  """Orthogonally projects coordinates onto the range of the tangent encoder."""
  qa = frame.qa
  x = x - qa @ (qa.T @ x)
  return x * frame.right.active, y * frame.left.active


def encode(
    frame: Frame, grad_a: jax.Array, grad_b: jax.Array
) -> tuple[jax.Array, jax.Array]:
  """Encodes an intrinsic per-example gradient into two isometric blocks.

  With column factors, the chain rule gives grad_a = G B and grad_b = G.T A.
  Undoing each factor's small right coefficient matrix recovers G Qb and
  G.T Qa. Removing the column space of A from the first block makes their
  decoded contributions Frobenius-orthogonal. Leading batch axes are allowed.
  """
  return project(
      frame, grad_a @ frame.right.inverse, grad_b @ frame.left.inverse
  )


def alignment(
    a: jax.Array, b: jax.Array, ref_a: jax.Array, ref_b: jax.Array
) -> jax.Array:
  """Returns the shared orthogonal rotation closest to the reference factors."""
  u, _, vh = jnp.linalg.svd(a.T @ ref_a + b.T @ ref_b, full_matrices=False)
  return u @ vh


def retract(
    frame: Frame,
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
      rotation = alignment(a, b, *align_to)
      a, b = a @ rotation, b @ rotation
    return a, b

  return jax.lax.cond(
      jnp.any(dx != 0) | jnp.any(dy != 0),
      take_step,
      lambda: (frame.left.value, frame.right.value),
  )
