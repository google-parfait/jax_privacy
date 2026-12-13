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

"""Adaptive PRISM postprocessing of a single privatized tangent vector."""

from __future__ import annotations

import typing

import jax
import jax.numpy as jnp
from jax_privacy.experimental import _prism_geometry as geometry


class Moments(typing.NamedTuple):
  """First and rank-by-rank second moments in aligned factor coordinates."""

  count: jax.Array
  first_a: jax.Array
  first_b: jax.Array
  second_a: jax.Array
  second_b: jax.Array


def init_moments(frame: geometry.Frame) -> Moments:
  """Initializes adaptive moments for one pair."""
  rank = frame.left.value.shape[1]
  second = jnp.zeros((rank, rank), dtype=frame.left.value.dtype)
  return Moments(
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


def step(
    frame: geometry.Frame,
    x: jax.Array,
    y: jax.Array,
    moments: Moments,
    *,
    learning_rate: float,
    noise_stddev: float,
    beta1: float,
    beta2: float,
    eps: float,
) -> tuple[jax.Array, jax.Array, Moments]:
  """Lifts a private tangent in a balanced gauge and retracts an adaptive step.

  At a singular product a balanced lift can lose the accessible tangent
  directions. In that case take the projected gradient step and reset moments.
  """
  x, y = geometry.project(frame, x, y)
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
    rotation = geometry.alignment(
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
    new_a, new_b = geometry.retract(
        frame, dx, dy, align_to=(balanced_a, balanced_b)
    )
    return new_a, new_b, Moments(count, first_a, first_b, second_a, second_b)

  def singular_step():
    new_a, new_b = geometry.retract(
        frame, -learning_rate * x, -learning_rate * y
    )
    return new_a, new_b, init_moments(frame)

  return jax.lax.cond(full_rank, adaptive_step, singular_step)
