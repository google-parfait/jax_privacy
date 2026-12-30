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

"""Gradient canaries for white-box privacy auditing.

A gradient canary is an extra example whose gradient is a fixed direction in
parameter space, so it is clipped and noised like any other example. This
follows these references (the second in its white-box setting):

* "One-shot Empirical Privacy Estimation for Federated Learning"
  `Andrew et al. (2024) <https://arxiv.org/abs/2302.03098>`_
* "Privacy Auditing with One (1) Training Run"
  `Steinke et al. (2023) <https://arxiv.org/abs/2305.08846>`_
"""

from __future__ import annotations

import jax
import numpy as np
import optax

from .. import _random
from .. import _validate


def random_directions(
    params: optax.ArrayTree,
    num_canaries: int,
    *,
    rng: np.random.Generator | int | None = None,
) -> tuple[optax.ArrayTree, optax.ArrayTree]:
  """Samples held-in and held-out gradient canaries shaped like ``params``.

  Each canary is a direction drawn uniformly from the unit sphere over all
  coordinates of ``params`` (unit norm up to the precision of the leaf dtypes).
  All canaries are drawn first, then each is held in independently with
  probability 1/2 as in Steinke et al. (2023), so the numbers of held-in and
  held-out canaries are random.

  Example Usage:
    >>> import jax.numpy as jnp
    >>> from jax_privacy.experimental import gradient_canaries
    >>> params = {'w': jnp.zeros((3, 2)), 'b': jnp.zeros(2)}
    >>> in_canaries, out_canaries = gradient_canaries.random_directions(
    ...     params, 8, rng=0
    ... )
    >>> in_canaries['w'].shape, out_canaries['w'].shape
    ((3, 3, 2), (5, 3, 2))
    >>> first = jax.tree.map(lambda x: x[0], in_canaries)
    >>> round(float(optax.tree.norm(first)), 4)
    1.0

  Args:
    params: Model parameter PyTree defining the structure, shapes, and dtypes
      of the canaries.
    num_canaries: Total number of held-in and held-out canaries.
    rng: Optional random seed or ``numpy.random.Generator`` for sampling the
      canaries and their membership.

  Returns:
    A tuple ``(in_canaries, out_canaries)`` of PyTrees with the structure of
    ``params`` and a leading canary axis.
  """
  _validate.positive(num_canaries=num_canaries)
  rng = _random.default_rng(rng)
  keys = jax.random.split(_random.default_prng_key(rng), num_canaries)

  def draw(key):
    direction = optax.tree.random_like(key, params, dtype=float)
    norm = optax.tree.norm(direction)
    return optax.tree.cast_like(optax.tree.scale(1 / norm, direction), params)

  directions = jax.vmap(draw)(keys)
  is_in = rng.random(num_canaries) < 0.5
  in_canaries = jax.tree.map(lambda x: x[is_in], directions)
  out_canaries = jax.tree.map(lambda x: x[~is_in], directions)
  return in_canaries, out_canaries
