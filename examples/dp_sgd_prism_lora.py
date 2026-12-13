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

"""Fits a rank-two linear adapter to synthetic data using PRISM and DP-SGD.

Run from the repository root with
``python -m examples.dp_sgd_prism_lora``. Each row of the synthetic batch is
one example. The model's update matrix is ``A @ B.T`` with rank-last factors.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax_privacy import clipping
from jax_privacy import noise_addition
from jax_privacy import optimizers
import optax


def _pair_fn(path, _):
  """Registers the two explicitly named factors of the output adapter."""
  for role in ('A', 'B'):
    if path == (jax.tree_util.DictKey(role),):
      return 'output', role
  return None


def _loss(params, batch):
  """Returns mean squared error for a batch of input/target pairs."""
  features, targets = batch
  predictions = features @ params['A'] @ params['B'].T
  return jnp.mean(jnp.square(predictions - targets))


def main() -> None:
  """Trains a small adapter and prints its loss on public synthetic data."""
  batch_size, steps, rank = 16, 8, 2
  noise_multiplier = 0.7
  key_x, key_y, key_a, key_b = jax.random.split(jax.random.key(3), 4)
  features = jax.random.normal(key_x, (steps * batch_size, 4))
  target_matrix = jax.random.normal(key_y, (4, 3))
  targets = features @ target_matrix
  params = {
      'A': 0.5 * jax.random.normal(key_a, (4, rank)),
      'B': 0.5 * jax.random.normal(key_b, (3, rank)),
  }

  clipped_grad = functools.partial(
      clipping.clipped_grad, _loss, l2_clip_norm=1.5, normalize_by=batch_size
  )
  stddev = noise_multiplier * clipped_grad().sensitivity()
  optimizer = optimizers.prism(0.03, _pair_fn, noise_stddev=stddev)
  state = optimizer.init(params)
  privatizer = noise_addition.gaussian_privatizer(stddev=stddev, rng=21)
  zeros = jax.tree.map(jnp.zeros_like, params)
  template = optimizer.pre_clipping_transform(state)(zeros)
  noise_state = privatizer.init(template)

  @jax.jit
  def train_step(params, state, noise_state, batch):
    grad_fn = clipped_grad(
        pre_clipping_transform=optimizer.pre_clipping_transform(state)
    )
    clipped = grad_fn(params, batch)
    noisy, noise_state = privatizer.update(clipped, noise_state)
    updates, state = optimizer.update(noisy, state, params)
    return optax.apply_updates(params, updates), state, noise_state

  for x, y in zip(
      features.reshape(steps, batch_size, -1),
      targets.reshape(steps, batch_size, -1),
      strict=True,
  ):
    params, state, noise_state = train_step(params, state, noise_state, (x, y))

  mse = float(_loss(params, (features, targets)))
  print(f'Steps: {steps}, synthetic MSE: {mse:.6f}')


if __name__ == '__main__':
  main()
