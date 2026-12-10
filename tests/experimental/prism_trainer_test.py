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

"""Exercises PRISM through the JIT-compiled public DPTrainer API."""

from __future__ import annotations

from absl.testing import absltest
import jax.numpy as jnp
from jax_privacy import execution_plan
from jax_privacy import optimizers
from jax_privacy import training
import numpy as np


class PrismTrainerTest(absltest.TestCase):

  def test_iid_gaussian_plan_clips_in_intrinsic_coordinates(self):
    a = jnp.array([[2.0], [0.0], [0.0]])
    b = jnp.array([[3.0], [0.0]])
    params = {'A': a, 'B': b}
    initial_product = np.asarray(a @ b.T).copy()
    grad = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    batch = jnp.stack([grad, -grad])
    config = execution_plan.BandMFConfig(
        strategy=[1.0],
        iterations=2,
        expected_participations=2,
        noise_multiplier=0.7,
        l2_clip_norm=1.5,
        rescale_to_unit_norm=False,
        normalize_by=2,
    )

    def loss_fn(params, batch, key):
      del key
      product = params['A'] @ params['B'].T
      return jnp.mean(jnp.sum(batch * product, axis=(-2, -1))), ()

    def pair_fn(path, _):
      return 'layer', path[0].key

    stddev = 0.7 * config.make(rng=0).clipped_grad(loss_fn).sensitivity()
    trainer = training.DPTrainer(
        config=config,
        loss_fn=loss_fn,
        optimizer=optimizers.prism(0.01, pair_fn, noise_stddev=stddev),
    )
    state = trainer.init(params, rng=42)
    mask = jnp.array([False, False])
    state, aux = trainer.train_step(state, batch, mask)

    np.testing.assert_allclose(aux.grad_norms, [np.sqrt(39)] * 2, rtol=1e-5)
    state, _ = trainer.train_step(state, batch, mask)
    product = np.asarray(state.params['A'] @ state.params['B'].T)
    self.assertEqual(int(state.step), 2)
    self.assertTrue(np.isfinite(product).all())
    self.assertFalse(np.allclose(product, initial_product))


if __name__ == '__main__':
  absltest.main()
