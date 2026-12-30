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

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax_privacy.experimental import gradient_canaries
import numpy as np
import optax


class RandomDirectionsTest(parameterized.TestCase):

  @parameterized.product(num_canaries=[1, 7], dtype=[jnp.float32, jnp.bfloat16])
  def test_unit_norm(self, num_canaries, dtype):
    params = {'w': jnp.zeros((3, 2), dtype), 'b': jnp.zeros(2, dtype)}
    in_c, out_c = gradient_canaries.random_directions(
        params, num_canaries, rng=0
    )
    canaries = jax.tree.map(lambda a, b: jnp.concatenate([a, b]), in_c, out_c)
    self.assertEqual(jax.tree.structure(canaries), jax.tree.structure(params))
    self.assertEqual(canaries['w'].shape, (num_canaries, 3, 2))
    self.assertEqual(canaries['b'].dtype, dtype)
    norms = jax.vmap(optax.tree.norm)(optax.tree.cast(canaries, float))
    np.testing.assert_allclose(norms, 1.0, rtol=10 * jnp.finfo(dtype).eps)

  def test_seeding(self):
    params = {'w': jnp.zeros((3, 2)), 'b': jnp.zeros(2)}
    canaries = gradient_canaries.random_directions(params, 8, rng=0)
    same = gradient_canaries.random_directions(
        params, 8, rng=np.random.default_rng(0)
    )
    other = gradient_canaries.random_directions(params, 8, rng=1)
    jax.tree.map(np.testing.assert_array_equal, canaries, same)
    rows = lambda c: np.sort(np.concatenate([c[0]['b'], c[1]['b']]), axis=0)
    self.assertNotEqual(len(canaries[0]['b']), len(other[0]['b']))
    self.assertFalse(np.array_equal(rows(canaries), rows(other)))

  def test_statistics(self):
    params = {'w': jnp.zeros(50), 'b': jnp.zeros(30)}
    in_c, out_c = gradient_canaries.random_directions(params, 4000, rng=0)
    self.assertEqual(len(in_c['w']) + len(out_c['w']), 4000)
    self.assertBetween(len(in_c['w']), 1800, 2200)
    canaries = jax.tree.map(lambda a, b: jnp.concatenate([a, b]), in_c, out_c)
    x = jnp.concatenate([canaries['w'], canaries['b']], axis=1)
    np.testing.assert_allclose(x.mean(axis=0), 0.0, atol=0.01)
    np.testing.assert_allclose(x.shape[1] * (x**2).mean(axis=0), 1.0, atol=0.1)

  def test_zero_canaries_raises(self):
    with self.assertRaises(ValueError):
      gradient_canaries.random_directions({'w': jnp.zeros(3)}, 0)


if __name__ == '__main__':
  absltest.main()
