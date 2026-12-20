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

"""Independent dense references for the PRISM geometry and DP training path."""

from __future__ import annotations

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax_privacy import clipping
from jax_privacy import noise_addition
from jax_privacy import optimizers
from jax_privacy.experimental import prism
import numpy as np
import optax


def _factors():
  """Returns deterministic non-orthogonal factors with different dimensions."""
  a = jnp.array([[1.0, 0.5], [-0.5, 1.0], [0.2, 0.7], [1.5, -0.2]])
  b = jnp.array([[0.3, 1.2], [1.0, -0.2], [0.7, 0.5]])
  return a, b


def _dense_projection(a, b, grad):
  """Projects onto the tangent space using uncompressed ambient matrices."""
  a, b, grad = map(np.asarray, (a, b, grad))
  left = a @ np.linalg.pinv(a)
  right = b @ np.linalg.pinv(b)
  return left @ grad + grad @ right - left @ grad @ right


def _best_rank(matrix, rank):
  """Returns the truncated SVD of a dense reference matrix."""
  u, s, vh = np.linalg.svd(matrix, full_matrices=False)
  return (u[:, :rank] * s[:rank]) @ vh[:rank]


class PrismGeometryTest(parameterized.TestCase):

  def test_encoded_norm_and_lift_match_intrinsic_gradient(self):
    a, b = _factors()
    grad = jnp.asarray(np.random.default_rng(2).normal(size=(4, 3)), a.dtype)
    frame = prism._geometry(a, b)
    x, y = prism._encode(frame, grad @ b, grad.T @ a)
    expected = _dense_projection(a, b, grad)
    np.testing.assert_allclose(
        x @ frame.qb.T + frame.qa @ y.T, expected, atol=3e-6
    )
    np.testing.assert_allclose(
        jnp.sum(x**2) + jnp.sum(y**2), np.sum(expected**2), rtol=3e-6
    )

  def test_decoded_spherical_noise_has_exact_projector_covariance(self):
    a, b = _factors()
    frame = prism._geometry(a, b)

    def decode(z):
      x = z[: a.size].reshape(a.shape)
      y = z[a.size :].reshape(b.shape)
      x, y = prism._project(frame, x, y)
      return (x @ frame.qb.T + frame.qa @ y.T).ravel()

    decoder = np.asarray(jax.vmap(decode)(jnp.eye(a.size + b.size))).T
    m, n = a.shape[0], b.shape[0]
    ambient_basis = np.eye(m * n).reshape(-1, m, n)
    projector = np.stack(
        [_dense_projection(a, b, g).ravel() for g in ambient_basis], axis=1
    )
    np.testing.assert_allclose(decoder @ decoder.T, projector, atol=3e-6)

  @parameterized.parameters('A', 'B')
  def test_one_sided_initialization_keeps_only_observable_directions(
      self, zero
  ):
    a, b = _factors()
    if zero == 'A':
      a = jnp.zeros_like(a)
    else:
      b = jnp.zeros_like(b)
    frame = prism._geometry(a, b)
    grad = jnp.reshape(jnp.arange(12, dtype=a.dtype), (4, 3))
    x, y = prism._encode(frame, grad @ b, grad.T @ a)
    expected = _dense_projection(a, b, grad)
    np.testing.assert_allclose(
        x @ frame.qb.T + frame.qa @ y.T, expected, atol=5e-6
    )
    unchanged = prism._retract(frame, 0.0 * x, 0.0 * y)
    np.testing.assert_array_equal(unchanged[0], a)
    np.testing.assert_array_equal(unchanged[1], b)
    new_a, new_b = prism._retract(frame, -0.05 * x, -0.05 * y)
    np.testing.assert_allclose(new_a @ new_b.T, -0.05 * expected, atol=2e-6)

  def test_retraction_matches_dense_best_rank(self):
    a, b = _factors()
    frame = prism._geometry(a, b)
    grad = jnp.asarray(np.random.default_rng(41).normal(size=(4, 3)), a.dtype)
    x, y = prism._encode(frame, grad @ b, grad.T @ a)
    new_a, new_b = prism._retract(frame, -0.3 * x, -0.3 * y)
    expected = _best_rank(a @ b.T - 0.3 * _dense_projection(a, b, grad), 2)
    np.testing.assert_allclose(new_a @ new_b.T, expected, atol=4e-6)


def _pair_fn(path, leaf):
  """Pairs A and B by parent key and ignores other leaves."""
  del leaf
  role = path[-1].key
  if role in ('A', 'B'):
    return tuple(path[:-1]), role
  return None


def _model():
  """Returns two differently shaped adapters and a frozen bias."""
  a, b = _factors()
  return {
      'left': {'A': a, 'B': b},
      'right': {'A': b + 0.2, 'B': a - 0.3},
      'bias': jnp.array(2.5),
  }


def _data():
  """Returns small/large, nonparallel per-example gradient matrices."""
  rng = np.random.default_rng(39)
  scales = np.array([0.02, 1.0, 3.0])[:, None, None]
  return {
      'left': jnp.array(rng.normal(size=(3, 4, 3)) * scales, jnp.float32),
      'right': jnp.array(rng.normal(size=(3, 3, 4)) * scales, jnp.float32),
  }


def _loss(params, example):
  """Linear loss gives exact dense per-adapter gradients for comparison."""
  return 100 * params['bias'] + sum(
      jnp.sum((params[k]['A'] @ params[k]['B'].T) * example[k])
      for k in ('left', 'right')
  )


class PrismTrainingTest(parameterized.TestCase):

  def test_global_clipping_then_retraction_matches_dense_reference(self):
    params, batch = _model(), _data()
    eta, clip, logical_size = 0.2, 1.1, 5.0
    opt = optimizers.prism(eta, _pair_fn, noise_stddev=0.0, adaptive=False)
    state = opt.init(params)
    grad_fn = clipping.clipped_grad(
        _loss,
        keep_batch_dim=False,
        normalize_by=logical_size,
        l2_clip_norm=clip,
        microbatch_size=1,
        return_grad_norms=True,
        pre_clipping_transform=opt.pre_clipping_transform(state),
    )
    grad, aux = grad_fn(params, batch)
    gaussian = noise_addition.gaussian_privatizer(stddev=0.0, rng=42)
    grad, _ = gaussian.update(grad, gaussian.init(grad))
    updates, _ = opt.update(grad, state, params)
    result = optax.apply_updates(params, updates)

    projected = {
        k: np.stack([
            _dense_projection(params[k]['A'], params[k]['B'], g)
            for g in gradients
        ])
        for k, gradients in batch.items()
    }
    norms = np.sqrt(sum(np.sum(g**2, axis=(1, 2)) for g in projected.values()))
    self.assertLess(norms[0], clip)
    self.assertGreater(norms[-1], clip)
    np.testing.assert_allclose(aux.grad_norms, norms, rtol=2e-5)
    np.testing.assert_allclose(grad_fn.sensitivity(), clip / logical_size)
    weights = np.minimum(1.0, clip / norms)
    for k, g in projected.items():
      step = np.einsum('i,imn->mn', weights, g) / logical_size
      old = params[k]['A'] @ params[k]['B'].T
      expected = _best_rank(old - eta * step, 2)
      actual = result[k]['A'] @ result[k]['B'].T
      np.testing.assert_allclose(actual, expected, atol=6e-6)
    np.testing.assert_array_equal(params['bias'], result['bias'])

  @parameterized.parameters(0.45, 5.0)
  def test_adaptive_first_step_matches_dense_horizontal_lift(self, tau):
    a = np.array([[2.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    b = np.array([[0.0, 1.0], [2.0, 0.0], [0.0, 0.0]])
    grad = np.random.default_rng(7).normal(size=(4, 3))
    tangent = _dense_projection(a, b, grad)
    basis = np.eye(a.size + b.size)
    jacobian = np.stack(
        [
            (
                v[: a.size].reshape(a.shape) @ b.T
                + a @ v[a.size :].reshape(b.shape).T
            ).ravel()
            for v in basis
        ],
        axis=1,
    )
    lift = np.linalg.lstsq(jacobian, tangent.ravel(), rcond=None)[0]
    eta, eps = 0.03, 1e-6

    def precondition(block):
      gram = block.T @ block / block.shape[0]
      vals, vecs = np.linalg.eigh(gram)
      vals = np.maximum(vals + eps, 0.5 * tau**2)
      vals = np.maximum(vals, np.max(vals) / 1e4)
      return block @ ((vecs * (vals**-0.5)) @ vecs.T)

    ua = precondition(lift[: a.size].reshape(a.shape))
    ub = precondition(lift[a.size :].reshape(b.shape))
    expected = _best_rank(a @ b.T - eta * (ua @ b.T + a @ ub.T), 2)

    params = {'A': jnp.array(a, jnp.float32), 'B': jnp.array(b, jnp.float32)}
    opt = optimizers.prism(eta, _pair_fn, noise_stddev=tau, eps=eps)
    state = opt.init(params)
    g = jnp.array(grad, jnp.float32)
    grads = {'A': g @ params['B'], 'B': g.T @ params['A']}
    coords = opt.pre_clipping_transform(state)(grads)
    updates, _ = opt.update(coords, state, params)
    actual = optax.apply_updates(params, updates)
    np.testing.assert_allclose(actual['A'] @ actual['B'].T, expected, atol=1e-5)

  @parameterized.parameters(False, True)
  def test_multistep_nonsingular_gauge_invariance(self, adaptive):
    a, b = _factors()
    transform = jnp.array([[2.0, -0.3], [0.7, 0.8]])
    gradient = jnp.asarray(
        np.random.default_rng(1).normal(size=(4, 3)), a.dtype
    )
    opt = optimizers.prism(0.03, _pair_fn, noise_stddev=0.0, adaptive=adaptive)

    @jax.jit
    def step(params, state, g):
      grads = {'A': g @ params['B'], 'B': g.T @ params['A']}
      encoded = opt.pre_clipping_transform(state)(grads)
      updates, state = opt.update(encoded, state, params)
      return optax.apply_updates(params, updates), state

    params1 = {'A': a, 'B': b}
    params2 = {'A': a @ transform, 'B': b @ jnp.linalg.inv(transform).T}
    state1, state2 = opt.init(params1), opt.init(params2)
    for i in range(3):
      g = jnp.roll(gradient, i, axis=0)
      params1, state1 = step(params1, state1, g)
      params2, state2 = step(params2, state2, g)
      np.testing.assert_allclose(
          params1['A'] @ params1['B'].T,
          params2['A'] @ params2['B'].T,
          atol=5e-5,
      )

  @parameterized.parameters(False, True)
  def test_polar_coordinates_match_dense_projection(self, zero_b):
    a, b = _factors()
    if zero_b:
      b = jnp.zeros_like(b)
    g = jnp.array(np.random.default_rng(3).normal(size=(4, 3)), a.dtype)
    params = {'A': a, 'B': b}
    opt = optimizers.prism(0.001, _pair_fn, noise_stddev=0.2)
    transform = opt.pre_clipping_transform(opt.init(params))
    grads = {'A': g @ b, 'B': g.T @ a}
    encoded = transform(grads)

    def polar(factor):
      u, _, vh = np.linalg.svd(factor, full_matrices=False)
      return u @ vh

    qa = polar(a)
    qb = np.zeros_like(b) if zero_b else polar(b)
    expected_a = (np.eye(a.shape[0]) - qa @ qa.T) @ g @ qb
    expected_b = g.T @ qa
    np.testing.assert_allclose(encoded['A'], expected_a, atol=2e-6)
    np.testing.assert_allclose(encoded['B'], expected_b, atol=2e-6)
    decoded = transform(encoded, inverse=True)
    for role, grad in grads.items():
      np.testing.assert_allclose(decoded[role], grad, atol=5e-6)

  def test_polar_update_matches_rotated_svd_update(self):
    a, b = _factors()
    params = {'A': a, 'B': b}
    raw = optimizers.prism(
        0.001, _pair_fn, noise_stddev=0.2, polar_coordinates=False
    )
    polar = optimizers.prism(0.001, _pair_fn, noise_stddev=0.2)
    rng = np.random.default_rng(19)
    x = jnp.array(rng.normal(size=a.shape), a.dtype)
    y = jnp.array(rng.normal(size=b.shape), b.dtype)
    state = raw.init(params)
    frame = state.frames[0]
    rotated = {'A': x @ frame.right.rotation, 'B': y @ frame.left.rotation}
    expected, _ = raw.update({'A': x, 'B': y}, state, params)
    actual, _ = polar.update(rotated, polar.init(params), params)
    for role in params:
      np.testing.assert_allclose(actual[role], expected[role], atol=2e-6)

  def test_inverse_transform_recovers_factor_pullbacks(self):
    params = _model()
    example = jax.tree.map(lambda x: x[2], _data())
    gradients = jax.grad(_loss)(params, example)
    opt = optimizers.prism(0.1, _pair_fn, noise_stddev=0.5)
    transform = opt.pre_clipping_transform(opt.init(params))
    recovered = transform(transform(gradients), inverse=True)
    for pair in ('left', 'right'):
      for role in ('A', 'B'):
        np.testing.assert_allclose(
            recovered[pair][role], gradients[pair][role], atol=7e-6
        )
    self.assertEqual(float(recovered['bias']), 0.0)

  def test_rank_axis_metadata_supports_transposed_factor(self):
    a, b = _factors()
    params = {'encoder': (a.T, b)}

    def identify(path, leaf):
      del leaf
      if path[-1].idx == 0:
        return prism.LoRAFactor('encoder', 'A', rank_axis=0)
      return prism.LoRAFactor('encoder', 'B', rank_axis=1)

    g = jnp.reshape(jnp.arange(12, dtype=a.dtype), (4, 3)) / 5.0
    opt = optimizers.prism(0.1, identify, noise_stddev=0.0, adaptive=False)
    state = opt.init(params)
    grads = {'encoder': ((g @ b).T, g.T @ a)}
    encoded = opt.pre_clipping_transform(state)(grads)
    updates, _ = opt.update(encoded, state, params)
    new_at, new_b = optax.apply_updates(params, updates)['encoder']
    expected = _best_rank(a @ b.T - 0.1 * _dense_projection(a, b, g), 2)
    np.testing.assert_allclose(new_at.T @ new_b.T, expected, atol=4e-6)

  @parameterized.parameters(
      dict(params={'A': jnp.ones((3, 1))}),
      dict(params={'A': jnp.ones((3, 1)), 'B': jnp.ones((4, 2))}),
      dict(params={'A': jnp.ones((3, 0)), 'B': jnp.ones((4, 0))}),
      dict(params={'A': jnp.ones(3), 'B': jnp.ones(3)}),
  )
  def test_rejects_malformed_factors_at_init(self, params):
    opt = optimizers.prism(0.1, _pair_fn, noise_stddev=0.0)
    with self.assertRaises(ValueError):
      opt.init(params)


if __name__ == '__main__':
  absltest.main()
