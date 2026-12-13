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
from jax_privacy import _validate
import numpy as np


class ValidateTest(parameterized.TestCase):

  @parameterized.product(
      closed=['both', 'left', 'right', 'neither'], value=[0.0, 0.5, 1.0]
  )
  def test_endpoints(self, closed, value):
    lo_ok = value > 0 or closed in ('both', 'left')
    hi_ok = value < 1 or closed in ('both', 'right')
    if lo_ok and hi_ok:
      _validate.in_range(0, 1, closed=closed, x=value)
    else:
      with self.assertRaisesRegex(ValueError, 'Expected x='):
        _validate.in_range(0, 1, closed=closed, x=value)

  @parameterized.parameters(
      ('both', r'\[0, 1\]'),
      ('left', r'\[0, 1\)'),
      ('right', r'\(0, 1\]'),
      ('neither', r'\(0, 1\)'),
  )
  def test_error_message_shows_interval(self, closed, interval):
    with self.assertRaisesRegex(ValueError, interval):
      _validate.in_range(0, 1, closed=closed, x=2.0)

  def test_rejects_unknown_closed(self):
    with self.assertRaises(ValueError):
      _validate.in_range(0, 1, closed='top', x=0.5)

  def test_validates_all_values(self):
    with self.assertRaisesRegex(ValueError, 'Expected y='):
      _validate.in_range(0, 1, x=0.5, y=1.5)

  def test_array_values(self):
    _validate.non_negative(x=[0.0, 1.0], y=jax.numpy.zeros((2, 2)))
    _validate.positive(x=[0.5, 1.0], y=jax.numpy.ones((2, 2)))
    _validate.in_range(0, 1, closed='neither', x=[0.25, 0.75])
    with self.assertRaisesRegex(ValueError, 'Expected x='):
      _validate.non_negative(x=[0.0, -0.1])
    with self.assertRaisesRegex(ValueError, 'Expected x='):
      _validate.positive(x=[1.0, 0.0])
    with self.assertRaisesRegex(ValueError, 'Expected x='):
      _validate.in_range(0, 1, closed='neither', x=[0.5, 1.0])

  def test_finite(self):
    _validate.finite(x=1.0, y=[0.0, -2.0], z=jax.numpy.zeros(3))
    with self.assertRaisesRegex(ValueError, 'Expected y=inf to be finite. Why'):
      _validate.finite(context='Why', x=1.0, y=float('inf'))
    with self.assertRaisesRegex(ValueError, 'Expected x='):
      _validate.finite(x=[1.0, float('nan')])

  def test_ndim(self):
    _validate.ndim(1, x=[1, 2, 3], y=jax.numpy.zeros(4))
    _validate.ndim(2, m=jax.numpy.eye(3))
    with self.assertRaisesRegex(ValueError, 'Expected x to have ndim=1, got 0'):
      _validate.ndim(1, x=3.0)
    with self.assertRaisesRegex(ValueError, 'Expected y to have ndim=1, got 2'):
      _validate.ndim(1, x=[1, 2], y=[[1, 2]])

  def test_divisible(self):
    _validate.divisible(x=0, y=4)
    _validate.divisible(x=8, y=4)
    with self.assertRaisesRegex(ValueError, 'x=5 must be divisible by y=4'):
      _validate.divisible(x=5, y=4)
    with self.assertRaisesRegex(ValueError, 'Expected y=0 > 0'):
      _validate.divisible(x=4, y=0)
    with self.assertRaisesRegex(ValueError, 'Expected 2 keyword arguments'):
      _validate.divisible(x=4)

  def test_non_empty(self):
    _validate.non_empty(
        x=[1], y=(1, 2), z=jax.numpy.zeros(3), s=jax.numpy.array(1)
    )
    with self.assertRaisesRegex(ValueError, 'Expected x to be non-empty'):
      _validate.non_empty(x=[])
    with self.assertRaisesRegex(ValueError, 'Expected y to be non-empty'):
      _validate.non_empty(x=[1], y=jax.numpy.zeros((0, 2)))
    with self.assertRaisesRegex(ValueError, 'Expected y to be non-empty'):
      _validate.non_empty(x=[1], y=jax.numpy.zeros((2, 0)))

  def test_same_shape(self):
    _validate.same_shape(
        x=jax.numpy.zeros((2, 3)), y=jax.numpy.ones((2, 3)), z=[[1, 2, 3]] * 2
    )
    with self.assertRaisesRegex(
        ValueError,
        r'Expected all of \(x, y\) to have the same shape, got'
        r' x=\(2, 3\), y=\(2, 2\)',
    ):
      _validate.same_shape(x=jax.numpy.zeros((2, 3)), y=jax.numpy.zeros((2, 2)))

  @parameterized.parameters(
      (np.int64, 0),
      (np.int32, 2**30),
      (np.int8, -100),  # The id range overflows int8 when shifted.
      (np.uint8, 0),
      (np.int64, -(2**62)),
  )
  def test_unique_edge_pairs(self, dtype, offset):
    examples = np.array([0, 0, 1, 1, 2, 100], dtype=np.int64) + offset
    users = np.array([0, 1, 0, 1, 1, 27], dtype=np.int64) + offset
    examples, users = examples.astype(dtype), users.astype(dtype)
    _validate.unique_edge_pairs(examples, users)
    with self.assertRaisesRegex(ValueError, 'Duplicate'):
      _validate.unique_edge_pairs(
          np.append(examples, examples[3]), np.append(users, users[3])
      )

  @parameterized.parameters(
      ([0, 1], [0, 1], False),
      ([0, 0], [1, 1], True),
      ([0, 1], [1, 0], False),
      ([0, 2**40, 2**40], [-(2**40), 5, 5], True),  # Pair encoding overflows.
      ([0, 2**40, 2**40], [-(2**40), 5, 6], False),
      ([0.5, 0.5], [1.0, 1.0], True),  # Non-integer ids.
  )
  def test_unique_edge_pairs_edge_cases(self, examples, users, has_duplicate):
    examples, users = np.array(examples), np.array(users)
    if has_duplicate:
      with self.assertRaisesRegex(ValueError, 'Duplicate'):
        _validate.unique_edge_pairs(examples, users)
    else:
      _validate.unique_edge_pairs(examples, users)

  def test_jitted(self):
    _validate.jitted(False)
    with self.assertRaisesRegex(RuntimeError, 'within a jitted context'):
      _validate.jitted(True)
    jax.jit(lambda: _validate.jitted(True))()
    with self.assertRaisesRegex(RuntimeError, 'outside a jitted context'):
      jax.jit(lambda: _validate.jitted(False))()

  def test_explicit_mesh(self):
    explicit = jax.sharding.AbstractMesh(
        (1,), ('x',), axis_types=(jax.sharding.AxisType.Explicit,)
    )
    auto = jax.sharding.AbstractMesh(
        (1,), ('x',), axis_types=(jax.sharding.AxisType.Auto,)
    )
    _validate.explicit_mesh(status=True, device_mesh=explicit)
    _validate.explicit_mesh(status=False, device_mesh=auto)
    with self.assertRaisesRegex(ValueError, 'AxisType.Explicit'):
      _validate.explicit_mesh(status=True, device_mesh=auto)
    with self.assertRaisesRegex(ValueError, 'AxisType.Auto'):
      _validate.explicit_mesh(status=False, device_mesh=explicit)

  def test_is_none(self):
    _validate.is_none(x=None, y=None)
    with self.assertRaisesRegex(ValueError, r'^Expected x=5 to be None\.$'):
      _validate.is_none(x=5)
    with self.assertRaisesRegex(
        ValueError, r'^Expected x=5 to be None\. Extra context\.$'
    ):
      _validate.is_none('Extra context.', x=5)

  def test_not_none(self):
    _validate.not_none(x=0, y=False)
    with self.assertRaisesRegex(ValueError, r'^Expected x to not be None\.$'):
      _validate.not_none(x=None)
    with self.assertRaisesRegex(
        ValueError, r'^Expected x to not be None\. Extra context\.$'
    ):
      _validate.not_none('Extra context.', x=None)

  def test_is_int(self):
    _validate.is_int(x=3, y=3.0)
    with self.assertRaisesRegex(
        ValueError, r'^Expected x=2\.5 to be an integer\.$'
    ):
      _validate.is_int(x=2.5)
    with self.assertRaisesRegex(
        ValueError, r'^Expected x=2\.5 to be an integer\. Extra context\.$'
    ):
      _validate.is_int(context='Extra context.', x=2.5)

  def test_non_negative_and_positive_nan_and_inf(self):
    _validate.non_negative(x=float('inf'))
    _validate.positive(x=float('inf'))
    for bad in (float('nan'), [0.0, float('nan')]):
      with self.assertRaisesRegex(ValueError, 'Expected x='):
        _validate.non_negative(x=bad)
    for bad in (float('nan'), [1.0, float('nan')]):
      with self.assertRaisesRegex(ValueError, 'Expected x='):
        _validate.positive(x=bad)


if __name__ == '__main__':
  absltest.main()
