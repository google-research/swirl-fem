# Copyright 2026 The swirl_fem Authors.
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

import dataclasses
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
import jax.numpy as jnp
import numpy as np
from swirl_fem.communication import semi_traced_scalar
from swirl_fem.communication import set_test_device_count
from swirl_fem.communication import vma

SemiTracedScalar = semi_traced_scalar.SemiTracedScalar

_NUM_DEVICES = 4


def setUpModule() -> None:
  set_test_device_count.set_host_platform_device_count(_NUM_DEVICES)


def _mesh_1d(
    axis_type: sharding.AxisType = sharding.AxisType.Auto,
    axis_name: Any = 'i',
) -> sharding.Mesh:
  devices = np.array(jax.devices()[:_NUM_DEVICES], dtype=object)
  return sharding.Mesh(devices, (axis_name,), axis_types=(axis_type,))


def _mesh_2d(
    axis_type: sharding.AxisType = sharding.AxisType.Auto,
) -> sharding.Mesh:
  devices = np.array(jax.devices()[:_NUM_DEVICES], dtype=object).reshape(2, 2)
  return sharding.Mesh(devices, ('b', 'i'), axis_types=(axis_type, axis_type))


class SemiTracedScalarTest(parameterized.TestCase):

  def test_immutability_and_static_operators(self) -> None:
    a = SemiTracedScalar(local=6, global_=np.array([6, 6, 6, 6]))
    b = SemiTracedScalar(local=3, global_=np.array([3, 3, 3, 3]))

    with self.assertRaises(dataclasses.FrozenInstanceError):
      setattr(a, 'local', 10)
    self.assertEqual(hash(a), object.__hash__(a))
    self.assertEqual({a: 'ok'}[a], 'ok')
    with self.assertRaises(TypeError):
      bool(a == b)
    with self.assertRaises(TypeError):
      _ = {a: 'ok'}[hash(a)]
    self.assertNotIn(None, [a])
    self.assertIs(a.__eq__('other'), NotImplemented)
    self.assertIs(a.__ne__('other'), NotImplemented)
    self.assertNotEqual(a, 'other')

    # Static binary arithmetic, reverse, bitwise, and comparison ops.
    cases = [
        (a + b, 9),
        (a + 2, 8),
        (2 + a, 8),
        (a - b, 3),
        (a - 2, 4),
        (10 - a, 4),
        (a * b, 18),
        (a * 2, 12),
        (2 * a, 12),
        (a / b, 2.0),
        (a / 4, 1.5),
        (12 / a, 2.0),
        (a // b, 2),
        (a // 4, 1),
        (13 // a, 2),
        (a % 4, 2),
        (14 % a, 2),
        (b**2, 9),
        (2**b, 8),
        (b << 2, 12),
        (1 << b, 8),
        (a >> 1, 3),
        (24 >> b, 3),
        (a & b, 2),
        (a & 5, 4),
        (5 & a, 4),
        (a ^ b, 5),
        (a ^ 5, 3),
        (5 ^ a, 3),
        (a | b, 7),
        (a | 1, 7),
        (1 | a, 7),
        (a < b, False),
        (a <= 6, True),
        (a <= b, False),
        (a == 6, True),
        (a != 6, False),
        (a > b, True),
        (a >= 6, True),
    ]
    for result, expected in cases:
      self.assertIsInstance(result, SemiTracedScalar)
      np.testing.assert_allclose(result.local, expected)
      np.testing.assert_allclose(result.global_, np.full((4,), expected))

    # Static SemiTracedScalar.where (no varying manual axes).
    cond = SemiTracedScalar(
        local=True, global_=np.array([True, False, True, False])
    )
    picked = SemiTracedScalar.where(cond, a, b)
    self.assertEqual(int(picked.local), 6)
    np.testing.assert_array_equal(picked.global_, [6, 3, 6, 3])

    # Unvarying jax.Array operands with mixed dtypes promote cleanly under
    # strict dtype promotion.
    with jax.numpy_dtype_promotion('strict'):
      ja = SemiTracedScalar(local=jnp.int32(1), global_=np.array([1, 1]))
      jb = SemiTracedScalar(
          local=jnp.float32(2.5), global_=np.array([2.5, 2.5])
      )
      jbool = SemiTracedScalar(
          local=jnp.bool_(True), global_=np.array([True, False])
      )
      np.testing.assert_allclose(float((ja + jb).local), 3.5)
      self.assertEqual(int((jbool + 2).local), 3)
      jw = SemiTracedScalar.where(jbool, ja, jb)
      np.testing.assert_allclose(float(jw.local), 1.0)
      # Concrete jax.Array rhs with different dtype from lhs.global_, and
      # pure NumPy mixed-dtype SemiTracedScalar.where under strict promotion.
      mixed_rhs = ja + jnp.float32(2.5)
      np.testing.assert_allclose(float(mixed_rhs.local), 3.5)
      np.testing.assert_allclose(mixed_rhs.global_, [3.5, 3.5])
      na = SemiTracedScalar(local=np.int32(1), global_=np.array([1, 1]))
      nb = SemiTracedScalar(local=np.float32(2.5), global_=np.array([2.5, 2.5]))
      ncond = SemiTracedScalar(local=True, global_=np.array([True, False]))
      nw = SemiTracedScalar.where(ncond, na, nb)
      np.testing.assert_allclose(float(nw.local), 1.0)
      np.testing.assert_allclose(nw.global_, [1.0, 2.5])

  def test_unary_operators_and_error_guards(self) -> None:
    s_int = SemiTracedScalar(local=5, global_=np.array([5, -2]))
    self.assertEqual((-s_int).local, -5)
    self.assertIsInstance((-s_int).local, int)
    np.testing.assert_array_equal((-s_int).global_, [-5, 2])
    self.assertEqual((+s_int).local, 5)
    np.testing.assert_array_equal((+s_int).global_, [5, -2])
    self.assertEqual(abs(-s_int).local, 5)
    np.testing.assert_array_equal(abs(s_int).global_, [5, 2])
    self.assertEqual((~s_int).local, ~5)
    self.assertIsInstance((~s_int).local, int)
    np.testing.assert_array_equal((~s_int).global_, np.invert([5, -2]))

    s_float = SemiTracedScalar(local=-2.5, global_=np.array([-2.5, 1.5]))
    self.assertEqual((-s_float).local, 2.5)
    self.assertEqual((+s_float).local, -2.5)
    self.assertEqual(abs(s_float).local, 2.5)
    with self.assertRaisesRegex(TypeError, 'bool or integer'):
      _ = ~s_float

    s_complex = SemiTracedScalar(
        local=3.0 - 4.0j, global_=np.array([3.0 - 4.0j])
    )
    self.assertEqual(abs(s_complex).local, 5.0)
    with self.assertRaisesRegex(TypeError, 'bool or integer'):
      _ = ~s_complex

    s_bool = SemiTracedScalar(local=True, global_=np.array([True, False]))
    self.assertIs((~s_bool).local, False)
    np.testing.assert_array_equal((~s_bool).global_, [False, True])
    self.assertIs(abs(s_bool).local, True)
    with self.assertRaisesRegex(TypeError, 'boolean'):
      _ = -s_bool
    with self.assertRaisesRegex(TypeError, 'boolean'):
      _ = +s_bool

  @parameterized.named_parameters(
      ('auto', sharding.AxisType.Auto),
      ('explicit', sharding.AxisType.Explicit),
  )
  def test_constructors_and_all_traced_operators_in_shard_map(
      self, axis_type: sharding.AxisType
  ) -> None:
    mesh = _mesh_1d(axis_type=axis_type)
    spec = sharding.PartitionSpec('i')

    def body() -> dict[str, jax.Array]:
      idx, size = SemiTracedScalar.index_and_size('i')
      idx_only = SemiTracedScalar.axis_index('i')
      size_only = SemiTracedScalar.axis_size('i')
      np.testing.assert_array_equal(idx.global_, idx_only.global_)
      np.testing.assert_array_equal(size.global_, size_only.global_)
      np.testing.assert_array_equal(idx.global_, np.arange(_NUM_DEVICES))
      np.testing.assert_array_equal(
          size.global_, np.full((_NUM_DEVICES,), _NUM_DEVICES)
      )

      c_int = SemiTracedScalar.constant(2, 'i')
      c_flt = SemiTracedScalar.constant(1.5, 'i')
      c_bool = SemiTracedScalar.constant(True, 'i')
      self.assertEqual(c_int.local, 2)
      self.assertEqual(c_flt.local, 1.5)
      self.assertIs(c_bool.local, True)

      pos = idx + 1  # [1, 2, 3, 4], strictly positive for div/mod/pow.
      results = {
          'add': pos + c_int,
          'radd': 3 + pos,
          'sub': size - pos,
          'rsub': 10 - pos,
          'mul': pos * c_int,
          'rmul': 3 * pos,
          'truediv': pos / 2.0,
          'rtruediv': 12.0 / pos,
          'floordiv': (pos * 3) // 2,
          'rfloordiv': 12 // pos,
          'mod': (pos + 2) % 3,
          'rmod': 11 % pos,
          'pow': pos**2,
          'rpow': 2**idx,
          'lshift': idx << 1,
          'rlshift': 1 << idx,
          'rshift': (pos * 4) >> 1,
          'rrshift': 16 >> idx,
          'and': pos & 3,
          'rand': 3 & pos,
          'xor': pos ^ 5,
          'rxor': 5 ^ pos,
          'or': idx | 4,
          'ror': 4 | idx,
          'lt': idx < 2,
          'le': idx <= 2,
          'eq': idx == 1,
          'ne': idx != 1,
          'gt': idx > 1,
          'ge': idx >= 2,
          'neg': -pos,
          'pos': +pos,
          'abs': abs(-pos),
          'invert_int': ~idx,
          'invert_bool': ~(idx < 2),
          'where_mixed': SemiTracedScalar.where(idx < 2, c_int, pos * 10),
      }
      out: dict[str, jax.Array] = {}
      for key, sts in results.items():
        arr = jnp.asarray(sts.local)
        self.assertEqual(vma.varying_axes(arr), frozenset({'i'}))
        out[key] = arr[None]
        # Verify global_ shape matches axis size.
        self.assertEqual(sts.global_.shape, (_NUM_DEVICES,))
      return out

    with (
        jax.enable_x64(True),
        set_test_device_count.disable_auto_pcast(),
        jax.numpy_dtype_promotion('strict'),
    ):
      traced_out = jax.shard_map(
          body, mesh=mesh, in_specs=(), out_specs=spec, check_vma=True
      )()

    idx_np = np.arange(_NUM_DEVICES)
    pos_np = idx_np + 1
    expected = {
        'add': pos_np + 2,
        'radd': 3 + pos_np,
        'sub': _NUM_DEVICES - pos_np,
        'rsub': 10 - pos_np,
        'mul': pos_np * 2,
        'rmul': 3 * pos_np,
        'truediv': pos_np / 2.0,
        'rtruediv': 12.0 / pos_np,
        'floordiv': (pos_np * 3) // 2,
        'rfloordiv': 12 // pos_np,
        'mod': (pos_np + 2) % 3,
        'rmod': 11 % pos_np,
        'pow': pos_np**2,
        'rpow': 2**idx_np,
        'lshift': idx_np << 1,
        'rlshift': 1 << idx_np,
        'rshift': (pos_np * 4) >> 1,
        'rrshift': 16 >> idx_np,
        'and': pos_np & 3,
        'rand': 3 & pos_np,
        'xor': pos_np ^ 5,
        'rxor': 5 ^ pos_np,
        'or': idx_np | 4,
        'ror': 4 | idx_np,
        'lt': idx_np < 2,
        'le': idx_np <= 2,
        'eq': idx_np == 1,
        'ne': idx_np != 1,
        'gt': idx_np > 1,
        'ge': idx_np >= 2,
        'neg': -pos_np,
        'pos': +pos_np,
        'abs': np.abs(-pos_np),
        'invert_int': ~idx_np,
        'invert_bool': ~(idx_np < 2),
        'where_mixed': np.where(idx_np < 2, 2, pos_np * 10),
    }
    for key, exp in expected.items():
      np.testing.assert_allclose(
          np.asarray(traced_out[key]), exp, err_msg=f'Mismatch for op {key}'
      )

  def test_strict_dtype_promotion_all_branches(self) -> None:
    mesh = _mesh_1d()
    spec = sharding.PartitionSpec('i')

    def body() -> dict[str, jax.Array]:
      idx = SemiTracedScalar.axis_index('i')
      flag = idx == 0
      flt = idx + 0.5
      cplx = idx + 1.5j

      # Exercise every branch in _promote_arr_with_py_scalar & _common_scalar.
      pairs = {
          'bool_plus_int': flag + 2,
          'int_plus_bool': 2 + flag,
          'bool_plus_float': flag + 1.5,
          'bool_plus_complex': flag + 2.0j,
          'int_plus_float': idx + 0.5,
          'float_plus_int': flt + 1,
          'float_plus_float': flt + 0.25,
          'float_plus_complex': flt + 1.0j,
          'complex_plus_complex': cplx + (2.0 - 0.5j),
          'complex_plus_float': cplx + 0.5,
          'arr_int_plus_arr_float': idx + flt,
          'arr_bool_plus_arr_int': flag + idx,
          'where_int_float': SemiTracedScalar.where(flag, idx, flt),
          'where_float_complex': SemiTracedScalar.where(flag, flt, cplx),
      }
      out: dict[str, jax.Array] = {}
      for key, sts in pairs.items():
        out[key] = jnp.asarray(sts.local)[None]
      return out

    with (
        jax.enable_x64(True),
        set_test_device_count.disable_auto_pcast(),
        jax.numpy_dtype_promotion('strict'),
    ):
      got = jax.shard_map(
          body, mesh=mesh, in_specs=(), out_specs=spec, check_vma=True
      )()

    idx_np = np.arange(_NUM_DEVICES)
    flag_np = idx_np == 0
    flt_np = idx_np + 0.5
    cplx_np = idx_np + 1.5j
    np.testing.assert_array_equal(np.asarray(got['bool_plus_int']), flag_np + 2)
    np.testing.assert_array_equal(np.asarray(got['int_plus_bool']), 2 + flag_np)
    np.testing.assert_allclose(
        np.asarray(got['bool_plus_float']), flag_np + 1.5
    )
    np.testing.assert_allclose(
        np.asarray(got['bool_plus_complex']), flag_np + 2.0j
    )
    np.testing.assert_allclose(np.asarray(got['int_plus_float']), flt_np)
    np.testing.assert_allclose(np.asarray(got['float_plus_int']), flt_np + 1)
    np.testing.assert_allclose(
        np.asarray(got['float_plus_float']), flt_np + 0.25
    )
    np.testing.assert_allclose(
        np.asarray(got['float_plus_complex']), flt_np + 1.0j
    )
    np.testing.assert_allclose(
        np.asarray(got['complex_plus_complex']), cplx_np + (2.0 - 0.5j)
    )
    np.testing.assert_allclose(
        np.asarray(got['complex_plus_float']), cplx_np + 0.5
    )
    np.testing.assert_allclose(
        np.asarray(got['arr_int_plus_arr_float']), idx_np + flt_np
    )
    np.testing.assert_array_equal(
        np.asarray(got['arr_bool_plus_arr_int']), flag_np + idx_np
    )
    np.testing.assert_allclose(
        np.asarray(got['where_int_float']), np.where(flag_np, idx_np, flt_np)
    )
    np.testing.assert_allclose(
        np.asarray(got['where_float_complex']),
        np.where(flag_np, flt_np, cplx_np),
    )

  def test_2d_mesh_multi_axis_vma_and_custom_axis_name(self) -> None:
    mesh_custom = _mesh_1d(axis_name='custom')
    with set_test_device_count.disable_auto_pcast():
      out_custom = jax.shard_map(
          lambda: jnp.asarray(
              (SemiTracedScalar.axis_index('custom') + 10).local
          )[None],
          mesh=mesh_custom,
          in_specs=(),
          out_specs=sharding.PartitionSpec('custom'),
          check_vma=True,
      )()
    np.testing.assert_array_equal(np.asarray(out_custom), [10, 11, 12, 13])

    mesh_2d = _mesh_2d()

    def body_2d() -> jax.Array:
      ib = SemiTracedScalar.axis_index('b')
      ii = SemiTracedScalar.axis_index('i')
      combined = ib * 10 + ii
      loc = jnp.asarray(combined.local)
      self.assertEqual(vma.varying_axes(loc), frozenset({'b', 'i'}))
      return loc[None, None]

    with set_test_device_count.disable_auto_pcast():
      out_2d = jax.shard_map(
          body_2d,
          mesh=mesh_2d,
          in_specs=(),
          out_specs=sharding.PartitionSpec('b', 'i'),
          check_vma=True,
      )()
    np.testing.assert_array_equal(np.asarray(out_2d), [[0, 1], [10, 11]])


if __name__ == '__main__':
  jax.config.update('jax_enable_x64', True)
  absltest.main()
