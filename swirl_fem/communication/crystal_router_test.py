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

"""Unit tests for distributed sparse all-to-all crystal routing."""

from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
import jax.numpy as jnp
import numpy as np
from swirl_fem.communication import crystal_router as cr_mod
from swirl_fem.communication import set_test_device_count
from swirl_fem.communication.crystal_router import crystal_router_setup
from swirl_fem.communication.crystal_router import CrystalData
from swirl_fem.communication.jit_distributed import make_mesh
from swirl_fem.communication.semi_traced_scalar import SemiTracedScalar

_NUM_DEVICES = 12


def setUpModule() -> None:
  set_test_device_count.set_host_platform_device_count(_NUM_DEVICES)


def _lexsorted(*arrays: np.ndarray) -> np.ndarray:
  stacked = np.array(arrays)
  return stacked[:, np.lexsort(arrays)]


class CrystalRouterTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('auto', sharding.AxisType.Auto),
      ('explicit', sharding.AxisType.Explicit),
  )
  def test_crystal_router(self, axis_type: sharding.AxisType) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    n = _NUM_DEVICES
    m = 7  # Static size of local buffer.

    mesh = make_mesh((n,), ('i',), axis_types=(axis_type,))
    expected_sharding = sharding.NamedSharding(
        mesh, sharding.PartitionSpec('i')
    )
    crystal = crystal_router_setup(mesh, 'i')

    rng = np.random.default_rng(seed=2)
    num = rng.integers(low=m // 2, high=m + 1, size=(n,), dtype=np.int32)
    target = rng.integers(low=0, high=n, size=(n, m), dtype=np.int32)
    data = rng.integers(0, 100, size=(n, m), dtype=np.int32)

    mask = np.arange(m) < num[:, None]
    in_src = np.where(mask, np.arange(n)[:, None], -1)
    target = np.where(mask, target, -1)
    data = np.where(mask, data, -1)

    n_out, out, source = crystal(num, data, target)
    self.assertTrue(
        n_out.sharding.is_equivalent_to(expected_sharding, n_out.ndim)
    )
    self.assertTrue(out.sharding.is_equivalent_to(expected_sharding, out.ndim))
    self.assertTrue(
        source.sharding.is_equivalent_to(expected_sharding, source.ndim)
    )

    n_out_np = np.asarray(n_out)
    out_np = np.asarray(out)
    source_np = np.asarray(source)

    flat_target = target.ravel()[mask.ravel()]
    flat_source = in_src.ravel()[mask.ravel()]
    flat_data = data.ravel()[mask.ravel()]
    for i in range(n):
      mask_i = flat_target == i
      expected = _lexsorted(flat_data[mask_i], flat_source[mask_i])
      actual = _lexsorted(out_np[i, : n_out_np[i]], source_np[i, : n_out_np[i]])
      np.testing.assert_array_equal(expected, actual)

    # Output without source matches up to intra-partition reordering.
    n_out2, out2 = crystal(num, data, target, return_source=False)
    n_out2_np = np.asarray(n_out2)
    out2_np = np.asarray(out2)
    for i in range(n):
      np.testing.assert_array_equal(
          np.sort(out_np[i, : n_out_np[i]]),
          np.sort(out2_np[i, : n_out2_np[i]]),
      )

    # Second invocation restores the original data up to ordering.
    n_back, back, src_back = crystal(n_out, out, source)
    n_back_np = np.asarray(n_back)
    back_np = np.asarray(back)
    src_back_np = np.asarray(src_back)
    for i in range(n):
      expected = _lexsorted(data[i, : num[i]], target[i, : num[i]])
      actual = _lexsorted(
          back_np[i, : n_back_np[i]], src_back_np[i, : n_back_np[i]]
      )
      np.testing.assert_array_equal(expected, actual)

  def test_crystal_router_pytree_and_overflow(self) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    n = 4
    m = 3
    mesh = make_mesh((n,), ('i',))
    crystal = crystal_router_setup(mesh, 'i')

    # Send every entry on every device to device 0 to force buffer resizing.
    num = np.full((n,), m, dtype=np.int32)
    target = np.zeros((n, m), dtype=np.int32)
    payload = {
        'ids': np.arange(n * m, dtype=np.int32).reshape(n, m),
        'vecs': np.arange(n * m * 2, dtype=np.float32).reshape(n, m, 2),
    }

    n_out, out, source = crystal(num, payload, target)
    np.testing.assert_array_equal(np.asarray(n_out), [n * m, 0, 0, 0])
    received_ids = np.asarray(out['ids'])[0, : int(n_out[0])]
    order = np.argsort(received_ids)
    np.testing.assert_array_equal(received_ids[order], np.arange(n * m))
    np.testing.assert_allclose(
        np.asarray(out['vecs'])[0, : int(n_out[0])][order],
        payload['vecs'].reshape(n * m, 2),
    )
    np.testing.assert_array_equal(
        np.asarray(source)[0, : int(n_out[0])][order],
        np.repeat(np.arange(n, dtype=np.int32), m),
    )
    # Inactive trailing buffer slots are strictly zero-padded (never NaN).
    vecs_np = np.asarray(out['vecs'])
    self.assertTrue(bool(np.all(np.isfinite(vecs_np))))
    np.testing.assert_array_equal(vecs_np[1:], 0.0)

    # Zero-capacity static buffers return empty sharded outputs cleanly.
    empty_n = np.zeros((n,), dtype=np.int32)
    empty_target = np.empty((n, 0), dtype=np.int32)
    empty_data = np.empty((n, 0, 2), dtype=np.float32)
    n0, out0, src0 = crystal(empty_n, empty_data, empty_target)
    expected_sharding = sharding.NamedSharding(
        mesh, sharding.PartitionSpec('i')
    )
    self.assertEqual(out0.shape, (n, 0, 2))
    self.assertEqual(src0.shape, (n, 0))
    self.assertTrue(out0.sharding.is_equivalent_to(expected_sharding, 3))
    np.testing.assert_array_equal(np.asarray(n0), 0)

  @parameterized.named_parameters(
      ('auto', sharding.AxisType.Auto),
      ('explicit', sharding.AxisType.Explicit),
  )
  def test_single_device_odd_counts_2d_mesh_and_no_auto_pcast(
      self, axis_type: sharding.AxisType
  ) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    with set_test_device_count.disable_auto_pcast():
      # 1-device routing preserves active entries, handles n=0, and clamps n.
      mesh_1 = make_mesh((1,), ('i',), axis_types=(axis_type,))
      crystal_1 = crystal_router_setup(mesh_1, 'i')
      data_1 = np.array([[[10.0, 1.0], [20.0, 2.0], [30.0, 3.0], [99.0, 9.0]]])
      target_1 = np.zeros((1, 4), dtype=np.int32)
      n_out, d_out, s_out = crystal_1(
          np.array([3], dtype=np.int32), data_1, target_1
      )
      np.testing.assert_array_equal(np.asarray(n_out), [3])
      np.testing.assert_allclose(np.asarray(d_out), data_1[:, :3])
      np.testing.assert_array_equal(np.asarray(s_out), [[0, 0, 0]])

      n_zero, d_zero, s_zero = crystal_1(
          np.array([0], dtype=np.int32), data_1, target_1
      )
      np.testing.assert_array_equal(np.asarray(n_zero), [0])
      self.assertEqual(d_zero.shape, (1, 0, 2))
      self.assertEqual(s_zero.shape, (1, 0))

      # Out-of-range n is clamped to [0, static_len] on both p=1 and p=2.
      short = np.array([[[5, 6, 7]]], dtype=np.int32).reshape(1, 3)
      n_clamp, d_clamp = crystal_1(
          np.array([9], dtype=np.int32),
          short,
          np.zeros((1, 3), dtype=np.int32),
          return_source=False,
      )
      np.testing.assert_array_equal(np.asarray(n_clamp), [3])
      np.testing.assert_array_equal(np.asarray(d_clamp), short)

      mesh_2 = make_mesh((2,), ('i',), axis_types=(axis_type,))
      crystal_2 = crystal_router_setup(mesh_2, 'i')
      n_c2, d_c2 = crystal_2(
          np.array([9, -2], dtype=np.int32),
          np.array([[11, 12, 13], [21, 22, 23]], dtype=np.int32),
          np.array([[1, 1, 1], [0, 0, 0]], dtype=np.int32),
          return_source=False,
      )
      np.testing.assert_array_equal(np.asarray(n_c2), [0, 3])
      np.testing.assert_array_equal(np.sort(np.asarray(d_c2)[1]), [11, 12, 13])

      # Odd partition counts (3, 5, 7) route accurately under auto_pcast(False).
      rng = np.random.default_rng(seed=17)
      for p in (3, 5, 7):
        mesh_p = make_mesh((p,), ('i',), axis_types=(axis_type,))
        crystal_p = crystal_router_setup(mesh_p, 'i')
        num = rng.integers(0, 6, size=(p,), dtype=np.int32)
        target = rng.integers(0, p, size=(p, 5), dtype=np.int32)
        vals = rng.integers(0, 50, size=(p, 5), dtype=np.int32)
        n_p, out_p, src_p = crystal_p(num, vals, target)
        n_b, back_p, _ = crystal_p(n_p, out_p, src_p)
        np.testing.assert_array_equal(np.asarray(n_b), num)
        for rank in range(p):
          k = int(num[rank])
          np.testing.assert_array_equal(
              np.sort(np.asarray(back_p)[rank, :k]), np.sort(vals[rank, :k])
          )

      # 2D mesh with 4D payload routes along domain axis cleanly.
      mesh_2d = make_mesh((3, 2), ('i', 'j'), axis_types=(axis_type, axis_type))
      crystal_2d = crystal_router_setup(mesh_2d, 'i')
      payload_4d = np.arange(3 * 4 * 2 * 2, dtype=np.float32).reshape(
          3, 4, 2, 2
      )
      target_2d = np.array(
          [[1, 2, 0, 1], [2, 0, 1, 2], [0, 1, 2, 0]], dtype=np.int32
      )
      n_2d, out_2d, src_2d = crystal_2d(
          np.array([4, 3, 2], dtype=np.int32), payload_4d, target_2d
      )
      self.assertEqual(out_2d.shape[2:], (2, 2))
      np.testing.assert_array_equal(np.asarray(n_2d), [3, 4, 2])
      self.assertEqual(src_2d.shape, (3, 4))

      # Empty `CrystalData.select` and `SemiTracedScalar` bool/complex promotion
      # preserve local-vs-global parity under `auto_pcast(False)`.
      empty_sel = CrystalData(data=[], n=jnp.int32(0)).select(
          jnp.array([True, False, True]), size=2
      )
      self.assertEqual(empty_sel.data, [])
      self.assertEqual(int(empty_sel.n), 2)

      def _sts_ops() -> tuple[jax.Array, jax.Array]:
        idx = SemiTracedScalar.axis_index('i')
        bi = (idx == 0) + 2
        ic = idx + 1.5j
        np.testing.assert_array_equal(bi.global_, [3, 2, 2])
        np.testing.assert_allclose(ic.global_, [1.5j, 1.0 + 1.5j, 2.0 + 1.5j])
        return jnp.asarray(bi.local)[None], jnp.asarray(ic.local)[None]

      loc_bi, loc_ic = jax.shard_map(
          _sts_ops,
          mesh=make_mesh((3,), ('i',), axis_types=(axis_type,)),
          in_specs=(),
          out_specs=(
              sharding.PartitionSpec('i'),
              sharding.PartitionSpec('i'),
          ),
          check_vma=True,
      )()
      np.testing.assert_array_equal(np.asarray(loc_bi), [3, 2, 2])
      np.testing.assert_allclose(
          np.asarray(loc_ic), [1.5j, 1.0 + 1.5j, 2.0 + 1.5j]
      )

  @parameterized.named_parameters(
      ('auto', sharding.AxisType.Auto),
      ('explicit', sharding.AxisType.Explicit),
  )
  def test_autodiff_under_no_auto_pcast_and_unary_sts(
      self, axis_type: sharding.AxisType
  ) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    mesh = make_mesh((4,), ('i',), axis_types=(axis_type,))
    crystal = crystal_router_setup(mesh, 'i')

    counts = np.array([3, 2, 1, 2], dtype=np.int32)
    targets = np.array(
        [[1, 2, 3, -1], [0, 3, -1, -1], [0, -1, -1, -1], [1, 2, -1, -1]],
        dtype=np.int32,
    )
    part_sh = sharding.NamedSharding(mesh, sharding.PartitionSpec('i'))
    x_in = jax.device_put(
        np.arange(16, dtype=np.float32).reshape(4, 4) + 1.0, part_sh
    )
    dx_in = jax.device_put(np.ones((4, 4), dtype=np.float32), part_sh)

    def _routed_energy(vals: jax.Array) -> jax.Array:
      _, routed = crystal(counts, vals, targets, return_source=False)
      return jnp.sum(routed * routed)

    with set_test_device_count.disable_auto_pcast(), jax.set_mesh(mesh):
      _, jvp_val = jax.jvp(_routed_energy, (x_in,), (dx_in,))
      grad_x = jax.grad(_routed_energy)(x_in)
    active = np.arange(4)[None, :] < counts[:, None]
    expected_grad = np.where(active, 2.0 * np.asarray(x_in), 0.0)
    np.testing.assert_allclose(np.asarray(grad_x), expected_grad, rtol=1e-5)
    np.testing.assert_allclose(
        float(jvp_val), float(np.sum(expected_grad)), rtol=1e-5
    )

    # Unary operators (-, +, abs, ~) preserve Python scalar types, work on
    # direct Python-scalar `global_`, and reject boolean `-`/`+`.
    py_int = SemiTracedScalar(3, np.asarray(3))
    self.assertIs((-py_int).local, -3)
    self.assertIs((+py_int).local, 3)
    self.assertIs(abs(-py_int).local, 3)
    self.assertIs((~py_int).local, ~3)
    raw_int: Any = 3
    direct_int = SemiTracedScalar(3, raw_int)
    self.assertEqual((-direct_int).local, -3)
    np.testing.assert_array_equal((-direct_int).global_, -3)
    raw_bool: Any = True
    direct_bool = SemiTracedScalar(True, raw_bool)
    self.assertIs((~direct_bool).local, False)
    np.testing.assert_array_equal((~direct_bool).global_, False)
    self.assertIs(abs(direct_bool).local, True)
    with self.assertRaises(TypeError):
      _ = -direct_bool
    with self.assertRaises(TypeError):
      _ = +direct_bool

    def _unary_sts() -> tuple[jax.Array, jax.Array, jax.Array]:
      idx = SemiTracedScalar.axis_index('i')
      neg_s = -idx
      abs_s = abs(neg_s)
      inv_b = ~(idx == 1)
      np.testing.assert_array_equal((+neg_s).global_, [0, -1, -2, -3])
      np.testing.assert_array_equal(abs_s.global_, [0, 1, 2, 3])
      np.testing.assert_array_equal(inv_b.global_, [True, False, True, True])
      return (
          jnp.asarray(neg_s.local)[None],
          jnp.asarray(abs_s.local)[None],
          jnp.asarray(inv_b.local)[None],
      )

    p = sharding.PartitionSpec('i')
    loc_neg, loc_abs, loc_inv = jax.shard_map(
        _unary_sts, mesh=mesh, in_specs=(), out_specs=(p, p, p), check_vma=True
    )()
    np.testing.assert_array_equal(np.asarray(loc_neg), [0, -1, -2, -3])
    np.testing.assert_array_equal(np.asarray(loc_abs), [0, 1, 2, 3])
    np.testing.assert_array_equal(
        np.asarray(loc_inv), [True, False, True, True]
    )

  def test_validation_error_guards(self) -> None:
    mesh = make_mesh((4,), ('i',))
    with self.assertRaisesRegex(ValueError, 'not found in mesh'):
      crystal_router_setup(mesh, 'missing')

    crystal = crystal_router_setup(mesh, 'i')
    good_n = np.array([2, 1, 0, 2], dtype=np.int32)
    good_tgt = np.array(
        [[1, 3, -99], [0, 99, -1], [99, -5, 12], [2, 0, 50]], dtype=np.int32
    )
    good_data = np.arange(12, dtype=np.int32).reshape(4, 3)

    # Inactive out-of-range targets beyond n[p] are ignored cleanly.
    n_out, _, _ = crystal(good_n, good_data, good_tgt)
    np.testing.assert_array_equal(np.asarray(n_out), [2, 1, 1, 1])

    # Invalid n shape/dtype.
    with self.assertRaisesRegex(ValueError, 'n must be an integer 1D'):
      crystal(np.ones((4,), dtype=np.float32), good_data, good_tgt)
    with self.assertRaisesRegex(ValueError, 'n must be an integer 1D'):
      crystal(np.ones((4, 1), dtype=np.int32), good_data, good_tgt)

    # Invalid target rank/dtype/out-of-range active destination.
    with self.assertRaisesRegex(ValueError, 'target must be an integer 2D'):
      crystal(good_n, good_data, np.zeros((4, 3), dtype=np.float32))
    with self.assertRaisesRegex(ValueError, 'target must be an integer 2D'):
      crystal(good_n, good_data, np.zeros((4, 3, 1), dtype=np.int32))
    bad_tgt_hi = good_tgt.copy()
    bad_tgt_hi[0, 1] = 4
    with self.assertRaisesRegex(ValueError, 'Active target partition indices'):
      crystal(good_n, good_data, bad_tgt_hi)
    bad_tgt_lo = good_tgt.copy()
    bad_tgt_lo[3, 0] = -1
    with self.assertRaisesRegex(ValueError, 'Active target partition indices'):
      crystal(good_n, good_data, bad_tgt_lo)

    # Mismatched data leaf shape / rank.
    with self.assertRaisesRegex(ValueError, 'leading shape'):
      crystal(good_n, np.zeros((4, 2), dtype=np.int32), good_tgt)
    with self.assertRaisesRegex(ValueError, 'leading shape'):
      crystal(good_n, np.zeros((4,), dtype=np.int32), good_tgt)

    # Internal size helper guards.
    with self.assertRaisesRegex(ValueError, 'non-negative'):
      cr_mod._pad_to_size([jnp.ones((2,))], -1)
    with self.assertRaisesRegex(ValueError, 'non-negative'):
      cr_mod._bit_ceil(-1)

    # `validate_targets=False` skips host target validation cleanly.
    with mock.patch.object(
        cr_mod, '_validate_active_targets', autospec=True
    ) as mock_validate:
      n_fast, out_fast = crystal(
          good_n,
          good_data,
          good_tgt,
          return_source=False,
          validate_targets=False,
      )
      mock_validate.assert_not_called()
    np.testing.assert_array_equal(np.asarray(n_fast), [2, 1, 1, 1])
    self.assertEqual(out_fast.shape, (4, 2))

    # Zero-capacity static buffer with sharded jax.Array `n` avoids host
    # materialization via `np.zeros_like` and preserves dtype.
    with jax.enable_x64(True):
      sh = sharding.NamedSharding(mesh, sharding.PartitionSpec('i'))
      sharded_zero_n = jax.device_put(np.zeros((4,), dtype=np.int64), sh)
      with mock.patch.object(
          np,
          'zeros_like',
          autospec=True,
          side_effect=AssertionError('must not call zeros_like'),
      ):
        n0, out0, src0 = crystal(
            sharded_zero_n,
            np.empty((4, 0), dtype=np.float32),
            np.empty((4, 0), dtype=np.int32),
        )
      self.assertEqual(n0.dtype, jnp.int64)
      np.testing.assert_array_equal(np.asarray(n0), 0)
      self.assertEqual(out0.shape, (4, 0))
      self.assertEqual(src0.shape, (4, 0))

    # Dtype promotion helpers for counts and narrow targets.
    self.assertEqual(cr_mod._safe_count_dtype(jnp.dtype(jnp.int16)), jnp.int32)
    self.assertEqual(
        cr_mod._safe_count_dtype(jnp.dtype(jnp.uint32)),
        jax.dtypes.canonicalize_dtype(jnp.int64),
    )
    self.assertEqual(
        cr_mod._safe_target_dtype(jnp.dtype(jnp.int8), 200), jnp.int32
    )
    self.assertEqual(
        cr_mod._safe_target_dtype(jnp.dtype(jnp.int8), 100), jnp.int8
    )

  def test_narrow_and_unsigned_count_and_target_dtypes(self) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    p = 4
    m = 40  # Total routed to rank 0 = 160 > int8 max (127).
    mesh = make_mesh((p,), ('i',))
    crystal = crystal_router_setup(mesh, 'i')

    for n_dtype in (np.int8, np.uint8, np.int16, np.uint32):
      counts = np.full((p,), m, dtype=n_dtype)
      targets = np.zeros((p, m), dtype=np.uint8)
      payload = np.arange(p * m, dtype=np.int32).reshape(p, m)
      n_out, out, src = crystal(counts, payload, targets)
      np.testing.assert_array_equal(np.asarray(n_out), [p * m, 0, 0, 0])
      np.testing.assert_array_equal(
          np.sort(np.asarray(out)[0, : p * m]), np.arange(p * m)
      )
      self.assertEqual(src.shape, (p, p * m))

    # Large uint32 counts (> int32 max) clamp to static_len rather than wrapping
    # negative when jax_enable_x64 is disabled.
    with jax.enable_x64(False):
      huge_u32 = jnp.full((p,), np.uint32(2**31 + 5), dtype=jnp.uint32)
      tgt_small = np.zeros((p, 2), dtype=np.int32)
      pay_small = np.arange(p * 2, dtype=np.int32).reshape(p, 2)
      n_clamped, out_clamped, _ = crystal(huge_u32, pay_small, tgt_small)
    np.testing.assert_array_equal(np.asarray(n_clamped), [p * 2, 0, 0, 0])
    np.testing.assert_array_equal(
        np.sort(np.asarray(out_clamped)[0]), np.arange(p * 2)
    )

  def test_multi_round_overflow_all_zero_counts_and_crystal_data_pytree(
      self,
  ) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    n = _NUM_DEVICES
    mesh = make_mesh((n,), ('i',))
    crystal = crystal_router_setup(mesh, 'i')

    # static_len=1 with all 12 items routed to rank 0 forces repeated doublings.
    counts = np.ones((n,), dtype=np.int32)
    targets = np.zeros((n, 1), dtype=np.int32)
    payload = np.arange(100, 100 + n, dtype=np.int32).reshape(n, 1)
    n_out, out, src = crystal(counts, payload, targets)
    expected_n = np.zeros((n,), dtype=np.int32)
    expected_n[0] = n
    np.testing.assert_array_equal(np.asarray(n_out), expected_n)
    np.testing.assert_array_equal(
        np.sort(np.asarray(out)[0]), np.arange(100, 100 + n)
    )
    np.testing.assert_array_equal(np.sort(np.asarray(src)[0]), np.arange(n))

    # Positive static_len with all-zero active counts slices cleanly to 0.
    n_zero, out_zero, src_zero = crystal(
        np.zeros((n,), dtype=np.int32),
        np.ones((n, 2), dtype=np.float32),
        np.zeros((n, 2), dtype=np.int32),
    )
    np.testing.assert_array_equal(np.asarray(n_zero), 0)
    self.assertEqual(out_zero.shape, (n, 0))
    self.assertEqual(src_zero.shape, (n, 0))

    # CrystalData.replace and JAX PyTree round-trip.
    cd = CrystalData(data=[jnp.arange(3)], n=jnp.int32(2))
    cd2 = cd.replace(n=jnp.int32(1))
    self.assertEqual(int(cd2.n), 1)
    leaves, treedef = jax.tree.flatten(cd2)
    restored = jax.tree.unflatten(treedef, leaves)
    self.assertEqual(int(restored.n), 1)
    np.testing.assert_array_equal(np.asarray(restored.data[0]), [0, 1, 2])

  @parameterized.named_parameters(
      ('auto_no_source', sharding.AxisType.Auto, False),
      ('explicit_with_source', sharding.AxisType.Explicit, True),
  )
  def test_multidim_float64_payload_ad_and_fd_oracle(
      self, axis_type: sharding.AxisType, return_source: bool
  ) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    mesh = make_mesh((5,), ('i',), axis_types=(axis_type,))
    crystal = crystal_router_setup(mesh, 'i')
    sh = sharding.NamedSharding(mesh, sharding.PartitionSpec('i'))

    # Includes a 0-active partition and odd partition count (5).
    counts = np.array([3, 0, 2, 1, 2], dtype=np.int32)
    targets = np.array(
        [
            [2, 4, 0],
            [0, 0, 0],
            [1, 3, 0],
            [4, 0, 0],
            [0, 2, 0],
        ],
        dtype=np.int32,
    )

    with (
        jax.enable_x64(True),
        set_test_device_count.disable_auto_pcast(),
        jax.numpy_dtype_promotion('strict'),
        jax.set_mesh(mesh),
    ):
      x = jax.device_put(
          np.linspace(0.5, 3.0, 5 * 3 * 2, dtype=np.float64).reshape(5, 3, 2),
          sh,
      )
      dx = jax.device_put(
          np.linspace(-0.5, 1.0, 5 * 3 * 2, dtype=np.float64).reshape(5, 3, 2),
          sh,
      )

      def energy(vals: jax.Array) -> jax.Array:
        if return_source:
          _, routed, _ = crystal(counts, vals, targets, return_source=True)
        else:
          _, routed = crystal(counts, vals, targets, return_source=False)
        return jnp.sum(routed * routed * routed)

      _, jvp_val = jax.jvp(energy, (x,), (dx,))
      grad_x = jax.grad(energy)(x)
      eps = 1e-6
      fd = (float(energy(x + eps * dx)) - float(energy(x - eps * dx))) / (
          2.0 * eps
      )

    active = np.arange(3)[None, :, None] < counts[:, None, None]
    expected_grad = np.where(active, 3.0 * np.asarray(x) ** 2, 0.0)
    np.testing.assert_allclose(np.asarray(grad_x), expected_grad, rtol=1e-12)
    np.testing.assert_allclose(float(jvp_val), fd, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        float(jnp.sum(grad_x * dx)), float(jvp_val), rtol=1e-12
    )


if __name__ == '__main__':
  jax.config.update('jax_enable_x64', True)
  absltest.main()
