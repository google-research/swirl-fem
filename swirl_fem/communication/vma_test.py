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

"""Tests for varying manual-axis (VMA) utilities."""

from collections.abc import Callable
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import core
from jax import lax
from jax import sharding
import jax.numpy as jnp
import numpy as np
from swirl_fem.communication import set_test_device_count
from swirl_fem.communication import vma

_NUM_DEVICES = 4


def setUpModule() -> None:
  set_test_device_count.set_host_platform_device_count(_NUM_DEVICES)


def _mesh_1d(
    axis_type: sharding.AxisType = sharding.AxisType.Auto,
) -> sharding.Mesh:
  devices = np.array(jax.devices()[:_NUM_DEVICES], dtype=object)
  return sharding.Mesh(devices, ('i',), axis_types=(axis_type,))


def _mesh_2d(
    axis_names: tuple[Any, Any] = ('b', 'i'),
    axis_type: sharding.AxisType = sharding.AxisType.Auto,
) -> sharding.Mesh:
  devices = np.array(jax.devices()[:_NUM_DEVICES], dtype=object).reshape(2, 2)
  return sharding.Mesh(devices, axis_names, axis_types=(axis_type, axis_type))


def _central_diff_jvp(
    fn: Callable[[jax.Array], jax.Array],
    x: jax.Array,
    dx: jax.Array,
    eps: float = 1e-6,
) -> np.ndarray:
  step = jnp.asarray(eps, dtype=x.dtype)
  plus = np.asarray(fn(x + step * dx))
  minus = np.asarray(fn(x - step * dx))
  return (plus - minus) / (2.0 * eps)


class _LegacyVmaAval(core.AbstractValue):
  """Minimal AbstractValue exposing legacy JAX 0.9 ``.vma`` attribute."""

  def __init__(self, axes: frozenset[Any] | None) -> None:
    self.vma = axes


class VmaTest(parameterized.TestCase):

  def test_varying_axes_and_union_outside_shard_map(self) -> None:
    self.assertEqual(vma.varying_axes(3.5), frozenset())
    self.assertEqual(vma.varying_axes(np.ones((2,))), frozenset())
    self.assertEqual(vma.varying_axes(jnp.ones((2,))), frozenset())
    sds = jax.ShapeDtypeStruct((2,), jnp.float32)
    self.assertEqual(vma.varying_axes(sds), frozenset())
    aval = core.ShapedArray((2,), jnp.float32)
    self.assertEqual(vma.varying_axes(aval), frozenset())

    # Legacy `.vma` fallback and AbstractValue with neither attribute.
    self.assertEqual(
        vma.varying_axes(_LegacyVmaAval(frozenset({'x', 'y'}))),
        frozenset({'x', 'y'}),
    )
    self.assertEqual(vma.varying_axes(_LegacyVmaAval(None)), frozenset())

    tree = {'a': jnp.ones((2,)), 'b': [1.0, _LegacyVmaAval(frozenset({'k'}))]}
    self.assertEqual(vma.union_varying_axes(tree), frozenset({'k'}))
    self.assertEqual(vma.union_varying_axes(), frozenset())

  def test_ensure_varying_and_matching_vma_outside_and_inside_2d_mesh(
      self,
  ) -> None:
    # Outside any manual mesh: converts array-likes and is a VMA no-op.
    plain = vma.ensure_varying(2.0, ('b', 'i'))
    self.assertIsInstance(plain, jax.Array)
    self.assertEqual(vma.varying_axes(plain), frozenset())
    empty_req = vma.ensure_varying(plain, ())
    self.assertIs(empty_req, plain)

    # Reject bare str/bytes to prevent silent character-by-character iteration.
    for bad_axes in ('i', 'batch', b'i'):
      with self.assertRaisesRegex(TypeError, 'iterable of axis names'):
        vma.ensure_varying(plain, bad_axes)

    # Multi-axis 2D mesh exercises deterministic axis-name sorting.
    mesh = _mesh_2d(axis_names=('b', 'i'))
    xb = jax.device_put(
        np.array([1.0, 2.0], dtype=np.float32),
        sharding.NamedSharding(mesh, sharding.PartitionSpec('b')),
    )
    xi = jax.device_put(
        np.array([[10.0, 20.0]], dtype=np.float32),
        sharding.NamedSharding(mesh, sharding.PartitionSpec(None, 'i')),
    )

    def body(a: jax.Array, b: jax.Array) -> jax.Array:
      self.assertEqual(vma.varying_axes(a), frozenset({'b'}))
      self.assertEqual(vma.varying_axes(b), frozenset({'i'}))
      self.assertEqual(
          vma.union_varying_axes(a, {'nested': (b, 1.0)}),
          frozenset({'b', 'i'}),
      )
      # Requesting an already-present axis or an inactive axis is a no-op.
      same = vma.ensure_varying(a, ('b', 'nonexistent'))
      self.assertEqual(vma.varying_axes(same), frozenset({'b'}))
      # Promoting across multiple missing axes preserves existing VMA.
      c = vma.ensure_varying(jnp.ones((), dtype=a.dtype), ('i', 'b'))
      self.assertEqual(vma.varying_axes(c), frozenset({'b', 'i'}))
      # ensure_matching_vma accepts both single arrays and PyTree refs.
      a_m = vma.ensure_matching_vma(a, {'ref': b})
      b_m = vma.ensure_matching_vma(b, a)
      self.assertEqual(vma.varying_axes(a_m), frozenset({'b', 'i'}))
      self.assertEqual(vma.varying_axes(b_m), frozenset({'b', 'i'}))
      return a_m + b_m + c

    with set_test_device_count.disable_auto_pcast():
      out = jax.shard_map(
          body,
          mesh=mesh,
          in_specs=(
              sharding.PartitionSpec('b'),
              sharding.PartitionSpec(None, 'i'),
          ),
          out_specs=sharding.PartitionSpec('b', 'i'),
          check_vma=True,
      )(xb, xi)
    np.testing.assert_allclose(
        np.asarray(out), np.array([[12.0, 22.0], [13.0, 23.0]])
    )

  def test_array_const_edge_cases_and_custom_linear_solve(self) -> None:
    # Unmapped context (no active manual axes).
    host = np.array([2.0, 4.0], dtype=np.float32)
    unmapped = vma.array_const(host, jnp.float32, jnp.ones((2,)))
    np.testing.assert_allclose(np.asarray(unmapped), host)

    mesh = _mesh_1d()
    spec = sharding.PartitionSpec('i')
    diag_np = np.array([2.0, 4.0, 5.0], dtype=np.float64)

    def solve_shard(rhs: jax.Array) -> jax.Array:
      # Exercise 0D, empty, and non-empty array_const with single & PyTree refs.
      c0 = vma.array_const(np.asarray(3.0), rhs.dtype, rhs)
      ce = vma.array_const(np.empty((0,), dtype=np.float64), rhs.dtype, [rhs])
      self.assertEqual(vma.varying_axes(c0), frozenset({'i'}))
      self.assertEqual(vma.varying_axes(ce), frozenset({'i'}))
      self.assertEqual(ce.shape, (0,))

      def matvec(v: jax.Array) -> jax.Array:
        d = vma.array_const(diag_np, v.dtype, v)
        return d * v

      def inv_solve(unused_matvec: Any, y: jax.Array) -> jax.Array:
        d = vma.array_const(diag_np, y.dtype, y)
        return y / d

      sol = lax.custom_linear_solve(matvec, rhs, inv_solve, symmetric=True)
      return sol + (c0 - c0) * sol

    # Start from x64 disabled (matching pytest without __main__) to verify
    # float64 device placement occurs inside `jax.enable_x64(True)`.
    with jax.enable_x64(False):
      with (
          jax.enable_x64(True),
          set_test_device_count.disable_auto_pcast(),
          jax.numpy_dtype_promotion('strict'),
          jax.set_mesh(mesh),
      ):
        b_in = jax.device_put(
            np.arange(1, _NUM_DEVICES * 3 + 1, dtype=np.float64).reshape(
                _NUM_DEVICES, 3
            ),
            sharding.NamedSharding(mesh, spec),
        )
        self.assertEqual(b_in.dtype, jnp.float64)
        shmap_solve = jax.shard_map(
            solve_shard,
            mesh=mesh,
            in_specs=spec,
            out_specs=spec,
            check_vma=True,
        )
        sol = shmap_solve(b_in)
        grad_b = jax.grad(lambda b: jnp.sum(shmap_solve(b) ** 2))(b_in)

    self.assertEqual(sol.dtype, jnp.float64)
    expected_sol = np.asarray(b_in) / diag_np[None, :]
    np.testing.assert_allclose(np.asarray(sol), expected_sol, rtol=1e-12)
    expected_grad = 2.0 * expected_sol / diag_np[None, :]
    np.testing.assert_allclose(np.asarray(grad_b), expected_grad, rtol=1e-12)

  @parameterized.named_parameters(
      ('float32', jnp.float32, 1e-5),
      ('float64', jnp.float64, 1e-12),
      ('bfloat16', jnp.bfloat16, 2e-2),
      ('complex128', jnp.complex128, 1e-12),
  )
  def test_mask_zeros_and_safe_where_dtypes_vma_and_ad(
      self, dtype: jnp.dtype, tol: float
  ) -> None:
    mesh = _mesh_1d()
    spec = sharding.PartitionSpec('i')
    with (
        jax.enable_x64(True),
        set_test_device_count.disable_auto_pcast(),
        jax.numpy_dtype_promotion('strict'),
        jax.set_mesh(mesh),
    ):
      base = np.linspace(1.0, 4.0, _NUM_DEVICES * 3).reshape(_NUM_DEVICES, 3)
      if jnp.issubdtype(dtype, jnp.complexfloating):
        raw_x = base + 0.5j * np.flip(base)
        raw_y = -0.25 * base + 0.75j * base
        raw_dx = np.ones_like(raw_x) * (1.0 - 0.5j)
        raw_dy = np.ones_like(raw_y) * (0.5 + 0.25j)
      else:
        raw_x = base
        raw_y = -0.5 * base
        raw_dx = np.ones_like(raw_x)
        raw_dy = np.full_like(raw_y, 0.5)

      mask_np = np.array(
          [
              [True, False, True],
              [False, True, False],
              [True, True, False],
              [False, False, True],
          ],
          dtype=np.bool_,
      )
      x = jax.device_put(
          jnp.asarray(raw_x, dtype=dtype), sharding.NamedSharding(mesh, spec)
      )
      y = jax.device_put(
          jnp.asarray(raw_y, dtype=dtype), sharding.NamedSharding(mesh, spec)
      )
      dx = jax.device_put(
          jnp.asarray(raw_dx, dtype=dtype), sharding.NamedSharding(mesh, spec)
      )
      dy = jax.device_put(
          jnp.asarray(raw_dy, dtype=dtype), sharding.NamedSharding(mesh, spec)
      )
      mask = jax.device_put(
          jnp.asarray(mask_np), sharding.NamedSharding(mesh, spec)
      )

      def fn_mask(a: jax.Array) -> jax.Array:
        return jax.shard_map(
            lambda m, v: vma.mask_zeros(m, v * v),
            mesh=mesh,
            in_specs=(spec, spec),
            out_specs=spec,
            check_vma=True,
        )(mask, a)

      def fn_where(a: jax.Array, b: jax.Array) -> jax.Array:
        return jax.shard_map(
            lambda m, u, v: vma.safe_where(m, u * u, v),
            mesh=mesh,
            in_specs=(spec, spec, spec),
            out_specs=spec,
            check_vma=True,
        )(mask, a, b)

      p_mask, jvp_mask = jax.jvp(fn_mask, (x,), (dx,))
      p_where, jvp_where = jax.jvp(fn_where, (x, y), (dx, dy))

      # Compare against unmapped JAX oracle (valid for all dtypes incl. bf16).
      ref_p_m, ref_jvp_m = jax.jvp(
          lambda v: jnp.where(mask, v * v, jnp.zeros_like(v)), (x,), (dx,)
      )
      ref_p_w, ref_jvp_w = jax.jvp(
          lambda u, v: jnp.where(mask, u * u, v), (x, y), (dx, dy)
      )
      np.testing.assert_allclose(
          np.asarray(p_mask), np.asarray(ref_p_m), rtol=tol, atol=tol
      )
      np.testing.assert_allclose(
          np.asarray(jvp_mask), np.asarray(ref_jvp_m), rtol=tol, atol=tol
      )
      np.testing.assert_allclose(
          np.asarray(p_where), np.asarray(ref_p_w), rtol=tol, atol=tol
      )
      np.testing.assert_allclose(
          np.asarray(jvp_where), np.asarray(ref_jvp_w), rtol=tol, atol=tol
      )

      # VJP parity against unmapped JAX oracle.
      ct = jnp.asarray(np.ones_like(raw_x), dtype=dtype)
      _, vjp_mask_fn = jax.vjp(fn_mask, x)
      _, ref_vjp_mask_fn = jax.vjp(
          lambda v: jnp.where(mask, v * v, jnp.zeros_like(v)), x
      )
      np.testing.assert_allclose(
          np.asarray(vjp_mask_fn(ct)[0]),
          np.asarray(ref_vjp_mask_fn(ct)[0]),
          rtol=tol,
          atol=tol,
      )
      _, vjp_where_fn = jax.vjp(fn_where, x, y)
      _, ref_vjp_where_fn = jax.vjp(
          lambda u, v: jnp.where(mask, u * u, v), x, y
      )
      for got_g, ref_g in zip(
          vjp_where_fn(ct), ref_vjp_where_fn(ct), strict=True
      ):
        np.testing.assert_allclose(
            np.asarray(got_g), np.asarray(ref_g), rtol=tol, atol=tol
        )

      # Finite-difference JVP parity for float64 and complex128.
      if dtype in (jnp.float64, jnp.complex128):
        fd_mask = _central_diff_jvp(fn_mask, x, dx)
        np.testing.assert_allclose(
            np.asarray(jvp_mask), fd_mask, rtol=1e-6, atol=1e-6
        )
        fd_where = _central_diff_jvp(lambda a: fn_where(a, y), x, dx)
        _, jvp_where_x = jax.jvp(lambda a: fn_where(a, y), (x,), (dx,))
        np.testing.assert_allclose(
            np.asarray(jvp_where_x), fd_where, rtol=1e-6, atol=1e-6
        )

  def test_mask_zeros_and_safe_where_nan_free_and_non_inexact_paths(
      self,
  ) -> None:
    # Unmapped path + broadcasting + integer/bool/PRNG paths.
    self.assertEqual(
        vma.mask_zeros(jnp.array([True, False]), jnp.array([5, 7])).tolist(),
        [5, 0],
    )
    self.assertEqual(
        vma.safe_where(
            jnp.array([True, False]), jnp.array([1, 2]), jnp.array([9, 8])
        ).tolist(),
        [1, 8],
    )

    mesh = _mesh_1d()
    spec = sharding.PartitionSpec('i')
    mask = jax.device_put(
        jnp.array([[True, False], [False, True], [True, True], [False, False]]),
        sharding.NamedSharding(mesh, spec),
    )

    with (
        jax.enable_x64(True),
        set_test_device_count.disable_auto_pcast(),
        jax.numpy_dtype_promotion('strict'),
        jax.set_mesh(mesh),
    ):
      # Non-inexact (int32) mapped path and broadcast mask.
      int_x = jax.device_put(
          jnp.arange(8, dtype=jnp.int32).reshape(_NUM_DEVICES, 2),
          sharding.NamedSharding(mesh, spec),
      )
      int_out = jax.shard_map(
          vma.mask_zeros,
          mesh=mesh,
          in_specs=(spec, spec),
          out_specs=spec,
          check_vma=True,
      )(mask, int_x)
      np.testing.assert_array_equal(
          np.asarray(int_out), np.where(np.asarray(mask), np.asarray(int_x), 0)
      )

      # NaN/Inf at masked-out entries yield exact 0 primal and NaN-free grads.
      with jax.debug_nans(False):
        x_bad = jax.device_put(
            np.array(
                [[2.0, np.nan], [np.inf, 3.0], [4.0, 5.0], [-np.inf, np.nan]],
                dtype=np.float64,
            ),
            sharding.NamedSharding(mesh, spec),
        )
      x_safe = jax.device_put(
          jnp.array(
              [[2.0, 0.0], [0.0, 3.0], [4.0, 5.0], [0.0, 0.0]],
              dtype=jnp.float64,
          ),
          sharding.NamedSharding(mesh, spec),
      )

      def masked_sum(v: jax.Array) -> jax.Array:
        return jax.shard_map(
            lambda m, a: lax.psum(jnp.sum(vma.mask_zeros(m, a)), 'i'),
            mesh=mesh,
            in_specs=(spec, spec),
            out_specs=sharding.PartitionSpec(),
            check_vma=True,
        )(mask, v)

      with jax.debug_nans(False):
        val_bad, grad_bad = jax.value_and_grad(masked_sum)(x_bad)
      self.assertTrue(np.isfinite(float(val_bad)))
      np.testing.assert_allclose(float(val_bad), 14.0)
      self.assertTrue(bool(np.all(np.isfinite(np.asarray(grad_bad)))))
      np.testing.assert_allclose(
          np.asarray(grad_bad), np.asarray(mask, dtype=np.float64)
      )

      # Double-where with safe_where + reciprocal_vma + mask_zeros at zeros.
      def safe_inv_sum(v: jax.Array) -> jax.Array:
        def local(m: jax.Array, a: jax.Array) -> jax.Array:
          ones = vma.ensure_matching_vma(jnp.ones((), dtype=a.dtype), a)
          denom = vma.safe_where(m, a, ones)
          inv = vma.mask_zeros(m, vma.reciprocal_vma(denom))
          return lax.psum(jnp.sum(inv), 'i')

        return jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(spec, spec),
            out_specs=sharding.PartitionSpec(),
            check_vma=True,
        )(mask, v)

      inv_val, inv_grad = jax.value_and_grad(safe_inv_sum)(x_safe)
      self.assertTrue(np.isfinite(float(inv_val)))
      self.assertTrue(bool(np.all(np.isfinite(np.asarray(inv_grad)))))
      x_safe_np = np.asarray(x_safe)
      expected_inv_grad = np.where(
          np.asarray(mask),
          -1.0 / np.where(np.asarray(mask), x_safe_np, 1.0) ** 2,
          0.0,
      )
      np.testing.assert_allclose(
          np.asarray(inv_grad), expected_inv_grad, rtol=1e-12
      )

      # 2nd-order AD through safe_where and mask_zeros under auto_pcast(False).
      def quad_loss(v: jax.Array) -> jax.Array:
        def local(m: jax.Array, a: jax.Array) -> jax.Array:
          s = vma.safe_where(m, a * a * a, a * a)
          return lax.psum(jnp.sum(vma.mask_zeros(m, s)), 'i')

        return jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(spec, spec),
            out_specs=sharding.PartitionSpec(),
            check_vma=True,
        )(mask, v)

      x_pos = jax.device_put(
          jnp.ones((_NUM_DEVICES, 2), dtype=jnp.float64) * 2.0,
          sharding.NamedSharding(mesh, spec),
      )
      v_dir = jax.device_put(
          jnp.ones((_NUM_DEVICES, 2), dtype=jnp.float64),
          sharding.NamedSharding(mesh, spec),
      )
      _, hvp = jax.jvp(jax.grad(quad_loss), (x_pos,), (v_dir,))
      # d^2/da^2 (a^3) = 6a = 12 where mask is True, 0 otherwise.
      np.testing.assert_allclose(
          np.asarray(hvp),
          np.where(np.asarray(mask), 12.0, 0.0),
          rtol=1e-12,
      )

  @parameterized.named_parameters(
      ('float32', jnp.float32, 1e-5),
      ('float64', jnp.float64, 1e-12),
      ('bfloat16', jnp.bfloat16, 2e-2),
      ('complex128', jnp.complex128, 1e-12),
  )
  def test_reciprocal_vma_dtypes_ad_and_fd_parity(
      self, dtype: jnp.dtype, tol: float
  ) -> None:
    mesh = _mesh_1d()
    spec = sharding.PartitionSpec('i')
    with (
        jax.enable_x64(True),
        set_test_device_count.disable_auto_pcast(),
        jax.numpy_dtype_promotion('strict'),
        jax.set_mesh(mesh),
    ):
      base = np.linspace(1.5, 4.5, _NUM_DEVICES * 2).reshape(_NUM_DEVICES, 2)
      is_complex = jnp.issubdtype(dtype, jnp.complexfloating)
      raw_x = base + 0.5j * base if is_complex else base
      raw_dx = (
          np.ones_like(raw_x) * (1.0 + 0.5j)
          if is_complex
          else np.ones_like(raw_x)
      )
      x = jax.device_put(
          jnp.asarray(raw_x, dtype=dtype), sharding.NamedSharding(mesh, spec)
      )
      dx = jax.device_put(
          jnp.asarray(raw_dx, dtype=dtype), sharding.NamedSharding(mesh, spec)
      )

      def fn(a: jax.Array) -> jax.Array:
        return jax.shard_map(
            vma.reciprocal_vma,
            mesh=mesh,
            in_specs=spec,
            out_specs=spec,
            check_vma=True,
        )(a)

      primal, jvp_out = jax.jvp(fn, (x,), (dx,))
      ref_primal, ref_jvp = jax.jvp(lambda a: jnp.ones_like(a) / a, (x,), (dx,))
      np.testing.assert_allclose(
          np.asarray(primal), np.asarray(ref_primal), rtol=tol, atol=tol
      )
      np.testing.assert_allclose(
          np.asarray(jvp_out), np.asarray(ref_jvp), rtol=tol, atol=tol
      )

      ct = jnp.asarray(np.ones_like(raw_x), dtype=dtype)
      _, vjp_fn = jax.vjp(fn, x)
      _, ref_vjp_fn = jax.vjp(lambda a: jnp.ones_like(a) / a, x)
      np.testing.assert_allclose(
          np.asarray(vjp_fn(ct)[0]),
          np.asarray(ref_vjp_fn(ct)[0]),
          rtol=tol,
          atol=tol,
      )

      if dtype in (jnp.float64, jnp.complex128):
        fd = _central_diff_jvp(fn, x, dx)
        np.testing.assert_allclose(
            np.asarray(jvp_out), fd, rtol=1e-6, atol=1e-6
        )

      if dtype == jnp.float64:
        # 2nd derivative of 1/x is 2/x^3.
        _, hvp = jax.jvp(jax.grad(lambda a: jnp.sum(fn(a))), (x,), (dx,))
        np.testing.assert_allclose(
            np.asarray(hvp), 2.0 / (np.asarray(x) ** 3), rtol=1e-11
        )

  def test_reciprocal_vma_small_magnitude_float16_avoids_square_overflow(
      self,
  ) -> None:
    mesh = _mesh_1d()
    spec = sharding.PartitionSpec('i')
    with (
        set_test_device_count.disable_auto_pcast(),
        jax.numpy_dtype_promotion('strict'),
        jax.debug_nans(True),
        jax.set_mesh(mesh),
    ):
      # |x| = 1e-3 in float16: 1/x = 1000 is finite, but (1/x)^2 overflows max
      # float16 (65504). Reassociated -(dx * inv) * inv stays finite/NaN-free.
      x = jax.device_put(
          jnp.full((_NUM_DEVICES, 2), 1e-3, dtype=jnp.float16),
          sharding.NamedSharding(mesh, spec),
      )
      dx = jax.device_put(
          jnp.broadcast_to(
              jnp.array([0.0, 1e-4], dtype=jnp.float16), (_NUM_DEVICES, 2)
          ),
          sharding.NamedSharding(mesh, spec),
      )

      def fn(a: jax.Array) -> jax.Array:
        return jax.shard_map(
            vma.reciprocal_vma,
            mesh=mesh,
            in_specs=spec,
            out_specs=spec,
            check_vma=True,
        )(a)

      primal, jvp_out = jax.jvp(fn, (x,), (dx,))
      _, vjp_fn = jax.vjp(fn, x)
      (vjp_out,) = vjp_fn(dx)

      expected = np.broadcast_to(
          np.array([0.0, -100.0], dtype=np.float16), (_NUM_DEVICES, 2)
      )
      self.assertTrue(bool(np.all(np.isfinite(np.asarray(primal)))))
      self.assertTrue(bool(np.all(np.isfinite(np.asarray(jvp_out)))))
      self.assertTrue(bool(np.all(np.isfinite(np.asarray(vjp_out)))))
      np.testing.assert_allclose(
          np.asarray(jvp_out), expected, rtol=1e-2, atol=1e-2
      )
      np.testing.assert_allclose(
          np.asarray(vjp_out), expected, rtol=1e-2, atol=1e-2
      )

  @parameterized.named_parameters(
      ('float32', jnp.float32, 1e-5),
      ('float64', jnp.float64, 1e-12),
      ('bfloat16', jnp.bfloat16, 2e-2),
      ('complex128', jnp.complex128, 1e-12),
  )
  def test_slice_prefix_and_1d_dtypes_ad_and_fd_parity(
      self, dtype: jnp.dtype, tol: float
  ) -> None:
    mesh = _mesh_1d()
    spec = sharding.PartitionSpec('i')
    with (
        jax.enable_x64(True),
        set_test_device_count.disable_auto_pcast(),
        jax.numpy_dtype_promotion('strict'),
        jax.set_mesh(mesh),
    ):
      base = np.arange(1, _NUM_DEVICES * 4 * 2 + 1, dtype=np.float64).reshape(
          _NUM_DEVICES * 4, 2
      )
      is_complex = jnp.issubdtype(dtype, jnp.complexfloating)
      raw_x = base + 0.25j * base if is_complex else base
      raw_dx = (
          np.ones_like(raw_x) * (1.0 - 0.5j)
          if is_complex
          else np.ones_like(raw_x)
      )
      x = jax.device_put(
          jnp.asarray(raw_x, dtype=dtype), sharding.NamedSharding(mesh, spec)
      )
      dx = jax.device_put(
          jnp.asarray(raw_dx, dtype=dtype), sharding.NamedSharding(mesh, spec)
      )

      def _expected_slice(arr: jax.Array, k: int) -> jax.Array:
        return arr.reshape(_NUM_DEVICES, 4, 2)[:, :k, :].reshape(
            _NUM_DEVICES * k, 2
        )

      for length in (0, 2, 4, 7):

        def fn(a: jax.Array, k: int = length) -> jax.Array:
          return jax.shard_map(
              lambda shard: vma.slice_prefix(shard, k),
              mesh=mesh,
              in_specs=spec,
              out_specs=spec,
              check_vma=True,
          )(a)

        primal, jvp_out = jax.jvp(fn, (x,), (dx,))
        eff = min(length, 4)
        self.assertEqual(primal.shape, (_NUM_DEVICES * eff, 2))
        np.testing.assert_allclose(
            np.asarray(primal),
            np.asarray(_expected_slice(x, eff)),
            rtol=tol,
            atol=tol,
        )
        np.testing.assert_allclose(
            np.asarray(jvp_out),
            np.asarray(_expected_slice(dx, eff)),
            rtol=tol,
            atol=tol,
        )

        ct = jnp.ones_like(primal)
        _, vjp_fn = jax.vjp(fn, x)
        _, ref_vjp_fn = jax.vjp(lambda a, k=eff: _expected_slice(a, k), x)
        np.testing.assert_allclose(
            np.asarray(vjp_fn(ct)[0]),
            np.asarray(ref_vjp_fn(ct)[0]),
            rtol=tol,
            atol=tol,
        )

        if dtype in (jnp.float64, jnp.complex128) and eff > 0:
          fd = _central_diff_jvp(fn, x, dx)
          np.testing.assert_allclose(
              np.asarray(jvp_out), fd, rtol=1e-6, atol=1e-6
          )

      # Also verify slice_prefix_1d and integer fallback branch.
      x_int = jax.device_put(
          jnp.arange(_NUM_DEVICES * 4, dtype=jnp.int32),
          sharding.NamedSharding(mesh, spec),
      )
      int_pref = jax.shard_map(
          lambda shard: vma.slice_prefix_1d(shard, 2),
          mesh=mesh,
          in_specs=spec,
          out_specs=spec,
          check_vma=True,
      )(x_int)
      np.testing.assert_array_equal(
          np.asarray(int_pref),
          np.asarray(x_int).reshape(_NUM_DEVICES, 4)[:, :2].reshape(-1),
      )

      # Zero-sized trailing dimension preserves VMA across JVP and VJP.
      x_empty = jax.device_put(
          jnp.zeros((_NUM_DEVICES * 4, 0), dtype=dtype),
          sharding.NamedSharding(mesh, spec),
      )
      dx_empty = jax.device_put(
          jnp.zeros((_NUM_DEVICES * 4, 0), dtype=dtype),
          sharding.NamedSharding(mesh, spec),
      )

      def fn_empty(a: jax.Array) -> jax.Array:
        return jax.shard_map(
            lambda shard: vma.slice_prefix(shard, 2),
            mesh=mesh,
            in_specs=spec,
            out_specs=spec,
            check_vma=True,
        )(a)

      p_empty, j_empty = jax.jvp(fn_empty, (x_empty,), (dx_empty,))
      self.assertEqual(p_empty.shape, (_NUM_DEVICES * 2, 0))
      self.assertEqual(j_empty.shape, (_NUM_DEVICES * 2, 0))
      _, vjp_empty = jax.vjp(fn_empty, x_empty)
      (ct_empty,) = vjp_empty(jnp.zeros_like(p_empty))
      self.assertEqual(ct_empty.shape, x_empty.shape)

      # Forward-mode AD with unvarying tangents (`ones_like` and `jacfwd`)
      # inside `shard_map(..., check_vma=True)` under `auto_pcast(False)`.
      x_1d = jax.device_put(
          jnp.asarray(
              np.arange(1, _NUM_DEVICES * 4 + 1, dtype=np.float64), dtype=dtype
          ),
          sharding.NamedSharding(mesh, spec),
      )

      def _jvp_unvarying_tangent(shard: jax.Array) -> jax.Array:
        _, t_out = jax.jvp(
            lambda s: vma.slice_prefix(s, 2), (shard,), (jnp.ones_like(shard),)
        )
        return t_out

      t_unvarying = jax.shard_map(
          _jvp_unvarying_tangent,
          mesh=mesh,
          in_specs=spec,
          out_specs=spec,
          check_vma=True,
      )(x_1d)
      np.testing.assert_allclose(
          np.asarray(t_unvarying),
          np.ones((_NUM_DEVICES * 2,), dtype=np.dtype(dtype)),
          rtol=tol,
          atol=tol,
      )

      if not is_complex:
        jac_out = jax.shard_map(
            jax.jacfwd(lambda s: vma.slice_prefix(s, 2)),
            mesh=mesh,
            in_specs=spec,
            out_specs=spec,
            check_vma=True,
        )(x_1d)
        expected_jac = np.tile(
            np.eye(2, 4, dtype=np.dtype(dtype)), (_NUM_DEVICES, 1)
        )
        np.testing.assert_allclose(
            np.asarray(jac_out), expected_jac, rtol=tol, atol=tol
        )

  def test_slice_prefix_validation_errors(self) -> None:
    with self.assertRaisesRegex(ValueError, 'rank >= 1'):
      vma.slice_prefix(jnp.asarray(1.0), 0)
    with self.assertRaisesRegex(ValueError, 'non-negative'):
      vma.slice_prefix(jnp.ones((3,)), -1)
    with self.assertRaisesRegex(ValueError, '1D array'):
      vma.slice_prefix_1d(jnp.ones((2, 3)), 1)
    with self.assertRaisesRegex(ValueError, '1D array'):
      vma.slice_prefix_1d(jnp.asarray(1.0), 0)
    with self.assertRaisesRegex(ValueError, 'non-negative'):
      vma.slice_prefix_1d(jnp.ones((3,)), -2)
    with jax.enable_x64(False):
      self.assertEqual(vma._index_dtype_for_length(2**31 - 1), jnp.int32)
      self.assertEqual(vma._index_dtype_for_length(2**31), jnp.uint32)
      self.assertEqual(vma._index_dtype_for_length(2**32 - 1), jnp.uint32)
      with self.assertRaisesRegex(ValueError, 'jax_enable_x64'):
        vma._index_dtype_for_length(2**32)
    with jax.enable_x64(True):
      self.assertEqual(vma._index_dtype_for_length(2**32), jnp.int64)

    # Empty 1D+ host constants still bypass constvar hoisting in array_const.
    mesh = jax.make_mesh(
        (_NUM_DEVICES,), ('i',), axis_types=(sharding.AxisType.Explicit,)
    )
    spec = sharding.PartitionSpec('i')
    x = jax.device_put(
        jnp.arange(_NUM_DEVICES * 2, dtype=jnp.float32),
        sharding.NamedSharding(mesh, spec),
    )
    with set_test_device_count.disable_auto_pcast(), jax.set_mesh(mesh):
      empty_out = jax.shard_map(
          lambda shard: vma.array_const(
              np.empty((0,), dtype=np.int32), jnp.int32, shard
          ),
          mesh=mesh,
          in_specs=spec,
          out_specs=spec,
          check_vma=True,
      )(x)
    self.assertEqual(empty_out.shape, (0,))
    self.assertEqual(empty_out.dtype, jnp.int32)


if __name__ == '__main__':
  jax.config.update('jax_enable_x64', True)
  absltest.main()
