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

"""Tests for pscan and preduce."""

from collections.abc import Callable
import functools
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
import jax.numpy as jnp
import numpy as np
from swirl_fem.communication import pscan as pscan_mod
from swirl_fem.communication import set_test_device_count
from swirl_fem.communication.jit_distributed import AxisName
from swirl_fem.communication.jit_distributed import make_mesh
from swirl_fem.communication.pscan import preduce
from swirl_fem.communication.pscan import pscan

_NUM_DEVICES = 12


def setUpModule() -> None:
  set_test_device_count.set_host_platform_device_count(_NUM_DEVICES)


def _jit_pscan(
    mesh_shape: tuple[int, ...],
    axis_names: tuple[str, ...],
    partition_spec: sharding.PartitionSpec,
    axis_type: sharding.AxisType = sharding.AxisType.Auto,
) -> tuple[Callable[..., Any], Callable[..., Any]]:
  mesh = make_mesh(
      mesh_shape,
      axis_names,
      axis_types=(axis_type,) * len(mesh_shape),
  )
  data_sharding = sharding.NamedSharding(mesh, partition_spec)

  def _manual_spec(axis_name: AxisName) -> sharding.PartitionSpec:
    return sharding.PartitionSpec(
        *(ax if ax == axis_name else None for ax in partition_spec)
    )

  @functools.partial(
      jax.jit,
      static_argnames=('op', 'axis_name', 'reduction'),
      out_shardings=data_sharding,
  )
  def do_scan(
      x: jax.Array,
      op: Callable[[jax.Array, jax.Array], jax.Array],
      axis_name: AxisName,
      reduction: bool = False,
  ) -> Any:
    spec = _manual_spec(axis_name)
    out_specs = (spec, spec) if reduction else spec
    return jax.shard_map(
        lambda shard: pscan(
            shard, op=op, axis_name=axis_name, reduction=reduction
        ),
        mesh=mesh,
        in_specs=spec,
        out_specs=out_specs,
        axis_names=frozenset({axis_name}),
        check_vma=True,
    )(x)

  @functools.partial(
      jax.jit,
      static_argnames=('op', 'axis_name'),
      out_shardings=data_sharding,
  )
  def do_reduce(
      x: jax.Array,
      op: Callable[[jax.Array, jax.Array], jax.Array],
      axis_name: AxisName,
  ) -> jax.Array:
    spec = _manual_spec(axis_name)
    return jax.shard_map(
        lambda shard: preduce(shard, op=op, axis_name=axis_name),
        mesh=mesh,
        in_specs=spec,
        out_specs=spec,
        axis_names=frozenset({axis_name}),
        check_vma=True,
    )(x)

  return do_scan, do_reduce


class PscanTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('auto', sharding.AxisType.Auto),
      ('explicit', sharding.AxisType.Explicit),
  )
  def test_pscan_all_ops(self, axis_type: sharding.AxisType) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    n = _NUM_DEVICES
    spec = sharding.PartitionSpec('i')
    mesh = make_mesh((n,), ('i',), axis_types=(axis_type,))
    in_sharding = sharding.NamedSharding(mesh, spec)
    do_pscan, do_preduce = _jit_pscan(
        mesh_shape=(n,),
        axis_names=('i',),
        partition_spec=spec,
        axis_type=axis_type,
    )

    for raw in (np.arange(n), np.flip(np.arange(n))):
      x = jax.device_put(raw, in_sharding)
      for op_name in (
          'add',
          'multiply',
          'maximum',
          'minimum',
          'bitwise_and',
          'bitwise_or',
          'bitwise_xor',
      ):
        jnp_op = getattr(jnp, op_name)
        np_op = getattr(np, op_name)
        exclusive = do_pscan(x, jnp_op, axis_name='i')
        inclusive = np_op.accumulate(raw)
        np.testing.assert_array_equal(
            np_op(np.asarray(exclusive), raw), inclusive
        )

        exclusive2, allreduce = do_pscan(
            x, jnp_op, axis_name='i', reduction=True
        )
        np.testing.assert_array_equal(
            np.asarray(exclusive), np.asarray(exclusive2)
        )
        np.testing.assert_array_equal(np.asarray(allreduce), np_op.reduce(raw))

        allreduce2 = do_preduce(x, jnp_op, axis_name='i')
        np.testing.assert_array_equal(np.asarray(allreduce2), np_op.reduce(raw))

  def test_2d_mesh(self) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    ni, nj = 4, _NUM_DEVICES // 4
    do_pscan, _ = _jit_pscan(
        mesh_shape=(ni, nj),
        axis_names=('i', 'j'),
        partition_spec=sharding.PartitionSpec('i', 'j'),
    )

    x = np.arange(ni * nj).reshape((ni, nj))
    scan_i = do_pscan(x, jnp.add, axis_name='i')
    scan_j = do_pscan(x, jnp.add, axis_name='j')
    np.testing.assert_array_equal(scan_i + x, np.cumsum(x, axis=0))
    np.testing.assert_array_equal(scan_j + x, np.cumsum(x, axis=1))

    # (2, 2) local tile per device.
    x_tiled = np.arange(4 * ni * nj).reshape((2 * ni, 2 * nj))
    scan_i = do_pscan(x_tiled, jnp.add, axis_name='i')
    scan_j = do_pscan(x_tiled, jnp.add, axis_name='j')
    for i in range(2):
      for j in range(2):
        y = x_tiled[i::2, j::2]
        np.testing.assert_array_equal(
            scan_i[i::2, j::2] + y, np.cumsum(y, axis=0)
        )
        np.testing.assert_array_equal(
            scan_j[i::2, j::2] + y, np.cumsum(y, axis=1)
        )

  def test_replicated_preduce_check_vma_and_invalid_op(self) -> None:
    mesh = make_mesh((4,), ('i',))
    x = jax.device_put(
        np.array([2.0, -1.0, 5.0, 3.0]),
        sharding.NamedSharding(mesh, sharding.PartitionSpec('i')),
    )
    total = jax.shard_map(
        lambda s: preduce(jnp.squeeze(s, axis=0), jnp.add, 'i'),
        mesh=mesh,
        in_specs=sharding.PartitionSpec('i'),
        out_specs=sharding.PartitionSpec(),
        check_vma=True,
    )(x)
    np.testing.assert_allclose(float(total), 9.0)

    # Invariant input to pscan also succeeds under check_vma=True.
    rep_x = jax.device_put(
        np.float64(2.0), sharding.NamedSharding(mesh, sharding.PartitionSpec())
    )
    inv_scan = jax.shard_map(
        lambda s: jnp.expand_dims(pscan(s, jnp.add, 'i'), axis=0),
        mesh=mesh,
        in_specs=sharding.PartitionSpec(),
        out_specs=sharding.PartitionSpec('i'),
        check_vma=True,
    )(rep_x)
    np.testing.assert_allclose(np.asarray(inv_scan), [0.0, 2.0, 4.0, 6.0])

    with self.assertRaisesRegex(ValueError, 'Unsupported operation'):
      jax.shard_map(
          lambda s: pscan(s, jnp.subtract, 'i'),
          mesh=mesh,
          in_specs=sharding.PartitionSpec('i'),
          out_specs=sharding.PartitionSpec('i'),
          check_vma=True,
      )(x)

  @parameterized.named_parameters(
      ('auto', sharding.AxisType.Auto),
      ('explicit', sharding.AxisType.Explicit),
  )
  def test_2d_manual_mesh_grad_and_no_auto_pcast(
      self, axis_type: sharding.AxisType
  ) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    mesh = make_mesh((2, 3), ('b', 'i'), axis_types=(axis_type, axis_type))
    spec_bi = sharding.PartitionSpec('b', 'i')
    raw = np.arange(1.0, 7.0, dtype=np.float32).reshape(2, 3)
    x = jax.device_put(raw, sharding.NamedSharding(mesh, spec_bi))

    def scan_and_reduce(s: jax.Array) -> tuple[jax.Array, jax.Array]:
      return pscan(s, jnp.add, 'i', reduction=True)

    with set_test_device_count.disable_auto_pcast():
      shmap_fn = jax.shard_map(
          scan_and_reduce,
          mesh=mesh,
          in_specs=spec_bi,
          out_specs=(spec_bi, spec_bi),
          check_vma=True,
      )
      excl, total = shmap_fn(x)
      np.testing.assert_allclose(np.asarray(excl) + raw, np.cumsum(raw, axis=1))
      np.testing.assert_allclose(
          np.asarray(total),
          np.broadcast_to(raw.sum(axis=1, keepdims=True), raw.shape),
      )

      weights = jax.device_put(
          np.array([[1.0, 2.0, 3.0], [0.5, 1.5, 2.5]], dtype=np.float32),
          sharding.NamedSharding(mesh, spec_bi),
      )

      def loss(arr: jax.Array) -> jax.Array:
        scanned = jax.shard_map(
            lambda s, w: jax.lax.psum(
                jnp.sum(pscan(s, jnp.add, 'i') * w), ('b', 'i')
            ),
            mesh=mesh,
            in_specs=(spec_bi, spec_bi),
            out_specs=sharding.PartitionSpec(),
            check_vma=True,
        )(arr, weights)
        return scanned

      with jax.set_mesh(mesh):
        grad_x = jax.grad(loss)(x)
      # d/dx[b, k] sum_{m > k} w[b, m] x[b, k] = suffix sum of weights.
      w_np = np.asarray(weights)
      expected_grad = np.cumsum(w_np[:, ::-1], axis=1)[:, ::-1] - w_np
      np.testing.assert_allclose(np.asarray(grad_x), expected_grad, atol=1e-6)

      # Single-shard scanned axis on a 2D manual mesh preserves 'b' VMA.
      mesh_2x1 = make_mesh(
          (2, 1), ('b', 'i'), axis_types=(axis_type, axis_type)
      )
      x_2x1 = jax.device_put(
          np.array([[3.0], [7.0]], dtype=np.float32),
          sharding.NamedSharding(mesh_2x1, spec_bi),
      )
      excl_1, red_1 = jax.shard_map(
          scan_and_reduce,
          mesh=mesh_2x1,
          in_specs=spec_bi,
          out_specs=(spec_bi, spec_bi),
          check_vma=True,
      )(x_2x1)
      np.testing.assert_allclose(np.asarray(excl_1), np.zeros((2, 1)))
      np.testing.assert_allclose(np.asarray(red_1), [[3.0], [7.0]])

  def test_pytree_and_multi_dtype_under_strict_promotion(self) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    mesh = make_mesh((6,), ('i',))
    spec = sharding.PartitionSpec('i')
    sh = sharding.NamedSharding(mesh, spec)

    with (
        jax.enable_x64(True),
        set_test_device_count.disable_auto_pcast(),
        jax.numpy_dtype_promotion('strict'),
    ):
      tree = {
          'f32': jax.device_put(
              np.arange(1, 13, dtype=np.float32).reshape(6, 2), sh
          ),
          'f64': jax.device_put(np.linspace(0.5, 3.0, 6), sh),
          'bf16': jax.device_put(
              jnp.asarray(np.arange(1, 7), dtype=jnp.bfloat16), sh
          ),
          'c128': jax.device_put(
              np.arange(6, dtype=np.float64) + 1j * np.arange(1, 7), sh
          ),
      }
      excl, total = jax.shard_map(
          lambda t: pscan(t, jnp.add, 'i', reduction=True),
          mesh=mesh,
          in_specs=spec,
          out_specs=(spec, spec),
          check_vma=True,
      )(tree)
      for key, arr in tree.items():
        raw = np.asarray(arr)
        tol = 2e-2 if arr.dtype == jnp.bfloat16 else 1e-6
        np.testing.assert_allclose(
            np.asarray(excl[key]) + raw, np.cumsum(raw, axis=0), rtol=tol
        )
        np.testing.assert_allclose(
            np.asarray(total[key]),
            np.broadcast_to(np.sum(raw, axis=0, keepdims=True), raw.shape),
            rtol=tol,
        )

      # Boolean and uint8 bitwise + min/max operations.
      bool_x = jax.device_put(
          np.array([True, True, False, True, False, True]), sh
      )
      u8_x = jax.device_put(np.array([1, 3, 2, 5, 4, 7], dtype=np.uint8), sh)
      for op_name in (
          'bitwise_and',
          'bitwise_or',
          'bitwise_xor',
          'maximum',
          'minimum',
      ):
        jnp_op = getattr(jnp, op_name)
        np_op = getattr(np, op_name)
        b_scan, b_red = jax.shard_map(
            lambda s, f=jnp_op: pscan(s, f, 'i', reduction=True),
            mesh=mesh,
            in_specs=spec,
            out_specs=(spec, spec),
            check_vma=True,
        )(bool_x)
        np.testing.assert_array_equal(
            np_op(np.asarray(b_scan), np.asarray(bool_x)),
            np_op.accumulate(np.asarray(bool_x)),
        )
        np.testing.assert_array_equal(
            np.asarray(b_red), np_op.reduce(np.asarray(bool_x))
        )
        u_scan = jax.shard_map(
            lambda s, f=jnp_op: pscan(s, f, 'i'),
            mesh=mesh,
            in_specs=spec,
            out_specs=spec,
            check_vma=True,
        )(u8_x)
        np.testing.assert_array_equal(
            np_op(np.asarray(u_scan), np.asarray(u8_x)),
            np_op.accumulate(np.asarray(u8_x)),
        )

  @parameterized.parameters(1, 2, 3, 5, 7, 11)
  def test_non_power_of_two_and_singleton_axis_sizes(self, n: int) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    spec = sharding.PartitionSpec('i')
    do_pscan, do_preduce = _jit_pscan((n,), ('i',), spec)
    raw = np.arange(1, n + 1, dtype=np.int32)
    with set_test_device_count.disable_auto_pcast():
      for op_name in (
          'add',
          'multiply',
          'maximum',
          'minimum',
          'bitwise_and',
          'bitwise_or',
          'bitwise_xor',
      ):
        jnp_op = getattr(jnp, op_name)
        np_op = getattr(np, op_name)
        excl, red = do_pscan(raw, jnp_op, axis_name='i', reduction=True)
        np.testing.assert_array_equal(
            np_op(np.asarray(excl), raw), np_op.accumulate(raw)
        )
        np.testing.assert_array_equal(np.asarray(red), np_op.reduce(raw))
        red2 = do_preduce(raw, jnp_op, axis_name='i')
        np.testing.assert_array_equal(np.asarray(red2), np_op.reduce(raw))

  def test_dtype_validation_and_immutable_unit_table(self) -> None:
    table: Any = pscan_mod.unit_table
    with self.assertRaises(TypeError):
      table[jnp.subtract] = lambda t: jnp.zeros((), dtype=t)

    mesh = make_mesh((4,), ('i',))
    spec = sharding.PartitionSpec('i')
    sh = sharding.NamedSharding(mesh, spec)
    c_arr = jax.device_put(np.array([1 + 1j, 2 + 0j, 3 - 1j, 4 + 2j]), sh)
    f_arr = jax.device_put(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), sh)

    for bad_op in (jnp.maximum, jnp.minimum):
      with self.assertRaisesRegex(ValueError, 'complex dtype'):
        jax.shard_map(
            lambda s, op=bad_op: pscan(s, op, 'i'),
            mesh=mesh,
            in_specs=spec,
            out_specs=spec,
            check_vma=True,
        )(c_arr)
      with self.assertRaisesRegex(ValueError, 'complex dtype'):
        jax.shard_map(
            lambda s, op=bad_op: preduce(s, op, 'i'),
            mesh=mesh,
            in_specs=spec,
            out_specs=spec,
            check_vma=True,
        )(c_arr)

    for bw_op in (jnp.bitwise_and, jnp.bitwise_or, jnp.bitwise_xor):
      with self.assertRaisesRegex(ValueError, 'bool or integer'):
        jax.shard_map(
            lambda s, op=bw_op: pscan(s, op, 'i'),
            mesh=mesh,
            in_specs=spec,
            out_specs=spec,
            check_vma=True,
        )(f_arr)

    with self.assertRaisesRegex(ValueError, 'Unsupported operation'):
      jax.shard_map(
          lambda s: preduce(s, jnp.subtract, 'i'),
          mesh=mesh,
          in_specs=spec,
          out_specs=spec,
          check_vma=True,
      )(f_arr)

    with self.assertRaisesRegex(ValueError, 'At least one'):
      jax.shard_map(
          lambda s: pscan_mod._fanin_fanout_flat(
              [s], jnp.add, 'i', False, False
          ),
          mesh=mesh,
          in_specs=spec,
          out_specs=spec,
          check_vma=True,
      )(f_arr)

  @parameterized.named_parameters(
      ('add', jnp.add),
      ('multiply', jnp.multiply),
  )
  def test_jvp_and_vjp_finite_difference_oracle(
      self, op: Callable[[jax.Array, jax.Array], jax.Array]
  ) -> None:
    mesh = make_mesh((5,), ('i',))
    spec = sharding.PartitionSpec('i')
    sh = sharding.NamedSharding(mesh, spec)
    x = jax.device_put(
        np.array([1.2, 0.8, 1.5, 0.7, 1.3], dtype=np.float64), sh
    )
    dx = jax.device_put(
        np.array([0.3, -0.4, 0.2, 0.5, -0.1], dtype=np.float64), sh
    )
    w = jax.device_put(
        np.array([0.5, 1.5, -0.5, 2.0, 1.0], dtype=np.float64), sh
    )

    def loss(arr: jax.Array) -> jax.Array:
      return jax.shard_map(
          lambda s, wt: jax.lax.psum(jnp.sum(pscan(s, op, 'i') * wt), 'i'),
          mesh=mesh,
          in_specs=(spec, spec),
          out_specs=sharding.PartitionSpec(),
          check_vma=True,
      )(arr, w)

    with jax.enable_x64(
        True
    ), set_test_device_count.disable_auto_pcast(), jax.set_mesh(mesh):
      _, jvp_val = jax.jvp(loss, (x,), (dx,))
      grad_x = jax.grad(loss)(x)
      eps = 1e-6
      fd = (float(loss(x + eps * dx)) - float(loss(x - eps * dx))) / (2.0 * eps)

    np.testing.assert_allclose(float(jvp_val), fd, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        float(jnp.sum(grad_x * dx)), float(jvp_val), rtol=1e-12
    )


if __name__ == '__main__':
  jax.config.update('jax_enable_x64', True)
  absltest.main()
