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

"""Tests for gather, scatter, and distributed/periodic exchange."""

import collections
import functools

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
import jax.numpy as jnp
import numpy as np
from swirl_fem.communication import set_test_device_count
from swirl_fem.communication.jit_distributed import device_put_sharded
from swirl_fem.communication.jit_distributed import jit_distributed
from swirl_fem.communication.jit_distributed import make_mesh
from swirl_fem.core import gather_scatter

_NUM_DEVICES = 4


def setUpModule() -> None:
  set_test_device_count.set_host_platform_device_count(_NUM_DEVICES)


class GatherScatterTest(parameterized.TestCase):

  def test_exchange_noop(self) -> None:
    node_indices = np.arange(3, dtype=np.int32)
    gather_indices, unique_indices = gather_scatter.get_exchange_indices(
        node_indices
    )
    self.assertIsNotNone(unique_indices)
    assert unique_indices is not None
    self.assertEqual(gather_indices.dtype, np.int32)
    self.assertEqual(gather_indices.shape, (0,))
    self.assertEqual(unique_indices.shape, (0,))
    np.testing.assert_allclose(
        np.arange(3.0),
        gather_scatter.exchange(
            u=jnp.arange(3.0),
            gather_indices=gather_indices,
            unique_indices=unique_indices,
        ),
    )

  @parameterized.parameters(jnp.int32, jnp.int64, jnp.float32, jnp.float64)
  def test_exchange_periodic_preserves_dtype(self, dtype: jnp.dtype) -> None:
    node_indices = np.arange(3, dtype=np.int32)
    unique_node_indices = gather_scatter.get_unique_node_indices(
        node_indices, periodic_links=np.array([[[0], [2]]], dtype=np.int32)
    )
    gather_indices, unique_indices = gather_scatter.get_exchange_indices(
        unique_node_indices
    )
    self.assertIsNotNone(unique_indices)
    assert unique_indices is not None
    self.assertEqual(gather_indices.dtype, np.int32)
    self.assertEqual(gather_indices.shape, (2,))
    self.assertEqual(unique_indices.shape, (2,))
    out = gather_scatter.exchange(
        u=jnp.array([1, 2, 3], dtype=dtype),
        gather_indices=gather_indices,
        unique_indices=unique_indices,
    )
    self.assertEqual(out.dtype, dtype)
    np.testing.assert_array_equal(out, np.array([4, 2, 4], dtype=dtype))

  def test_doubly_periodic(self) -> None:
    num_nodes = 9
    node_indices = np.arange(num_nodes, dtype=np.int32)
    periodic_links = np.array(
        [
            [[0, 1], [6, 7]],
            [[1, 2], [7, 8]],
            [[0, 3], [2, 5]],
            [[3, 6], [5, 8]],
        ],
        dtype=np.int32,
    )
    unique_node_indices = gather_scatter.get_unique_node_indices(
        node_indices, periodic_links
    )
    gather_indices, unique_indices = gather_scatter.get_exchange_indices(
        unique_node_indices
    )
    assert unique_indices is not None
    self.assertCountEqual(
        collections.Counter(gather_indices.tolist()).values(),
        [1] * (num_nodes - 1),
    )
    self.assertCountEqual(
        collections.Counter(unique_indices.tolist()).values(), [4, 2, 2]
    )
    np.testing.assert_allclose(
        np.array([16.0, 8.0, 16.0, 8.0, 4.0, 8.0, 16.0, 8.0, 16.0]),
        gather_scatter.exchange(
            u=jnp.arange(9.0),
            gather_indices=gather_indices,
            unique_indices=unique_indices,
        ),
    )

  def test_scatter_masks_sentinel_and_preserves_dtype(self) -> None:
    u = jnp.array([[1.0, 2.0], [3.0, 99.0]], dtype=jnp.float32)
    indices = jnp.array([[0, 1], [1, -1]], dtype=jnp.int32)
    out = gather_scatter.scatter(u, indices, num_nodes=3)
    self.assertEqual(out.dtype, jnp.float32)
    np.testing.assert_allclose(out, np.array([1.0, 5.0, 0.0], dtype=np.float32))

  def test_gather_sentinel_never_reads_index_zero_under_debug_nans(
      self,
  ) -> None:
    raw = np.array([np.nan, 2.0, 3.0], dtype=np.float32)
    u = jax.device_put(raw)
    idx = jnp.array([1, gather_scatter.SENTINEL, 2], dtype=jnp.int32)
    with jax.debug_nans(True):
      out = gather_scatter.gather(u, idx, fill_value=0.0)
      grad_u = jax.grad(
          lambda arr: jnp.sum(
              jnp.square(gather_scatter.gather(arr, idx, fill_value=0.0))
          )
      )(u)
    np.testing.assert_allclose(
        np.asarray(out), np.array([2.0, 0.0, 3.0], dtype=np.float32)
    )
    np.testing.assert_allclose(
        np.asarray(grad_u), np.array([0.0, 4.0, 6.0], dtype=np.float32)
    )


class GatherScatterPartitionedTest(parameterized.TestCase):

  def _run_exchange(
      self,
      u: np.ndarray,
      gather_indices: np.ndarray,
      unique_indices: np.ndarray | None,
      *,
      axis_type: sharding.AxisType = sharding.AxisType.Auto,
  ) -> jax.Array:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    mesh = make_mesh((_NUM_DEVICES,), ('i',), axis_types=(axis_type,))
    part = sharding.NamedSharding(mesh, sharding.PartitionSpec('i'))
    u_sharded = device_put_sharded(u, part)
    g_sharded = device_put_sharded(gather_indices, part)
    uniq_tuple = (
        None
        if unique_indices is None
        else tuple(int(v) for v in unique_indices.tolist())
    )
    exchange_fn = jit_distributed(
        functools.partial(
            gather_scatter.exchange,
            unique_indices=uniq_tuple,
            axis_name='i',
        ),
        mesh,
        'i',
    )
    out = exchange_fn(u_sharded, g_sharded)
    self.assertTrue(out.sharding.is_equivalent_to(part, out.ndim))
    self.assertEqual(out.dtype, u.dtype)
    return out

  def test_gather_indices(self) -> None:
    node_indices = np.array(
        [[0, 1, 2], [2, 3, 4], [4, 5, 6], [6, 7, 8]], dtype=np.int32
    )
    gather_indices, unique_indices = gather_scatter.get_exchange_indices(
        node_indices
    )
    expected = np.array(
        [[2, -1, -1], [0, 2, -1], [-1, 0, 2], [-1, -1, 0]], dtype=np.int32
    )
    np.testing.assert_array_equal(gather_indices, expected)
    self.assertIsNone(unique_indices)

  @parameterized.named_parameters(
      ('auto', sharding.AxisType.Auto),
      ('explicit', sharding.AxisType.Explicit),
  )
  def test_exchange(self, axis_type: sharding.AxisType) -> None:
    node_indices = np.array(
        [[0, 1, 2], [2, 3, 4], [4, 5, 6], [6, 7, 8]], dtype=np.int32
    )
    gather_indices, unique_indices = gather_scatter.get_exchange_indices(
        node_indices
    )
    u = np.arange(12, dtype=np.float32).reshape((4, 3))
    u_exchanged = self._run_exchange(
        u, gather_indices, unique_indices, axis_type=axis_type
    )
    expected = np.array(
        [[0, 1, 5], [5, 4, 11], [11, 7, 17], [17, 10, 11]], dtype=np.float32
    )
    np.testing.assert_array_equal(np.asarray(u_exchanged), expected)

  def test_gather_indices_periodic(self) -> None:
    node_indices = np.array(
        [[0, 1, 2], [2, 3, 4], [4, 5, 6], [6, 7, 8]], dtype=np.int32
    )
    node_indices = gather_scatter.get_unique_node_indices(
        node_indices, periodic_links=np.array([[[0], [8]]], dtype=np.int32)
    )
    gather_indices, unique_indices = gather_scatter.get_exchange_indices(
        node_indices
    )
    expected = np.array(
        [[0, 2, -1, -1], [-1, 0, 2, -1], [-1, -1, 0, 2], [2, -1, -1, 0]],
        dtype=np.int32,
    )
    np.testing.assert_array_equal(gather_indices, expected)
    self.assertIsNone(unique_indices)

  def test_exchange_periodic(self) -> None:
    node_indices = np.array(
        [[0, 1, 2], [2, 3, 4], [4, 5, 6], [6, 7, 8]], dtype=np.int32
    )
    node_indices = gather_scatter.get_unique_node_indices(
        node_indices, periodic_links=np.array([[[0], [8]]], dtype=np.int32)
    )
    gather_indices, unique_indices = gather_scatter.get_exchange_indices(
        node_indices
    )
    u = np.arange(12, dtype=np.float32).reshape((4, 3))
    u_exchanged = self._run_exchange(u, gather_indices, unique_indices)
    expected = np.array(
        [[11, 1, 5], [5, 4, 11], [11, 7, 17], [17, 10, 11]], dtype=np.float32
    )
    np.testing.assert_array_equal(np.asarray(u_exchanged), expected)

  def test_exchange_doubly_periodic(self) -> None:
    node_indices = np.array(
        [[0, 1, 3, 4], [1, 2, 4, 5], [3, 4, 6, 7], [4, 5, 7, 8]],
        dtype=np.int32,
    )
    periodic_links = np.array(
        [
            [[0, 1], [6, 7]],
            [[1, 2], [7, 8]],
            [[0, 3], [2, 5]],
            [[3, 6], [5, 8]],
        ],
        dtype=np.int32,
    )
    node_indices = gather_scatter.get_unique_node_indices(
        node_indices, periodic_links=periodic_links
    )
    gather_indices, unique_indices = gather_scatter.get_exchange_indices(
        node_indices
    )
    self.assertIsNone(unique_indices)
    u = np.ones((4, 4), dtype=np.float32)
    u_exchanged = self._run_exchange(u, gather_indices, unique_indices)
    np.testing.assert_array_equal(np.asarray(u_exchanged), 4.0 * u)

  @parameterized.named_parameters(
      ('auto', sharding.AxisType.Auto),
      ('explicit', sharding.AxisType.Explicit),
  )
  def test_exchange_combined_intra_and_inter_partition_periodicity(
      self, axis_type: sharding.AxisType
  ) -> None:
    # 1x4 strip of 2D quads across 4 partitions, periodic in both y (intra) and
    # x (inter):
    #   0 -- 1 -- 2 -- 3 -- 4
    #   |    |    |    |    |
    #   5 -- 6 -- 7 -- 8 -- 9
    node_indices = np.array(
        [[0, 1, 5, 6], [1, 2, 6, 7], [2, 3, 7, 8], [3, 4, 8, 9]],
        dtype=np.int32,
    )
    periodic_links = np.array(
        [
            [[0, 1], [5, 6]],
            [[1, 2], [6, 7]],
            [[2, 3], [7, 8]],
            [[3, 4], [8, 9]],
            [[0, 5], [4, 9]],
        ],
        dtype=np.int32,
    )
    canonical = gather_scatter.get_unique_node_indices(
        node_indices, periodic_links=periodic_links
    )
    gather_indices, unique_indices = gather_scatter.get_exchange_indices(
        canonical
    )
    self.assertIsNotNone(unique_indices)
    assert unique_indices is not None
    # 4 unique DOFs {0, 1, 2, 3}, each appearing twice inside 2 partitions.
    self.assertEqual(gather_indices.shape, (4, 8))
    self.assertEqual(unique_indices.shape, (8,))

    u = np.arange(1, 17, dtype=np.float32).reshape((4, 4))
    u_exchanged = self._run_exchange(
        u, gather_indices, unique_indices, axis_type=axis_type
    )
    # Reference: sum entries sharing the same canonical global DOF.
    dof_sums: dict[int, float] = collections.defaultdict(float)
    for dof, val in zip(
        canonical.ravel().tolist(), u.ravel().tolist(), strict=True
    ):
      dof_sums[dof] += val
    expected = np.vectorize(dof_sums.__getitem__, otypes=[np.float32])(
        canonical
    )
    np.testing.assert_allclose(np.asarray(u_exchanged), expected)

  @parameterized.named_parameters(
      ('auto', sharding.AxisType.Auto),
      ('explicit', sharding.AxisType.Explicit),
  )
  def test_gather_scatter_exchange_no_auto_pcast_and_nan_slot0(
      self, axis_type: sharding.AxisType
  ) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    mesh = make_mesh((_NUM_DEVICES,), ('i',), axis_types=(axis_type,))
    part = sharding.NamedSharding(mesh, sharding.PartitionSpec('i'))
    node_indices = np.array(
        [[0, 1, 2], [9, 2, 4], [10, 4, 6], [11, 6, 8]], dtype=np.int32
    )
    gather_indices, _ = gather_scatter.get_exchange_indices(node_indices)
    # Ranks 1..3 have SENTINEL in gather slot 0 and NaN in unshared u[p, 0].
    u_np = np.array(
        [
            [1.0, 2.0, 3.0],
            [np.nan, 4.0, 5.0],
            [np.nan, 6.0, 7.0],
            [np.nan, 8.0, 9.0],
        ],
        dtype=np.float32,
    )
    elems_np = np.array([[1, 2], [1, -1], [1, 2], [-1, 1]], dtype=np.int32)
    u_sh = device_put_sharded(u_np, part)
    g_sh = device_put_sharded(gather_indices, part)
    e_sh = device_put_sharded(elems_np, part)

    def local_ops(
        u: jax.Array, g: jax.Array, e: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
      gathered = gather_scatter.gather(u, e, fill_value=0.0)
      scattered = gather_scatter.scatter(gathered, e, num_nodes=3)
      exchanged = gather_scatter.exchange(scattered, g, axis_name='i')
      return gathered, exchanged

    with set_test_device_count.disable_auto_pcast(), jax.debug_nans(True):
      fn = jit_distributed(local_ops, mesh, 'i')
      got_g, got_ex = fn(u_sh, g_sh, e_sh)
    self.assertTrue(bool(np.all(np.isfinite(np.asarray(got_g)))))
    self.assertTrue(bool(np.all(np.isfinite(np.asarray(got_ex)))))
    np.testing.assert_allclose(
        np.asarray(got_ex)[0], np.array([0.0, 2.0, 7.0], dtype=np.float32)
    )

    # Out-of-bounds and negative indices drop identically in unmapped & sharded.
    vals = device_put_sharded(
        np.broadcast_to(
            np.array([10.0, 5.0, 20.0, 30.0], dtype=np.float32), (4, 4)
        ),
        part,
    )
    oob_idx = device_put_sharded(
        np.broadcast_to(np.array([-1, 1, 99, -2], dtype=np.int32), (4, 4)), part
    )
    with set_test_device_count.disable_auto_pcast():
      sh_sc = jit_distributed(
          lambda v, idx: gather_scatter.scatter(v, idx, num_nodes=3), mesh, 'i'
      )(vals, oob_idx)
    unmapped_sc = gather_scatter.scatter(
        np.asarray(vals)[0], np.asarray(oob_idx)[0], num_nodes=3
    )
    np.testing.assert_allclose(np.asarray(sh_sc)[0], [0.0, 5.0, 0.0])
    np.testing.assert_allclose(np.asarray(unmapped_sc), [0.0, 5.0, 0.0])

  def test_gather_scatter_adjoint_identity_and_vjp_duality(self) -> None:
    num_nodes = 7
    indices = jnp.array(
        [[0, 2, 2, gather_scatter.SENTINEL], [5, 1, 0, 6]], dtype=jnp.int32
    )
    rng = np.random.default_rng(7)
    u = jnp.asarray(rng.standard_normal(num_nodes))
    v = jnp.asarray(rng.standard_normal(indices.shape))

    lhs = jnp.vdot(gather_scatter.gather(u, indices, fill_value=0.0), v)
    rhs = jnp.vdot(u, gather_scatter.scatter(v, indices, num_nodes=num_nodes))
    tol = 1e-13 if jax.config.jax_enable_x64 else 1e-5
    np.testing.assert_allclose(lhs, rhs, atol=tol)

    # Reverse-mode VJP of gather equals scatter, and VJP of scatter equals
    # zero-filled gather.
    _, gather_vjp = jax.vjp(
        lambda arr: gather_scatter.gather(arr, indices, fill_value=0.0), u
    )
    (adj_v,) = gather_vjp(v)
    np.testing.assert_allclose(
        adj_v,
        gather_scatter.scatter(v, indices, num_nodes=num_nodes),
        atol=tol,
    )
    _, scatter_vjp = jax.vjp(
        lambda arr: gather_scatter.scatter(arr, indices, num_nodes=num_nodes), v
    )
    (adj_u,) = scatter_vjp(u)
    np.testing.assert_allclose(
        adj_u,
        gather_scatter.gather(u, indices, fill_value=0.0),
        atol=tol,
    )

  def test_exchange_symmetry_and_validation_guards(self) -> None:
    node_indices = np.array([0, 1, 2, 0, 3, 1, 0], dtype=np.int32)
    g_idx, u_idx = gather_scatter.get_exchange_indices(node_indices)
    rng = np.random.default_rng(11)
    u = jnp.asarray(rng.standard_normal(len(node_indices)))
    v = jnp.asarray(rng.standard_normal(len(node_indices)))

    qu = gather_scatter.exchange(u, g_idx, unique_indices=u_idx)
    qv = gather_scatter.exchange(v, g_idx, unique_indices=u_idx)
    np.testing.assert_allclose(jnp.vdot(qu, v), jnp.vdot(u, qv), atol=1e-13)

    with self.assertRaisesRegex(ValueError, 'rank-1'):
      gather_scatter.exchange(jnp.ones((2, 2)), g_idx)
    with self.assertRaisesRegex(ValueError, 'SENTINEL'):
      gather_scatter.exchange(u, np.array([len(node_indices)], dtype=np.int32))
    with self.assertRaisesRegex(ValueError, 'non-negative'):
      gather_scatter.exchange(
          u,
          np.array([0, 1], dtype=np.int32),
          unique_indices=np.array([0, -1], dtype=np.int32),
      )
    with self.assertRaisesRegex(ValueError, 'num_partitions'):
      gather_scatter.group_by_partitions(
          np.array([0, 2], dtype=np.int32), num_partitions=2
      )

  def test_unsigned_and_negative_indices_drop_without_wrap_or_truncation(
      self,
  ) -> None:
    u = jnp.array([10.0, 20.0, 30.0, 40.0], dtype=jnp.float64)

    # Large uint32 / uint64 values must be treated as OOB (never wrap to -2 or
    # truncate 2**32 + 1 to 1).
    idx_u32 = jnp.array([0, 2**32 - 2, 2, 2**32 - 1], dtype=jnp.uint32)
    idx_u64 = jnp.array([1, 2**32 + 1, 3, 2**63 + 2], dtype=jnp.uint64)
    np.testing.assert_allclose(
        np.asarray(gather_scatter.gather(u, idx_u32, fill_value=-5.0)),
        [10.0, -5.0, 30.0, -5.0],
    )
    np.testing.assert_allclose(
        np.asarray(gather_scatter.gather(u, idx_u64, fill_value=-5.0)),
        [20.0, -5.0, 40.0, -5.0],
    )
    vals = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float64)
    np.testing.assert_allclose(
        np.asarray(gather_scatter.scatter(vals, idx_u32, num_nodes=4)),
        [1.0, 0.0, 3.0, 0.0],
    )
    np.testing.assert_allclose(
        np.asarray(gather_scatter.scatter(vals, idx_u64, num_nodes=4)),
        [0.0, 1.0, 0.0, 3.0],
    )

    # Narrow uint8 indices where oob_index > 255 must preserve all values.
    u_long = jnp.arange(300, dtype=jnp.float32)
    idx_u8 = jnp.array([0, 128, 255], dtype=jnp.uint8)
    np.testing.assert_allclose(
        np.asarray(gather_scatter.gather(u_long, idx_u8, fill_value=-1.0)),
        [0.0, 128.0, 255.0],
    )

    # Traced exchange with uint32/uint64 OOB indices under disable_auto_pcast.
    mesh = make_mesh((_NUM_DEVICES,), ('i',))
    part = sharding.NamedSharding(mesh, sharding.PartitionSpec('i'))
    u_sh = device_put_sharded(
        np.broadcast_to(np.array([1.0, 2.0, 3.0, 4.0]), (4, 4)), part
    )
    g_u64 = device_put_sharded(
        np.broadcast_to(
            np.array([0, 2**32 + 1, 2**32 - 2], dtype=np.uint64), (4, 3)
        ),
        part,
    )
    with set_test_device_count.disable_auto_pcast():
      ex_u64 = jit_distributed(
          lambda arr, g: gather_scatter.exchange(arr, g, axis_name='i'),
          mesh,
          'i',
      )(u_sh, g_u64)
    # Only index 0 participates (4 devices * 1.0 = 4.0); indices 1, 2 untouched.
    np.testing.assert_allclose(
        np.asarray(ex_u64)[0], [4.0, 2.0, 3.0, 4.0]
    )

    # Negative indices < -1 drop in gather and preserve exact gather/scatter
    # adjointness.
    neg_idx = jnp.array([-3, -2, -1, 0, 2, 4, 99], dtype=jnp.int32)
    np.testing.assert_allclose(
        np.asarray(gather_scatter.gather(u, neg_idx, fill_value=0.0)),
        [0.0, 0.0, 0.0, 10.0, 30.0, 0.0, 0.0],
    )
    v = jnp.arange(1.0, 8.0, dtype=jnp.float64)
    lhs = jnp.vdot(gather_scatter.gather(u, neg_idx, fill_value=0.0), v)
    rhs = jnp.vdot(u, gather_scatter.scatter(v, neg_idx, num_nodes=4))
    np.testing.assert_allclose(lhs, rhs, atol=1e-13)

    # oob_index > 2**31 - 1 raises ValueError under jax_enable_x64=False.
    with jax.enable_x64(False):
      with self.assertRaisesRegex(ValueError, 'representable signed integer'):
        gather_scatter._safe_index_dtype(jnp.dtype(jnp.int32), 2**31)

  def test_host_and_exchange_int32_bounds_and_dense_rank_validation(
      self,
  ) -> None:
    u = jnp.arange(4.0, dtype=jnp.float32)

    # Empty unique_indices with non-empty gather_indices raises shape mismatch.
    with self.assertRaisesRegex(ValueError, 'must match gather_indices shape'):
      gather_scatter.exchange(
          u,
          np.array([0, 1], dtype=np.int32),
          unique_indices=np.empty((0,), dtype=np.int32),
      )
    # Out-of-int32-range unique_indices rejected before casting.
    with self.assertRaisesRegex(ValueError, 'non-negative'):
      gather_scatter.exchange(
          u,
          np.array([0, 1], dtype=np.int32),
          unique_indices=np.array([-(2**32), 0], dtype=np.int64),
      )
    with self.assertRaisesRegex(ValueError, 'fit in int32'):
      gather_scatter.exchange(
          u,
          np.array([0, 1], dtype=np.int32),
          unique_indices=np.array([2**32 + 1, 0], dtype=np.uint64),
      )
    # Sparse/oversized unique_indices rank rejected before allocation.
    with self.assertRaisesRegex(ValueError, 'dense ranks'):
      gather_scatter.exchange(
          u,
          np.array([0, 1], dtype=np.int32),
          unique_indices=np.array([0, 2**31 - 1], dtype=np.int32),
      )

    # Host helpers reject floats, out-of-range int64/uint64, and negative
    # periodic_links.
    with self.assertRaisesRegex(ValueError, 'integer dtype'):
      gather_scatter.get_unique_node_indices(np.array([0.0, 1.0]), None)
    with self.assertRaisesRegex(ValueError, 'fit in int32'):
      gather_scatter.get_exchange_indices(
          np.array([0, 2**32 + 1], dtype=np.int64)
      )
    with self.assertRaisesRegex(ValueError, 'non-negative'):
      gather_scatter.get_unique_node_indices(
          np.array([0, 1, 2], dtype=np.int32),
          periodic_links=np.array([[[-1], [1]]], dtype=np.int32),
      )
    with self.assertRaisesRegex(ValueError, 'fit in int32'):
      gather_scatter.get_local_elements(
          np.array([[0, 2**32 - 1]], dtype=np.int64)
      )
    with self.assertRaisesRegex(ValueError, 'fit in int32'):
      gather_scatter.group_by_partitions(
          np.array([0, 2**32 + 1], dtype=np.int64)
      )


if __name__ == '__main__':
  jax.config.update('jax_enable_x64', True)
  absltest.main()
