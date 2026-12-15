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

"""Tests for jit_distributed and sharding helpers."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import lax
from jax import sharding
import jax.numpy as jnp
import numpy as np
from swirl_fem.communication import set_test_device_count
from swirl_fem.communication import vma
from swirl_fem.communication.jit_distributed import device_put_sharded
from swirl_fem.communication.jit_distributed import jit_distributed
from swirl_fem.communication.jit_distributed import make_mesh

_NUM_DEVICES = 4


def setUpModule() -> None:
  set_test_device_count.set_host_platform_device_count(_NUM_DEVICES)


def _mesh(
    axis_type: sharding.AxisType = sharding.AxisType.Auto,
    axis_name: str | int = 'i',
) -> sharding.Mesh:
  return make_mesh(
      (_NUM_DEVICES,),
      (axis_name,),
      axis_types=(axis_type,),
  )


class JitDistributedTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('auto', sharding.AxisType.Auto),
      ('explicit', sharding.AxisType.Explicit),
  )
  def test_basic_and_output_sharding(
      self, axis_type: sharding.AxisType
  ) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    mesh = _mesh(axis_type)
    f = jit_distributed(lambda x: x - lax.psum(x, 'i'), mesh, 'i')
    x = np.arange(_NUM_DEVICES * 4, dtype=np.int32).reshape(_NUM_DEVICES, 4)
    out = f(x)
    expected_sharding = sharding.NamedSharding(
        mesh, sharding.PartitionSpec('i')
    )
    self.assertTrue(out.sharding.is_equivalent_to(expected_sharding, out.ndim))
    np.testing.assert_array_equal(x - np.sum(x, axis=0), np.asarray(out))

  @parameterized.named_parameters(
      ('auto', sharding.AxisType.Auto),
      ('explicit', sharding.AxisType.Explicit),
  )
  def test_zero_argument_function(self, axis_type: sharding.AxisType) -> None:
    mesh = _mesh(axis_type)
    f = jit_distributed(lambda: lax.axis_index('i'), mesh, 'i')
    out = f()
    expected_sharding = sharding.NamedSharding(
        mesh, sharding.PartitionSpec('i')
    )
    self.assertTrue(out.sharding.is_equivalent_to(expected_sharding, out.ndim))
    np.testing.assert_array_equal(np.arange(_NUM_DEVICES), np.asarray(out))

  def test_keyword_only_static_arg(self) -> None:
    def local(x: jax.Array, *, scale: int) -> jax.Array:
      total = vma.ensure_matching_vma(scale * lax.psum(x, 'i'), x)
      return x - total

    f = jit_distributed(local, _mesh(), 'i')
    x = np.arange(_NUM_DEVICES * 4, dtype=np.int32).reshape(_NUM_DEVICES, 4)
    np.testing.assert_array_equal(x - 2 * np.sum(x, axis=0), f(x, scale=2))

  def test_positional_static_argnames_preserves_order(self) -> None:
    def local(x: jax.Array, scale: int, y: jax.Array) -> jax.Array:
      scale_v = vma.ensure_matching_vma(jnp.asarray(scale, dtype=x.dtype), x)
      return scale_v * x + vma.ensure_matching_vma(lax.psum(y, 'i'), x)

    f = jit_distributed(local, _mesh(), 'i', static_argnames=('scale',))
    x = np.arange(_NUM_DEVICES * 3, dtype=np.float64).reshape(_NUM_DEVICES, 3)
    y = np.ones((_NUM_DEVICES, 3), dtype=np.float64)
    np.testing.assert_allclose(3.0 * x + np.sum(y, axis=0), f(x, 3, y))
    np.testing.assert_allclose(5.0 * x + np.sum(y, axis=0), f(x, 5, y=y))

  @parameterized.named_parameters(
      ('auto', sharding.AxisType.Auto),
      ('explicit', sharding.AxisType.Explicit),
  )
  def test_replicated_in_and_out_specs_with_check_vma(
      self, axis_type: sharding.AxisType
  ) -> None:
    mesh = _mesh(axis_type)
    part = sharding.PartitionSpec('i')
    rep = sharding.PartitionSpec()

    def local(x: jax.Array, shift: jax.Array) -> tuple[jax.Array, jax.Array]:
      total = lax.psum(jnp.sum(x), 'i')
      return x + vma.ensure_matching_vma(shift, x), total

    f = jit_distributed(
        local,
        mesh,
        'i',
        in_specs=(part, rep),
        out_specs=(part, rep),
    )
    x = np.arange(_NUM_DEVICES * 2, dtype=np.float64).reshape(_NUM_DEVICES, 2)
    y, total = f(x, np.float64(2.5))
    self.assertTrue(
        y.sharding.is_equivalent_to(sharding.NamedSharding(mesh, part), y.ndim)
    )
    self.assertTrue(
        total.sharding.is_equivalent_to(
            sharding.NamedSharding(mesh, rep), total.ndim
        )
    )
    self.assertEqual(total.shape, ())
    np.testing.assert_allclose(np.asarray(y), x + 2.5)
    np.testing.assert_allclose(float(total), np.sum(x))

  def test_check_vma_rejects_unreplicated_scalar_output(self) -> None:
    mesh = _mesh()
    f = jit_distributed(
        lambda: lax.axis_index('i'),
        mesh,
        'i',
        out_specs=sharding.PartitionSpec(),
    )
    with self.assertRaisesRegex(ValueError, 'out_specs'):
      f()

  def test_donate_argnames(self) -> None:
    mesh = _mesh()
    part_sharding = sharding.NamedSharding(mesh, sharding.PartitionSpec('i'))

    def local(x: jax.Array, y: jax.Array) -> jax.Array:
      return x + vma.ensure_matching_vma(lax.psum(y, 'i'), x)

    f = jit_distributed(local, mesh, 'i', donate_argnames=('x',))
    x = device_put_sharded(
        np.arange(_NUM_DEVICES * 2, dtype=np.float32).reshape(_NUM_DEVICES, 2),
        part_sharding,
    )
    y = device_put_sharded(
        np.ones((_NUM_DEVICES, 2), dtype=np.float32), part_sharding
    )
    expected = np.asarray(x) + np.sum(np.asarray(y), axis=0)
    out = f(x, y)
    np.testing.assert_allclose(out, expected)
    if not jax.config.jax_debug_nans:
      self.assertTrue(x.is_deleted())
    self.assertFalse(y.is_deleted())

  @parameterized.named_parameters(
      ('auto', sharding.AxisType.Auto),
      ('explicit', sharding.AxisType.Explicit),
  )
  def test_2d_mesh_leaves_batch_axis_composable(
      self, axis_type: sharding.AxisType
  ) -> None:
    mesh = make_mesh(
        (2, 2), ('batch', 'domain'), axis_types=(axis_type, axis_type)
    )
    spec = sharding.PartitionSpec('batch', 'domain')

    def local(x: jax.Array) -> jax.Array:
      # `x` has shape (batch, 3); only `domain` is unmapped.
      return x + vma.ensure_matching_vma(lax.psum(x, 'domain'), x)

    f = jit_distributed(local, mesh, 'domain', in_specs=spec, out_specs=spec)
    x = np.arange(2 * 2 * 3, dtype=np.float64).reshape(2, 2, 3)
    out = f(x)
    self.assertEqual(out.shape, (2, 2, 3))
    self.assertTrue(
        out.sharding.is_equivalent_to(
            sharding.NamedSharding(mesh, spec), out.ndim
        )
    )
    np.testing.assert_allclose(out, x + np.sum(x, axis=1, keepdims=True))

    compound = sharding.PartitionSpec(('batch', 'domain'))
    with self.assertRaisesRegex(ValueError, 'Compound axis tuple'):
      jit_distributed(
          lambda z: z, mesh, 'domain', in_specs=compound, out_specs=compound
      )

  def test_reverse_mode_autodiff_with_check_vma(self) -> None:
    mesh = _mesh()
    part = sharding.PartitionSpec('i')
    rep = sharding.PartitionSpec()

    def local_energy(x: jax.Array) -> jax.Array:
      mean = vma.ensure_matching_vma(
          lax.psum(x, 'i') / jnp.asarray(_NUM_DEVICES, dtype=x.dtype), x
      )
      diff = x - mean
      return lax.psum(jnp.sum(diff * diff), 'i')

    energy = jit_distributed(local_energy, mesh, 'i', out_specs=rep)
    x = device_put_sharded(
        np.linspace(-1.0, 2.0, _NUM_DEVICES * 3).reshape(_NUM_DEVICES, 3),
        sharding.NamedSharding(mesh, part),
    )
    grad_x = jax.grad(energy)(x)
    expected = 2.0 * (np.asarray(x) - np.mean(np.asarray(x), axis=0))
    np.testing.assert_allclose(grad_x, expected, atol=1e-12)

  def test_device_put_sharded_handles_empty_dim_and_non_str_axis(self) -> None:
    mesh = _mesh(axis_name=0)
    target = sharding.NamedSharding(mesh, sharding.PartitionSpec(0))
    empty = device_put_sharded(
        np.empty((_NUM_DEVICES, 0), dtype=np.int32), target
    )
    self.assertEqual(empty.shape, (_NUM_DEVICES, 0))
    self.assertEqual(empty.dtype, jnp.int32)
    self.assertTrue(empty.sharding.is_equivalent_to(target, empty.ndim))

  def test_validation_errors(self) -> None:
    mesh = _mesh()
    with self.assertRaisesRegex(ValueError, 'not found in mesh'):
      jit_distributed(lambda x: x, mesh, 'missing')
    with self.assertRaisesRegex(ValueError, 'static_argnames'):
      jit_distributed(lambda x: x, mesh, 'i', static_argnames=('unknown',))
    with self.assertRaisesRegex(ValueError, 'both static_argnames'):
      jit_distributed(
          lambda x: x,
          mesh,
          'i',
          static_argnames=('x',),
          donate_argnames=('x',),
      )
    f = jit_distributed(lambda x: x, mesh, 'i')
    with self.assertRaisesRegex(ValueError, 'size'):
      f(np.zeros((_NUM_DEVICES + 1, 2)))

  @parameterized.named_parameters(
      ('auto', sharding.AxisType.Auto),
      ('explicit', sharding.AxisType.Explicit),
  )
  def test_abstract_mesh_set_mesh_and_grad(
      self, axis_type: sharding.AxisType
  ) -> None:
    concrete = _mesh(axis_type)
    abstract = concrete.abstract_mesh
    part = sharding.PartitionSpec('i')
    rep = sharding.PartitionSpec()

    def local(x: jax.Array, scale: jax.Array) -> tuple[jax.Array, jax.Array]:
      s = vma.ensure_matching_vma(scale, x)
      y = s * x
      return y, lax.psum(jnp.sum(y), 'i')

    compiled = jit_distributed(
        local, abstract, 'i', in_specs=(part, rep), out_specs=(part, rep)
    )
    x = device_put_sharded(
        np.arange(_NUM_DEVICES * 2, dtype=np.float32).reshape(_NUM_DEVICES, 2),
        sharding.NamedSharding(concrete, part),
    )
    scale = device_put_sharded(
        np.float32(3.0), sharding.NamedSharding(concrete, rep)
    )
    with set_test_device_count.disable_auto_pcast(), jax.set_mesh(concrete):
      y, total = compiled(x, scale)
      grad_x, grad_scale = jax.grad(
          lambda arr, s: jax.jit(compiled)(arr, s)[1], argnums=(0, 1)
      )(x, scale)
    np.testing.assert_allclose(np.asarray(y), 3.0 * np.asarray(x))
    np.testing.assert_allclose(float(total), 3.0 * float(np.sum(np.asarray(x))))
    np.testing.assert_allclose(
        np.asarray(grad_x), np.full_like(np.asarray(x), 3.0)
    )
    np.testing.assert_allclose(float(grad_scale), float(np.sum(np.asarray(x))))

  def test_var_keyword_mapping_in_specs_and_vma_helpers(self) -> None:
    mesh = make_mesh((2, 2), ('b', 'd'))
    rep = sharding.PartitionSpec()

    def local(x: jax.Array, **kwargs: jax.Array) -> jax.Array:
      out = x + vma.ensure_matching_vma(kwargs['bias'], x)
      return out * kwargs['gain']

    fn = jit_distributed(
        local,
        mesh,
        'd',
        in_specs={'bias': rep},
        static_argnames=(),
    )
    x = np.array([[1.0, 2.0], [3.0, 4.0]])
    gain = np.array([[2.0, 2.0], [0.5, 0.5]])
    got = fn(x, bias=np.float64(10.0), gain=gain)
    np.testing.assert_allclose(np.asarray(got), (x + 10.0) * gain)

    # Static kwargs in `in_specs` and unknown keys without `**kwargs` fail.
    with self.assertRaisesRegex(ValueError, 'Static argument'):
      jit_distributed(
          local, mesh, 'd', in_specs={'flag': rep}, static_argnames=('flag',)
      )
    with self.assertRaisesRegex(ValueError, 'Unknown argument'):
      jit_distributed(lambda a: a, mesh, 'd', in_specs={'extra': rep})

    # Verify VMA helpers outside and inside a 2D manual shard_map.
    self.assertEqual(vma.varying_axes(1.0), frozenset())
    self.assertEqual(vma.union_varying_axes({'a': jnp.ones(2)}), frozenset())

    def check_2d(a: jax.Array, b: jax.Array) -> jax.Array:
      self.assertEqual(vma.varying_axes(a), frozenset({'b'}))
      self.assertEqual(vma.varying_axes(b), frozenset({'d'}))
      both = vma.union_varying_axes(a, {'b': b})
      self.assertEqual(both, frozenset({'b', 'd'}))
      with set_test_device_count.disable_auto_pcast():
        c = vma.ensure_varying(jnp.ones((), dtype=a.dtype), ('b',))
        self.assertEqual(vma.varying_axes(c), frozenset({'b'}))
        return vma.ensure_varying(a + c, both) + vma.ensure_varying(b, both)

    xb = device_put_sharded(
        np.array([1.0, 2.0]),
        sharding.NamedSharding(mesh, sharding.PartitionSpec('b')),
    )
    xd = device_put_sharded(
        np.array([[10.0, 20.0]]),
        sharding.NamedSharding(mesh, sharding.PartitionSpec(None, 'd')),
    )
    res = jax.shard_map(
        check_2d,
        mesh=mesh,
        in_specs=(
            sharding.PartitionSpec('b'),
            sharding.PartitionSpec(None, 'd'),
        ),
        out_specs=sharding.PartitionSpec('b', 'd'),
        check_vma=True,
    )(xb, xd)
    np.testing.assert_allclose(
        np.asarray(res), np.array([[12.0, 22.0], [13.0, 23.0]])
    )

    # `slice_prefix_1d` handles 0, k, N, and clamped > N under `auto_pcast`.
    with self.assertRaises(ValueError):
      vma.slice_prefix_1d(jnp.ones((3,)), -1)
    m4 = make_mesh((_NUM_DEVICES,), ('i',))
    with set_test_device_count.disable_auto_pcast():
      grad_slice = jit_distributed(
          jax.grad(
              lambda v: jax.lax.psum(
                  jnp.sum(vma.slice_prefix_1d(v, 0))
                  + jnp.sum(vma.slice_prefix_1d(v, 2))
                  + jnp.sum(vma.slice_prefix_1d(v, 9)),
                  axis_name='i',
              )
          ),
          m4,
          'i',
      )
      gs = grad_slice(np.ones((_NUM_DEVICES, 3), dtype=np.float32))
    np.testing.assert_allclose(
        np.asarray(gs), np.broadcast_to([2.0, 2.0, 1.0], (_NUM_DEVICES, 3))
    )

    # Traced `device_put_sharded` works on Auto, Explicit, and hybrid meshes.
    with jax.set_mesh(mesh):
      traced_out = jax.jit(
          lambda a: device_put_sharded(
              a,
              sharding.NamedSharding(
                  mesh.abstract_mesh, sharding.PartitionSpec('b')
              ),
          )
      )(xb)
    np.testing.assert_allclose(np.asarray(traced_out), [1.0, 2.0])

    # Hybrid (Explicit, Auto) mesh splits reshard and with_sharding_constraint.
    hybrid_mesh = make_mesh(
        (2, 2),
        ('b', 'd'),
        axis_types=(sharding.AxisType.Explicit, sharding.AxisType.Auto),
    )
    x_2d = device_put_sharded(
        np.arange(4.0, dtype=np.float32).reshape(2, 2),
        sharding.NamedSharding(hybrid_mesh, sharding.PartitionSpec('b', 'd')),
    )
    with jax.set_mesh(hybrid_mesh):
      hybrid_out = jax.jit(
          lambda a: device_put_sharded(
              a,
              sharding.NamedSharding(
                  hybrid_mesh, sharding.PartitionSpec('b', 'd')
              ),
          )
      )(x_2d)
    np.testing.assert_allclose(
        np.asarray(hybrid_out), np.arange(4.0, dtype=np.float32).reshape(2, 2)
    )

    # `vma.safe_where`, `vma.mask_zeros`, and `vma.slice_prefix` support JVP
    # and 2nd-order AD under `auto_pcast(False)`.
    with set_test_device_count.disable_auto_pcast():

      def _vma_fn(v: jax.Array) -> jax.Array:
        zero = vma.ensure_matching_vma(jnp.zeros((), dtype=v.dtype), v)
        mask = v > zero
        sel = vma.safe_where(mask, v * v, -v)
        masked = vma.mask_zeros(mask, sel)
        pref = vma.slice_prefix(masked, 2)
        return jax.lax.psum(jnp.sum(pref), axis_name='i')

      jvp_fn = jit_distributed(
          lambda v, dv: jax.jvp(_vma_fn, (v,), (dv,))[1],
          m4,
          'i',
          out_specs=sharding.PartitionSpec(),
      )
      v_in = np.broadcast_to(
          np.array([2.0, -1.0, 5.0], dtype=np.float32), (_NUM_DEVICES, 3)
      )
      dv_in = np.ones((_NUM_DEVICES, 3), dtype=np.float32)
      # Active entry is v[0]=2.0 -> d(v^2)/dv = 4.0 per shard.
      np.testing.assert_allclose(
          float(jvp_fn(v_in, dv_in)), 4.0 * _NUM_DEVICES, rtol=1e-5
      )

    # Compound `(Auto, Explicit)` and `(Explicit, Auto)` specs preserve exact
    # shard placement for both `P(('b', 'd'))` and `P(('d', 'b'))`.
    for axis_types in (
        (sharding.AxisType.Auto, sharding.AxisType.Explicit),
        (sharding.AxisType.Explicit, sharding.AxisType.Auto),
    ):
      hyb_m = make_mesh((2, 2), ('b', 'd'), axis_types=axis_types)
      x_4x4 = jnp.arange(16, dtype=jnp.float32).reshape(4, 4)
      for compound_spec in (
          sharding.PartitionSpec(('b', 'd')),
          sharding.PartitionSpec(('d', 'b')),
      ):
        target_sh = sharding.NamedSharding(hyb_m, compound_spec)
        out_sh = jax.jit(lambda a, s=target_sh: device_put_sharded(a, s))(x_4x4)
        self.assertTrue(
            out_sh.sharding.is_equivalent_to(target_sh, out_sh.ndim)
        )
        ref_sh = jax.device_put(x_4x4, target_sh)
        for s1, s2 in zip(
            out_sh.addressable_shards, ref_sh.addressable_shards, strict=True
        ):
          self.assertEqual(s1.device, s2.device)
          np.testing.assert_array_equal(
              np.asarray(s1.data), np.asarray(s2.data)
          )

  def test_make_mesh_validation_and_edge_cases(self) -> None:
    with self.assertRaisesRegex(ValueError, 'same length'):
      make_mesh((2, 2), ('i',))
    with self.assertRaisesRegex(ValueError, 'positive'):
      make_mesh((0,), ('i',))
    with self.assertRaisesRegex(ValueError, 'distinct'):
      make_mesh((2, 2), ('i', 'i'))
    with self.assertRaisesRegex(ValueError, 'axis_types'):
      make_mesh((2,), ('i',), axis_types=(sharding.AxisType.Auto,) * 2)
    with self.assertRaisesRegex(ValueError, 'requires'):
      make_mesh((jax.device_count() + 1,), ('i',))

    # Empty mesh and explicit device subset.
    empty_mesh = make_mesh((), ())
    self.assertEqual(empty_mesh.axis_names, ())
    sub_mesh = make_mesh((2,), ('i',), devices=jax.devices()[:2])
    self.assertEqual(sub_mesh.shape, {'i': 2})

  def test_pytree_specs_variadic_args_and_error_guards(self) -> None:
    mesh = _mesh()
    part = sharding.PartitionSpec('i')
    rep = sharding.PartitionSpec()

    # PyTree prefix in_specs and out_specs.
    def local_tree(
        state: dict[str, jax.Array],
    ) -> dict[str, jax.Array]:
      s = vma.ensure_matching_vma(state['scale'], state['x'])
      return {'y': state['x'] * s, 'total': lax.psum(jnp.sum(state['x']), 'i')}

    f_tree = jit_distributed(
        local_tree,
        mesh,
        'i',
        in_specs=({'x': part, 'scale': rep},),
        out_specs={'y': part, 'total': rep},
    )
    x = np.arange(_NUM_DEVICES * 2, dtype=np.float64).reshape(_NUM_DEVICES, 2)
    res = f_tree({'x': x, 'scale': np.float64(3.0)})
    np.testing.assert_allclose(np.asarray(res['y']), 3.0 * x)
    np.testing.assert_allclose(float(res['total']), np.sum(x))

    # VAR_POSITIONAL (*args) forwarding and non-static keyword-only arg.
    def local_varargs(*args: jax.Array, bias: jax.Array) -> jax.Array:
      return args[0] + args[1] + vma.ensure_matching_vma(bias, args[0])

    f_varargs = jit_distributed(
        local_varargs,
        mesh,
        'i',
        in_specs={'bias': rep},
        static_argnames=(),
    )
    bias = device_put_sharded(
        np.float64(1.0), sharding.NamedSharding(mesh, rep)
    )
    np.testing.assert_allclose(
        np.asarray(f_varargs(x, x, bias=bias)), 2.0 * x + 1.0
    )

    # Error branches: bad in_specs type/len, duplicate axis, variadic static,
    # bad donate_argnames, rank-too-low input/output, and out_specs rank.
    with self.assertRaises(TypeError):
      jit_distributed(lambda a: a, mesh, 'i', in_specs=[part])
    with self.assertRaisesRegex(ValueError, 'in_specs has length'):
      jit_distributed(lambda a: a, mesh, 'i', in_specs=(part, part))
    with self.assertRaisesRegex(ValueError, 'appears multiple times'):
      jit_distributed(
          lambda a: a, mesh, 'i', out_specs=sharding.PartitionSpec('i', 'i')
      )
    with self.assertRaisesRegex(ValueError, 'variadic parameter'):
      jit_distributed(lambda *xs: xs[0], mesh, 'i', static_argnames=('xs',))
    with self.assertRaisesRegex(ValueError, 'donate_argnames'):
      jit_distributed(lambda a: a, mesh, 'i', donate_argnames=('missing',))

    f_id = jit_distributed(lambda a: a, mesh, 'i')
    with self.assertRaisesRegex(ValueError, 'cannot map dimension'):
      f_id(np.float64(1.0))

    f_bad_out = jit_distributed(
        lambda a: jnp.zeros((), dtype=a.dtype),
        mesh,
        'i',
        out_specs=sharding.PartitionSpec(None, 'i'),
    )
    with self.assertRaisesRegex(ValueError, 'cannot insert mapped dimension'):
      f_bad_out(x)

    f_bad_rank = jit_distributed(
        lambda a: jnp.zeros((), dtype=a.dtype),
        mesh,
        'i',
        out_specs=sharding.PartitionSpec(None, None),
    )
    with self.assertRaisesRegex(ValueError, 'exceeding output shape'):
      f_bad_rank(x)

  def test_device_put_sharded_pytree_fast_path_and_validation(self) -> None:
    mesh = make_mesh(
        (2, 2),
        ('b', 'd'),
        axis_types=(sharding.AxisType.Explicit, sharding.AxisType.Auto),
    )
    spec = sharding.PartitionSpec('b', sharding.PartitionSpec.UNCONSTRAINED)
    target = sharding.NamedSharding(mesh, spec)

    tree = {'a': np.arange(4, dtype=np.float32).reshape(2, 2), 'empty': None}
    placed = device_put_sharded(tree, target)
    self.assertIsNone(placed['empty'])
    self.assertTrue(
        placed['a'].sharding.is_equivalent_to(target, placed['a'].ndim)
    )
    # Already-sharded concrete array returns the same object without re-put.
    placed_again = device_put_sharded(placed['a'], target)
    self.assertIs(placed_again, placed['a'])

    with self.assertRaisesRegex(ValueError, 'not divisible'):
      device_put_sharded(
          np.zeros((3, 2), dtype=np.float32),
          sharding.NamedSharding(mesh, sharding.PartitionSpec('b')),
      )
    with self.assertRaisesRegex(ValueError, 'exceeding array shape'):
      device_put_sharded(
          np.zeros((2,), dtype=np.float32),
          sharding.NamedSharding(mesh, sharding.PartitionSpec('b', 'd')),
      )
    with self.assertRaisesRegex(ValueError, 'not found in mesh'):
      device_put_sharded(
          np.zeros((2, 2), dtype=np.float32),
          sharding.NamedSharding(mesh, sharding.PartitionSpec('unknown')),
      )
    with self.assertRaisesRegex(ValueError, 'not found in mesh'):
      device_put_sharded(
          np.zeros((2, 2), dtype=np.float32),
          sharding.NamedSharding(
              mesh, sharding.PartitionSpec(('b', 'unknown'))
          ),
      )

    # Unknown axis in out_specs on a hybrid AbstractMesh raises ValueError.
    bad_hyb_fn = jit_distributed(
        lambda a: a,
        mesh.abstract_mesh,
        'b',
        in_specs=sharding.PartitionSpec('b'),
        out_specs=sharding.PartitionSpec('b', 'unknown'),
    )
    with jax.set_mesh(mesh), self.assertRaisesRegex(
        ValueError, 'not found in mesh'
    ):
      bad_hyb_fn(np.zeros((2, 2), dtype=np.float32))

    # Traced hybrid mesh with None and UNCONSTRAINED entries.
    none_unconstrained = sharding.NamedSharding(
        mesh, sharding.PartitionSpec(None, sharding.PartitionSpec.UNCONSTRAINED)
    )
    x_2x2 = jnp.arange(4, dtype=jnp.float32).reshape(2, 2)
    with jax.set_mesh(mesh):
      traced_nu = jax.jit(lambda a: device_put_sharded(a, none_unconstrained))(
          x_2x2
      )
    np.testing.assert_array_equal(np.asarray(traced_nu), np.asarray(x_2x2))

    # Hybrid AbstractMesh with Auto before Explicit preserves shard ordering
    # when a matching mesh context is active, and raises otherwise.
    abs_auto_exp = sharding.NamedSharding(
        mesh.abstract_mesh, sharding.PartitionSpec(('d', 'b'))
    )
    x_4x4 = jnp.arange(16, dtype=jnp.float32).reshape(4, 4)
    with self.assertRaisesRegex(ValueError, 'active matching'):
      jax.jit(lambda a: device_put_sharded(a, abs_auto_exp))(x_4x4)
    with jax.set_mesh(mesh):
      out_abs_eager = device_put_sharded(x_4x4, abs_auto_exp)
      out_abs_jit = jax.jit(lambda a: device_put_sharded(a, abs_auto_exp))(
          x_4x4
      )
    ref_abs = jax.device_put(
        x_4x4, sharding.NamedSharding(mesh, sharding.PartitionSpec(('d', 'b')))
    )
    for out_abs in (out_abs_eager, out_abs_jit):
      for s1, s2 in zip(
          out_abs.addressable_shards, ref_abs.addressable_shards, strict=True
      ):
        self.assertEqual(s1.device, s2.device)
        np.testing.assert_array_equal(np.asarray(s1.data), np.asarray(s2.data))

    # Eager AbstractMesh placement handles host NumPy arrays on Auto meshes
    # via the active concrete mesh, and rejects mismatched/missing mesh context.
    auto_mesh = _mesh(sharding.AxisType.Auto)
    abs_auto_target = sharding.NamedSharding(
        auto_mesh.abstract_mesh, sharding.PartitionSpec('i')
    )
    np_vec = np.arange(_NUM_DEVICES * 2, dtype=np.float32).reshape(
        _NUM_DEVICES, 2
    )
    with self.assertRaisesRegex(ValueError, 'active matching'):
      device_put_sharded(np_vec, abs_auto_target)
    with jax.set_mesh(auto_mesh):
      placed_auto = device_put_sharded(np_vec, abs_auto_target)
    self.assertTrue(placed_auto.committed)
    self.assertIsInstance(placed_auto.sharding, sharding.NamedSharding)
    np.testing.assert_array_equal(np.asarray(placed_auto), np_vec)

    # _put_leaf fast path does not skip device_put when mesh axis_types differ.
    exp_mesh = _mesh(sharding.AxisType.Explicit)
    exp_target = sharding.NamedSharding(exp_mesh, sharding.PartitionSpec('i'))
    re_placed = device_put_sharded(placed_auto, exp_target)
    self.assertEqual(re_placed.sharding.mesh, exp_mesh)
    self.assertTrue(re_placed.committed)

    # Multi-axis AbstractMesh enforces non-mapped axis constraints on out_specs.
    for axis_type in (sharding.AxisType.Auto, sharding.AxisType.Explicit):
      m2d = make_mesh((2, 2), ('b', 'd'), axis_types=(axis_type, axis_type))
      abs2d = m2d.abstract_mesh
      bd_spec = sharding.PartitionSpec('b', 'd')
      fn_2d = jit_distributed(
          lambda x: x + jnp.ones_like(x),
          abs2d,
          'd',
          in_specs=bd_spec,
          out_specs=bd_spec,
      )
      x_rep_2d = device_put_sharded(
          np.arange(8, dtype=np.float32).reshape(2, 2, 2),
          sharding.NamedSharding(m2d, sharding.PartitionSpec()),
      )
      with jax.set_mesh(m2d):
        out_2d = fn_2d(x_rep_2d)
      self.assertTrue(
          out_2d.sharding.is_equivalent_to(
              sharding.NamedSharding(m2d, bd_spec), out_2d.ndim
          )
      )
      np.testing.assert_allclose(
          np.asarray(out_2d), np.asarray(x_rep_2d) + 1.0
      )

  def test_concrete_auto_mesh_reshards_mismatched_committed_inputs(
      self,
  ) -> None:
    mesh = _mesh(sharding.AxisType.Auto)
    part = sharding.PartitionSpec('i')
    rep = sharding.PartitionSpec()

    # Producer returning a committed replicated P() array.
    make_rep = jit_distributed(
        lambda x: lax.psum(x, 'i'), mesh, 'i', in_specs=part, out_specs=rep
    )
    # Consumer expecting a partitioned P('i') array on concrete AxisType.Auto.
    consume_part = jit_distributed(
        lambda x: x + lax.axis_index('i').astype(x.dtype),
        mesh,
        'i',
        in_specs=part,
        out_specs=part,
    )

    x_np = np.arange(_NUM_DEVICES * 2, dtype=np.float32).reshape(
        _NUM_DEVICES, 2
    )
    # 1. Committed single-device jax.Array passed into P('i') input.
    x_single_dev = jax.device_put(x_np, jax.devices()[0])
    out_from_single = consume_part(x_single_dev)
    expected = x_np + np.arange(_NUM_DEVICES, dtype=np.float32)[:, None]
    np.testing.assert_allclose(np.asarray(out_from_single), expected)
    self.assertTrue(
        out_from_single.sharding.is_equivalent_to(
            sharding.NamedSharding(mesh, part), out_from_single.ndim
        )
    )

    # 2. Committed replicated P() output from another jit_distributed call
    #    passed into a P('i') input.
    seed = np.ones((_NUM_DEVICES, _NUM_DEVICES, 2), dtype=np.float32)
    x_rep = make_rep(seed)
    self.assertTrue(
        x_rep.sharding.is_equivalent_to(
            sharding.NamedSharding(mesh, rep), x_rep.ndim
        )
    )
    out_from_rep = consume_part(x_rep)
    expected_rep = (
        np.full((_NUM_DEVICES, 2), float(_NUM_DEVICES), dtype=np.float32)
        + np.arange(_NUM_DEVICES, dtype=np.float32)[:, None]
    )
    np.testing.assert_allclose(np.asarray(out_from_rep), expected_rep)

    # 3. Host NumPy input and outer-jit traced input on concrete AxisType.Auto.
    np.testing.assert_allclose(np.asarray(consume_part(x_np)), expected)
    np.testing.assert_allclose(
        np.asarray(jax.jit(consume_part)(x_rep)), expected_rep
    )

    # 4. Abstract AxisType.Auto mesh under an active concrete `jax.set_mesh`
    #    also places committed single-device, mismatched replicated, and host
    #    NumPy inputs onto the concrete mesh via `_put_leaf`.
    consume_abs = jit_distributed(
        lambda x: x + lax.axis_index('i').astype(x.dtype),
        mesh.abstract_mesh,
        'i',
        in_specs=part,
        out_specs=part,
    )
    with jax.set_mesh(mesh):
      out_abs_single = consume_abs(x_single_dev)
      out_abs_rep = consume_abs(x_rep)
      out_abs_np = consume_abs(x_np)
    np.testing.assert_allclose(np.asarray(out_abs_single), expected)
    np.testing.assert_allclose(np.asarray(out_abs_rep), expected_rep)
    np.testing.assert_allclose(np.asarray(out_abs_np), expected)
    self.assertTrue(
        out_abs_single.sharding.is_equivalent_to(
            sharding.NamedSharding(mesh, part), out_abs_single.ndim
        )
    )

  @parameterized.named_parameters(
      ('auto', sharding.AxisType.Auto),
      ('explicit', sharding.AxisType.Explicit),
  )
  def test_jvp_vjp_and_hvp_fd_parity_no_auto_pcast(
      self, axis_type: sharding.AxisType
  ) -> None:
    mesh = _mesh(axis_type)
    part = sharding.PartitionSpec('i')
    rep = sharding.PartitionSpec()

    def local_loss(x: jax.Array, alpha: jax.Array) -> jax.Array:
      a = vma.ensure_matching_vma(alpha, x)
      mean = vma.ensure_matching_vma(
          lax.psum(x, 'i') / jnp.asarray(_NUM_DEVICES, dtype=x.dtype), x
      )
      diff = x - a * mean
      return lax.psum(jnp.sum(diff * diff * diff * diff), 'i')

    loss_fn = jit_distributed(
        local_loss, mesh, 'i', in_specs=(part, rep), out_specs=rep
    )
    x = device_put_sharded(
        np.linspace(-1.0, 2.0, _NUM_DEVICES * 3, dtype=np.float64).reshape(
            _NUM_DEVICES, 3
        ),
        sharding.NamedSharding(mesh, part),
    )
    dx = device_put_sharded(
        np.linspace(0.5, 1.5, _NUM_DEVICES * 3, dtype=np.float64).reshape(
            _NUM_DEVICES, 3
        ),
        sharding.NamedSharding(mesh, part),
    )
    alpha = device_put_sharded(
        np.float64(0.75), sharding.NamedSharding(mesh, rep)
    )

    with (
        jax.enable_x64(True),
        set_test_device_count.disable_auto_pcast(),
        jax.numpy_dtype_promotion('strict'),
        jax.set_mesh(mesh),
    ):
      _, jvp_val = jax.jvp(lambda z: loss_fn(z, alpha), (x,), (dx,))
      grad_x = jax.grad(lambda z: loss_fn(z, alpha))(x)
      _, hvp_x = jax.jvp(jax.grad(lambda z: loss_fn(z, alpha)), (x,), (dx,))
      eps = 1e-6
      fd_jvp = (
          float(loss_fn(x + eps * dx, alpha))
          - float(loss_fn(x - eps * dx, alpha))
      ) / (2.0 * eps)
      fd_hvp = (
          np.asarray(jax.grad(lambda z: loss_fn(z, alpha))(x + eps * dx))
          - np.asarray(jax.grad(lambda z: loss_fn(z, alpha))(x - eps * dx))
      ) / (2.0 * eps)

    np.testing.assert_allclose(float(jvp_val), fd_jvp, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        float(jnp.sum(grad_x * dx)), float(jvp_val), rtol=1e-12
    )
    np.testing.assert_allclose(np.asarray(hvp_x), fd_hvp, rtol=1e-5, atol=1e-5)


if __name__ == '__main__':
  jax.config.update('jax_enable_x64', True)
  absltest.main()
