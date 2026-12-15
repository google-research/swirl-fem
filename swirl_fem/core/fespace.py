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

"""Finite element spaces, nodal q-functions, and variational forms."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import dataclasses
import enum
from typing import Any, Protocol, Self, TypeAlias

import jax
from jax import lax
from jax import sharding
from jax import vmap
from jax.custom_batching import custom_vmap
import jax.numpy as jnp
from swirl_fem.communication import vma
from swirl_fem.core.interpolation import BarycentricInterpolator
from swirl_fem.core.interpolation import Quadrature1D
from swirl_fem.core.mesh import Mesh


@enum.unique
class BCType(enum.Enum):
  """Canonical boundary condition types shared across Swirl-FEM PDE solvers."""

  DIRICHLET = 'dirichlet'
  NEUMANN = 'neumann'


class QFunction(Protocol):
  """Callable mapping physical coordinates ``x`` in R^d to tensor values.

  A q-function on a ``Mesh`` with ambient dimension ``ndim`` evaluates either
  directly on coordinates ``x`` (an analytic JAX function) or via batched nodal
  interpolation inside a ``FiniteElementSpace`` (see ``NodalQFunction``).
  Inspired by the q-function abstraction in libCEED [1].

  References:
    [1] Barra, V., Brown, J., Thompson, J., & Dudouit, Y. (2020).
        High-performance operator evaluations with ease of use: libCEED's
        Python interface. In Proceedings of the 19th Python in Science
        Conference (pp. 85-90).
  """

  def __call__(self, x: jax.Array) -> jax.Array:
    """Evaluates the q-function at spatial point ``x`` of shape ``(ndim,)``."""
    ...


# Multilinear integrand mapping one or more `QFunction`s (e.g. `(u, v)` for a
# bilinear form or `(u, w, v)` for a trilinear form) to a scalar `QFunction`.
Form: TypeAlias = Callable[..., QFunction]


@dataclasses.dataclass
class NodalQFunction:
  """Base q-function interpolated from per-element nodal values on a space.

  Uses nested ``jax.custom_vmap`` rules so pointwise expressions written in a
  ``Form`` lower directly to vectorized element-by-quadrature-point tensor
  contractions in ``_evaluate`` when traced by ``FiniteElementSpace.evaluate``.

  Attributes:
    fespace: ``FiniteElementSpace`` defining the element basis and geometry.
    value_shape: Per-point value shape (``()`` for scalars, ``(ndim,)`` for
      vectors).
    u_local: Optional element-local nodal array of shape ``(num_elements,
      num_nodes_per_element, *value_shape)`` (or with a leading
      ``num_partitions`` dimension when paired with a sharded ``fespace``).
      ``None`` denotes a linear-functional placeholder in ``local_covector``.
  """

  fespace: FiniteElementSpace
  value_shape: tuple[int, ...] = dataclasses.field(init=False)
  u_local: jax.Array | None = None

  def __init__(
      self,
      fespace: FiniteElementSpace,
      value_shape: tuple[int, ...],
      u_local: jax.Array | None,
  ) -> None:
    """Initializes a nodal q-function and validates ``u_local`` shape."""
    self.fespace = fespace
    self.value_shape = value_shape
    self.u_local = u_local
    prefix: tuple[int, ...] = (
        (fespace.mesh.num_partitions,)
        if fespace.mesh.has_partition_dim()
        else ()
    )
    expected_shape = (
        prefix
        + (fespace.num_elements, fespace.mesh.num_nodes_per_element)
        + self.value_shape
    )
    if u_local is not None and u_local.shape != expected_shape:
      raise ValueError(
          f'Expected u_local shape {expected_shape!r}; got {u_local.shape!r}.'
      )

  def _require_u_local(self) -> jax.Array:
    """Returns ``self.u_local``, raising ``ValueError`` if unset."""
    if self.u_local is None:
      raise ValueError(
          'Cannot evaluate a placeholder NodalQFunction with u_local=None.'
      )
    return self.u_local

  def _evaluate(self) -> jax.Array:
    """Evaluates the function at all quadrature points of all local elements."""
    raise NotImplementedError

  def __call__(self, x: jax.Array) -> jax.Array:
    """Evaluates at point ``x`` when twice-``vmap``ped over elements & quad."""
    if self.fespace.mesh.has_partition_dim():
      raise ValueError(
          'Sharded NodalQFunction cannot be called inside an unmapped closure;'
          ' evaluate composed variational integrands inside `mesh.jit(...)`.'
      )
    ndim = self.fespace.mesh.ndim
    num_quad = self.fespace.num_quadrature_points_per_element
    num_elem = self.fespace.num_elements

    @custom_vmap
    def _eval_point(pt: jax.Array) -> jax.Array:
      if pt.shape != (ndim,):
        raise ValueError(f'Expected point shape ({ndim},); got {pt.shape!r}.')
      return jnp.ones((), dtype=pt.dtype)

    @custom_vmap
    def _eval_element(pts: jax.Array) -> jax.Array:
      if pts.shape != (num_quad, ndim):
        raise ValueError(
            f'Expected element quad shape {(num_quad, ndim)!r}; got'
            f' {pts.shape!r}.'
        )
      return jnp.ones((len(pts),), dtype=pts.dtype)

    def _eval_mesh(pts: jax.Array) -> jax.Array:
      if pts.shape != (num_elem, num_quad, ndim):
        raise ValueError(
            f'Expected mesh quad shape {(num_elem, num_quad, ndim)!r}; got'
            f' {pts.shape!r}.'
        )
      return self._evaluate()

    @_eval_point.def_vmap
    def _point_vmap_rule(
        axis_size: int, in_batched: tuple[bool, ...], pts: jax.Array
    ) -> tuple[jax.Array, bool]:
      if axis_size != num_quad:
        raise ValueError(
            f'Expected quadrature vmap size {num_quad}; got {axis_size}.'
        )
      return _eval_element(pts), in_batched[0]

    @_eval_element.def_vmap
    def _element_vmap_rule(
        axis_size: int, in_batched: tuple[bool, ...], pts: jax.Array
    ) -> tuple[jax.Array, bool]:
      if axis_size != num_elem:
        raise ValueError(
            f'Expected element vmap size {num_elem}; got {axis_size}.'
        )
      return _eval_mesh(pts), in_batched[0]

    return _eval_point(x)


@dataclasses.dataclass
class ScalarNodalQFunction(NodalQFunction):
  """Scalar-valued q-function interpolated from per-element nodal values."""

  def __init__(
      self,
      fespace: FiniteElementSpace,
      u_local: jax.Array | None = None,
  ) -> None:
    """Initializes a scalar nodal q-function on ``fespace``."""
    super().__init__(fespace, value_shape=(), u_local=u_local)

  def _evaluate(self) -> jax.Array:
    """Interpolates scalar values to ``(num_elements, num_quad_points)``."""
    return vmap(self.fespace.interpolator.interpolate)(self._require_u_local())


@dataclasses.dataclass
class ScalarNodalQFunctionGrad(NodalQFunction):
  """Physical-space gradient of a ``ScalarNodalQFunction``."""

  def __init__(
      self,
      fespace: FiniteElementSpace,
      u_local: jax.Array | None = None,
  ) -> None:
    """Initializes a scalar-gradient nodal q-function on ``fespace``."""
    super().__init__(fespace, value_shape=(), u_local=u_local)

  def _evaluate(self) -> jax.Array:
    """Evaluates gradients shaped ``(num_elements, num_quad_points, ndim)``."""
    elem_grads = vmap(self.fespace.interpolator.interpolate_grad)(
        self._require_u_local()
    )
    out_dtype = jnp.result_type(elem_grads.dtype, self.fespace.invjacs.dtype)
    axes = vma.union_varying_axes(elem_grads, self.fespace.invjacs)
    grads_v = vma.ensure_varying(elem_grads.astype(out_dtype), axes)
    invjacs_v = vma.ensure_varying(
        self.fespace.invjacs.astype(out_dtype), axes
    )
    return jnp.einsum(
        'mqi,mqji->mqj', grads_v, invjacs_v, precision=lax.Precision.HIGHEST
    )


@dataclasses.dataclass
class VectorNodalQFunction(NodalQFunction):
  """Vector-valued q-function interpolated from per-element nodal values."""

  def __init__(
      self,
      fespace: FiniteElementSpace,
      u_local: jax.Array | None = None,
  ) -> None:
    """Initializes an ``ndim``-vector nodal q-function on ``fespace``."""
    super().__init__(fespace, value_shape=(fespace.mesh.ndim,), u_local=u_local)

  def _evaluate(self) -> jax.Array:
    """Interpolates vectors to ``(num_elements, num_quad_points, ndim)``."""
    return vmap(
        vmap(self.fespace.interpolator.interpolate), in_axes=-1, out_axes=-1
    )(self._require_u_local())


@dataclasses.dataclass
class VectorNodalQFunctionGrad(NodalQFunction):
  """Physical-space Jacobian of a ``VectorNodalQFunction``."""

  def __init__(
      self,
      fespace: FiniteElementSpace,
      u_local: jax.Array | None = None,
  ) -> None:
    """Initializes a vector-gradient nodal q-function on ``fespace``."""
    super().__init__(fespace, value_shape=(fespace.mesh.ndim,), u_local=u_local)

  def _evaluate(self) -> jax.Array:
    """Evaluates ``du_k / dx_j`` with shape ``(num_elem, num_quad, d, d)``."""
    elem_grads = vmap(
        vmap(self.fespace.interpolator.interpolate_grad),
        in_axes=-1,
        out_axes=-1,
    )(self._require_u_local())
    out_dtype = jnp.result_type(elem_grads.dtype, self.fespace.invjacs.dtype)
    axes = vma.union_varying_axes(elem_grads, self.fespace.invjacs)
    grads_v = vma.ensure_varying(elem_grads.astype(out_dtype), axes)
    invjacs_v = vma.ensure_varying(
        self.fespace.invjacs.astype(out_dtype), axes
    )
    return jnp.einsum(
        'mqik,mqji->mqjk', grads_v, invjacs_v, precision=lax.Precision.HIGHEST
    )


def _entry(mats: jax.Array, i: int, j: int) -> jax.Array:
  """Extracts ``mats[..., i, j]`` via contractions (VMA-safe under AD)."""
  n = mats.shape[-1]
  ei = vma.ensure_matching_vma(
      jnp.asarray(jnp.eye(n, dtype=mats.dtype)[i]), mats
  )
  ej = vma.ensure_matching_vma(
      jnp.asarray(jnp.eye(n, dtype=mats.dtype)[j]), mats
  )
  return jnp.einsum(
      '...ij,i,j->...', mats, ei, ej, precision=lax.Precision.HIGHEST
  )


def _matrix_inv_and_det(
    mats: jax.Array, eye: jax.Array
) -> tuple[jax.Array, jax.Array]:
  """Computes exact inverse and determinant for small ``(..., d, d)`` arrays."""
  ndim = mats.shape[-1]
  if ndim == 1:
    det = _entry(mats, 0, 0)
    return vma.reciprocal_vma(det)[..., None, None] * eye, det
  if ndim == 2:
    a00, a01 = _entry(mats, 0, 0), _entry(mats, 0, 1)
    a10, a11 = _entry(mats, 1, 0), _entry(mats, 1, 1)
    det = a00 * a11 - a01 * a10
    adj = jnp.stack(
        (jnp.stack((a11, -a01), axis=-1), jnp.stack((-a10, a00), axis=-1)),
        axis=-2,
    )
    return adj * vma.reciprocal_vma(det)[..., None, None], det
  if ndim == 3:
    a00, a01, a02 = _entry(mats, 0, 0), _entry(mats, 0, 1), _entry(mats, 0, 2)
    a10, a11, a12 = _entry(mats, 1, 0), _entry(mats, 1, 1), _entry(mats, 1, 2)
    a20, a21, a22 = _entry(mats, 2, 0), _entry(mats, 2, 1), _entry(mats, 2, 2)
    c00 = a11 * a22 - a12 * a21
    c01 = a12 * a20 - a10 * a22
    c02 = a10 * a21 - a11 * a20
    c10 = a02 * a21 - a01 * a22
    c11 = a00 * a22 - a02 * a20
    c12 = a01 * a20 - a00 * a21
    c20 = a01 * a12 - a02 * a11
    c21 = a02 * a10 - a00 * a12
    c22 = a00 * a11 - a01 * a10
    det = a00 * c00 + a01 * c01 + a02 * c02
    adj = jnp.stack(
        (
            jnp.stack((c00, c10, c20), axis=-1),
            jnp.stack((c01, c11, c21), axis=-1),
            jnp.stack((c02, c12, c22), axis=-1),
        ),
        axis=-2,
    )
    return adj * vma.reciprocal_vma(det)[..., None, None], det
  inv = jnp.linalg.solve(mats, jnp.broadcast_to(eye, mats.shape))
  return inv, jnp.linalg.det(mats)


def grad(f: QFunction) -> QFunction:
  """Returns the physical-space gradient operator applied to q-function ``f``.

  Dispatches ``ScalarNodalQFunction`` and ``VectorNodalQFunction`` to their
  element-wise isoparametric gradient classes, and falls back to automatic
  differentiation for analytic coordinate functions (reverse-mode for scalar
  outputs and forward-mode Jacobian for vector or tensor outputs).

  Args:
    f: Scalar- or vector-valued ``QFunction``.

  Returns:
    ``QFunction`` evaluating ``grad(f)(x)`` (shape ``(ndim,)`` for scalar ``f``,
    or ``(ndim, *value_shape)`` with entry ``[j, *k] = df_k / dx_j`` for
    non-scalar ``f``).
  """
  if isinstance(f, ScalarNodalQFunction):
    return ScalarNodalQFunctionGrad(fespace=f.fespace, u_local=f.u_local)
  if isinstance(f, VectorNodalQFunction):
    return VectorNodalQFunctionGrad(fespace=f.fespace, u_local=f.u_local)

  def _grad_f(x: jax.Array) -> jax.Array:
    y_aval = jax.eval_shape(f, x)
    extra_axes = vma.varying_axes(y_aval) - vma.varying_axes(x)
    if y_aval.ndim == 0 and not extra_axes:
      y, vjp_fn = jax.vjp(f, x)
      one = vma.ensure_matching_vma(jnp.ones((), dtype=y_aval.dtype), y)
      (gx,) = vjp_fn(one)
      return gx
    basis = vma.ensure_matching_vma(jnp.eye(x.shape[0], dtype=x.dtype), x)
    return vmap(lambda tangent: jax.jvp(f, (x,), (tangent,))[1])(basis)

  return _grad_f


def div(f: QFunction) -> QFunction:
  """Returns the physical-space divergence of a vector-valued ``QFunction``.

  Args:
    f: Vector-valued ``QFunction`` (either ``VectorNodalQFunction`` or an
      analytic callable ``x -> R^ndim``).

  Returns:
    Scalar-valued ``QFunction`` evaluating ``tr(grad(f)(x))``.
  """
  grad_f = grad(f)

  def _div_f(x: jax.Array) -> jax.Array:
    jac = grad_f(x)
    eye = vma.ensure_matching_vma(jnp.eye(jac.shape[0], dtype=jac.dtype), jac)
    return jnp.einsum('ij,ij->', jac, eye, precision=lax.Precision.HIGHEST)

  return _div_f


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class FiniteElementSpace:
  """Finite element function space on a ``Mesh``, registered as a JAX PyTree.

  Precomputes isoparametric quadrature coordinates, Jacobian inverses, and
  Jacobian determinants on every element [1, 2, 3]. Supports both single-device
  and distributed sharded ``Mesh`` instances (masking padded ``SENTINEL``
  elements to nonsingular identities before inversion and zero afterward so
  forward evaluations, global reductions, and ``jax.grad`` are all NaN-free).

  Attributes:
    mesh: Underlying ``Mesh`` PyTree (single-device or sharded).
    quadrature: 1D quadrature rule generating tensor-product element integration
      (static metadata).
    interpolator: ``BarycentricInterpolator`` mapping element collocation nodes
      to quadrature points (static metadata).
    invjacs: Inverse Jacobian tensor of shape ``(num_elements, num_quad_points,
      ndim, ndim)`` locally (or with leading ``num_partitions`` when sharded);
      zero on padded elements.
    jacdets: Jacobian determinant array of shape ``(num_elements,
      num_quad_points)`` locally (or with leading ``num_partitions`` when
      sharded); zero on padded elements.
    quad_coords: Physical quadrature coordinates of shape ``(num_elements,
      num_quad_points, ndim)`` locally (or with leading ``num_partitions`` when
      sharded); padded elements hold an in-domain valid element's coordinates
      (falling back to zero on empty partitions) so integrands singular at the
      origin remain finite.

  References:
    [1] Dual space. Wikipedia. https://en.wikipedia.org/wiki/Dual_space
    [2] Elman, H. C., Silvester, D. J., & Wathen, A. J. (2005). Finite Elements
        and Fast Iterative Solvers: with Applications in Incompressible Fluid
        Dynamics. Oxford University Press.
    [3] Riesz representation theorem. Wikipedia.
        https://en.wikipedia.org/wiki/Riesz_representation_theorem
  """

  mesh: Mesh
  quadrature: Quadrature1D = dataclasses.field(metadata={'static': True})
  interpolator: BarycentricInterpolator = dataclasses.field(
      metadata={'static': True}
  )
  invjacs: jax.Array
  jacdets: jax.Array
  quad_coords: jax.Array

  def replace(self, **changes: Any) -> Self:
    """Returns a copy of this ``FiniteElementSpace`` with updated fields.

    Args:
      **changes: Field names and replacement values forwarded to
        ``dataclasses.replace``.

    Returns:
      New ``FiniteElementSpace`` instance with ``changes`` applied.
    """
    return dataclasses.replace(self, **changes)

  @classmethod
  def create(cls, mesh: Mesh, quadrature: Quadrature1D) -> Self:
    """Constructs a ``FiniteElementSpace`` and precomputes element geometry.

    Works on unpartitioned meshes, inside per-partition ``jax.shard_map`` /
    ``Mesh.jit`` contexts, and directly on top-level sharded ``Mesh`` instances
    (returning a ``FiniteElementSpace`` whose geometric arrays inherit
    ``mesh.sharding``). Preserves ``mesh.node_coords.dtype``.

    Args:
      mesh: ``Mesh`` over which basis functions are defined.
      quadrature: 1D quadrature rule applied along each reference axis.

    Returns:
      Initialized ``FiniteElementSpace`` PyTree.
    """
    if mesh.gridpoints_1d.num_points < 2:
      raise ValueError(
          'FiniteElementSpace.create requires at least 2 gridpoints per axis'
          f' to define element Jacobians; got {mesh.gridpoints_1d.num_points}.'
      )
    if mesh.has_partition_dim():
      if not mesh.is_partitioned():
        raise ValueError(
            'Rank-3 Mesh with axis_name=None cannot dispatch partitioned'
            ' FiniteElementSpace operations; set axis_name on the Mesh.'
        )
      return mesh.jit(lambda local_mesh: cls.create(local_mesh, quadrature))(
          mesh
      )

    interpolator = BarycentricInterpolator(
        ndim=mesh.ndim,
        gridpoints_1d=mesh.gridpoints_1d,
        evalpoints_1d=quadrature.nodes,
    )
    elem_coords = mesh.element_coords()
    quad_coords = vmap(vmap(interpolator.interpolate, in_axes=-1, out_axes=-1))(
        elem_coords
    )
    jacs = vmap(vmap(interpolator.interpolate_grad, in_axes=-1, out_axes=-1))(
        elem_coords
    )

    # Substitute identity Jacobians on padded sentinel elements before inverting
    # and taking determinants so both forward and reverse-mode AD stay finite,
    # then zero geometric factors so padded elements contribute nothing. Use
    # `|det J|` for quadrature measure while preserving the sign of `J^{-1}` so
    # orientation-reversed elements integrate with positive volume and exact
    # physical derivatives.
    valid_elem_1d = mesh.element_mask()
    valid_elem = valid_elem_1d[:, None]
    geom_axes = vma.union_varying_axes(jacs, valid_elem, quad_coords)
    valid_1d_v = vma.ensure_varying(valid_elem_1d, geom_axes)
    valid_v = vma.ensure_varying(valid_elem, geom_axes)
    jacs_v = vma.ensure_varying(jacs, geom_axes)
    quad_v = vma.ensure_varying(quad_coords, geom_axes)
    eye = vma.ensure_varying(jnp.eye(mesh.ndim, dtype=jacs.dtype), geom_axes)
    safe_jacs = vma.safe_where(valid_v[..., None, None], jacs_v, eye)
    raw_invjacs, raw_jacdets = _matrix_inv_and_det(safe_jacs, eye)

    det_zero = vma.ensure_matching_vma(
        jnp.zeros((), dtype=raw_jacdets.dtype), raw_jacdets
    )
    abs_jacdets = vma.safe_where(
        raw_jacdets < det_zero, -raw_jacdets, raw_jacdets
    )
    zero_inv = jnp.zeros(raw_invjacs.shape, dtype=raw_invjacs.dtype)
    zero_det = jnp.zeros(abs_jacdets.shape, dtype=abs_jacdets.dtype)
    zero_quad = jnp.zeros(quad_v.shape, dtype=quad_v.dtype)
    # Fill padded elements with an in-domain quadrature point (with stopped
    # gradient) so integrands singular at 0 (e.g. log|x|, 1/|x|) stay finite in
    # both forward and reverse-mode AD; fall back to 0 on empty partitions.
    if quad_v.shape[0] > 0:
      first_valid = jnp.argmax(valid_1d_v)
      has_valid = jnp.any(valid_1d_v)
      sample_quad = lax.stop_gradient(
          quad_v.at[first_valid].get(mode='promise_in_bounds')
      )
      zero_sample = vma.ensure_varying(
          jnp.zeros(sample_quad.shape, dtype=quad_v.dtype), geom_axes
      )
      local_fill = vma.safe_where(has_valid, sample_quad, zero_sample)
      if (
          mesh.is_partitioned()
          and mesh.axis_name in sharding.get_abstract_mesh().manual_axes
      ):
        axis_name = mesh.axis_name
        part_idx = vma.ensure_varying(lax.axis_index(axis_name), (axis_name,))
        num_parts = lax.axis_size(axis_name)
        has_valid_axis = vma.ensure_varying(has_valid, (axis_name,))
        cand_idx = vma.safe_where(
            has_valid_axis,
            part_idx,
            vma.ensure_varying(jnp.int32(num_parts), (axis_name,)),
        )
        donor_idx = lax.pmin(cand_idx, axis_name=axis_name)
        donor_ref = vma.ensure_varying(donor_idx, (axis_name,))
        is_donor = vma.ensure_matching_vma(part_idx, donor_ref) == donor_ref
        donor_quad = vma.mask_zeros(is_donor, local_fill)
        global_sample = lax.stop_gradient(
            lax.psum(
                vma.ensure_varying(donor_quad, (axis_name,)),
                axis_name=axis_name,
            )
        )
        local_fill = vma.safe_where(
            has_valid,
            local_fill,
            vma.ensure_matching_vma(global_sample, local_fill),
        )
      fill_quad = jnp.broadcast_to(local_fill[None, :, :], quad_v.shape)
    else:
      fill_quad = zero_quad
    invjacs = vma.safe_where(valid_v[..., None, None], raw_invjacs, zero_inv)
    jacdets = vma.safe_where(valid_v, abs_jacdets, zero_det)
    quad_coords = vma.safe_where(valid_v[..., None], quad_v, fill_quad)
    return cls(
        mesh=mesh,
        quadrature=quadrature,
        interpolator=interpolator,
        invjacs=invjacs,
        jacdets=jacdets,
        quad_coords=quad_coords,
    )

  @property
  def num_elements(self) -> int:
    """Number of elements in the underlying mesh (per partition if sharded)."""
    return self.mesh.num_elements

  @property
  def num_quadrature_points_per_element(self) -> int:
    """Number of tensor-product quadrature points per element."""
    return int(self.quadrature.num_points**self.mesh.ndim)

  def evaluate(self, f: QFunction) -> jax.Array:
    """Evaluates q-function ``f`` at every quadrature point of every element.

    Args:
      f: ``QFunction`` to evaluate on ``self.quad_coords``.

    Returns:
      ``jax.Array`` of shape
      ``(num_elements, num_quadrature_points_per_element, *value_shape)``.

    Raises:
      ValueError: If called on a top-level sharded ``FiniteElementSpace``
        outside ``mesh.jit`` / ``jax.shard_map``.
    """
    if self.mesh.has_partition_dim():
      raise ValueError(
          'evaluate operates on unpartitioned or per-partition'
          ' FiniteElementSpace instances; invoke it inside `mesh.jit(...)`.'
      )
    return vmap(vmap(f))(self.quad_coords)

  def _evaluate(self, f: QFunction) -> jax.Array:
    """Backwards-compatible alias for ``evaluate``."""
    return self.evaluate(f)

  def scalar_function(self, u_local: jax.Array | None) -> ScalarNodalQFunction:
    """Creates a ``ScalarNodalQFunction`` from element-local nodal values.

    Args:
      u_local: Optional array of shape ``(num_elements, num_nodes_per_element)``
        (or with leading ``num_partitions`` when
        ``self.mesh.has_partition_dim()`` is true), or ``None`` for a
        linear-functional placeholder.

    Returns:
      ``ScalarNodalQFunction`` bound to ``self``.

    Raises:
      ValueError: If ``u_local`` is not ``None`` and has an unexpected shape.
    """
    return ScalarNodalQFunction(fespace=self, u_local=u_local)

  def vector_function(self, u_local: jax.Array | None) -> VectorNodalQFunction:
    """Creates a ``VectorNodalQFunction`` from element-local nodal values.

    Args:
      u_local: Optional array of shape ``(num_elements, num_nodes_per_element,
        ndim)`` (or with leading ``num_partitions`` when
        ``self.mesh.has_partition_dim()`` is true), or ``None`` for a
        linear-functional placeholder.

    Returns:
      ``VectorNodalQFunction`` bound to ``self``.

    Raises:
      ValueError: If ``u_local`` is not ``None`` and has an unexpected shape.
    """
    return VectorNodalQFunction(fespace=self, u_local=u_local)

  def integrate_local(self, f: QFunction) -> jax.Array:
    """Integrates scalar q-function ``f`` over the local partition's elements.

    Does not perform a cross-partition reduction; use ``integrate`` for the
    global domain integral across a partitioned mesh.

    Args:
      f: Scalar-valued ``QFunction`` defined on ``self``.

    Returns:
      Scalar ``jax.Array`` giving the local partition integral, preserving
      single precision when both ``f`` and ``self.jacdets`` are ``float32``.

    Raises:
      ValueError: If called on a top-level sharded ``FiniteElementSpace``
        outside ``mesh.jit`` / ``jax.shard_map``, or if ``f`` does not evaluate
        to scalars at quadrature points.
    """
    if self.mesh.has_partition_dim():
      raise ValueError(
          'integrate_local operates on unpartitioned or per-partition'
          ' FiniteElementSpace instances; invoke it inside `mesh.jit(...)`.'
      )
    values = self.evaluate(f)
    expected_shape = (
        self.num_elements,
        self.num_quadrature_points_per_element,
    )
    if values.shape != expected_shape:
      raise ValueError(
          'Expected scalar quadrature evaluations of shape'
          f' {expected_shape!r}, got {values.shape!r}.'
      )
    out_dtype = jnp.result_type(values.dtype, self.jacdets.dtype)
    valid_elem = self.mesh.element_mask()[:, None]
    axes = vma.union_varying_axes(values, self.jacdets, valid_elem)
    raw_vals_v = vma.ensure_varying(values.astype(out_dtype), axes)
    zero_vals_v = vma.ensure_varying(
        jnp.zeros(values.shape, dtype=out_dtype), axes
    )
    vals_v = vma.safe_where(
        vma.ensure_varying(valid_elem, axes), raw_vals_v, zero_vals_v
    )
    dets_v = vma.ensure_varying(self.jacdets.astype(out_dtype), axes)
    quad_weights = vma.array_const(
        self.quadrature.weights_nd(self.interpolator.ndim), out_dtype, vals_v
    )
    return jnp.einsum(
        'mq,mq,q->',
        vals_v,
        dets_v,
        quad_weights,
        precision=lax.Precision.HIGHEST,
    )

  def integrate(self, f: QFunction) -> jax.Array:
    """Integrates scalar q-function ``f`` over the full mesh domain.

    Sums element quadrature contributions locally and, when the mesh is
    partitioned, all-reduces via ``lax.psum`` across ``self.mesh.axis_name``
    (yielding a replicated scalar compatible with ``check_vma=True``). Also
    supports direct top-level invocation on a sharded ``FiniteElementSpace`` for
    analytic coordinate callables and direct ``NodalQFunction`` instances; for
    composed integrands capturing a sharded ``NodalQFunction`` (e.g.
    ``div(u)`` or ``lambda x: u(x) ** 2``), call ``integrate`` inside
    ``mesh.jit``.

    Args:
      f: Scalar-valued ``QFunction`` to integrate.

    Returns:
      Scalar ``jax.Array`` (replicated ``PartitionSpec()`` when called on a
      sharded ``FiniteElementSpace``) holding the global domain integral.

    Raises:
      ValueError: If ``f`` does not evaluate to scalars at quadrature points.
    """
    if self.mesh.has_partition_dim():
      if not self.mesh.is_partitioned():
        raise ValueError(
            'Rank-3 Mesh with axis_name=None cannot dispatch partitioned'
            ' FiniteElementSpace operations; set axis_name on the Mesh.'
        )
      rep_spec = sharding.PartitionSpec()
      if isinstance(f, NodalQFunction):
        if f.u_local is None:
          raise ValueError(
              'Cannot integrate a placeholder NodalQFunction with u_local=None.'
          )
        if not f.fespace.mesh.has_partition_dim():
          raise ValueError(
              'Cannot integrate an unsharded NodalQFunction on a sharded'
              ' FiniteElementSpace.'
          )
        if (
            f.fespace.quadrature != self.quadrature
            or f.fespace.mesh.num_partitions != self.mesh.num_partitions
            or f.fespace.mesh.axis_name != self.mesh.axis_name
        ):
          raise ValueError(
              'NodalQFunction is bound to an incompatible FiniteElementSpace.'
          )
        template = f
        return self.mesh.jit(
            lambda fes, src_fes, u_loc: fes.integrate(
                dataclasses.replace(template, fespace=src_fes, u_local=u_loc)
            ),
            out_specs=rep_spec,
        )(self, f.fespace, f.u_local)
      return self.mesh.jit(lambda fes: fes.integrate(f), out_specs=rep_spec)(
          self
      )

    return self.mesh.maybe_psum(self.integrate_local(f))

  def local_covector(self, form: Form, funs: Sequence[QFunction]) -> jax.Array:
    """Assembles the element-local dual vector of a partially applied ``form``.

    Evaluates the transpose of the linear map
    ``v_local |-> integrate_local(form(..., v_local, ...))`` using
    ``jax.vjp``, where the single placeholder ``NodalQFunction`` in
    ``funs`` with ``u_local is None`` designates the test-function slot. Apply
    ``mesh.exchange(mesh.scatter(b_local))`` to assemble the continuous global
    covector in local view.

    Example::

      def mass_form(u: QFunction, v: QFunction) -> QFunction:
        return lambda x: u(x) * v(x)

      b_local = fespace.local_covector(
          mass_form, (fespace.scalar_function(f_local),
                      fespace.scalar_function(None))
      )

    Args:
      form: Multilinear ``Form`` linear in the placeholder argument.
      funs: Sequence of ``QFunction`` arguments to ``form``, containing exactly
        one ``NodalQFunction`` with ``u_local is None``.

    Returns:
      ``jax.Array`` of shape
      ``(num_elements, num_nodes_per_element, *value_shape)`` and dtype
      ``self.jacdets.dtype`` containing the element-local covector.

    Raises:
      ValueError: If called on a top-level sharded ``FiniteElementSpace``
        outside ``mesh.jit`` / ``jax.shard_map``, or if ``funs`` does not
        contain exactly one ``NodalQFunction`` with ``u_local is None``.
    """
    if self.mesh.has_partition_dim():
      raise ValueError(
          'local_covector operates on unpartitioned or per-partition'
          ' FiniteElementSpace instances; invoke it inside `mesh.jit(...)`.'
      )
    placeholders = [
        fn
        for fn in funs
        if isinstance(fn, NodalQFunction) and fn.u_local is None
    ]
    if len(placeholders) != 1:
      raise ValueError(
          'Exactly one `QFunction` in `funs` must be a `NodalQFunction` with'
          f' `u_local=None`; found {len(placeholders)}.'
      )
    placeholder = placeholders[0]

    def _integrate_fn(v_local: jax.Array) -> jax.Array:
      bound_funs: list[QFunction] = []
      for fn in funs:
        if fn is placeholder:
          bound_funs.append(dataclasses.replace(fn, u_local=v_local))
        elif isinstance(fn, NodalQFunction) and fn.u_local is not None:
          bound_funs.append(
              dataclasses.replace(
                  fn, u_local=vma.ensure_matching_vma(fn.u_local, v_local)
              )
          )
        else:
          bound_funs.append(fn)
      return self.integrate_local(form(*bound_funs))

    primal_shape = (
        self.num_elements,
        self.mesh.num_nodes_per_element,
    ) + placeholder.value_shape
    init_axes = vma.union_varying_axes(
        self.jacdets,
        self.invjacs,
        self.quad_coords,
        *[
            fn.u_local
            for fn in funs
            if isinstance(fn, NodalQFunction) and fn.u_local is not None
        ],
    )

    def _make_primal(axes: frozenset[Any]) -> jax.core.AbstractValue:
      scalar = vma.ensure_varying(jnp.ones((), dtype=self.jacdets.dtype), axes)
      return jax.typeof(jnp.broadcast_to(scalar, primal_shape))

    primal = _make_primal(init_axes)
    extra_manual = (
        frozenset(sharding.get_abstract_mesh().manual_axes) - init_axes
    )
    try:
      out_aval = jax.eval_shape(_integrate_fn, primal)
    except ValueError as exc:
      # Under `jax.auto_pcast(False)`, an analytic q-function in `form` may
      # close over a tracer varying along an extra manual axis not present in
      # `init_axes`; probe minimal extensions before falling back to all axes.
      if not extra_manual:
        raise
      resolved_aval: jax.ShapeDtypeStruct | None = None
      ordered_extra = tuple(
          sorted(extra_manual, key=lambda ax: (type(ax).__qualname__, repr(ax)))
      )
      candidates = [
          *(init_axes | {ax} for ax in ordered_extra),
          init_axes | extra_manual,
      ]
      for cand_axes in candidates:
        cand_primal = _make_primal(cand_axes)
        try:
          resolved_aval = jax.eval_shape(_integrate_fn, cand_primal)
          primal = cand_primal
          init_axes = cand_axes
          break
        except ValueError:
          continue
      if resolved_aval is None:
        raise exc
      out_aval = resolved_aval

    out_axes = vma.varying_axes(out_aval)
    if out_axes - init_axes:
      init_axes = init_axes | out_axes
      primal = _make_primal(init_axes)
      out_aval = jax.eval_shape(_integrate_fn, primal)
      out_axes = vma.varying_axes(out_aval)
    zero_primal = vma.ensure_varying(
        jnp.zeros(primal_shape, dtype=self.jacdets.dtype), init_axes
    )
    cotangent = vma.ensure_varying(jnp.ones((), dtype=out_aval.dtype), out_axes)
    _, vjp_fn = jax.vjp(_integrate_fn, zero_primal)
    (covector,) = vjp_fn(cotangent)
    return covector
