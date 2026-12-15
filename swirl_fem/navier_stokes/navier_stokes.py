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

r"""Spectral element fractional-step incompressible Navier-Stokes solver.

Discretizes the incompressible Stokes and Navier-Stokes equations on conforming
:math:`\mathbb{P}_N / \mathbb{P}_{N-2}` tensor-product meshes (order-``N``
Gauss-Lobatto-Legendre velocity nodes and order-``N - 2`` discontinuous
Gauss-Legendre pressure nodes) with BDF``k`` time integration, overintegrated
convection, Fischer-Mullen filter stabilization, and full single-device and
multi-device ``jax.sharding.Mesh`` / ``jax.shard_map`` support [1].

References:
  [1] Deville, M. O., Fischer, P. F., & Mund, E. H. (2002). High-order methods
      for incompressible fluid flow (Vol. 9). Cambridge University Press.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import functools
import math
import operator
from typing import Any, Self, TypeAlias

import jax
from jax import lax
from jax import sharding
from jax import vmap
import jax.numpy as jnp
from jax.typing import ArrayLike
import numpy as np
from swirl_fem.communication import vma
from swirl_fem.communication.jit_distributed import AxisName
from swirl_fem.communication.jit_distributed import SpecTree
from swirl_fem.core.fespace import BCType
from swirl_fem.core.fespace import div
from swirl_fem.core.fespace import FiniteElementSpace
from swirl_fem.core.fespace import grad
from swirl_fem.core.fespace import QFunction
from swirl_fem.core.interpolation import BarycentricInterpolator
from swirl_fem.core.interpolation import Nodes1D
from swirl_fem.core.interpolation import NodeType
from swirl_fem.core.interpolation import Quadrature1D
from swirl_fem.core.mesh import Mesh
from swirl_fem.core.mesh_refiner import refine_premesh
from swirl_fem.core.premesh import Premesh
from swirl_fem.linalg.cg import implicit_symmetric_cg as _implicit_symmetric_cg

# Preserve standard SEM operator names (A, B, Bi, C, D, Dt, E, Q) from [1].
# pylint: disable=invalid-name

BoundaryConditions: TypeAlias = Mapping[str, tuple[BCType, Any]]
Preconditioner: TypeAlias = Callable[[jax.Array], jax.Array]
StepAux: TypeAlias = dict[str, Mapping[str, jax.Array]]


def _binop_vma(
    op: Callable[[jax.Array, jax.Array], jax.Array],
    lhs: jax.Array,
    rhs: jax.Array,
) -> jax.Array:
  """Applies binary elementwise ``op`` after aligning varying manual axes."""
  axes = vma.union_varying_axes(lhs, rhs)
  return op(vma.ensure_varying(lhs, axes), vma.ensure_varying(rhs, axes))


def _add_vma(lhs: jax.Array, rhs: jax.Array) -> jax.Array:
  """Returns ``lhs + rhs`` with aligned VMA."""
  return _binop_vma(operator.add, lhs, rhs)


def _sub_vma(lhs: jax.Array, rhs: jax.Array) -> jax.Array:
  """Returns ``lhs - rhs`` with aligned VMA."""
  return _binop_vma(operator.sub, lhs, rhs)


def _mul_vma(lhs: jax.Array, rhs: jax.Array) -> jax.Array:
  """Returns ``lhs * rhs`` with aligned VMA."""
  return _binop_vma(operator.mul, lhs, rhs)


def _safe_reciprocal(x: jax.Array) -> jax.Array:
  """Returns ``1 / x`` where ``x != 0`` and ``0`` elsewhere (AD-safe)."""
  zero_s = vma.ensure_matching_vma(jnp.zeros((), dtype=x.dtype), x)
  ones = vma.ensure_matching_vma(jnp.ones(x.shape, dtype=x.dtype), x)
  zeros = vma.ensure_matching_vma(jnp.zeros(x.shape, dtype=x.dtype), x)
  valid = x != zero_s
  safe_x = vma.safe_where(valid, x, ones)
  return vma.safe_where(valid, vma.reciprocal_vma(safe_x), zeros)


def extk_coeffs(k: int) -> np.ndarray:
  """Returns ``k``-th order uniform-step polynomial extrapolation weights.

  Ordered from oldest state ``t_{n - k}`` to newest state ``t_n`` (length
  ``k + 1``), extrapolating to ``t_{n + 1} = t_n + dt``.

  Args:
    k: Positive extrapolation order (at least 1).

  Returns:
    1D ``float64`` ``np.ndarray`` of length ``k + 1``.

  Raises:
    ValueError: If ``k < 1``.
  """
  if k < 1:
    raise ValueError(f'Extrapolation order k must be >= 1; got {k}.')
  gridpoints = Nodes1D.create(num_points=k + 1, node_type=NodeType.NEWTON_COTES)
  step = 2.0 / k
  evalpoints = Nodes1D.create_single_point(node_value=1.0 + step)
  interpolator = BarycentricInterpolator(
      ndim=1, gridpoints_1d=gridpoints, evalpoints_1d=evalpoints
  )
  return interpolator.interpolation_matrix().reshape((-1,))


def bdfk_coeffs(k: int) -> np.ndarray:
  """Returns ``k``-th order backward differentiation formula (BDF) weights.

  Ordered from oldest state ``u^{n - k}`` to new state ``u^n`` (length
  ``k + 1``) so ``(1 / dt) * sum_j coeffs[j] * u^{n - k + j}`` approximates
  ``du / dt`` at ``t_n``.

  Args:
    k: Positive BDF order (at least 1).

  Returns:
    1D ``float64`` ``np.ndarray`` of length ``k + 1``.

  Raises:
    ValueError: If ``k < 1``.
  """
  if k < 1:
    raise ValueError(f'BDF order k must be >= 1; got {k}.')
  gridpoints = Nodes1D.create(num_points=k + 1, node_type=NodeType.NEWTON_COTES)
  evalpoints = Nodes1D.create_single_point(node_value=1.0)
  interpolator = BarycentricInterpolator(
      ndim=1, gridpoints_1d=gridpoints, evalpoints_1d=evalpoints
  )
  step = 2.0 / k
  return interpolator.interpolation_matrix_grad().reshape((-1,)) * step


def _helmholtz_matvec(
    op_args: tuple[StokesSEM, jax.Array, jax.Array], u: jax.Array
) -> jax.Array:
  """Evaluates ``mass_coeff * sem.B(u) + visc * sem.A(u)``."""
  sem, mass_coeff, visc = op_args
  return _add_vma(_mul_vma(mass_coeff, sem.B(u)), _mul_vma(visc, sem.A(u)))


def _velocity_exchange_precond(
    op_args: tuple[StokesSEM, jax.Array, jax.Array], r: jax.Array
) -> jax.Array:
  """Applies masked velocity direct-stiffness summation."""
  sem, _, _ = op_args
  return _mul_vma(sem.velocity.interior_mask, sem.velocity.exchange(r))


def _schur_matvec(
    op_args: tuple[StokesSEM, jax.Array], p: jax.Array
) -> jax.Array:
  """Evaluates ``D (q_scale * B^{-1}) D^T p``."""
  sem, q_scale = op_args
  return sem.D(_mul_vma(q_scale, sem.Bi(sem.Dt(p))))


def _schur_nullspace_precond(
    op_args: tuple[StokesSEM, jax.Array], p: jax.Array
) -> jax.Array:
  """Applies symmetric orthogonal constant-mode projection for Schur CG."""
  sem, _ = op_args
  return _pressure_orthogonal_nullspace(sem, p)


def _schur_nullspace_rhs_proj(
    op_args: tuple[StokesSEM, jax.Array], b: jax.Array
) -> jax.Array:
  """Projects Schur RHS via ``D_p M_p b`` so ``1^T Q_p^T b_perp == 0``."""
  sem, _ = op_args
  pmesh = sem.pressure.pspace.mesh
  mask = pmesh.node_mask(dtype=b.dtype)
  copy_mult = _mul_vma(mask, sem.pressure.exchange(mask))
  inv_mult = _safe_reciprocal(copy_mult)
  return _mul_vma(inv_mult, _pressure_orthogonal_nullspace(sem, b))


def _pressure_orthogonal_nullspace(sem: StokesSEM, p: jax.Array) -> jax.Array:
  """Applies the symmetric PSD projector ``Q (I - (1 / N_glob) 1 1^T) Q^T``."""
  pmesh = sem.pressure.pspace.mesh
  mask = pmesh.node_mask(dtype=p.dtype)
  copy_mult = _mul_vma(mask, sem.pressure.exchange(mask))
  inv_mult = _safe_reciprocal(copy_mult)
  w = _mul_vma(mask, sem.pressure.exchange(p))
  numerator = pmesh.maybe_psum(jnp.sum(_mul_vma(w, inv_mult)))
  denominator = pmesh.maybe_psum(jnp.sum(inv_mult))
  mean = _mul_vma(numerator, _safe_reciprocal(denominator))
  return _mul_vma(mask, _sub_vma(w, mean))


def _pressure_project_out_nullspace(sem: StokesSEM, p: jax.Array) -> jax.Array:
  """Projects out the mass-weighted global mean so ``int p dOmega == 0``."""
  pmesh = sem.pressure.pspace.mesh
  mask = pmesh.node_mask(dtype=p.dtype)
  w = _mul_vma(mask, sem.pressure.exchange(p))
  bw = sem.pressure.B(w)
  w_axes = vma.union_varying_axes(mask, bw)
  numerator = pmesh.maybe_psum(
      jnp.vdot(vma.ensure_varying(mask, w_axes), vma.ensure_varying(bw, w_axes))
  )
  bmask = sem.pressure.B(mask)
  m_axes = vma.union_varying_axes(mask, bmask)
  denominator = pmesh.maybe_psum(
      jnp.vdot(
          vma.ensure_varying(mask, m_axes), vma.ensure_varying(bmask, m_axes)
      )
  )
  mean = _mul_vma(numerator, _safe_reciprocal(denominator))
  return _sub_vma(w, _mul_vma(mean, mask))


def dirichlet_bc(
    mesh: Mesh, boundary_conditions: BoundaryConditions
) -> jax.Array:
  """Builds a nodal interior mask (``0`` on Dirichlet and padded nodes).

  Args:
    mesh: ``Mesh`` whose ``physical_masks`` define named boundary subsets.
    boundary_conditions: Mapping from physical-group name to ``(BCType, value)``
      tuples. Groups marked ``BCType.DIRICHLET`` are zeroed.

  Returns:
    ``jax.Array`` of shape ``mesh.node_indices.shape`` and dtype
    ``mesh.node_coords.dtype`` with ``1`` on active interior/Neumann nodes and
    ``0`` on Dirichlet or ``SENTINEL``-padded nodes.

  Raises:
    TypeError: If any boundary condition type is not a ``BCType``.
    KeyError: If a Dirichlet group name is missing from ``mesh.physical_masks``.
  """
  for physical_group, (bctype, _) in boundary_conditions.items():
    if not isinstance(bctype, BCType):
      raise TypeError(
          f'Expected BCType for group {physical_group!r}; got'
          f' {type(bctype).__name__}: {bctype!r}.'
      )
    if bctype == BCType.DIRICHLET and physical_group not in mesh.physical_masks:
      raise KeyError(
          f'Physical group {physical_group!r} not found in'
          f' mesh.physical_masks ({list(mesh.physical_masks)!r}).'
      )
  raw_mask = mesh.node_mask(dtype=mesh.node_coords.dtype)
  axes = vma.union_varying_axes(
      raw_mask,
      *[
          mesh.physical_masks[group]
          for group, (bctype, _) in boundary_conditions.items()
          if bctype == BCType.DIRICHLET
      ],
  )
  interior_mask = vma.ensure_varying(raw_mask, axes)
  zeros = vma.ensure_varying(
      jnp.zeros(interior_mask.shape, dtype=interior_mask.dtype), axes
  )
  for physical_group, (bctype, _) in boundary_conditions.items():
    if bctype == BCType.DIRICHLET:
      group_mask = vma.ensure_varying(mesh.physical_masks[physical_group], axes)
      interior_mask = vma.safe_where(group_mask, zeros, interior_mask)
  return interior_mask


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class StokesPressure:
  r"""Discontinuous :math:`\mathbb{P}_{N - 2}` Gauss-Legendre pressure space.

  Attributes:
    pspace: ``FiniteElementSpace`` defined on order-``N - 2`` Gauss-Legendre
      nodes and integrated with order-``N`` GLL quadrature.
  """

  pspace: FiniteElementSpace

  def replace(self, **changes: Any) -> Self:
    """Returns a copy of this ``StokesPressure`` with updated fields.

    Args:
      **changes: Field names and replacement values forwarded to
        ``dataclasses.replace``.

    Returns:
      New ``StokesPressure`` instance with ``changes`` applied.
    """
    return dataclasses.replace(self, **changes)

  @classmethod
  def create(
      cls,
      premesh: Premesh,
      quadrature: Quadrature1D,
      order: int,
      *,
      axis_name: AxisName | None = None,
      jax_mesh: sharding.Mesh | None = None,
      devices: Sequence[jax.Device] | None = None,
      geometry_fespace: FiniteElementSpace | None = None,
  ) -> Self:
    """Constructs a ``StokesPressure`` on ``order - 1`` Gauss-Legendre nodes.

    Args:
      premesh: First-order ``Premesh`` (single-device or partitioned).
      quadrature: 1D quadrature rule for integrating pressure forms.
      order: Velocity polynomial order ``N`` (at least 2); pressure uses ``order
        - 1`` Gauss-Legendre points per axis (polynomial degree ``order - 2``).
      axis_name: Optional partition mesh axis name forwarded to
        ``Premesh.finalize``; must be ``None`` when ``premesh`` is
        unpartitioned.
      jax_mesh: Optional ``jax.sharding.Mesh`` forwarded to
        ``Premesh.finalize``; must be ``None`` when unpartitioned.
      devices: Optional explicit device sequence used when auto-creating a mesh
        in ``Premesh.finalize``.
      geometry_fespace: Optional ``FiniteElementSpace`` sharing ``premesh``'s
        element layout and ``quadrature`` whose geometric factors (``invjacs``,
        ``jacdets``, ``quad_coords``) are reused. Avoids degenerate zero
        Jacobians on degree-0 single-point pressure meshes (``order == 2``).

    Returns:
      Initialized ``StokesPressure`` PyTree (sharded across ``axis_name`` when
      ``premesh`` is partitioned).

    Raises:
      ValueError: If ``order < 2``.
    """
    if order < 2:
      raise ValueError(
          f'StokesPressure requires velocity order >= 2; got {order}.'
      )
    gridpoints_1d = Nodes1D.create(
        num_points=order - 1, node_type=NodeType.GAUSS_LEGENDRE
    )
    pmesh = refine_premesh(premesh, gridpoints_1d=gridpoints_1d).finalize(
        axis_name=axis_name, jax_mesh=jax_mesh, devices=devices
    )
    if geometry_fespace is not None or order == 2:
      if geometry_fespace is not None:
        geom = geometry_fespace
      else:
        geom_mesh = premesh.finalize(
            axis_name=pmesh.axis_name,
            jax_mesh=pmesh.jax_mesh,
            devices=None if premesh.is_partitioned() else devices,
        )
        geom = FiniteElementSpace.create(mesh=geom_mesh, quadrature=quadrature)
      interpolator = BarycentricInterpolator(
          ndim=pmesh.ndim,
          gridpoints_1d=pmesh.gridpoints_1d,
          evalpoints_1d=quadrature.nodes,
      )
      pspace = FiniteElementSpace(
          mesh=pmesh,
          quadrature=quadrature,
          interpolator=interpolator,
          invjacs=geom.invjacs,
          jacdets=geom.jacdets,
          quad_coords=geom.quad_coords,
      )
    else:
      pspace = FiniteElementSpace.create(mesh=pmesh, quadrature=quadrature)
    return cls(pspace=pspace)

  @property
  def mesh(self) -> Mesh:
    """Underlying pressure ``Mesh``."""
    return self.pspace.mesh

  def gather(self, p: jax.Array) -> jax.Array:
    """Gathers scalar nodal pressure ``p`` onto pressure elements.

    Args:
      p: 1D pressure array of shape ``(num_pnodes,)``.

    Returns:
      2D array of shape ``(num_elements, num_pnodes_per_element)``.
    """
    return self.pspace.mesh.gather(p)

  def scatter(self, p_local: jax.Array) -> jax.Array:
    """Scatter-adds element-local pressure values onto pressure nodes.

    Args:
      p_local: 2D array of shape ``(num_elements, num_pnodes_per_element)``.

    Returns:
      1D pressure array of shape ``(num_pnodes,)``.
    """
    return self.pspace.mesh.scatter(p_local)

  def B(self, p: jax.Array) -> jax.Array:
    """Applies the pressure mass operator to ``p``.

    Args:
      p: Nodal pressure of shape ``(num_pnodes,)`` (or sharded with leading
        ``num_partitions``).

    Returns:
      Pressure mass covector matching the shape and dtype of ``p``.
    """
    if self.pspace.mesh.has_partition_dim():
      return self.pspace.mesh.jit(lambda sp, x: sp.B(x))(self, p)

    def _mass_form(u: QFunction, v: QFunction) -> QFunction:
      return lambda x: u(x) * v(x)

    u = self.pspace.scalar_function(self.gather(p))
    v = self.pspace.scalar_function(None)
    return self.scatter(self.pspace.local_covector(_mass_form, (u, v)))

  def exchange(self, p: jax.Array) -> jax.Array:
    """Applies direct-stiffness summation :math:`Q Q^T` to ``p``.

    Args:
      p: Nodal pressure of shape ``(num_pnodes,)`` (or sharded with leading
        ``num_partitions``).

    Returns:
      Exchanged pressure array matching the shape and dtype of ``p``.
    """
    return self.pspace.mesh.exchange(p)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class StokesVelocity:
  r"""Continuous :math:`\mathbb{P}_N` Gauss-Lobatto-Legendre velocity space.

  Attributes:
    vspace: ``FiniteElementSpace`` on ``order + 1`` GLL nodes with collocated
      GLL quadrature.
    overint_space: ``FiniteElementSpace`` sharing ``vspace.mesh`` with ``order +
      1 + num_convection_overint_nodes`` GLL quadrature points for de-aliased
      convection evaluation.
    interior_mask: Mask of shape ``(num_nodes, 1)`` (or ``(num_partitions,
      num_nodes, 1)`` when sharded) zeroing Dirichlet and padded nodes.
    diag_qqt: Nodal element multiplicity :math:`\mathrm{diag}(Q Q^T)` after full
      periodic and inter-partition exchange (``0`` on padded nodes).
    num_convection_overint_nodes: Number of additional 1D GLL quadrature points
      used in ``overint_space`` (static metadata).
  """

  vspace: FiniteElementSpace
  overint_space: FiniteElementSpace
  interior_mask: jax.Array
  diag_qqt: jax.Array
  num_convection_overint_nodes: int = dataclasses.field(
      default=2, metadata={'static': True}
  )

  def replace(self, **changes: Any) -> Self:
    """Returns a copy of this ``StokesVelocity`` with updated fields.

    Args:
      **changes: Field names and replacement values forwarded to
        ``dataclasses.replace``.

    Returns:
      New ``StokesVelocity`` instance with ``changes`` applied.
    """
    return dataclasses.replace(self, **changes)

  @classmethod
  def create(
      cls,
      premesh: Premesh,
      order: int,
      boundary_conditions: BoundaryConditions,
      num_convection_overint_nodes: int = 2,
      *,
      axis_name: AxisName | None = None,
      jax_mesh: sharding.Mesh | None = None,
      devices: Sequence[jax.Device] | None = None,
  ) -> Self:
    """Constructs a ``StokesVelocity`` on ``order + 1`` GLL nodes.

    Args:
      premesh: First-order ``Premesh`` (single-device or partitioned).
      order: Velocity polynomial order ``N`` (at least 1).
      boundary_conditions: Mapping from physical-group name to ``(BCType,
        value)`` pairs.
      num_convection_overint_nodes: Non-negative extra 1D quadrature points for
        convection overintegration. Defaults to ``2``.
      axis_name: Optional partition mesh axis name forwarded to
        ``Premesh.finalize``; must be ``None`` when unpartitioned.
      jax_mesh: Optional ``jax.sharding.Mesh`` forwarded to
        ``Premesh.finalize``; must be ``None`` when unpartitioned.
      devices: Optional explicit device sequence used when auto-creating a mesh
        in ``Premesh.finalize``.

    Returns:
      Initialized ``StokesVelocity`` PyTree (sharded across ``axis_name`` when
      ``premesh`` is partitioned).

    Raises:
      ValueError: If ``order < 1`` or ``num_convection_overint_nodes < 0``.
    """
    if order < 1:
      raise ValueError(f'Velocity order must be >= 1; got {order}.')
    if num_convection_overint_nodes < 0:
      raise ValueError(
          'num_convection_overint_nodes must be non-negative; got'
          f' {num_convection_overint_nodes}.'
      )

    gridpoints_1d = Nodes1D.create(
        num_points=order + 1, node_type=NodeType.GAUSS_LOBATTO_LEGENDRE
    )
    vmesh = refine_premesh(premesh, gridpoints_1d=gridpoints_1d).finalize(
        axis_name=axis_name, jax_mesh=jax_mesh, devices=devices
    )
    vspace = FiniteElementSpace.create(
        mesh=vmesh,
        quadrature=Quadrature1D.create_from_nodes_1d(gridpoints_1d),
    )

    for group, (bctype, _) in boundary_conditions.items():
      if not isinstance(bctype, BCType):
        raise TypeError(
            f'Expected BCType for group {group!r}; got'
            f' {type(bctype).__name__}: {bctype!r}.'
        )
    bc_groups = tuple(
        group
        for group, (bctype, _) in boundary_conditions.items()
        if bctype == BCType.DIRICHLET
    )
    filtered_bcs: BoundaryConditions = {
        group: (BCType.DIRICHLET, 0.0) for group in bc_groups
    }
    if vmesh.has_partition_dim():
      interior_mask = vmesh.jit(
          lambda m: dirichlet_bc(m, filtered_bcs)[:, jnp.newaxis]
      )(vmesh)
    else:
      interior_mask = dirichlet_bc(vmesh, filtered_bcs)[:, jnp.newaxis]

    overint_gridpoints_1d = Nodes1D.create(
        num_points=gridpoints_1d.num_points + num_convection_overint_nodes,
        node_type=NodeType.GAUSS_LOBATTO_LEGENDRE,
    )
    overint_space = FiniteElementSpace.create(
        mesh=vmesh,
        quadrature=Quadrature1D.create_from_nodes_1d(overint_gridpoints_1d),
    )
    diag_qqt = vmesh.nodal_multiplicity(dtype=vmesh.node_coords.dtype)

    return cls(
        vspace=vspace,
        overint_space=overint_space,
        interior_mask=interior_mask,
        diag_qqt=diag_qqt,
        num_convection_overint_nodes=num_convection_overint_nodes,
    )

  @property
  def local_shape(self) -> tuple[int, int, int]:
    """Per-partition element-local velocity array shape ``(E, N_e, ndim)``."""
    return (
        self.vspace.mesh.num_elements,
        self.vspace.mesh.num_nodes_per_element,
        self.vspace.mesh.ndim,
    )

  @property
  def mesh(self) -> Mesh:
    """Underlying velocity ``Mesh``."""
    return self.vspace.mesh

  def gather(self, u: jax.Array) -> jax.Array:
    """Gathers vector nodal velocity ``u`` onto velocity elements.

    Args:
      u: Nodal velocity of shape ``(num_vnodes, ndim)``.

    Returns:
      Element-local velocity of shape ``(num_elements, num_vnodes_elem, ndim)``.
    """
    return vmap(self.vspace.mesh.gather, in_axes=-1, out_axes=-1)(u)

  def scatter(self, u_local: jax.Array) -> jax.Array:
    """Scatter-adds element-local velocity ``u_local`` onto velocity nodes.

    Args:
      u_local: Array of shape ``(num_elements, num_vnodes_elem, ndim)``.

    Returns:
      Unassembled nodal velocity of shape ``(num_vnodes, ndim)``.
    """
    return vmap(self.vspace.mesh.scatter, in_axes=-1, out_axes=-1)(u_local)

  def exchange(self, u: jax.Array) -> jax.Array:
    """Applies direct-stiffness summation componentwise to ``u``.

    Args:
      u: Nodal velocity of shape ``(num_vnodes, ndim)`` (or sharded with leading
        ``num_partitions``).

    Returns:
      Exchanged velocity array matching the shape and dtype of ``u``.
    """
    if self.vspace.mesh.has_partition_dim() and u.ndim == 3:
      return self.vspace.mesh.jit(lambda sv, x: sv.exchange(x))(self, u)
    return vmap(self.vspace.mesh.exchange, in_axes=-1, out_axes=-1)(u)

  def C(self, u: jax.Array) -> jax.Array:
    r"""Applies overintegrated convection :math:`(u \cdot \nabla) u`.

    Args:
      u: Nodal velocity of shape ``(num_vnodes, ndim)`` (or sharded with leading
        ``num_partitions``).

    Returns:
      Unassembled Dirichlet-masked convection covector matching ``u``.
    """
    if self.vspace.mesh.has_partition_dim():
      return self.vspace.mesh.jit(lambda sv, x: sv.C(x))(self, u)
    cu_local = self.C_local(self.gather(u))
    return _mul_vma(self.interior_mask, self.scatter(cu_local))

  def A_local(self, u_local: jax.Array) -> jax.Array:
    """Assembles the element-local vector stiffness covector.

    Args:
      u_local: Element-local velocity of shape ``self.local_shape``.

    Returns:
      Element-local stiffness covector matching ``u_local``.
    """

    def _stiffness_form(u: QFunction, v: QFunction) -> QFunction:
      return lambda x: jnp.einsum('ij,ij->', grad(u)(x), grad(v)(x))

    u = self.vspace.vector_function(u_local)
    v = self.vspace.vector_function(None)
    return self.vspace.local_covector(_stiffness_form, (u, v))

  def B_local(self, u_local: jax.Array) -> jax.Array:
    """Assembles the element-local vector mass covector.

    Args:
      u_local: Element-local velocity of shape ``self.local_shape``.

    Returns:
      Element-local mass covector matching ``u_local``.
    """

    def _mass_form(u: QFunction, v: QFunction) -> QFunction:
      return lambda x: jnp.vdot(u(x), v(x))

    u = self.vspace.vector_function(u_local)
    v = self.vspace.vector_function(None)
    return self.vspace.local_covector(_mass_form, (u, v))

  def C_local(self, u_local: jax.Array) -> jax.Array:
    """Assembles the element-local overintegrated convection covector.

    Args:
      u_local: Element-local velocity of shape ``self.local_shape``.

    Returns:
      Element-local convection covector matching ``u_local``.
    """

    def _convection_form(u: QFunction, w: QFunction, v: QFunction) -> QFunction:
      return lambda x: jnp.einsum('i,ij,j->', u(x), grad(w)(x), v(x))

    u = self.overint_space.vector_function(u_local)
    v = self.overint_space.vector_function(None)
    return self.overint_space.local_covector(_convection_form, (u, u, v))


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class StokesSEM:
  r"""Spectral-element Stokes / Navier-Stokes operator suite (JAX PyTree).

  Supports both single-device and multi-device domain-partitioned execution.
  When created from a partitioned ``Premesh``, all velocity, pressure, and mass
  arrays are sharded on the same ``jax.sharding.Mesh`` and ``axis_name`` via
  ``NamedSharding(jax_mesh, PartitionSpec(axis_name))``. Methods may be called
  either inside ``sem.jit(...)`` / ``jax.shard_map(..., check_vma=True)`` (for
  multi-step ``lax.scan`` loops without host round-trips) or directly at top
  level on sharded velocity and pressure fields.

  Attributes:
    velocity: :math:`\mathbb{P}_N` GLL ``StokesVelocity`` space.
    pressure: :math:`\mathbb{P}_{N - 2}` GL ``StokesPressure`` space.
    velocity_mass_diag: Unassembled diagonal GLL velocity mass weights of shape
      ``(num_vnodes, ndim)`` locally (or ``(num_partitions, num_vnodes, ndim)``
      when sharded), matching ``velocity.mesh.node_coords.dtype``.
  """

  velocity: StokesVelocity
  pressure: StokesPressure
  velocity_mass_diag: jax.Array

  def replace(self, **changes: Any) -> Self:
    """Returns a copy of this ``StokesSEM`` with updated fields.

    Args:
      **changes: Field names and replacement values forwarded to
        ``dataclasses.replace``.

    Returns:
      New ``StokesSEM`` instance with ``changes`` applied.
    """
    return dataclasses.replace(self, **changes)

  @classmethod
  def create(
      cls,
      premesh: Premesh,
      boundary_conditions: BoundaryConditions,
      order: int,
      num_convection_overint_nodes: int = 2,
      *,
      axis_name: AxisName | None = None,
      jax_mesh: sharding.Mesh | None = None,
      devices: Sequence[jax.Device] | None = None,
  ) -> Self:
    """Creates a single-device or distributed ``StokesSEM`` solver.

    Args:
      premesh: First-order ``Premesh`` (``premesh.order == 1``). When
        ``premesh.is_partitioned()`` is ``True``, velocity and pressure spaces
        are co-partitioned and sharded onto ``(jax_mesh, axis_name)``.
      boundary_conditions: Mapping from physical-group label to ``(BCType,
        value)`` pairs.
      order: Velocity polynomial order ``N`` (at least 2); velocity uses ``order
        + 1`` GLL nodes and pressure uses ``order - 1`` GL nodes per axis.
      num_convection_overint_nodes: Non-negative extra 1D quadrature points for
        convection overintegration. Defaults to ``2``.
      axis_name: Optional partition axis name when ``premesh`` is partitioned
        (inferred automatically if a 1D ``jax_mesh`` is passed); must be
        ``None`` when unpartitioned.
      jax_mesh: Optional ``jax.sharding.Mesh`` for distributed placement
        (supports 1D and multi-axis meshes, ``AxisType.Auto`` and
        ``AxisType.Explicit``); must be ``None`` when unpartitioned.
      devices: Optional device list used when auto-building a 1D mesh for a
        partitioned ``premesh`` (cannot be combined with ``jax_mesh``).

    Returns:
      Initialized ``StokesSEM`` PyTree preserving ``premesh.node_coords.dtype``.

    Raises:
      ValueError: If ``premesh.order != 1``, ``order < 2``, or sharding options
        conflict with ``premesh.is_partitioned()``.
    """
    if premesh.order != 1:
      raise ValueError(f'Expected mesh order 1; got {premesh.order}.')
    if order < 2:
      raise ValueError(f'Expected spectral order >= 2; got {order}.')
    if num_convection_overint_nodes < 0:
      raise ValueError(
          'Expected num_convection_overint_nodes >= 0; got'
          f' {num_convection_overint_nodes}.'
      )

    quadrature = Quadrature1D.create(
        num_points=order + 1, quadrature_type=NodeType.GAUSS_LOBATTO_LEGENDRE
    )
    velocity = StokesVelocity.create(
        premesh,
        order,
        boundary_conditions,
        num_convection_overint_nodes,
        axis_name=axis_name,
        jax_mesh=jax_mesh,
        devices=devices,
    )
    # Co-locate pressure shards on the exact same device mesh and axis name.
    pressure_devices = None if velocity.mesh.is_partitioned() else devices
    pressure = StokesPressure.create(
        premesh,
        quadrature,
        order,
        axis_name=velocity.mesh.axis_name,
        jax_mesh=velocity.mesh.jax_mesh,
        devices=pressure_devices,
        geometry_fespace=velocity.vspace,
    )

    coord_dtype = velocity.mesh.node_coords.dtype

    def _compute_mass_diag(vel: StokesVelocity) -> jax.Array:
      ones = vma.ensure_matching_vma(
          jnp.ones(vel.local_shape, dtype=coord_dtype), vel.mesh.node_coords
      )
      return vel.scatter(vel.B_local(ones))

    if velocity.mesh.has_partition_dim():
      velocity_mass_diag = velocity.mesh.jit(_compute_mass_diag)(velocity)
    else:
      velocity_mass_diag = _compute_mass_diag(velocity)

    return cls(
        velocity=velocity,
        pressure=pressure,
        velocity_mass_diag=velocity_mass_diag,
    )

  @property
  def axis_name(self) -> AxisName | None:
    """Partition mesh axis name, or ``None`` when unpartitioned."""
    return self.velocity.mesh.axis_name

  @property
  def jax_mesh(self) -> sharding.Mesh | None:
    """Attached ``jax.sharding.Mesh``, or ``None`` when unsharded."""
    return self.velocity.mesh.jax_mesh

  @property
  def sharding(self) -> sharding.NamedSharding | None:
    """Per-partition ``NamedSharding``, or ``None`` when unsharded."""
    return self.velocity.mesh.sharding

  @property
  def replicated_sharding(self) -> sharding.NamedSharding | None:
    """Replicated ``NamedSharding`` on ``jax_mesh``, or ``None`` if absent."""
    return self.velocity.mesh.replicated_sharding

  def is_partitioned(self) -> bool:
    """Checks whether this solver is partitioned across a device mesh axis.

    Returns:
      ``True`` if ``self.axis_name`` is not ``None``, ``False`` otherwise.
    """
    return self.velocity.mesh.is_partitioned()

  def has_partition_dim(self) -> bool:
    """Checks whether dynamic solver fields carry their leading shard axis.

    Returns:
      ``True`` for a top-level sharded ``StokesSEM``, ``False`` when
      unpartitioned or inside ``sem.jit`` / ``jax.shard_map``.
    """
    return self.velocity.mesh.has_partition_dim()

  def jit(
      self,
      f: Callable[..., Any],
      *,
      in_specs: SpecTree | None = None,
      out_specs: SpecTree | None = None,
      static_argnames: Sequence[str] | None = None,
      donate_argnames: Sequence[str] | None = None,
      check_vma: bool = True,
  ) -> Callable[..., Any]:
    """Compiles ``f`` for unpartitioned or distributed execution on this solver.

    Delegates directly to ``self.velocity.mesh.jit``; see ``Mesh.jit`` for full
    argument and sharding semantics.

    Args:
      f: Per-partition callable to compile.
      in_specs: Optional input ``PartitionSpec`` tree(s).
      out_specs: Optional output ``PartitionSpec`` prefix tree.
      static_argnames: Optional compile-time static argument names (defaults to
        keyword-only parameters when ``None``).
      donate_argnames: Optional buffer-donated argument names.
      check_vma: Enables ``jax.shard_map`` VMA verification (default ``True``).

    Returns:
      JIT-compiled callable.
    """
    return self.velocity.mesh.jit(
        f,
        in_specs=in_specs,
        out_specs=out_specs,
        static_argnames=static_argnames,
        donate_argnames=donate_argnames,
        check_vma=check_vma,
    )

  def B(self, u: jax.Array) -> jax.Array:
    """Applies the unassembled masked diagonal velocity mass matrix ``B``.

    Args:
      u: Nodal velocity of shape ``(num_vnodes, ndim)`` (or sharded with leading
        ``num_partitions``).

    Returns:
      Unassembled mass covector matching ``u``.
    """
    return _mul_vma(
        _mul_vma(self.velocity.interior_mask, self.velocity_mass_diag), u
    )

  def Bi(self, u: jax.Array) -> jax.Array:
    """Applies the assembled inverse velocity mass operator ``B^{-1}``.

    Args:
      u: Unassembled velocity covector of shape ``(num_vnodes, ndim)`` (or
        sharded with leading ``num_partitions``).

    Returns:
      Continuous nodal velocity matching ``u`` (zero on padded sentinel nodes).
    """
    if self.has_partition_dim():
      return self.jit(lambda s, x: s.Bi(x))(self, u)
    inv_mass = _safe_reciprocal(self.velocity.exchange(self.velocity_mass_diag))
    return _mul_vma(inv_mass, self.velocity.exchange(u))

  def A(self, u: jax.Array) -> jax.Array:
    """Applies the unassembled masked velocity stiffness operator ``A``.

    Args:
      u: Nodal velocity of shape ``(num_vnodes, ndim)`` (or sharded with leading
        ``num_partitions``).

    Returns:
      Unassembled Dirichlet-masked stiffness covector matching ``u``.
    """
    if self.has_partition_dim():
      return self.jit(lambda s, x: s.A(x))(self, u)
    return _mul_vma(
        self.velocity.interior_mask,
        self.velocity.scatter(self.velocity.A_local(self.velocity.gather(u))),
    )

  def C(self, u: jax.Array) -> jax.Array:
    """Applies the unassembled masked overintegrated convection operator.

    Args:
      u: Nodal velocity of shape ``(num_vnodes, ndim)`` (or sharded with leading
        ``num_partitions``).

    Returns:
      Unassembled Dirichlet-masked convection covector matching ``u``.
    """
    return self.velocity.C(u)

  def D_local(self, u_local: jax.Array) -> jax.Array:
    """Assembles the element-local divergence covector ``D_local(u_local)``.

    Args:
      u_local: Element-local velocity of shape ``self.velocity.local_shape``.

    Returns:
      Element-local pressure-space divergence covector of shape
      ``(num_elements, num_pnodes_per_element)``.
    """

    def _div_form(v: QFunction, q: QFunction) -> QFunction:
      return lambda x: div(v)(x) * q(x)

    v = self.velocity.vspace.vector_function(u_local)
    q = self.pressure.pspace.scalar_function(None)
    return self.pressure.pspace.local_covector(_div_form, (v, q))

  def Dt_local(self, p_local: jax.Array) -> jax.Array:
    """Assembles the element-local pressure-gradient covector ``D^T_local``.

    Args:
      p_local: Element-local pressure of shape ``(num_elements,
        num_pnodes_per_element)``.

    Returns:
      Element-local velocity-space covector of shape
      ``self.velocity.local_shape``.
    """

    def _div_form(v: QFunction, q: QFunction) -> QFunction:
      return lambda x: div(v)(x) * q(x)

    v = self.velocity.vspace.vector_function(None)
    q = self.pressure.pspace.scalar_function(p_local)
    return self.velocity.vspace.local_covector(_div_form, (v, q))

  def D(self, u: jax.Array) -> jax.Array:
    """Applies the weak velocity divergence operator ``D``.

    Args:
      u: Nodal velocity of shape ``(num_vnodes, ndim)`` (or sharded with leading
        ``num_partitions``).

    Returns:
      Pressure-space divergence covector of shape ``(num_pnodes,)`` (or sharded
      with leading ``num_partitions``).
    """
    if self.has_partition_dim():
      return self.jit(lambda s, x: s.D(x))(self, u)
    return self.pressure.scatter(self.D_local(self.velocity.gather(u)))

  def Dt(self, p: jax.Array) -> jax.Array:
    """Applies the masked weak pressure-gradient operator ``D^T``.

    Args:
      p: Nodal pressure of shape ``(num_pnodes,)`` (or sharded with leading
        ``num_partitions``).

    Returns:
      Unassembled Dirichlet-masked velocity covector of shape
      ``(num_vnodes, ndim)`` (or sharded with leading ``num_partitions``).
    """
    if self.has_partition_dim():
      return self.jit(lambda s, x: s.Dt(x))(self, p)
    return _mul_vma(
        self.velocity.interior_mask,
        self.velocity.scatter(self.Dt_local(self.pressure.gather(p))),
    )

  def Q(self, u: jax.Array, dt: float, time_order: int) -> jax.Array:
    """Applies the scaled inverse mass operator ``Q = (dt / beta_k) B^{-1}``.

    Args:
      u: Unassembled velocity covector of shape ``(num_vnodes, ndim)`` (or
        sharded with leading ``num_partitions``).
      dt: Positive time-step size.
      time_order: BDF integration order ``k >= 1``.

    Returns:
      Scaled assembled velocity matching the shape and dtype of ``u``.
    """
    beta_k = float(bdfk_coeffs(time_order)[-1])
    scale = jnp.asarray(dt / beta_k, dtype=u.dtype)
    return _mul_vma(scale, self.Bi(u))

  def E(self, p: jax.Array, dt: float, time_order: int) -> jax.Array:
    """Applies the consistent pressure Schur operator ``E = D Q D^T``.

    Args:
      p: Nodal pressure of shape ``(num_pnodes,)`` (or sharded with leading
        ``num_partitions``).
      dt: Positive time-step size.
      time_order: BDF integration order ``k >= 1``.

    Returns:
      Pressure-space Schur-complement result matching ``p``.
    """
    if self.has_partition_dim():
      return self.jit(lambda s, x: s.E(x, dt=dt, time_order=time_order))(
          self, p
      )
    return self.D(self.Q(self.Dt(p), dt=dt, time_order=time_order))

  def stokes_one_step(
      self,
      us: Sequence[jax.Array],
      ps: Sequence[jax.Array],
      f: ArrayLike,
      mu: float,
      dt: float,
      time_order: int,
      alpha: float = 0.05,
      u_boundary: jax.Array | None = None,
      pressure_preconditioner: Preconditioner | None = None,
      project_out_nullspace: bool = True,
      tol: float = 1e-8,
      atol: float = 0.0,
  ) -> tuple[jax.Array, jax.Array, StepAux]:
    r"""Advances the unsteady Stokes/Navier-Stokes system by one BDF step.

    Uses the algebraic fractional-step pressure-correction factorization of [1]:

      1. Extrapolate pressure linearly: ``p_ext = 2 p^{n-1} - p^{n-2}`` (using
         ``ps[-2:]``).
      2. Solve the Helmholtz equation ``H u* = f + D^T p_ext - B (sum_{j < k}
         beta_j u^{n - k + j} / dt)`` with ``H = (beta_k / dt) B + mu A`` via
         implicit-adjoint conjugate gradients.
      3. Apply modal-like GLL interpolation filter ``filter(u*, alpha=alpha)``.
      4. Solve the pressure Schur-complement equation ``D Q D^T dp = -D u*``
         with ``Q = (dt / beta_k) B^{-1}``.
      5. Project velocity and update pressure:
         ``u^n = u* + Q D^T dp``, ``p^n = p_ext + dp``.

    Differentiable end-to-end via implicit-adjoint conjugate gradients
    (``jax.lax.custom_linear_solve``, supporting ``jax.jvp``, ``jax.grad``, and
    ``jax.hessian``) on both single-device and distributed sharded meshes
    (with ``check_vma=True``). To solve full Navier-Stokes, incorporate
    extrapolated explicit convection ``-C(u)`` into ``f``.

    Args:
      us: Sequence of ``time_order`` previous velocity fields ordered from
        oldest to newest, each of shape ``(num_vnodes, ndim)`` (or sharded with
        leading ``num_partitions``).
      ps: Sequence of at least 2 (typically ``time_order``) previous pressure
        fields ordered from oldest to newest, each of shape ``(num_pnodes,)``
        (or sharded with leading ``num_partitions``).
      f: Either an unassembled velocity forcing covector matching ``us[-1]``
        shape, or a spatially uniform body force given as a scalar (such as
        ``0.0``) or vector of shape ``(ndim,)`` (which is broadcast and
        assembled via ``self.B(...)`` so results are invariant to partitioning
        and periodicity).
      mu: Dynamic/kinematic viscosity coefficient :math:`\nu`.
      dt: Positive time-step size :math:`\Delta t`.
      time_order: BDF time-integration order ``k >= 1``.
      alpha: Filter relaxation weight in ``[0, 1]`` (``0.0`` disables
        filtering). Defaults to ``0.05``.
      u_boundary: Optional inhomogeneous Dirichlet boundary velocity field
        matching ``us[-1]``. If ``None``, homogeneous Dirichlet conditions are
        used on Dirichlet groups.
      pressure_preconditioner: Optional SPD preconditioner for the pressure CG
        solve. When ``self`` is sharded, this callable executes inside
        ``self.jit(...)`` on per-partition ``(num_pnodes,)`` arrays with manual
        VMA axes and must be per-partition and VMA-safe (without capturing a
        top-level sharded ``StokesSEM``). If ``None`` and
        ``project_out_nullspace`` is ``True``, projects out the global constant
        pressure nullspace.
      project_out_nullspace: Whether to project out the constant pressure mode
        when ``pressure_preconditioner`` is ``None``. Defaults to ``True``.
      tol: Relative residual tolerance for both CG solves. Defaults to ``1e-8``.
      atol: Absolute residual tolerance for both CG solves. Defaults to ``0.0``.

    Returns:
      Tuple ``(u_next, p_next, aux)`` giving the updated velocity field,
      updated pressure field, and a dictionary with keys ``'u_star_info'`` and
      ``'dp_info'`` storing CG ``'residual'``, ``'num_iterations'``, and
      ``'breakdown'`` (as replicated scalars when executed on a sharded
      ``StokesSEM``).

    Raises:
      ValueError: If ``len(us) != time_order`` or ``len(ps) < 2``.
    """
    if isinstance(time_order, (bool, np.bool_)) or (
        isinstance(time_order, (np.ndarray, jax.Array))
        and time_order.dtype == jnp.bool_
    ):
      raise ValueError(f'Expected integer time_order >= 1; got {time_order!r}.')
    time_order = operator.index(time_order)
    if time_order < 1:
      raise ValueError(f'Expected integer time_order >= 1; got {time_order!r}.')
    if len(us) != time_order:
      raise ValueError(
          f'Expected {time_order} velocity states in us; got {len(us)}.'
      )
    if len(ps) < 2:
      raise ValueError(
          f'Expected at least 2 pressure states in ps; got {len(ps)}.'
      )
    if not isinstance(dt, jax.core.Tracer) and (
        isinstance(dt, (bool, np.bool_))
        or (isinstance(dt, (np.ndarray, jax.Array)) and dt.dtype == jnp.bool_)
        or not math.isfinite(float(dt))
        or float(dt) <= 0.0
    ):
      raise ValueError(f'Expected finite dt > 0; got {dt!r}.')
    if not isinstance(mu, jax.core.Tracer) and (
        isinstance(mu, (bool, np.bool_))
        or (isinstance(mu, (np.ndarray, jax.Array)) and mu.dtype == jnp.bool_)
        or not math.isfinite(float(mu))
        or float(mu) < 0.0
    ):
      raise ValueError(f'Expected finite mu >= 0; got {mu!r}.')
    if not isinstance(alpha, jax.core.Tracer) and (
        isinstance(alpha, (bool, np.bool_))
        or (
            isinstance(alpha, (np.ndarray, jax.Array))
            and alpha.dtype == jnp.bool_
        )
        or not math.isfinite(float(alpha))
        or not (0.0 <= float(alpha) <= 1.0)
    ):
      raise ValueError(f'Expected finite alpha in [0, 1]; got {alpha!r}.')
    if not isinstance(tol, jax.core.Tracer) and (
        isinstance(tol, (bool, np.bool_))
        or (isinstance(tol, (np.ndarray, jax.Array)) and tol.dtype == jnp.bool_)
        or not math.isfinite(float(tol))
        or float(tol) < 0.0
    ):
      raise ValueError(f'Expected finite tol >= 0; got {tol!r}.')
    if not isinstance(atol, jax.core.Tracer) and (
        isinstance(atol, (bool, np.bool_))
        or (
            isinstance(atol, (np.ndarray, jax.Array))
            and atol.dtype == jnp.bool_
        )
        or not math.isfinite(float(atol))
        or float(atol) < 0.0
    ):
      raise ValueError(f'Expected finite atol >= 0; got {atol!r}.')

    if self.has_partition_dim():
      assert self.axis_name is not None
      part = sharding.PartitionSpec(self.axis_name)
      rep = sharding.PartitionSpec()
      f_shape = np.shape(f)
      is_broadcast_f = len(f_shape) == 0 or f_shape == (
          self.velocity.mesh.ndim,
      )
      f_arg: ArrayLike = (
          np.asarray(f)
          if is_broadcast_f and not isinstance(f, jax.Array)
          else f
      )
      f_spec = rep if is_broadcast_f else part
      in_specs = (part, part, part, f_spec, part)
      info_spec = {'residual': rep, 'num_iterations': rep, 'breakdown': rep}
      out_specs = (part, part, {'u_star_info': info_spec, 'dp_info': info_spec})

      def _local_step(
          local_sem: StokesSEM,
          local_us: tuple[jax.Array, ...],
          local_ps: tuple[jax.Array, ...],
          local_f: jax.Array,
          local_ub: jax.Array | None,
      ) -> tuple[jax.Array, jax.Array, StepAux]:
        return local_sem.stokes_one_step(
            local_us,
            local_ps,
            local_f,
            mu=mu,
            dt=dt,
            time_order=time_order,
            alpha=alpha,
            u_boundary=local_ub,
            pressure_preconditioner=pressure_preconditioner,
            project_out_nullspace=project_out_nullspace,
            tol=tol,
            atol=atol,
        )

      return self.jit(_local_step, in_specs=in_specs, out_specs=out_specs)(
          self, tuple(us), tuple(ps), f_arg, u_boundary
      )

    u_dtype = us[-1].dtype
    p_dtype = ps[-1].dtype

    ext_coeffs = extk_coeffs(k=1)
    p_ext_terms = [
        _mul_vma(jnp.asarray(float(ext_coeffs[-i]), dtype=p_dtype), ps[-i])
        for i in range(1, len(ext_coeffs) + 1)
    ]
    p_ext = functools.reduce(_add_vma, p_ext_terms)
    f_arr = jnp.asarray(f, dtype=u_dtype)
    if f_arr.ndim == 0 or f_arr.shape == (self.velocity.mesh.ndim,):
      is_host_zero = isinstance(
          f, (int, float, np.integer, np.floating, np.ndarray)
      ) and bool(np.all(np.asarray(f) == 0))
      if is_host_zero:
        rhs = self.Dt(p_ext)
      else:
        f_nodal = jnp.broadcast_to(
            vma.ensure_matching_vma(f_arr, us[-1]), us[-1].shape
        )
        rhs = _add_vma(self.B(f_nodal), self.Dt(p_ext))
    elif f_arr.shape == us[-1].shape:
      rhs = _add_vma(f_arr, self.Dt(p_ext))
    else:
      raise ValueError(
          f'Expected f of shape {us[-1].shape!r}, scalar, or'
          f' ({self.velocity.mesh.ndim},); got shape {f_arr.shape!r}.'
      )

    bdf_all = bdfk_coeffs(time_order)
    beta_hist = bdf_all[:-1]
    beta_k = float(bdf_all[-1])
    helmholtz_mass = jnp.asarray(beta_k / dt, dtype=u_dtype)
    visc = jnp.asarray(mu, dtype=u_dtype)
    inv_dt = jnp.asarray(1.0 / dt, dtype=u_dtype)
    helmholtz_args = (self, helmholtz_mass, visc)

    hist_terms = [
        _mul_vma(jnp.asarray(float(coef), dtype=u_dtype), u_prev)
        for coef, u_prev in zip(beta_hist, us, strict=True)
    ]
    u_hist = functools.reduce(_add_vma, hist_terms)
    rhs = _sub_vma(rhs, self.B(_mul_vma(inv_dt, u_hist)))
    if u_boundary is not None:
      rhs = _sub_vma(rhs, _helmholtz_matvec(helmholtz_args, u_boundary))

    u_star, u_star_info = _implicit_symmetric_cg(
        _helmholtz_matvec,
        _velocity_exchange_precond,
        tol,
        atol,
        self.axis_name,
        rhs,
        helmholtz_args,
    )
    if u_boundary is not None:
      u_star = _add_vma(u_star, u_boundary)

    u_star = self.filter(u_star, alpha=alpha)
    if u_boundary is not None:
      # Preserve exact prescribed Dirichlet boundary values after filtering.
      node_mask = self.velocity.mesh.node_mask(dtype=u_dtype)[:, jnp.newaxis]
      bnd_mask = _sub_vma(node_mask, self.velocity.interior_mask)
      u_star = _add_vma(
          _mul_vma(self.velocity.interior_mask, u_star),
          _mul_vma(bnd_mask, u_boundary),
      )

    q_scale = jnp.asarray(dt / beta_k, dtype=u_dtype)
    schur_args = (self, q_scale)
    schur_precond: Callable[[Any, jax.Array], jax.Array] | None
    schur_rhs_proj: Callable[[Any, jax.Array], jax.Array] | None = None
    if pressure_preconditioner is not None:
      user_precond = pressure_preconditioner
      schur_precond = lambda _args, r: user_precond(r)
    elif project_out_nullspace:
      schur_precond = _schur_nullspace_precond
      schur_rhs_proj = _schur_nullspace_rhs_proj
    else:
      schur_precond = None

    dp, dp_info = _implicit_symmetric_cg(
        _schur_matvec,
        schur_precond,
        tol,
        atol,
        self.axis_name,
        -self.D(u_star),
        schur_args,
        schur_rhs_proj,
    )
    if pressure_preconditioner is None and project_out_nullspace:
      # Enforce exact zero mass-weighted domain mean outside `custom_vjp` so
      # reverse-mode AD handles arbitrary pressure cotangents cleanly.
      dp = _pressure_project_out_nullspace(self, dp)

    aux: StepAux = {'u_star_info': u_star_info, 'dp_info': dp_info}
    u_next = _add_vma(u_star, _mul_vma(q_scale, self.Bi(self.Dt(dp))))
    p_next = _add_vma(p_ext, dp)
    return u_next, p_next, aux

  def filter(self, u: jax.Array, alpha: float = 0.05) -> jax.Array:
    """Applies Boyd-Fischer-Mullen interpolation filtering to velocity ``u``.

    Projects element velocity onto degree ``order - 1`` GLL nodes, interpolates
    back to degree ``order``, averages continuously across shared, periodic, and
    inter-partition interfaces via ``exchange``, and blends with weight
    ``alpha``. Preserves ``u.dtype`` and zeros padded sentinel nodes.

    Args:
      u: Nodal velocity of shape ``(num_vnodes, ndim)`` (or sharded with leading
        ``num_partitions``).
      alpha: Filter relaxation parameter in ``[0, 1]``. Defaults to ``0.05``.

    Returns:
      Filtered velocity ``jax.Array`` with the same shape and dtype as ``u``.
    """
    if not isinstance(alpha, jax.core.Tracer) and (
        isinstance(alpha, (bool, np.bool_))
        or (
            isinstance(alpha, (np.ndarray, jax.Array))
            and alpha.dtype == jnp.bool_
        )
        or not math.isfinite(float(alpha))
        or not (0.0 <= float(alpha) <= 1.0)
    ):
      raise ValueError(f'Expected finite alpha in [0, 1]; got {alpha!r}.')
    if self.has_partition_dim():
      return self.jit(lambda s, x: s.filter(x, alpha=alpha))(self, u)

    vmesh = self.velocity.mesh
    if not isinstance(alpha, jax.core.Tracer) and float(alpha) == 0.0:
      return _mul_vma(vmesh.node_mask(dtype=u.dtype)[:, jnp.newaxis], u)
    low_gridpoints = Nodes1D.create(
        num_points=vmesh.gridpoints_1d.num_points - 1,
        node_type=vmesh.gridpoints_1d.node_type,
    )
    low_interpolator = BarycentricInterpolator(
        ndim=vmesh.ndim,
        gridpoints_1d=vmesh.gridpoints_1d,
        evalpoints_1d=low_gridpoints,
    )
    high_interpolator = BarycentricInterpolator(
        ndim=vmesh.ndim,
        gridpoints_1d=low_gridpoints,
        evalpoints_1d=vmesh.gridpoints_1d,
    )

    def _filter_one_elem(x: jax.Array) -> jax.Array:
      return high_interpolator.interpolate(low_interpolator.interpolate(x))

    u_local = self.velocity.gather(u)
    filtered_local = vmap(vmap(_filter_one_elem), in_axes=-1, out_axes=-1)(
        u_local
    )
    # Zero padded sentinel elements before scattering.
    elem_mask = vmesh.element_mask()[:, jnp.newaxis, jnp.newaxis]
    filtered_local = vma.safe_where(
        elem_mask,
        filtered_local,
        jnp.zeros(filtered_local.shape, dtype=filtered_local.dtype),
    )
    inv_mult = _safe_reciprocal(self.velocity.diag_qqt.astype(u.dtype))[
        :, jnp.newaxis
    ]
    filtered_u = _mul_vma(
        inv_mult, self.velocity.exchange(self.velocity.scatter(filtered_local))
    )
    one_minus_alpha = jnp.asarray(1.0 - alpha, dtype=u.dtype)
    alpha_arr = jnp.asarray(alpha, dtype=u.dtype)
    blended = _add_vma(
        _mul_vma(one_minus_alpha, u), _mul_vma(alpha_arr, filtered_u)
    )
    return _mul_vma(vmesh.node_mask(dtype=u.dtype)[:, jnp.newaxis], blended)

  def vorticity(self, u: jax.Array) -> jax.Array:
    r"""Computes 2D vorticity :math:`\omega = \partial_x u_y - \partial_y u_x`.

    Averages elemental spectral derivatives across all shared, periodic, and
    inter-partition interface nodes via ``exchange`` and ``diag_qqt`` while
    zeroing padded sentinel nodes and promoting to
    ``jnp.result_type(u.dtype, self.velocity.mesh.node_coords.dtype)``.

    Args:
      u: 2D velocity field of shape ``(num_vnodes, 2)`` (or ``(num_partitions,
        num_vnodes, 2)`` when sharded).

    Returns:
      Scalar vorticity ``jax.Array`` of shape ``(num_vnodes,)`` (or
      ``(num_partitions, num_vnodes)`` when sharded) and dtype
      ``jnp.result_type(u.dtype, self.velocity.mesh.node_coords.dtype)``.

    Raises:
      ValueError: If the mesh is not 2-dimensional.
    """
    if self.velocity.mesh.ndim != 2:
      raise ValueError(
          'vorticity is only defined for 2D meshes; got'
          f' ndim={self.velocity.mesh.ndim}.'
      )
    if self.has_partition_dim():
      return self.jit(lambda s, x: s.vorticity(x))(self, u)

    u_fn = self.velocity.vspace.vector_function(self.velocity.gather(u))

    def _curl_2d(x: jax.Array) -> jax.Array:
      grad_ux = grad(u_fn)(x)
      skew = vma.ensure_matching_vma(
          jnp.asarray([[0, 1], [-1, 0]], dtype=grad_ux.dtype), grad_ux
      )
      return jnp.einsum(
          'ij,ij->', grad_ux, skew, precision=lax.Precision.HIGHEST
      )

    vmesh = self.velocity.vspace.mesh
    vort_local = self.velocity.vspace.evaluate(_curl_2d)
    elem_mask = vmesh.element_mask()[:, jnp.newaxis]
    vort_local = vma.safe_where(
        elem_mask,
        vort_local,
        jnp.zeros(vort_local.shape, dtype=vort_local.dtype),
    )
    inv_mult = _safe_reciprocal(
        self.velocity.diag_qqt.astype(vort_local.dtype)
    )
    return _mul_vma(inv_mult, vmesh.exchange(vmesh.scatter(vort_local)))
