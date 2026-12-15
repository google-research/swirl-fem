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

"""Single-device and distributed finite element Poisson solver."""

from collections.abc import Callable, Mapping
import math
from typing import TypeAlias

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
import numpy as np
from swirl_fem.communication import vma
from swirl_fem.core.fespace import BCType
from swirl_fem.core.fespace import FiniteElementSpace
from swirl_fem.core.fespace import grad
from swirl_fem.core.interpolation import NodeType
from swirl_fem.core.interpolation import Quadrature1D
from swirl_fem.core.mesh import Mesh
from swirl_fem.linalg.cg import implicit_symmetric_cg

BCValue: TypeAlias = ArrayLike | Callable[[jax.Array], jax.Array]
BoundaryConditions: TypeAlias = Mapping[str, tuple[BCType, BCValue]]


def _is_homogeneous_scalar_zero(value: BCValue) -> bool:
  """Returns whether ``value`` is a non-boolean numeric scalar equal to zero."""
  if isinstance(value, (bool, np.bool_)) or callable(value):
    return False
  if isinstance(value, (int, float, complex)):
    return value == 0
  if isinstance(value, jax.core.Tracer):
    return False
  if isinstance(value, (np.ndarray, np.generic, jax.Array)):
    if value.ndim != 0 or value.dtype == np.bool_:
      return False
    if not (
        np.issubdtype(value.dtype, np.number)
        or jnp.issubdtype(value.dtype, jnp.number)
    ):
      return False
    return bool(np.asarray(value).item() == 0)
  return False


def _validate_boundary_conditions(
    mesh: Mesh, boundary_conditions: BoundaryConditions
) -> tuple[tuple[str, BCType], ...]:
  """Validates homogeneous scalar boundary conditions against ``mesh``."""
  validated: list[tuple[str, BCType]] = []
  for physical_group, (bctype, bcvalue) in boundary_conditions.items():
    if not isinstance(bctype, BCType):
      raise TypeError(
          f'Expected BCType for group {physical_group!r}; got'
          f' {type(bctype).__name__}: {bctype!r}.'
      )
    if not _is_homogeneous_scalar_zero(bcvalue):
      raise NotImplementedError(
          'Only scalar-valued homogeneous boundary conditions are supported;'
          f' got {bcvalue!r} for group {physical_group!r}.'
      )
    if bctype == BCType.DIRICHLET and physical_group not in mesh.physical_masks:
      raise KeyError(
          f'Physical group {physical_group!r} not found in'
          f' mesh.physical_masks ({list(mesh.physical_masks)!r}).'
      )
    validated.append((physical_group, bctype))
  return tuple(validated)


def _mask_with_bc(w: jax.Array, interior_mask: jax.Array) -> jax.Array:
  """Multiplies nodal field ``w`` by ``interior_mask`` with aligned VMA."""
  axes = vma.union_varying_axes(w, interior_mask)
  return vma.ensure_varying(w, axes) * vma.ensure_varying(interior_mask, axes)


def _poisson_stiffness_matvec(
    op_args: tuple[FiniteElementSpace, jax.Array, jax.Array, jax.Array],
    u: jax.Array,
) -> jax.Array:
  """Evaluates masked unassembled stiffness ``A(u)`` for implicit-VJP PCG."""
  fespace, interior_mask, _, _ = op_args
  stiffness_form = lambda a, b: lambda x: jnp.vdot(grad(a)(x), grad(b)(x))
  u_fn = fespace.scalar_function(fespace.mesh.gather(u))
  v_fn = fespace.scalar_function(None)
  cov = fespace.local_covector(stiffness_form, (u_fn, v_fn))
  return _mask_with_bc(fespace.mesh.scatter(cov), interior_mask)


def _poisson_dirichlet_precond(
    op_args: tuple[FiniteElementSpace, jax.Array, jax.Array, jax.Array],
    r: jax.Array,
) -> jax.Array:
  """Applies masked direct-stiffness summation for Dirichlet Poisson solves."""
  fespace, interior_mask, _, _ = op_args
  return _mask_with_bc(fespace.mesh.exchange(r), interior_mask)


def _poisson_nullspace_precond(
    op_args: tuple[FiniteElementSpace, jax.Array, jax.Array, jax.Array],
    r: jax.Array,
) -> jax.Array:
  """Applies symmetric ``Q (I - N_glob^-1 1 1^T) Q^T`` for Neumann/periodic."""
  fespace, interior_mask, inv_copy_mult, safe_num_dofs = op_args
  assembled = _mask_with_bc(fespace.mesh.exchange(r), interior_mask)
  r_axes = vma.union_varying_axes(assembled, inv_copy_mult)
  asm_v = vma.ensure_varying(assembled, r_axes)
  inv_v = vma.ensure_varying(inv_copy_mult, r_axes)
  total = fespace.mesh.maybe_psum(jnp.sum(asm_v * inv_v))
  s_axes = vma.union_varying_axes(total, safe_num_dofs)
  mean = vma.ensure_varying(total, s_axes) * vma.reciprocal_vma(
      vma.ensure_varying(safe_num_dofs, s_axes)
  )
  return _mask_with_bc(asm_v - vma.ensure_varying(mean, r_axes), interior_mask)


def _poisson_nullspace_rhs_proj(
    op_args: tuple[FiniteElementSpace, jax.Array, jax.Array, jax.Array],
    b: jax.Array,
) -> jax.Array:
  """Projects ``b`` via ``D M b`` so ``1^T Q^T b_perp == 0`` before PCG."""
  _, interior_mask, inv_copy_mult, _ = op_args
  projected = _poisson_nullspace_precond(op_args, b)
  return _mask_with_bc(_mask_with_bc(projected, inv_copy_mult), interior_mask)


def _solve_poisson_local(
    mesh: Mesh,
    forcing: ArrayLike,
    bc_items: tuple[tuple[str, BCType], ...],
    *,
    rtol: float,
    atol: float,
) -> jax.Array:
  """Solves Poisson's equation on a local (unpartitioned or per-shard) mesh."""
  quadrature = Quadrature1D.create(
      num_points=mesh.order + (mesh.ndim + 1) // 2,
      quadrature_type=NodeType.GAUSS_LEGENDRE,
  )
  fespace = FiniteElementSpace.create(mesh, quadrature)

  dtype = fespace.jacdets.dtype
  forcing_arr = jnp.asarray(forcing, dtype=dtype)
  if forcing_arr.shape != (mesh.num_nodes,):
    raise ValueError(
        f'Expected forcing of shape ({mesh.num_nodes},), got'
        f' {forcing_arr.shape!r}.'
    )

  # Zero out padded sentinel nodes and homogeneous Dirichlet boundary nodes.
  raw_mask = mesh.node_mask(dtype=dtype)
  mask_axes = vma.union_varying_axes(
      fespace.jacdets,
      raw_mask,
      *[
          mesh.physical_masks[group]
          for group, bctype in bc_items
          if bctype == BCType.DIRICHLET
      ],
  )
  interior_mask = vma.ensure_varying(raw_mask, mask_axes)
  zeros = vma.ensure_varying(
      jnp.zeros(interior_mask.shape, dtype=dtype), mask_axes
  )
  for physical_group, bctype in bc_items:
    if bctype == BCType.DIRICHLET:
      group_mask = vma.ensure_varying(
          mesh.physical_masks[physical_group], mask_axes
      )
      interior_mask = vma.safe_where(group_mask, zeros, interior_mask)

  forcing_arr = vma.ensure_varying(forcing_arr, mask_axes)

  mass_form = lambda u, v: lambda x: u(x) * v(x)
  f_fn = fespace.scalar_function(mesh.gather(forcing_arr))
  v_fn = fespace.scalar_function(None)
  rhs = _mask_with_bc(
      mesh.scatter(fespace.local_covector(mass_form, (f_fn, v_fn))),
      interior_mask,
  )

  scalar_one = vma.ensure_varying(
      jnp.ones((), dtype=dtype),
      mask_axes
      if mesh.axis_name is None
      else mask_axes - frozenset({mesh.axis_name}),
  )
  has_dirichlet = any(bctype == BCType.DIRICHLET for _, bctype in bc_items)
  if has_dirichlet:
    precond = _poisson_dirichlet_precond
    rhs_proj = None
    op_args = (fespace, interior_mask, zeros, scalar_one)
  else:
    # For pure Neumann or periodic problems, apply the symmetric positive
    # semi-definite operator `Q (I - (1 / N_glob) 1 1^T) Q^T`, weighting each
    # active local node by the reciprocal of its global copy multiplicity
    # `exchange(interior_mask)` so the projected inner product is exact and
    # invariant to domain partitioning and periodicity.
    ones = vma.ensure_varying(
        jnp.ones(interior_mask.shape, dtype=dtype), mask_axes
    )
    copy_mult = vma.ensure_varying(
        _mask_with_bc(mesh.exchange(interior_mask), interior_mask), mask_axes
    )
    has_dof = copy_mult > zeros
    safe_mult = vma.safe_where(has_dof, copy_mult, ones)
    inv_copy_mult = vma.safe_where(
        has_dof, vma.reciprocal_vma(safe_mult), zeros
    )
    num_global_dofs = mesh.maybe_psum(jnp.sum(inv_copy_mult))
    scalar_zero = vma.ensure_matching_vma(
        jnp.zeros((), dtype=dtype), num_global_dofs
    )
    one_dof = vma.ensure_matching_vma(
        jnp.ones((), dtype=dtype), num_global_dofs
    )
    safe_num_dofs = vma.safe_where(
        num_global_dofs > scalar_zero, num_global_dofs, one_dof
    )
    precond = _poisson_nullspace_precond
    rhs_proj = _poisson_nullspace_rhs_proj
    op_args = (fespace, interior_mask, inv_copy_mult, safe_num_dofs)

  solution, _ = implicit_symmetric_cg(
      _poisson_stiffness_matvec,
      precond,
      rtol,
      atol,
      mesh.axis_name,
      rhs,
      op_args,
      rhs_proj,
  )
  return solution


def solve_poisson(
    mesh: Mesh,
    forcing: ArrayLike,
    boundary_conditions: BoundaryConditions,
    rtol: float = 1e-5,
    atol: float = 0.0,
) -> jax.Array:
  r"""Solves Poisson's equation :math:`-\nabla^2 u = f` on ``mesh``.

  Discretizes the weak formulation [1]: find :math:`u_h \in V_h` such that

  .. math::

    \int_\Omega \nabla u_h \cdot \nabla v_h \, d\Omega
    = \int_\Omega f_h v_h \, d\Omega \quad \forall v_h \in V_h,

  using matrix-free preconditioned conjugate gradients with direct-stiffness
  summation ``mesh.exchange`` (and global constant-mode projection when no
  Dirichlet boundary conditions are imposed). Executes seamlessly on
  single-device, periodic, per-partition (inside ``jax.shard_map`` /
  ``mesh.jit``), and top-level distributed sharded ``Mesh`` instances (including
  unevenly padded partitions), preserving ``mesh.node_coords.dtype``.

  Args:
    mesh: ``Mesh`` defining the computational domain (single-device or sharded).
    forcing: Nodal right-hand-side values of shape ``(mesh.num_nodes,)`` (or
      ``(mesh.num_partitions, mesh.num_nodes)`` when ``mesh`` carries a leading
      partition dimension).
    boundary_conditions: Mapping from physical-group name in
      ``mesh.physical_masks`` to ``(BCType, value)`` pairs. Currently supports
      homogeneous scalar values (``0`` / ``0.0``); omitting boundaries imposes
      natural homogeneous Neumann conditions (or periodic conditions on
      periodically linked facets).
    rtol: Relative residual convergence tolerance for conjugate gradients.
      Defaults to ``1e-5``.
    atol: Absolute residual convergence tolerance for conjugate gradients.
      Defaults to ``0.0``.

  Returns:
    Nodal solution ``jax.Array`` matching ``mesh.node_indices.shape`` and
    ``mesh.node_coords.dtype`` (carrying ``mesh.sharding`` when ``mesh`` is a
    top-level sharded ``Mesh``).

  Raises:
    NotImplementedError: If any boundary condition value is non-homogeneous or
      non-scalar.
    KeyError: If a Dirichlet group name is absent from ``mesh.physical_masks``.
    ValueError: If ``forcing`` does not match the nodal shape of ``mesh``.

  References:
    [1] Elman, H. C., Silvester, D. J., & Wathen, A. J. (2005). Finite Elements
        and Fast Iterative Solvers: with Applications in Incompressible Fluid
        Dynamics. Oxford University Press.
  """
  if not isinstance(rtol, jax.core.Tracer):
    if (
        isinstance(rtol, (bool, np.bool_))
        or (
            isinstance(rtol, (np.ndarray, jax.Array))
            and rtol.dtype == jnp.bool_
        )
        or not (math.isfinite(float(rtol)) and float(rtol) >= 0.0)
    ):
      raise ValueError(f'rtol must be finite and non-negative; got {rtol!r}.')
  if not isinstance(atol, jax.core.Tracer):
    if (
        isinstance(atol, (bool, np.bool_))
        or (
            isinstance(atol, (np.ndarray, jax.Array))
            and atol.dtype == jnp.bool_
        )
        or not (math.isfinite(float(atol)) and float(atol) >= 0.0)
    ):
      raise ValueError(f'atol must be finite and non-negative; got {atol!r}.')
  bc_items = _validate_boundary_conditions(mesh, boundary_conditions)
  if mesh.has_partition_dim():
    return mesh.jit(
        lambda m, f: _solve_poisson_local(m, f, bc_items, rtol=rtol, atol=atol)
    )(mesh, forcing)
  return _solve_poisson_local(mesh, forcing, bc_items, rtol=rtol, atol=atol)
