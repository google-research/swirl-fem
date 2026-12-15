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

"""Interpolation and quadrature on tensor-product reference elements."""

from __future__ import annotations

import dataclasses
import enum
import functools
from typing import Any, Self

import jax
from jax import lax
import jax.numpy as jnp
from jax.typing import ArrayLike
import numpy as np
import scipy.special
from swirl_fem.communication import vma


def _freeze_1d_float_array(values: ArrayLike) -> np.ndarray:
  """Returns an immutable 1D float64 ``np.ndarray`` with ``-0.0`` normalized."""
  arr = np.array(values, dtype=np.float64, copy=True)
  if arr.ndim != 1:
    raise ValueError(f'Expected a 1D array; got shape {arr.shape!r}.')
  # Normalize negative zero so exact equality and byte hashing agree.
  arr = arr + 0.0
  arr.setflags(write=False)
  return arr


@enum.unique
class NodeType(enum.Enum):
  """Distribution families of 1D collocation or quadrature nodes on [-1, 1]."""

  NEWTON_COTES = 'newton_cotes'
  GAUSS_LEGENDRE = 'gauss_legendre'
  GAUSS_LOBATTO_LEGENDRE = 'gauss_lobatto_legendre'
  SINGLE = 'single_point'


@dataclasses.dataclass(frozen=True, eq=False)
class Nodes1D:
  """Immutable sequence of 1D nodes on the reference interval ``[-1, 1]``.

  Supports value-based equality and hashing so instances may be stored directly
  as static metadata fields in JAX PyTrees.

  Attributes:
    num_points: Number of 1D nodes (at least 1).
    node_type: Distribution family of the nodes.
    node_values: Read-only 1D ``float64`` ``np.ndarray`` of shape
      ``(num_points,)`` containing the node coordinates in ``[-1, 1]``.
  """

  num_points: int
  node_type: NodeType
  node_values: np.ndarray

  def __post_init__(self) -> None:
    if self.num_points < 1:
      raise ValueError(f'num_points must be at least 1; got {self.num_points}.')
    frozen = _freeze_1d_float_array(self.node_values)
    if frozen.shape != (self.num_points,):
      raise ValueError(
          f'node_values shape {frozen.shape!r} does not match'
          f' num_points={self.num_points}.'
      )
    object.__setattr__(self, 'node_values', frozen)

  def replace(self, **changes: Any) -> Self:
    """Returns a copy of this ``Nodes1D`` with specified fields updated.

    Args:
      **changes: Field names and replacement values forwarded to
        ``dataclasses.replace``.

    Returns:
      New ``Nodes1D`` instance with ``changes`` applied.
    """
    return dataclasses.replace(self, **changes)

  @classmethod
  def create_single_point(cls, node_value: ArrayLike) -> Self:
    """Creates a ``Nodes1D`` containing a single evaluation point.

    Args:
      node_value: Scalar coordinate on ``[-1, 1]``.

    Returns:
      A ``Nodes1D`` with ``num_points=1`` and ``node_type=NodeType.SINGLE``.

    Raises:
      ValueError: If ``node_value`` is not a scalar.
    """
    scalar = np.asarray(node_value, dtype=np.float64)
    if scalar.ndim != 0:
      raise ValueError(
          f'Expected a scalar node_value; got shape {scalar.shape!r}.'
      )
    return cls(
        num_points=1,
        node_type=NodeType.SINGLE,
        node_values=np.array([float(scalar)], dtype=np.float64),
    )

  @classmethod
  def create(cls, num_points: int, node_type: NodeType) -> Self:
    """Creates a ``Nodes1D`` with ``num_points`` nodes of ``node_type``.

    Args:
      num_points: Number of 1D nodes. Must be ``>= 1`` for ``GAUSS_LEGENDRE``
        and ``>= 2`` for ``NEWTON_COTES`` and ``GAUSS_LOBATTO_LEGENDRE``.
      node_type: Desired 1D node distribution family (not ``NodeType.SINGLE``;
        use ``create_single_point`` instead).

    Returns:
      A ``Nodes1D`` instance with sorted node coordinates on ``[-1, 1]``.

    Raises:
      ValueError: If ``num_points`` is out of range or ``node_type`` is
        unsupported.
    """
    if num_points < 1:
      raise ValueError(f'num_points must be at least 1; got {num_points}.')
    if node_type == NodeType.NEWTON_COTES:
      if num_points < 2:
        raise ValueError(
            f'NEWTON_COTES requires num_points >= 2; got {num_points}.'
        )
      node_values = np.linspace(-1.0, 1.0, num=num_points, dtype=np.float64)
    elif node_type == NodeType.GAUSS_LEGENDRE:
      node_values, _ = np.polynomial.legendre.leggauss(deg=num_points)
    elif node_type == NodeType.GAUSS_LOBATTO_LEGENDRE:
      if num_points < 2:
        raise ValueError(
            'GAUSS_LOBATTO_LEGENDRE requires num_points >= 2; got'
            f' {num_points}.'
        )
      # Interior GLL nodes are roots of P'_{n-1}, which coincide with the
      # Gauss-Jacobi nodes for alpha = beta = 1.
      # See https://mathworld.wolfram.com/LobattoQuadrature.html.
      if num_points == 2:
        inner_nodes = np.array([], dtype=np.float64)
      else:
        inner_nodes, _ = scipy.special.roots_jacobi(
            num_points - 2, alpha=1, beta=1
        )
      node_values = np.concatenate([[-1.0], inner_nodes, [1.0]])
    else:
      raise ValueError(f'Node type not recognized: {node_type}.')

    return cls(
        num_points=num_points,
        node_type=node_type,
        node_values=node_values,
    )

  def is_continuous(self) -> bool:
    """Checks whether the nodes include both endpoints ``-1`` and ``1``.

    Returns:
      ``True`` if ``node_values[0] == -1.0`` and ``node_values[-1] == 1.0``,
      ``False`` otherwise.
    """
    return bool(self.node_values[0] == -1.0 and self.node_values[-1] == 1.0)

  def __eq__(self, other: object) -> bool:
    """Returns whether ``other`` represents the same 1D node sequence."""
    if not isinstance(other, Nodes1D):
      return NotImplemented
    if self.node_type != other.node_type or self.num_points != other.num_points:
      return False
    return bool(np.array_equal(self.node_values, other.node_values))

  def __hash__(self) -> int:
    """Returns a hash consistent with ``__eq__``."""
    return hash((self.node_type, self.num_points, self.node_values.tobytes()))


@dataclasses.dataclass(frozen=True, eq=False)
class Quadrature1D:
  """Immutable 1D quadrature rule on the reference interval ``[-1, 1]``.

  Supports value-based equality and hashing so instances may be stored directly
  as static metadata fields in JAX PyTrees.

  Attributes:
    num_points: Number of 1D quadrature nodes.
    quadrature_type: Distribution family of the quadrature nodes.
    nodes: Underlying ``Nodes1D`` specifying quadrature coordinates.
    weights: Read-only 1D ``float64`` ``np.ndarray`` of shape ``(num_points,)``
      containing the quadrature weights on ``[-1, 1]``.
  """

  num_points: int
  quadrature_type: NodeType
  nodes: Nodes1D
  weights: np.ndarray

  def __post_init__(self) -> None:
    frozen = _freeze_1d_float_array(self.weights)
    if frozen.shape != (self.num_points,):
      raise ValueError(
          f'weights shape {frozen.shape!r} does not match'
          f' num_points={self.num_points}.'
      )
    object.__setattr__(self, 'weights', frozen)

  def replace(self, **changes: Any) -> Self:
    """Returns a copy of this ``Quadrature1D`` with specified fields updated.

    Args:
      **changes: Field names and replacement values forwarded to
        ``dataclasses.replace``.

    Returns:
      New ``Quadrature1D`` instance with ``changes`` applied.
    """
    return dataclasses.replace(self, **changes)

  @classmethod
  def create_from_nodes_1d(cls, nodes: Nodes1D) -> Self:
    """Constructs a ``Quadrature1D`` matching an existing ``Nodes1D``.

    Args:
      nodes: 1D quadrature node sequence of type ``GAUSS_LEGENDRE``,
        ``GAUSS_LOBATTO_LEGENDRE``, or ``NEWTON_COTES`` (composite trapezoidal).

    Returns:
      Corresponding ``Quadrature1D`` rule on ``[-1, 1]``.

    Raises:
      ValueError: If ``nodes.node_type`` is not a supported quadrature type.
    """
    if nodes.node_type == NodeType.GAUSS_LEGENDRE:
      if nodes.num_points < 1:
        raise ValueError(
            f'GAUSS_LEGENDRE requires num_points >= 1; got {nodes.num_points}.'
        )
      _, weights = np.polynomial.legendre.leggauss(deg=nodes.num_points)
    elif nodes.node_type == NodeType.GAUSS_LOBATTO_LEGENDRE:
      if nodes.num_points < 2:
        raise ValueError(
            'GAUSS_LOBATTO_LEGENDRE requires num_points >= 2; got'
            f' {nodes.num_points}.'
        )
      # See https://mathworld.wolfram.com/LobattoQuadrature.html.
      legendre_vals = scipy.special.eval_legendre(
          nodes.num_points - 1, nodes.node_values
      )
      weights = (2.0 / (nodes.num_points * (nodes.num_points - 1))) / np.square(
          legendre_vals
      )
    elif nodes.node_type == NodeType.NEWTON_COTES:
      if nodes.num_points < 2:
        raise ValueError(
            f'NEWTON_COTES requires num_points >= 2; got {nodes.num_points}.'
        )
      weights = (1.0 / (nodes.num_points - 1)) * np.array(
          [1.0] + (nodes.num_points - 2) * [2.0] + [1.0], dtype=np.float64
      )
    else:
      raise ValueError(f'Quadrature type not recognized: {nodes.node_type}.')
    return cls(
        num_points=nodes.num_points,
        quadrature_type=nodes.node_type,
        nodes=nodes,
        weights=weights,
    )

  @classmethod
  def create(cls, num_points: int, quadrature_type: NodeType) -> Self:
    """Creates a ``Quadrature1D`` with ``num_points`` points of the given type.

    Args:
      num_points: Number of quadrature points in 1D. Integrates polynomials up
        to degree ``2 * num_points - 1`` (Gauss-Legendre) or ``2 * num_points -
        3`` (Gauss-Lobatto-Legendre) exactly.
      quadrature_type: 1D quadrature family (``GAUSS_LEGENDRE``,
        ``GAUSS_LOBATTO_LEGENDRE``, or ``NEWTON_COTES``).

    Returns:
      A ``Quadrature1D`` object on ``[-1, 1]``.

    Raises:
      ValueError: If ``num_points`` is invalid or ``quadrature_type`` is
        unsupported.
    """
    return cls.create_from_nodes_1d(
        Nodes1D.create(num_points=num_points, node_type=quadrature_type)
    )

  def weights_nd(self, ndim: int) -> np.ndarray:
    """Computes flattened lexicographic ``ndim``-D tensor-product weights.

    Args:
      ndim: Spatial dimension (at least 1).

    Returns:
      1D ``float64`` ``np.ndarray`` of shape ``(num_points ** ndim,)``.

    Raises:
      ValueError: If ``ndim < 1``.
    """
    if ndim < 1:
      raise ValueError(f'ndim must be at least 1; got {ndim}.')
    return np.asarray(
        functools.reduce(np.outer, [self.weights] * ndim), dtype=np.float64
    ).reshape(-1)

  def __eq__(self, other: object) -> bool:
    """Returns whether ``other`` represents the same 1D quadrature rule."""
    if not isinstance(other, Quadrature1D):
      return NotImplemented
    return (
        self.num_points == other.num_points
        and self.quadrature_type == other.quadrature_type
        and self.nodes == other.nodes
        and bool(np.array_equal(self.weights, other.weights))
    )

  def __hash__(self) -> int:
    """Returns a hash consistent with ``__eq__``."""
    return hash((
        self.num_points,
        self.quadrature_type,
        self.nodes,
        self.weights.tobytes(),
    ))


def _signed_log_barycentric_weights(
    gridpoints_1d: Nodes1D,
) -> tuple[np.ndarray, np.ndarray]:
  """Returns normalized ``(signs, log_abs_weights)`` with ``max == 0``."""
  node_type = gridpoints_1d.node_type
  num_pts = gridpoints_1d.num_points
  if node_type == NodeType.SINGLE:
    return np.ones((1,), dtype=np.float64), np.zeros((1,), dtype=np.float64)
  signs = np.where(np.arange(num_pts) % 2 == 0, 1.0, -1.0)
  if node_type == NodeType.NEWTON_COTES:
    # Closed-form Eq. (5.1) from Berrut and Trefethen [1] in log-space so
    # high-order equispaced weights never overflow float64.
    order = num_pts - 1
    k = np.arange(num_pts, dtype=np.float64)
    log_abs = (
        scipy.special.gammaln(order + 1.0)
        - scipy.special.gammaln(k + 1.0)
        - scipy.special.gammaln(order - k + 1.0)
    )
  elif node_type == NodeType.GAUSS_LEGENDRE:
    # Eq. (1.4) from Wang, Huybrechs, and Vandewalle [3].
    quad = Quadrature1D.create(num_points=num_pts, quadrature_type=node_type)
    one_minus_x2 = (1.0 - quad.nodes.node_values) * (
        1.0 + quad.nodes.node_values
    )
    log_abs = 0.5 * (np.log(one_minus_x2) + np.log(quad.weights))
  elif node_type == NodeType.GAUSS_LOBATTO_LEGENDRE:
    # Eq. (1.6) from Wang, Huybrechs, and Vandewalle [3].
    quad = Quadrature1D.create(num_points=num_pts, quadrature_type=node_type)
    log_abs = 0.5 * np.log(quad.weights)
  else:
    raise ValueError(f'Gridpoint type not supported: {node_type}.')
  log_abs = np.asarray(log_abs - np.max(log_abs), dtype=np.float64)
  return signs, log_abs


def _as_inexact(x: jax.Array) -> jax.Array:
  """Promotes non-inexact arrays to the default floating-point dtype."""
  if jnp.issubdtype(x.dtype, jnp.inexact):
    return x
  return x.astype(jax.dtypes.canonicalize_dtype(jnp.float_))


@functools.lru_cache(maxsize=256)
def _cached_interpolation_matrix_1d(
    gridpoints_1d: Nodes1D, evalpoints_1d: Nodes1D
) -> np.ndarray:
  """Computes and caches the 1D Lagrange matrix ``L_{i, j} = l_j(eval_i)``."""
  signs, log_abs = _signed_log_barycentric_weights(gridpoints_1d)
  nodes = gridpoints_1d.node_values
  if len(nodes) == 1:
    mat = np.ones((evalpoints_1d.num_points, 1), dtype=np.float64)
    mat.setflags(write=False)
    return mat
  weights = signs * np.exp(log_abs)

  # Second barycentric formula, Eq. (4.2) in Berrut and Trefethen [1].
  # Short-circuit exact node hits at row level to avoid divide-by-zero; for
  # non-identical points near `nodes[j]`, shift log magnitudes when any weight
  # underflows so high-order rules stay free of NaN while preserving IEEE
  # backward stability (Section 7 of [1]).
  has_underflow = bool(np.any(weights == 0.0))

  def _evaluate_row(x: float) -> np.ndarray:
    exact_matches = np.flatnonzero(nodes == x)
    if exact_matches.size:
      row = np.zeros(len(nodes), dtype=np.float64)
      row[exact_matches[0]] = 1.0
      return row
    diff = x - nodes
    if has_underflow:
      log_mag = log_abs - np.log(np.abs(diff))
      terms = signs * np.sign(diff) * np.exp(log_mag - np.max(log_mag))
    else:
      terms = weights / diff
    return terms / np.sum(terms)

  mat = np.vstack([_evaluate_row(float(x)) for x in evalpoints_1d.node_values])
  mat.setflags(write=False)
  return mat


@functools.lru_cache(maxsize=256)
def _cached_differentiation_matrix_1d(gridpoints_1d: Nodes1D) -> np.ndarray:
  """Computes and caches the 1D nodal derivative matrix ``D_{i,j}``."""
  signs, log_abs = _signed_log_barycentric_weights(gridpoints_1d)
  nodes = gridpoints_1d.node_values
  num_pts = len(nodes)
  if num_pts == 1:
    zero_mat = np.zeros((1, 1), dtype=np.float64)
    zero_mat.setflags(write=False)
    return zero_mat

  # Eqs. (9.4) and (9.5) from Berrut and Trefethen [1] evaluated via log-weight
  # ratios to prevent intermediate overflow/0-over-0 across polynomial degrees.
  log_ratio = log_abs[np.newaxis, :] - log_abs[:, np.newaxis]
  delta = nodes[:, np.newaxis] - nodes[np.newaxis, :]
  eye = np.eye(num_pts, dtype=bool)
  with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
    off_log = np.where(eye, -np.inf, log_ratio - np.log(np.abs(delta)))
    off_sign = (signs[np.newaxis, :] * signs[:, np.newaxis]) * np.sign(delta)
    diff_matrix = np.where(eye, 0.0, off_sign * np.exp(off_log))
    diff_matrix[np.diag_indices(num_pts)] = -np.sum(diff_matrix, axis=1)
  if not np.all(np.isfinite(diff_matrix)):
    raise OverflowError(
        f'1D differentiation matrix for {gridpoints_1d!r} overflows float64.'
    )
  diff_matrix.setflags(write=False)
  return diff_matrix


def _contract_axis(tensor: jax.Array, mat: jax.Array, axis: int) -> jax.Array:
  """Contracts ``axis`` of ``tensor`` with axis 1 of 2D operator ``mat``."""
  contracted = lax.dot_general(
      mat,
      tensor,
      dimension_numbers=(((1,), (axis,)), ((), ())),
      precision=lax.Precision.HIGHEST,
  )
  return contracted if axis == 0 else jnp.moveaxis(contracted, 0, axis)


@dataclasses.dataclass(frozen=True)
class BarycentricInterpolator:
  r"""Barycentric Lagrange interpolator on the reference cube ``[-1, 1]^ndim``.

  Applies tensor-product value and gradient interpolation between nodal values
  at ``gridpoints_1d`` and evaluation points at ``evalpoints_1d`` via Orszag
  sum factorization in :math:`O(d\,p^{d + 1})` operations, preserving runtime
  ``jax.Array`` dtypes and manual-axis VMA annotations.

  Attributes:
    ndim: Spatial dimension of the reference domain (at least 1).
    gridpoints_1d: 1D source collocation nodes whose ``ndim``-fold tensor
      product forms the element gridpoints.
    evalpoints_1d: 1D target evaluation nodes whose ``ndim``-fold tensor product
      forms the evaluation points.

  References:
    [1] Berrut, J., & Trefethen, L. N. (2004). Barycentric Lagrange
        Interpolation. SIAM Review, 46(3), 501-517.
    [2] Higham, N. J. (2004). The numerical stability of barycentric Lagrange
        interpolation. IMA Journal of Numerical Analysis, 24(4), 547-556.
    [3] Wang, H., Huybrechs, D., & Vandewalle, S. (2014). Explicit barycentric
        weights for polynomial interpolation in the roots or extrema of
        classical orthogonal polynomials. Mathematics of Computation, 83(290),
        2893-2914. https://arxiv.org/abs/1202.0154
  """

  ndim: int
  gridpoints_1d: Nodes1D
  evalpoints_1d: Nodes1D

  def __post_init__(self) -> None:
    if self.ndim < 1:
      raise ValueError(f'ndim must be at least 1; got {self.ndim}.')

  def _barycentric_weights(self) -> np.ndarray:
    """Returns normalized 1D barycentric weights for ``self.gridpoints_1d``."""
    signs, log_abs = _signed_log_barycentric_weights(self.gridpoints_1d)
    return signs * np.exp(log_abs)

  def _interpolation_matrix_1d(self) -> np.ndarray:
    """Computes the 1D Lagrange matrix ``L_{i, j} = l_j(eval_i)``."""
    return _cached_interpolation_matrix_1d(
        self.gridpoints_1d, self.evalpoints_1d
    ).copy()

  def _differentiation_matrix_1d(self) -> np.ndarray:
    """Computes the 1D nodal differentiation matrix ``D_{i, j} = l'_j(x_i)``."""
    return _cached_differentiation_matrix_1d(self.gridpoints_1d).copy()

  def interpolation_matrix(self) -> np.ndarray:
    """Returns the ``ndim``-D tensor-product interpolation matrix.

    Returns:
      ``float64`` ``np.ndarray`` of shape
      ``(evalpoints_1d.num_points ** ndim, gridpoints_1d.num_points ** ndim)``.
    """
    interp_1d = _cached_interpolation_matrix_1d(
        self.gridpoints_1d, self.evalpoints_1d
    )
    if self.ndim == 1:
      return interp_1d.copy()
    return np.asarray(
        functools.reduce(np.kron, [interp_1d] * self.ndim), dtype=np.float64
    )

  def interpolate(self, x: jax.Array) -> jax.Array:
    """Interpolates nodal values on ``gridpoints_1d`` to ``evalpoints_1d``.

    Uses sequential 1D tensor contractions (sum factorization) to avoid
    materializing the :math:`O(p^{2 d})` Kronecker matrix in HLO.

    Args:
      x: 1D ``jax.Array`` of shape ``(gridpoints_1d.num_points ** ndim,)``.

    Returns:
      1D ``jax.Array`` of shape ``(evalpoints_1d.num_points ** ndim,)`` with
      the same VMA as ``x`` and dtype ``x.dtype`` (or the default floating-point
      dtype when ``x`` is non-inexact).

    Raises:
      ValueError: If ``x.shape`` does not match the number of gridpoints.
    """
    num_grid = self.gridpoints_1d.num_points
    expected_shape = (num_grid**self.ndim,)
    if x.shape != expected_shape:
      raise ValueError(
          f'Expected x of shape {expected_shape!r}; got {x.shape!r}.'
      )
    x = _as_inexact(x)
    if self.gridpoints_1d == self.evalpoints_1d:
      return x
    if num_grid == 1:
      out_len = self.evalpoints_1d.num_points**self.ndim
      return jnp.broadcast_to(x, (out_len,))

    interp_1d = _cached_interpolation_matrix_1d(
        self.gridpoints_1d, self.evalpoints_1d
    )
    op_1d = vma.array_const(interp_1d, x.dtype, x)
    if self.ndim == 1:
      return jnp.einsum('ij,j->i', op_1d, x, precision=lax.Precision.HIGHEST)
    state = x.reshape((num_grid,) * self.ndim)
    for axis in range(self.ndim):
      state = _contract_axis(state, op_1d, axis)
    return state.reshape((-1,))

  def interpolation_matrix_grad(self) -> np.ndarray:
    """Returns the ``ndim``-D reference-element gradient interpolation tensor.

    Entry ``[q, n, d]`` equals ``d l_n / d xi_d`` evaluated at the ``q``-th
    tensor-product evaluation point.

    Returns:
      ``float64`` ``np.ndarray`` of shape ``(evalpoints_1d.num_points ** ndim,
      gridpoints_1d.num_points ** ndim, ndim)``.
    """
    interp_1d = _cached_interpolation_matrix_1d(
        self.gridpoints_1d, self.evalpoints_1d
    )
    diff_1d = _cached_differentiation_matrix_1d(self.gridpoints_1d)
    interp_grad_1d = interp_1d @ diff_1d

    # Partial derivative along axis `i` is the Kronecker product M (x) ... (x)
    # (M @ D) (x) ... (x) M with `M @ D` in slot `i`.
    directional_matrices = []
    for i in range(self.ndim):
      factors = [
          interp_grad_1d if i == j else interp_1d for j in range(self.ndim)
      ]
      directional_matrices.append(functools.reduce(np.kron, factors))
    return np.stack(directional_matrices, axis=-1).astype(
        np.float64, copy=False
    )

  def interpolate_grad(self, x: jax.Array) -> jax.Array:
    r"""Evaluates reference-element gradients at ``evalpoints_1d``.

    Applies 1D differentiation and (when non-collocated) prefix-shared 1D
    interpolation via sum factorization in :math:`O(d\,p^{d + 1})` FLOPs.

    Args:
      x: 1D ``jax.Array`` of shape ``(gridpoints_1d.num_points ** ndim,)``.

    Returns:
      2D ``jax.Array`` of shape ``(evalpoints_1d.num_points ** ndim, ndim)``
      with the same VMA as ``x`` and dtype ``x.dtype`` (or the default
      floating-point dtype when ``x`` is non-inexact).

    Raises:
      ValueError: If ``x.shape`` does not match the number of gridpoints.
    """
    num_grid = self.gridpoints_1d.num_points
    expected_shape = (num_grid**self.ndim,)
    if x.shape != expected_shape:
      raise ValueError(
          f'Expected x of shape {expected_shape!r}; got {x.shape!r}.'
      )
    x = _as_inexact(x)
    if num_grid == 1:
      num_eval = self.evalpoints_1d.num_points**self.ndim
      return vma.ensure_matching_vma(
          jnp.zeros((num_eval, self.ndim), dtype=x.dtype), x
      )

    diff_1d_np = _cached_differentiation_matrix_1d(self.gridpoints_1d)
    if self.gridpoints_1d == self.evalpoints_1d:
      diff_1d = vma.array_const(diff_1d_np, x.dtype, x)
      if self.ndim == 1:
        col = jnp.einsum('ij,j->i', diff_1d, x, precision=lax.Precision.HIGHEST)
        return col[:, jnp.newaxis]
      u_nd = x.reshape((num_grid,) * self.ndim)
      partials = [
          _contract_axis(u_nd, diff_1d, axis).reshape((-1,))
          for axis in range(self.ndim)
      ]
      return jnp.stack(partials, axis=-1)

    interp_1d_np = _cached_interpolation_matrix_1d(
        self.gridpoints_1d, self.evalpoints_1d
    )
    grad_1d = vma.array_const(interp_1d_np @ diff_1d_np, x.dtype, x)
    if self.ndim == 1:
      col = jnp.einsum('ij,j->i', grad_1d, x, precision=lax.Precision.HIGHEST)
      return col[:, jnp.newaxis]

    interp_1d = vma.array_const(interp_1d_np, x.dtype, x)
    prefix = x.reshape((num_grid,) * self.ndim)
    partials = []
    for axis in range(self.ndim):
      deriv = _contract_axis(prefix, grad_1d, axis)
      for rem in range(axis + 1, self.ndim):
        deriv = _contract_axis(deriv, interp_1d, rem)
      partials.append(deriv.reshape((-1,)))
      if axis + 1 < self.ndim:
        prefix = _contract_axis(prefix, interp_1d, axis)
    return jnp.stack(partials, axis=-1)
