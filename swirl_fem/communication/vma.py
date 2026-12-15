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

"""Varying manual-axis (VMA) utilities for explicit ``jax.shard_map`` code."""

from collections.abc import Hashable, Iterable
import functools
from typing import Any, TypeAlias

import jax
from jax import core
from jax import lax
from jax import sharding
import jax.numpy as jnp
from jax.typing import ArrayLike
from jax.typing import DTypeLike
import numpy as np

AxisName: TypeAlias = Hashable


def _is_inexact_dtype(dtype: jnp.dtype) -> bool:
  """Returns whether ``dtype`` is a differentiable float/complex dtype."""
  return not jax.dtypes.issubdtype(
      dtype, jax.dtypes.prng_key
  ) and jnp.issubdtype(dtype, jnp.inexact)


def varying_axes(x: Any) -> frozenset[AxisName]:
  """Returns the manual mesh axes along which ``x`` varies.

  Supports JAX ``0.10+`` (``aval.manual_axis_type.varying``) and JAX ``0.9``
  (``aval.vma``), returning an empty ``frozenset`` for unvarying arrays,
  unmapped execution contexts, and non-JAX Python/NumPy values.

  Args:
    x: ``jax.Array``, ``jax.ShapeDtypeStruct``, ``core.AbstractValue``, or
      arbitrary Python value.

  Returns:
    ``frozenset`` of manual mesh axis names over which ``x`` is varying.
  """
  if isinstance(x, core.AbstractValue):
    aval: Any = x
  elif isinstance(x, (jax.Array, jax.ShapeDtypeStruct)):
    aval = jax.typeof(x)
  else:
    return frozenset()

  manual_axis_type = getattr(aval, 'manual_axis_type', None)
  if manual_axis_type is not None:
    return frozenset(manual_axis_type.varying)
  legacy_vma = getattr(aval, 'vma', None)
  if legacy_vma is not None:
    return frozenset(legacy_vma)
  return frozenset()


def union_varying_axes(*trees: Any) -> frozenset[AxisName]:
  """Returns the union of ``varying_axes`` across all leaves of ``trees``.

  Args:
    *trees: Arbitrary PyTrees containing JAX arrays, abstract values, or Python
      scalars.

  Returns:
    ``frozenset`` containing every manual mesh axis along which at least one
    leaf of ``trees`` varies.
  """
  axes: set[AxisName] = set()
  for leaf in jax.tree.leaves(trees):
    leaf_axes = varying_axes(leaf)
    if leaf_axes:
      axes.update(leaf_axes)
  return frozenset(axes)


def ensure_varying(x: ArrayLike, axes: Iterable[AxisName]) -> jax.Array:
  """Ensures ``x`` is marked varying over active manual ``axes``.

  Preserves any additional manual axes along which ``x`` already varies and is a
  no-op when ``x`` already carries all requested active manual axes, making
  operations compatible with both ``check_vma=True`` and
  ``jax.auto_pcast(False)``.

  Args:
    x: Array or scalar value to convert and promote to varying VMA.
    axes: Iterable of manual mesh axis names; any axis not currently active in
      ``jax.sharding.get_abstract_mesh().manual_axes`` is ignored.

  Returns:
    ``jax.Array`` with the same value, shape, and dtype as ``x``, varying along
    ``varying_axes(x) | (frozenset(axes) & manual_axes)``.

  Raises:
    TypeError: If ``axes`` is a bare ``str`` or ``bytes`` instance.
  """
  if isinstance(axes, (str, bytes)):
    raise TypeError(
        f'axes must be an iterable of axis names, not {type(axes).__name__}'
        f' ({axes!r}); wrap a single axis name in a tuple such as ({axes!r},).'
    )
  arr = x if isinstance(x, jax.Array) else jnp.asarray(x)
  requested = frozenset(axes)
  if not requested:
    return arr
  active_manual = frozenset(sharding.get_abstract_mesh().manual_axes)
  if not active_manual:
    return arr
  missing = (requested & active_manual) - varying_axes(arr)
  if not missing:
    return arr
  ordered = tuple(
      sorted(missing, key=lambda ax: (type(ax).__qualname__, repr(ax)))
  )
  return lax.pcast(arr, ordered, to='varying')


def array_const(value: np.ndarray, dtype: DTypeLike, ref: Any) -> jax.Array:
  """Materializes a static host ``np.ndarray`` with VMA matching ``ref``.

  When active varying manual axes are present, embeds ``value`` via a zero-input
  ``jax.jit`` before applying ``lax.pcast(..., to='varying')`` so sub-jaxpr
  primitives using ``standard_vma_rule`` (notably ``lax.custom_linear_solve``)
  never hoist an unvarying ``constvar`` and double-apply ``pvary``.

  Args:
    value: Concrete host ``np.ndarray`` constant.
    dtype: Target JAX dtype.
    ref: Reference value or PyTree providing varying manual axes.

  Returns:
    ``jax.Array`` equal to ``value.astype(dtype)`` carrying ``ref``'s VMA.
  """
  dt = jnp.dtype(dtype)
  if isinstance(ref, (jax.Array, jax.ShapeDtypeStruct, core.AbstractValue)):
    ref_axes = varying_axes(ref)
  else:
    ref_axes = union_varying_axes(ref)
  active = frozenset(sharding.get_abstract_mesh().manual_axes)
  needed = ref_axes & active
  if not needed or value.ndim == 0:
    return ensure_varying(jnp.asarray(value, dtype=dt), needed)
  host_arr = np.asarray(value, dtype=dt)
  inline = jax.jit(lambda: jnp.asarray(host_arr, dtype=dt))()
  return ensure_varying(inline, needed)


def ensure_matching_vma(x: ArrayLike, ref: Any) -> jax.Array:
  """Promotes ``x`` to include all varying manual axes present in ``ref``.

  Args:
    x: Array or scalar value whose VMA should include ``ref``'s varying axes.
    ref: Reference ``jax.Array``, ``jax.ShapeDtypeStruct``,
      ``core.AbstractValue``, or PyTree thereof.

  Returns:
    ``jax.Array`` equal to ``x`` and varying over
    ``varying_axes(x) | union_varying_axes(ref)``.
  """
  if isinstance(ref, (jax.Array, jax.ShapeDtypeStruct, core.AbstractValue)):
    ref_axes = varying_axes(ref)
  else:
    ref_axes = union_varying_axes(ref)
  return ensure_varying(x, ref_axes)


@jax.custom_jvp
def _mask_zeros_inexact(mask: jax.Array, x: jax.Array) -> jax.Array:
  """Same-shape ``jnp.where(mask, x, 0)`` with JVP/VJP-safe VMA propagation."""
  axes = union_varying_axes(mask, x)
  mask_v = ensure_varying(mask, axes)
  x_v = ensure_varying(x, axes)
  zero = ensure_varying(jnp.zeros(x.shape, dtype=x.dtype), axes)
  return lax.select(mask_v, x_v, zero)


@_mask_zeros_inexact.defjvp
def _mask_zeros_inexact_jvp(
    primals: tuple[jax.Array, jax.Array],
    tangents: tuple[jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array]:
  """JVP rule for ``_mask_zeros_inexact`` preserving varying manual axes."""
  # Multiply by a 0/1 mask rather than calling ``lax.select``: JAX's
  # ``select_n`` transpose emits an unvarying zero that fails ``check_vma=True``
  # under ``jax.auto_pcast(False)``.
  mask, x = primals
  _, dx = tangents
  primal_out = _mask_zeros_inexact(mask, x)
  t_axes = union_varying_axes(mask, dx)
  mask_f = ensure_varying(mask, t_axes).astype(primal_out.dtype)
  dx_v = ensure_varying(dx, t_axes)
  return primal_out, dx_v * mask_f


def mask_zeros(mask: ArrayLike, x: ArrayLike) -> jax.Array:
  """Zeros entries of ``x`` where ``mask`` is false with JVP/VJP VMA safety.

  Uses ``lax.select`` in the primal pass so masked-out ``NaN``/``Inf`` values
  become exact ``0``. Under ``jax.auto_pcast(False)``, propagates forward,
  reverse, and higher-order tangents multiplicatively (because JAX's
  ``select_n`` transpose emits an unvarying zero that violates
  ``check_vma=True``); note that with ``auto_pcast(False)``, a non-finite
  tangent in forward-mode AD (``jax.jvp``/``jacfwd``) or non-finite incoming
  cotangent in reverse-mode AD (``jax.vjp``/``jax.grad``) at a masked-out
  position produces ``NaN`` via ``0 * inf``.

  Args:
    mask: Boolean array or scalar broadcast-compatible with ``x``.
    x: Array or scalar to mask.

  Returns:
    ``jax.Array`` with broadcasted shape ``broadcast_shapes(mask.shape,
    x.shape)`` and dtype ``x.dtype``.
  """
  mask_arr = jnp.asarray(mask, dtype=jnp.bool_)
  x_arr = x if isinstance(x, jax.Array) else jnp.asarray(x)
  out_shape = jnp.broadcast_shapes(mask_arr.shape, x_arr.shape)
  axes = union_varying_axes(mask_arr, x_arr)
  if not axes:
    zero = jnp.zeros(out_shape, dtype=x_arr.dtype)
    return jnp.where(mask_arr, jnp.broadcast_to(x_arr, out_shape), zero)
  mask_b = jnp.broadcast_to(ensure_varying(mask_arr, axes), out_shape)
  x_b = jnp.broadcast_to(ensure_varying(x_arr, axes), out_shape)
  if _is_inexact_dtype(x_b.dtype) and not getattr(
      jax.config, 'jax_auto_pcast', True
  ):
    return _mask_zeros_inexact(mask_b, x_b)
  zero_v = ensure_varying(jnp.zeros(out_shape, dtype=x_b.dtype), axes)
  return lax.select(mask_b, x_b, zero_v)


@jax.custom_jvp
def _select_vma(cond: jax.Array, x: jax.Array, y: jax.Array) -> jax.Array:
  """Same-shape elementwise ``lax.select`` with JVP and VJP VMA alignment."""
  axes = union_varying_axes(cond, x, y)
  return lax.select(
      ensure_varying(cond, axes),
      ensure_varying(x, axes),
      ensure_varying(y, axes),
  )


@_select_vma.defjvp
def _select_vma_jvp(
    primals: tuple[jax.Array, jax.Array, jax.Array],
    tangents: tuple[jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array]:
  """JVP rule for ``_select_vma`` preserving varying manual axes."""
  # Use multiplicative weights rather than ``lax.select``: JAX's ``select_n``
  # transpose emits an unvarying zero that fails ``check_vma=True`` under
  # ``jax.auto_pcast(False)``.
  cond, x, y = primals
  _, dx, dy = tangents
  primal_out = _select_vma(cond, x, y)
  t_axes = union_varying_axes(cond, dx, dy)
  cond_v = ensure_varying(cond, t_axes)
  dx_v = ensure_varying(dx, t_axes)
  dy_v = ensure_varying(dy, t_axes)
  true_w = cond_v.astype(primal_out.dtype)
  false_w = (~cond_v).astype(primal_out.dtype)
  return primal_out, dx_v * true_w + dy_v * false_w


def safe_where(cond: ArrayLike, x: ArrayLike, y: ArrayLike) -> jax.Array:
  """Computes ``jnp.where(cond, x, y)`` with forward, JVP, & VJP VMA alignment.

  When active manual mesh axes are present, aligns varying manual axes across
  ``cond``, ``x``, and ``y`` across primal, forward-mode (``jax.jvp``),
  reverse-mode (``jax.grad``), and higher-order AD under both
  ``check_vma=True`` and ``jax.auto_pcast(False)``. Under
  ``jax.auto_pcast(False)``, tangents are combined with 0/1 weights (because
  JAX's ``select_n`` transpose emits an unvarying zero that violates
  ``check_vma=True``), so non-finite forward-mode tangents or incoming
  reverse-mode cotangents on an unselected branch produce ``NaN`` via
  ``0 * inf``.

  Args:
    cond: Boolean selector array or scalar.
    x: Values chosen where ``cond`` is true.
    y: Values chosen where ``cond`` is false.

  Returns:
    Broadcasted ``jax.Array`` selecting from ``x`` and ``y``.
  """
  axes = union_varying_axes(cond, x, y)
  if not axes:
    return jnp.where(cond, x, y)
  cond_arr = jnp.asarray(cond, dtype=jnp.bool_)
  val_dtype = jnp.result_type(x, y)
  x_arr = (
      x
      if isinstance(x, jax.Array) and x.dtype == val_dtype
      else jnp.asarray(x, dtype=val_dtype)
  )
  y_arr = (
      y
      if isinstance(y, jax.Array) and y.dtype == val_dtype
      else jnp.asarray(y, dtype=val_dtype)
  )
  out_shape = jnp.broadcast_shapes(cond_arr.shape, x_arr.shape, y_arr.shape)
  cond_b = jnp.broadcast_to(ensure_varying(cond_arr, axes), out_shape)
  x_b = jnp.broadcast_to(ensure_varying(x_arr, axes), out_shape)
  y_b = jnp.broadcast_to(ensure_varying(y_arr, axes), out_shape)
  if _is_inexact_dtype(val_dtype) and not getattr(
      jax.config, 'jax_auto_pcast', True
  ):
    return _select_vma(cond_b, x_b, y_b)
  return lax.select(cond_b, x_b, y_b)


@jax.custom_jvp
def reciprocal_vma(x: jax.Array) -> jax.Array:
  """Computes ``1 / x`` with VMA-preserving forward and reverse-mode rules.

  Args:
    x: Nonzero floating or complex ``jax.Array``.

  Returns:
    Elementwise reciprocal ``1 / x`` matching ``x``'s shape, dtype, and VMA.
  """
  ones = ensure_matching_vma(jnp.ones(x.shape, dtype=x.dtype), x)
  return ones / x


@reciprocal_vma.defjvp
def _reciprocal_vma_jvp(
    primals: tuple[jax.Array, ...], tangents: tuple[jax.Array, ...]
) -> tuple[jax.Array, jax.Array]:
  (x,) = primals
  (dx,) = tangents
  inv = reciprocal_vma(x)
  axes = union_varying_axes(inv, dx)
  inv_v = ensure_varying(inv, axes)
  dx_v = ensure_varying(dx, axes)
  return inv, -(dx_v * inv_v) * inv_v


@functools.partial(jax.custom_jvp, nondiff_argnums=(1,))
def _slice_prefix_vma(x: jax.Array, length: int) -> jax.Array:
  """Slices ``x[:length]`` with JVP/VJP VMA alignment via in-bounds gather."""
  return x[:length]


def _index_dtype_for_length(length: int) -> jnp.dtype:
  """Returns an integer dtype representing ``0..length`` under current x64."""
  if length <= int(np.iinfo(np.int32).max):
    return jnp.dtype(jnp.int32)
  if length <= int(np.iinfo(np.uint32).max):
    return jnp.dtype(jnp.uint32)
  idx_dtype = jax.dtypes.canonicalize_dtype(jnp.int64)
  if length > int(np.iinfo(idx_dtype).max):
    raise ValueError(
        f'slice_prefix length {length} exceeds maximum index representable by'
        f' {idx_dtype} (enable jax_enable_x64 for lengths >= 2**32).'
    )
  return jnp.dtype(idx_dtype)


@_slice_prefix_vma.defjvp
def _slice_prefix_vma_jvp(
    length: int,
    primals: tuple[jax.Array, ...],
    tangents: tuple[jax.Array, ...],
) -> tuple[jax.Array, jax.Array]:
  """JVP rule for ``_slice_prefix_vma`` via VMA-aligned in-bounds gather."""
  (x,) = primals
  (dx,) = tangents
  primal_out = _slice_prefix_vma(x, length)
  t_axes = union_varying_axes(primal_out, dx)
  idx_dtype = _index_dtype_for_length(length)
  dx_v = ensure_varying(dx, t_axes)
  idx = ensure_varying(jnp.arange(length, dtype=idx_dtype), t_axes)
  tangent_out = ensure_varying(
      dx_v.at[idx].get(mode='promise_in_bounds'), t_axes
  )
  return primal_out, tangent_out


def slice_prefix(x: jax.Array, length: int) -> jax.Array:
  """Returns ``x[:length]`` with JVP/VJP VMA preservation for any rank >= 1.

  Args:
    x: ``jax.Array`` of rank at least 1.
    length: Static non-negative prefix length (clamped to ``x.shape[0]``).

  Returns:
    Prefix ``x[:length]`` with shape ``(min(length, x.shape[0]), *x.shape[1:])``
    matching ``x``'s dtype and VMA.

  Raises:
    ValueError: If ``x.ndim < 1`` or ``length < 0``.
  """
  if x.ndim < 1:
    raise ValueError(f'Expected array of rank >= 1; got shape {x.shape!r}.')
  if length < 0:
    raise ValueError(f'length must be non-negative; got {length}.')
  eff = min(length, x.shape[0])
  if eff == x.shape[0]:
    return x
  if eff == 0 or 0 in x.shape[1:]:
    out_shape = (eff,) + x.shape[1:]
    return ensure_matching_vma(jnp.zeros(out_shape, dtype=x.dtype), x)
  if (
      varying_axes(x)
      and _is_inexact_dtype(x.dtype)
      and not getattr(jax.config, 'jax_auto_pcast', True)
  ):
    return _slice_prefix_vma(x, eff)
  return x[:eff]


def slice_prefix_1d(x: jax.Array, length: int) -> jax.Array:
  """Returns ``x[:length]`` for a 1D array with JVP/VJP VMA preservation.

  Args:
    x: 1D ``jax.Array``.
    length: Static non-negative prefix length (clamped to ``x.shape[0]``).

  Returns:
    Prefix ``x[:length]`` matching ``x``'s dtype and VMA.

  Raises:
    ValueError: If ``x`` is not 1D or ``length < 0``.
  """
  if x.ndim != 1:
    raise ValueError(f'Expected 1D array; got shape {x.shape!r}.')
  return slice_prefix(x, length)
