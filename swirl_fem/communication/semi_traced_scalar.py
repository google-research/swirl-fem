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

"""Simultaneous local-traced and global-static scalar views on a mapped axis."""

from __future__ import annotations

from collections.abc import Callable, Hashable
import dataclasses
import operator
from typing import Any, NoReturn, Self, TypeAlias

import jax
from jax import lax
import jax.numpy as jnp
from jax.typing import ArrayLike
import numpy as np
from swirl_fem.communication import vma

AxisName: TypeAlias = Hashable
_ScalarOperand: TypeAlias = 'SemiTracedScalar | ArrayLike'


def _promote_arr_with_py_scalar(arr_dt: jnp.dtype, py_val: Any) -> jnp.dtype:
  """Promotes array dtype ``arr_dt`` with a Python scalar under strict rules."""
  if isinstance(py_val, complex):
    if jnp.issubdtype(arr_dt, jnp.complexfloating):
      return arr_dt
    return jax.dtypes.canonicalize_dtype(np.promote_types(arr_dt, np.complex64))
  if isinstance(py_val, float):
    if jnp.issubdtype(arr_dt, jnp.inexact):
      return arr_dt
    return jax.dtypes.canonicalize_dtype(np.promote_types(arr_dt, np.float32))
  if (
      isinstance(py_val, int)
      and not isinstance(py_val, bool)
      and arr_dt == jnp.bool_
  ):
    return jax.dtypes.canonicalize_dtype(jnp.int_)
  return arr_dt


def _common_scalar_dtype(lhs: Any, rhs: Any) -> jnp.dtype:
  """Resolves a common scalar ``jnp.dtype`` compatible with strict promotion."""
  lhs_is_arr = isinstance(lhs, (jax.Array, np.ndarray, np.generic))
  rhs_is_arr = isinstance(rhs, (jax.Array, np.ndarray, np.generic))
  if lhs_is_arr and not rhs_is_arr:
    return _promote_arr_with_py_scalar(jax.dtypes.result_type(lhs), rhs)
  if rhs_is_arr and not lhs_is_arr:
    return _promote_arr_with_py_scalar(jax.dtypes.result_type(rhs), lhs)
  return jax.dtypes.canonicalize_dtype(
      np.promote_types(
          np.dtype(jax.dtypes.result_type(lhs)),
          np.dtype(jax.dtypes.result_type(rhs)),
      )
  )


def _align_binary_vma(lhs: Any, rhs: Any) -> tuple[Any, Any]:
  """Aligns VMA and dtype of ``lhs`` and ``rhs`` across manual axes."""
  axes = vma.union_varying_axes(lhs, rhs)
  if (
      not axes
      and not isinstance(lhs, jax.Array)
      and not isinstance(rhs, jax.Array)
  ):
    return lhs, rhs
  common_dtype = _common_scalar_dtype(lhs, rhs)
  lhs_arr = (
      lhs.astype(common_dtype)
      if isinstance(lhs, jax.Array)
      else jnp.asarray(lhs, dtype=common_dtype)
  )
  rhs_arr = (
      rhs.astype(common_dtype)
      if isinstance(rhs, jax.Array)
      else jnp.asarray(rhs, dtype=common_dtype)
  )
  if not axes:
    return lhs_arr, rhs_arr
  return vma.ensure_varying(lhs_arr, axes), vma.ensure_varying(rhs_arr, axes)


def _is_scalar_operand(value: object) -> bool:
  """Returns whether ``value`` is a supported scalar/array operand."""
  return isinstance(
      value,
      (
          SemiTracedScalar,
          jax.Array,
          np.ndarray,
          np.generic,
          bool,
          int,
          float,
          complex,
      ),
  )


def _apply_binary(
    op: Callable[[Any, Any], Any],
    lhs: SemiTracedScalar,
    rhs: Any,
    *,
    reflected: bool = False,
) -> SemiTracedScalar:
  """Applies a binary operator to ``lhs`` and ``rhs`` across both views."""
  if isinstance(rhs, SemiTracedScalar):
    lhs_local, rhs_local = lhs.local, rhs.local
    lhs_global, rhs_global = lhs.global_, rhs.global_
  else:
    lhs_local, rhs_local = lhs.local, rhs
    lhs_global = lhs.global_
    rhs_global = (
        np.asarray(rhs)
        if isinstance(rhs, jax.Array) and not isinstance(rhs, jax.core.Tracer)
        else rhs
    )

  lhs_local, rhs_local = _align_binary_vma(lhs_local, rhs_local)
  if reflected:
    return SemiTracedScalar(
        local=op(rhs_local, lhs_local),
        global_=np.asarray(op(rhs_global, lhs_global)),
    )
  return SemiTracedScalar(
      local=op(lhs_local, rhs_local),
      global_=np.asarray(op(lhs_global, rhs_global)),
  )


@dataclasses.dataclass(eq=False, frozen=True)
class SemiTracedScalar:
  """Simultaneous dynamic local and concrete global views of a mapped scalar.

  Tracks both a per-partition ``local`` scalar value (potentially a JAX tracer
  inside ``jax.shard_map``) and a concrete NumPy 1D array ``global_`` containing
  the scalar's values across all indices of the mapped axis. Arithmetic,
  bitwise, and elementwise comparison operators propagate both views in
  lockstep, enabling static communication-schedule generation (e.g. permutation
  tables for ``lax.pshuffle``) alongside traced per-device predicates.

  The canonical constructors are ``axis_index``, ``axis_size``, and
  ``index_and_size``::

    idx, n = SemiTracedScalar.index_and_size(axis_name)
    # idx.local == lax.axis_index(axis_name)  (traced)
    # idx.global_ == np.arange(lax.axis_size(axis_name))  (concrete)
    # n.local == lax.axis_size(axis_name)  (concrete int)

  Attributes:
    local: Scalar value for the current index along the mapped axis; may be a
      concrete scalar or a traced ``jax.Array``.
    global_: Concrete 1D ``np.ndarray`` of length ``lax.axis_size(axis_name)``
      storing the scalar value at every index along the mapped axis.
  """

  local: ArrayLike
  global_: np.ndarray

  @classmethod
  def where(
      cls,
      condition: SemiTracedScalar,
      x: SemiTracedScalar,
      y: SemiTracedScalar,
  ) -> Self:
    """Selects elements from ``x`` or ``y`` based on ``condition``.

    Args:
      condition: Boolean ``SemiTracedScalar`` selector.
      x: Values selected where ``condition`` is true.
      y: Values selected where ``condition`` is false.

    Returns:
      A ``SemiTracedScalar`` evaluating to ``x`` where ``condition`` holds and
      ``y`` otherwise, in both local and global views.
    """
    axes = vma.union_varying_axes(condition.local, x.local, y.local)
    has_jax = any(
        isinstance(v, jax.Array) for v in (condition.local, x.local, y.local)
    )
    if axes or has_jax:
      val_dtype = _common_scalar_dtype(x.local, y.local)
      cond_loc = jnp.asarray(condition.local, dtype=jnp.bool_)
      x_loc = jnp.asarray(x.local, dtype=val_dtype)
      y_loc = jnp.asarray(y.local, dtype=val_dtype)
      if axes:
        cond_loc = vma.ensure_varying(cond_loc, axes)
        x_loc = vma.ensure_varying(x_loc, axes)
        y_loc = vma.ensure_varying(y_loc, axes)
      loc: ArrayLike = jnp.where(cond_loc, x_loc, y_loc)
    else:
      loc = np.where(condition.local, x.local, y.local)
    gbl = np.asarray(np.where(condition.global_, x.global_, y.global_))
    return cls(local=loc, global_=gbl)

  @classmethod
  def axis_index(cls, axis_name: AxisName) -> Self:
    """Constructs ``lax.axis_index(axis_name)`` as a ``SemiTracedScalar``.

    Args:
      axis_name: Hashable name of an active mapped axis.

    Returns:
      A ``SemiTracedScalar`` with ``local = lax.axis_index(axis_name)`` and
      ``global_ = np.arange(lax.axis_size(axis_name))``.
    """
    index = lax.axis_index(axis_name=axis_name)
    size = lax.axis_size(axis_name)
    return cls(local=index, global_=np.arange(size))

  @classmethod
  def axis_size(cls, axis_name: AxisName) -> Self:
    """Constructs ``lax.axis_size(axis_name)`` as a ``SemiTracedScalar``.

    Args:
      axis_name: Hashable name of an active mapped axis.

    Returns:
      A ``SemiTracedScalar`` with constant value ``lax.axis_size(axis_name)``.
    """
    size = lax.axis_size(axis_name)
    return cls(local=size, global_=np.full(shape=(size,), fill_value=size))

  @classmethod
  def index_and_size(cls, axis_name: AxisName) -> tuple[Self, Self]:
    """Returns ``(axis_index(axis_name), axis_size(axis_name))``.

    Args:
      axis_name: Hashable name of an active mapped axis.

    Returns:
      A pair ``(idx, size)`` of ``SemiTracedScalar`` instances for the mapped
      axis index and total axis size.
    """
    return cls.axis_index(axis_name), cls.axis_size(axis_name)

  @classmethod
  def constant(
      cls, value: int | float | complex | bool, axis_name: AxisName
  ) -> Self:
    """Broadcasts a concrete scalar ``value`` across ``axis_name``.

    Args:
      value: Concrete Python scalar value to replicate across the mapped axis.
      axis_name: Hashable name of an active mapped axis.

    Returns:
      A ``SemiTracedScalar`` whose local value is ``value`` and whose global
      view is filled with ``value`` for every index along ``axis_name``.
    """
    size = lax.axis_size(axis_name)
    return cls(local=value, global_=np.full(shape=(size,), fill_value=value))

  def __neg__(self) -> SemiTracedScalar:
    """Computes unary ``-self``."""
    global_arr = np.asarray(self.global_)
    dt = jnp.dtype(global_arr.dtype)
    if dt == jnp.bool_:
      raise TypeError('Unary - is not supported for boolean SemiTracedScalar.')
    loc = (
        -self.local
        if isinstance(self.local, (int, float, complex))
        else jnp.negative(self.local)
    )
    return SemiTracedScalar(local=loc, global_=np.asarray(-global_arr))

  def __pos__(self) -> SemiTracedScalar:
    """Computes unary ``+self``."""
    global_arr = np.asarray(self.global_)
    dt = jnp.dtype(global_arr.dtype)
    if dt == jnp.bool_:
      raise TypeError('Unary + is not supported for boolean SemiTracedScalar.')
    loc = (
        +self.local
        if isinstance(self.local, (int, float, complex))
        else jnp.positive(self.local)
    )
    return SemiTracedScalar(local=loc, global_=np.asarray(+global_arr))

  def __abs__(self) -> SemiTracedScalar:
    """Computes unary ``abs(self)``."""
    global_arr = np.asarray(self.global_)
    if isinstance(self.local, bool):
      loc: ArrayLike = self.local
    elif isinstance(self.local, (int, float, complex)):
      loc = abs(self.local)
    else:
      loc = jnp.abs(self.local)
    return SemiTracedScalar(local=loc, global_=np.asarray(np.abs(global_arr)))

  def __invert__(self) -> SemiTracedScalar:
    """Computes bitwise/logical inversion ``~self`` for integer/bool scalars."""
    global_arr = np.asarray(self.global_)
    dt = jnp.dtype(global_arr.dtype)
    if dt != jnp.bool_ and not jnp.issubdtype(dt, jnp.integer):
      raise TypeError(
          f'Unary ~ requires bool or integer SemiTracedScalar; got {dt}.'
      )
    if isinstance(self.local, bool):
      loc: ArrayLike = not self.local
    elif isinstance(self.local, int):
      loc = ~self.local
    else:
      loc = jnp.invert(self.local)
    return SemiTracedScalar(local=loc, global_=np.asarray(~global_arr))

  def __lt__(self, other: _ScalarOperand) -> SemiTracedScalar:
    """Computes elementwise ``self < other``."""
    return _apply_binary(operator.lt, self, other)

  def __le__(self, other: _ScalarOperand) -> SemiTracedScalar:
    """Computes elementwise ``self <= other``."""
    return _apply_binary(operator.le, self, other)

  def __eq__(self, other: object) -> Any:
    """Computes elementwise ``self == other`` as a ``SemiTracedScalar``."""
    if not _is_scalar_operand(other):
      return NotImplemented
    return _apply_binary(operator.eq, self, other)

  def __ne__(self, other: object) -> Any:
    """Computes elementwise ``self != other`` as a ``SemiTracedScalar``."""
    if not _is_scalar_operand(other):
      return NotImplemented
    return _apply_binary(operator.ne, self, other)

  __hash__ = object.__hash__

  def __bool__(self) -> NoReturn:
    """Disallows implicit boolean coercion of a multi-partition scalar."""
    raise TypeError(
        'The truth value of a SemiTracedScalar is ambiguous. Use'
        ' SemiTracedScalar.where(...) or inspect .global_.'
    )

  def __gt__(self, other: _ScalarOperand) -> SemiTracedScalar:
    """Computes elementwise ``self > other``."""
    return _apply_binary(operator.gt, self, other)

  def __ge__(self, other: _ScalarOperand) -> SemiTracedScalar:
    """Computes elementwise ``self >= other``."""
    return _apply_binary(operator.ge, self, other)

  def __add__(self, other: _ScalarOperand) -> SemiTracedScalar:
    """Computes ``self + other``."""
    return _apply_binary(operator.add, self, other)

  def __radd__(self, other: _ScalarOperand) -> SemiTracedScalar:
    """Computes ``other + self``."""
    return _apply_binary(operator.add, self, other, reflected=True)

  def __sub__(self, other: _ScalarOperand) -> SemiTracedScalar:
    """Computes ``self - other``."""
    return _apply_binary(operator.sub, self, other)

  def __rsub__(self, other: _ScalarOperand) -> SemiTracedScalar:
    """Computes ``other - self``."""
    return _apply_binary(operator.sub, self, other, reflected=True)

  def __mul__(self, other: _ScalarOperand) -> SemiTracedScalar:
    """Computes ``self * other``."""
    return _apply_binary(operator.mul, self, other)

  def __rmul__(self, other: _ScalarOperand) -> SemiTracedScalar:
    """Computes ``other * self``."""
    return _apply_binary(operator.mul, self, other, reflected=True)

  def __truediv__(self, other: _ScalarOperand) -> SemiTracedScalar:
    """Computes ``self / other``."""
    return _apply_binary(operator.truediv, self, other)

  def __rtruediv__(self, other: _ScalarOperand) -> SemiTracedScalar:
    """Computes ``other / self``."""
    return _apply_binary(operator.truediv, self, other, reflected=True)

  def __floordiv__(self, other: _ScalarOperand) -> SemiTracedScalar:
    """Computes ``self // other``."""
    return _apply_binary(operator.floordiv, self, other)

  def __rfloordiv__(self, other: _ScalarOperand) -> SemiTracedScalar:
    """Computes ``other // self``."""
    return _apply_binary(operator.floordiv, self, other, reflected=True)

  def __mod__(self, other: _ScalarOperand) -> SemiTracedScalar:
    """Computes ``self % other``."""
    return _apply_binary(operator.mod, self, other)

  def __rmod__(self, other: _ScalarOperand) -> SemiTracedScalar:
    """Computes ``other % self``."""
    return _apply_binary(operator.mod, self, other, reflected=True)

  def __pow__(self, other: _ScalarOperand) -> SemiTracedScalar:
    """Computes ``self ** other``."""
    return _apply_binary(operator.pow, self, other)

  def __rpow__(self, other: _ScalarOperand) -> SemiTracedScalar:
    """Computes ``other ** self``."""
    return _apply_binary(operator.pow, self, other, reflected=True)

  def __lshift__(self, other: _ScalarOperand) -> SemiTracedScalar:
    """Computes ``self << other``."""
    return _apply_binary(operator.lshift, self, other)

  def __rlshift__(self, other: _ScalarOperand) -> SemiTracedScalar:
    """Computes ``other << self``."""
    return _apply_binary(operator.lshift, self, other, reflected=True)

  def __rshift__(self, other: _ScalarOperand) -> SemiTracedScalar:
    """Computes ``self >> other``."""
    return _apply_binary(operator.rshift, self, other)

  def __rrshift__(self, other: _ScalarOperand) -> SemiTracedScalar:
    """Computes ``other >> self``."""
    return _apply_binary(operator.rshift, self, other, reflected=True)

  def __and__(self, other: _ScalarOperand) -> SemiTracedScalar:
    """Computes ``self & other``."""
    return _apply_binary(operator.and_, self, other)

  def __rand__(self, other: _ScalarOperand) -> SemiTracedScalar:
    """Computes ``other & self``."""
    return _apply_binary(operator.and_, self, other, reflected=True)

  def __xor__(self, other: _ScalarOperand) -> SemiTracedScalar:
    """Computes ``self ^ other``."""
    return _apply_binary(operator.xor, self, other)

  def __rxor__(self, other: _ScalarOperand) -> SemiTracedScalar:
    """Computes ``other ^ self``."""
    return _apply_binary(operator.xor, self, other, reflected=True)

  def __or__(self, other: _ScalarOperand) -> SemiTracedScalar:
    """Computes ``self | other``."""
    return _apply_binary(operator.or_, self, other)

  def __ror__(self, other: _ScalarOperand) -> SemiTracedScalar:
    """Computes ``other | self``."""
    return _apply_binary(operator.or_, self, other, reflected=True)
