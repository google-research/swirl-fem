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

"""Flax Linen lifted transformations wrapping ``swirl_fem.sde.sdeint``."""

from collections.abc import Callable, Sequence
import functools
from typing import Any, TypeAlias

from flax.core.lift import CollectionFilter
from flax.core.lift import pack
from flax.core.lift import PRNGSequenceFilter
from flax.linen.transforms import lift_transform
from flax.typing import MutableVariableDict
from flax.typing import RNGSequences
import jax
import jax.numpy as jnp
import numpy as np
from swirl_fem.sde.sdeint import AdaptiveStats
from swirl_fem.sde.sdeint import AdjointMode
from swirl_fem.sde.sdeint import coerce_like_state
from swirl_fem.sde.sdeint import sdeint
from swirl_fem.sde.sdeint import sdeint_adaptive
from swirl_fem.sde.sdeint import SdeMethod
from swirl_fem.sde.sdeint import VirtualBrownianTree

# Arbitrary JAX PyTree representing the SDE state at a single time instant.
State: TypeAlias = Any


def _ensure_inexact_leaf(leaf: Any) -> jax.Array:
  """Converts ``leaf`` to an inexact ``jax.Array`` matching ``sdeint``."""
  arr = leaf if isinstance(leaf, jax.Array) else jnp.asarray(leaf)
  if not jax.dtypes.issubdtype(
      arr.dtype, jax.dtypes.prng_key
  ) and jnp.issubdtype(arr.dtype, jnp.inexact):
    return arr
  float_dtype = jax.dtypes.canonicalize_dtype(
      np.promote_types(np.dtype(arr.dtype), np.float32)
  )
  return arr.astype(float_dtype)


def _is_scope_initializing(subscope: Any) -> bool:
  """Returns whether Flax ``subscope`` is in an initialization pass."""
  if subscope.get_flag('initializing', False):
    return True
  if subscope.is_mutable_collection('params'):
    scope_vars = subscope.variables()
    return 'params' not in scope_vars or not scope_vars['params']
  return False


def _to_float_times(ts: Any) -> jax.Array:
  """Converts time grid ``ts`` to a floating ``jax.Array`` matching sdeint."""
  ts_arr = ts if isinstance(ts, jax.Array) else jnp.asarray(ts)
  if jnp.issubdtype(ts_arr.dtype, jnp.floating):
    return ts_arr
  ts_dtype = (
      jnp.float32 if ts_arr.dtype.itemsize <= 2 else jnp.asarray(0.0).dtype
  )
  return ts_arr.astype(ts_dtype)


def core_sdeint(
    fn: Callable[..., Any],
    variables: CollectionFilter = True,
    rngs: PRNGSequenceFilter = True,
    *,
    method: SdeMethod = 'euler_heun',
    adjoint: AdjointMode | None = None,
    dt: float | None = None,
    num_steps: int | None = None,
) -> Callable[..., Any]:
  """Creates a functional Flax scope transformation integrating ``fn``.

  Wraps a scope function ``fn(scope, x, t, dw, *args) -> (drift, diff)`` with
  ``swirl_fem.sde.sdeint``. Passes lifted ``rng_groups`` explicitly through
  ``sdeint``'s non-differentiable argument path so ``jax.grad``, ``jax.jvp``
  (under ``adjoint in {'checkpoint', 'direct'}``), and
  ``jax.jit(jax.grad(...))`` differentiate cleanly with respect to module
  parameters, initial state ``x``, ``ts``, array ``dw``, and inexact ``*args``
  without tracer leaks, ``float0`` errors, or typed-PRNG-key raveling failures.

  Args:
    fn: Flax scope callable computing ``(drift, diffusion_increment)``.
    variables: Flax ``CollectionFilter`` selecting lifted variable collections.
      Defaults to ``True`` (all collections).
    rngs: Flax ``PRNGSequenceFilter`` selecting lifted PRNG streams. Defaults to
      ``True`` (all streams).
    method: Integration scheme forwarded to ``sdeint`` (``'euler_heun'``,
      ``'heun'``, or ``'reversible_heun'``). Defaults to ``'euler_heun'``.
    adjoint: Optional adjoint mode forwarded to ``sdeint`` (``'continuous'``,
      ``'reversible'``, ``'checkpoint'``, or ``'direct'``).
    dt: Optional positive step size when ``dw`` is a ``VirtualBrownianTree``.
    num_steps: Optional positive total step count when ``dw`` is a
      ``VirtualBrownianTree``.

  Returns:
    Transformed scope function accepting ``(scopes, x, ts, dw, *args)`` and
    returning integrated states at ``ts[1:]``.
  """

  def _inner(
      scope_fn: Callable[..., Any],
      repack_fn: Callable[..., Any],
      variable_groups: Sequence[MutableVariableDict],
      rng_groups: Sequence[RNGSequences],
      *args: Any,
  ) -> tuple[Any, Any]:
    x, ts, dw, *additional_args = args
    scope = scope_fn(variable_groups, rng_groups)

    if scope and all(_is_scope_initializing(s) for s in scope):
      x_init = jax.tree.map(_ensure_inexact_leaf, x)
      ts_arr = _to_float_times(ts)
      if ts_arr.ndim != 1 or ts_arr.shape[0] < 2:
        raise ValueError(
            'ts must be a 1D array with at least 2 time points; got'
            f' shape {ts_arr.shape!r}.'
        )
      if isinstance(dw, VirtualBrownianTree):
        dw_sample = jnp.zeros(dw.shape, dtype=dw.dtype)
      else:
        dw_sample = _ensure_inexact_leaf(dw)[0]
      raw_drift, raw_diff = fn(
          scope, x_init, ts_arr[0], dw_sample, *additional_args
      )
      drift = coerce_like_state(raw_drift, x_init)
      diffusion = coerce_like_state(raw_diff, x_init)
      num_outputs = ts_arr.shape[0] - 1
      out = jax.tree.map(
          lambda d, g: jnp.stack([d + g] * num_outputs), drift, diffusion
      )
      return out, repack_fn(scope)

    @functools.wraps(fn)
    def _deriv_fn(
        state: State,
        t: jax.Array,
        dw_step: jax.Array,
        lifted_vars: Sequence[MutableVariableDict],
        lifted_rngs: Sequence[RNGSequences],
        *extra_args: Any,
    ) -> tuple[State, State]:
      step_scope = scope_fn(lifted_vars, lifted_rngs)
      return fn(step_scope, state, t, dw_step, *extra_args)

    y_integrated = sdeint(
        _deriv_fn,
        x,
        ts,
        dw,
        variable_groups,
        rng_groups,
        *additional_args,
        method=method,
        adjoint=adjoint,
        dt=dt,
        num_steps=num_steps,
    )
    return y_integrated, repack_fn(scope)

  return pack(_inner, (variables,), (variables,), (rngs,), name='sdeint')


def nn_sdeint(
    target: Any,
    variables: CollectionFilter = True,
    rngs: PRNGSequenceFilter = True,
    *,
    method: SdeMethod = 'euler_heun',
    adjoint: AdjointMode | None = None,
    dt: float | None = None,
    num_steps: int | None = None,
) -> Any:
  """Lifts a Flax Linen ``Module`` class or method into an SDE integrator.

  Args:
    target: Flax ``nn.Module`` subclass or module method evaluating ``(x, t, dw,
      *args) -> (drift, diffusion_increment)``.
    variables: Variable collections to lift into the integration loop. Defaults
      to ``True``.
    rngs: PRNG streams to lift into the integration loop. Defaults to ``True``.
    method: Integration scheme forwarded to ``sdeint`` (``'euler_heun'``,
      ``'heun'``, or ``'reversible_heun'``). Defaults to ``'euler_heun'``.
    adjoint: Optional adjoint mode forwarded to ``sdeint`` (``'continuous'``,
      ``'reversible'``, ``'checkpoint'``, or ``'direct'``).
    dt: Optional positive step size when ``dw`` is a ``VirtualBrownianTree``.
    num_steps: Optional positive total step count when ``dw`` is a
      ``VirtualBrownianTree``.

  Returns:
    Transformed ``nn.Module`` class or method accepting ``(x, ts, dw, *args)``
    and returning integrated states at ``ts[1:]``.
  """
  return lift_transform(
      core_sdeint,
      target,
      variables=variables,
      rngs=rngs,
      method=method,
      adjoint=adjoint,
      dt=dt,
      num_steps=num_steps,
  )


def core_sdeint_adaptive(
    fn: Callable[..., Any],
    variables: CollectionFilter = True,
    rngs: PRNGSequenceFilter = True,
    **sdeint_kwargs: Any,
) -> Callable[..., Any]:
  """Creates a functional Flax scope transform wrapping ``sdeint_adaptive``.

  Wraps a scope function ``fn(scope, x, t, dw, *args) -> (drift, diff)`` with
  ``swirl_fem.sde.sdeint.sdeint_adaptive`` driven by a ``VirtualBrownianTree``
  or a JAX PRNG key. Any keyword options supplied at lift time may be overridden
  per call.

  Args:
    fn: Flax scope callable computing ``(drift, diffusion_increment)``.
    variables: Flax ``CollectionFilter`` selecting lifted variable collections.
      Defaults to ``True`` (all collections).
    rngs: Flax ``PRNGSequenceFilter`` selecting lifted PRNG streams. Defaults to
      ``True`` (all streams).
    **sdeint_kwargs: Default keyword arguments forwarded to ``sdeint_adaptive``
      (e.g., ``rtol``, ``atol``, ``max_steps``, ``noise_shape``,
      ``return_stats``).

  Returns:
    Transformed scope function accepting
    ``(scopes, x, ts, brownian, *args, **kwargs)`` and returning integrated
    states at ``ts[1:]`` (or ``(ys, AdaptiveStats)`` if ``return_stats=True``).
  """

  def _inner(
      scope_fn: Callable[..., Any],
      repack_fn: Callable[..., Any],
      variable_groups: Sequence[MutableVariableDict],
      rng_groups: Sequence[RNGSequences],
      *args: Any,
      **call_kwargs: Any,
  ) -> tuple[Any, Any]:
    x, ts, brownian, *additional_args = args
    merged_kwargs = {**sdeint_kwargs, **call_kwargs}
    scope = scope_fn(variable_groups, rng_groups)

    if scope and all(_is_scope_initializing(s) for s in scope):
      x_init = jax.tree.map(_ensure_inexact_leaf, x)
      ts_arr = _to_float_times(ts)
      if ts_arr.ndim != 1 or ts_arr.shape[0] < 2:
        raise ValueError(
            'ts must be a 1D array with at least 2 time points; got'
            f' shape {ts_arr.shape!r}.'
        )
      if isinstance(brownian, VirtualBrownianTree):
        dw_init = jnp.zeros(brownian.shape, dtype=brownian.dtype)
      else:
        noise_shape = merged_kwargs.get('noise_shape', ())
        noise_dtype = merged_kwargs.get('noise_dtype', None)
        resolved_dw_dtype = (
            ts_arr.dtype
            if noise_dtype is None
            else jnp.dtype(jax.dtypes.canonicalize_dtype(noise_dtype))
        )
        dw_init = jnp.zeros(noise_shape, dtype=resolved_dw_dtype)
      raw_drift, raw_diff = fn(
          scope, x_init, ts_arr[0], dw_init, *additional_args
      )
      drift = coerce_like_state(raw_drift, x_init)
      diffusion = coerce_like_state(raw_diff, x_init)
      num_outputs = ts_arr.shape[0] - 1
      out = jax.tree.map(
          lambda d, g: jnp.stack([d + g] * num_outputs), drift, diffusion
      )
      if merged_kwargs.get('return_stats', False):
        stats_init = AdaptiveStats(
            num_steps=jnp.int32(0),
            num_accepted=jnp.int32(0),
            num_rejected=jnp.int32(0),
        )
        return (out, stats_init), repack_fn(scope)
      return out, repack_fn(scope)

    @functools.wraps(fn)
    def _deriv_fn(
        state: State,
        t: jax.Array,
        dw_step: jax.Array,
        lifted_vars: Sequence[MutableVariableDict],
        lifted_rngs: Sequence[RNGSequences],
        *extra_args: Any,
    ) -> tuple[State, State]:
      step_scope = scope_fn(lifted_vars, lifted_rngs)
      return fn(step_scope, state, t, dw_step, *extra_args)

    y_integrated = sdeint_adaptive(
        _deriv_fn,
        x,
        ts,
        brownian,
        variable_groups,
        rng_groups,
        *additional_args,
        **merged_kwargs,
    )
    return y_integrated, repack_fn(scope)

  return pack(
      _inner,
      (variables,),
      (variables,),
      (rngs,),
      name='sdeint_adaptive',
      enable_kwargs=True,
  )


def nn_sdeint_adaptive(
    target: Any,
    variables: CollectionFilter = True,
    rngs: PRNGSequenceFilter = True,
    **sdeint_kwargs: Any,
) -> Any:
  """Lifts a Flax Linen ``Module`` class or method into ``sdeint_adaptive``.

  Args:
    target: Flax ``nn.Module`` subclass or module method evaluating ``(x, t, dw,
      *args) -> (drift, diffusion_increment)``.
    variables: Variable collections to lift into the integration loop. Defaults
      to ``True``.
    rngs: PRNG streams to lift into the integration loop. Defaults to ``True``.
    **sdeint_kwargs: Default keyword arguments forwarded to ``sdeint_adaptive``.

  Returns:
    Transformed ``nn.Module`` class or method accepting
    ``(x, ts, brownian, *args, **kwargs)`` and returning integrated states at
    ``ts[1:]`` (or ``(ys, AdaptiveStats)`` when ``return_stats=True``).
  """
  return lift_transform(
      core_sdeint_adaptive,
      target,
      variables=variables,
      rngs=rngs,
      **sdeint_kwargs,
  )
