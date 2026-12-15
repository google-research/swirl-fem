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

"""Sharding utilities and JIT compilation for distributed computations."""

from collections.abc import Callable, Hashable, Mapping, Sequence
import functools
import inspect
import math
from typing import Any, TypeAlias, TypeVar, overload

import jax
from jax import core
from jax import lax
from jax import sharding
import jax.numpy as jnp
from jax.typing import ArrayLike
import numpy as np

AxisName: TypeAlias = Hashable
DeviceMesh: TypeAlias = sharding.Mesh | sharding.AbstractMesh
SpecTree: TypeAlias = Any

_T = TypeVar('_T')


def make_mesh(
    axis_sizes: Sequence[int],
    axis_names: Sequence[AxisName],
    *,
    axis_types: tuple[sharding.AxisType, ...] | None = None,
    devices: Sequence[jax.Device] | None = None,
) -> sharding.Mesh:
  """Creates a topology-aware ``jax.sharding.Mesh``.

  Defaults to ``AxisType.Auto`` across all axes so the returned mesh composes
  with standard JAX operations as well as ``jax.shard_map``. Pass
  ``axis_types`` explicitly to construct an ``AxisType.Explicit`` or hybrid
  mesh.

  Args:
    axis_sizes: Positive integer sizes for each logical mesh axis.
    axis_names: Distinct hashable axis names matching ``axis_sizes`` in length.
    axis_types: Optional tuple of ``jax.sharding.AxisType`` entries matching
      ``axis_names``. If ``None``, every axis uses ``AxisType.Auto``.
    devices: Optional sequence of devices to build the mesh from. If ``None``,
      uses ``jax.devices()`` (slicing the first ``math.prod(axis_sizes)``
      devices when more devices are available).

  Returns:
    A ``jax.sharding.Mesh`` with shape ``tuple(axis_sizes)`` and axis names
    ``tuple(axis_names)``.

  Raises:
    ValueError: If ``axis_sizes`` and ``axis_names`` have mismatched lengths,
      contain non-positive sizes or duplicate names, have mismatched
      ``axis_types``, or exceed the available device count.
  """
  sizes = tuple(int(s) for s in axis_sizes)
  names = tuple(axis_names)
  if len(sizes) != len(names):
    raise ValueError(
        f'axis_sizes {sizes!r} and axis_names {names!r} must have the same'
        ' length.'
    )
  if any(s < 1 for s in sizes):
    raise ValueError(f'All axis_sizes must be positive; got {sizes!r}.')
  if len(set(names)) != len(names):
    raise ValueError(f'axis_names must be distinct; got {names!r}.')

  resolved_types = (
      (sharding.AxisType.Auto,) * len(sizes)
      if axis_types is None
      else tuple(axis_types)
  )
  if len(resolved_types) != len(sizes):
    raise ValueError(
        f'axis_types {resolved_types!r} must match axis_sizes {sizes!r} in'
        ' length.'
    )

  available = list(jax.devices()) if devices is None else list(devices)
  total_devices = math.prod(sizes)
  if total_devices > len(available):
    raise ValueError(
        f'Requested mesh shape {sizes!r} requires {total_devices} devices, but'
        f' only {len(available)} are available.'
    )
  selected = available[:total_devices]
  if not sizes:
    return sharding.Mesh(np.empty((), dtype=object), (), axis_types=())

  str_names = tuple(name for name in names if isinstance(name, str))
  all_str = len(str_names) == len(names)
  temp_names: tuple[str, ...] = (
      str_names if all_str else tuple(f'_axis_{i}' for i in range(len(sizes)))
  )
  try:
    mesh = jax.make_mesh(
        sizes,
        temp_names,
        axis_types=resolved_types,
        devices=selected,
    )
  except ValueError:
    device_grid = np.empty(total_devices, dtype=object)
    device_grid[:] = selected
    device_grid = device_grid.reshape(sizes)
    return sharding.Mesh(device_grid, names, axis_types=resolved_types)

  if all_str:
    return mesh
  return sharding.Mesh(mesh.devices, names, axis_types=resolved_types)


def _has_explicit_axes(mesh: DeviceMesh) -> bool:
  """Returns whether ``mesh`` has any ``AxisType.Explicit`` axis."""
  return any(t == sharding.AxisType.Explicit for t in mesh.axis_types)


def _validate_spec_shape(
    shape: tuple[int, ...],
    spec: sharding.PartitionSpec,
    mesh: DeviceMesh,
) -> None:
  """Validates that ``shape`` is divisible by ``spec`` on ``mesh``."""
  if len(spec) > len(shape):
    raise ValueError(
        f'PartitionSpec {spec!r} has rank {len(spec)}, exceeding array shape'
        f' {shape!r}.'
    )
  for dim, entry in enumerate(spec):
    if entry is None or entry is sharding.PartitionSpec.UNCONSTRAINED:
      continue
    if entry in mesh.shape:
      shard_factor = mesh.shape[entry]
    elif isinstance(entry, tuple):
      for ax in entry:
        if ax not in mesh.shape:
          raise ValueError(
              f'Axis {ax!r} in {spec!r} not found in mesh {mesh.axis_names!r}.'
          )
      shard_factor = math.prod(mesh.shape[ax] for ax in entry)
    else:
      raise ValueError(
          f'Axis {entry!r} in {spec!r} not found in mesh {mesh.axis_names!r}.'
      )
    if shape[dim] % shard_factor != 0:
      raise ValueError(
          f'Dimension {dim} of shape {shape!r} is not divisible by mesh shard'
          f' factor {shard_factor} for {spec!r}.'
      )


def _validate_sharding_shape(
    shape: tuple[int, ...], target_sharding: sharding.NamedSharding
) -> None:
  """Validates that ``shape`` is divisible by ``target_sharding``."""
  _validate_spec_shape(shape, target_sharding.spec, target_sharding.mesh)


def _split_hybrid_spec(
    spec: sharding.PartitionSpec,
    axis_types: Mapping[AxisName, sharding.AxisType],
) -> tuple[sharding.PartitionSpec, sharding.PartitionSpec, bool]:
  """Splits ``spec`` into Explicit/Auto specs and an order-inversion flag."""
  unconstrained = sharding.PartitionSpec.UNCONSTRAINED
  explicit_entries: list[Any] = []
  auto_entries: list[Any] = []
  has_auto_before_explicit = False
  for entry in spec:
    if entry is None:
      explicit_entries.append(None)
      auto_entries.append(None)
    elif entry is unconstrained:
      explicit_entries.append(None)
      auto_entries.append(unconstrained)
    else:
      axes = (
          entry
          if entry not in axis_types and isinstance(entry, tuple)
          else (entry,)
      )
      saw_auto = False
      for ax in axes:
        if ax not in axis_types:
          raise ValueError(
              f'Axis {ax!r} in {spec!r} not found in mesh axes'
              f' {tuple(axis_types)!r}.'
          )
        ax_type = axis_types[ax]
        if ax_type == sharding.AxisType.Auto:
          saw_auto = True
        elif ax_type == sharding.AxisType.Explicit and saw_auto:
          has_auto_before_explicit = True
      exp_axes = tuple(
          ax for ax in axes if axis_types.get(ax) == sharding.AxisType.Explicit
      )
      auto_axes = tuple(
          ax for ax in axes if axis_types.get(ax) == sharding.AxisType.Auto
      )
      explicit_entries.append(
          None
          if not exp_axes
          else (exp_axes[0] if len(exp_axes) == 1 else exp_axes)
      )
      auto_entries.append(
          None
          if not auto_axes
          else (auto_axes[0] if len(auto_axes) == 1 else auto_axes)
      )
  return (
      sharding.PartitionSpec(*explicit_entries),
      sharding.PartitionSpec(*auto_entries),
      has_auto_before_explicit,
  )


def _constrain_or_reshard(
    arr: jax.Array, target_sharding: sharding.NamedSharding
) -> jax.Array:
  """Applies ``reshard`` and/or ``with_sharding_constraint`` for any mesh."""
  mesh = target_sharding.mesh
  has_explicit = any(t == sharding.AxisType.Explicit for t in mesh.axis_types)
  has_auto = any(t == sharding.AxisType.Auto for t in mesh.axis_types)
  if has_explicit and not has_auto:
    return sharding.reshard(arr, target_sharding)
  if not has_explicit:
    return lax.with_sharding_constraint(arr, target_sharding)
  axis_types = dict(zip(mesh.axis_names, mesh.axis_types, strict=True))
  explicit_spec, auto_spec, has_auto_before_explicit = _split_hybrid_spec(
      target_sharding.spec, axis_types
  )
  if has_auto_before_explicit:
    if isinstance(mesh, sharding.AbstractMesh):
      ctx_mesh = sharding.get_abstract_mesh()
      if ctx_mesh != mesh:
        raise ValueError(
            'Hybrid AbstractMesh spec with an Auto axis before an Explicit'
            ' axis on the same dimension requires an active matching'
            f' jax.set_mesh(...) context; expected {mesh!r}, got'
            f' {ctx_mesh!r}.'
        )
      return jax.jit(lambda x: x, out_shardings=target_sharding.spec)(arr)
    return jax.jit(lambda x: x, out_shardings=target_sharding)(arr)
  out = sharding.reshard(arr, sharding.NamedSharding(mesh, explicit_spec))
  return lax.with_sharding_constraint(
      out, sharding.NamedSharding(mesh, auto_spec)
  )


def _put_leaf(leaf: Any, target_sharding: sharding.NamedSharding) -> jax.Array:
  """Places a single non-``None`` PyTree leaf onto ``target_sharding``."""
  if isinstance(target_sharding.mesh, sharding.AbstractMesh):
    concrete: sharding.Mesh | None = None
    if not isinstance(leaf, core.Tracer):
      try:
        concrete = sharding.get_mesh()
      except ValueError:
        concrete = None
    if concrete is not None:
      if concrete.empty or concrete.abstract_mesh != target_sharding.mesh:
        raise ValueError(
            'Eager placement onto an AbstractMesh requires an active matching'
            f' jax.set_mesh(...) context; expected {target_sharding.mesh!r},'
            f' got {concrete.abstract_mesh!r}.'
        )
      target_sharding = sharding.NamedSharding(concrete, target_sharding.spec)
    else:
      arr_leaf = leaf if isinstance(leaf, jax.Array) else jnp.asarray(leaf)
      _validate_sharding_shape(arr_leaf.shape, target_sharding)
      return _constrain_or_reshard(arr_leaf, target_sharding)

  if isinstance(leaf, core.Tracer):
    _validate_sharding_shape(leaf.shape, target_sharding)
    return _constrain_or_reshard(leaf, target_sharding)

  if isinstance(leaf, jax.Array):
    _validate_sharding_shape(leaf.shape, target_sharding)
    if (
        isinstance(leaf.sharding, sharding.NamedSharding)
        and leaf.sharding.mesh == target_sharding.mesh
        and leaf.committed
        and leaf.sharding.is_equivalent_to(target_sharding, leaf.ndim)
    ):
      return leaf
    return jax.device_put(leaf, target_sharding)

  arr = np.asarray(leaf)
  target_dtype = jax.dtypes.canonicalize_dtype(arr.dtype)
  if arr.dtype != target_dtype:
    arr = arr.astype(target_dtype)
  _validate_sharding_shape(arr.shape, target_sharding)

  def _slice_callback(index: tuple[slice, ...] | None) -> np.ndarray:
    return arr if index is None else arr[index]

  return jax.make_array_from_callback(
      arr.shape, target_sharding, _slice_callback, dtype=target_dtype
  )


@overload
def device_put_sharded(
    tree: ArrayLike, target_sharding: sharding.NamedSharding
) -> jax.Array:
  ...


@overload
def device_put_sharded(tree: _T, target_sharding: sharding.NamedSharding) -> _T:
  ...


def device_put_sharded(
    tree: Any, target_sharding: sharding.NamedSharding
) -> Any:
  """Places every array or scalar leaf of ``tree`` onto ``target_sharding``.

  Host NumPy arrays and Python scalars are transferred via
  ``jax.make_array_from_callback`` so only process-addressable shards are
  materialized on multi-host meshes, dtype canonicalization respects
  ``jax_enable_x64``, and zero-sized trailing dimensions are preserved. Existing
  concrete ``jax.Array`` leaves use ``jax.device_put``, and traced arrays use
  ``jax.sharding.reshard``. Both ``AxisType.Auto`` and ``AxisType.Explicit``
  meshes are supported.

  Args:
    tree: Arbitrary PyTree whose leaves are arrays, scalars, or ``None``.
    target_sharding: Destination ``jax.sharding.NamedSharding``.

  Returns:
    A PyTree with the same structure as ``tree`` and leaves placed on
    ``target_sharding`` (``None`` leaves are left unchanged).

  Raises:
    ValueError: If any leaf shape is incompatible with ``target_sharding``.
  """
  return jax.tree.map(lambda leaf: _put_leaf(leaf, target_sharding), tree)


def _is_partition_spec(x: Any) -> bool:
  """Returns whether ``x`` is a ``jax.sharding.PartitionSpec``."""
  return isinstance(x, sharding.PartitionSpec)


def _find_mapped_dim(
    spec: sharding.PartitionSpec,
    axis_name: AxisName,
    mesh_axis_names: tuple[AxisName, ...],
) -> int | None:
  """Returns the array dimension mapped to ``axis_name``, or ``None``."""
  mapped_dim: int | None = None
  for dim, entry in enumerate(spec):
    if entry is None or entry is sharding.PartitionSpec.UNCONSTRAINED:
      continue
    matches = False
    if entry == axis_name:
      matches = True
    elif entry not in mesh_axis_names and isinstance(entry, tuple):
      if axis_name in entry:
        if len(entry) > 1:
          raise ValueError(
              f'Compound axis tuple {entry!r} in {spec!r} cannot combine'
              f' partition axis {axis_name!r} with other axes; map'
              f' {axis_name!r} to its own dimension.'
          )
        matches = True
    if matches:
      if mapped_dim is not None:
        raise ValueError(
            f'Axis {axis_name!r} appears multiple times in {spec!r}.'
        )
      mapped_dim = dim
  return mapped_dim


def _broadcast_spec_prefix(
    spec_tree: SpecTree, value_tree: Any
) -> list[sharding.PartitionSpec]:
  """Broadcasts a ``PartitionSpec`` prefix tree to the flat leaves of a tree."""
  if _is_partition_spec(spec_tree):
    num_leaves = len(jax.tree.leaves(value_tree))
    return [spec_tree] * num_leaves

  spec_leaves, spec_treedef = jax.tree.flatten(
      spec_tree, is_leaf=_is_partition_spec
  )
  subtrees = spec_treedef.flatten_up_to(value_tree)
  flat_specs: list[sharding.PartitionSpec] = []
  for spec_leaf, subtree in zip(spec_leaves, subtrees, strict=True):
    if not _is_partition_spec(spec_leaf):
      raise TypeError(
          'Expected PartitionSpec leaves in spec tree; got'
          f' {type(spec_leaf).__name__}: {spec_leaf!r}.'
      )
    flat_specs.extend([spec_leaf] * len(jax.tree.leaves(subtree)))
  return flat_specs


def _spec_tree_to_shardings(spec_tree: SpecTree, mesh: sharding.Mesh) -> Any:
  """Converts a ``PartitionSpec`` tree into a ``NamedSharding`` tree."""
  return jax.tree.map(
      lambda spec: sharding.NamedSharding(mesh, spec),
      spec_tree,
      is_leaf=_is_partition_spec,
  )


def _restrict_spec_to_axis(
    spec: sharding.PartitionSpec,
    axis_name: AxisName,
    mesh_axis_names: tuple[AxisName, ...],
) -> sharding.PartitionSpec:
  """Projects ``spec`` onto ``axis_name`` for scoped ``jax.shard_map``."""
  mapped_dim = _find_mapped_dim(spec, axis_name, mesh_axis_names)
  if mapped_dim is None:
    return sharding.PartitionSpec()
  return sharding.PartitionSpec(*((None,) * mapped_dim + (axis_name,)))


def _restrict_spec_tree_to_axis(
    spec_tree: SpecTree,
    axis_name: AxisName,
    mesh_axis_names: tuple[AxisName, ...],
) -> SpecTree:
  """Projects each ``PartitionSpec`` leaf in ``spec_tree`` to ``axis_name``."""
  return jax.tree.map(
      lambda spec: _restrict_spec_to_axis(spec, axis_name, mesh_axis_names),
      spec_tree,
      is_leaf=_is_partition_spec,
  )


def _resolve_in_specs(
    in_specs: SpecTree | None,
    dyn_param_names: tuple[str, ...],
    default_spec: sharding.PartitionSpec,
    static_names: frozenset[str],
    all_param_names: frozenset[str],
    *,
    has_var_keyword: bool = False,
) -> tuple[SpecTree, ...]:
  """Resolves ``in_specs`` to one spec prefix tree per dynamic argument."""
  num_dyn = len(dyn_param_names)
  if in_specs is None:
    return (default_spec,) * num_dyn
  if _is_partition_spec(in_specs):
    return (in_specs,) * num_dyn
  if isinstance(in_specs, Mapping):
    for key in in_specs:
      if key in static_names:
        raise ValueError(f'Static argument {key!r} cannot appear in in_specs.')
      if key not in all_param_names and not has_var_keyword:
        raise ValueError(
            f'Unknown argument {key!r} in in_specs; valid parameters are'
            f' {sorted(all_param_names)!r}.'
        )
    return tuple(in_specs.get(name, default_spec) for name in dyn_param_names)
  if isinstance(in_specs, tuple):
    if len(in_specs) != num_dyn:
      raise ValueError(
          f'in_specs has length {len(in_specs)}, expected {num_dyn} dynamic'
          f' arguments {dyn_param_names!r}.'
      )
    return in_specs
  raise TypeError(
      'in_specs must be None, a PartitionSpec, a tuple of spec trees, or a'
      f' Mapping from parameter names to spec trees; got {type(in_specs)!r}.'
  )


def _prepare_dynamic_arg(
    arg: Any,
    spec_tree: SpecTree,
    mesh: DeviceMesh,
    axis_name: AxisName,
    explicit_mesh: bool,
) -> Any:
  """Validates mapped axis extents and prepares ``arg`` for ``jax.jit``."""
  leaves, treedef = jax.tree.flatten(arg)
  specs = _broadcast_spec_prefix(spec_tree, arg)
  axis_size = mesh.shape[axis_name]
  is_abstract = isinstance(mesh, sharding.AbstractMesh)
  has_concrete_ctx = False
  if is_abstract and not explicit_mesh:
    try:
      ctx_mesh = sharding.get_mesh()
    except ValueError:
      ctx_mesh = None
    has_concrete_ctx = (
        isinstance(ctx_mesh, sharding.Mesh) and not ctx_mesh.empty
    )
  prepared: list[Any] = []
  for leaf, spec in zip(leaves, specs, strict=True):
    mapped_dim = _find_mapped_dim(spec, axis_name, mesh.axis_names)
    shape = np.shape(leaf)
    if mapped_dim is not None:
      if len(shape) <= mapped_dim:
        raise ValueError(
            f'Argument leaf with shape {shape!r} has rank {len(shape)},'
            f' cannot map dimension {mapped_dim} for {spec!r}.'
        )
      if shape[mapped_dim] != axis_size:
        raise ValueError(
            f'Expected dimension {mapped_dim} of argument leaf with shape'
            f' {shape!r} to equal mesh axis {axis_name!r} size {axis_size}.'
        )
    target = sharding.NamedSharding(mesh, spec)
    if (
        is_abstract
        and not explicit_mesh
        and (isinstance(leaf, core.Tracer) or not has_concrete_ctx)
    ):
      _validate_spec_shape(shape, spec, mesh)
      prepared.append(leaf)
    else:
      prepared.append(_put_leaf(leaf, target))
  return jax.tree.unflatten(treedef, prepared)


def _squeeze_shard(
    arg_shard: Any,
    spec_tree: SpecTree,
    axis_name: AxisName,
    mesh_axis_names: tuple[AxisName, ...],
) -> Any:
  """Removes the singleton dimension mapped to ``axis_name`` on each shard."""
  leaves, treedef = jax.tree.flatten(arg_shard)
  specs = _broadcast_spec_prefix(spec_tree, arg_shard)
  unmapped: list[Any] = []
  for leaf, spec in zip(leaves, specs, strict=True):
    mapped_dim = _find_mapped_dim(spec, axis_name, mesh_axis_names)
    if mapped_dim is None:
      unmapped.append(leaf)
    else:
      unmapped.append(jnp.squeeze(leaf, axis=mapped_dim))
  return jax.tree.unflatten(treedef, unmapped)


def _expand_shard(
    result: Any,
    spec_tree: SpecTree,
    axis_name: AxisName,
    mesh_axis_names: tuple[AxisName, ...],
) -> Any:
  """Inserts a singleton dimension for outputs mapped to ``axis_name``."""
  leaves, treedef = jax.tree.flatten(result)
  specs = _broadcast_spec_prefix(spec_tree, result)
  expanded: list[jax.Array] = []
  for leaf, spec in zip(leaves, specs, strict=True):
    arr = jnp.asarray(leaf)
    mapped_dim = _find_mapped_dim(spec, axis_name, mesh_axis_names)
    if mapped_dim is None:
      out_arr = arr
    else:
      if mapped_dim > arr.ndim:
        raise ValueError(
            f'Output leaf with per-shard shape {arr.shape!r} has rank'
            f' {arr.ndim}, cannot insert mapped dimension {mapped_dim} for'
            f' out_specs entry {spec!r}.'
        )
      out_arr = jnp.expand_dims(arr, axis=mapped_dim)
    if len(spec) > out_arr.ndim:
      raise ValueError(
          f'out_specs entry {spec!r} has rank {len(spec)}, exceeding output'
          f' shape {out_arr.shape!r}.'
      )
    expanded.append(out_arr)
  return jax.tree.unflatten(treedef, expanded)


def jit_distributed(
    f: Callable[..., Any],
    mesh: DeviceMesh,
    axis_name: AxisName,
    *,
    in_specs: SpecTree | None = None,
    out_specs: SpecTree | None = None,
    static_argnames: Sequence[str] | None = None,
    donate_argnames: Sequence[str] | None = None,
    check_vma: bool = True,
) -> Callable[..., Any]:
  """JIT-compiles a per-partition function across a named ``mesh`` axis.

  Wraps ``f`` in ``jax.jit`` and ``jax.shard_map`` with manual execution scoped
  to ``axis_names=frozenset({axis_name})`` so additional mesh axes (e.g. a batch
  axis on a 2D mesh) remain composable. For any input or output leaf whose
  ``PartitionSpec`` maps dimension ``d`` to ``axis_name``, the outer argument or
  return value has ``shape[d] == mesh.shape[axis_name]``, while ``f`` sees that
  per-partition dimension removed. Leaves whose ``PartitionSpec`` omits
  ``axis_name`` (such as ``PartitionSpec()``) are passed and returned replicated
  along ``axis_name`` without squeezing or expanding.

  Args:
    f: Per-partition callable to compile. May contain collective operations over
      ``axis_name`` (e.g. ``lax.psum``, ``lax.pshuffle``, ``lax.axis_index``).
    mesh: ``jax.sharding.Mesh`` or ``jax.sharding.AbstractMesh`` containing
      ``axis_name``. Supports both ``AxisType.Auto`` and ``AxisType.Explicit``
      axes (use ``jax.set_mesh`` at call time when ``mesh`` is an
      ``AbstractMesh``).
    axis_name: Hashable mesh axis name representing the partition dimension.
    in_specs: Optional ``PartitionSpec``, tuple of spec prefix trees (one per
      non-static argument in signature order), or mapping from parameter name to
      spec prefix tree. If ``None``, every non-static argument uses
      ``PartitionSpec(axis_name)``.
    out_specs: Optional ``PartitionSpec`` or PyTree prefix of ``PartitionSpec``
      matching the output of ``f``. If ``None``, every output leaf uses
      ``PartitionSpec(axis_name)``.
    static_argnames: Optional sequence of parameter names treated as static
      compile-time constants (not sharded). If ``None``, defaults to all
      keyword-only parameters of ``f``.
    donate_argnames: Optional sequence of non-static parameter names whose input
      buffers may be donated to outputs by ``jax.jit``. If ``None``, no buffers
      are donated.
    check_vma: Whether to enable static replication/varying checks and optimal
      reverse-mode AD transposes in ``jax.shard_map``. Defaults to ``True``.

  Returns:
    A JIT-compiled callable with the same signature as ``f`` whose inputs and
    outputs carry ``NamedSharding(mesh, spec)`` according to ``in_specs`` and
    ``out_specs``.

  Raises:
    ValueError: If ``axis_name`` is not in ``mesh.axis_names``, or if
      ``static_argnames``, ``donate_argnames``, or ``in_specs`` reference
      invalid or conflicting parameter names.
  """
  if axis_name not in mesh.axis_names:
    raise ValueError(
        f'Axis {axis_name!r} not found in mesh axes {mesh.axis_names!r}.'
    )

  sig = inspect.signature(f)
  params = tuple(sig.parameters.values())
  variadic_kinds = (
      inspect.Parameter.VAR_POSITIONAL,
      inspect.Parameter.VAR_KEYWORD,
  )
  named_params = frozenset(
      p.name for p in params if p.kind not in variadic_kinds
  )
  has_var_keyword = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)

  if static_argnames is None:
    static_set = frozenset(
        p.name for p in params if p.kind == inspect.Parameter.KEYWORD_ONLY
    )
  else:
    static_set = frozenset(static_argnames)
    for name in static_set:
      if name not in named_params and not has_var_keyword:
        raise ValueError(
            f'static_argnames contains unknown or variadic parameter {name!r};'
            f' valid parameters are {sorted(named_params)!r}.'
        )
      if any(p.name == name and p.kind in variadic_kinds for p in params):
        raise ValueError(
            f'Variadic parameter {name!r} cannot be in static_argnames.'
        )

  if donate_argnames is None:
    donate_set: frozenset[str] = frozenset()
  else:
    donate_set = frozenset(donate_argnames)
    for name in donate_set:
      if name not in named_params:
        raise ValueError(
            f'donate_argnames contains unknown or variadic parameter {name!r};'
            f' valid parameters are {sorted(named_params)!r}.'
        )
      if name in static_set:
        raise ValueError(
            f'Parameter {name!r} cannot be in both static_argnames and'
            ' donate_argnames.'
        )

  default_spec = sharding.PartitionSpec(axis_name)
  resolved_out_specs = default_spec if out_specs is None else out_specs
  shmap_out_specs = _restrict_spec_tree_to_axis(
      resolved_out_specs, axis_name, mesh.axis_names
  )
  out_shardings = (
      None
      if isinstance(mesh, sharding.AbstractMesh)
      else _spec_tree_to_shardings(resolved_out_specs, mesh)
  )
  manual_axes = frozenset({axis_name})
  explicit_mesh = _has_explicit_axes(mesh)

  # Eagerly validate in_specs when signature has no variadic parameters (or when
  # a Mapping is supplied for a function with variadic parameters).
  has_variadic = any(p.kind in variadic_kinds for p in params)
  if not has_variadic:
    fixed_dyn_names = tuple(p.name for p in params if p.name not in static_set)
    _resolve_in_specs(
        in_specs,
        fixed_dyn_names,
        default_spec,
        static_set,
        named_params,
        has_var_keyword=False,
    )
  elif isinstance(in_specs, Mapping):
    _resolve_in_specs(
        in_specs,
        (),
        default_spec,
        static_set,
        named_params,
        has_var_keyword=has_var_keyword,
    )

  @functools.lru_cache(maxsize=32)
  def _build_compiled(
      plan: tuple[tuple[str, str, bool], ...],
      dyn_names: tuple[str, ...],
      donate_indices: tuple[int, ...],
  ) -> tuple[Callable[..., Any], tuple[SpecTree, ...]]:
    """Builds and caches the ``jax.jit(jax.shard_map(...))`` callable."""
    dyn_in_specs = _resolve_in_specs(
        in_specs,
        dyn_names,
        default_spec,
        static_set,
        named_params,
        has_var_keyword=has_var_keyword,
    )
    shmap_in_specs = tuple(
        _restrict_spec_tree_to_axis(spec, axis_name, mesh.axis_names)
        for spec in dyn_in_specs
    )
    num_dyn = len(dyn_names)
    num_static = sum(1 for _, _, is_static in plan if is_static)
    static_argnums = tuple(range(num_dyn, num_dyn + num_static))

    def _invoke_f(
        unmapped_dyn: Sequence[Any], static_vals: Sequence[Any]
    ) -> Any:
      pos_args: list[Any] = []
      kw_args: dict[str, Any] = {}
      dyn_iter = iter(unmapped_dyn)
      static_iter = iter(static_vals)
      for kind, name, is_static in plan:
        value = next(static_iter) if is_static else next(dyn_iter)
        if kind == 'pos':
          pos_args.append(value)
        else:
          kw_args[name] = value
      return f(*pos_args, **kw_args)

    is_abstract_mesh = isinstance(mesh, sharding.AbstractMesh)

    def _constrain_tree(tree: Any, spec_tree: SpecTree) -> Any:
      leaves, treedef = jax.tree.flatten(tree)
      specs = _broadcast_spec_prefix(spec_tree, tree)
      constrained = [
          _constrain_or_reshard(leaf, sharding.NamedSharding(mesh, spec))
          for leaf, spec in zip(leaves, specs, strict=True)
      ]
      return jax.tree.unflatten(treedef, constrained)

    def _compiled_entry(*all_args: Any) -> Any:
      dyn_args = all_args[:num_dyn]
      static_vals = all_args[num_dyn:]
      if is_abstract_mesh and not explicit_mesh and num_dyn > 0:
        dyn_args = tuple(
            _constrain_tree(arg, spec)
            for arg, spec in zip(dyn_args, dyn_in_specs, strict=True)
        )
      if num_dyn == 0:

        def _zero_arg_shard() -> Any:
          result = _invoke_f((), static_vals)
          return _expand_shard(
              result, resolved_out_specs, axis_name, mesh.axis_names
          )

        out = jax.shard_map(
            _zero_arg_shard,
            mesh=mesh,
            in_specs=(),
            out_specs=shmap_out_specs,
            axis_names=manual_axes,
            check_vma=check_vma,
        )()
        return (
            _constrain_tree(out, resolved_out_specs)
            if is_abstract_mesh
            else out
        )

      def _dyn_shard(*shard_args: Any) -> Any:
        unmapped = [
            _squeeze_shard(arg, spec, axis_name, mesh.axis_names)
            for arg, spec in zip(shard_args, dyn_in_specs, strict=True)
        ]
        result = _invoke_f(unmapped, static_vals)
        return _expand_shard(
            result, resolved_out_specs, axis_name, mesh.axis_names
        )

      out = jax.shard_map(
          _dyn_shard,
          mesh=mesh,
          in_specs=shmap_in_specs,
          out_specs=shmap_out_specs,
          axis_names=manual_axes,
          check_vma=check_vma,
      )(*dyn_args)
      return (
          _constrain_tree(out, resolved_out_specs) if is_abstract_mesh else out
      )

    if isinstance(mesh, sharding.AbstractMesh):
      compiled = jax.jit(
          _compiled_entry,
          static_argnums=static_argnums,
          donate_argnums=donate_indices,
      )
    else:
      in_shardings = tuple(
          _spec_tree_to_shardings(spec, mesh) for spec in dyn_in_specs
      )
      compiled = jax.jit(
          _compiled_entry,
          in_shardings=in_shardings,
          out_shardings=out_shardings,
          static_argnums=static_argnums,
          donate_argnums=donate_indices,
      )
    return compiled, dyn_in_specs

  @functools.wraps(f)
  def wrapped(*args: Any, **kwargs: Any) -> Any:
    bound = sig.bind(*args, **kwargs)
    bound.apply_defaults()

    plan_entries: list[tuple[str, str, bool]] = []
    dyn_names_list: list[str] = []
    dyn_values: list[Any] = []
    static_values: list[Any] = []
    donate_list: list[int] = []

    for param in params:
      value = bound.arguments[param.name]
      if param.kind in (
          inspect.Parameter.POSITIONAL_ONLY,
          inspect.Parameter.POSITIONAL_OR_KEYWORD,
      ):
        is_static = param.name in static_set
        plan_entries.append(('pos', param.name, is_static))
        if is_static:
          static_values.append(value)
        else:
          if param.name in donate_set:
            donate_list.append(len(dyn_values))
          dyn_names_list.append(param.name)
          dyn_values.append(value)
      elif param.kind == inspect.Parameter.VAR_POSITIONAL:
        for idx, elem in enumerate(value):
          name = f'*{param.name}[{idx}]'
          plan_entries.append(('pos', name, False))
          dyn_names_list.append(name)
          dyn_values.append(elem)
      elif param.kind == inspect.Parameter.KEYWORD_ONLY:
        is_static = param.name in static_set
        plan_entries.append(('kw', param.name, is_static))
        if is_static:
          static_values.append(value)
        else:
          if param.name in donate_set:
            donate_list.append(len(dyn_values))
          dyn_names_list.append(param.name)
          dyn_values.append(value)
      elif param.kind == inspect.Parameter.VAR_KEYWORD:
        for key, elem in value.items():
          is_static = key in static_set
          plan_entries.append(('kw', key, is_static))
          if is_static:
            static_values.append(elem)
          else:
            dyn_names_list.append(key)
            dyn_values.append(elem)

    compiled, dyn_in_specs = _build_compiled(
        tuple(plan_entries),
        tuple(dyn_names_list),
        tuple(donate_list),
    )
    prepared_dyn = [
        _prepare_dynamic_arg(arg, spec, mesh, axis_name, explicit_mesh)
        for arg, spec in zip(dyn_values, dyn_in_specs, strict=True)
    ]
    return compiled(*prepared_dyn, *static_values)

  return wrapped
