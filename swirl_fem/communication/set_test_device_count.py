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

"""Test utilities for configuring JAX host devices and VMA checking modes."""

import contextlib
import os
from typing import Any

import jax


def set_host_platform_device_count(num_devices: int) -> None:
  """Configures JAX to expose ``num_devices`` virtual CPU devices for tests.

  Should be called from ``setUpModule()`` before JAX initializes its backend.
  Respects any pre-configured ``JAX_NUM_CPU_DEVICES`` environment variable or
  ``xla_force_host_platform_device_count`` entry in ``XLA_FLAGS`` so multi-file
  test runners (such as ``pytest -n auto`` with ``JAX_NUM_CPU_DEVICES=12``)
  coexist cleanly with isolated single-file test invocations.

  Args:
    num_devices: Required minimum number of virtual CPU devices (at least 1).

  Raises:
    ValueError: If ``num_devices < 1``.
    RuntimeError: If the JAX backend was already initialized with fewer than
      ``num_devices`` devices.
  """
  if num_devices < 1:
    raise ValueError(f'num_devices must be at least 1; got {num_devices}.')

  xla_flags = os.environ.get('XLA_FLAGS', '')
  current = jax.config.jax_num_cpu_devices
  if (
      not os.environ.get('JAX_NUM_CPU_DEVICES')
      and 'xla_force_host_platform_device_count' not in xla_flags
      and (current is None or current < num_devices)
  ):
    try:
      jax.config.update('jax_num_cpu_devices', num_devices)
    except RuntimeError:
      if jax.device_count() < num_devices:
        raise


def disable_auto_pcast() -> contextlib.AbstractContextManager[Any]:
  """Returns a context disabling implicit VMA promotion when supported by JAX.

  Returns:
    ``jax.auto_pcast(False)`` on JAX versions exposing ``jax.auto_pcast``, or a
    no-op ``contextlib.nullcontext()`` otherwise.
  """
  auto_pcast = getattr(jax, 'auto_pcast', None)
  if auto_pcast is None:
    return contextlib.nullcontext()
  return auto_pcast(False)
