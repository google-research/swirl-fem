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

"""Pytest session configuration for running Swirl-FEM tests standalone."""

import os
import sys

from absl import flags
import jax
import pytest

_DEFAULT_NUM_CPU_DEVICES = 12


def _configure_jax_defaults() -> None:
  """Applies default x64 and virtual CPU device settings when unset in env."""
  if 'JAX_ENABLE_X64' not in os.environ:
    jax.config.update('jax_enable_x64', True)

  xla_flags = os.environ.get('XLA_FLAGS', '')
  current = jax.config.jax_num_cpu_devices
  if (
      not os.environ.get('JAX_NUM_CPU_DEVICES')
      and 'xla_force_host_platform_device_count' not in xla_flags
      and (current is None or current < _DEFAULT_NUM_CPU_DEVICES)
  ):
    try:
      jax.config.update('jax_num_cpu_devices', _DEFAULT_NUM_CPU_DEVICES)
    except RuntimeError:
      pass


_configure_jax_defaults()


@pytest.fixture(scope='session', autouse=True)
def _parse_absl_flags() -> None:
  """Ensures ``absl.flags.FLAGS`` is parsed when running under ``pytest``."""
  if not flags.FLAGS.is_parsed():
    flags.FLAGS(sys.argv[:1])
