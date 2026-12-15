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

"""Tests for set_test_device_count utilities."""

import contextlib
import os
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from swirl_fem.communication import set_test_device_count

_NUM_DEVICES = 4
_PRE_INIT_TRANSITIONS: list[tuple[int, int]] = []


def setUpModule() -> None:
  xla_flags = os.environ.get('XLA_FLAGS', '')
  current = jax.config.jax_num_cpu_devices
  if (
      not os.environ.get('JAX_NUM_CPU_DEVICES')
      and 'xla_force_host_platform_device_count' not in xla_flags
      and (current is None or current < 2)
  ):
    set_test_device_count.set_host_platform_device_count(2)
    _PRE_INIT_TRANSITIONS.append((2, int(jax.config.jax_num_cpu_devices)))
    set_test_device_count.set_host_platform_device_count(_NUM_DEVICES)
    _PRE_INIT_TRANSITIONS.append(
        (_NUM_DEVICES, int(jax.config.jax_num_cpu_devices))
    )
    # Smaller requests must never downgrade an already-configured higher count.
    set_test_device_count.set_host_platform_device_count(1)
    _PRE_INIT_TRANSITIONS.append((1, int(jax.config.jax_num_cpu_devices)))
  else:
    set_test_device_count.set_host_platform_device_count(_NUM_DEVICES)


class SetTestDeviceCountTest(parameterized.TestCase):

  def test_pre_init_device_count_progression(self) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    if _PRE_INIT_TRANSITIONS:
      self.assertEqual(
          _PRE_INIT_TRANSITIONS,
          [(2, 2), (_NUM_DEVICES, _NUM_DEVICES), (1, _NUM_DEVICES)],
      )

  @parameterized.parameters(0, -1, -8)
  def test_invalid_device_count_raises(self, bad_count: int) -> None:
    with self.assertRaisesRegex(ValueError, 'at least 1'):
      set_test_device_count.set_host_platform_device_count(bad_count)

  def test_post_init_allows_leq_and_rejects_excess(self) -> None:
    actual = jax.device_count()
    self.assertGreaterEqual(actual, _NUM_DEVICES)

    with mock.patch.dict(os.environ, {}, clear=False):
      os.environ.pop('JAX_NUM_CPU_DEVICES', None)
      os.environ['XLA_FLAGS'] = ''
      # Requesting <= current device count succeeds after backend init.
      set_test_device_count.set_host_platform_device_count(1)
      set_test_device_count.set_host_platform_device_count(actual)

      # Requesting strictly more devices after backend init raises RuntimeError.
      with self.assertRaises(RuntimeError):
        set_test_device_count.set_host_platform_device_count(actual + 1)

  def test_respects_jax_num_cpu_devices_env(self) -> None:
    actual = jax.device_count()
    with mock.patch.dict(
        os.environ,
        {'JAX_NUM_CPU_DEVICES': str(actual), 'XLA_FLAGS': ''},
        clear=False,
    ):
      # Short-circuits before jax.config.update, avoiding RuntimeError.
      set_test_device_count.set_host_platform_device_count(actual + 10)

  def test_respects_xla_flags_device_count_env(self) -> None:
    actual = jax.device_count()
    xla_flag = f'--xla_force_host_platform_device_count={actual}'
    with mock.patch.dict(os.environ, {'XLA_FLAGS': xla_flag}, clear=False):
      os.environ.pop('JAX_NUM_CPU_DEVICES', None)
      # Short-circuits before jax.config.update, avoiding RuntimeError.
      set_test_device_count.set_host_platform_device_count(actual + 10)

  def test_disable_auto_pcast_restores_on_normal_exit(self) -> None:
    if not hasattr(jax, 'auto_pcast'):
      with set_test_device_count.disable_auto_pcast():
        pass
      return

    with jax.auto_pcast(True):
      self.assertTrue(jax.config.jax_auto_pcast)
      with set_test_device_count.disable_auto_pcast():
        self.assertFalse(jax.config.jax_auto_pcast)
      self.assertTrue(jax.config.jax_auto_pcast)

    with jax.auto_pcast(False):
      self.assertFalse(jax.config.jax_auto_pcast)
      with set_test_device_count.disable_auto_pcast():
        self.assertFalse(jax.config.jax_auto_pcast)
      self.assertFalse(jax.config.jax_auto_pcast)

  def test_disable_auto_pcast_restores_on_exception(self) -> None:
    if not hasattr(jax, 'auto_pcast'):
      return

    with jax.auto_pcast(True):
      self.assertTrue(jax.config.jax_auto_pcast)
      inside_state: list[bool] = []
      with self.assertRaisesRegex(RuntimeError, 'boom'):
        with set_test_device_count.disable_auto_pcast():
          inside_state.append(bool(jax.config.jax_auto_pcast))
          raise RuntimeError('boom')
      self.assertEqual(inside_state, [False])
      self.assertTrue(jax.config.jax_auto_pcast)

  def test_disable_auto_pcast_nested_usage(self) -> None:
    if not hasattr(jax, 'auto_pcast'):
      return

    with jax.auto_pcast(True):
      self.assertTrue(jax.config.jax_auto_pcast)
      with set_test_device_count.disable_auto_pcast():
        self.assertFalse(jax.config.jax_auto_pcast)
        with jax.auto_pcast(True):
          self.assertTrue(jax.config.jax_auto_pcast)
          with set_test_device_count.disable_auto_pcast():
            self.assertFalse(jax.config.jax_auto_pcast)
          self.assertTrue(jax.config.jax_auto_pcast)
        self.assertFalse(jax.config.jax_auto_pcast)
      self.assertTrue(jax.config.jax_auto_pcast)

  def test_disable_auto_pcast_fallback_when_unsupported(self) -> None:
    with mock.patch.object(jax, 'auto_pcast', None, create=True):
      ctx = set_test_device_count.disable_auto_pcast()
      self.assertIsInstance(ctx, contextlib.nullcontext)
      with ctx:
        pass


if __name__ == '__main__':
  absltest.main()
