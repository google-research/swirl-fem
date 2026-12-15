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

"""Unit tests for Swirl-FEM standalone pytest session configuration."""

from collections.abc import Callable, Iterator, Mapping, Sequence
import contextlib
import os
import types
from typing import Any
from unittest import mock

from absl import flags
from absl.testing import absltest
from absl.testing import parameterized
from swirl_fem import conftest

_MANAGED_ENV_VARS = (
    'JAX_ENABLE_X64',
    'JAX_NUM_CPU_DEVICES',
    'XLA_FLAGS',
)


class _FakeJaxConfig:
  """In-memory stand-in for ``jax.config`` recording ``update`` calls."""

  def __init__(
      self,
      *,
      jax_num_cpu_devices: int | None = None,
      raise_on_cpu_update: bool = False,
  ) -> None:
    self.jax_num_cpu_devices = jax_num_cpu_devices
    self.raise_on_cpu_update = raise_on_cpu_update
    self.updates: list[tuple[str, Any]] = []

  def update(self, name: str, val: Any) -> None:
    if name == 'jax_num_cpu_devices' and self.raise_on_cpu_update:
      raise RuntimeError('JAX backend already initialized.')
    self.updates.append((name, val))
    if name == 'jax_num_cpu_devices':
      self.jax_num_cpu_devices = int(val)


class _FakeJax:
  """Minimal namespace exposing a fake ``config`` object to ``conftest``."""

  def __init__(self, config: _FakeJaxConfig) -> None:
    self.config = config


class _RecordingFlagValues:
  """Wrapper around a real ``absl.flags.FlagValues`` recording parse calls."""

  def __init__(self) -> None:
    self._inner = flags.FlagValues()
    self.parse_calls: list[list[str]] = []

  def is_parsed(self) -> bool:
    return self._inner.is_parsed()

  def __call__(
      self,
      argv: Sequence[str],
      known_only: bool = False,
  ) -> list[str]:
    self.parse_calls.append(list(argv))
    return self._inner(argv, known_only=known_only)


@contextlib.contextmanager
def _patched_env(overrides: Mapping[str, str]) -> Iterator[None]:
  """Overrides managed JAX/XLA env vars while preserving all other keys."""
  with mock.patch.dict(os.environ, {}, clear=False):
    for key in _MANAGED_ENV_VARS:
      os.environ.pop(key, None)
    os.environ.update(overrides)
    yield


def _unwrap_fixture(fixture_obj: Any) -> Callable[[], None]:
  """Extracts the underlying callable from a ``pytest.fixture`` definition."""
  getter = getattr(fixture_obj, '_get_wrapped_function', None)
  if callable(getter):
    return getter()
  return getattr(fixture_obj, '__wrapped__', fixture_obj)


class ConftestTest(parameterized.TestCase):

  def test_configure_jax_defaults_sets_x64_and_cpu_devices_when_unset(
      self,
  ) -> None:
    fake_cfg = _FakeJaxConfig(jax_num_cpu_devices=None)
    with _patched_env({}), mock.patch.object(
        conftest, 'jax', _FakeJax(fake_cfg)
    ):
      conftest._configure_jax_defaults()

    self.assertEqual(
        fake_cfg.updates,
        [
            ('jax_enable_x64', True),
            ('jax_num_cpu_devices', conftest._DEFAULT_NUM_CPU_DEVICES),
        ],
    )
    self.assertEqual(
        fake_cfg.jax_num_cpu_devices, conftest._DEFAULT_NUM_CPU_DEVICES
    )

  @parameterized.named_parameters(
      ('disabled_zero', '0'),
      ('enabled_one', '1'),
      ('empty_string_present', ''),
  )
  def test_configure_jax_defaults_respects_jax_enable_x64_env(
      self, env_val: str
  ) -> None:
    fake_cfg = _FakeJaxConfig(jax_num_cpu_devices=1)
    with _patched_env({'JAX_ENABLE_X64': env_val}), mock.patch.object(
        conftest, 'jax', _FakeJax(fake_cfg)
    ):
      conftest._configure_jax_defaults()

    self.assertEqual(
        fake_cfg.updates,
        [('jax_num_cpu_devices', conftest._DEFAULT_NUM_CPU_DEVICES)],
    )

  def test_configure_jax_defaults_respects_jax_num_cpu_devices_env(
      self,
  ) -> None:
    fake_cfg = _FakeJaxConfig(jax_num_cpu_devices=4)
    with _patched_env({'JAX_NUM_CPU_DEVICES': '4'}), mock.patch.object(
        conftest, 'jax', _FakeJax(fake_cfg)
    ):
      conftest._configure_jax_defaults()

    self.assertEqual(fake_cfg.updates, [('jax_enable_x64', True)])
    self.assertEqual(fake_cfg.jax_num_cpu_devices, 4)

  def test_configure_jax_defaults_treats_empty_jax_num_cpu_devices_as_unset(
      self,
  ) -> None:
    fake_cfg = _FakeJaxConfig(jax_num_cpu_devices=2)
    with _patched_env({'JAX_NUM_CPU_DEVICES': ''}), mock.patch.object(
        conftest, 'jax', _FakeJax(fake_cfg)
    ):
      conftest._configure_jax_defaults()

    self.assertEqual(
        fake_cfg.updates,
        [
            ('jax_enable_x64', True),
            ('jax_num_cpu_devices', conftest._DEFAULT_NUM_CPU_DEVICES),
        ],
    )

  @parameterized.named_parameters(
      ('device_count_only', '--xla_force_host_platform_device_count=8'),
      (
          'combined_with_other_flags',
          (
              '--xla_cpu_enable_fast_math=false '
              '--xla_force_host_platform_device_count=6'
          ),
      ),
  )
  def test_configure_jax_defaults_respects_xla_flags_device_count(
      self, xla_flags: str
  ) -> None:
    fake_cfg = _FakeJaxConfig(jax_num_cpu_devices=None)
    with _patched_env({'XLA_FLAGS': xla_flags}), mock.patch.object(
        conftest, 'jax', _FakeJax(fake_cfg)
    ):
      conftest._configure_jax_defaults()

    self.assertEqual(fake_cfg.updates, [('jax_enable_x64', True)])
    self.assertIsNone(fake_cfg.jax_num_cpu_devices)

  def test_configure_jax_defaults_applies_default_with_unrelated_xla_flags(
      self,
  ) -> None:
    fake_cfg = _FakeJaxConfig(jax_num_cpu_devices=4)
    unrelated_flags = '--xla_cpu_enable_fast_math=false'
    with _patched_env({'XLA_FLAGS': unrelated_flags}), mock.patch.object(
        conftest, 'jax', _FakeJax(fake_cfg)
    ):
      conftest._configure_jax_defaults()

    self.assertEqual(
        fake_cfg.updates,
        [
            ('jax_enable_x64', True),
            ('jax_num_cpu_devices', conftest._DEFAULT_NUM_CPU_DEVICES),
        ],
    )

  @parameterized.named_parameters(
      ('equal_to_default', 12),
      ('greater_than_default', 16),
  )
  def test_configure_jax_defaults_keeps_sufficient_existing_cpu_devices(
      self, existing_devices: int
  ) -> None:
    fake_cfg = _FakeJaxConfig(jax_num_cpu_devices=existing_devices)
    with _patched_env({}), mock.patch.object(
        conftest, 'jax', _FakeJax(fake_cfg)
    ):
      conftest._configure_jax_defaults()

    self.assertEqual(fake_cfg.updates, [('jax_enable_x64', True)])
    self.assertEqual(fake_cfg.jax_num_cpu_devices, existing_devices)

  def test_configure_jax_defaults_ignores_runtime_error_after_backend_init(
      self,
  ) -> None:
    fake_cfg = _FakeJaxConfig(jax_num_cpu_devices=1, raise_on_cpu_update=True)
    with _patched_env({}), mock.patch.object(
        conftest, 'jax', _FakeJax(fake_cfg)
    ):
      conftest._configure_jax_defaults()

    self.assertEqual(fake_cfg.updates, [('jax_enable_x64', True)])
    self.assertEqual(fake_cfg.jax_num_cpu_devices, 1)

  def test_parse_absl_flags_parses_program_name_once_idempotently(self) -> None:
    parse_fn = _unwrap_fixture(conftest._parse_absl_flags)
    flag_values = _RecordingFlagValues()
    fake_flags = types.SimpleNamespace(**{'FLAGS': flag_values})
    argv = ['pytest_runner', '--unrecognized-pytest-option', '-k', 'foo']

    with mock.patch.object(conftest, 'flags', fake_flags), mock.patch.object(
        conftest.sys, 'argv', argv
    ):
      self.assertFalse(flag_values.is_parsed())
      parse_fn()
      self.assertTrue(flag_values.is_parsed())
      self.assertEqual(flag_values.parse_calls, [['pytest_runner']])

      # Repeated calls must be no-ops once parsed.
      parse_fn()
      parse_fn()
      self.assertEqual(flag_values.parse_calls, [['pytest_runner']])

  def test_parse_absl_flags_noop_when_already_parsed(self) -> None:
    parse_fn = _unwrap_fixture(conftest._parse_absl_flags)
    flag_values = _RecordingFlagValues()
    flag_values(['already_parsed'])
    flag_values.parse_calls.clear()
    fake_flags = types.SimpleNamespace(**{'FLAGS': flag_values})

    with mock.patch.object(conftest, 'flags', fake_flags), mock.patch.object(
        conftest.sys, 'argv', ['other_prog']
    ):
      parse_fn()

    self.assertEmpty(flag_values.parse_calls)


if __name__ == '__main__':
  absltest.main()
