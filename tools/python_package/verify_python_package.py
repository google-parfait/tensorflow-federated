# Copyright 2026, The TensorFlow Federated Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Verifies built TFF wheel metadata, Linux ELF invariants, and bindings.

Usage:
  verify_python_package.py wheel <wheel_path>
  verify_python_package.py elf <tff_pkg_dir> [--max_glibc=<major.minor>]
  verify_python_package.py bindings [--max_glibc=<major.minor>]
"""

from collections.abc import Sequence
import importlib.util
import os
import platform
import re
import shutil
import subprocess
import sys
import zipfile

_REQUIRED_PYTHON_SPECS = frozenset({'>=3.12', '<3.14'})
_REQUIRED_SHARED_LIBRARY_PREFIXES = (
    'tensorflow_federated/cc/core/impl/executors/executor_bindings',
    'tensorflow_federated/cc/core/impl/executors/tensorflow_bindings',
)
_FORBIDDEN_WHEEL_SUBSTRINGS = (
    'worker_binary',
    'cc/core/impl/aggregation/',
    'cc/core/impl/executor_stacks/executor_stack_bindings',
    'executor_test_utils_bindings',
)
_CC_PACKAGE_PREFIX = 'tensorflow_federated/cc/'
_WHEEL_METADATA_SUFFIX = '.dist-info/WHEEL'
_PACKAGE_METADATA_SUFFIX = '.dist-info/METADATA'
_LINUX_PLATFORM_PREFIX = 'manylinux_2_27_'

_EXECUTORS_REL_DIR = os.path.join('cc', 'core', 'impl', 'executors')
_STACKS_REL_DIR = os.path.join('cc', 'core', 'impl', 'executor_stacks')
_REQUIRED_RPATH_PATTERN = re.compile(
    r'\((RUNPATH|RPATH)\).*\$ORIGIN/\.\./\.\./\.\./\.\./\.\./tensorflow'
)
_REQUIRED_NEEDED_LIBS = (
    'libtensorflow_framework.so.2',
    'libtensorflow_cc.so.2',
)
_REQUIRED_DEFINED_INIT_SYMBOLS = (
    ('executor_bindings', 'PyInit_executor_bindings'),
    ('tensorflow_bindings', 'PyInit_tensorflow_bindings'),
)
_FORBIDDEN_DEFINED_SYMBOL_PATTERN = re.compile(
    r'tensorflow_federated::|google::protobuf::'
)
_MAX_LEAKED_SYMBOLS_REPORTED = 20
_REQUIRED_UNDEF_HASH_SEED_PATTERN = re.compile(r'MixingHashState.*kSeed')
_FORBIDDEN_UNDEF_DESCRIPTOR_POOL = 'DescriptorPool::generated_pool'
_SYMTAB_SECTION_PATTERN = re.compile(r'\s\.symtab\s')

_INVALID_VALUE_REF = 999999
_NOT_FOUND_STATUS_CODE = 5
_UNAVAILABLE_STATUS_CODE = 14
_SINGLE_CLIENT = 1
_GLIBC_VERSION_PATTERN = re.compile(r'GLIBC_(\d+(?:\.\d+)+)')
_MAX_GLIBC_FLAG_PREFIX = '--max_glibc='


def _require(condition: bool, message: str) -> None:
  """Raises RuntimeError with message if condition is false."""
  if not condition:
    raise RuntimeError(message)


def parse_version_tuple(version_str: str) -> tuple[int, ...]:
  """Parses a dotted numeric version string into a comparable integer tuple."""
  return tuple(int(part) for part in version_str.split('.'))


def _find_single_so(directory: str, prefix: str) -> str:
  """Finds exactly one shared library matching prefix*.so in directory."""
  _require(
      os.path.isdir(directory),
      f'Expected shared library directory to exist: {directory}',
  )
  matches = [
      os.path.join(directory, name)
      for name in sorted(os.listdir(directory))
      if name.startswith(prefix) and name.endswith('.so')
  ]
  _require(
      len(matches) == 1,
      f'Expected 1 {prefix}*.so in {directory}, found {matches}',
  )
  return matches[0]


def verify_glibc_max(so_paths: Sequence[str], max_glibc: str) -> None:
  """Verifies Linux shared libraries require no GLIBC version above max_glibc."""
  max_tuple = parse_version_tuple(max_glibc)
  for so_path in so_paths:
    output = subprocess.check_output(
        ['readelf', '--version-info', so_path], text=True
    )
    versions = sorted(
        {m.group(1) for m in _GLIBC_VERSION_PATTERN.finditer(output)},
        key=parse_version_tuple,
    )
    too_new = [v for v in versions if parse_version_tuple(v) > max_tuple]
    _require(
        not too_new,
        f'{so_path} requires GLIBC versions {too_new} above max {max_glibc}',
    )
  print(f'Verified GLIBC symbol versions <= {max_glibc}.')


def verify_linux_elf(pkg_dir: str, max_glibc: str = '') -> None:
  """Verifies Linux ELF RPATH, NEEDED, visibility, strip, and GLIBC ceiling."""
  _require(
      shutil.which('readelf') is not None and shutil.which('nm') is not None,
      'readelf and nm (binutils) are required for Linux ELF checks',
  )

  exec_dir = os.path.join(pkg_dir, _EXECUTORS_REL_DIR)
  stack_dir = os.path.join(pkg_dir, _STACKS_REL_DIR)
  if os.path.isdir(stack_dir):
    stack_sos = [n for n in os.listdir(stack_dir) if n.endswith('.so')]
    _require(
        not stack_sos,
        f'Unexpected executor_stack .so files under {stack_dir}: {stack_sos}',
    )

  tf_so = _find_single_so(exec_dir, 'tensorflow_bindings')
  exec_so = _find_single_so(exec_dir, 'executor_bindings')

  dynamic_info = subprocess.check_output(['readelf', '-d', tf_so], text=True)
  _require(
      _REQUIRED_RPATH_PATTERN.search(dynamic_info) is not None,
      f'{tf_so} missing expected TensorFlow RPATH/RUNPATH:\n{dynamic_info}',
  )
  for needed_lib in _REQUIRED_NEEDED_LIBS:
    _require(
        needed_lib in dynamic_info,
        f'{tf_so} missing NEEDED {needed_lib}:\n{dynamic_info}',
    )

  tf_undef = subprocess.check_output(
      ['nm', '-D', '-C', '--undefined-only', tf_so], text=True
  )
  _require(
      _REQUIRED_UNDEF_HASH_SEED_PATTERN.search(tf_undef) is not None,
      f'{tf_so} missing undefined MixingHashState::kSeed',
  )
  _require(
      _FORBIDDEN_UNDEF_DESCRIPTOR_POOL not in tf_undef,
      f'{tf_so} unexpectedly has undefined {_FORBIDDEN_UNDEF_DESCRIPTOR_POOL}',
  )

  so_by_prefix = {
      'executor_bindings': exec_so,
      'tensorflow_bindings': tf_so,
  }
  for prefix, init_symbol in _REQUIRED_DEFINED_INIT_SYMBOLS:
    so_path = so_by_prefix[prefix]
    defined = subprocess.check_output(
        ['nm', '-D', '-C', '-g', '--defined-only', so_path], text=True
    )
    _require(
        init_symbol in defined,
        f'{so_path} missing exported {init_symbol}',
    )
    leaked = [
        line
        for line in defined.splitlines()
        if _FORBIDDEN_DEFINED_SYMBOL_PATTERN.search(line)
    ]
    if leaked:
      sample = '\n'.join(leaked[:_MAX_LEAKED_SYMBOLS_REPORTED])
      raise RuntimeError(f'{so_path} leaks hidden C++ symbols:\n{sample}')

    sections = subprocess.check_output(
        ['readelf', '-S', '-W', so_path], text=True
    )
    _require(
        _SYMTAB_SECTION_PATTERN.search(sections) is None,
        f'{so_path} was not stripped (.symtab still present)',
    )

  if max_glibc:
    verify_glibc_max([exec_so, tf_so], max_glibc)

  print('Verified Linux ELF RPATH, NEEDED, visibility, and stripped checks.')


def verify_wheel(wheel_path: str) -> None:
  """Verifies wheel filename tags, metadata headers, and archive contents."""
  wheel_filename = os.path.basename(wheel_path)
  py_tag = f'cp{sys.version_info[0]}{sys.version_info[1]}'
  expected_abi_tag = f'{py_tag}-{py_tag}-'

  _require(
      expected_abi_tag in wheel_filename,
      f'Expected wheel filename {wheel_filename!r} to contain '
      f'{expected_abi_tag!r}',
  )
  expected_plat_tag = None
  if platform.system() == 'Linux':
    expected_plat_tag = f'{_LINUX_PLATFORM_PREFIX}{platform.machine()}'
    _require(
        wheel_filename.endswith(f'-{expected_plat_tag}.whl'),
        f'Expected Linux wheel filename {wheel_filename!r} to end with '
        f'-{expected_plat_tag}.whl',
    )

  with zipfile.ZipFile(wheel_path) as whl:
    names = whl.namelist()

    wheel_meta_files = [
        name for name in names if name.endswith(_WHEEL_METADATA_SUFFIX)
    ]
    _require(
        len(wheel_meta_files) == 1,
        f'Expected 1 {_WHEEL_METADATA_SUFFIX} entry, found {wheel_meta_files}',
    )
    wheel_meta = whl.read(wheel_meta_files[0]).decode('utf-8')
    wheel_meta_lines = wheel_meta.splitlines()
    _require(
        'Root-Is-Purelib: false' in wheel_meta_lines,
        f'Expected Root-Is-Purelib: false in WHEEL metadata:\n{wheel_meta}',
    )
    expected_tag_prefix = f'Tag: {py_tag}-{py_tag}-'
    if expected_plat_tag is not None:
      expected_tag_line = f'{expected_tag_prefix}{expected_plat_tag}'
      _require(
          expected_tag_line in wheel_meta_lines,
          f'Expected {expected_tag_line!r} in WHEEL metadata:\n{wheel_meta}',
      )
    else:
      _require(
          any(
              line.startswith(expected_tag_prefix) for line in wheel_meta_lines
          ),
          f'Expected line starting with {expected_tag_prefix!r} in '
          f'WHEEL:\n{wheel_meta}',
      )

    pkg_meta_files = [
        name for name in names if name.endswith(_PACKAGE_METADATA_SUFFIX)
    ]
    _require(
        len(pkg_meta_files) == 1,
        f'Expected 1 {_PACKAGE_METADATA_SUFFIX} entry, found {pkg_meta_files}',
    )
    pkg_meta = whl.read(pkg_meta_files[0]).decode('utf-8')
    req_python_lines = [
        line.split(':', 1)[1].strip()
        for line in pkg_meta.splitlines()
        if line.startswith('Requires-Python:')
    ]
    _require(
        len(req_python_lines) == 1,
        'Expected 1 Requires-Python header in METADATA, found '
        f'{req_python_lines}',
    )
    req_python_parts = {
        part.strip() for part in req_python_lines[0].split(',') if part.strip()
    }
    _require(
        req_python_parts == _REQUIRED_PYTHON_SPECS,
        f'Expected Requires-Python {_REQUIRED_PYTHON_SPECS!r}, got '
        f'{req_python_lines[0]!r}',
    )

  for prefix in _REQUIRED_SHARED_LIBRARY_PREFIXES:
    _require(
        any(name.startswith(prefix) and name.endswith('.so') for name in names),
        f'Missing shared library matching {prefix}*.so in wheel',
    )

  for name in names:
    for forbidden in _FORBIDDEN_WHEEL_SUBSTRINGS:
      _require(
          forbidden not in name,
          f'Unexpected forbidden entry in wheel: {name}',
      )
    if name.startswith(_CC_PACKAGE_PREFIX):
      _require(
          not name.endswith('.h'), f'Unexpected C++ header in wheel: {name}'
      )
      _require(
          not name.endswith('__init__.py'),
          f'Unexpected __init__.py under cc/ in wheel: {name}',
      )

  print('Verified wheel tags, metadata, and contents.')


def verify_bindings(max_glibc: str = '') -> None:
  """Verifies installed pybind11 extensions and status_casters error types."""
  # Import installed package dependencies lazily so `wheel` stays stdlib-only.
  # pylint: disable=g-import-not-at-top
  import federated_language
  import portpicker
  from tensorflow_federated.cc.core.impl.executors import executor_bindings
  from tensorflow_federated.cc.core.impl.executors import tensorflow_bindings
  from tensorflow_federated.python.core.impl.executor_stacks import executor_stack_bindings
  from tensorflow_federated.python.core.impl.executors import executors_errors
  # pylint: enable=g-import-not-at-top

  _require(
      'pybind11_abseil' not in sys.modules,
      'pybind11_abseil must not be loaded in sys.modules',
  )
  _require(
      importlib.util.find_spec('pybind11_abseil') is None,
      'pybind11_abseil must not be importable in the wheel environment',
  )
  try:
    stack_spec = importlib.util.find_spec(
        'tensorflow_federated.cc.core.impl.executor_stacks'
        '.executor_stack_bindings'
    )
  except ModuleNotFoundError:
    stack_spec = None
  _require(
      stack_spec is None,
      'executor_stack_bindings must not be present under cc/',
  )
  _require(
      executor_bindings.__name__.endswith('executor_bindings'),
      f'Unexpected executor_bindings module name: {executor_bindings.__name__}',
  )
  _require(
      tensorflow_bindings.__name__.endswith('tensorflow_bindings'),
      'Unexpected tensorflow_bindings module name: '
      f'{tensorflow_bindings.__name__}',
  )

  # Check that C++ absl::Status errors expose `.status` in pip wheels and work
  # with `executors_errors.is_absl_status_retryable_error`.
  executor = tensorflow_bindings.create_tensorflow_executor()
  try:
    executor.materialize(_INVALID_VALUE_REF)
  except Exception as exc:  # pylint: disable=broad-except
    _require(
        'pybind11_abseil' not in sys.modules,
        'pybind11_abseil must not be imported during status translation',
    )
    # Check the exact builtins.Exception fallback, not a StatusNotOk subclass.
    _require(
        type(exc) is Exception,  # pylint: disable=unidiomatic-typecheck
        f'Expected Exception fallback, got {type(exc)!r}',
    )
    _require(hasattr(exc, 'status'), f'Missing .status attribute on {exc!r}')
    _require(hasattr(exc.status, 'code_int'), 'Missing .status.code_int()')
    _require(hasattr(exc.status, 'message'), 'Missing .status.message()')
    _require(hasattr(exc.status, 'to_string'), 'Missing .status.to_string()')
    _require(
        exc.status.code_int() == _NOT_FOUND_STATUS_CODE,
        f'Expected NOT_FOUND ({_NOT_FOUND_STATUS_CODE}), got '
        f'{exc.status.code_int()}',
    )
    _require(
        isinstance(exc.status.message(), str) and bool(exc.status.message()),
        f'Expected non-empty status message, got {exc.status.message()!r}',
    )
    _require(
        isinstance(exc.status.to_string(), str)
        and bool(exc.status.to_string()),
        f'Expected non-empty status string, got {exc.status.to_string()!r}',
    )
    _require(
        not executors_errors.is_absl_status_retryable_error(exc),
        f'Expected NOT_FOUND error not to be retryable: {exc!r}',
    )
  else:
    raise RuntimeError('Expected NOT_FOUND exception from materialize()')

  # Check that retryable C++ absl::Status errors (UNAVAILABLE, code 14) are
  # classified as retryable.
  unused_port = portpicker.pick_unused_port()
  channel = executor_bindings.create_insecure_grpc_channel(
      f'localhost:{unused_port}'
  )
  try:
    executor_stack_bindings.create_remote_executor_stack(
        [channel], {federated_language.CLIENTS: _SINGLE_CLIENT}
    )
  except Exception as exc:  # pylint: disable=broad-except
    # Check the exact builtins.Exception fallback, not a StatusNotOk subclass.
    _require(
        type(exc) is Exception,  # pylint: disable=unidiomatic-typecheck
        f'Expected Exception fallback, got {type(exc)!r}',
    )
    _require(hasattr(exc, 'status'), f'Missing .status attribute on {exc!r}')
    _require(
        exc.status.code_int() == _UNAVAILABLE_STATUS_CODE,
        f'Expected UNAVAILABLE ({_UNAVAILABLE_STATUS_CODE}), got '
        f'{exc.status.code_int()}',
    )
    _require(
        executors_errors.is_absl_status_retryable_error(exc),
        f'Expected UNAVAILABLE error to be retryable: {exc!r}',
    )
  else:
    raise RuntimeError(
        'Expected UNAVAILABLE exception from create_remote_executor_stack()'
    )

  if max_glibc and platform.system() == 'Linux':
    verify_glibc_max(
        [executor_bindings.__file__, tensorflow_bindings.__file__],
        max_glibc,
    )

  print('Verified pybind bindings and status_casters in pip package.')


def main(argv: Sequence[str]) -> None:
  if len(argv) == 3 and argv[1] == 'wheel':
    verify_wheel(argv[2])
  elif len(argv) == 3 and argv[1] == 'elf':
    verify_linux_elf(argv[2])
  elif (
      len(argv) == 4
      and argv[1] == 'elf'
      and argv[3].startswith(_MAX_GLIBC_FLAG_PREFIX)
  ):
    verify_linux_elf(
        argv[2], max_glibc=argv[3].removeprefix(_MAX_GLIBC_FLAG_PREFIX)
    )
  elif len(argv) == 2 and argv[1] == 'bindings':
    verify_bindings()
  elif (
      len(argv) == 3
      and argv[1] == 'bindings'
      and argv[2].startswith(_MAX_GLIBC_FLAG_PREFIX)
  ):
    verify_bindings(max_glibc=argv[2].removeprefix(_MAX_GLIBC_FLAG_PREFIX))
  else:
    raise SystemExit(
        f'usage: {argv[0]} (wheel <wheel_path> | elf <tff_pkg_dir>'
        ' [--max_glibc=<major.minor>] | bindings'
        ' [--max_glibc=<major.minor>])'
    )


if __name__ == '__main__':
  main(sys.argv)
