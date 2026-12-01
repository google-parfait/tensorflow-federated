#!/usr/bin/env bash
# Copyright 2019, The TensorFlow Federated Authors.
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
#
# Tool to test the TensorFlow Federated Python package.
set -e

# Initialize Bazel runfiles when running under Bazel; allow standalone runs.
f=bazel_tools/tools/bash/runfiles/runfiles.bash
# shellcheck source=/dev/null
if source "${RUNFILES_DIR:-/dev/null}/$f" 2>/dev/null || \
   source "$(grep -sm1 "^$f " "${RUNFILES_MANIFEST_FILE:-/dev/null}" | cut -f2- -d' ')" 2>/dev/null || \
   source "$0.runfiles/$f" 2>/dev/null || \
   source "$(dirname "$0")/$f" 2>/dev/null || \
   source "$(dirname "$(realpath "$0")")/$f" 2>/dev/null; then
  if [[ -z "${RUNFILES_DIR:-}" ]]; then
    if [[ -d "$0.runfiles" ]]; then
      export RUNFILES_DIR="$0.runfiles"
    elif [[ -d "$(dirname "$0")/.runfiles" ]]; then
      export RUNFILES_DIR="$(dirname "$0")/.runfiles"
    elif [[ -d "$(dirname "$(realpath "$0")").runfiles" ]]; then
      export RUNFILES_DIR="$(dirname "$(realpath "$0")").runfiles"
    fi
  fi
  runfiles_export_envvars
fi
unset f

usage() {
  local script_name
  script_name=$(basename "${0}")
  echo "usage: ${script_name} --package=<path> [--max_glibc=<major.minor>]"
  echo "  --package=<path>          A path to a local Python package."
  echo "  --max_glibc=<major.minor> Optional maximum Linux GLIBC symbol version."
}

main() {
  local runfiles_dir="${RUNFILES_DIR:-}"
  if [[ -z "${runfiles_dir}" ]]; then
    if [[ -d "${0}.runfiles" ]]; then
      runfiles_dir="${0}.runfiles"
    elif [[ -d "${BASH_SOURCE[0]}.runfiles" ]]; then
      runfiles_dir="${BASH_SOURCE[0]}.runfiles"
    else
      local dir_name
      dir_name=$(dirname "${BASH_SOURCE[0]}")
      if [[ "${dir_name}" == *.runfiles* ]]; then
        runfiles_dir="${dir_name%%.runfiles*}.runfiles"
      fi
    fi
  fi

  local script_dir
  script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

  local helper_path=""
  local test_script=""
  local verify_script=""
  if declare -F rlocation >/dev/null 2>&1; then
    helper_path="$(rlocation org_tensorflow_federated/tools/python_package/get_hermetic_python.sh || true)"
    test_script="$(rlocation org_tensorflow_federated/tools/python_package/test_computation.py || true)"
    verify_script="$(rlocation org_tensorflow_federated/tools/python_package/verify_python_package.py || true)"
  fi
  if [[ -z "${helper_path}" || ! -f "${helper_path}" ]]; then
    helper_path="${script_dir}/get_hermetic_python.sh"
  fi
  if [[ -z "${test_script}" || ! -f "${test_script}" ]]; then
    test_script="${script_dir}/test_computation.py"
  fi
  if [[ -z "${verify_script}" || ! -f "${verify_script}" ]]; then
    verify_script="${script_dir}/verify_python_package.py"
  fi

  if [[ -z "${helper_path}" || ! -f "${helper_path}" ]]; then
    echo "error: get_hermetic_python.sh not found" 1>&2
    exit 1
  fi
  if [[ -z "${test_script}" || ! -f "${test_script}" ]]; then
    echo "error: test_computation.py not found" 1>&2
    exit 1
  fi
  if [[ -z "${verify_script}" || ! -f "${verify_script}" ]]; then
    echo "error: verify_python_package.py not found" 1>&2
    exit 1
  fi
  # shellcheck source=/dev/null
  source "${helper_path}"

  local python_cmd
  python_cmd=$(setup_hermetic_python "${runfiles_dir}")

  local package=""
  local max_glibc=""

  while [[ "$#" -gt 0 ]]; do
    local option="$1"
    case "${option}" in
      --package=*)
        package="${option#*=}"
        shift
        ;;
      --max_glibc=*)
        max_glibc="${option#*=}"
        shift
        ;;
      *)
        echo "error: unrecognized option '${option}'" 1>&2
        usage
        exit 1
        ;;
    esac
  done

  if [[ -z "${package}" ]]; then
    echo "error: expected a 'package'" 1>&2
    usage
    exit 1
  elif [[ ! -f "${package}" ]]; then
    echo "error: expected the package '${package}' to exist" 1>&2
    usage
    exit 1
  fi

  # Check Python package sizes.
  local actual_size
  actual_size=$(wc -c < "${package}" | tr -d ' ')
  local maximum_size=20000000  # 20 MB
  if [[ "${actual_size}" -ge "${maximum_size}" ]]; then
    echo "error: expected '${package}' to be less than '${maximum_size}' bytes, it was '${actual_size}' bytes" 1>&2
    exit 1
  fi

  # Verify wheel tags, metadata, and contents when testing a .whl file.
  if [[ "${package}" == *.whl ]]; then
    "${python_cmd}" "${verify_script}" wheel "${package}"
  fi

  # Create a temp directory.
  local temp_dir
  temp_dir="$(mktemp -d)"
  trap "rm -rf \"${temp_dir}\"" EXIT

  # Create a Python environment.
  "${python_cmd}" -m venv "${temp_dir}/venv"
  # shellcheck source=/dev/null
  source "${temp_dir}/venv/bin/activate"

  python --version
  pip install --upgrade "pip"
  pip --version

  # Test the Python package.
  pip install --upgrade "${package}"
  pip freeze

  if [[ "$(uname -s)" == "Linux" ]]; then
    local tff_pkg_dir
    tff_pkg_dir="$(python -I -c "import os, tensorflow_federated as tff; print(os.path.dirname(tff.__file__))")"
    if [[ -n "${max_glibc}" ]]; then
      python -I "${verify_script}" elf "${tff_pkg_dir}" "--max_glibc=${max_glibc}"
    else
      python -I "${verify_script}" elf "${tff_pkg_dir}"
    fi
  fi

  python -I -c "import tensorflow_federated as tff; print(tff.__version__)"
  python -I "${test_script}"
  python -I "${verify_script}" bindings
}

main "$@"
