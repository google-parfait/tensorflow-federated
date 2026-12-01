load("@com_google_protobuf//bazel/toolchains:proto_lang_toolchain.bzl", "proto_lang_toolchain")
load("@rules_license//rules:license.bzl", "license")

package(
    default_applicable_licenses = [":package_license"],
    default_visibility = ["//visibility:public"],
)

license(
    name = "package_license",
    package_name = "tensorflow_federated",
    license_kinds = ["@rules_license//licenses/spdx:Apache-2.0"],
)

licenses(["notice"])

exports_files([
    "LICENSE",
    "README.md",
    "requirements.txt",
])

filegroup(
    name = "pyproject_toml",
    srcs = ["pyproject.toml"],
    visibility = ["//tools/python_package:python_package_tool"],
)

filegroup(
    name = "setup_py",
    srcs = ["setup.py"],
    visibility = ["//tools/python_package:python_package_tool"],
)

# Use the PyPI protobuf package as the runtime of `py_proto_library` so Python
# targets use compiled upb instead of pure-Python protobuf from @protobuf.
proto_lang_toolchain(
    name = "python_proto",
    command_line = "--python_out=%s",
    progress_message = "Generating Python proto_library %{label}",
    runtime = "@pypi//protobuf",
    toolchain_type = "@com_google_protobuf//bazel/private:python_toolchain_type",
)
