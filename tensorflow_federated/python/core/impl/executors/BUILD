load("@rules_python//python:defs.bzl", "py_library", "py_test")
load("//third_party/bazel_rules/rules_python/python:py_library.bzl", "py_library")

package(
    default_applicable_licenses = ["//:package_license"],
    default_visibility = [
        ":executors_packages",
        "//tensorflow_federated/python/core/impl:impl_users",
        "//tensorflow_federated/python/core/impl/execution_contexts:execution_contexts_packages",
        "//tensorflow_federated/python/core/impl/executor_stacks:executor_stacks_packages",
    ],
)

package_group(
    name = "executors_packages",
    packages = ["//tensorflow_federated/python/core/impl/executors/..."],
)

licenses(["notice"])

py_library(
    name = "executors",
    srcs = ["__init__.py"],
    type_checking = True,
    visibility = ["//tools/python_package:python_package_tool"],
)

py_library(
    name = "cardinality",
    srcs = ["cardinality.py"],
    type_checking = True,
    deps = [
        "//tensorflow_federated/proto/v0:executor_py_pb2",
        "@federated_language//federated_language",
        "@federated_language//federated_language/proto:computation_py_pb2",
    ],
)

py_test(
    name = "cardinality_test",
    srcs = ["cardinality_test.py"],
    deps = [
        ":cardinality",
        "//tensorflow_federated/proto/v0:executor_py_pb2",
        "@federated_language//federated_language",
        "@federated_language//federated_language/proto:computation_py_pb2",
        "@pypi//absl_py",
        "@pypi//dm_tree",  # buildcleaner: keep
        "@pypi//ml_dtypes",  # buildcleaner: keep
    ],
)

py_library(
    name = "cpp_to_python_executor",
    srcs = ["cpp_to_python_executor.py"],
    type_checking = True,
    deps = [
        ":executor_bindings",
        ":executors_errors",
        ":value_serialization",
        "//tensorflow_federated/python/common_libs:py_typecheck",
        "@federated_language//federated_language",
    ],
)

py_test(
    name = "cpp_to_python_executor_test",
    srcs = ["cpp_to_python_executor_test.py"],
    deps = [
        ":cpp_to_python_executor",
        ":executor_bindings",
        ":value_serialization",
        "@federated_language//federated_language",
        "@pypi//absl_py",
        "@pypi//numpy",
    ],
)

py_library(
    name = "data_conversions",
    srcs = ["data_conversions.py"],
    type_checking = True,
    deps = ["@federated_language//federated_language"],
)

py_test(
    name = "data_conversions_test",
    srcs = ["data_conversions_test.py"],
    deps = [
        ":data_conversions",
        "@federated_language//federated_language",
        "@pypi//absl_py",
        "@pypi//dm_tree",  # buildcleaner: keep
        "@pypi//ml_dtypes",  # buildcleaner: keep
    ],
)

py_library(
    name = "executor_bindings",
    srcs = ["executor_bindings.py"],
    data = ["//tensorflow_federated/cc/core/impl/executors:executor_bindings"],
    type_checking = True,
    visibility = [
        ":executors_packages",
        "//tensorflow_federated/python/core/impl:impl_users",
        "//tensorflow_federated/python/core/impl/execution_contexts:execution_contexts_packages",
        "//tensorflow_federated/python/core/impl/executor_stacks:executor_stacks_packages",
        "//tensorflow_federated/python/tests:tests_packages",
    ],
    deps = [
        ":data_conversions",
        "@federated_language//federated_language",
    ],
)

py_test(
    name = "executor_bindings_test",
    timeout = "moderate",
    srcs = ["executor_bindings_test.py"],
    deps = [
        ":executor_bindings",
        ":executor_test_utils_bindings",
        "@federated_language//federated_language",
        "@pypi//absl_py",
        "@pypi//attrs",
        "@pypi//dm_tree",
        "@pypi//ml_dtypes",
        "@pypi//portpicker",
        "@pypi//typing_extensions",
    ],
)

py_library(
    name = "executor_test_utils_bindings",
    srcs = ["executor_test_utils_bindings.py"],
    data = ["//tensorflow_federated/cc/core/impl/executors:executor_test_utils_bindings"],
    type_checking = True,
)

py_library(
    name = "executor_utils",
    srcs = ["executor_utils.py"],
    type_checking = True,
    deps = ["@federated_language//federated_language"],
)

py_test(
    name = "executor_utils_test",
    srcs = ["executor_utils_test.py"],
    deps = [
        ":executor_utils",
        "@federated_language//federated_language",
        "@pypi//absl_py",
        "@pypi//dm_tree",  # buildcleaner: keep
        "@pypi//ml_dtypes",  # buildcleaner: keep
        "@pypi//numpy",
    ],
)

py_library(
    name = "executors_errors",
    srcs = ["executors_errors.py"],
    type_checking = True,
    deps = [
        "@federated_language//federated_language",
        "@pypi//grpcio",
    ],
)

py_library(
    name = "remote_executor",
    srcs = ["remote_executor.py"],
    type_checking = True,
    deps = [
        ":cardinality",
        ":remote_executor_stub",
        ":value_serialization",
        "//tensorflow_federated/proto/v0:executor_py_pb2",
        "//tensorflow_federated/python/common_libs:py_typecheck",
        "//tensorflow_federated/python/common_libs:structure",
        "@federated_language//federated_language",
        "@pypi//absl_py",
        "@pypi//grpcio",
    ],
)

py_test(
    name = "remote_executor_test",
    size = "small",
    srcs = ["remote_executor_test.py"],
    deps = [
        ":remote_executor",
        ":remote_executor_stub",
        "//tensorflow_federated/proto/v0:executor_py_pb2",
        "//tensorflow_federated/python/common_libs:structure",
        "@federated_language//federated_language",
        "@pypi//absl_py",
        "@pypi//dm_tree",  # buildcleaner: keep
        "@pypi//grpcio",
        "@pypi//ml_dtypes",  # buildcleaner: keep
        "@pypi//numpy",
    ],
)

py_library(
    name = "remote_executor_stub",
    srcs = ["remote_executor_stub.py"],
    type_checking = True,
    deps = ["//tensorflow_federated/proto/v0:executor_py_pb2"],
)

py_library(
    name = "remote_executor_grpc_stub",
    srcs = ["remote_executor_grpc_stub.py"],
    type_checking = True,
    deps = [
        ":executors_errors",
        ":remote_executor_stub",
        "//tensorflow_federated/proto/v0:executor_py_pb2",
        "//tensorflow_federated/proto/v0:executor_py_pb2_grpc",
        "@federated_language//federated_language",
        "@pypi//absl_py",
        "@pypi//grpcio",
    ],
)

py_test(
    name = "remote_executor_grpc_stub_test",
    srcs = ["remote_executor_grpc_stub_test.py"],
    deps = [
        ":remote_executor_grpc_stub",
        ":value_serialization",
        "//tensorflow_federated/proto/v0:executor_py_pb2",
        "//tensorflow_federated/proto/v0:executor_py_pb2_grpc",
        "@federated_language//federated_language",
        "@pypi//absl_py",
        "@pypi//dm_tree",  # buildcleaner: keep
        "@pypi//grpcio",
        "@pypi//ml_dtypes",  # buildcleaner: keep
        "@pypi//portpicker",
    ],
)

py_library(
    name = "value_serialization",
    srcs = ["value_serialization.py"],
    type_checking = True,
    deps = [
        ":executor_utils",
        "//tensorflow_federated/proto/v0:executor_py_pb2",
        "//tensorflow_federated/python/common_libs:structure",
        "@federated_language//federated_language",
        "@federated_language//federated_language/proto:array_py_pb2",
        "@federated_language//federated_language/proto:computation_py_pb2",
        "@pypi//dm_tree",  # buildcleaner: keep
        "@pypi//ml_dtypes",  # buildcleaner: keep
        "@pypi//numpy",
    ],
)

py_test(
    name = "value_serialization_test",
    size = "small",
    srcs = ["value_serialization_test.py"],
    deps = [
        ":value_serialization",
        "//tensorflow_federated/proto/v0:executor_py_pb2",
        "//tensorflow_federated/python/common_libs:structure",
        "@federated_language//federated_language",
        "@federated_language//federated_language/proto:array_py_pb2",
        "@federated_language//federated_language/proto:computation_py_pb2",
        "@federated_language//federated_language/proto:data_type_py_pb2",
        "@pypi//absl_py",
        "@pypi//dm_tree",  # buildcleaner: keep
        "@pypi//ml_dtypes",  # buildcleaner: keep
        "@pypi//numpy",
    ],
)
