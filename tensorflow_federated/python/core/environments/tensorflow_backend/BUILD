load("@rules_python//python:defs.bzl", "py_library", "py_test")
load("//third_party/bazel_rules/rules_python/python:py_library.bzl", "py_library")
load("//tools:build_defs.bzl", "py_cpu_gpu_test")

package(
    default_applicable_licenses = ["//:package_license"],
    default_visibility = [
        ":tensorflow_backend_packages",
        "//tensorflow_federated/python/core/environments:environments_users",
        "//tensorflow_federated/python/core/environments/tensorflow:tensorflow_packages",
        "//tensorflow_federated/python/core/environments/tensorflow_frontend:tensorflow_frontend_packages",
    ],
)

package_group(
    name = "tensorflow_backend_packages",
    packages = ["//tensorflow_federated/python/core/environments/tensorflow_backend/..."],
)

licenses(["notice"])

py_library(
    name = "tensorflow_backend",
    srcs = ["__init__.py"],
    type_checking = True,
    visibility = ["//tools/python_package:python_package_tool"],
)

py_library(
    name = "compiled_computation_transformations",
    srcs = ["compiled_computation_transformations.py"],
    type_checking = True,
    deps = [
        ":graph_optimizations",
        ":graph_spec",
        ":serialization_utils",
        ":tensorflow_computation_transformations",
        ":tensorflow_utils",
        "//tensorflow_federated/python/common_libs:py_typecheck",
        "@federated_language//federated_language",
        "@federated_language//federated_language/proto:computation_py_pb2",
    ],
)

py_test(
    name = "compiled_computation_transformations_test",
    size = "small",
    srcs = ["compiled_computation_transformations_test.py"],
    deps = [
        ":compiled_computation_transformations",
        ":tensorflow_computation_factory",
        ":tensorflow_computation_test_utils",
        ":tensorflow_computation_transformations",
        "@federated_language//federated_language",
        "@pypi//absl_py",
        "@pypi//numpy",
        "@pypi//tensorflow",
    ],
)

py_library(
    name = "graph_optimizations",
    srcs = ["graph_optimizations.py"],
    type_checking = True,
    deps = [
        ":graph_spec",
        "@pypi//absl_py",
    ],
)

py_test(
    name = "graph_optimizations_test",
    srcs = ["graph_optimizations_test.py"],
    deps = [
        ":graph_optimizations",
        ":graph_spec",
        "@pypi//tensorflow",
    ],
)

py_library(
    name = "graph_spec",
    srcs = ["graph_spec.py"],
    type_checking = True,
    deps = [
        "@pypi//attrs",
        "@pypi//tensorflow",
    ],
)

py_test(
    name = "graph_spec_test",
    srcs = ["graph_spec_test.py"],
    deps = [
        ":graph_spec",
        "@pypi//tensorflow",
    ],
)

py_library(
    name = "graph_utils",
    srcs = ["graph_utils.py"],
    type_checking = True,
    deps = ["@pypi//tensorflow"],
)

py_test(
    name = "graph_utils_test",
    srcs = ["graph_utils_test.py"],
    deps = [
        ":graph_utils",
        "@pypi//absl_py",
        "@pypi//tensorflow",
    ],
)

py_library(
    name = "serialization_utils",
    srcs = ["serialization_utils.py"],
    type_checking = True,
    deps = [
        "//tensorflow_federated/python/common_libs:py_typecheck",
        "@pypi//protobuf",
        "@pypi//tensorflow",
    ],
)

py_test(
    name = "serialization_utils_test",
    size = "small",
    srcs = ["serialization_utils_test.py"],
    deps = [
        ":serialization_utils",
        "@pypi//absl_py",
        "@pypi//protobuf",
        "@pypi//tensorflow",
    ],
)

py_library(
    name = "tensorflow_building_block_factory",
    srcs = ["tensorflow_building_block_factory.py"],
    type_checking = True,
    deps = [
        ":tensorflow_computation_factory",
        ":type_conversions",
        "//tensorflow_federated/python/common_libs:py_typecheck",
        "@federated_language//federated_language",
    ],
)

py_test(
    name = "tensorflow_building_block_factory_test",
    srcs = ["tensorflow_building_block_factory_test.py"],
    deps = [
        ":tensorflow_building_block_factory",
        ":tensorflow_computation_test_utils",
        "@federated_language//federated_language",
        "@pypi//absl_py",
        "@pypi//numpy",
    ],
)

py_library(
    name = "tensorflow_computation_factory",
    srcs = ["tensorflow_computation_factory.py"],
    type_checking = True,
    deps = [
        ":serialization_utils",
        ":tensorflow_utils",
        ":type_conversions",
        "//tensorflow_federated/python/common_libs:py_typecheck",
        "//tensorflow_federated/python/common_libs:structure",
        "//tensorflow_federated/python/core/environments/tensorflow_frontend:tensorflow_types",
        "@federated_language//federated_language",
        "@federated_language//federated_language/proto:computation_py_pb2",
        "@pypi//dm_tree",
        "@pypi//numpy",
        "@pypi//tensorflow",
    ],
)

py_cpu_gpu_test(
    name = "tensorflow_computation_factory_test",
    srcs = ["tensorflow_computation_factory_test.py"],
    deps = [
        ":tensorflow_computation_factory",
        ":tensorflow_computation_test_utils",
        "//tensorflow_federated/python/common_libs:structure",
        "@federated_language//federated_language",
        "@federated_language//federated_language/proto:computation_py_pb2",
        "@pypi//absl_py",
        "@pypi//numpy",
        "@pypi//tensorflow",
    ],
)

py_library(
    name = "tensorflow_computation_test_utils",
    srcs = ["tensorflow_computation_test_utils.py"],
    type_checking = True,
    deps = [
        ":tensorflow_utils",
        "//tensorflow_federated/python/common_libs:structure",
        "@federated_language//federated_language",
        "@federated_language//federated_language/proto:computation_py_pb2",
        "@pypi//numpy",
        "@pypi//tensorflow",
    ],
)

py_library(
    name = "tensorflow_computation_transformations",
    srcs = ["tensorflow_computation_transformations.py"],
    type_checking = True,
    deps = [
        ":serialization_utils",
        "//tensorflow_federated/python/common_libs:py_typecheck",
        "@federated_language//federated_language/proto:computation_py_pb2",
        "@pypi//tensorflow",
    ],
)

py_test(
    name = "tensorflow_computation_transformations_test",
    size = "small",
    srcs = ["tensorflow_computation_transformations_test.py"],
    deps = [
        ":serialization_utils",
        ":tensorflow_computation_factory",
        ":tensorflow_computation_transformations",
        ":tensorflow_utils",
        "@federated_language//federated_language",
        "@federated_language//federated_language/proto:computation_py_pb2",
        "@pypi//absl_py",
        "@pypi//numpy",
        "@pypi//tensorflow",
    ],
)

py_library(
    name = "tensorflow_executor_bindings",
    srcs = ["tensorflow_executor_bindings.py"],
    data = ["//tensorflow_federated/cc/core/impl/executors:tensorflow_bindings"],
    type_checking = True,
    deps = ["@pypi//tensorflow"],
)

py_test(
    name = "tensorflow_executor_bindings_test",
    srcs = ["tensorflow_executor_bindings_test.py"],
    deps = [
        ":tensorflow_computation_factory",
        ":tensorflow_executor_bindings",
        "//tensorflow_federated/proto/v0:executor_py_pb2",
        "//tensorflow_federated/python/core/environments/tensorflow_frontend:tensorflow_types",
        "//tensorflow_federated/python/core/impl/executors:executor_bindings",
        "//tensorflow_federated/python/core/impl/executors:value_serialization",
        "@federated_language//federated_language",
        "@pypi//absl_py",
        "@pypi//numpy",
        "@pypi//tensorflow",
    ],
)

py_library(
    name = "tensorflow_test_utils",
    srcs = ["tensorflow_test_utils.py"],
    type_checking = True,
    deps = ["@pypi//tensorflow"],
)

py_library(
    name = "tensorflow_tree_transformations",
    srcs = ["tensorflow_tree_transformations.py"],
    type_checking = True,
    deps = [
        ":tensorflow_building_block_factory",
        ":tensorflow_computation_factory",
        ":type_conversions",
        "//tensorflow_federated/python/common_libs:py_typecheck",
        "@federated_language//federated_language",
        "@pypi//numpy",
        "@pypi//tensorflow",
    ],
)

py_test(
    name = "tensorflow_tree_transformations_test",
    srcs = ["tensorflow_tree_transformations_test.py"],
    deps = [
        ":tensorflow_tree_transformations",
        "@federated_language//federated_language",
        "@pypi//absl_py",
        "@pypi//numpy",
    ],
)

py_library(
    name = "tensorflow_utils",
    srcs = ["tensorflow_utils.py"],
    type_checking = True,
    deps = [
        ":graph_utils",
        ":serialization_utils",
        ":type_conversions",
        "//tensorflow_federated/python/common_libs:py_typecheck",
        "//tensorflow_federated/python/common_libs:structure",
        "//tensorflow_federated/python/core/environments/tensorflow_frontend:tensorflow_types",
        "@federated_language//federated_language",
        "@federated_language//federated_language/proto:computation_py_pb2",
        "@pypi//attrs",
        "@pypi//numpy",
        "@pypi//tensorflow",
    ],
)

py_test(
    name = "tensorflow_utils_test",
    size = "small",
    srcs = ["tensorflow_utils_test.py"],
    deps = [
        ":serialization_utils",
        ":tensorflow_test_utils",
        ":tensorflow_utils",
        "//tensorflow_federated/python/common_libs:structure",
        "//tensorflow_federated/python/core/environments/tensorflow_frontend:tensorflow_types",
        "@federated_language//federated_language",
        "@federated_language//federated_language/proto:computation_py_pb2",
        "@pypi//absl_py",
        "@pypi//attrs",
        "@pypi//numpy",
        "@pypi//tensorflow",
    ],
)

py_library(
    name = "type_conversions",
    srcs = ["type_conversions.py"],
    type_checking = True,
    deps = [
        "//tensorflow_federated/python/common_libs:deprecation",
        "//tensorflow_federated/python/common_libs:py_typecheck",
        "//tensorflow_federated/python/common_libs:structure",
        "//tensorflow_federated/python/core/environments/tensorflow_frontend:tensorflow_types",
        "@federated_language//federated_language",
        "@pypi//attrs",
        "@pypi//dm_tree",
        "@pypi//tensorflow",
    ],
)

py_test(
    name = "type_conversions_test",
    size = "small",
    srcs = ["type_conversions_test.py"],
    deps = [
        ":type_conversions",
        "@federated_language//federated_language",
        "@pypi//absl_py",
        "@pypi//numpy",
        "@pypi//tensorflow",
    ],
)
