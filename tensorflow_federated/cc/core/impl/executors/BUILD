load("@pybind11_bazel//:build_defs.bzl", "pybind_extension")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("@rules_python//python:defs.bzl", "py_binary")
load("//third_party/bazel_rules/rules_python/python:py_binary.bzl", "py_binary")
load("//tools:build_defs.bzl", "tff_cc_cpu_gpu_test")

package(
    default_applicable_licenses = ["//:package_license"],
    default_visibility = [
        ":executors_packages",
        "//tensorflow_federated/cc/core/impl:impl_users",
        "//tensorflow_federated/cc/core/impl/executor_stacks:executor_stacks_packages",
    ],
)

package_group(
    name = "executors_packages",
    packages = [
        "//tensorflow_federated/cc/core/impl/executors/...",
        "//tensorflow_federated/python/core/impl/executors/...",
    ],
)

licenses(["notice"])

exports_files([
    "pybind_exported_symbols.lds",
    "pybind_version_script.lds",
])

cc_library(
    name = "array_shape_test_utils",
    hdrs = ["array_shape_test_utils.h"],
    visibility = ["//visibility:public"],
    deps = ["@federated_language//federated_language/proto:array_cc_proto"],
)

cc_library(
    name = "array_shape_utils",
    hdrs = ["array_shape_utils.h"],
    deps = ["@federated_language//federated_language/proto:array_cc_proto"],
)

cc_library(
    name = "array_test_utils",
    hdrs = ["array_test_utils.h"],
    visibility = ["//visibility:public"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@federated_language//federated_language/proto:array_cc_proto",
        "@federated_language//federated_language/proto:data_type_cc_proto",
        "@pypi//tensorflow:tf_header_lib",
    ],
)

cc_library(
    name = "cardinalities",
    srcs = ["cardinalities.cc"],
    hdrs = ["cardinalities.h"],
    visibility = ["//visibility:public"],
    deps = [
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "composing_executor",
    srcs = ["composing_executor.cc"],
    hdrs = ["composing_executor.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":cardinalities",
        ":computations",
        ":executor",
        ":federated_intrinsics",
        ":status_macros",
        ":threading",
        ":value_validation",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@com_google_protobuf//:protobuf_lite",
        "@federated_language//federated_language/proto:computation_cc_proto",
    ],
)

cc_test(
    name = "composing_executor_test",
    srcs = ["composing_executor_test.cc"],
    deps = [
        ":cardinalities",
        ":composing_executor",
        ":computations",
        ":executor",
        ":executor_test_base",
        ":mock_executor",
        ":tensorflow_test_utils",
        ":type_utils",
        ":value_test_utils",
        "//tensorflow_federated/cc/testing:oss_test_main",
        "//tensorflow_federated/cc/testing:status_matchers",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/types:span",
        "@federated_language//federated_language/proto:computation_cc_proto",
        "@federated_language//federated_language/proto:data_type_cc_proto",
    ],
)

cc_library(
    name = "computations",
    hdrs = ["computations.h"],
    deps = ["@federated_language//federated_language/proto:computation_cc_proto"],
)

cc_library(
    name = "data_backend",
    hdrs = ["data_backend.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":status_macros",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@federated_language//federated_language/proto:computation_cc_proto",
    ],
)

cc_library(
    name = "data_executor",
    srcs = ["data_executor.cc"],
    hdrs = ["data_executor.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":data_backend",
        ":executor",
        ":status_macros",
        ":threading",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
    ],
)

cc_test(
    name = "data_executor_test",
    srcs = ["data_executor_test.cc"],
    deps = [
        ":data_executor",
        ":executor",
        ":executor_test_base",
        ":mock_data_backend",
        ":mock_executor",
        ":tensorflow_test_utils",
        ":value_test_utils",
        "//tensorflow_federated/cc/testing:oss_test_main",
        "//tensorflow_federated/cc/testing:protobuf_matchers",
        "//tensorflow_federated/cc/testing:status_matchers",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@federated_language//federated_language/proto:computation_cc_proto",
        "@federated_language//federated_language/proto:data_type_cc_proto",
    ],
)

cc_library(
    name = "dataset_from_tensor_structures",
    srcs = ["dataset_from_tensor_structures.cc"],
    hdrs = ["dataset_from_tensor_structures.h"],
    deps = [
        ":session_provider",
        ":status_macros",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@pypi//tensorflow:libtensorflow_cc",
        "@pypi//tensorflow:libtensorflow_framework",
        "@pypi//tensorflow:tf_header_lib",
    ],
)

cc_test(
    name = "dataset_from_tensor_structures_test",
    srcs = ["dataset_from_tensor_structures_test.cc"],
    args = [
        "--reduce_graph_path",
        "$(rootpath structural_reduce_test.pbtxt)",
    ],
    data = ["structural_reduce_test.pbtxt"],
    deps = [
        ":dataset_from_tensor_structures",
        ":session_provider",
        ":tensorflow_test_utils",
        "//tensorflow_federated/cc/testing:oss_test_main",
        "//tensorflow_federated/cc/testing:status_matchers",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_protobuf//:protobuf",
        "@pypi//tensorflow:tf_header_lib",
    ],
)

cc_library(
    name = "dataset_utils",
    srcs = ["dataset_utils.cc"],
    hdrs = ["dataset_utils.h"],
    deps = [
        ":dataset_from_tensor_structures",
        ":session_provider",
        ":status_macros",
        ":tensorflow_utils",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@federated_language//federated_language/proto:computation_cc_proto",
        "@federated_language//federated_language/proto:data_type_cc_proto",
        "@pypi//tensorflow:libtensorflow_cc",
        "@pypi//tensorflow:libtensorflow_framework",
        "@pypi//tensorflow:tf_header_lib",
    ],
)

cc_test(
    name = "dataset_utils_test",
    srcs = ["dataset_utils_test.cc"],
    deps = [
        ":dataset_utils",
        ":value_test_utils",
        "//tensorflow_federated/cc/testing:oss_test_main",
        "//tensorflow_federated/cc/testing:status_matchers",
        "@pypi//tensorflow:tf_header_lib",
    ],
)

cc_library(
    name = "executor",
    srcs = ["executor.cc"],
    hdrs = ["executor.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":status_macros",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@com_google_absl//absl/utility",
        "@federated_language//federated_language/proto:computation_cc_proto",
    ],
)

pybind_extension(
    name = "executor_bindings",
    srcs = ["executor_bindings.cc"],
    additional_linker_inputs = select({
        "@platforms//os:osx": [":pybind_exported_symbols.lds"],
        "@platforms//os:linux": [":pybind_version_script.lds"],
        "//conditions:default": [],
    }),
    linkopts = select({
        "@platforms//os:osx": [
            "-Wl,-exported_symbols_list,$(location :pybind_exported_symbols.lds)",
        ],
        "@platforms//os:linux": [
            "-Wl,--exclude-libs,ALL",
            "-Wl,--version-script,$(location :pybind_version_script.lds)",
        ],
        "//conditions:default": [],
    }),
    visibility = ["//visibility:public"],
    deps = [
        ":cardinalities",
        ":composing_executor",
        ":executor",
        ":federating_executor",
        ":reference_resolving_executor",
        ":remote_executor",
        ":remote_executor_stack",
        ":sequence_executor",
        ":status_casters",
        ":streaming_remote_executor",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_github_grpc_grpc//:grpc++",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@federated_language//federated_language/proto:computation_cc_proto",
        "@pybind11_abseil//pybind11_abseil:absl_casters",
        "@pybind11_protobuf//pybind11_protobuf:native_proto_caster",
    ],
)

cc_library(
    name = "executor_service",
    srcs = ["executor_service.cc"],
    hdrs = ["executor_service.h"],
    deps = [
        ":cardinalities",
        ":executor",
        ":status_conversion",
        "//tensorflow_federated/proto/v0:executor_cc_grpc_proto",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_github_grpc_grpc//:grpc++",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/random",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@federated_language//federated_language/proto:computation_cc_proto",
    ],
)

cc_test(
    name = "executor_service_test",
    srcs = ["executor_service_test.cc"],
    deps = [
        ":cardinalities",
        ":executor",
        ":executor_service",
        ":mock_executor",
        ":status_conversion",
        ":tensorflow_test_utils",
        ":value_test_utils",
        "//tensorflow_federated/cc/testing:oss_test_main",
        "//tensorflow_federated/cc/testing:protobuf_matchers",
        "//tensorflow_federated/cc/testing:status_matchers",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_github_grpc_grpc//:grpc++",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@federated_language//federated_language/proto:computation_cc_proto",
    ],
)

cc_library(
    name = "executor_test_base",
    srcs = [],
    hdrs = ["executor_test_base.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":executor",
        "//tensorflow_federated/cc/testing:protobuf_matchers",
        "//tensorflow_federated/cc/testing:status_matchers",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_google_googletest//:gtest",
    ],
)

pybind_extension(
    name = "executor_test_utils_bindings",
    srcs = ["executor_test_utils_bindings.cc"],
    additional_linker_inputs = select({
        "@platforms//os:osx": [":pybind_exported_symbols.lds"],
        "@platforms//os:linux": [":pybind_version_script.lds"],
        "//conditions:default": [],
    }),
    linkopts = select({
        "@platforms//os:osx": [
            "-Wl,-exported_symbols_list,$(location :pybind_exported_symbols.lds)",
        ],
        "@platforms//os:linux": [
            "-Wl,--exclude-libs,ALL",
            "-Wl,--version-script,$(location :pybind_version_script.lds)",
        ],
        "//conditions:default": [],
    }),
    visibility = ["//visibility:public"],
    deps = [":mock_executor"],
)

cc_library(
    name = "federated_intrinsics",
    srcs = ["federated_intrinsics.cc"],
    hdrs = ["federated_intrinsics.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "federating_executor",
    srcs = ["federating_executor.cc"],
    hdrs = ["federating_executor.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":cardinalities",
        ":executor",
        ":federated_intrinsics",
        ":status_macros",
        ":threading",
        ":value_validation",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:cord",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@federated_language//federated_language/proto:array_cc_proto",
        "@federated_language//federated_language/proto:computation_cc_proto",
        "@federated_language//federated_language/proto:data_type_cc_proto",
    ],
)

cc_test(
    name = "federating_executor_test",
    srcs = ["federating_executor_test.cc"],
    deps = [
        ":array_shape_test_utils",
        ":array_test_utils",
        ":executor",
        ":executor_test_base",
        ":federating_executor",
        ":mock_executor",
        ":status_macros",
        ":value_test_utils",
        "//tensorflow_federated/cc/testing:oss_test_main",
        "//tensorflow_federated/cc/testing:status_matchers",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@pypi//tensorflow:tf_header_lib",
    ],
)

genrule(
    name = "reduce_lambda_test_graph",
    srcs = [],
    outs = ["reduce_lambda_test.pbtxt"],
    cmd = "$(execpath :make_reduce_lambda_test_graph) --output \"$@\"",
    tools = [":make_reduce_lambda_test_graph"],
)

# Python target which generates an example GraphDef for testing `reduce`
# in `tensorflow_executor_test`.
py_binary(
    name = "make_reduce_lambda_test_graph",
    srcs = ["make_reduce_lambda_test_graph.py"],
    type_checking = True,
    deps = [
        "@pypi//absl_py",
        "@pypi//tensorflow",
    ],
)

genrule(
    name = "structural_reduce_test_graph",
    srcs = [],
    outs = ["structural_reduce_test.pbtxt"],
    cmd = "$(execpath :make_structural_reduce_test_graph) --output \"$@\"",
    tools = [":make_structural_reduce_test_graph"],
)

# Python target which generates an example GraphDef for testing structural
# `reduce` in `dataset_from_tensor_structures_test`.
py_binary(
    name = "make_structural_reduce_test_graph",
    srcs = ["make_structural_reduce_test_graph.py"],
    type_checking = True,
    deps = [
        "@pypi//absl_py",
        "@pypi//tensorflow",
    ],
)

cc_library(
    name = "mock_data_backend",
    hdrs = ["mock_data_backend.h"],
    deps = [
        ":data_backend",
        "//tensorflow_federated/cc/testing:protobuf_matchers",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_googletest//:gtest",
        "@federated_language//federated_language/proto:computation_cc_proto",
    ],
)

cc_library(
    name = "mock_executor",
    srcs = ["mock_executor.cc"],
    hdrs = ["mock_executor.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":executor",
        "//tensorflow_federated/cc/testing:protobuf_matchers",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
    ],
)

cc_library(
    name = "mock_grpc",
    hdrs = ["mock_grpc.h"],
    deps = [
        "//tensorflow_federated/proto/v0:executor_cc_grpc_proto",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_github_grpc_grpc//:grpc++",
        "@com_github_grpc_grpc//:grpc_security_base",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest",
    ],
)

cc_library(
    name = "reference_resolving_executor",
    srcs = ["reference_resolving_executor.cc"],
    hdrs = ["reference_resolving_executor.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":executor",
        ":status_macros",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@federated_language//federated_language/proto:computation_cc_proto",
    ],
)

cc_test(
    name = "reference_resolving_executor_test",
    timeout = "short",
    srcs = ["reference_resolving_executor_test.cc"],
    deps = [
        ":array_shape_test_utils",
        ":array_test_utils",
        ":executor",
        ":executor_test_base",
        ":mock_executor",
        ":reference_resolving_executor",
        ":value_test_utils",
        "//tensorflow_federated/cc/testing:oss_test_main",
        "//tensorflow_federated/cc/testing:protobuf_matchers",
        "//tensorflow_federated/cc/testing:status_matchers",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@federated_language//federated_language/proto:computation_cc_proto",
        "@federated_language//federated_language/proto:data_type_cc_proto",
        "@pypi//tensorflow:tf_header_lib",
    ],
)

cc_library(
    name = "disposal_queue",
    srcs = ["disposal_queue.cc"],
    hdrs = ["disposal_queue.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":status_conversion",
        ":threading",
        "//tensorflow_federated/proto/v0:executor_cc_grpc_proto",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_github_grpc_grpc//:grpc++",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
    ],
)

cc_test(
    name = "disposal_queue_test",
    size = "small",
    srcs = ["disposal_queue_test.cc"],
    deps = [
        ":disposal_queue",
        ":mock_grpc",
        "//tensorflow_federated/cc/testing:oss_test_main",
        "//tensorflow_federated/proto/v0:executor_cc_grpc_proto",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_github_grpc_grpc//:grpc++",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
    ],
)

cc_library(
    name = "remote_executor",
    srcs = ["remote_executor.cc"],
    hdrs = ["remote_executor.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":cardinalities",
        ":disposal_queue",
        ":executor",
        ":status_conversion",
        ":status_macros",
        ":threading",
        "//tensorflow_federated/proto/v0:executor_cc_grpc_proto",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_github_grpc_grpc//:grpc++",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@federated_language//federated_language/proto:computation_cc_proto",
    ],
)

cc_test(
    name = "remote_executor_test",
    timeout = "short",
    srcs = ["remote_executor_test.cc"],
    deps = [
        ":cardinalities",
        ":executor",
        ":mock_grpc",
        ":remote_executor",
        ":tensorflow_test_utils",
        ":value_test_utils",
        "//tensorflow_federated/cc/testing:oss_test_main",
        "//tensorflow_federated/cc/testing:protobuf_matchers",
        "//tensorflow_federated/cc/testing:status_matchers",
        "//tensorflow_federated/proto/v0:executor_cc_grpc_proto",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_github_grpc_grpc//:grpc++",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@pypi//tensorflow:tf_header_lib",
    ],
)

cc_library(
    name = "remote_executor_stack",
    srcs = ["remote_executor_stack.cc"],
    hdrs = ["remote_executor_stack.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":cardinalities",
        ":composing_executor",
        ":executor",
        ":federating_executor",
        ":reference_resolving_executor",
        ":status_macros",
        ":threading",
        "@com_github_grpc_grpc//:grpc++",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

cc_library(
    name = "sequence_executor",
    srcs = ["sequence_executor.cc"],
    hdrs = ["sequence_executor.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":executor",
        ":sequence_intrinsics",
        ":status_macros",
        ":struct_traversal_order",
        ":threading",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@federated_language//federated_language/proto:array_cc_proto",
        "@federated_language//federated_language/proto:computation_cc_proto",
    ],
)

cc_test(
    name = "sequence_executor_test",
    timeout = "short",
    srcs = ["sequence_executor_test.cc"],
    flaky = True,
    tags = [
        "nokokoro",  # TODO: b/340292788 - Temporarily disable flaky test.
    ],
    deps = [
        ":array_shape_test_utils",
        ":array_test_utils",
        ":executor",
        ":executor_test_base",
        ":mock_executor",
        ":sequence_executor",
        ":sequence_intrinsics",
        ":value_test_utils",
        "//tensorflow_federated/cc/testing:oss_test_main",
        "//tensorflow_federated/cc/testing:status_matchers",
        "@com_google_absl//absl/status",
        "@federated_language//federated_language/proto:computation_cc_proto",
        "@pypi//tensorflow:tf_header_lib",
    ],
)

cc_library(
    name = "sequence_intrinsics",
    srcs = ["sequence_intrinsics.cc"],
    hdrs = ["sequence_intrinsics.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "session_provider",
    srcs = ["session_provider.cc"],
    hdrs = ["session_provider.h"],
    deps = [
        ":status_macros",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@pypi//tensorflow:libtensorflow_cc",
        "@pypi//tensorflow:libtensorflow_framework",
        "@pypi//tensorflow:tf_header_lib",
    ],
)

cc_test(
    name = "session_provider_test",
    srcs = ["session_provider_test.cc"],
    deps = [
        ":session_provider",
        "//tensorflow_federated/cc/testing:oss_test_main",
        "//tensorflow_federated/cc/testing:status_matchers",
        "@pypi//tensorflow:tf_header_lib",
    ],
)

cc_library(
    name = "status_casters",
    hdrs = ["status_casters.h"],
    features = ["-use_header_modules"],
    visibility = [
        ":executors_packages",
        "//tensorflow_federated/cc/core/impl/aggregation:aggregation_packages",
        "//tensorflow_federated/cc/core/impl/executor_stacks:executor_stacks_packages",
    ],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@pybind11",
        "@rules_python//python/cc:current_py_cc_headers",
    ],
)

cc_library(
    name = "status_conversion",
    srcs = ["status_conversion.cc"],
    hdrs = ["status_conversion.h"],
    deps = [
        "@com_github_grpc_grpc//:grpc++",
        "@com_google_absl//absl/status",
    ],
)

cc_library(
    name = "status_macros",
    hdrs = ["status_macros.h"],
    visibility = ["//visibility:public"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "streaming_remote_executor",
    srcs = ["streaming_remote_executor.cc"],
    hdrs = ["streaming_remote_executor.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":cardinalities",
        ":disposal_queue",
        ":executor",
        ":federated_intrinsics",
        ":status_conversion",
        ":status_macros",
        ":threading",
        ":type_utils",
        "//tensorflow_federated/proto/v0:executor_cc_grpc_proto",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_github_grpc_grpc//:grpc++",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@federated_language//federated_language/proto:computation_cc_proto",
    ],
)

cc_test(
    name = "streaming_remote_executor_test",
    timeout = "short",
    srcs = ["streaming_remote_executor_test.cc"],
    deps = [
        ":cardinalities",
        ":executor",
        ":federated_intrinsics",
        ":mock_grpc",
        ":streaming_remote_executor",
        ":tensorflow_test_utils",
        ":type_utils",
        ":value_test_utils",
        "//tensorflow_federated/cc/testing:oss_test_main",
        "//tensorflow_federated/cc/testing:protobuf_matchers",
        "//tensorflow_federated/cc/testing:status_matchers",
        "//tensorflow_federated/proto/v0:executor_cc_grpc_proto",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_github_grpc_grpc//:grpc++",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@com_google_protobuf//:protobuf",
        "@federated_language//federated_language/proto:computation_cc_proto",
        "@federated_language//federated_language/proto:data_type_cc_proto",
        "@pypi//tensorflow:tf_header_lib",
    ],
)

cc_library(
    name = "struct_traversal_order",
    hdrs = ["struct_traversal_order.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@federated_language//federated_language/proto:computation_cc_proto",
    ],
)

cc_test(
    name = "struct_traversal_order_test",
    srcs = ["struct_traversal_order_test.cc"],
    deps = [
        ":struct_traversal_order",
        "//tensorflow_federated/cc/testing:oss_test_main",
        "//tensorflow_federated/cc/testing:status_matchers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
    ],
)

pybind_extension(
    name = "tensorflow_bindings",
    srcs = ["tensorflow_bindings.cc"],
    additional_linker_inputs = select({
        "@platforms//os:osx": [":pybind_exported_symbols.lds"],
        "@platforms//os:linux": [":pybind_version_script.lds"],
        "//conditions:default": [],
    }),
    data = [
        ":executor_bindings",
    ],
    linkopts = select({
        "@platforms//os:osx": [
            "-Wl,-exported_symbols_list,$(location :pybind_exported_symbols.lds)",
            "-Wl,-rpath,@loader_path/../../../../../tensorflow",
        ],
        "@platforms//os:linux": [
            "-Wl,--exclude-libs,ALL",
            "-Wl,--version-script,$(location :pybind_version_script.lds)",
            "-Wl,-rpath,$$ORIGIN/../../../../../tensorflow",
        ],
        "//conditions:default": [],
    }),
    visibility = [
        ":executors_packages",
        "//tensorflow_federated/cc/core/impl:impl_users",
        "//tools/python_package:python_package_tool",
    ],
    deps = [
        ":executor",
        ":status_casters",
        ":tensorflow_executor",
    ],
)

cc_library(
    name = "tensorflow_executor",
    srcs = ["tensorflow_executor.cc"],
    hdrs = ["tensorflow_executor.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":dataset_from_tensor_structures",
        ":dataset_utils",
        ":executor",
        ":session_provider",
        ":status_macros",
        ":tensorflow_utils",
        ":threading",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@federated_language//federated_language/proto:computation_cc_proto",
        "@pypi//tensorflow:libtensorflow_cc",
        "@pypi//tensorflow:libtensorflow_framework",
        "@pypi//tensorflow:tf_header_lib",
    ],
)

tff_cc_cpu_gpu_test(
    name = "tensorflow_executor_parameterized_test",
    srcs = ["tensorflow_executor_parameterized_test.cc"],
    args = [
        "--reduce_graph_path",
        "$(rootpath reduce_lambda_test.pbtxt)",
    ],
    data = ["reduce_lambda_test.pbtxt"],
    env = {"TF_XLA_FLAGS": "--tf_mlir_enable_mlir_bridge=true"},
    deps = [
        ":array_shape_test_utils",
        ":array_test_utils",
        ":executor",
        ":status_macros",
        ":tensorflow_executor",
        ":tensorflow_test_utils",
        ":value_test_utils",
        "//tensorflow_federated/cc/testing:oss_test_main",
        "//tensorflow_federated/cc/testing:protobuf_matchers",
        "//tensorflow_federated/cc/testing:status_matchers",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@com_google_protobuf//:protobuf",
        "@federated_language//federated_language/proto:array_cc_proto",
        "@federated_language//federated_language/proto:computation_cc_proto",
        "@federated_language//federated_language/proto:data_type_cc_proto",
        "@pypi//tensorflow:libtensorflow_cc",
        "@pypi//tensorflow:libtensorflow_framework",
        "@pypi//tensorflow:tf_header_lib",
    ],
)

cc_library(
    name = "tensorflow_test_utils",
    hdrs = ["tensorflow_test_utils.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":dataset_utils",
        ":status_macros",
        ":tensorflow_utils",
        "//tensorflow_federated/cc/testing:protobuf_matchers",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
        "@federated_language//federated_language/proto:array_cc_proto",
        "@federated_language//federated_language/proto:computation_cc_proto",
        "@federated_language//federated_language/proto:data_type_cc_proto",
        "@pypi//tensorflow:libtensorflow_cc",
        "@pypi//tensorflow:libtensorflow_framework",
        "@pypi//tensorflow:tf_header_lib",
    ],
)

cc_library(
    name = "tensorflow_utils",
    srcs = ["tensorflow_utils.cc"],
    hdrs = ["tensorflow_utils.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":status_macros",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:cord",
        "@com_google_absl//absl/types:span",
        "@com_google_protobuf//:protobuf_lite",
        "@federated_language//federated_language/proto:array_cc_proto",
        "@federated_language//federated_language/proto:data_type_cc_proto",
        "@pypi//tensorflow:libtensorflow_cc",
        "@pypi//tensorflow:libtensorflow_framework",
        "@pypi//tensorflow:tf_header_lib",
    ],
)

cc_test(
    name = "tensorflow_utils_test",
    srcs = ["tensorflow_utils_test.cc"],
    deps = [
        ":array_shape_test_utils",
        ":array_test_utils",
        ":tensorflow_utils",
        "//tensorflow_federated/cc/testing:oss_test_main",
        "//tensorflow_federated/cc/testing:protobuf_matchers",
        "//tensorflow_federated/cc/testing:status_matchers",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@federated_language//federated_language/proto:array_cc_proto",
        "@federated_language//federated_language/proto:computation_cc_proto",
        "@pypi//tensorflow:tf_header_lib",
    ],
)

cc_library(
    name = "threading",
    srcs = ["threading.cc"],
    hdrs = ["threading.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":status_macros",
        "@com_google_absl//absl/base:config",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@com_google_absl//absl/utility",
    ],
)

cc_test(
    name = "threading_test",
    timeout = "short",
    srcs = ["threading_test.cc"],
    deps = [
        ":threading",
        "//tensorflow_federated/cc/testing:oss_test_main",
        "//tensorflow_federated/cc/testing:status_matchers",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
    ],
)

cc_library(
    name = "type_test_utils",
    hdrs = ["type_test_utils.h"],
    visibility = ["//visibility:public"],
    deps = [
        "@com_google_absl//absl/types:span",
        "@federated_language//federated_language/proto:computation_cc_proto",
        "@federated_language//federated_language/proto:data_type_cc_proto",
    ],
)

cc_library(
    name = "type_utils",
    srcs = ["type_utils.cc"],
    hdrs = ["type_utils.h"],
    deps = [
        ":status_macros",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_protobuf//:protobuf",
        "@federated_language//federated_language/proto:array_cc_proto",
        "@federated_language//federated_language/proto:computation_cc_proto",
        "@federated_language//federated_language/proto:data_type_cc_proto",
    ],
)

cc_library(
    name = "value_test_utils",
    hdrs = ["value_test_utils.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":cardinalities",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_protobuf//:protobuf",
        "@federated_language//federated_language/proto:array_cc_proto",
        "@federated_language//federated_language/proto:computation_cc_proto",
        "@federated_language//federated_language/proto:data_type_cc_proto",
    ],
)

cc_library(
    name = "value_validation",
    srcs = ["value_validation.cc"],
    hdrs = ["value_validation.h"],
    deps = [
        ":cardinalities",
        ":federated_intrinsics",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@federated_language//federated_language/proto:computation_cc_proto",
    ],
)

cc_test(
    name = "value_validation_test",
    timeout = "short",
    srcs = ["value_validation_test.cc"],
    deps = [
        ":tensorflow_test_utils",
        ":value_test_utils",
        ":value_validation",
        "//tensorflow_federated/cc/testing:oss_test_main",
        "//tensorflow_federated/cc/testing:status_matchers",
        "//tensorflow_federated/proto/v0:executor_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/types:span",
        "@federated_language//federated_language/proto:computation_cc_proto",
    ],
)
