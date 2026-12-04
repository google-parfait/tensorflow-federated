load("@rules_python//python:defs.bzl", "py_binary", "py_library", "py_test")
load("//third_party/bazel_rules/rules_python/python:py_binary.bzl", "py_binary")

package(
    default_applicable_licenses = ["//:package_license"],
    default_visibility = ["//visibility:private"],
)

licenses(["notice"])

py_binary(
    name = "emnist_fedavg_main",
    srcs = ["emnist_fedavg_main.py"],
    type_checking = True,
    deps = [
        ":simple_fedavg_tff",
        "//tensorflow_federated",
        "@pypi//absl_py",
        "@pypi//keras",
        "@pypi//numpy",
        "@pypi//tensorflow",
    ],
)

py_library(
    name = "simple_fedavg_tf",
    srcs = ["simple_fedavg_tf.py"],
    deps = [
        "//tensorflow_federated",
        "@pypi//numpy",
        "@pypi//tensorflow",
    ],
)

py_library(
    name = "simple_fedavg_tff",
    srcs = ["simple_fedavg_tff.py"],
    deps = [
        ":simple_fedavg_tf",
        "//tensorflow_federated",
        "@federated_language//federated_language",
        "@pypi//tensorflow",
    ],
)

py_test(
    name = "simple_fedavg_test",
    size = "medium",
    srcs = ["simple_fedavg_test.py"],
    shard_count = 3,
    tags = ["nokokoro"],
    deps = [
        ":simple_fedavg_tf",
        ":simple_fedavg_tff",
        "//tensorflow_federated",
        "@federated_language//federated_language",
        "@pypi//absl_py",
        "@pypi//keras",
        "@pypi//numpy",
        "@pypi//tensorflow",
    ],
)
