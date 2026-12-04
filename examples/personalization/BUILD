load("@rules_python//python:defs.bzl", "py_binary", "py_library", "py_test")
load("//third_party/bazel_rules/rules_python/python:py_binary.bzl", "py_binary")

package(
    default_applicable_licenses = ["//:package_license"],
    default_visibility = ["//visibility:private"],
)

licenses(["notice"])

py_library(
    name = "p13n_utils",
    srcs = ["p13n_utils.py"],
    deps = [
        "//tensorflow_federated",
        "@federated_language//federated_language",
        "@pypi//tensorflow",
    ],
)

py_test(
    name = "p13n_utils_test",
    srcs = ["p13n_utils_test.py"],
    deps = [
        ":p13n_utils",
        "//tensorflow_federated",
        "@pypi//keras",
        "@pypi//numpy",
        "@pypi//tensorflow",
    ],
)

py_binary(
    name = "emnist_p13n_main",
    srcs = ["emnist_p13n_main.py"],
    type_checking = True,
    deps = [
        ":p13n_utils",
        "//tensorflow_federated",
        "@pypi//absl_py",
        "@pypi//keras",
        "@pypi//numpy",
        "@pypi//tensorflow",
    ],
)
