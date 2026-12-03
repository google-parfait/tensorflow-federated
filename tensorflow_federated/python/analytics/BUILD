load("@rules_python//python:defs.bzl", "py_library", "py_test")
load("//third_party/bazel_rules/rules_python/python:py_library.bzl", "py_library")

package(
    default_applicable_licenses = ["//:package_license"],
    default_visibility = [
        ":analytics_packages",
        ":analytics_users",
    ],
)

package_group(
    name = "analytics_packages",
    packages = ["//tensorflow_federated/python/analytics/..."],
)

package_group(
    name = "analytics_users",
    includes = ["//tensorflow_federated/python/simulation:simulation_packages"],
)

licenses(["notice"])

py_library(
    name = "analytics",
    srcs = ["__init__.py"],
    type_checking = True,
    visibility = ["//tensorflow_federated:__pkg__"],
    deps = [
        ":count_distinct",
        ":data_processing",
        ":differential_privacy",
        ":histogram_processing",
        "//tensorflow_federated/python/analytics/heavy_hitters",
        "//tensorflow_federated/python/analytics/heavy_hitters/iblt:iblt_factory",
        "//tensorflow_federated/python/analytics/hierarchical_histogram:hierarchical_histogram_decoder",
        "//tensorflow_federated/python/analytics/hierarchical_histogram:hierarchical_histogram_lib",
    ],
)

py_library(
    name = "data_processing",
    srcs = ["data_processing.py"],
    type_checking = True,
    deps = [
        "//tensorflow_federated/python/common_libs:py_typecheck",
        "@pypi//tensorflow",
    ],
)

py_test(
    name = "data_processing_test",
    srcs = ["data_processing_test.py"],
    deps = [
        ":data_processing",
        ":histogram_test_utils",
        "@pypi//absl_py",
        "@pypi//tensorflow",
    ],
)

py_library(
    name = "histogram_test_utils",
    srcs = ["histogram_test_utils.py"],
    type_checking = True,
    deps = ["@pypi//tensorflow"],
)

py_library(
    name = "histogram_processing",
    srcs = ["histogram_processing.py"],
    type_checking = True,
    deps = ["@pypi//tensorflow"],
)

py_test(
    name = "histogram_processing_test",
    srcs = ["histogram_processing_test.py"],
    deps = [
        ":histogram_processing",
        ":histogram_test_utils",
        "@pypi//absl_py",
        "@pypi//tensorflow",
    ],
)

py_library(
    name = "differential_privacy",
    srcs = ["differential_privacy.py"],
    type_checking = True,
    deps = [
        "@pypi//dp_accounting",
    ],
)

py_library(
    name = "count_distinct",
    srcs = ["count_distinct.py"],
    type_checking = True,
    deps = [
        "//tensorflow_federated/python/core/environments/tensorflow_frontend:tensorflow_computation",
        "@federated_language//federated_language",
        "@pypi//numpy",
        "@pypi//tensorflow",
    ],
)

py_test(
    name = "differential_privacy_test",
    srcs = ["differential_privacy_test.py"],
    deps = [
        ":differential_privacy",
        "@pypi//absl_py",
    ],
)

py_test(
    name = "count_distinct_test",
    srcs = ["count_distinct_test.py"],
    deps = [
        ":count_distinct",
        "//tensorflow_federated/python/core/backends/test:cpp_execution_contexts",
        "@federated_language//federated_language",
        "@pypi//absl_py",
        "@pypi//numpy",
        "@pypi//tensorflow",
    ],
)
