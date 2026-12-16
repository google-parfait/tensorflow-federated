load("@rules_python//python:defs.bzl", "py_library", "py_test")

package(
    default_applicable_licenses = ["//:package_license"],
    default_visibility = [
        ":models_packages",
        "//tensorflow_federated/python/learning:learning_packages",
        "//tensorflow_federated/python/learning:learning_users",
        "//tensorflow_federated/python/learning/algorithms:algorithms_packages",
        "//tensorflow_federated/python/learning/programs:programs_packages",
        "//tensorflow_federated/python/learning/templates:templates_packages",
    ],
)

package_group(
    name = "models_packages",
    packages = ["//tensorflow_federated/python/learning/models/..."],
)

licenses(["notice"])

py_library(
    name = "model_weights",
    srcs = ["model_weights.py"],
    deps = [
        ":functional",
        "//tensorflow_federated/python/common_libs:py_typecheck",
        "//tensorflow_federated/python/common_libs:structure",
        "//tensorflow_federated/python/core/environments/tensorflow_frontend:tensorflow_types",
        "@federated_language//federated_language",
        "@pypi//keras",
        "@pypi//numpy",
        "@pypi//tensorflow",
    ],
)

py_library(
    name = "models",
    srcs = ["__init__.py"],
    visibility = ["//tensorflow_federated/python/learning:__pkg__"],
    deps = [
        ":functional",
        ":model_weights",
        ":serialization",
    ],
)

py_library(
    name = "functional",
    srcs = ["functional.py"],
    deps = [
        "//tensorflow_federated/python/common_libs:py_typecheck",
        "//tensorflow_federated/python/core/environments/tensorflow_frontend:variable_utils",
        "//tensorflow_federated/python/learning/metrics:keras_utils",
        "//tensorflow_federated/python/learning/metrics:types",
        "@pypi//keras",
        "@pypi//numpy",
        "@pypi//tensorflow",
        "@pypi//typing_extensions",
    ],
)

py_test(
    name = "functional_test",
    srcs = ["functional_test.py"],
    deps = [
        ":functional",
        "//tensorflow_federated/python/core/backends/native:cpp_execution_contexts",
        "//tensorflow_federated/python/core/environments/tensorflow_frontend:variable_utils",
        "//tensorflow_federated/python/learning/metrics:types",
        "@pypi//absl_py",
        "@pypi//keras",
        "@pypi//numpy",
        "@pypi//tensorflow",
    ],
)

py_library(
    name = "model_examples",
    srcs = ["model_examples.py"],
    deps = [
        "@pypi//keras",
        "@pypi//tensorflow",
    ],
)

py_library(
    name = "serialization",
    srcs = ["serialization.py"],
    deps = [
        ":functional",
        "//tensorflow_federated/python/common_libs:py_typecheck",
        "//tensorflow_federated/python/core/environments/tensorflow_backend:type_conversions",
        "//tensorflow_federated/python/core/environments/tensorflow_frontend:tensorflow_types",
        "@federated_language//federated_language",
        "@federated_language//federated_language/proto:computation_py_pb2",
        "@pypi//tensorflow",
    ],
)

py_test(
    name = "model_weights_test",
    srcs = ["model_weights_test.py"],
    deps = [
        ":functional",
        ":model_weights",
        ":test_models",
        "//tensorflow_federated/python/common_libs:structure",
        "@federated_language//federated_language",
        "@pypi//absl_py",
        "@pypi//keras",
        "@pypi//numpy",
        "@pypi//tensorflow",
    ],
)

py_test(
    name = "serialization_test",
    srcs = ["serialization_test.py"],
    deps = [
        ":functional",
        ":serialization",
        ":test_models",
        "//tensorflow_federated/python/core/backends/native:cpp_execution_contexts",
        "//tensorflow_federated/python/core/environments/tensorflow_frontend:tensorflow_computation",
        "//tensorflow_federated/python/learning/metrics:counters",
        "@federated_language//federated_language",
        "@pypi//absl_py",
        "@pypi//keras",
        "@pypi//numpy",
        "@pypi//tensorflow",
    ],
)

py_library(
    name = "test_models",
    srcs = ["test_models.py"],
    deps = [
        ":functional",
        "//tensorflow_federated/python/learning/metrics:types",
        "@pypi//numpy",
        "@pypi//tensorflow",
    ],
)
