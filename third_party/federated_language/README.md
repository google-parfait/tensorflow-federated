# Federated Language Patches

Patches applied to `@federated_language` in `MODULE.bazel`:

-   `structure_visibility.patch`: Exposes internal `structure` targets needed by
    TensorFlow Federated.
-   `remove_compile_pip_requirements.patch`: Removes `compile_pip_requirements`
    targets that require dev-only Python toolchains.
-   `use_pypi_protobuf.patch`: Rewrites `py_proto_library` dependencies to use
    the PyPI `protobuf` package (`@federated_language_pypi//protobuf`) instead
    of pure-Python `@com_google_protobuf//:protobuf_python`.
