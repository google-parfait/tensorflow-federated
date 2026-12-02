# Copyright 2020, The TensorFlow Federated Authors.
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
"""Dataset reduce functions for federated optimization algorithms."""

import collections
from collections.abc import Callable, Iterable, Mapping
import enum
from typing import Any, Union

import federated_language
import numpy as np
import tensorflow as tf

from tensorflow_federated.python.core.environments.tensorflow_frontend import tensorflow_types

_ReduceFnCallable = Callable[[Any, Any], Any]

# Keys of the structure that holds a tensor client dataset for
# `LoopImplementation.TENSOR_SCAN`. A tensor client dataset replaces a
# `tf.data.Dataset` of batches with fixed-rank tensor PyTrees:
#
# *   `TENSOR_DATASET_DATA_KEY`: a PyTree that matches the model input spec,
#     where each leaf tensor has shape `[num_batches, batch_size, ...]`.
# *   `TENSOR_DATASET_VALID_EXAMPLE_MASK_KEY`: a `tf.bool` tensor with shape
#     `[num_batches, batch_size]`. A `True` value marks a real example. A
#     `False` value marks a padding example.
TENSOR_DATASET_DATA_KEY = 'data'
TENSOR_DATASET_VALID_EXAMPLE_MASK_KEY = 'valid_example_mask'


@enum.unique
class LoopImplementation(enum.Enum):
  """An enum to specify which implementation of the training loop to use.

  Attributes:
    DATASET_ITERATOR: A training loop that uses Dataset iterator ops. This is
      required when running on hosts with multiple GPUs to effectively leverage
      all GPUs on the host.
    DATASET_REDUCE: A training loop that uses the DatasetReduce op. This is
      required when running on hosts with TPUs to allow the MLIR Bridge to
      compile the reduction function to XLA HLO for TPUs.
    TENSOR_SCAN: A training loop that folds over a tensor client dataset (`data`
      PyTree of `[num_batches, batch_size, ...]` tensors paired with a
      `valid_example_mask` tensor of shape `[num_batches, batch_size]`) with
      `tf.foldl` and without `tf.data.Dataset` or iterator ops.
  """

  DATASET_ITERATOR = enum.auto()
  DATASET_REDUCE = enum.auto()
  TENSOR_SCAN = enum.auto()


def tensor_dataset_type_from_input_spec(
    input_spec: Any,
    *,
    num_batches: int | None = None,
) -> federated_language.Type:
  """Returns the TFF type of a tensor client dataset for a model input spec.

  Each leaf `tf.TensorSpec` of shape `[batch_size, ...]` in `input_spec` becomes
  a tensor type of shape `[num_batches, batch_size, ...]` in `data`. A single
  boolean `valid_example_mask` tensor of shape `[num_batches, batch_size]`
  tracks real versus padding examples across all leaves.

  Args:
    input_spec: The input spec of a model. This is a structure of
      `tf.TensorSpec` that describes one batch of data.
    num_batches: Optional static size of the leading (batch index) dimension.
      Defaults to `None` for a dynamic number of batches.

  Returns:
    A `federated_language.Type` for the structure that `TENSOR_DATASET_DATA_KEY`
    and `TENSOR_DATASET_VALID_EXAMPLE_MASK_KEY` describe.

  Raises:
    ValueError: If `input_spec` has no tensor leaves or any leaf does not have
      rank at least 1.
  """
  element_type = tensorflow_types.to_type(input_spec)
  first_batch_dim: list[int | None] = []

  def _add_batch_index_dim(
      type_spec: federated_language.Type,
  ) -> federated_language.Type:
    if isinstance(type_spec, federated_language.TensorType):
      if type_spec.shape is None or len(type_spec.shape) < 1:
        raise ValueError(
            'Each leaf of `input_spec` must have a leading batch dimension, '
            f'got {type_spec}.'
        )
      if not first_batch_dim:
        first_batch_dim.append(type_spec.shape[0])
      return federated_language.TensorType(
          dtype=type_spec.dtype,
          shape=(num_batches,) + tuple(type_spec.shape),
      )
    if isinstance(type_spec, federated_language.StructType):
      elements = [
          (name, _add_batch_index_dim(child))
          for name, child in type_spec.items()
      ]
      if isinstance(type_spec, federated_language.StructWithPythonType):
        return federated_language.StructWithPythonType(
            elements, type_spec.python_container
        )
      return federated_language.StructType(elements)
    raise ValueError(
        f'Each leaf of `input_spec` must be a `TensorType`, got {type_spec}.'
    )

  data_type = _add_batch_index_dim(element_type)
  if not first_batch_dim:
    raise ValueError('`input_spec` must contain at least one `TensorType`.')
  mask_type = federated_language.TensorType(
      dtype=np.bool_,
      shape=(num_batches, first_batch_dim[0]),
  )
  return federated_language.StructWithPythonType(
      [
          (TENSOR_DATASET_DATA_KEY, data_type),
          (TENSOR_DATASET_VALID_EXAMPLE_MASK_KEY, mask_type),
      ],
      collections.OrderedDict,
  )


def client_data_type_from_input_spec(
    input_spec: Any,
    loop_implementation: LoopImplementation = LoopImplementation.DATASET_REDUCE,
    *,
    num_batches: int | None = None,
) -> federated_language.Type:
  """Returns the client data TFF type for `input_spec` and `loop_implementation`.

  Args:
    input_spec: The input spec of a model. This is a structure of
      `tf.TensorSpec` that describes one batch of data.
    loop_implementation: A `LoopImplementation` value that selects the client
      data representation.
    num_batches: Optional static size of the leading (batch index) dimension
      when `loop_implementation` is `LoopImplementation.TENSOR_SCAN`.

  Returns:
    A `federated_language.Type` for one client's dataset.
  """
  if loop_implementation == LoopImplementation.TENSOR_SCAN:
    return tensor_dataset_type_from_input_spec(
        input_spec, num_batches=num_batches
    )
  return federated_language.SequenceType(tensorflow_types.to_type(input_spec))


def _dataset_reduce_fn(
    reduce_fn: _ReduceFnCallable,
    dataset: tf.data.Dataset,
    initial_state_fn: Callable[[], Any] = lambda: tf.constant(0),
) -> Any:
  return dataset.reduce(initial_state=initial_state_fn(), reduce_func=reduce_fn)


def _for_iter_dataset_fn(
    reduce_fn: _ReduceFnCallable,
    dataset: tf.data.Dataset,
    initial_state_fn: Callable[[], Any] = lambda: tf.constant(0),
) -> Any:
  """Performs dataset reduce for simulation performance."""
  # TODO: b/155208489 - this is a workaround for GPU simulation because
  # `tf.device` does not cross the boundary of dataset ops. TF use a different
  # set of ops when we explicitly use `iter` for dataset.
  update_state = initial_state_fn()
  for batch in iter(dataset):
    update_state = reduce_fn(update_state, batch)
  return update_state


def _tensor_scan_fn(
    reduce_fn: _ReduceFnCallable,
    dataset: Mapping[str, Any],
    initial_state_fn: Callable[[], Any] = lambda: tf.constant(0),
) -> Any:
  """Reduces the batches of a tensor client dataset with `tf.foldl`.

  This is the tensor client dataset equivalent of `tf.data.Dataset.reduce`. The
  loop folds over the leading (batch index) axis of `data` and
  `valid_example_mask` with `initial_state_fn()` as the carry. Using `tf.foldl`
  instead of `tf.scan` keeps only the current carry state in memory instead of
  stacking all intermediate model weight and optimizer copies.

  For each batch, if all examples are valid, the batch passes to `reduce_fn`
  directly without masking. For partial batches, the loop filters padding
  examples with `tf.boolean_mask`. Batches with zero valid examples are skipped
  so a forward pass never runs on an empty batch.

  Args:
    reduce_fn: A callable that accepts `(state, batch)` and returns the new
      state. The new state must have the same structure, dtypes and shapes as
      `state`.
    dataset: A mapping with `TENSOR_DATASET_DATA_KEY` (PyTree of `[num_batches,
      batch_size, ...]` tensors) and `TENSOR_DATASET_VALID_EXAMPLE_MASK_KEY`
      (`[num_batches, batch_size]` boolean mask tensor).
    initial_state_fn: A no-arg callable that returns the initial state of the
      reduction.

  Returns:
    The state after `reduce_fn` processes all valid batches.
  """
  initial_state = initial_state_fn()
  data = tf.nest.map_structure(
      tf.convert_to_tensor, dataset[TENSOR_DATASET_DATA_KEY]
  )
  valid_example_mask = tf.cast(
      tf.convert_to_tensor(dataset[TENSOR_DATASET_VALID_EXAMPLE_MASK_KEY]),
      tf.bool,
  )
  flat_data = tf.nest.flatten(data)
  if not flat_data:
    return initial_state
  if (
      valid_example_mask.shape.rank is not None
      and valid_example_mask.shape.rank != 2
  ):
    raise ValueError(
        '`valid_example_mask` must have rank 2 (`[num_batches, batch_size]`), '
        f'got shape {valid_example_mask.shape}.'
    )
  for data_leaf in flat_data:
    if data_leaf.shape.rank is not None and data_leaf.shape.rank < 2:
      raise ValueError(
          'Each leaf of `data` must have rank at least 2 (`[num_batches, '
          f'batch_size, ...]`), got shape {data_leaf.shape}.'
      )
    if (
        data_leaf.shape.rank is not None
        and valid_example_mask.shape.rank is not None
    ):
      data_leaf.shape[:2].assert_is_compatible_with(valid_example_mask.shape)

  if (
      valid_example_mask.shape.rank is not None
      and valid_example_mask.shape[0] == 0
  ):
    return initial_state
  num_batches = tf.shape(valid_example_mask)[0]

  def step_fn(state, elem):
    batch_data, batch_mask = elem
    has_valid_examples = tf.reduce_any(batch_mask)

    def run_on_valid_batch():
      # Skip `tf.boolean_mask` on full batches to avoid copying every leaf.
      all_valid = tf.reduce_all(batch_mask)
      masked_batch = tf.cond(
          all_valid,
          lambda: batch_data,
          lambda: tf.nest.map_structure(
              lambda leaf: tf.boolean_mask(leaf, batch_mask), batch_data
          ),
      )
      return reduce_fn(state, masked_batch)

    return tf.cond(has_valid_examples, run_on_valid_batch, lambda: state)

  def fold_batches():
    return tf.foldl(
        fn=step_fn,
        elems=(data, valid_example_mask),
        initializer=initial_state,
        parallel_iterations=1,
    )

  return tf.cond(num_batches > 0, fold_batches, lambda: initial_state)


def build_training_loop(
    loop_implementation: LoopImplementation,
) -> Callable[
    [
        _ReduceFnCallable,
        Union[tf.data.Dataset, Iterable[Any], Mapping[str, Any]],
        Any,
    ],
    tf.Tensor,
]:
  # TODO: b/162683412 - remove `Iterable` after pytype fix.
  """Returns a reduce loop function on input dataset."""
  if loop_implementation == LoopImplementation.DATASET_ITERATOR:
    return _for_iter_dataset_fn  # pyrefly: ignore[bad-return]
  elif loop_implementation == LoopImplementation.DATASET_REDUCE:
    return _dataset_reduce_fn  # pyrefly: ignore[bad-return]
  elif loop_implementation == LoopImplementation.TENSOR_SCAN:
    # `_tensor_scan_fn` takes a narrower `Mapping` parameter than the union
    # signature and returns `Any`, so Pyrefly rejects the callable variance.
    return _tensor_scan_fn  # pyrefly: ignore[bad-return]
  else:
    raise NotImplementedError(
        f'Unknown implementation requested: {loop_implementation}'
    )
