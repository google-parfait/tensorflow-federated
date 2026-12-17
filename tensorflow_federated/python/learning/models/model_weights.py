# Copyright 2018, The TensorFlow Federated Authors.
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
"""Utility methods for working with TensorFlow Federated Model objects."""

from collections.abc import Callable
from typing import Any, NamedTuple, Union

import federated_language
import keras
import numpy as np
import tensorflow as tf

from tensorflow_federated.python.common_libs import py_typecheck
from tensorflow_federated.python.common_libs import structure
from tensorflow_federated.python.core.environments.tensorflow_frontend import tensorflow_types
from tensorflow_federated.python.learning.metrics import keras_utils
from tensorflow_federated.python.learning.models import functional


class ModelWeights(NamedTuple):
  """A container for the trainable and non-trainable variables of a `Model`.

  Note this does not include the model's local variables.

  It may also be used to hold other values that are parallel to these variables,
  e.g., tensors corresponding to variable values, or updates to model variables.
  """

  trainable: Any
  non_trainable: Any

  @classmethod
  def from_model(
      cls,
      model: Union[keras.Model, functional.FunctionalModel],
  ) -> 'ModelWeights':
    """Creates a `ModelWeights` instance from a model."""
    py_typecheck.check_type(model, (keras.Model, functional.FunctionalModel))
    if isinstance(model, functional.FunctionalModel):
      return cls(*model.initial_weights)
    elif tf.executing_eagerly() and not tf.inside_function():
      return cls(
          [
              tf.identity(keras_utils.unwrap_keras_variable(v))
              for v in model.trainable_variables
          ],
          [
              tf.identity(keras_utils.unwrap_keras_variable(v))
              for v in model.non_trainable_variables
          ],
      )
    else:
      return cls(
          [
              keras_utils.unwrap_keras_variable(v)
              for v in model.trainable_variables
          ],
          [
              keras_utils.unwrap_keras_variable(v)
              for v in model.non_trainable_variables
          ],
      )

  @classmethod
  def from_tff_result(cls, struct):
    if not isinstance(struct, structure.Struct):
      struct = structure._from_container(struct, recursive=True)  # pylint: disable=protected-access
    return cls(
        [value for _, value in structure._to_elements(struct.trainable)],  # pylint: disable=protected-access
        [value for _, value in structure._to_elements(struct.non_trainable)],  # pylint: disable=protected-access
    )

  def assign_weights_to(self, model: keras.Model) -> None:
    """Assign these TFF model weights to the weights of a model.

    Args:
      model: A `keras.Model` instance to assign the weights to.
    """
    py_typecheck.check_type(model, keras.Model)
    # We do not use `tf.nest.map_structure` here because
    # keras.Model.*weights are always flat lists and we want to be flexible
    # between sequence types (e.g. tuple/list). `tf.nest` will error if
    # the types differ.
    for var, t in zip(model.trainable_weights, self.trainable, strict=True):
      var.assign(t)
    # `FunctionalModel` and `ModelWeights.from_model(keras_model)` include all
    # `non_trainable_variables` (such as Keras 3 `SeedGenerator` states),
    # whereas `non_trainable_weights` excludes `SeedGenerator` states.
    if len(self.non_trainable) == len(model.non_trainable_variables):
      non_trainable_targets = model.non_trainable_variables
    else:
      non_trainable_targets = model.non_trainable_weights
    for var, t in zip(non_trainable_targets, self.non_trainable, strict=True):
      var.assign(t)

  def convert_variables_to_arrays(self) -> 'ModelWeights':
    """Converts any internal `tf.Variable`s to numpy arrays."""

    if not tf.compat.v1.executing_eagerly():
      raise ValueError(
          'Can only convert to numpy array in eager mode outside '
          'a @tf.function.'
      )

    if isinstance(self.trainable, structure.Struct):
      new_trainable = structure._map_structure(np.array, self.trainable)  # pylint: disable=protected-access
    else:
      new_trainable = tf.nest.map_structure(np.array, self.trainable)

    if isinstance(self.non_trainable, structure.Struct):
      new_non_trainable = structure._map_structure(np.array, self.non_trainable)  # pylint: disable=protected-access
    else:
      new_non_trainable = tf.nest.map_structure(np.array, self.non_trainable)

    return ModelWeights(new_trainable, new_non_trainable)


def weights_type_from_model(
    model: Union[
        functional.FunctionalModel,
        keras.Model,
        Callable[[], keras.Model],
    ],
) -> federated_language.StructType:
  """Creates a `Type` from a model or callable that returns a model.

  Args:
    model: A model instance, or a no-arg callable that returns a model.

  Returns:
    A `federated_language.StructType` representing the TFF type of the
    `ModelWeights` structure for `model`.
  """
  model_types = (functional.FunctionalModel, keras.Model)
  # Keras models and other `tf.Module`s are callable, so test for model
  # instances before treating `model` as a no-arg factory.
  if callable(model) and not isinstance(model, model_types + (tf.Module,)):
    # Wrap model construction in a graph to avoid polluting the global context
    # with variables created for this model. Read the weights inside the same
    # graph scope so Keras 3 variables created there stay accessible.
    with tf.Graph().as_default():
      model = model()
      py_typecheck.check_type(model, model_types)
      model_weights = ModelWeights.from_model(model)
  else:
    py_typecheck.check_type(model, model_types)
    model_weights = ModelWeights.from_model(model)

  def _variable_to_type(x: Any) -> federated_language.Type:
    # `FunctionalModel.initial_weights` may hold Python scalars. Use
    # `tf.convert_to_tensor` so they get TensorFlow's default dtypes (float32,
    # int32) rather than NumPy's (float64, int64).
    if not (hasattr(x, 'dtype') and hasattr(x, 'shape')):
      x = tf.convert_to_tensor(x)
    return tensorflow_types.to_type(tf.TensorSpec(dtype=x.dtype, shape=x.shape))

  model_weights_type = tf.nest.map_structure(_variable_to_type, model_weights)
  # StructWithPythonType operates recursively, and will preserve the python type
  # information of model.trainable_variables and model.non_trainable_variables.
  return federated_language.StructWithPythonType(
      model_weights_type, ModelWeights
  )
