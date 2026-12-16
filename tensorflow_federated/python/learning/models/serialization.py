# Copyright 2021, The TensorFlow Federated Authors.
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
"""Module for model serialization."""

import collections
import functools
from typing import Any

import federated_language
from federated_language.proto import computation_pb2
import tensorflow as tf

from tensorflow_federated.python.common_libs import py_typecheck
from tensorflow_federated.python.core.environments.tensorflow_backend import type_conversions
from tensorflow_federated.python.core.environments.tensorflow_frontend import tensorflow_types
from tensorflow_federated.python.learning.models import functional


def _save_tensorflow_module(tf_module: tf.Module, path: str) -> None:
  """Serialize a `tf.Module` to a path using the SavedModel format."""
  tf.saved_model.save(
      tf_module,
      export_dir=path,
      signatures=tf_module.predict_on_batch_inference,
  )


def _make_concrete_flat_output_fn(fn, *args, **kwargs):
  """Create a concrete function that has flattened output.

  TensorFlow SavedModel format requires flat structures of outputs, and
  cannot serialize custom Python classes (e.g. the BatchOutput attrs
  classes). Here we wrap the method in a `tf.function` that flattens its
  output. Then we repack the flattened output when loading the SavedModel.

  Args:
    fn: Function to wrap in `tf.function` decorator and concretize with
      arguments in `*args` and `**kwargs` for adding to a `tf.Module.
    *args: Positional arguments to `tf.function.get_concrete_function`.
    **kwargs: Keyword arguments to `tf.function.get_concrete_function`.

  Returns:
    A 2-tuple of concrete `tf.function` instance and a `federated_language.Type`
    protocol
    buffer message documenting the result structure returned by the concrete
    function.
  """
  concrete_fn = tf.function(fn).get_concrete_function(*args, **kwargs)

  def _create_tensor_type(dtype, shape):
    return tensorflow_types.to_type((dtype, shape))

  tensor_types = tf.nest.map_structure(
      _create_tensor_type,
      concrete_fn.output_dtypes,
      concrete_fn.output_shapes,
  )
  result_type_spec = federated_language.to_type(tensor_types).to_proto()

  def flattened_output(*args, **kwargs):
    return tf.nest.flatten(fn(*args, **kwargs))

  flat_concrete_fn = tf.function(flattened_output).get_concrete_function(
      *args, **kwargs
  )
  return flat_concrete_fn, result_type_spec


def _deserialize_type_spec(serialize_type_variable, python_container=None):
  """Deserialize a `Type` protocol buffer into a python class instance."""

  type_spec = federated_language.Type.from_proto(
      computation_pb2.Type.FromString(
          serialize_type_variable.read_value().numpy()
      )
  )
  if (
      isinstance(type_spec, federated_language.StructType)
      and python_container is not None
  ):
    type_spec = federated_language.StructWithPythonType(
        type_spec.items(), python_container
    )
  return type_conversions.type_to_tf_structure(type_spec)


class _WeightsModule(tf.Module):
  """A `tf.Module` used to serialize a structure of tensors."""

  def __init__(self, weights):
    super().__init__()
    self._weights = tf.nest.map_structure(
        lambda x: tf.Variable(initial_value=x), weights
    )

  @tf.function(input_signature=())
  def __call__(self):
    return tf.nest.map_structure(lambda x: x.read_value(), self._weights)


def save_functional_model(
    functional_model: functional.FunctionalModel, path: str
):
  """Serializes a `FunctionalModel` as a `tf.SavedModel` to `path`.

  Args:
    functional_model: A `tff.learning.models.FunctionalModel`.
    path: A `str` directory path to serialize the model to.
  """
  m = _WeightsModule(functional_model.initial_weights)
  concrete_structured_fn = m.__call__.get_concrete_function()
  model_weights_tensor_specs = tf.nest.map_structure(
      tf.TensorSpec.from_tensor, concrete_structured_fn.structured_outputs
  )
  if isinstance(functional_model.input_spec, collections.abc.Mapping):
    x_spec = functional_model.input_spec['x']
    y_spec = functional_model.input_spec['y']
  else:
    x_spec, y_spec = functional_model.input_spec

  # Serialize predict_on_batch, once for training, once for non-training.
  # TODO: b/198150431 - try making `training` a `tf.Tensor` parameter to remove
  # the need to for serializing two different function graphs.
  with tf.Graph().as_default():
    predict_training, predict_training_type_spec = (
        _make_concrete_flat_output_fn(
            functools.partial(functional_model.predict_on_batch, training=True),
            model_weights_tensor_specs,
            x_spec,
        )
    )
  m.predict_on_batch_training = predict_training
  m.predict_on_batch_training_type_spec = tf.Variable(
      predict_training_type_spec.SerializeToString(deterministic=True),
      trainable=False,
  )

  with tf.Graph().as_default():
    predict_inference, predict_inference_type_spec = (
        _make_concrete_flat_output_fn(
            functools.partial(
                functional_model.predict_on_batch, training=False
            ),
            model_weights_tensor_specs,
            x_spec,
        )
    )
  m.predict_on_batch_inference = predict_inference
  m.predict_on_batch_inference_type_spec = tf.Variable(
      predict_inference_type_spec.SerializeToString(deterministic=True),
      trainable=False,
  )

  # Serialize forward_pass_on_batch only when a custom forward pass is present
  # (for example, Keras 3 models with non-trainable weights) so models without
  # one do not save extra function graphs.
  if functional_model.has_custom_forward_pass:
    with tf.Graph().as_default():
      forward_training, forward_training_type_spec = (
          _make_concrete_flat_output_fn(
              functools.partial(
                  functional_model.forward_pass_on_batch, training=True
              ),
              model_weights_tensor_specs,
              x_spec,
          )
      )
    m.forward_pass_on_batch_training = forward_training
    m.forward_pass_on_batch_training_type_spec = tf.Variable(
        forward_training_type_spec.SerializeToString(deterministic=True),
        trainable=False,
    )

    with tf.Graph().as_default():
      forward_inference, forward_inference_type_spec = (
          _make_concrete_flat_output_fn(
              functools.partial(
                  functional_model.forward_pass_on_batch, training=False
              ),
              model_weights_tensor_specs,
              x_spec,
          )
      )
    m.forward_pass_on_batch_inference = forward_inference
    m.forward_pass_on_batch_inference_type_spec = tf.Variable(
        forward_inference_type_spec.SerializeToString(deterministic=True),
        trainable=False,
    )

  output_tensor_specs = _deserialize_type_spec(
      m.predict_on_batch_training_type_spec, tuple
  )

  # Serialize the functional graph of loss.
  with tf.Graph().as_default():
    loss_fn, loss_type_spec = _make_concrete_flat_output_fn(
        functional_model.loss,
        output_tensor_specs,
        y_spec,
        sample_weight=None,
    )

  m.loss = loss_fn
  m.loss_type_spec = tf.Variable(
      loss_type_spec.SerializeToString(deterministic=True),
      trainable=False,
  )

  # Serialize TFF values as string variables that contain the serialized
  # protos from the computation or the type.
  m.serialized_input_spec = tf.Variable(
      tensorflow_types.to_type(functional_model.input_spec)
      .to_proto()
      .SerializeToString(deterministic=True),
      trainable=False,
  )

  # Serialize the functional graph of initialize_metrics_state.
  with tf.Graph().as_default():
    initialize_metrics_state_fn, initialize_metrics_state_type_spec = (
        _make_concrete_flat_output_fn(
            functional_model.initialize_metrics_state,
        )
    )

  m.initialize_metrics_state = initialize_metrics_state_fn
  m.initialize_metrics_state_type_spec = tf.Variable(
      initialize_metrics_state_type_spec.SerializeToString(deterministic=True),
      trainable=False,
  )

  initialize_metrics_state_tensor_specs = _deserialize_type_spec(
      m.initialize_metrics_state_type_spec, collections.OrderedDict
  )

  # Serialize the functional graph of update_metrics_state.
  loss_tensor_specs = _deserialize_type_spec(m.loss_type_spec, tuple)
  with tf.Graph().as_default():
    update_metrics_state_fn, update_metrics_state_type_spec = (
        _make_concrete_flat_output_fn(
            functional_model.update_metrics_state,
            initialize_metrics_state_tensor_specs,
            y_spec,
            functional.BatchOutput(
                loss=loss_tensor_specs,
                predictions=output_tensor_specs,
                num_examples=tf.TensorSpec(shape=(), dtype=tf.int32),
            ),
            sample_weight=None,
        )
    )

  m.update_metrics_state = update_metrics_state_fn
  m.update_metrics_state_type_spec = tf.Variable(
      update_metrics_state_type_spec.SerializeToString(deterministic=True),
      trainable=False,
  )

  # Serialize the functional graph of finalize_metrics.
  with tf.Graph().as_default():
    finalize_metrics_fn, finalize_metrics_type_spec = (
        _make_concrete_flat_output_fn(
            functional_model.finalize_metrics,
            initialize_metrics_state_tensor_specs,
        )
    )

  m.finalize_metrics = finalize_metrics_fn
  m.finalize_metrics_type_spec = tf.Variable(
      finalize_metrics_type_spec.SerializeToString(deterministic=True),
      trainable=False,
  )

  # Save everything
  _save_tensorflow_module(m, path)


class _LoadedFunctionalModel(functional.FunctionalModel):
  """Creates a `FunctionalModel` from a loaded SavedModel."""

  def __init__(self, loaded_module):
    self._loaded_module = loaded_module
    self._input_spec = tf.nest.map_structure(
        lambda t: tf.TensorSpec(dtype=t.dtype, shape=t.shape),
        _deserialize_type_spec(loaded_module.serialized_input_spec),
    )

    self._initial_weights = tf.nest.map_structure(
        lambda x: x.numpy(), loaded_module()
    )

    def unflatten_predict_on_batch_fn(
        flat_predict_on_batch, serialized_result_type_variable
    ):
      result_tensor_specs = _deserialize_type_spec(
          serialized_result_type_variable, tuple
      )

      def predict_on_batch(model_weights, x):
        result = flat_predict_on_batch(model_weights, x)
        if tf.is_tensor(result):
          return result
        return tf.nest.pack_sequence_as(result_tensor_specs, result)

      return predict_on_batch

    self._predict_on_batch_training = unflatten_predict_on_batch_fn(
        loaded_module.predict_on_batch_training,
        loaded_module.predict_on_batch_training_type_spec,
    )
    self._predict_on_batch_inference = unflatten_predict_on_batch_fn(
        loaded_module.predict_on_batch_inference,
        loaded_module.predict_on_batch_inference_type_spec,
    )

    def unflatten_forward_pass_on_batch_fn(
        flat_forward_pass_on_batch, serialized_result_type_variable
    ):
      result_tensor_specs = _deserialize_type_spec(
          serialized_result_type_variable, tuple
      )
      pack_structure = (result_tensor_specs[0], self._initial_weights[1])

      def forward_pass_on_batch(model_weights, x):
        result = flat_forward_pass_on_batch(model_weights, x)
        return tf.nest.pack_sequence_as(pack_structure, result)

      return forward_pass_on_batch

    if hasattr(loaded_module, 'forward_pass_on_batch_training'):
      self._forward_pass_on_batch_training = unflatten_forward_pass_on_batch_fn(
          loaded_module.forward_pass_on_batch_training,
          loaded_module.forward_pass_on_batch_training_type_spec,
      )
      self._forward_pass_on_batch_inference = (
          unflatten_forward_pass_on_batch_fn(
              loaded_module.forward_pass_on_batch_inference,
              loaded_module.forward_pass_on_batch_inference_type_spec,
          )
      )
    else:
      self._forward_pass_on_batch_training = None
      self._forward_pass_on_batch_inference = None

    def unflattern_loss_fn(flat_loss, serialized_result_type_variable):
      result_tensor_specs = _deserialize_type_spec(
          serialized_result_type_variable, float
      )

      def loss(output, label, sample_weight=None):
        result = flat_loss(output, label, sample_weight=sample_weight)
        if tf.is_tensor(result):
          return result
        return tf.nest.pack_sequence_as(result_tensor_specs, result)

      return loss

    self._loss_fn = unflattern_loss_fn(
        loaded_module.loss, loaded_module.loss_type_spec
    )

    def unflattern_initialize_metrics_state_fn(
        flat_initialize_metrics_state, serialized_result_type_variable
    ):
      result_tensor_specs = _deserialize_type_spec(
          serialized_result_type_variable, collections.OrderedDict
      )

      def initialize_metrics_state():
        result = flat_initialize_metrics_state()
        return tf.nest.pack_sequence_as(result_tensor_specs, result)

      return initialize_metrics_state

    self._initialize_metrics_state = unflattern_initialize_metrics_state_fn(
        loaded_module.initialize_metrics_state,
        loaded_module.initialize_metrics_state_type_spec,
    )

    def unflattern_update_metrics_state_fn(
        flat_update_metrics_state, serialized_result_type_variable
    ):
      result_tensor_specs = _deserialize_type_spec(
          serialized_result_type_variable, collections.OrderedDict
      )

      def update_metrics_state(state, labels, batch_output, sample_weight=None):
        result = flat_update_metrics_state(
            state, labels, batch_output, sample_weight=sample_weight
        )
        return tf.nest.pack_sequence_as(result_tensor_specs, result)

      return update_metrics_state

    self._update_metrics_state = unflattern_update_metrics_state_fn(
        loaded_module.update_metrics_state,
        loaded_module.update_metrics_state_type_spec,
    )

    def unflattern_finalize_metrics_fn(
        flat_finalize_metrics, serialized_result_type_variable
    ):
      result_tensor_specs = _deserialize_type_spec(
          serialized_result_type_variable, collections.OrderedDict
      )

      def finalize_metrics(state):
        result = flat_finalize_metrics(state)
        return tf.nest.pack_sequence_as(result_tensor_specs, result)

      return finalize_metrics

    self._finalize_metrics = unflattern_finalize_metrics_fn(
        loaded_module.finalize_metrics,
        loaded_module.finalize_metrics_type_spec,
    )

  @property
  def initial_weights(self):
    return self._initial_weights

  @property
  def has_custom_forward_pass(self) -> bool:
    """Returns `True` if the SavedModel serialized custom forward-pass graphs."""
    return self._forward_pass_on_batch_training is not None

  def predict_on_batch(self, model_weights, x, training=True):
    """Returns tensor(s) interpretable by the loss function."""
    if training:
      return self._predict_on_batch_training(model_weights=model_weights, x=x)
    else:
      return self._predict_on_batch_inference(model_weights=model_weights, x=x)

  def forward_pass_on_batch(
      self,
      model_weights: functional.ModelWeights,
      x: Any,
      training: bool = True,
  ) -> tuple[Any, Any]:
    """Returns `(predictions, updated_non_trainable_weights)` for batch `x`."""
    if training:
      if self._forward_pass_on_batch_training is not None:
        return self._forward_pass_on_batch_training(
            model_weights=model_weights, x=x
        )
    else:
      if self._forward_pass_on_batch_inference is not None:
        return self._forward_pass_on_batch_inference(
            model_weights=model_weights, x=x
        )
    return (
        self.predict_on_batch(
            model_weights=model_weights, x=x, training=training
        ),
        model_weights[1],
    )

  @property
  def input_spec(self):
    return self._input_spec


def load_functional_model(path: str) -> functional.FunctionalModel:
  """Deserializes a TensorFlow SavedModel at `path` to a functional model.

  Args:
    path: The `str` path pointing to a SavedModel.

  Returns:
    A `tff.learning.models.FunctionalModel`.
  """
  py_typecheck.check_type(path, str)
  if not path:
    raise ValueError(
        '`path` must be a non-empty string, cannot deserialize '
        'models without an output path.'
    )
  return _LoadedFunctionalModel(tf.saved_model.load(path))
