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

from absl.testing import absltest
from absl.testing import parameterized
import federated_language
import keras
import numpy as np
import tensorflow as tf

from tensorflow_federated.python.common_libs import structure
from tensorflow_federated.python.learning.models import functional
from tensorflow_federated.python.learning.models import model_weights
from tensorflow_federated.python.learning.models import test_models


def _create_test_keras_model() -> keras.Model:
  return keras.Sequential([
      keras.layers.InputLayer(shape=[3]),
      keras.layers.Dense(1),
  ])


class WeightsTypeFromModelTest(absltest.TestCase):

  def test_fails_not_callable_or_model(self):
    class _CallableModule(tf.Module):

      def __call__(self):
        raise AssertionError('Should not be invoked.')

    with self.assertRaises(TypeError):
      model_weights.weights_type_from_model(0)
    with self.assertRaises(TypeError):
      model_weights.weights_type_from_model(lambda: 0)
    with self.assertRaises(TypeError):
      model_weights.weights_type_from_model(_CallableModule())
    if not issubclass(tf.keras.Model, keras.Model):
      tf_keras_model = tf.keras.Sequential([
          tf.keras.layers.InputLayer(input_shape=[3]),
          tf.keras.layers.Dense(1),
      ])
      with self.assertRaises(TypeError):
        model_weights.weights_type_from_model(tf_keras_model)
      with self.assertRaises(TypeError):
        model_weights.weights_type_from_model(lambda: tf_keras_model)

  def test_returns_model_weights_for_functional_model_callable(self):
    weights_type = model_weights.weights_type_from_model(
        lambda: test_models.build_functional_linear_regression(feature_dim=3)
    )
    self.assertEqual(
        federated_language.StructWithPythonType(
            [
                (
                    'trainable',
                    federated_language.StructWithPythonType(
                        [
                            federated_language.TensorType(np.float32, [3, 1]),
                            federated_language.TensorType(np.float32, [1]),
                        ],
                        tuple,
                    ),
                ),
                (
                    'non_trainable',
                    federated_language.StructWithPythonType([], tuple),
                ),
            ],
            model_weights.ModelWeights,
        ),
        weights_type,
    )

  def test_returns_model_weights_for_keras_callable_with_non_trainable(self):
    def _create_model_with_non_trainable():
      frozen_dense = keras.layers.Dense(1, use_bias=False, trainable=False)
      return keras.Sequential([
          keras.layers.InputLayer(shape=[3]),
          keras.layers.Dropout(0.5, seed=42),
          frozen_dense,
      ])

    weights_type = model_weights.weights_type_from_model(
        _create_model_with_non_trainable
    )
    self.assertEqual(
        federated_language.StructWithPythonType(
            [
                (
                    'trainable',
                    federated_language.StructWithPythonType([], list),
                ),
                (
                    'non_trainable',
                    federated_language.StructWithPythonType(
                        [
                            federated_language.TensorType(np.int64, [2]),
                            federated_language.TensorType(np.float32, [3, 1]),
                        ],
                        list,
                    ),
                ),
            ],
            model_weights.ModelWeights,
        ),
        weights_type,
    )

  def test_returns_model_weights_for_keras_model(self):
    model = _create_test_keras_model()
    weights_type = model_weights.weights_type_from_model(model)
    self.assertEqual(
        federated_language.StructWithPythonType(
            [
                (
                    'trainable',
                    federated_language.StructWithPythonType(
                        [
                            federated_language.TensorType(np.float32, [3, 1]),
                            federated_language.TensorType(np.float32, [1]),
                        ],
                        list,
                    ),
                ),
                (
                    'non_trainable',
                    federated_language.StructWithPythonType([], list),
                ),
            ],
            model_weights.ModelWeights,
        ),
        weights_type,
    )

  def test_returns_model_weights_for_keras_model_callable(self):
    weights_type = model_weights.weights_type_from_model(
        _create_test_keras_model
    )
    self.assertEqual(
        federated_language.StructWithPythonType(
            [
                (
                    'trainable',
                    federated_language.StructWithPythonType(
                        [
                            federated_language.TensorType(np.float32, [3, 1]),
                            federated_language.TensorType(np.float32, [1]),
                        ],
                        list,
                    ),
                ),
                (
                    'non_trainable',
                    federated_language.StructWithPythonType([], list),
                ),
            ],
            model_weights.ModelWeights,
        ),
        weights_type,
    )

  def test_returns_model_weights_for_functional_model(self):
    model = test_models.build_functional_linear_regression(feature_dim=3)
    weights_type = model_weights.weights_type_from_model(model)
    self.assertEqual(
        federated_language.StructWithPythonType(
            [
                (
                    'trainable',
                    federated_language.StructWithPythonType(
                        [
                            federated_language.TensorType(np.float32, [3, 1]),
                            federated_language.TensorType(np.float32, [1]),
                        ],
                        tuple,
                    ),
                ),
                (
                    'non_trainable',
                    federated_language.StructWithPythonType([], tuple),
                ),
            ],
            model_weights.ModelWeights,
        ),
        weights_type,
    )

  def test_returns_model_weights_for_keras_model_instance(self):
    # Keras models are callable, so they must not be treated as factories.
    keras_model = keras.Sequential(
        [keras.layers.Dense(1, input_shape=(5,), use_bias=False)]
    )
    weights_type = model_weights.weights_type_from_model(keras_model)
    self.assertEqual(
        federated_language.StructWithPythonType(
            [
                (
                    'trainable',
                    federated_language.StructWithPythonType(
                        [federated_language.TensorType(np.float32, [5, 1])],
                        list,
                    ),
                ),
                (
                    'non_trainable',
                    federated_language.StructWithPythonType([], list),
                ),
            ],
            model_weights.ModelWeights,
        ),
        weights_type,
    )

  def test_returns_tensorflow_dtypes_for_python_scalar_weights(self):
    @tf.function
    def predict_on_batch_fn(weights, x, training):
      del weights, training  # Unused.
      return x

    @tf.function
    def loss_fn(output, label, sample_weight=None):
      del output, label, sample_weight  # Unused.
      return tf.constant(0.0)

    model = functional.FunctionalModel(
        initial_weights=([1.0], [2]),
        predict_on_batch_fn=predict_on_batch_fn,
        loss_fn=loss_fn,
        input_spec=(
            tf.TensorSpec([None], tf.float32),
            tf.TensorSpec([None], tf.float32),
        ),
    )
    weights_type = model_weights.weights_type_from_model(model)
    self.assertEqual(
        federated_language.StructWithPythonType(
            [
                (
                    'trainable',
                    federated_language.StructWithPythonType(
                        [federated_language.TensorType(np.float32)], list
                    ),
                ),
                (
                    'non_trainable',
                    federated_language.StructWithPythonType(
                        [federated_language.TensorType(np.int32)], list
                    ),
                ),
            ],
            model_weights.ModelWeights,
        ),
        weights_type,
    )


class FromModelTest(parameterized.TestCase, tf.test.TestCase):

  def test_returns_model_weights_for_keras(self):
    keras_model = keras.Sequential(
        [keras.layers.Dense(1, input_shape=(5,), use_bias=False)]
    )
    weights = model_weights.ModelWeights.from_model(keras_model)
    self.assertIsInstance(weights, model_weights.ModelWeights)
    self.assertLen(weights.trainable, 1)
    self.assertEmpty(weights.non_trainable)

  def test_returns_detached_tensors_with_non_trainable_variables(self):
    frozen_dense = keras.layers.Dense(
        1, use_bias=False, trainable=False, kernel_initializer='ones'
    )
    keras_model = keras.Sequential([
        keras.layers.InputLayer(shape=[3]),
        keras.layers.Dense(2, use_bias=False, kernel_initializer='zeros'),
        frozen_dense,
    ])
    weights = model_weights.ModelWeights.from_model(keras_model)
    self.assertIsInstance(weights.trainable[0], tf.Tensor)
    self.assertIsInstance(weights.non_trainable[0], tf.Tensor)
    keras_model.trainable_variables[0].assign(tf.ones([3, 2]))
    keras_model.non_trainable_variables[0].assign(tf.zeros([2, 1]))
    self.assertAllClose(weights.trainable[0], np.zeros([3, 2]))
    self.assertAllClose(weights.non_trainable[0], np.ones([2, 1]))

  def test_returns_unwrapped_variables_inside_tf_function(self):
    frozen_dense = keras.layers.Dense(
        1, use_bias=False, trainable=False, kernel_initializer='ones'
    )
    keras_model = keras.Sequential([
        keras.layers.InputLayer(shape=[3]),
        keras.layers.Dense(2, use_bias=False, kernel_initializer='zeros'),
        frozen_dense,
    ])
    captured = {}

    @tf.function
    def _extract():
      weights = model_weights.ModelWeights.from_model(keras_model)
      captured['trainable'] = weights.trainable
      captured['non_trainable'] = weights.non_trainable
      return weights.trainable[0], weights.non_trainable[0]

    trainable_val, non_trainable_val = _extract()
    self.assertIsInstance(captured['trainable'][0], tf.Variable)
    self.assertIsInstance(captured['non_trainable'][0], tf.Variable)
    self.assertAllClose(trainable_val, np.zeros([3, 2]))
    self.assertAllClose(non_trainable_val, np.ones([2, 1]))

  @parameterized.named_parameters(
      ('int', 0),
      ('callable_factory', _create_test_keras_model),
  )
  def test_rejects_non_model_inputs(self, invalid_model):
    with self.assertRaises(TypeError):
      model_weights.ModelWeights.from_model(invalid_model)

  def test_rejects_tf_keras_model(self):
    if issubclass(tf.keras.Model, keras.Model):
      self.skipTest('`tf.keras` re-exports Keras 3 in this environment.')
    tf_keras_model = tf.keras.Sequential(
        [tf.keras.layers.Dense(1, input_shape=(5,), use_bias=False)]
    )
    with self.assertRaises(TypeError):
      model_weights.ModelWeights.from_model(tf_keras_model)

  def test_returns_model_weights_for_functional_model(self):
    model = test_models.build_functional_linear_regression(feature_dim=3)
    weights = model_weights.ModelWeights.from_model(model)
    self.assertIsInstance(weights, model_weights.ModelWeights)
    self.assertAllClose(
        weights,
        model_weights.ModelWeights(
            trainable=(np.zeros([3, 1], np.float32), np.zeros([1], np.float32)),
            non_trainable=(),
        ),
    )


class AssignWeightsToTest(parameterized.TestCase, tf.test.TestCase):

  def test_weights_to_keras_model(self):
    keras_model = keras.Sequential([
        keras.layers.InputLayer(shape=[5]),
        keras.layers.Dense(units=1, use_bias=False, kernel_initializer='zeros'),
    ])
    self.assertAllEqual(keras_model.trainable_weights, [tf.zeros([5, 1])])
    model_weights.ModelWeights(
        trainable=(tf.ones([5, 1]),), non_trainable=()
    ).assign_weights_to(keras_model)
    self.assertAllEqual(keras_model.trainable_weights, [tf.ones([5, 1])])

  def test_rejects_tf_keras_model(self):
    if issubclass(tf.keras.Model, keras.Model):
      self.skipTest('`tf.keras` re-exports Keras 3 in this environment.')
    tf_keras_model = tf.keras.Sequential([
        tf.keras.layers.InputLayer(input_shape=[5]),
        tf.keras.layers.Dense(
            units=1, use_bias=False, kernel_initializer='zeros'
        ),
    ])
    with self.assertRaises(TypeError):
      model_weights.ModelWeights(
          trainable=(tf.ones([5, 1]),), non_trainable=()
      ).assign_weights_to(tf_keras_model)

  def test_weights_to_keras_3_model_with_dropout_and_non_trainable_weights(
      self,
  ):
    feature_dim = 4
    dropout_rate = 0.5
    dropout_seed = 42
    frozen_dense = keras.layers.Dense(
        units=1,
        use_bias=False,
        trainable=False,
        kernel_initializer='zeros',
    )
    keras_model = keras.Sequential([
        keras.layers.InputLayer(shape=[feature_dim]),
        keras.layers.Dropout(dropout_rate, seed=dropout_seed),
        frozen_dense,
    ])
    # `non_trainable_variables` includes both the Dropout `SeedGenerator` state
    # and the frozen Dense kernel, whereas `non_trainable_weights` includes only
    # the frozen Dense kernel.
    self.assertLen(keras_model.non_trainable_variables, 2)
    self.assertLen(keras_model.non_trainable_weights, 1)

    updated_seed = np.asarray([7, 9], dtype=np.uint32)
    updated_kernel = np.ones([feature_dim, 1], dtype=np.float32)
    model_weights.ModelWeights(
        trainable=(),
        non_trainable=(updated_seed, updated_kernel),
    ).assign_weights_to(keras_model)
    self.assertAllEqual(
        keras_model.non_trainable_variables[0].numpy(), updated_seed
    )
    self.assertAllClose(
        keras_model.non_trainable_weights[0].numpy(), updated_kernel
    )

    # Also verify compatibility with weights matching `non_trainable_weights`
    # that exclude `SeedGenerator` states.
    scaled_kernel = np.full([feature_dim, 1], 3.0, dtype=np.float32)
    model_weights.ModelWeights(
        trainable=(),
        non_trainable=(scaled_kernel,),
    ).assign_weights_to(keras_model)
    self.assertAllClose(
        keras_model.non_trainable_weights[0].numpy(), scaled_kernel
    )

  def test_weights_to_dropout_only_model_with_empty_non_trainable(self):
    keras_model = keras.Sequential([
        keras.layers.InputLayer(shape=[4]),
        keras.layers.Dropout(0.5, seed=42),
        keras.layers.Dense(1, use_bias=False, kernel_initializer='zeros'),
    ])
    self.assertLen(keras_model.non_trainable_variables, 1)
    self.assertEmpty(keras_model.non_trainable_weights)
    model_weights.ModelWeights(
        trainable=(tf.ones([4, 1]),), non_trainable=()
    ).assign_weights_to(keras_model)
    self.assertAllEqual(keras_model.trainable_weights, [tf.ones([4, 1])])

  def test_raises_on_trainable_length_mismatch(self):
    keras_model = keras.Sequential([
        keras.layers.InputLayer(shape=[5]),
        keras.layers.Dense(units=1, use_bias=False),
    ])
    with self.assertRaises(ValueError):
      model_weights.ModelWeights(
          trainable=(), non_trainable=()
      ).assign_weights_to(keras_model)

  def test_raises_on_non_trainable_length_mismatch(self):
    keras_model = keras.Sequential([
        keras.layers.InputLayer(shape=[5]),
        keras.layers.Dense(units=1, use_bias=False, trainable=False),
    ])
    with self.assertRaises(ValueError):
      model_weights.ModelWeights(
          trainable=(),
          non_trainable=(tf.ones([5, 1]), tf.ones([5, 1])),
      ).assign_weights_to(keras_model)

  def test_rejects_non_keras_model(self):
    weights = model_weights.ModelWeights(
        trainable=(tf.ones([3, 1]), tf.ones([1])), non_trainable=()
    )
    functional_model = test_models.build_functional_linear_regression(
        feature_dim=3
    )
    with self.assertRaises(TypeError):
      weights.assign_weights_to(functional_model)
    with self.assertRaises(TypeError):
      weights.assign_weights_to(0)


class ConvertVariablesToArraysTest(tf.test.TestCase):

  def test_raises_exception_in_graph_context(self):
    w = model_weights.ModelWeights(0.0, 0.0)
    with tf.Graph().as_default():
      with self.assertRaisesRegex(ValueError, 'eager'):
        w.convert_variables_to_arrays()

  def test_raises_exception_in_tf_function(self):
    @tf.function
    def a_tf_function(w):
      return w.convert_variables_to_arrays()

    w = model_weights.ModelWeights(0.0, 0.0)

    with self.assertRaisesRegex(ValueError, r'tf\.function'):
      a_tf_function(w)

  def test_raises_exception_in_tf_function_and_graph_context(self):
    @tf.function
    def a_tf_function(w):
      return w.convert_variables_to_arrays()

    w = model_weights.ModelWeights(0.0, 0.0)

    with tf.Graph().as_default():
      with self.assertRaisesRegex(ValueError, 'eager'):
        a_tf_function(w)

  def test_converts_int(self):
    w = model_weights.ModelWeights(1, 2)
    converted = w.convert_variables_to_arrays()
    self.assertIsInstance(converted.trainable, np.ndarray)
    self.assertIsInstance(converted.non_trainable, np.ndarray)
    self.assertEqual(converted.trainable, 1)
    self.assertEqual(converted.non_trainable, 2)

  def test_converts_float(self):
    w = model_weights.ModelWeights(1.0, 2.0)
    converted = w.convert_variables_to_arrays()
    self.assertIsInstance(converted.trainable, np.ndarray)
    self.assertIsInstance(converted.non_trainable, np.ndarray)
    self.assertEqual(converted.trainable, 1.0)
    self.assertEqual(converted.non_trainable, 2.0)

  def test_converts_tensor(self):
    w = model_weights.ModelWeights(tf.constant(1.0), tf.constant(2.0))
    converted = w.convert_variables_to_arrays()
    self.assertIsInstance(converted.trainable, np.ndarray)
    self.assertIsInstance(converted.non_trainable, np.ndarray)
    self.assertEqual(converted.trainable, 1.0)
    self.assertEqual(converted.non_trainable, 2.0)

  def test_converts_variable(self):
    w = model_weights.ModelWeights(tf.Variable(1.0), tf.Variable(2.0))
    converted = w.convert_variables_to_arrays()
    self.assertIsInstance(converted.trainable, np.ndarray)
    self.assertIsInstance(converted.non_trainable, np.ndarray)
    self.assertEqual(converted.trainable, 1.0)
    self.assertEqual(converted.non_trainable, 2.0)

  def test_converts_ndarray(self):
    w = model_weights.ModelWeights(np.array([1.0]), np.array([2.0, 3.0]))
    converted = w.convert_variables_to_arrays()
    self.assertIsInstance(converted.trainable, np.ndarray)
    self.assertIsInstance(converted.non_trainable, np.ndarray)
    self.assertEqual(converted.trainable, [1.0])
    self.assertAllEqual(converted.non_trainable, [2.0, 3.0])

  def test_converts_heterogeneous_types(self):
    w = model_weights.ModelWeights(
        [1, 2.0, tf.constant(3), tf.Variable(4)], [np.zeros([2, 3])]
    )
    converted = w.convert_variables_to_arrays()
    tf.nest.map_structure(
        lambda item: self.assertIsInstance(item, np.ndarray),
        converted.trainable,
    )
    tf.nest.map_structure(
        lambda item: self.assertIsInstance(item, np.ndarray),
        converted.non_trainable,
    )

  def test_converts_struct(self):
    w = model_weights.ModelWeights(
        structure.Struct.unnamed(1.0), structure.Struct.unnamed(2.0, 3.0)
    )
    converted = w.convert_variables_to_arrays()
    structure._map_structure(
        lambda item: self.assertIsInstance(item, np.ndarray),
        converted.trainable,
    )  # pylint: disable=protected-access
    structure._map_structure(
        lambda item: self.assertIsInstance(item, np.ndarray),
        converted.non_trainable,
    )  # pylint: disable=protected-access
    self.assertAllEqual(
        structure._to_elements(converted.trainable),  # pylint: disable=protected-access
        [(None, np.array([1.0]))],
    )
    self.assertAllEqual(
        structure._to_elements(converted.non_trainable),  # pylint: disable=protected-access
        [(None, np.array([2.0])), (None, np.array([3.0]))],
    )

  def test_converts_heterogeneous_struct(self):
    w = model_weights.ModelWeights(
        structure.Struct.named(
            a=1,
            b=2.0,
            c=tf.constant(3),
            d=tf.Variable(4),
            e=structure.Struct.named(nested_a=5, nested_b=6.0),
        ),
        structure.Struct.unnamed(0.0),
    )
    converted = w.convert_variables_to_arrays()
    structure._map_structure(
        lambda item: self.assertIsInstance(item, np.ndarray),
        converted.trainable,
    )  # pylint: disable=protected-access
    self.assertAllEqual(
        structure._to_elements(converted.trainable),  # pylint: disable=protected-access
        [
            ('a', 1),
            ('b', 2.0),
            ('c', 3),
            ('d', 4),
            ('e', structure.Struct.named(nested_a=5, nested_b=6.0)),
        ],
    )


if __name__ == '__main__':
  absltest.main()
