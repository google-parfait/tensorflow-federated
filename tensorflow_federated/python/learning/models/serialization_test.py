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

import collections
import functools

from absl.testing import parameterized
import federated_language
import keras
import numpy as np
import tensorflow as tf

from tensorflow_federated.python.core.backends.native import cpp_execution_contexts
from tensorflow_federated.python.core.environments.tensorflow_frontend import tensorflow_computation
from tensorflow_federated.python.learning.metrics import counters
from tensorflow_federated.python.learning.models import functional
from tensorflow_federated.python.learning.models import serialization
from tensorflow_federated.python.learning.models import test_models

# Convenience aliases.
TensorType = federated_language.TensorType
StructType = federated_language.StructType
StructWithPythonType = federated_language.StructWithPythonType


class FlattenTest(tf.test.TestCase, parameterized.TestCase):

  @parameterized.named_parameters(
      ('no_arg_empty_result', lambda: (), (), {}, StructType([])),
      ('no_arg_tensor_result', lambda: 1.0, (), {}, TensorType(np.float32)),
      (
          'no_arg_list_result',
          lambda: [1.0, 2],
          (),
          {},
          StructWithPythonType(
              [TensorType(np.float32), TensorType(np.int32)], list
          ),
      ),
      (
          'no_arg_tuple_result',
          lambda: (2, 1.0),
          (),
          {},
          StructWithPythonType(
              [TensorType(np.int32), TensorType(np.float32)], tuple
          ),
      ),
      (
          'no_arg_odict_result',
          lambda: collections.OrderedDict(a='abc', b=0),
          (),
          {},
          StructWithPythonType(
              [('a', TensorType(np.str_)), ('b', TensorType(np.int32))],
              collections.OrderedDict,
          ),
      ),
      (
          'no_arg_nested_result',
          lambda: collections.OrderedDict(a='abc', b=(0, 2)),
          (),
          {},
          StructWithPythonType(
              [
                  ('a', TensorType(np.str_)),
                  (
                      'b',
                      StructWithPythonType(
                          [TensorType(np.int32), TensorType(np.int32)], tuple
                      ),
                  ),
              ],
              collections.OrderedDict,
          ),
      ),
      (
          'identity_tensor',
          lambda x: x,
          (tf.TensorSpec([], tf.int32),),
          {},
          TensorType(np.int32),
      ),
      (
          'identity_tuple',
          lambda *args: args,
          (tf.TensorSpec([], tf.int32), tf.TensorSpec([], tf.float32)),
          {},
          StructWithPythonType(
              [TensorType(np.int32), TensorType(np.float32)], tuple
          ),
      ),
      (
          'identity_list',
          lambda *args: args,
          [tf.TensorSpec([], tf.int32), tf.TensorSpec([], tf.float32)],
          {},
          StructWithPythonType(
              [TensorType(np.int32), TensorType(np.float32)], list
          ),
      ),
      (
          'identity_odict',
          lambda *args, **kwargs: collections.OrderedDict(**kwargs),
          (),
          {
              'a': tf.TensorSpec([], tf.int32),
              'b': tf.TensorSpec([], tf.float32),
          },
          StructWithPythonType(
              [('a', TensorType(np.int32)), ('b', TensorType(np.float32))],
              collections.OrderedDict,
          ),
      ),
      (
          'identity_partial',
          functools.partial(lambda x: x, 1),
          (),
          {},
          TensorType(np.int32),
      ),
  )
  def test_flatten_tf_function(self, fn, args, kwargs, expected_type_spec):
    concrete_fn, type_spec = serialization._make_concrete_flat_output_fn(
        tf.function(fn), *args, **kwargs
    )
    # The TensorFlow ConcreteFunction type is not exported, so we compare by the
    # name here.
    self.assertEqual(type(concrete_fn).__name__, 'ConcreteFunction')
    self.assertProtoEquals(
        type_spec,
        expected_type_spec.to_proto(),
    )


def preprocess(ds):
  def generate_example(i, t):
    del t  # Unused.
    features = tf.random.stateless_uniform(shape=[3], seed=(0, i))
    label = (
        tf.expand_dims(
            tf.reduce_sum(features * tf.constant([1.0, 2.0, 3.0])), axis=-1
        )
        + 5.0
    )
    return (features, label)

  return ds.map(generate_example).batch(5, drop_remainder=True)


def get_dataset():
  return preprocess(tf.data.Dataset.range(15).enumerate())


@tf.function
def get_example_batch(dataset):
  return next(iter(dataset))


def create_test_functional_model(input_spec):
  del input_spec  # Unused.
  return test_models.build_functional_linear_regression(feature_dim=3)


def create_test_keras_functional_model(input_spec):
  keras_model = keras.Sequential([
      keras.layers.InputLayer(shape=[3]),
      keras.layers.Dense(
          1, kernel_initializer='zeros', bias_initializer='zeros'
      ),
  ])

  def _metrics_constructor():
    return collections.OrderedDict({
        'loss': keras.metrics.MeanSquaredError(),
        'num_examples': counters.NumExamplesCounter(),
    })

  return functional.functional_model_from_keras(
      keras_model,
      loss_fn=keras.losses.MeanSquaredError(),
      input_spec=input_spec,
      metrics_constructor=_metrics_constructor,
  )


class FunctionalModelTest(tf.test.TestCase, parameterized.TestCase):

  @parameterized.named_parameters(
      ('tf_function', create_test_functional_model),
      ('keras_model', create_test_keras_functional_model),
  )
  def test_functional_predict_on_batch(self, model_fn):
    dataset = get_dataset()
    functional_model = model_fn(input_spec=dataset.element_spec)

    # The wrapped keras model can only be used inside a
    # `tensorflow_computation.tf_computation`.
    @tensorflow_computation.tf_computation
    def _predict_on_batch(dataset, model_weights):
      example_batch = get_example_batch(dataset)
      return functional_model.predict_on_batch(model_weights, example_batch[0])

    self.assertAllClose(
        _predict_on_batch(dataset, functional_model.initial_weights),
        [[0.0]] * 5,
    )

  @parameterized.named_parameters(
      ('tf_function', create_test_functional_model),
      ('keras_model', create_test_keras_functional_model),
  )
  def test_save_functional_model(self, model_fn):
    dataset = get_dataset()
    functional_model = model_fn(input_spec=dataset.element_spec)
    path = self.get_temp_dir()
    serialization.save_functional_model(functional_model, path)

  @parameterized.named_parameters(
      ('tf_function', create_test_functional_model),
      ('keras_model', create_test_keras_functional_model),
  )
  def test_save_functional_model_with_input_spec_map(self, model_fn):
    dataset = get_dataset()
    input_spec = dataset.element_spec
    # Turn the input spec into a map.
    input_spec = {'x': input_spec[0], 'y': input_spec[1]}
    functional_model = model_fn(input_spec=input_spec)
    path = self.get_temp_dir()
    serialization.save_functional_model(functional_model, path)

  # TODO: b/261852229 - move this test model to `test_save_functional_model`
  # above once FunctionalModel serialization is fixed to not back constant
  # tensors into the initialization graph.
  def test_save_too_large_functional_model_fails(self):
    @tf.function
    def predict_on_batch(model_weights, x, training=True):
      del model_weights  # Unused.
      del x  # Unused.
      del training  # Unused.
      return tf.ones([1])

    def loss(output, label, sample_weight=None):
      del output  # Unused.
      del label  # Unused.
      del sample_weight  # Unused.
      return 0.0

    # Test functional model whose weights are too big to seralize as a single
    # proto.
    functional_model = functional.FunctionalModel(
        initial_weights=(
            (
                np.zeros(shape=[20_000, 10_000], dtype=np.float32),
                np.zeros(shape=[20_000, 10_000], dtype=np.float32),
                np.zeros(shape=[20_000, 10_000], dtype=np.float32),
            ),
            (),
        ),
        predict_on_batch_fn=predict_on_batch,
        loss_fn=loss,
        input_spec=(tf.TensorSpec(shape=[]), tf.TensorSpec(shape=[])),
    )
    path = self.get_temp_dir()
    serialization.save_functional_model(functional_model, path)

  def _save_and_load_functional_model(self, model_fn, dataset):
    functional_model = model_fn(input_spec=dataset.element_spec)
    path = self.get_temp_dir()
    serialization.save_functional_model(functional_model, path)
    loaded_model = serialization.load_functional_model(path)
    return loaded_model

  def test_save_and_load_functional_model_tf_function(self):
    dataset = get_dataset()
    loaded_model = self._save_and_load_functional_model(
        create_test_functional_model, dataset
    )
    model_weights = loaded_model.initial_weights
    example_batch = next(iter(dataset))

    self.assertAllClose(
        loaded_model.predict_on_batch(
            model_weights=model_weights, x=example_batch[0]
        ),
        [[0.0]] * 5,
    )

    # Loss should be mean square error
    expected_loss = tf.math.reduce_mean(tf.math.pow(example_batch[1], 2.0))

    self.assertAllClose(
        loaded_model.loss(
            output=tf.convert_to_tensor([[0.0]] * 5), label=example_batch[1]
        ),
        expected_loss,
    )

    initial_state = loaded_model.initialize_metrics_state()
    self.assertIsInstance(initial_state, collections.OrderedDict)
    self.assertAllClose(initial_state, {'loss': 0.0, 'num_examples': 0})
    updated_state = loaded_model.update_metrics_state(
        initial_state,
        example_batch[1],
        functional.BatchOutput(
            loss=expected_loss,
            predictions=tf.convert_to_tensor([[0.0]] * 5),
            num_examples=tf.constant(5),
        ),
    )
    self.assertIsInstance(updated_state, collections.OrderedDict)
    self.assertAllClose(
        updated_state, {'loss': expected_loss * 5, 'num_examples': 5}
    )
    final_state = loaded_model.finalize_metrics(updated_state)
    self.assertIsInstance(final_state, collections.OrderedDict)
    self.assertAllClose(final_state, {'loss': expected_loss, 'num_examples': 5})

  def test_save_and_load_functional_model_keras_model(self):
    dataset = get_dataset()
    loaded_model = self._save_and_load_functional_model(
        create_test_keras_functional_model, dataset
    )
    model_weights = loaded_model.initial_weights
    example_batch = next(iter(dataset))

    self.assertAllClose(
        loaded_model.predict_on_batch(
            model_weights=model_weights, x=example_batch[0]
        ),
        [[0.0]] * 5,
    )

    # Loss should be mean square error
    expected_loss = tf.math.reduce_mean(tf.math.pow(example_batch[1], 2.0))

    self.assertAllClose(
        loaded_model.loss(
            output=tf.convert_to_tensor([[0.0]] * 5), label=example_batch[1]
        ),
        expected_loss,
    )

    initial_state = loaded_model.initialize_metrics_state()
    self.assertIsInstance(initial_state, collections.OrderedDict)
    self.assertAllClose(
        initial_state, {'loss': (0.0, 0.0), 'num_examples': (0,)}
    )
    updated_state = loaded_model.update_metrics_state(
        initial_state,
        example_batch[1],
        functional.BatchOutput(
            loss=expected_loss,
            predictions=tf.convert_to_tensor([[0.0]] * 5),
            num_examples=tf.constant(5),
        ),
    )
    self.assertIsInstance(updated_state, collections.OrderedDict)
    self.assertAllClose(
        updated_state, {'loss': (expected_loss * 5, 5.0), 'num_examples': (5,)}
    )
    final_state = loaded_model.finalize_metrics(updated_state)
    self.assertIsInstance(final_state, collections.OrderedDict)
    self.assertAllClose(final_state, {'loss': expected_loss, 'num_examples': 5})

  @parameterized.named_parameters(
      ('tf_function', create_test_functional_model),
      ('keras_model', create_test_keras_functional_model),
  )
  def test_initial_model_weights_before_after_save(self, model_fn):
    dataset = get_dataset()
    functional_model = model_fn(input_spec=dataset.element_spec)
    model_weights1 = functional_model.initial_weights
    path = self.get_temp_dir()
    serialization.save_functional_model(functional_model, path)
    loaded_model = serialization.load_functional_model(path)
    model_weights2 = loaded_model.initial_weights
    self.assertAllClose(model_weights1, model_weights2)

  def test_save_and_load_functional_model_without_custom_forward_pass(self):
    dataset = get_dataset()
    functional_model = create_test_functional_model(
        input_spec=dataset.element_spec
    )
    self.assertFalse(functional_model.has_custom_forward_pass)
    path = self.get_temp_dir()
    serialization.save_functional_model(functional_model, path)
    raw_loaded = tf.saved_model.load(path)
    self.assertFalse(hasattr(raw_loaded, 'forward_pass_on_batch_training'))

    loaded_model = serialization.load_functional_model(path)
    self.assertFalse(loaded_model.has_custom_forward_pass)
    example_batch = next(iter(dataset))
    for training in [True, False]:
      predictions, updated_non_trainable = loaded_model.forward_pass_on_batch(
          model_weights=loaded_model.initial_weights,
          x=example_batch[0],
          training=training,
      )
      self.assertAllClose(predictions, [[0.0]] * 5)
      self.assertEmpty(updated_non_trainable)

  def test_save_and_load_keras_3_dropout_model_advances_seed(self):
    feature_dim = 8
    batch_size = 16
    dropout_rate = 0.5
    dropout_seed = 42
    input_spec = (
        tf.TensorSpec(shape=[None, feature_dim], dtype=tf.float32),
        tf.TensorSpec(shape=[None, 1], dtype=tf.float32),
    )
    keras_model = keras.Sequential([
        keras.layers.InputLayer(shape=[feature_dim]),
        keras.layers.Dropout(dropout_rate, seed=dropout_seed),
        keras.layers.Dense(
            1, kernel_initializer='ones', bias_initializer='zeros'
        ),
    ])
    functional_model = functional.functional_model_from_keras(
        keras_model,
        loss_fn=keras.losses.MeanSquaredError(),
        input_spec=input_spec,
    )
    path = self.get_temp_dir()
    serialization.save_functional_model(functional_model, path)
    loaded_model = serialization.load_functional_model(path)
    self.assertTrue(loaded_model.has_custom_forward_pass)

    ones_batch = tf.ones([batch_size, feature_dim], dtype=tf.float32)
    orig_preds_1, orig_nt_1 = functional_model.forward_pass_on_batch(
        functional_model.initial_weights, ones_batch, training=True
    )
    orig_preds_2, orig_nt_2 = functional_model.forward_pass_on_batch(
        (functional_model.initial_weights[0], orig_nt_1),
        ones_batch,
        training=True,
    )

    loaded_preds_1, loaded_nt_1 = loaded_model.forward_pass_on_batch(
        loaded_model.initial_weights, ones_batch, training=True
    )
    loaded_preds_2, loaded_nt_2 = loaded_model.forward_pass_on_batch(
        (loaded_model.initial_weights[0], loaded_nt_1),
        ones_batch,
        training=True,
    )

    self.assertAllClose(loaded_preds_1, orig_preds_1)
    self.assertAllClose(loaded_preds_2, orig_preds_2)
    self.assertAllEqual(loaded_nt_1[0], orig_nt_1[0])
    self.assertAllEqual(loaded_nt_2[0], orig_nt_2[0])
    self.assertNotAllClose(loaded_preds_1, loaded_preds_2)

    _, eval_nt = loaded_model.forward_pass_on_batch(
        (loaded_model.initial_weights[0], loaded_nt_2),
        ones_batch,
        training=False,
    )
    self.assertAllEqual(eval_nt[0], loaded_nt_2[0])

    # Also verify `loaded_model.forward_pass_on_batch` inside a
    # `@tff.tensorflow.computation`.
    @tensorflow_computation.tf_computation
    def _run_two_training_batches():
      batch_x = tf.ones([batch_size, feature_dim], dtype=tf.float32)
      preds_1, nt_1 = loaded_model.forward_pass_on_batch(
          loaded_model.initial_weights, batch_x, training=True
      )
      preds_2, _ = loaded_model.forward_pass_on_batch(
          (loaded_model.initial_weights[0], nt_1), batch_x, training=True
      )
      return preds_1, preds_2

    comp_preds_1, comp_preds_2 = _run_two_training_batches()
    self.assertAllClose(comp_preds_1, orig_preds_1)
    self.assertAllClose(comp_preds_2, orig_preds_2)


if __name__ == '__main__':
  cpp_execution_contexts.set_sync_local_cpp_execution_context()
  tf.test.main()
