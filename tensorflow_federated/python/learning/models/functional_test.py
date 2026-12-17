# Copyright 2021, The TensorFlow Federated Authors.  #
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
import itertools
from typing import Any, Optional

import keras
import numpy as np
import tensorflow as tf

from tensorflow_federated.python.core.backends.native import cpp_execution_contexts
from tensorflow_federated.python.learning.metrics import types
from tensorflow_federated.python.learning.models import functional


def initial_weights():
  """Returns lists of trainable variables and non-trainable variables."""
  trainable_variables = (
      np.asarray([[0.0, 0.0, 0.0]], dtype=np.float32),
      np.asarray([0.0], dtype=np.float32),
  )
  non_trainable_variables = ()
  return (trainable_variables, non_trainable_variables)


@tf.function
def predict_on_batch(model_weights, x, training):
  """Test predict_on_batch implementing linear regression."""
  trainable = model_weights[0]
  w, b = trainable
  # For the sake of testing, only add the bias term when training so that
  # we get different outputs.
  if training:
    return tf.matmul(x, w, transpose_b=True) + b
  else:
    return tf.matmul(x, w, transpose_b=True)


def loss(output, label, sample_weight=None) -> float:
  del sample_weight
  return tf.math.reduce_mean(tf.math.pow(output - label, 2.0))


@tf.function
def predict_on_batch_with_structure(model_weights, x, training):
  """Test predict_on_batch returning a structure."""
  trainable = model_weights[0]
  w, b = trainable
  # Return a tuple whose first element is our prediction.
  # For the sake of testing, only add the bias term when training so that
  # we get different outputs.
  if training:
    return (tf.matmul(x, w, transpose_b=True) + b, x)
  else:
    return (tf.matmul(x, w, transpose_b=True), x)


def loss_with_structure(output, label, sample_weight=None) -> float:
  del sample_weight
  predictions = output[0]  # Since we return a tuple above.
  return tf.math.reduce_mean(tf.math.pow(predictions - label, 2.0))


@tf.function
def initialize_metrics() -> types.MetricsState:
  return collections.OrderedDict(num_examples=(0.0,), accuracy=(0.0, 0.0))


@tf.function
def update_metrics_state(
    state: types.MetricsState,
    labels: Any,
    batch_output: functional.BatchOutput,
    sample_weight: Optional[Any] = None,
) -> types.MetricsState:
  del sample_weight  # Unused.
  batch_size = tf.cast(tf.shape(labels)[0], tf.float32)

  def update_accuracy(variables, labels, predictions):
    accuracy, num_examples = variables
    num_matches = tf.reduce_sum(
        tf.cast(tf.equal(labels, predictions), tf.float32)
    )
    accuracy += num_matches
    num_examples += batch_size
    return accuracy, num_examples

  new_dict = collections.OrderedDict(
      num_examples=(state['num_examples'][0] + batch_size,),
      accuracy=update_accuracy(
          state['accuracy'], labels, batch_output.predictions
      ),
  )
  return new_dict


@tf.function
def finalize_metrics(state: types.MetricsState) -> Any:
  accuracy, num_examples = state['accuracy']
  return collections.OrderedDict(
      num_examples=state['num_examples'][0],
      accuracy=tf.math.divide_no_nan(accuracy, num_examples),
  )


def create_test_keras_model(input_shape=(1,)):
  return keras.models.Sequential([
      keras.layers.InputLayer(shape=input_shape),
      keras.layers.Dense(
          1, kernel_initializer='zeros', bias_initializer='zeros'
      ),
  ])


def create_test_dataset():
  """Create a test dataset."""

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

  num_examples = 25
  return preprocess(tf.data.Dataset.range(num_examples).enumerate())


class FunctionalModelErrorsTest(tf.test.TestCase):

  def test_fail_construction_on_tf_value(self):
    dataset = create_test_dataset()
    input_spec = dataset.element_spec
    with self.assertRaisesRegex(
        functional.ValueMustNotBeTFError, 'initial_weights may not contain'
    ):
      functional.FunctionalModel(
          initial_weights=(tf.constant(1.0), ()),
          predict_on_batch_fn=predict_on_batch,
          loss_fn=loss,
          input_spec=input_spec,
      )
    with self.assertRaisesRegex(
        functional.ValueMustNotBeTFError, 'initial_weights may not contain'
    ):
      functional.FunctionalModel(
          initial_weights=(tf.Variable(1.0), ()),
          predict_on_batch_fn=predict_on_batch,
          loss_fn=loss,
          input_spec=input_spec,
      )

  def test_fail_non_tf_function(self):
    dataset = create_test_dataset()
    input_spec = dataset.element_spec
    with self.assertRaisesRegex(
        functional.CallableNotTensorFlowFunctionError,
        'predict_on_batch_fn does not have a `get_concrete_function`',
    ):
      functional.FunctionalModel(
          initial_weights=(),
          predict_on_batch_fn=predict_on_batch.python_function,
          loss_fn=loss,
          input_spec=input_spec,
      )
    with self.assertRaisesRegex(
        functional.CallableNotTensorFlowFunctionError,
        'forward_pass_on_batch_fn does not have a `get_concrete_function`',
    ):
      functional.FunctionalModel(
          initial_weights=initial_weights(),
          predict_on_batch_fn=predict_on_batch,
          forward_pass_on_batch_fn=lambda weights, x, training: (
              predict_on_batch(weights, x, training),
              weights[1],
          ),
          loss_fn=loss,
          input_spec=input_spec,
      )

  def test_fail_missing_predict_and_forward_pass(self):
    dataset = create_test_dataset()
    input_spec = dataset.element_spec
    with self.assertRaisesRegex(
        ValueError,
        'At least one of `predict_on_batch_fn` or `forward_pass_on_batch_fn`',
    ):
      functional.FunctionalModel(
          initial_weights=initial_weights(),
          loss_fn=loss,
          input_spec=input_spec,
      )


class FunctionalModelTest(tf.test.TestCase):

  def test_predict_on_batch(self):
    dataset = create_test_dataset()
    example_batch = next(iter(dataset))
    input_spec = dataset.element_spec
    functional_model = functional.FunctionalModel(
        initial_weights=initial_weights(),
        predict_on_batch_fn=predict_on_batch,
        loss_fn=loss,
        input_spec=input_spec,
    )
    self.assertFalse(functional_model.has_custom_forward_pass)
    self.assertAllClose(
        functional_model.predict_on_batch(
            functional_model.initial_weights, example_batch[0]
        ),
        [[0.0]] * 5,
    )
    predictions, updated_non_trainable = functional_model.forward_pass_on_batch(
        functional_model.initial_weights, example_batch[0]
    )
    self.assertAllClose(predictions, [[0.0]] * 5)
    self.assertEmpty(updated_non_trainable)

  def test_forward_pass_on_batch_custom(self):
    dataset = create_test_dataset()
    example_batch = next(iter(dataset))
    input_spec = dataset.element_spec
    trainable_vars, _ = initial_weights()
    weights_with_counter = (trainable_vars, (np.int32(0),))

    @tf.function
    def forward_pass_with_counter(model_weights, x, training):
      preds = predict_on_batch(model_weights, x, training)
      (step,) = model_weights[1]
      if training:
        next_step = step + 1
      else:
        next_step = step
      return preds, (next_step,)

    functional_model = functional.FunctionalModel(
        initial_weights=weights_with_counter,
        forward_pass_on_batch_fn=forward_pass_with_counter,
        loss_fn=loss,
        input_spec=input_spec,
    )
    self.assertTrue(functional_model.has_custom_forward_pass)
    self.assertAllClose(
        functional_model.predict_on_batch(
            functional_model.initial_weights, example_batch[0], training=True
        ),
        [[0.0]] * 5,
    )
    preds_train, updated_train = functional_model.forward_pass_on_batch(
        functional_model.initial_weights, example_batch[0], training=True
    )
    self.assertAllClose(preds_train, [[0.0]] * 5)
    self.assertAllEqual(updated_train, (1,))
    preds_eval, updated_eval = functional_model.forward_pass_on_batch(
        (trainable_vars, updated_train), example_batch[0], training=False
    )
    self.assertAllClose(preds_eval, [[0.0]] * 5)
    self.assertAllEqual(updated_eval, (1,))

  def test_loss(self):
    dataset = create_test_dataset()
    example_batch = next(iter(dataset))
    input_spec = dataset.element_spec
    functional_model = functional.FunctionalModel(
        initial_weights=initial_weights(),
        predict_on_batch_fn=predict_on_batch,
        loss_fn=loss,
        input_spec=input_spec,
    )
    batch_output = functional_model.predict_on_batch(
        functional_model.initial_weights, example_batch[0]
    )
    batch_loss = functional_model.loss(batch_output, example_batch[1])
    self.assertAllClose(batch_loss, 74.250, rtol=1e-03, atol=1e-03)

  def test_predict_on_batch_with_structure(self):
    dataset = create_test_dataset()
    example_batch = next(iter(dataset))
    input_spec = dataset.element_spec
    functional_model = functional.FunctionalModel(
        initial_weights=initial_weights(),
        predict_on_batch_fn=predict_on_batch_with_structure,
        loss_fn=loss_with_structure,
        input_spec=input_spec,
    )
    self.assertAllClose(
        functional_model.predict_on_batch(
            functional_model.initial_weights, example_batch[0]
        ),
        ([[0.0]] * 5, example_batch[0]),  # our test returns predictions and x
    )

  def test_loss_with_structure(self):
    dataset = create_test_dataset()
    example_batch = next(iter(dataset))
    input_spec = dataset.element_spec
    functional_model = functional.FunctionalModel(
        initial_weights=initial_weights(),
        predict_on_batch_fn=predict_on_batch_with_structure,
        loss_fn=loss_with_structure,
        input_spec=input_spec,
    )
    batch_output = functional_model.predict_on_batch(
        functional_model.initial_weights, example_batch[0]
    )
    batch_loss = functional_model.loss(batch_output, example_batch[1])
    self.assertAllClose(batch_loss, 74.250, rtol=1e-03, atol=1e-03)

  def test_metrics_eager(self):
    dataset = create_test_dataset()
    input_spec = dataset.element_spec
    functional_model = functional.FunctionalModel(
        initial_weights=initial_weights(),
        predict_on_batch_fn=predict_on_batch,
        loss_fn=loss,
        metrics_fns=(
            initialize_metrics,
            update_metrics_state,
            finalize_metrics,
        ),
        input_spec=input_spec,
    )
    with self.subTest('initialize'):
      state = functional_model.initialize_metrics_state()
      self.assertAllClose(
          state,
          collections.OrderedDict(num_examples=(0.0,), accuracy=(0.0, 0.0)),
      )
    with self.subTest('update'):
      batch_output = functional.BatchOutput(predictions=np.asarray([0, 1, 1]))
      labels = np.asarray([0, 0, 1])
      updated_state = functional_model.update_metrics_state(
          state, labels=labels, batch_output=batch_output
      )
      self.assertAllClose(
          updated_state,
          collections.OrderedDict(num_examples=(3.0,), accuracy=(2.0, 3.0)),
      )
    with self.subTest('finalize'):
      final_metrics = functional_model.finalize_metrics(updated_state)
      self.assertAllClose(
          final_metrics,
          collections.OrderedDict(num_examples=3.0, accuracy=2.0 / 3.0),
          msg=final_metrics,
      )

  def test_metrics_graph(self):
    dataset = create_test_dataset()
    input_spec = dataset.element_spec
    with tf.Graph().as_default() as g:
      with tf.compat.v1.Session(graph=g) as sess:
        functional_model = functional.FunctionalModel(
            initial_weights=initial_weights(),
            predict_on_batch_fn=predict_on_batch,
            loss_fn=loss,
            metrics_fns=(
                initialize_metrics,
                update_metrics_state,
                finalize_metrics,
            ),
            input_spec=input_spec,
        )
        with self.subTest('initialize'):
          initial_state = sess.run(functional_model.initialize_metrics_state())
          self.assertAllClose(
              initial_state,
              collections.OrderedDict(num_examples=(0.0,), accuracy=(0.0, 0.0)),
          )
        with self.subTest('update'):
          state_placeholder = tf.nest.map_structure(
              lambda t: tf.compat.v1.placeholder(tf.float32), initial_state
          )
          predictions = tf.compat.v1.placeholder(tf.int32)
          labels = tf.compat.v1.placeholder(tf.int32)
          updated_state = sess.run(
              fetches=functional_model.update_metrics_state(
                  state_placeholder,
                  labels=labels,
                  batch_output=functional.BatchOutput(predictions=predictions),
              ),
              feed_dict={
                  predictions: np.asarray([0, 1, 1]),
                  labels: np.asarray([0, 0, 1]),
                  **{
                      placeholder: value
                      for placeholder, value in zip(
                          tf.nest.flatten(state_placeholder),
                          tf.nest.flatten(initial_state),
                      )
                  },
              },
          )
          self.assertAllClose(
              updated_state,
              collections.OrderedDict(num_examples=(3.0,), accuracy=(2.0, 3.0)),
              msg=updated_state,
          )
        with self.subTest('finalize'):
          final_metrics = sess.run(
              fetches=functional_model.finalize_metrics(state_placeholder),
              feed_dict={
                  placeholder: value
                  for placeholder, value in zip(
                      tf.nest.flatten(state_placeholder),
                      tf.nest.flatten(updated_state),
                  )
              },
          )
          self.assertAllClose(
              final_metrics,
              collections.OrderedDict(num_examples=3.0, accuracy=2.0 / 3.0),
              msg=final_metrics,
          )

  def test_functional_model_converges(self):
    dataset = create_test_dataset()
    input_spec = dataset.element_spec
    functional_model = functional.FunctionalModel(
        initial_weights=initial_weights(),
        predict_on_batch_fn=predict_on_batch,
        loss_fn=loss,
        input_spec=input_spec,
    )
    optimizer = keras.optimizers.SGD(learning_rate=0.05)
    variables = tf.nest.map_structure(
        tf.Variable, functional_model.initial_weights
    )
    trainable = variables[0]
    loss_value = None
    num_epochs = 50
    for batch in dataset.repeat(num_epochs):
      with tf.GradientTape() as tape:
        batch_output = functional_model.predict_on_batch(
            model_weights=variables, x=batch[0], training=True
        )
        batch_loss = functional_model.loss(output=batch_output, label=batch[1])
      gradients = tape.gradient(batch_loss, trainable)
      optimizer.apply_gradients(zip(gradients, trainable))
      loss_value = batch_loss
    # Expect some amount of convergence after a few epochs of the dataset.
    self.assertLess(loss_value, 0.1)
    self.assertAllClose(trainable, ([[1.0, 2.0, 3.0]], [5.0]), atol=0.5)


class FunctionalModelFromKerasTest(tf.test.TestCase):

  def assert_variableless_function(self, fn, *args, **kwargs):
    graph_def = fn.get_concrete_function(*args, **kwargs).graph.as_graph_def()
    all_nodes = itertools.chain(
        graph_def.node, *[f.node_def for f in graph_def.library.function]
    )
    self.assertEmpty([node.op for node in all_nodes if 'Variable' in node.op])

  def test_construct_from_keras(self):
    keras_model = create_test_keras_model()
    # Assign some variables after initialization so we can assert that they
    # were cloned into the FunctionalModel.
    tf.nest.map_structure(
        lambda v: v.assign(tf.ones_like(v)), keras_model.variables
    )
    x_spec = tf.TensorSpec([None, 1], dtype=tf.float32)
    y_spec = tf.TensorSpec([None, 1], dtype=tf.int32)
    functional_model = functional.functional_model_from_keras(
        keras_model=keras_model,
        loss_fn=keras.losses.MeanSquaredError(),
        input_spec=(x_spec, y_spec),
        metrics_constructor=collections.OrderedDict(
            accuracy=keras.metrics.MeanSquaredError
        ),
    )
    self.assertIsInstance(functional_model, functional.FunctionalModel)

    model_weights_tensor_spec = tf.nest.map_structure(
        lambda n: tf.TensorSpec(n.shape, tf.dtypes.as_dtype(n.dtype)),
        functional_model.initial_weights,
    )
    with tf.Graph().as_default():
      metrics_state_tensor_spec = tf.nest.map_structure(
          tf.TensorSpec.from_tensor, functional_model.initialize_metrics_state()
      )
      predict_on_batch_concrete_structured_fn = tf.function(
          functional_model.predict_on_batch
      ).get_concrete_function(
          model_weights=model_weights_tensor_spec,
          x=x_spec,
          training=True,
      )
      batch_output_tensor_spec_structure = tf.nest.map_structure(
          tf.TensorSpec.from_tensor,
          predict_on_batch_concrete_structured_fn.structured_outputs,
      )
      self.assert_variableless_function(
          functional_model.predict_on_batch,
          model_weights=model_weights_tensor_spec,
          x=x_spec,
      )
      self.assert_variableless_function(
          functional_model.forward_pass_on_batch,
          model_weights=model_weights_tensor_spec,
          x=x_spec,
      )
      self.assert_variableless_function(
          tf.function(functional_model.loss),
          output=batch_output_tensor_spec_structure,
          label=y_spec,
      )
      self.assert_variableless_function(
          functional_model.initialize_metrics_state
      )
      self.assert_variableless_function(
          functional_model.update_metrics_state,
          state=metrics_state_tensor_spec,
          labels=tf.TensorSpec([1], tf.float32),
          batch_output=functional.BatchOutput(
              predictions=tf.TensorSpec([1], tf.float32)
          ),
      )
      self.assert_variableless_function(
          functional_model.finalize_metrics, state=metrics_state_tensor_spec
      )
    # Assert all ones, instead of zeros from a newly initial model.
    tf.nest.map_structure(
        lambda v: self.assertAllClose(v, tf.ones_like(v)),
        functional_model.initial_weights,
    )

  def test_predict_on_batch_keras_outside_graph_succeeds(self):
    dataset = create_test_dataset()
    example_batch = next(iter(dataset))
    keras_model = create_test_keras_model(input_shape=(3,))
    functional_model = functional.functional_model_from_keras(
        keras_model=keras_model,
        loss_fn=keras.losses.MeanSquaredError(),
        input_spec=(
            tf.TensorSpec([None, 3], dtype=tf.float32),
            tf.TensorSpec([None, 1], dtype=tf.float32),
        ),
    )
    self.assertAllClose(
        functional_model.predict_on_batch(
            functional_model.initial_weights, example_batch[0]
        ),
        keras_model(example_batch[0]),
    )

  def test_share_layer_variables_succeeds(self):
    inputs = keras.layers.Input(shape=(3,))
    shared_layer = keras.layers.Dense(
        1, kernel_initializer='ones', bias_initializer='ones'
    )
    out_1 = shared_layer(inputs)
    out_2 = shared_layer(inputs)
    outputs = keras.layers.Concatenate()([out_1, out_2])
    shared_layer_model = keras.Model(inputs=inputs, outputs=outputs)
    dataset = create_test_dataset()
    functional_model = functional.functional_model_from_keras(
        keras_model=shared_layer_model,
        loss_fn=keras.losses.MeanSquaredError(),
        input_spec=dataset.element_spec,
    )
    self.assertLen(functional_model.initial_weights[0], 2)
    example_batch = next(iter(dataset))
    self.assertAllClose(
        functional_model.predict_on_batch(
            functional_model.initial_weights, example_batch[0]
        ),
        shared_layer_model(example_batch[0]),
    )

  def test_keras_3_model_with_dropout_succeeds(self):
    dataset = create_test_dataset()
    example_batch = next(iter(dataset))
    feature_dim = 3
    batch_size = 16
    dropout_rate = 0.5
    dropout_seed = 42
    keras_model = keras.Sequential([
        keras.layers.InputLayer(shape=(feature_dim,)),
        keras.layers.Dropout(dropout_rate, seed=dropout_seed),
        keras.layers.Dense(
            1, kernel_initializer='ones', bias_initializer='zeros'
        ),
    ])
    functional_model = functional.functional_model_from_keras(
        keras_model=keras_model,
        loss_fn=keras.losses.MeanSquaredError(),
        input_spec=dataset.element_spec,
    )
    self.assertTrue(functional_model.has_custom_forward_pass)
    self.assertLen(functional_model.initial_weights[0], 2)
    self.assertLen(functional_model.initial_weights[1], 1)
    model_weights_tensor_spec = tf.nest.map_structure(
        lambda n: tf.TensorSpec(n.shape, tf.dtypes.as_dtype(n.dtype)),
        functional_model.initial_weights,
    )
    with tf.Graph().as_default():
      self.assert_variableless_function(
          functional_model.forward_pass_on_batch,
          model_weights=model_weights_tensor_spec,
          x=dataset.element_spec[0],
      )
    self.assertAllClose(
        functional_model.predict_on_batch(
            functional_model.initial_weights, example_batch[0], training=False
        ),
        keras_model(example_batch[0], training=False),
    )

    # Verify consecutive training batches advance the SeedGenerator state and
    # apply distinct dropout masks that match eager Keras execution.
    ones_batch = tf.ones([batch_size, feature_dim], dtype=tf.float32)
    trainable, non_trainable_0 = functional_model.initial_weights
    preds_1, non_trainable_1 = functional_model.forward_pass_on_batch(
        (trainable, non_trainable_0), ones_batch, training=True
    )
    preds_2, non_trainable_2 = functional_model.forward_pass_on_batch(
        (trainable, non_trainable_1), ones_batch, training=True
    )
    self.assertNotAllEqual(non_trainable_0[0], non_trainable_1[0])
    self.assertNotAllEqual(non_trainable_1[0], non_trainable_2[0])
    self.assertNotAllClose(preds_1, preds_2)
    self.assertAllClose(preds_1, keras_model(ones_batch, training=True))
    self.assertAllClose(preds_2, keras_model(ones_batch, training=True))

    # Inference mode does not advance SeedGenerator state.
    _, eval_non_trainable = functional_model.forward_pass_on_batch(
        (trainable, non_trainable_2), ones_batch, training=False
    )
    self.assertAllEqual(non_trainable_2[0], eval_non_trainable[0])

  def test_keras_3_model_converted_in_graph_fails(self):
    keras_model = create_test_keras_model(input_shape=(3,))
    with tf.Graph().as_default():
      with self.assertRaisesRegex(
          functional.KerasFunctionalModelError,
          'eager execution context',
      ):
        functional.functional_model_from_keras(
            keras_model=keras_model,
            loss_fn=keras.losses.MeanSquaredError(),
            input_spec=(
                tf.TensorSpec([None, 3], dtype=tf.float32),
                tf.TensorSpec([None, 1], dtype=tf.float32),
            ),
        )

  def test_keras_model_with_non_none_sample_weights_fails(self):
    keras_model = create_test_keras_model()

    def loss_fn_with_non_none_sample_weight(y_true, y_pred, sample_weight=2.0):
      return (
          tf.math.reduce_sum(tf.math.pow(y_pred - y_true, 2.0)) * sample_weight
      )

    with self.assertRaisesRegex(
        functional.KerasFunctionalModelError,
        'non-None model_weight',
    ):
      functional.functional_model_from_keras(
          keras_model=keras_model,
          loss_fn=loss_fn_with_non_none_sample_weight,
          input_spec=(
              tf.TensorSpec(shape=[None, 1]),
              tf.TensorSpec(shape=[None, 1]),
          ),
      )

    def loss_fn_with_none_sample_weight(y_true, y_pred, sample_weight=None):
      del sample_weight
      return tf.math.reduce_sum(tf.math.pow(y_pred - y_true, 2.0))

    self.assertIsInstance(
        functional.functional_model_from_keras(
            keras_model=keras_model,
            loss_fn=loss_fn_with_none_sample_weight,
            input_spec=(
                tf.TensorSpec(shape=[None, 1]),
                tf.TensorSpec(shape=[None, 1]),
            ),
        ),
        functional.FunctionalModel,
    )

  def test_construct_from_keras_converges(self):
    functional_model = functional.functional_model_from_keras(
        keras_model=create_test_keras_model(),
        loss_fn=keras.losses.MeanSquaredError(),
        input_spec=(
            tf.TensorSpec([None, 1], dtype=tf.float32),
            tf.TensorSpec([None, 1], dtype=tf.int32),
        ),
    )
    # Create data satisfying y = 2*x + 1
    dataset = tf.data.Dataset.from_tensor_slices((
        # Features
        [[1.0], [2.0], [3.0]],
        # Labels.
        [[3.0], [5.0], [7.0]],
    )).batch(1)
    variables = tf.nest.map_structure(
        tf.Variable, functional_model.initial_weights
    )
    optimizer = keras.optimizers.SGD(learning_rate=0.01)

    batch_input = next(iter(dataset))
    batch_output = functional_model.predict_on_batch(
        variables, batch_input[0], training=True
    )
    initial_loss = final_loss = functional_model.loss(
        batch_output, batch_input[1]
    )
    trainable = variables[0]
    for batch in dataset.repeat(30):
      with tf.GradientTape() as tape:
        batch_output = functional_model.predict_on_batch(
            variables, batch[0], training=True
        )
        batch_loss = functional_model.loss(batch_output, batch[1])
      gradients = tape.gradient(batch_loss, trainable)
      optimizer.apply_gradients(zip(gradients, trainable))
      final_loss = batch_loss
    # Expect some amount of convergence after a few epochs of the dataset.
    self.assertGreater(initial_loss, 2.0)
    self.assertLess(final_loss, 0.2)

  def test_keras_model_with_non_trainable_variables(self):
    inputs = keras.layers.Input(shape=[1])
    d = keras.layers.Dense(1)
    d.trainable = False
    outputs = d(inputs)
    keras_model = keras.Model(inputs=inputs, outputs=outputs)
    functional_model = functional.functional_model_from_keras(
        keras_model,
        keras.losses.MeanSquaredError(),
        input_spec=(
            tf.TensorSpec(shape=[None, 1]),
            tf.TensorSpec(shape=[None, 1]),
        ),
    )
    self.assertEmpty(functional_model.initial_weights[0])
    self.assertLen(
        functional_model.initial_weights[1],
        2,
        msg='We expect two variables, one for the kernel and one for the bias.',
    )

  def test_keras_model_with_batch_normalization_fails(self):
    model = keras.models.Sequential([
        keras.layers.InputLayer(shape=[10]),
        keras.layers.BatchNormalization(),
    ])
    with self.assertRaisesRegex(
        functional.KerasFunctionalModelError, 'batch normalization'
    ):
      functional.functional_model_from_keras(
          model,
          keras.losses.MeanSquaredError(),
          input_spec=(
              tf.TensorSpec(shape=[None, 10]),
              tf.TensorSpec(shape=[None, 1]),
          ),
      )

  def test_keras_model_with_nested_batch_normalization_fails(self):
    inner_model = keras.Sequential([
        keras.layers.InputLayer(shape=[10]),
        keras.layers.BatchNormalization(),
    ])
    inputs = keras.layers.Input(shape=[10])
    outputs = keras.layers.Dense(1)(inner_model(inputs))
    outer_model = keras.Model(inputs=inputs, outputs=outputs)
    with self.assertRaisesRegex(
        functional.KerasFunctionalModelError, 'batch normalization'
    ):
      functional.functional_model_from_keras(
          outer_model,
          keras.losses.MeanSquaredError(),
          input_spec=(
              tf.TensorSpec(shape=[None, 10]),
              tf.TensorSpec(shape=[None, 1]),
          ),
      )

  def test_unbuilt_sequential_model_is_symbolically_built(self):
    keras_model = keras.Sequential([keras.layers.Dense(1)])
    self.assertFalse(keras_model.built)
    input_spec = (
        tf.TensorSpec(shape=[None, 3], dtype=tf.float32),
        tf.TensorSpec(shape=[None, 1], dtype=tf.float32),
    )
    functional_model = functional.functional_model_from_keras(
        keras_model,
        keras.losses.MeanSquaredError(),
        input_spec=input_spec,
    )
    self.assertTrue(keras_model.built)
    self.assertLen(functional_model.initial_weights[0], 2)
    x = tf.constant([[1.0, 2.0, 3.0]], dtype=tf.float32)
    self.assertAllClose(
        functional_model.predict_on_batch(
            functional_model.initial_weights, x, training=False
        ),
        keras_model(x, training=False),
    )

  def test_mapping_input_spec_builds_unbuilt_model(self):
    keras_model = keras.Sequential([keras.layers.Dense(1)])
    self.assertFalse(keras_model.built)
    input_spec = collections.OrderedDict(
        x=tf.TensorSpec(shape=[None, 3], dtype=tf.float32),
        y=tf.TensorSpec(shape=[None, 1], dtype=tf.float32),
    )
    functional_model = functional.functional_model_from_keras(
        keras_model,
        keras.losses.MeanSquaredError(),
        input_spec=input_spec,
    )
    self.assertTrue(keras_model.built)
    x = tf.constant([[1.0, 2.0, 3.0]], dtype=tf.float32)
    self.assertAllClose(
        functional_model.predict_on_batch(
            functional_model.initial_weights, x, training=False
        ),
        keras_model(x, training=False),
    )

  def test_default_noop_metrics_fns(self):
    keras_model = create_test_keras_model()
    functional_model = functional.functional_model_from_keras(
        keras_model,
        keras.losses.MeanSquaredError(),
        input_spec=(
            tf.TensorSpec(shape=[None, 1]),
            tf.TensorSpec(shape=[None, 1]),
        ),
        metrics_constructor=None,
    )
    state = functional_model.initialize_metrics_state()
    self.assertEmpty(state)
    updated = functional_model.update_metrics_state(
        state,
        labels=tf.constant([[1.0]]),
        batch_output=tf.constant([[1.0]]),
    )
    self.assertEmpty(updated)
    self.assertEmpty(functional_model.finalize_metrics(updated))

  def test_loss_with_two_arg_callable_loss_fn(self):
    def two_arg_mse(y_true, y_pred):
      return tf.reduce_mean(tf.square(y_true - y_pred))

    keras_model = create_test_keras_model()
    functional_model = functional.functional_model_from_keras(
        keras_model,
        two_arg_mse,
        input_spec=(
            tf.TensorSpec(shape=[None, 1]),
            tf.TensorSpec(shape=[None, 1]),
        ),
    )
    output = tf.constant([[3.0], [5.0]], dtype=tf.float32)
    label = tf.constant([[1.0], [2.0]], dtype=tf.float32)
    self.assertAllClose(functional_model.loss(output, label), 6.5)

  def test_loss_forwards_sample_weight(self):
    keras_model = create_test_keras_model()
    loss_fn = keras.losses.MeanSquaredError()
    functional_model = functional.functional_model_from_keras(
        keras_model,
        loss_fn,
        input_spec=(
            tf.TensorSpec(shape=[None, 1]),
            tf.TensorSpec(shape=[None, 1]),
        ),
    )
    output = tf.constant([[3.0], [5.0]], dtype=tf.float32)
    label = tf.constant([[1.0], [2.0]], dtype=tf.float32)
    sample_weight = tf.constant([1.0, 3.0], dtype=tf.float32)
    self.assertAllClose(
        functional_model.loss(output, label, sample_weight=sample_weight),
        loss_fn(y_true=label, y_pred=output, sample_weight=sample_weight),
    )

  def test_rejects_tf_keras_model(self):
    if issubclass(tf.keras.Model, keras.Model):
      self.skipTest('`tf.keras` re-exports Keras 3 in this environment.')
    input_spec = (
        tf.TensorSpec(shape=[None, 1]),
        tf.TensorSpec(shape=[None, 1]),
    )
    tf_keras_model = tf.keras.Sequential([
        tf.keras.layers.InputLayer(input_shape=[1]),
        tf.keras.layers.Dense(1),
    ])
    with self.assertRaisesRegex(ValueError, 'keras.Model'):
      functional.functional_model_from_keras(
          tf_keras_model,
          keras.losses.MeanSquaredError(),
          input_spec=input_spec,
      )

  def test_rejects_callable_model_factory(self):
    input_spec = (
        tf.TensorSpec(shape=[None, 1]),
        tf.TensorSpec(shape=[None, 1]),
    )
    with self.assertRaisesRegex(ValueError, 'keras.Model'):
      functional.functional_model_from_keras(
          create_test_keras_model,
          keras.losses.MeanSquaredError(),
          input_spec=input_spec,
      )

  def test_rejects_non_model_object(self):
    class _CallableModule(tf.Module):

      def __call__(self, x):
        return x

    input_spec = (
        tf.TensorSpec(shape=[None, 1]),
        tf.TensorSpec(shape=[None, 1]),
    )
    for invalid_model in (None, 0, _CallableModule()):
      with self.assertRaisesRegex(ValueError, 'keras.Model'):
        functional.functional_model_from_keras(
            invalid_model,
            keras.losses.MeanSquaredError(),
            input_spec=input_spec,
        )

  def test_rejects_non_callable_loss(self):
    input_spec = (
        tf.TensorSpec(shape=[None, 1]),
        tf.TensorSpec(shape=[None, 1]),
    )
    with self.assertRaisesRegex(ValueError, 'keras.losses.Loss'):
      functional.functional_model_from_keras(
          create_test_keras_model(),
          0,
          input_spec=input_spec,
      )

  def test_rejects_tf_keras_loss(self):
    if issubclass(tf.keras.losses.Loss, keras.losses.Loss):
      self.skipTest('`tf.keras` re-exports Keras 3 in this environment.')
    input_spec = (
        tf.TensorSpec(shape=[None, 1]),
        tf.TensorSpec(shape=[None, 1]),
    )
    with self.assertRaisesRegex(ValueError, 'keras.losses.Loss'):
      functional.functional_model_from_keras(
          create_test_keras_model(),
          tf.keras.losses.MeanSquaredError(),
          input_spec=input_spec,
      )


if __name__ == '__main__':
  cpp_execution_contexts.set_sync_local_cpp_execution_context()
  tf.test.main()
