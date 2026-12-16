# Copyright 2021, The TensorFlow Federated Authors.
#
# Licensed under the Apache License, Version 2.0 (the 'License');
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an 'AS IS' BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import collections
from unittest import mock

from absl.testing import parameterized
import federated_language
import keras
import numpy as np
import tensorflow as tf

from tensorflow_federated.python.core.backends.native import cpp_execution_contexts
from tensorflow_federated.python.core.environments.tensorflow_frontend import tensorflow_computation
from tensorflow_federated.python.core.environments.tensorflow_frontend import tensorflow_types
from tensorflow_federated.python.core.templates import measured_process
from tensorflow_federated.python.learning import client_weight_lib
from tensorflow_federated.python.learning import loop_builder
from tensorflow_federated.python.learning.metrics import counters
from tensorflow_federated.python.learning.models import functional
from tensorflow_federated.python.learning.models import model_examples
from tensorflow_federated.python.learning.models import model_weights as model_weights_lib
from tensorflow_federated.python.learning.models import test_models
from tensorflow_federated.python.learning.optimizers import sgdm
from tensorflow_federated.python.learning.templates import client_works
from tensorflow_federated.python.learning.templates import model_delta_client_work


def create_test_dataset() -> tf.data.Dataset:
  # Create a dataset with 4 examples:
  dataset = tf.data.Dataset.from_tensor_slices(
      collections.OrderedDict(
          x=[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
          y=[[0.0], [0.0], [1.0], [1.0]],
      )
  )
  # Repeat the dataset 3 times with batches of 3 examples, producing 3
  # minibatches. Note that `batch` is required for this dataset to be useable,
  # as it adds the batch dimension which is expected by the model.
  return dataset.repeat(3).batch(3)


def create_functional_model() -> functional.FunctionalModel:
  return test_models.build_functional_linear_regression(feature_dim=2)


class ModelDeltaClientWorkComputationTest(
    tf.test.TestCase, parameterized.TestCase
):

  @parameterized.named_parameters(
      ('uniform', client_weight_lib.ClientWeighting.UNIFORM),
      ('num_examples', client_weight_lib.ClientWeighting.NUM_EXAMPLES),
  )
  def test_initialize_has_expected_type_signature(self, weighting):
    optimizer = sgdm.build_sgdm(learning_rate=1.0)
    model = create_functional_model()

    client_work_process = (
        model_delta_client_work.build_functional_model_delta_client_work(
            model=model, optimizer=optimizer, client_weighting=weighting
        )
    )

    expected_state_type = federated_language.FederatedType(
        (), federated_language.SERVER
    )
    expected_initialize_type = federated_language.FunctionType(
        parameter=None, result=expected_state_type
    )
    self.assertTrue(
        client_work_process.initialize.type_signature.is_equivalent_to(
            expected_initialize_type
        )
    )

  @parameterized.named_parameters(
      ('uniform', client_weight_lib.ClientWeighting.UNIFORM),
      ('num_examples', client_weight_lib.ClientWeighting.NUM_EXAMPLES),
  )
  def test_next_has_expected_type_signature(self, weighting):
    optimizer = sgdm.build_sgdm(learning_rate=1.0)
    model = create_functional_model()

    client_work_process = (
        model_delta_client_work.build_functional_model_delta_client_work(
            model=model, optimizer=optimizer, client_weighting=weighting
        )
    )

    mw_type = model_weights_lib.ModelWeights(
        trainable=federated_language.to_type(
            [(np.float32, (2, 1)), (np.float32, (1,))]
        ),
        non_trainable=federated_language.to_type([]),
    )
    expected_param_model_weights_type = federated_language.FederatedType(
        mw_type, federated_language.CLIENTS
    )
    element_type = tensorflow_types.to_type(model.input_spec)
    expected_param_data_type = federated_language.FederatedType(
        federated_language.SequenceType(element_type),
        federated_language.CLIENTS,
    )
    expected_result_type = federated_language.FederatedType(
        client_works.ClientResult(
            update=mw_type.trainable,
            update_weight=federated_language.TensorType(np.float32),
        ),
        federated_language.CLIENTS,
    )
    expected_state_type = federated_language.FederatedType(
        (), federated_language.SERVER
    )
    expected_measurements_type = federated_language.FederatedType(
        collections.OrderedDict(
            train=collections.OrderedDict(
                loss=np.float32,
                num_examples=np.int32,
                num_non_finite_clients=np.int32,
            )
        ),
        federated_language.SERVER,
    )
    expected_next_type = federated_language.FunctionType(
        parameter=collections.OrderedDict(
            state=expected_state_type,
            weights=expected_param_model_weights_type,
            client_data=expected_param_data_type,
        ),
        result=measured_process.MeasuredProcessOutput(
            expected_state_type,
            expected_result_type,
            expected_measurements_type,
        ),
    )
    self.assertTrue(
        client_work_process.next.type_signature.is_equivalent_to(
            expected_next_type
        )
    )

  def test_raises_with_non_functional_model(self):
    with self.assertRaises(TypeError):
      model_delta_client_work.build_functional_model_delta_client_work(
          model=create_functional_model,  # pyrefly: ignore[bad-argument-type]
          optimizer=sgdm.build_sgdm(learning_rate=1.0),
          client_weighting=client_weight_lib.ClientWeighting.NUM_EXAMPLES,
      )


class FunctionalModelDeltaClientWorkExecutionTest(
    tf.test.TestCase, parameterized.TestCase
):

  @parameterized.named_parameters(
      (
          'dataset_reduce_noclip_uniform',
          loop_builder.LoopImplementation.DATASET_REDUCE,
          0.05,
          client_weight_lib.ClientWeighting.UNIFORM,
      ),
      (
          'dataset_reduce_noclip_num_examples',
          loop_builder.LoopImplementation.DATASET_REDUCE,
          0.05,
          client_weight_lib.ClientWeighting.NUM_EXAMPLES,
      ),
      (
          'dataset_iterator_noclip_uniform',
          loop_builder.LoopImplementation.DATASET_ITERATOR,
          0.05,
          client_weight_lib.ClientWeighting.UNIFORM,
      ),
      (
          'dataset_iterator_noclip_num_examples',
          loop_builder.LoopImplementation.DATASET_ITERATOR,
          0.05,
          client_weight_lib.ClientWeighting.NUM_EXAMPLES,
      ),
  )
  def test_client_tf(self, loop_implementation, expected_norm, weighting):
    model = create_functional_model()
    client_tf = model_delta_client_work.build_functional_model_delta_update(
        model=model,
        weighting=weighting,
        loop_implementation=loop_implementation,
    )
    optimizer = sgdm.build_sgdm(learning_rate=0.1)
    dataset = create_test_dataset()
    client_result, model_output = self.evaluate(
        client_tf(optimizer, model.initial_weights, dataset)
    )
    # Both trainable parameters should have been updated, and we don't return
    # the non-trainable variable.
    for trainable_param in client_result.update:
      self.assertAllGreater(np.linalg.norm(trainable_param), expected_norm)
    if weighting == client_weight_lib.ClientWeighting.UNIFORM:
      self.assertEqual(client_result.update_weight, 1.0)
    else:
      self.assertEqual(client_result.update_weight, 12.0)
    expected = {'num_examples': 12}
    self.assertEqual(model_output, {**model_output, **expected})
    self.assertBetween(model_output['loss'], np.finfo(np.float32).eps, 10.0)

  @parameterized.named_parameters(('_inf', np.inf), ('_nan', np.nan))
  def test_non_finite_aggregation(self, bad_value):
    model = create_functional_model()
    client_tf = model_delta_client_work.build_functional_model_delta_update(
        model=model,
        weighting=client_weight_lib.ClientWeighting.NUM_EXAMPLES,
        loop_implementation=loop_builder.LoopImplementation.DATASET_REDUCE,
    )
    optimizer = sgdm.build_sgdm(learning_rate=0.1)
    dataset = create_test_dataset()
    trainable_weights, non_trainable_weights = model.initial_weights
    init_weights = (
        (trainable_weights[0], tf.constant(bad_value, dtype=tf.float32)),
        non_trainable_weights,
    )
    client_outputs = client_tf(optimizer, init_weights, dataset)
    self.assertEqual(self.evaluate(client_outputs[0].update_weight), 0.0)
    self.assertAllClose(
        self.evaluate(client_outputs[0].update), [[[0.0], [0.0]], 0.0]
    )

  def test_custom_metrics_aggregator(self):
    def sum_then_finalize_then_times_two(metric_finalizers):

      @federated_language.federated_computation
      def aggregation_computation(client_local_unfinalized_metrics):
        unfinalized_metrics_sum = federated_language.federated_sum(
            client_local_unfinalized_metrics
        )

        @tensorflow_computation.tf_computation
        def finalizer_computation(unfinalized_metrics):
          return tf.nest.map_structure(
              lambda x: x * 2, metric_finalizers(unfinalized_metrics)
          )

        return federated_language.federated_map(
            finalizer_computation, unfinalized_metrics_sum
        )

      return aggregation_computation

    model = create_functional_model()
    process = model_delta_client_work.build_functional_model_delta_client_work(
        model=model,
        optimizer=sgdm.build_sgdm(learning_rate=1.0),
        client_weighting=client_weight_lib.ClientWeighting.NUM_EXAMPLES,
        metrics_aggregator=sum_then_finalize_then_times_two,
    )
    client_model_weights = [model.initial_weights]
    client_data = [create_test_dataset().map(lambda d: (d['x'], d['y']))]
    output = process.next(
        process.initialize(), client_model_weights, client_data
    )
    # Train metrics should be multiplied by two by the custom aggregator.
    self.assertEqual(output.measurements['train']['num_examples'], 24)

  @parameterized.named_parameters(
      ('dataset_reduce', loop_builder.LoopImplementation.DATASET_REDUCE),
      ('dataset_iterator', loop_builder.LoopImplementation.DATASET_ITERATOR),
  )
  @mock.patch.object(
      loop_builder,
      'build_training_loop',
      wraps=loop_builder.build_training_loop,
  )
  def test_client_tf_dataset_loops(self, loop_implementation, mock_method):
    model = create_functional_model()
    client_tf = model_delta_client_work.build_functional_model_delta_update(
        model=model,
        weighting=client_weight_lib.ClientWeighting.NUM_EXAMPLES,
        loop_implementation=loop_implementation,
    )
    optimizer = sgdm.build_sgdm(learning_rate=0.1)
    dataset = create_test_dataset()
    client_tf(optimizer, model.initial_weights, dataset)
    mock_method.assert_called_once_with(loop_implementation=loop_implementation)

  @parameterized.named_parameters(
      ('tff_simple', sgdm.build_sgdm(learning_rate=1.0)),
      ('tff_momentum', sgdm.build_sgdm(learning_rate=1.0, momentum=0.9)),
  )
  def test_execution_with_optimizer(self, optimizer):
    model = create_functional_model()
    client_work_process = (
        model_delta_client_work.build_functional_model_delta_client_work(
            model=model,
            optimizer=optimizer,
            client_weighting=client_weight_lib.ClientWeighting.NUM_EXAMPLES,
        )
    )
    client_data = [create_test_dataset().map(lambda d: (d['x'], d['y']))]
    client_model_weights = [model.initial_weights]

    state = client_work_process.initialize()
    output = client_work_process.next(state, client_model_weights, client_data)

    self.assertCountEqual(output.measurements.keys(), ['train'])

  def _create_dataset_and_functional_model(self):
    keras_model = model_examples.build_linear_regression_keras_functional_model(
        feature_dims=2
    )
    loss_fn = keras.losses.MeanSquaredError()
    dataset = create_test_dataset()
    input_spec = dataset.element_spec

    def build_metrics_fn():
      return collections.OrderedDict(num_examples=counters.NumExamplesCounter())

    functional_model = functional.functional_model_from_keras(
        keras_model,
        loss_fn=loss_fn,
        input_spec=input_spec,
        metrics_constructor=build_metrics_fn,
    )
    return dataset, functional_model

  def test_metrics_output(self):
    dataset, functional_model = self._create_dataset_and_functional_model()
    process = model_delta_client_work.build_functional_model_delta_client_work(
        model=functional_model,
        optimizer=sgdm.build_sgdm(learning_rate=1.0),
        client_weighting=client_weight_lib.ClientWeighting.NUM_EXAMPLES,
    )
    num_clients = 3
    client_model_weights = [functional_model.initial_weights] * num_clients
    client_datasets = [dataset] * num_clients
    output = process.next(
        process.initialize(), client_model_weights, client_datasets
    )
    self.assertEqual(
        output.measurements['train']['num_examples'], 12 * num_clients
    )

  @parameterized.named_parameters(('_inf', np.inf), ('_nan', np.nan))
  def test_metrics_output_with_non_finite_updates(self, bad_value):
    dataset, functional_model = self._create_dataset_and_functional_model()
    process = model_delta_client_work.build_functional_model_delta_client_work(
        model=functional_model,
        optimizer=sgdm.build_sgdm(learning_rate=1.0),
        client_weighting=client_weight_lib.ClientWeighting.NUM_EXAMPLES,
    )
    initial_weights = (
        (
            np.array([[0.0], [0.0]], dtype=np.float32),
            np.array([bad_value], dtype=np.float32),
        ),
        (),
    )
    num_clients = 3
    client_model_weights = [initial_weights] * num_clients
    client_datasets = [dataset] * num_clients
    output = process.next(
        process.initialize(), client_model_weights, client_datasets
    )
    # Since all clients have non-finite model weights update, we reset their
    # local metrics. The resulting aggregated metric at server is zero.
    self.assertEqual(output.measurements['train']['num_examples'], 0)
    self.assertEqual(
        output.measurements['train']['num_non_finite_clients'], num_clients
    )

  @parameterized.named_parameters(
      (
          'dataset_iterator',
          loop_builder.LoopImplementation.DATASET_ITERATOR,
      ),
      (
          'dataset_reduce',
          loop_builder.LoopImplementation.DATASET_REDUCE,
      ),
  )
  def test_functional_client_update_advances_dropout_seed_across_batches(
      self, loop_implementation
  ):
    num_batches = 3
    feature_dim = 4
    dropout_rate = 0.5
    dropout_seed = 42
    learning_rate = 0.1
    dataset = tf.data.Dataset.from_tensor_slices((
        np.ones([num_batches, feature_dim], dtype=np.float32),
        np.zeros([num_batches, 1], dtype=np.float32),
    )).batch(1)

    def build_keras_model():
      return keras.Sequential([
          keras.layers.InputLayer(shape=(feature_dim,)),
          keras.layers.Dropout(dropout_rate, seed=dropout_seed),
          keras.layers.Dense(
              1, kernel_initializer='ones', bias_initializer='zeros'
          ),
      ])

    functional_model = functional.functional_model_from_keras(
        build_keras_model(),
        loss_fn=keras.losses.MeanSquaredError(),
        input_spec=dataset.element_spec,
    )

    @tensorflow_computation.tf_computation
    def client_update_functional(model_weights, data):
      model_delta_fn = (
          model_delta_client_work.build_functional_model_delta_update(
              model=functional_model,
              weighting=client_weight_lib.ClientWeighting.NUM_EXAMPLES,
              loop_implementation=loop_implementation,
          )
      )
      return model_delta_fn(
          sgdm.build_sgdm(learning_rate=learning_rate), model_weights, data
      )

    # Pass `ModelWeights` directly to verify that
    # `build_functional_model_delta_update` unpacks `ModelWeights` containers
    # under both `DATASET_ITERATOR` and `DATASET_REDUCE`.
    functional_output, _ = client_update_functional(
        model_weights_lib.ModelWeights(*functional_model.initial_weights),
        dataset,
    )

    # Verify the 3-batch delta differs from a model whose forward pass leaves
    # the non-trainable seed frozen at `initial_weights[1]` on every batch.
    frozen_model = functional.FunctionalModel(
        initial_weights=functional_model.initial_weights,
        predict_on_batch_fn=functional_model.predict_on_batch,
        loss_fn=functional_model.loss,
        input_spec=functional_model.input_spec,
    )

    @tensorflow_computation.tf_computation
    def client_update_frozen(model_weights, data):
      model_delta_fn = (
          model_delta_client_work.build_functional_model_delta_update(
              model=frozen_model,
              weighting=client_weight_lib.ClientWeighting.NUM_EXAMPLES,
              loop_implementation=loop_implementation,
          )
      )
      return model_delta_fn(
          sgdm.build_sgdm(learning_rate=learning_rate), model_weights, data
      )

    frozen_output, _ = client_update_frozen(
        model_weights_lib.ModelWeights(*frozen_model.initial_weights),
        dataset,
    )
    self.assertNotAllClose(functional_output.update, frozen_output.update)

  def test_tensor_scan_multi_step_post_training_loss_matches_dataset_reduce(
      self,
  ):
    _, functional_model = self._create_dataset_and_functional_model()
    optimizer = sgdm.build_sgdm(learning_rate=0.01, momentum=0.9)
    ds_work = model_delta_client_work.build_functional_model_delta_client_work(
        model=functional_model,
        optimizer=optimizer,
        client_weighting=client_weight_lib.ClientWeighting.NUM_EXAMPLES,
        loop_implementation=loop_builder.LoopImplementation.DATASET_REDUCE,
    )
    ts_work = model_delta_client_work.build_functional_model_delta_client_work(
        model=functional_model,
        optimizer=optimizer,
        client_weighting=client_weight_lib.ClientWeighting.NUM_EXAMPLES,
        loop_implementation=loop_builder.LoopImplementation.TENSOR_SCAN,
    )

    # 8 examples across 4 full batches of size 2 so multiple local SGD+momentum
    # steps run per round, plus a trailing all-masked batch in `ts_client_data`.
    x_all = np.array(
        [
            [1.0, 2.0],
            [2.0, 1.0],
            [3.0, 0.5],
            [0.5, 3.0],
            [1.5, 1.5],
            [2.5, 2.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    y_all = (x_all[:, :1] * 2.0 - x_all[:, 1:2] * 1.0 + 0.5).astype(np.float32)
    ds_batches = tf.data.Dataset.from_tensor_slices(
        collections.OrderedDict(x=x_all, y=y_all)
    ).batch(2)
    x_padded = np.concatenate(
        [x_all, np.zeros((2, 2), dtype=np.float32)], axis=0
    ).reshape(5, 2, 2)
    y_padded = np.concatenate(
        [y_all, np.zeros((2, 1), dtype=np.float32)], axis=0
    ).reshape(5, 2, 1)
    mask = np.array(
        [
            [True, True],
            [True, True],
            [True, True],
            [True, True],
            [False, False],
        ],
        dtype=np.bool_,
    )
    ts_client_data = collections.OrderedDict([
        (
            loop_builder.TENSOR_DATASET_DATA_KEY,
            collections.OrderedDict(x=x_padded, y=y_padded),
        ),
        (loop_builder.TENSOR_DATASET_VALID_EXAMPLE_MASK_KEY, mask),
    ])

    def eval_loss(weights: model_weights_lib.ModelWeights) -> float:
      preds = functional_model.predict_on_batch(
          (weights.trainable, weights.non_trainable),
          tf.constant(x_all),
          training=False,
      )
      return float(
          functional_model.loss(output=preds, label=tf.constant(y_all)).numpy()
      )

    ds_weights = model_weights_lib.ModelWeights(
        *functional_model.initial_weights
    )
    ts_weights = model_weights_lib.ModelWeights(
        *functional_model.initial_weights
    )
    initial_loss = eval_loss(ds_weights)

    ds_state = ds_work.initialize()
    ts_state = ts_work.initialize()
    for _ in range(3):
      ds_out = ds_work.next(ds_state, [ds_weights], [ds_batches])
      ts_out = ts_work.next(ts_state, [ts_weights], [ts_client_data])
      ds_state = ds_out.state
      ts_state = ts_out.state

      self.assertAllClose(
          ts_out.result[0].update, ds_out.result[0].update, rtol=1e-6, atol=1e-6
      )
      self.assertEqual(
          ts_out.measurements['train']['num_examples'],
          ds_out.measurements['train']['num_examples'],
      )
      ds_weights = model_weights_lib.ModelWeights(
          trainable=tuple(
              w - d
              for w, d in zip(ds_weights.trainable, ds_out.result[0].update)
          ),
          non_trainable=ds_weights.non_trainable,
      )
      ts_weights = model_weights_lib.ModelWeights(
          trainable=tuple(
              w - d
              for w, d in zip(ts_weights.trainable, ts_out.result[0].update)
          ),
          non_trainable=ts_weights.non_trainable,
      )
      ds_post_loss = eval_loss(ds_weights)
      ts_post_loss = eval_loss(ts_weights)
      self.assertAllClose(ts_post_loss, ds_post_loss, rtol=1e-6, atol=1e-6)

    self.assertLess(eval_loss(ts_weights), initial_loss)

    # Also verify partial-batch parity (7 examples -> batches of 2, 2, 2, 1)
    # over 3 rounds directly on `build_functional_model_delta_update`.
    x_partial = x_all[:7]
    y_partial = y_all[:7]
    ds_partial = tf.data.Dataset.from_tensor_slices(
        collections.OrderedDict(x=x_partial, y=y_partial)
    ).batch(2)
    ts_partial = collections.OrderedDict([
        (
            loop_builder.TENSOR_DATASET_DATA_KEY,
            collections.OrderedDict(
                x=np.concatenate(
                    [x_partial, np.zeros((1, 2), dtype=np.float32)], axis=0
                ).reshape(4, 2, 2),
                y=np.concatenate(
                    [y_partial, np.zeros((1, 1), dtype=np.float32)], axis=0
                ).reshape(4, 2, 1),
            ),
        ),
        (
            loop_builder.TENSOR_DATASET_VALID_EXAMPLE_MASK_KEY,
            np.array(
                [[True, True], [True, True], [True, True], [True, False]],
                dtype=np.bool_,
            ),
        ),
    ])
    ds_update_fn = model_delta_client_work.build_functional_model_delta_update(
        model=functional_model,
        weighting=client_weight_lib.ClientWeighting.NUM_EXAMPLES,
        loop_implementation=loop_builder.LoopImplementation.DATASET_REDUCE,
    )
    ts_update_fn = model_delta_client_work.build_functional_model_delta_update(
        model=functional_model,
        weighting=client_weight_lib.ClientWeighting.NUM_EXAMPLES,
        loop_implementation=loop_builder.LoopImplementation.TENSOR_SCAN,
    )
    p_ds_weights = model_weights_lib.ModelWeights(
        *functional_model.initial_weights
    )
    p_ts_weights = model_weights_lib.ModelWeights(
        *functional_model.initial_weights
    )
    for _ in range(3):
      p_ds_res, _ = ds_update_fn(optimizer, p_ds_weights, ds_partial)
      p_ts_res, _ = ts_update_fn(optimizer, p_ts_weights, ts_partial)
      self.assertAllClose(
          p_ts_res.update, p_ds_res.update, rtol=1e-6, atol=1e-6
      )
      self.assertAllClose(p_ts_res.update_weight, p_ds_res.update_weight)
      p_ds_weights = model_weights_lib.ModelWeights(
          trainable=tuple(
              w - d.numpy()
              for w, d in zip(p_ds_weights.trainable, p_ds_res.update)
          ),
          non_trainable=p_ds_weights.non_trainable,
      )
      p_ts_weights = model_weights_lib.ModelWeights(
          trainable=tuple(
              w - d.numpy()
              for w, d in zip(p_ts_weights.trainable, p_ts_res.update)
          ),
          non_trainable=p_ts_weights.non_trainable,
      )
      self.assertAllClose(
          eval_loss(p_ts_weights), eval_loss(p_ds_weights), rtol=1e-6, atol=1e-6
      )
    self.assertLess(eval_loss(p_ts_weights), initial_loss)


if __name__ == '__main__':
  cpp_execution_contexts.set_sync_local_cpp_execution_context()
  tf.test.main()
