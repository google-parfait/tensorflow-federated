# Copyright 2022, The TensorFlow Federated Authors.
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
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import federated_language
import keras
import numpy as np
import tensorflow as tf

from tensorflow_federated.python.core.backends.native import cpp_execution_contexts
from tensorflow_federated.python.core.environments.tensorflow_backend import tensorflow_test_utils
from tensorflow_federated.python.core.environments.tensorflow_backend import type_conversions
from tensorflow_federated.python.core.environments.tensorflow_frontend import tensorflow_computation
from tensorflow_federated.python.core.environments.tensorflow_frontend import tensorflow_types
from tensorflow_federated.python.core.templates import aggregation_process
from tensorflow_federated.python.core.templates import measured_process
from tensorflow_federated.python.learning import loop_builder
from tensorflow_federated.python.learning.algorithms import fed_eval
from tensorflow_federated.python.learning.algorithms import fed_multi_model_eval
from tensorflow_federated.python.learning.metrics import aggregator
from tensorflow_federated.python.learning.metrics import counters
from tensorflow_federated.python.learning.metrics import sum_aggregation_factory
from tensorflow_federated.python.learning.models import functional
from tensorflow_federated.python.learning.models import model_examples
from tensorflow_federated.python.learning.models import model_weights as model_weights_lib
from tensorflow_federated.python.learning.models import test_models
from tensorflow_federated.python.learning.templates import composers
from tensorflow_federated.python.learning.templates import distributors
from tensorflow_federated.python.learning.templates import learning_process


# Convenience aliases.
FederatedType = federated_language.FederatedType
FunctionType = federated_language.FunctionType
SequenceType = federated_language.SequenceType
StructType = federated_language.StructType
TensorType = federated_language.TensorType


def _build_test_functional_model() -> functional.FunctionalModel:
  initial_weights = ((np.zeros(shape=[], dtype=np.float32),), ())
  input_spec = collections.OrderedDict(
      x=tf.TensorSpec([None], tf.float32),
      y=tf.TensorSpec([None], tf.float32),
  )

  @tf.function
  def predict_on_batch(model_weights, x, training=True):
    del training
    trainable_weights, _ = model_weights
    return tf.cast(tf.greater(x, trainable_weights[0]), tf.float32)

  @tf.function
  def loss_fn(output, label, sample_weight=None):
    del output, label, sample_weight
    return tf.constant(0.0, dtype=tf.float32)

  @tf.function
  def initialize_metrics_state():
    return collections.OrderedDict(num_over=tf.constant(0.0, dtype=tf.float32))

  @tf.function
  def update_metrics_state(state, labels, batch_output, sample_weight=None):
    del labels, sample_weight
    return collections.OrderedDict(
        num_over=state['num_over'] + tf.reduce_sum(batch_output.predictions)
    )

  @tf.function
  def finalize_metrics(state):
    return state

  return functional.FunctionalModel(
      initial_weights=initial_weights,
      predict_on_batch_fn=predict_on_batch,
      loss_fn=loss_fn,
      metrics_fns=(
          initialize_metrics_state,
          update_metrics_state,
          finalize_metrics,
      ),
      input_spec=input_spec,
  )


# TODO: b/319261270 - Avoid the need for inferring types here, if possible.
def _get_metrics_type(metrics: collections.OrderedDict[str, Any]):
  def _tensor_spec_from_tensor_like(x):
    x_as_tensor = tf.convert_to_tensor(x)
    return tensorflow_types.to_type((x_as_tensor.dtype, x_as_tensor.shape))

  finalizer_spec = tf.nest.map_structure(_tensor_spec_from_tensor_like, metrics)
  return federated_language.StructWithPythonType(
      finalizer_spec, collections.OrderedDict
  )


def _create_custom_metrics_aggregation_process(
    metric_finalizers, local_unfinalized_metrics_type
):
  """Creates an `AggregationProcess` gets maximum and finalizes metrics."""

  @tensorflow_computation.tf_computation
  def create_all_zero_state():
    return type_conversions.structure_from_tensor_type_tree(
        lambda t: tf.zeros(shape=t.shape, dtype=t.dtype),
        local_unfinalized_metrics_type,
    )

  @federated_language.federated_computation()
  def init_fn():
    return federated_language.federated_eval(
        create_all_zero_state, federated_language.SERVER
    )

  @tensorflow_computation.tf_computation(
      local_unfinalized_metrics_type, local_unfinalized_metrics_type
  )
  def get_max_unfinalized_metrics(
      unfinalized_metrics, new_max_unfinalized_metrics
  ):
    return tf.nest.map_structure(
        tf.math.maximum, unfinalized_metrics, new_max_unfinalized_metrics
    )

  @federated_language.federated_computation(
      init_fn.type_signature.result,
      federated_language.FederatedType(
          local_unfinalized_metrics_type, federated_language.CLIENTS
      ),
  )
  def next_fn(state, unfinalized_metrics):
    max_unfinalized_metrics = federated_language.federated_max(
        unfinalized_metrics
    )

    state = federated_language.federated_map(
        get_max_unfinalized_metrics, (state, max_unfinalized_metrics)
    )

    @tensorflow_computation.tf_computation(local_unfinalized_metrics_type)
    def finalizer_computation(unfinalized_metrics):
      if callable(metric_finalizers):
        return metric_finalizers(unfinalized_metrics)
      finalized_metrics = collections.OrderedDict()
      for metric_name, metric_finalizer in metric_finalizers.items():
        finalized_metrics[metric_name] = metric_finalizer(
            unfinalized_metrics[metric_name]
        )
      return finalized_metrics

    current_round_metrics = federated_language.federated_map(
        finalizer_computation, max_unfinalized_metrics
    )
    total_rounds_metrics = federated_language.federated_map(
        finalizer_computation, state
    )

    return measured_process.MeasuredProcessOutput(
        state=state,
        result=federated_language.federated_zip(
            (current_round_metrics, total_rounds_metrics)
        ),
        measurements=federated_language.federated_value(
            (), federated_language.SERVER
        ),
    )

  return aggregation_process.AggregationProcess(init_fn, next_fn)


class FedMultiModelEvalProcessTest(tf.test.TestCase):

  def test_fed_multi_model_eval_process_type_properties(self):
    test_model = _build_test_functional_model()
    model_weights_type = model_weights_lib.weights_type_from_model(test_model)

    unfinalized_metrics = test_model.initialize_metrics_state()
    local_unfinalized_metrics_type = _get_metrics_type(unfinalized_metrics)

    finalized_metrics = test_model.finalize_metrics(unfinalized_metrics)
    finalized_metrics_type = _get_metrics_type(finalized_metrics)

    metics_aggregator = sum_aggregation_factory.SumThenFinalizeFactory(
        test_model.finalize_metrics
    ).create(local_unfinalized_metrics_type)
    metics_aggregator_state_type = (
        metics_aggregator.initialize.type_signature.result.member
    )

    eval_process = fed_multi_model_eval.build_fed_multi_model_eval(
        (test_model, test_model)
    )
    self.assertIsInstance(eval_process, learning_process.LearningProcess)

    expected_model_weights_type = {
        'a': model_weights_type,
        'b': model_weights_type,
    }
    expected_state_type = federated_language.FederatedType(
        composers.LearningAlgorithmState(
            global_model_weights=expected_model_weights_type,
            distributor=(),
            client_work={
                'a': metics_aggregator_state_type,
                'b': metics_aggregator_state_type,
            },
            aggregator=collections.OrderedDict(
                value_sum_process=(), weight_sum_process=()
            ),
            finalizer=(),
        ),
        federated_language.SERVER,
    )
    expected_metrics_type = federated_language.FederatedType(
        collections.OrderedDict(
            distributor=(),
            client_work={
                'a': collections.OrderedDict(
                    eval=collections.OrderedDict(
                        current_round_metrics=finalized_metrics_type,
                        total_rounds_metrics=finalized_metrics_type,
                    )
                ),
                'b': collections.OrderedDict(
                    eval=collections.OrderedDict(
                        current_round_metrics=finalized_metrics_type,
                        total_rounds_metrics=finalized_metrics_type,
                    )
                ),
            },
            aggregator=collections.OrderedDict(mean_value=(), mean_weight=()),
            finalizer=(),
        ),
        federated_language.SERVER,
    )
    self.assertTrue(
        eval_process.initialize.type_signature.is_equivalent_to(
            FunctionType(parameter=None, result=expected_state_type),
        )
    )
    self.assertTrue(
        eval_process.next.type_signature.is_equivalent_to(
            FunctionType(
                parameter=StructType([
                    ('state', expected_state_type),
                    (
                        'client_data',
                        federated_language.FederatedType(
                            SequenceType(
                                StructType([
                                    (
                                        'x',
                                        TensorType(
                                            dtype=np.float32, shape=[None]
                                        ),
                                    ),
                                    (
                                        'y',
                                        TensorType(
                                            dtype=np.float32, shape=[None]
                                        ),
                                    ),
                                ])
                            ),
                            federated_language.CLIENTS,
                        ),
                    ),
                ]),
                result=learning_process.LearningProcessOutput(
                    state=expected_state_type, metrics=expected_metrics_type
                ),
            )
        )
    )
    self.assertTrue(
        eval_process.get_model_weights.type_signature.is_equivalent_to(
            FunctionType(
                parameter=expected_state_type.member,
                result=expected_model_weights_type,
            )
        )
    )
    self.assertTrue(
        eval_process.set_model_weights.type_signature.is_equivalent_to(
            FunctionType(
                parameter=StructType([
                    ('state', expected_state_type.member),
                    ('model_weights', expected_model_weights_type),
                ]),
                result=expected_state_type.member,
            )
        )
    )

  @tensorflow_test_utils.skip_test_for_multi_gpu
  def test_fed_multi_model_eval_process_execution(self):
    test_model = _build_test_functional_model()
    eval_process = fed_multi_model_eval.build_fed_multi_model_eval(
        (test_model, test_model)
    )

    # Update the state with the model weights to be evaluated, and verify that
    # the `get_model_weights` method returns the same model weights.
    state = eval_process.initialize()
    model_weights = {
        'a': model_weights_lib.ModelWeights(trainable=(5.0,), non_trainable=()),
        'b': model_weights_lib.ModelWeights(
            trainable=(10.0,), non_trainable=()
        ),
    }
    new_state = eval_process.set_model_weights(state, model_weights)
    tf.nest.map_structure(
        self.assertAllEqual,
        model_weights,
        eval_process.get_model_weights(new_state),
    )

    def _temp_dict(temps):
      return {
          'x': np.array(temps, dtype=np.float32),
          'y': np.zeros_like(temps, dtype=np.float32),
      }

    clients_data = [
        [_temp_dict([1.0, 10.0, 2.0, 7.0]), _temp_dict([6.0, 11.0, 0.0, 0.0])],
        [_temp_dict([9.0, 12.0, 13.0, 0.0])],
        [_temp_dict([1.0, 0.0, 0.0, 0.0]), _temp_dict([22.0, 23.0, 0.0, 0.0])],
    ]

    output = eval_process.next(new_state, clients_data)
    tf.nest.map_structure(
        self.assertAllEqual,
        model_weights,
        eval_process.get_model_weights(output.state),
    )
    self.assertSequenceEqual(list(output.state.client_work.keys()), ['a', 'b'])
    self.assertSequenceEqual(
        list(output.metrics['client_work'].keys()), ['a', 'b']
    )
    for (
        client_work_state_per_model,
        client_work_metrics_per_model,
        expected_num_over,
    ) in zip(
        output.state.client_work.values(),
        output.metrics['client_work'].values(),
        [9.0, 5.0],
    ):
      _, accumulated_unfinalized_metrics = client_work_state_per_model
      self.assertEqual(
          accumulated_unfinalized_metrics,
          collections.OrderedDict([('num_over', expected_num_over)]),
      )
      self.assertEqual(
          client_work_metrics_per_model,
          collections.OrderedDict(
              eval=collections.OrderedDict(
                  current_round_metrics=collections.OrderedDict(
                      num_over=expected_num_over
                  ),
                  total_rounds_metrics=collections.OrderedDict(
                      num_over=expected_num_over
                  ),
              )
          ),
      )

  def test_fed_multi_model_eval_with_model_distributor(self):
    test_model = _build_test_functional_model()
    model_weights_type = model_weights_lib.weights_type_from_model(test_model)
    model_weights_type = {
        'a': model_weights_type,
        'b': model_weights_type,
    }

    def test_distributor():

      @federated_language.federated_computation()
      def init_fn():
        return federated_language.federated_value((), federated_language.SERVER)

      @federated_language.federated_computation(
          init_fn.type_signature.result,
          federated_language.FederatedType(
              model_weights_type, federated_language.SERVER
          ),
      )
      def next_fn(state, value):
        return measured_process.MeasuredProcessOutput(
            state,
            federated_language.federated_broadcast(value),
            federated_language.federated_value((), federated_language.SERVER),
        )

      return distributors.DistributionProcess(init_fn, next_fn)

    eval_process = fed_multi_model_eval.build_fed_multi_model_eval(
        (test_model, test_model), test_distributor()
    )
    self.assertTrue(
        eval_process.initialize.type_signature.result.member.distributor.is_equivalent_to(
            test_distributor().initialize.type_signature.result.member
        )
    )
    self.assertTrue(
        eval_process.next.type_signature.result.state.member.distributor.is_equivalent_to(
            test_distributor().next.type_signature.result.state.member
        )
    )
    self.assertTrue(
        eval_process.next.type_signature.result.metrics.member.distributor.is_equivalent_to(
            test_distributor().next.type_signature.result.measurements.member
        )
    )

  @tensorflow_test_utils.skip_test_for_multi_gpu
  def test_fed_multi_model_eval_with_metrics_aggregation_process(self):
    test_model = _build_test_functional_model()
    unfinalized_metrics = test_model.initialize_metrics_state()
    local_unfinalized_metrics_type = _get_metrics_type(unfinalized_metrics)
    metric_finalizers = test_model.finalize_metrics
    metrics_aggregation_process = _create_custom_metrics_aggregation_process(
        metric_finalizers, local_unfinalized_metrics_type
    )

    eval_process = fed_multi_model_eval.build_fed_multi_model_eval(
        (test_model, test_model),
        metrics_aggregation_processes=(
            metrics_aggregation_process,
            metrics_aggregation_process,
        ),
    )
    state = eval_process.initialize()
    self.assertEqual(
        state.client_work,
        {
            'a': collections.OrderedDict([('num_over', 0.0)]),
            'b': collections.OrderedDict([('num_over', 0.0)]),
        },
    )

    def _temp_dict(temps):
      return {
          'x': np.array(temps, dtype=np.float32),
          'y': np.zeros_like(temps, dtype=np.float32),
      }

    clients_data = [
        [_temp_dict([1.0, 10.0, 2.0, 7.0]), _temp_dict([6.0, 11.0, 0.0, 0.0])],
        [_temp_dict([9.0, 12.0, 13.0, 0.0])],
        [_temp_dict([1.0, 0.0, 0.0, 0.0]), _temp_dict([22.0, 23.0, 0.0, 0.0])],
    ]

    output = eval_process.next(state, clients_data)
    self.assertEqual(
        output.state.client_work,
        {
            'a': collections.OrderedDict([('num_over', 6.0)]),
            'b': collections.OrderedDict([('num_over', 6.0)]),
        },
    )
    self.assertEqual(
        output.metrics['client_work'],
        {
            'a': collections.OrderedDict(
                eval=collections.OrderedDict(
                    current_round_metrics=collections.OrderedDict(num_over=6.0),
                    total_rounds_metrics=collections.OrderedDict(num_over=6.0),
                )
            ),
            'b': collections.OrderedDict(
                eval=collections.OrderedDict(
                    current_round_metrics=collections.OrderedDict(num_over=6.0),
                    total_rounds_metrics=collections.OrderedDict(num_over=6.0),
                )
            ),
        },
    )

  def test_invalid_metrics_aggregation_process_raises(self):
    test_model = _build_test_functional_model()
    unfinalized_metrics = test_model.initialize_metrics_state()
    local_unfinalized_metrics_type = _get_metrics_type(unfinalized_metrics)
    metrics_aggregator = aggregator.sum_then_finalize(
        test_model.finalize_metrics, local_unfinalized_metrics_type
    )
    with self.assertRaisesRegex(TypeError, 'AggregationProcess'):
      fed_multi_model_eval.build_fed_multi_model_eval(
          (test_model, test_model),
          metrics_aggregation_processes=(
              metrics_aggregator,
              metrics_aggregator,
          ),
      )

  def test_invalid_model_distributor_raises(self):
    test_model = _build_test_functional_model()
    model_distributor = tensorflow_computation.tf_computation(lambda x: x)
    with self.assertRaisesRegex(TypeError, 'DistributionProcess'):
      fed_multi_model_eval.build_fed_multi_model_eval(
          (test_model, test_model), model_distributor=model_distributor
      )


class FunctionalFedMultiModelEvalProcessTest(
    tf.test.TestCase, parameterized.TestCase
):

  def create_test_datasets(self) -> tf.data.Dataset:
    dataset1 = tf.data.Dataset.from_tensor_slices(
        collections.OrderedDict(
            x=[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
            y=[[0.0], [0.0], [1.0], [1.0]],
        )
    )
    dataset2 = tf.data.Dataset.from_tensor_slices(
        collections.OrderedDict(
            x=[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]],
            y=[[1.0], [2.0], [3.0], [4.0]],
        )
    )
    return [dataset1.repeat(3).batch(3), dataset2.repeat(3).batch(3)]

  def test_raises_on_non_functional_model(self):
    with self.assertRaisesRegex(TypeError, 'FunctionalModel'):
      fed_multi_model_eval.build_fed_multi_model_eval(model_fns=(0,))

  @parameterized.named_parameters(
      ('dataset_reduce', loop_builder.LoopImplementation.DATASET_REDUCE),
      ('dataset_iterator', loop_builder.LoopImplementation.DATASET_ITERATOR),
  )
  @mock.patch.object(
      loop_builder,
      'build_training_loop',
      wraps=loop_builder.build_training_loop,
  )
  def test_client_tf_dataset_reduce_fn(self, loop_implementation, mock_method):
    datasets = self.create_test_datasets()
    batch_type = tensorflow_types.to_type(datasets[0].element_spec)
    functional_model = functional.functional_model_from_keras(
        keras_model=model_examples.build_linear_regression_keras_functional_model(
            feature_dims=2
        ),
        loss_fn=keras.losses.MeanSquaredError(),
        input_spec=batch_type,
    )
    fed_multi_model_eval.build_fed_multi_model_eval(
        model_fns=(functional_model,),
        loop_implementation=loop_implementation,
    )
    mock_method.assert_called_once_with(loop_implementation=loop_implementation)

  @parameterized.named_parameters(
      ('dataset_reduce', loop_builder.LoopImplementation.DATASET_REDUCE),
      ('dataset_iterator', loop_builder.LoopImplementation.DATASET_ITERATOR),
  )
  @tensorflow_test_utils.skip_test_for_gpu
  def test_functional_evaluation(self, loop_implementation):
    datasets = self.create_test_datasets()
    batch_type = tensorflow_types.to_type(datasets[0].element_spec)
    loss_fn = keras.losses.MeanSquaredError
    keras_model_fn = functools.partial(
        model_examples.build_linear_regression_keras_functional_model,
        feature_dims=2,
    )

    def build_metrics_fn():
      return collections.OrderedDict(
          loss=keras.metrics.MeanSquaredError(),
          num_examples=counters.NumExamplesCounter(),
          num_batches=counters.NumBatchesCounter(),
      )

    functional_model = functional.functional_model_from_keras(
        keras_model=keras_model_fn(),
        loss_fn=loss_fn(),
        input_spec=batch_type,
        metrics_constructor=build_metrics_fn,
    )
    functional_eval_process = fed_multi_model_eval.build_fed_multi_model_eval(
        (functional_model,), loop_implementation=loop_implementation
    )
    functional_eval_state = functional_eval_process.initialize()
    functional_eval_output = functional_eval_process.next(
        functional_eval_state, datasets
    )
    expected_eval_metrics = collections.OrderedDict(
        loss=4.0, num_examples=24, num_batches=8
    )
    self.assertDictEqual(
        functional_eval_output.metrics['client_work']['a']['eval'],
        collections.OrderedDict(
            current_round_metrics=expected_eval_metrics,
            total_rounds_metrics=expected_eval_metrics,
        ),
    )

  @tensorflow_test_utils.skip_test_for_gpu
  def test_functional_evaluation_with_metrics_aggregation_process(
      self,
  ):
    datasets = self.create_test_datasets()
    batch_type = tensorflow_types.to_type(datasets[0].element_spec)
    loss_fn = keras.losses.MeanSquaredError
    keras_model_fn = functools.partial(
        model_examples.build_linear_regression_keras_functional_model,
        feature_dims=2,
    )

    def build_metrics_fn():
      return collections.OrderedDict(
          loss=keras.metrics.MeanSquaredError(),
          num_examples=counters.NumExamplesCounter(),
          num_batches=counters.NumBatchesCounter(),
      )

    functional_model = functional.functional_model_from_keras(
        keras_model=keras_model_fn(),
        loss_fn=loss_fn(),
        input_spec=batch_type,
        metrics_constructor=build_metrics_fn,
    )
    functional_unfinalized_metrics_type = tensorflow_computation.tf_computation(
        functional_model.initialize_metrics_state
    ).type_signature.result
    functional_eval_process = fed_multi_model_eval.build_fed_multi_model_eval(
        (functional_model,),
        metrics_aggregation_processes=(
            _create_custom_metrics_aggregation_process(
                functional_model.finalize_metrics,
                functional_unfinalized_metrics_type,
            ),
        ),
    )
    functional_eval_state = functional_eval_process.initialize()
    functional_eval_output = functional_eval_process.next(
        functional_eval_state, datasets
    )
    expected_eval_metrics = collections.OrderedDict(
        loss=7.5, num_examples=12, num_batches=4
    )
    self.assertDictEqual(
        functional_eval_output.metrics['client_work']['a']['eval'],
        collections.OrderedDict(
            current_round_metrics=expected_eval_metrics,
            total_rounds_metrics=expected_eval_metrics,
        ),
    )

  def test_invalid_metrics_aggregation_process_raises(self):
    datasets = self.create_test_datasets()
    batch_type = tensorflow_types.to_type(datasets[0].element_spec)
    functional_model = functional.functional_model_from_keras(
        keras_model=model_examples.build_linear_regression_keras_functional_model(
            feature_dims=2
        ),
        loss_fn=keras.losses.MeanSquaredError(),
        input_spec=batch_type,
    )
    with self.assertRaisesRegex(TypeError, 'AggregationProcess'):
      fed_multi_model_eval.build_fed_multi_model_eval(
          (functional_model,), metrics_aggregation_processes=('not_a_process',)
      )


class FedMultiModelEvalProcessFromEvalProcessesTest(tf.test.TestCase):

  def test_multi_model_eval_process_type_properties(
      self,
  ):
    test_model = _build_test_functional_model()
    eval_processes = [fed_eval.build_fed_eval(test_model) for _ in range(2)]
    eval_process = (
        fed_multi_model_eval.build_fed_multi_model_eval_from_processes(
            eval_processes
        )
    )
    self.assertIsInstance(eval_process, learning_process.LearningProcess)

    model_weights_type = model_weights_lib.weights_type_from_model(test_model)

    unfinalized_metrics = test_model.initialize_metrics_state()
    local_unfinalized_metrics_type = _get_metrics_type(unfinalized_metrics)

    finalized_metrics = test_model.finalize_metrics(unfinalized_metrics)
    finalized_metrics_type = _get_metrics_type(finalized_metrics)

    metics_aggregator = sum_aggregation_factory.SumThenFinalizeFactory(
        test_model.finalize_metrics
    ).create(local_unfinalized_metrics_type)
    metics_aggregator_state_type = (
        metics_aggregator.initialize.type_signature.result.member
    )

    expected_model_weights_type = {
        'a': model_weights_type,
        'b': model_weights_type,
    }
    expected_state_type = federated_language.FederatedType(
        composers.LearningAlgorithmState(
            global_model_weights=expected_model_weights_type,
            distributor={'a': (), 'b': ()},
            client_work={
                'a': metics_aggregator_state_type,
                'b': metics_aggregator_state_type,
            },
            aggregator={
                'a': collections.OrderedDict(
                    value_sum_process=(), weight_sum_process=()
                ),
                'b': collections.OrderedDict(
                    value_sum_process=(), weight_sum_process=()
                ),
            },
            finalizer={'a': (), 'b': ()},
        ),
        federated_language.SERVER,
    )
    expected_metrics_type = federated_language.FederatedType(
        collections.OrderedDict(
            distributor={'a': (), 'b': ()},
            client_work={
                'a': collections.OrderedDict(
                    eval=collections.OrderedDict(
                        current_round_metrics=finalized_metrics_type,
                        total_rounds_metrics=finalized_metrics_type,
                    )
                ),
                'b': collections.OrderedDict(
                    eval=collections.OrderedDict(
                        current_round_metrics=finalized_metrics_type,
                        total_rounds_metrics=finalized_metrics_type,
                    )
                ),
            },
            aggregator={
                'a': collections.OrderedDict(mean_value=(), mean_weight=()),
                'b': collections.OrderedDict(mean_value=(), mean_weight=()),
            },
            finalizer={'a': (), 'b': ()},
        ),
        federated_language.SERVER,
    )
    self.assertTrue(
        eval_process.initialize.type_signature.is_equivalent_to(
            FunctionType(parameter=None, result=expected_state_type),
        )
    )
    self.assertTrue(
        eval_process.next.type_signature.is_equivalent_to(
            FunctionType(
                parameter=StructType([
                    ('state', expected_state_type),
                    (
                        'client_data',
                        federated_language.FederatedType(
                            SequenceType(
                                StructType([
                                    (
                                        'x',
                                        TensorType(
                                            dtype=np.float32, shape=[None]
                                        ),
                                    ),
                                    (
                                        'y',
                                        TensorType(
                                            dtype=np.float32, shape=[None]
                                        ),
                                    ),
                                ])
                            ),
                            federated_language.CLIENTS,
                        ),
                    ),
                ]),
                result=learning_process.LearningProcessOutput(
                    state=expected_state_type, metrics=expected_metrics_type
                ),
            )
        )
    )
    self.assertTrue(
        eval_process.get_model_weights.type_signature.is_equivalent_to(
            FunctionType(
                parameter=expected_state_type.member,
                result=expected_model_weights_type,
            )
        )
    )
    self.assertTrue(
        eval_process.set_model_weights.type_signature.is_equivalent_to(
            FunctionType(
                parameter=StructType([
                    ('state', expected_state_type.member),
                    ('model_weights', expected_model_weights_type),
                ]),
                result=expected_state_type.member,
            )
        )
    )

  @tensorflow_test_utils.skip_test_for_multi_gpu
  def test_multi_model_eval_process_execution(self):
    test_model = _build_test_functional_model()
    eval_process = (
        fed_multi_model_eval.build_fed_multi_model_eval_from_processes(
            [fed_eval.build_fed_eval(test_model) for _ in range(2)]
        )
    )

    # Update the state with the model weights to be evaluated, and verify that
    # the `get_model_weights` method returns the same model weights.
    state = eval_process.initialize()
    model_weights = {
        'a': model_weights_lib.ModelWeights(trainable=(5.0,), non_trainable=()),
        'b': model_weights_lib.ModelWeights(
            trainable=(10.0,), non_trainable=()
        ),
    }
    new_state = eval_process.set_model_weights(state, model_weights)
    tf.nest.map_structure(
        self.assertAllEqual,
        model_weights,
        eval_process.get_model_weights(new_state),
    )

    def _temp_dict(temps):
      return {
          'x': np.array(temps, dtype=np.float32),
          'y': np.zeros_like(temps, dtype=np.float32),
      }

    clients_data = [
        [_temp_dict([1.0, 10.0, 2.0, 7.0]), _temp_dict([6.0, 11.0, 0.0, 0.0])],
        [_temp_dict([9.0, 12.0, 13.0, 0.0])],
        [_temp_dict([1.0, 0.0, 0.0, 0.0]), _temp_dict([22.0, 23.0, 0.0, 0.0])],
    ]

    output = eval_process.next(new_state, clients_data)
    tf.nest.map_structure(
        self.assertAllEqual,
        model_weights,
        eval_process.get_model_weights(output.state),
    )
    self.assertSequenceEqual(list(output.state.client_work.keys()), ['a', 'b'])
    self.assertSequenceEqual(
        list(output.metrics['client_work'].keys()), ['a', 'b']
    )
    for (
        client_work_state_per_model,
        client_work_metrics_per_model,
        expected_num_over,
    ) in zip(
        output.state.client_work.values(),
        output.metrics['client_work'].values(),
        [9.0, 5.0],
    ):
      _, accumulated_unfinalized_metrics = client_work_state_per_model
      self.assertEqual(
          accumulated_unfinalized_metrics,
          collections.OrderedDict([('num_over', expected_num_over)]),
      )
      self.assertEqual(
          client_work_metrics_per_model,
          collections.OrderedDict(
              eval=collections.OrderedDict(
                  current_round_metrics=collections.OrderedDict(
                      num_over=expected_num_over
                  ),
                  total_rounds_metrics=collections.OrderedDict(
                      num_over=expected_num_over
                  ),
              )
          ),
      )

  def test_multi_model_eval_process_raises_on_less_than_two_eval_processes(
      self,
  ):
    with self.assertRaisesRegex(
        ValueError, 'At least two evaluation processes must be provided'
    ):
      fed_multi_model_eval.build_fed_multi_model_eval_from_processes(
          [fed_eval.build_fed_eval(_build_test_functional_model())]
      )

  def test_multi_model_eval_process_raises_on_inconsistent_dataset_type(self):
    eval_processes = [
        fed_eval.build_fed_eval(_build_test_functional_model()),
        fed_eval.build_fed_eval(
            test_models.build_functional_linear_regression()
        ),
    ]
    with self.assertRaisesRegex(ValueError, 'same dataset type'):
      fed_multi_model_eval.build_fed_multi_model_eval_from_processes(
          eval_processes
      )


if __name__ == '__main__':
  cpp_execution_contexts.set_sync_local_cpp_execution_context()
  absltest.main()
