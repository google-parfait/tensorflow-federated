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
import numpy as np
import tensorflow as tf

from tensorflow_federated.python.core.backends.native import cpp_execution_contexts
from tensorflow_federated.python.core.environments.tensorflow_frontend import tensorflow_computation
from tensorflow_federated.python.core.environments.tensorflow_frontend import tensorflow_types
from tensorflow_federated.python.core.templates import measured_process
from tensorflow_federated.python.learning import client_weight_lib
from tensorflow_federated.python.learning import loop_builder
from tensorflow_federated.python.learning.models import functional
from tensorflow_federated.python.learning.models import model_weights
from tensorflow_federated.python.learning.models import test_models
from tensorflow_federated.python.learning.optimizers import sgdm
from tensorflow_federated.python.learning.templates import client_works
from tensorflow_federated.python.learning.templates import proximal_client_work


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


class ProximalClientWorkComputationTest(
    tf.test.TestCase, parameterized.TestCase
):

  @parameterized.named_parameters(
      (
          'tff_uniform',
          sgdm.build_sgdm(1.0),
          client_weight_lib.ClientWeighting.UNIFORM,
      ),
      (
          'tff_num_examples',
          sgdm.build_sgdm(1.0),
          client_weight_lib.ClientWeighting.NUM_EXAMPLES,
      ),
  )
  def test_type_properties(self, optimizer, weighting):
    model = create_functional_model()
    client_work_process = (
        proximal_client_work.build_functional_model_delta_client_work(
            model=model,
            optimizer=optimizer,
            client_weighting=weighting,
            delta_l2_regularizer=0.1,
            loop_implementation=loop_builder.LoopImplementation.DATASET_REDUCE,
        )
    )
    self.assertIsInstance(client_work_process, client_works.ClientWorkProcess)

    mw_type = model_weights.ModelWeights(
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

    expected_initialize_type = federated_language.FunctionType(
        parameter=None, result=expected_state_type
    )
    expected_initialize_type.check_equivalent_to(
        client_work_process.initialize.type_signature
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
    expected_next_type.check_equivalent_to(
        client_work_process.next.type_signature
    )

  def test_non_functional_model_raises(self):
    with self.assertRaises(TypeError):
      proximal_client_work.build_functional_model_delta_client_work(
          model=create_functional_model,  # pyrefly: ignore[bad-argument-type]
          optimizer=sgdm.build_sgdm(1.0),
          client_weighting=client_weight_lib.ClientWeighting.NUM_EXAMPLES,
          delta_l2_regularizer=0.1,
          loop_implementation=loop_builder.LoopImplementation.DATASET_REDUCE,
      )

  def test_negative_proximal_strength_raises(self):
    with self.assertRaises(ValueError):
      proximal_client_work.build_functional_model_delta_client_work(
          model=create_functional_model(),
          optimizer=sgdm.build_sgdm(1.0),
          client_weighting=client_weight_lib.ClientWeighting.NUM_EXAMPLES,
          delta_l2_regularizer=-1.0,
          loop_implementation=loop_builder.LoopImplementation.DATASET_REDUCE,
      )


class FunctionalProximalClientWorkExecutionTest(
    tf.test.TestCase, parameterized.TestCase
):
  """Tests of the client work of FedProx using a functional model and data."""

  @parameterized.named_parameters(
      ('uniform_weighting', 0.1, client_weight_lib.ClientWeighting.UNIFORM),
      (
          'uniform_weighting_new_prox',
          0.2,
          client_weight_lib.ClientWeighting.UNIFORM,
      ),
      (
          'num_examples_weighting',
          0.1,
          client_weight_lib.ClientWeighting.NUM_EXAMPLES,
      ),
      (
          'num_examples_weighting_new_prox',
          0.2,
          client_weight_lib.ClientWeighting.NUM_EXAMPLES,
      ),
  )
  def test_client_tf(self, expected_norm, weighting):
    model = create_functional_model()
    client_tf = proximal_client_work._build_functional_model_delta_update(
        model=model, weighting=weighting, delta_l2_regularizer=expected_norm
    )
    optimizer = sgdm.build_sgdm(learning_rate=0.1)
    dataset = create_test_dataset()
    client_result, model_output = self.evaluate(
        client_tf(optimizer, model.initial_weights, dataset)
    )
    # Both trainable parameters should have been updated, and we don't return
    # the non-trainable variable.
    for trainable_param in client_result.update:
      self.assertAllGreater(np.linalg.norm(trainable_param), 0.1)
    if weighting == client_weight_lib.ClientWeighting.UNIFORM:
      self.assertEqual(client_result.update_weight, 1.0)
    else:
      self.assertEqual(client_result.update_weight, 12.0)
    self.assertEqual(model_output, {**model_output, **{'num_examples': 12}})
    self.assertBetween(model_output['loss'], np.finfo(np.float32).eps, 10.0)

  @parameterized.named_parameters(('_inf', np.inf), ('_nan', np.nan))
  def test_non_finite_aggregation(self, bad_value):
    model = create_functional_model()
    client_tf = proximal_client_work._build_functional_model_delta_update(
        model=model,
        weighting=client_weight_lib.ClientWeighting.NUM_EXAMPLES,
        delta_l2_regularizer=0.1,
    )
    optimizer = sgdm.build_sgdm(learning_rate=0.1)
    dataset = create_test_dataset()
    trainable_weights, non_trainable_weights = model.initial_weights
    # Replace the trainable bias with a non finitie value.
    init_weights = (
        (trainable_weights[0], tf.constant(bad_value)),
        non_trainable_weights,
    )
    client_outputs = client_tf(optimizer, init_weights, dataset)
    self.assertEqual(self.evaluate(client_outputs[0].update_weight), 0.0)
    self.assertAllClose(
        self.evaluate(client_outputs[0].update), [[[0.0], [0.0]], 0.0]
    )

  def test_custom_metrics_aggregator(self):
    def sum_then_finalize_then_times_two(
        metric_finalizers, local_unfinalized_metrics_type
    ):

      @federated_language.federated_computation(
          federated_language.FederatedType(
              local_unfinalized_metrics_type, federated_language.CLIENTS
          )
      )
      def aggregation_computation(client_local_unfinalized_metrics):
        unfinalized_metrics_sum = federated_language.federated_sum(
            client_local_unfinalized_metrics
        )

        @tensorflow_computation.tf_computation(local_unfinalized_metrics_type)
        def finalizer_computation(unfinalized_metrics):
          return tf.nest.map_structure(
              lambda x: x * 2, metric_finalizers(unfinalized_metrics)
          )

        return federated_language.federated_map(
            finalizer_computation, unfinalized_metrics_sum
        )

      return aggregation_computation

    model = create_functional_model()
    process = proximal_client_work.build_functional_model_delta_client_work(
        model=model,
        optimizer=sgdm.build_sgdm(1.0),
        client_weighting=client_weight_lib.ClientWeighting.NUM_EXAMPLES,
        delta_l2_regularizer=0.1,
        metrics_aggregator=sum_then_finalize_then_times_two,
    )
    client_model_weights = [model.initial_weights]
    client_data = [create_test_dataset().map(lambda d: (d['x'], d['y']))]
    output = process.next(
        process.initialize(), client_model_weights, client_data
    )
    # Train metrics should be multiplied by two by the custom aggregator.
    self.assertEqual(output.measurements['train']['num_examples'], 24)

  def test_delta_regularizer_yields_smaller_model_delta(self):
    model = create_functional_model()
    small_delta_process = (
        proximal_client_work.build_functional_model_delta_client_work(
            model=model,
            optimizer=sgdm.build_sgdm(1.0),
            client_weighting=client_weight_lib.ClientWeighting.NUM_EXAMPLES,
            delta_l2_regularizer=0.01,
        )
    )
    large_delta_process = (
        proximal_client_work.build_functional_model_delta_client_work(
            model=model,
            optimizer=sgdm.build_sgdm(1.0),
            client_weighting=client_weight_lib.ClientWeighting.NUM_EXAMPLES,
            delta_l2_regularizer=1.0,
        )
    )
    client_data = [create_test_dataset().map(lambda d: (d['x'], d['y']))]
    client_model_weights = [model.initial_weights]

    small_delta_output = small_delta_process.next(
        small_delta_process.initialize(), client_model_weights, client_data
    )
    large_delta_output = large_delta_process.next(
        large_delta_process.initialize(), client_model_weights, client_data
    )

    small_delta_update_norm = tf.linalg.global_norm(
        tf.nest.flatten(small_delta_output.result[0].update)
    )
    large_delta_update_norm = tf.linalg.global_norm(
        tf.nest.flatten(large_delta_output.result[0].update)
    )
    self.assertGreater(small_delta_update_norm, large_delta_update_norm)
    self.assertEqual(
        small_delta_output.measurements['train']['num_examples'],
        large_delta_output.measurements['train']['num_examples'],
    )

  @parameterized.named_parameters(
      ('dataset_iterator', loop_builder.LoopImplementation.DATASET_ITERATOR),
      ('dataset_reduce', loop_builder.LoopImplementation.DATASET_REDUCE),
  )
  @mock.patch.object(
      loop_builder,
      'build_training_loop',
      wraps=loop_builder.build_training_loop,
  )
  def test_client_tf_dataset_reduce_fn(self, loop_implementation, mock_method):
    model = create_functional_model()
    client_tf = proximal_client_work._build_functional_model_delta_update(
        model=model,
        weighting=client_weight_lib.ClientWeighting.NUM_EXAMPLES,
        delta_l2_regularizer=0.1,
        loop_implementation=loop_implementation,
    )
    optimizer = sgdm.build_sgdm(learning_rate=0.1)
    dataset = create_test_dataset()
    client_tf(optimizer, model.initial_weights, dataset)
    mock_method.assert_called_once_with(loop_implementation=loop_implementation)

  @parameterized.named_parameters(
      ('simple', sgdm.build_sgdm(1.0)),
      ('momentum', sgdm.build_sgdm(1.0, momentum=0.9)),
  )
  def test_execution_with_optimizer(self, optimizer):
    model = create_functional_model()
    client_work_process = (
        proximal_client_work.build_functional_model_delta_client_work(
            model=model,
            optimizer=optimizer,
            client_weighting=client_weight_lib.ClientWeighting.NUM_EXAMPLES,
            delta_l2_regularizer=0.1,
        )
    )
    client_data = [create_test_dataset().map(lambda d: (d['x'], d['y']))]
    client_model_weights = [model.initial_weights]
    state = client_work_process.initialize()
    output = client_work_process.next(state, client_model_weights, client_data)
    self.assertCountEqual(output.measurements.keys(), ['train'])

  @parameterized.named_parameters(
      ('dataset_iterator', loop_builder.LoopImplementation.DATASET_ITERATOR),
      ('dataset_reduce', loop_builder.LoopImplementation.DATASET_REDUCE),
  )
  def test_functional_client_update_advances_non_trainable_state_across_batches(
      self, loop_implementation
  ):
    feature_dim = 2
    learning_rate = 0.1
    delta_l2_regularizer = 0.1
    base_model = test_models.build_functional_linear_regression(
        feature_dim=feature_dim
    )
    initial_weights = (base_model.initial_weights[0], (np.float32(1.0),))

    @tf.function
    def forward_pass_on_batch(weights, x, training):
      preds = base_model.predict_on_batch(
          (weights[0], ()), x, training=training
      )
      (scale,) = weights[1]
      next_scale = scale + 1.0 if training else scale
      return preds * scale, (next_scale,)

    stateful_model = functional.FunctionalModel(
        initial_weights=initial_weights,
        forward_pass_on_batch_fn=forward_pass_on_batch,
        loss_fn=base_model.loss,
        metrics_fns=(
            base_model.initialize_metrics_state,
            base_model.update_metrics_state,
            base_model.finalize_metrics,
        ),
        input_spec=base_model.input_spec,
    )
    frozen_model = functional.FunctionalModel(
        initial_weights=initial_weights,
        predict_on_batch_fn=stateful_model.predict_on_batch,
        loss_fn=base_model.loss,
        metrics_fns=(
            base_model.initialize_metrics_state,
            base_model.update_metrics_state,
            base_model.finalize_metrics,
        ),
        input_spec=base_model.input_spec,
    )
    dataset = create_test_dataset().map(lambda d: (d['x'], d['y']))
    optimizer = sgdm.build_sgdm(learning_rate=learning_rate)

    stateful_client_tf = (
        proximal_client_work._build_functional_model_delta_update(
            model=stateful_model,
            weighting=client_weight_lib.ClientWeighting.NUM_EXAMPLES,
            delta_l2_regularizer=delta_l2_regularizer,
            loop_implementation=loop_implementation,
        )
    )
    frozen_client_tf = (
        proximal_client_work._build_functional_model_delta_update(
            model=frozen_model,
            weighting=client_weight_lib.ClientWeighting.NUM_EXAMPLES,
            delta_l2_regularizer=delta_l2_regularizer,
            loop_implementation=loop_implementation,
        )
    )
    # Use non-zero initial trainable weights so scaling `preds * scale` changes
    # the gradients across batches.
    non_zero_weights = (
        (
            np.ones([feature_dim, 1], dtype=np.float32),
            np.zeros([1], dtype=np.float32),
        ),
        (np.float32(1.0),),
    )
    stateful_output, _ = stateful_client_tf(
        optimizer, non_zero_weights, dataset
    )
    frozen_output, _ = frozen_client_tf(optimizer, non_zero_weights, dataset)
    self.assertNotAllClose(stateful_output.update, frozen_output.update)


if __name__ == '__main__':
  cpp_execution_contexts.set_sync_local_cpp_execution_context()
  tf.test.main()
