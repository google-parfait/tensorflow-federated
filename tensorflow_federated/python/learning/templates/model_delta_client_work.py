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
"""An implementation of model delta `ClientWork` template.

The term 'model delta' refers to difference between the model weights at the
start and the end of local training. This is for used for example in the
implementation of the generalized FedAvg algorithm implemented in
`tff.learning.algorithms.build_weighted_fed_avg`.
"""

import collections
from collections.abc import Mapping
from typing import Any, Optional

import federated_language
import tensorflow as tf

from tensorflow_federated.python.common_libs import py_typecheck
from tensorflow_federated.python.core.environments.tensorflow_frontend import tensorflow_computation
from tensorflow_federated.python.core.environments.tensorflow_frontend import tensorflow_types
from tensorflow_federated.python.core.templates import measured_process
from tensorflow_federated.python.learning import client_weight_lib
from tensorflow_federated.python.learning import loop_builder
from tensorflow_federated.python.learning import tensor_utils
from tensorflow_federated.python.learning.metrics import aggregator
from tensorflow_federated.python.learning.metrics import types
from tensorflow_federated.python.learning.models import functional
from tensorflow_federated.python.learning.models import model_weights as model_weights_lib
from tensorflow_federated.python.learning.models import variable
from tensorflow_federated.python.learning.optimizers import optimizer as optimizer_base
from tensorflow_federated.python.learning.templates import client_works

# System metric name for tracking non-finite client deltas.
NUM_NON_FINITE_CLIENTS_KEY = 'num_non_finite_clients'


def augment_metric_finalizers(metric_finalizers):
  """Augments metric finalizers with system-level metrics.

  The client update functions add system metrics (e.g.,
  `num_non_finite_clients`) to the unfinalized metrics. This function ensures
  the corresponding finalizers are also present, maintaining consistency for
  the metrics aggregation pipeline.

  Args:
    metric_finalizers: Either an `OrderedDict` of metric name to finalizer or a
      callable `finalize_metrics` function (for `FunctionalModel`).

  Returns:
    Augmented metric finalizers with system metric entries added.
  """
  if callable(metric_finalizers):
    original_finalize_fn = metric_finalizers

    @tf.function
    def augmented_finalize_fn(unfinalized_metrics):
      model_metrics = collections.OrderedDict(
          (k, v)
          for k, v in unfinalized_metrics.items()
          if k != NUM_NON_FINITE_CLIENTS_KEY
      )
      finalized = original_finalize_fn(model_metrics)
      finalized[NUM_NON_FINITE_CLIENTS_KEY] = unfinalized_metrics[  # pyrefly: ignore[unsupported-operation]
          NUM_NON_FINITE_CLIENTS_KEY
      ]
      return finalized

    return augmented_finalize_fn
  else:
    metric_finalizers[NUM_NON_FINITE_CLIENTS_KEY] = tf.function(lambda x: x)
    return metric_finalizers


def _choose_client_weight(weighting, has_non_finite_delta, num_examples):
  if has_non_finite_delta > 0:
    return tf.constant(0.0, tf.float32)
  else:
    if weighting == client_weight_lib.ClientWeighting.NUM_EXAMPLES:
      return tf.cast(num_examples, tf.float32)
    elif weighting == client_weight_lib.ClientWeighting.UNIFORM:
      return tf.constant(1.0, tf.float32)
    else:
      raise ValueError(f'Unexpected weighting argument: {weighting}')


def build_functional_model_delta_update(
    model: functional.FunctionalModel,
    *,
    weighting: client_weight_lib.ClientWeighting,
    loop_implementation: loop_builder.LoopImplementation,
):
  """Creates client update logic in FedAvg.

  Args:
    model: A `tff.learning.models.FunctionalModel`.
    weighting: A `tff.learning.ClientWeighting` value.
    loop_implementation: Changes the implementation of the training loop
      generated. See `tff.learning.LoopImplementation` for more details.

  Returns:
    A `tf.function`.
  """

  @tf.function
  def client_update_fn(
      optimizer: optimizer_base.Optimizer,
      initial_weights: Any,
      dataset: Any,
  ):
    initial_trainable_weights, initial_non_trainable_weights = initial_weights
    trainable_tensor_specs = tf.nest.map_structure(
        tf.TensorSpec.from_tensor,
        tuple(tf.nest.flatten(initial_trainable_weights)),
    )

    def reduce_func(training_state, batch):
      model_weights, optimizer_state, metrics_state, num_examples = (
          training_state
      )
      trainable_weights, non_trainable_weights = model_weights
      if isinstance(batch, Mapping):
        x = batch['x']
        y = batch['y']
      else:
        x, y = batch

      with tf.GradientTape() as tape:
        # Must explicitly watch non-tf.Variable tensors.
        tape.watch(trainable_weights)
        batch_output, non_trainable_weights = model.forward_pass_on_batch(
            model_weights, x, training=True
        )
        batch_loss = model.loss(output=batch_output, label=y)

      gradients = tape.gradient(batch_loss, trainable_weights)
      optimizer_state, trainable_weights = optimizer.next(
          optimizer_state, trainable_weights, gradients
      )
      predictions = tf.nest.flatten(batch_output)[0]
      batch_num_examples = tf.shape(predictions)[0]
      num_examples += tf.cast(batch_num_examples, tf.int64)
      model_weights = (trainable_weights, non_trainable_weights)

      # TODO: b/272099796 - Update `update_metrics_state` of FunctionalModel
      metrics_state = model.update_metrics_state(
          metrics_state,
          batch_output=variable.BatchOutput(
              loss=batch_loss,
              predictions=batch_output,
              num_examples=batch_num_examples,
          ),
          labels=y,
      )
      return model_weights, optimizer_state, metrics_state, num_examples

    initial_training_state = tf.function(
        lambda: (
            (initial_trainable_weights, initial_non_trainable_weights),
            optimizer.initialize(trainable_tensor_specs),
            model.initialize_metrics_state(),
            tf.constant(0, tf.int64),  # num_examples
        )
    )

    ds_reduce_fn = loop_builder.build_training_loop(
        loop_implementation=loop_implementation
    )
    final_training_state = ds_reduce_fn(
        reduce_func, dataset, initial_training_state
    )
    model_weights, _, metrics_state, num_examples = final_training_state
    trainable_weights, _ = model_weights
    # After all local batches, compute the delta between the trained model
    # and the initial incoming model weights.
    client_model_update = tf.nest.map_structure(
        tf.subtract, initial_trainable_weights, trainable_weights
    )
    client_model_update, has_non_finite_delta = (
        tensor_utils.zero_all_if_any_non_finite(client_model_update)
    )
    # If there are any non-finite model weights values, we set the
    # `client_weight` to zero so that this client does not contribute to the
    # aggregated model deltas at the server. We also reset the client local
    # metrics by `initialize_metrics_state`, so that these non-finite training
    # metrics are excluded from the aggregated metrics at the server.
    client_weight = _choose_client_weight(
        weighting, has_non_finite_delta, num_examples
    )
    unfinalized_metrics = (
        model.initialize_metrics_state()
        if has_non_finite_delta > 0
        else metrics_state
    )
    unfinalized_metrics = collections.OrderedDict(unfinalized_metrics)
    unfinalized_metrics[NUM_NON_FINITE_CLIENTS_KEY] = tf.cast(
        has_non_finite_delta, tf.int32
    )

    return (
        client_works.ClientResult(
            update=client_model_update, update_weight=client_weight
        ),
        unfinalized_metrics,
    )

  return client_update_fn


def build_functional_model_delta_client_work(
    *,
    model: functional.FunctionalModel,
    optimizer: optimizer_base.Optimizer,
    client_weighting: client_weight_lib.ClientWeighting,
    metrics_aggregator: Optional[types.MetricsAggregatorType] = None,
    loop_implementation: loop_builder.LoopImplementation = loop_builder.LoopImplementation.DATASET_REDUCE,
) -> client_works.ClientWorkProcess:
  """Creates a `ClientWorkProcess` for federated averaging.

  This accepts `tff.learning.models.FunctionalModel` and
  `tff.learning.optimizers.Optimizer` type arguments, resulting in TensorFlow
  graphs that do not contain `tf.Variable` operations.

  Args:
    model: A `tff.learning.models.FunctionalModel` to train.
    optimizer: A `tff.learning.optimizers.Optimizer` to use for local, on-client
      optimization.
    client_weighting:  A `tff.learning.ClientWeighting` value.
    metrics_aggregator: A function that takes in the metric finalizers (i.e.,
      `tff.learning.models.FunctionalModel.finalize_metrics`) and returns a
      `federated_language.Computation` for aggregating the unfinalized metrics.
      If `None`, this is set to `tff.learning.metrics.sum_then_finalize`.
    loop_implementation: Changes the implementation of the training loop
      generated. See `tff.learning.LoopImplementation` for more details.

  Returns:
    A `ClientWorkProcess`.
  """
  py_typecheck.check_type(model, functional.FunctionalModel)
  py_typecheck.check_type(optimizer, optimizer_base.Optimizer)
  py_typecheck.check_type(client_weighting, client_weight_lib.ClientWeighting)
  data_type = loop_builder.client_data_type_from_input_spec(
      model.input_spec, loop_implementation=loop_implementation
  )

  def ndarray_to_tensorspec(ndarray):
    return tf.TensorSpec(
        shape=ndarray.shape, dtype=tf.dtypes.as_dtype(ndarray.dtype)
    )

  # Wrap in a `ModelWeights` structure that is required by the `finalizer.`
  weights_spec = model_weights_lib.ModelWeights(
      tuple(ndarray_to_tensorspec(w) for w in model.initial_weights[0]),
      tuple(ndarray_to_tensorspec(w) for w in model.initial_weights[1]),
  )
  weights_type = tensorflow_types.to_type(weights_spec)

  @tensorflow_computation.tf_computation(weights_type, data_type)
  def client_update_computation(initial_model_weights, dataset):
    # Switch to the tuple expected by FunctionalModel.
    initial_model_weights = (
        initial_model_weights.trainable,
        initial_model_weights.non_trainable,
    )
    client_update = build_functional_model_delta_update(
        model=model,
        weighting=client_weighting,
        loop_implementation=loop_implementation,
    )
    return client_update(optimizer, initial_model_weights, dataset)

  @federated_language.federated_computation
  def init_fn():
    # Empty tuple means "no state" / stateless.
    return federated_language.federated_value((), federated_language.SERVER)

  if metrics_aggregator is None:
    metrics_aggregator = aggregator.sum_then_finalize

  @federated_language.federated_computation(
      federated_language.FederatedType((), federated_language.SERVER),
      federated_language.FederatedType(
          weights_type, federated_language.CLIENTS
      ),
      federated_language.FederatedType(data_type, federated_language.CLIENTS),
  )
  def next_fn(state, weights, client_data):
    client_result, unfinalized_metrics = federated_language.federated_map(
        client_update_computation, (weights, client_data)
    )
    metrics_aggregation_fn = metrics_aggregator(
        augment_metric_finalizers(model.finalize_metrics)
    )
    finalized_training_metrics = metrics_aggregation_fn(unfinalized_metrics)
    measurements = federated_language.federated_zip(
        collections.OrderedDict(train=finalized_training_metrics)
    )
    return measured_process.MeasuredProcessOutput(
        state, client_result, measurements
    )

  return client_works.ClientWorkProcess(init_fn, next_fn)
