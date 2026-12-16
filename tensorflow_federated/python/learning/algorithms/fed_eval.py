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
"""An implementation of stateful federated evaluation."""

import collections
from collections.abc import Mapping
from typing import Optional

import federated_language
import tensorflow as tf

from tensorflow_federated.python.aggregators import mean
from tensorflow_federated.python.common_libs import py_typecheck
from tensorflow_federated.python.core.environments.tensorflow_frontend import tensorflow_computation
from tensorflow_federated.python.core.templates import aggregation_process
from tensorflow_federated.python.core.templates import measured_process
from tensorflow_federated.python.learning import loop_builder
from tensorflow_federated.python.learning.metrics import sum_aggregation_factory
from tensorflow_federated.python.learning.models import functional
from tensorflow_federated.python.learning.models import model_weights as model_weights_lib
from tensorflow_federated.python.learning.models import variable
from tensorflow_federated.python.learning.templates import client_works
from tensorflow_federated.python.learning.templates import composers
from tensorflow_federated.python.learning.templates import distributors
from tensorflow_federated.python.learning.templates import finalizers
from tensorflow_federated.python.learning.templates import learning_process

_AggregationProcess = aggregation_process.AggregationProcess


def _build_functional_local_evaluation(
    model: functional.FunctionalModel,
    model_weights_type: federated_language.StructType,
    client_data_type: federated_language.Type,
    loop_implementation: loop_builder.LoopImplementation = loop_builder.LoopImplementation.DATASET_REDUCE,
) -> federated_language.framework.Computation:
  """Creates client evaluation logic for a functional model.

  This produces an unplaced function that evaluates a
  `tff.learning.models.FunctionalModel` on a `tf.data.Dataset` or tensor client
  dataset. This function can be mapped to placed data.

  The TFF type notation for the returned computation is:

  ```
  (<M, D> → <local_outputs=N>)
  ```

  Where `M` is the model weights type structure, `D` is the client dataset type
  structure, and `N` is the type structure of the local metrics.

  Args:
    model: A `tff.learning.models.FunctionalModel`.
    model_weights_type: The `federated_language.Type` of the model parameters
      that will be used in the forward pass.
    client_data_type: The `federated_language.Type` of one client's dataset.
    loop_implementation: Changes the implementation of the training loop
      generated. See `tff.learning.LoopImplementation` for more details.

  Returns:
    A federated computation (an instance of `federated_language.Computation`)
    that accepts model parameters and client data, and returns the evaluation
    metrics.
  """

  @tensorflow_computation.tf_computation(model_weights_type, client_data_type)
  @tf.function
  def local_eval(weights, dataset):
    def reduce_fn(state, batch):
      metrics_state, num_examples = state
      if isinstance(batch, Mapping):
        x = batch['x']
        y = batch['y']
      else:
        x, y = batch

      batch_output = model.predict_on_batch(weights, x, training=False)
      batch_loss = model.loss(output=batch_output, label=y)
      predictions = tf.nest.flatten(batch_output)[0]
      batch_num_examples = tf.shape(predictions)[0]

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
      return metrics_state, num_examples + tf.cast(batch_num_examples, tf.int64)

    # Track `num_examples` alongside `metrics_state` in the reduction state so
    # TensorFlow's `ReduceDataset` op receives at least one state tensor even
    # when `model.initialize_metrics_state()` is empty.
    dataset_reduce_fn = loop_builder.build_training_loop(
        loop_implementation=loop_implementation
    )
    unfinalized_metrics, _ = dataset_reduce_fn(
        reduce_fn,
        dataset,
        lambda: (
            model.initialize_metrics_state(),
            tf.zeros([], dtype=tf.int64),
        ),
    )
    return unfinalized_metrics

  return local_eval


def _build_functional_fed_eval_client_work(
    model: functional.FunctionalModel,
    metrics_aggregation_process: Optional[_AggregationProcess],
    model_weights_type: federated_language.StructType,
    loop_implementation: loop_builder.LoopImplementation = loop_builder.LoopImplementation.DATASET_REDUCE,
) -> client_works.ClientWorkProcess:
  """Builds a `ClientWorkProcess` that performs model evaluation at clients."""

  def ndarray_to_tensorspec(ndarray):
    return tf.TensorSpec(
        shape=ndarray.shape, dtype=tf.dtypes.as_dtype(ndarray.dtype)
    )

  # Wrap in a `ModelWeights` structure that is required by the `finalizer.`
  weights_type = model_weights_lib.ModelWeights(
      tuple(ndarray_to_tensorspec(w) for w in model.initial_weights[0]),
      tuple(ndarray_to_tensorspec(w) for w in model.initial_weights[1]),
  )
  tuple_weights_type = (weights_type.trainable, weights_type.non_trainable)
  client_data_type = loop_builder.client_data_type_from_input_spec(
      model.input_spec, loop_implementation=loop_implementation
  )
  local_eval = _build_functional_local_evaluation(
      model,
      tuple_weights_type,  # pyrefly: ignore[bad-argument-type]
      client_data_type,
      loop_implementation=loop_implementation,
  )

  if metrics_aggregation_process is None:
    unfinalized_metrics_type = local_eval.type_signature.result
    metrics_factory = sum_aggregation_factory.SumThenFinalizeFactory(
        model.finalize_metrics
    )
    metrics_aggregation_process = metrics_factory.create(
        unfinalized_metrics_type  # pyrefly: ignore[bad-argument-type]
    )
  else:
    py_typecheck.check_type(
        metrics_aggregation_process,
        _AggregationProcess,
        'metrics_aggregation_process',
    )

  @federated_language.federated_computation
  def init_fn():
    return metrics_aggregation_process.initialize()

  @tensorflow_computation.tf_computation(model_weights_type, client_data_type)
  def client_update_computation(model_weights, client_data):
    # Switch to the tuple expected by FunctionalModel.
    tuple_weights = (model_weights.trainable, model_weights.non_trainable)
    return local_eval(tuple_weights, client_data)

  @federated_language.federated_computation(
      init_fn.type_signature.result,
      federated_language.FederatedType(
          model_weights_type, federated_language.CLIENTS
      ),
      federated_language.FederatedType(
          client_data_type,
          federated_language.CLIENTS,
      ),
  )
  def next_fn(state, model_weights, client_data):
    unfinalized_metrics = federated_language.federated_map(
        client_update_computation, (model_weights, client_data)
    )
    metrics_output = metrics_aggregation_process.next(
        state, unfinalized_metrics
    )
    current_round_metrics, total_rounds_metrics = metrics_output.result
    measurements = federated_language.federated_zip(
        collections.OrderedDict(
            eval=collections.OrderedDict(
                current_round_metrics=current_round_metrics,
                total_rounds_metrics=total_rounds_metrics,
            )
        )
    )
    # Return empty result as no model update will be performed for evaluation.
    empty_client_result = federated_language.federated_value(
        client_works.ClientResult(update=(), update_weight=()),
        federated_language.CLIENTS,
    )
    return measured_process.MeasuredProcessOutput(
        metrics_output.state, empty_client_result, measurements
    )

  return client_works.ClientWorkProcess(init_fn, next_fn)


def build_fed_eval(
    model_fn: functional.FunctionalModel,
    model_distributor: Optional[distributors.DistributionProcess] = None,
    metrics_aggregation_process: Optional[
        aggregation_process.AggregationProcess
    ] = None,
    loop_implementation: loop_builder.LoopImplementation = loop_builder.LoopImplementation.DATASET_REDUCE,
) -> learning_process.LearningProcess:
  """Builds a learning process that performs federated evaluation.

  This function creates a `tff.learning.templates.LearningProcess` that performs
  federated evaluation on clients. The learning process has the following
  methods inherited from `tff.learning.templates.LearningProcess`:

  *   `initialize`: A `federated_language.Computation` with type signature `( ->
  S@SERVER)`,
      where `S` is a `tff.learning.templates.LearningAlgorithmState`
      representing the initial state of the server.
  *   `next`: A `federated_language.Computation` with type signature
      `(<S@SERVER, {B*}@CLIENTS> -> <L@SERVER>)` where `S` is a
      `LearningAlgorithmState` whose type matches that of the output
      of `initialize`, and `{B*}@CLIENTS` represents the client datasets, where
      `B` is the type of a single batch. The output `L` contains the updated
      server state, as well as aggregated metrics at the server, including
      client evaluation metrics and any other metrics from distribution and
      aggregation processes.
  *   `get_model_weights`: A `federated_language.Computation` with type
  signature `(S -> M)`,
      where `S` is a `tff.learning.templates.LearningAlgorithmState` whose type
      matches the output of `initialize` and `next`, and `M` represents the type
      of the model weights used during evaluation.
  *   `set_model_weights`: A `federated_language.Computation` with type
  signature
      `(<S, M> -> S)`, where `S` is a
      `tff.learning.templates.LearningAlgorithmState` whose type matches the
      output of `initialize` and `M` represents the type of the model weights
      used during evaluation.

  Each time `next` is called, the server model is broadcast to each client using
  a distributor. Each client evaluates the model and reports local unfinalized
  metrics. The local unfinalized metrics are then aggregated and finalized at
  server using the metrics aggregator. Both current round and total rounds
  metrics will be produced. There are no update of the server model during the
  evaluation process.

  Args:
    model_fn: An instance of a `tff.learning.models.FunctionalModel`.
    model_distributor: An optional `tff.learning.templates.DistributionProcess`
      that broadcasts the model weights on the server to the clients. It must
      support the signature `(input_values@SERVER -> output_values@CLIENTS)` and
      have empty state. If None, the server model is broadcast to the clients
      using the default `federated_language.federated_broadcast`.
    metrics_aggregation_process: An optional `tff.templates.AggregationProcess`
      which aggregates the local unfinalized metrics at clients to server and
      finalizes the metrics at server. The `tff.templates.AggregationProcess`
      accumulates unfinalized metrics across round in the state, and produces a
      tuple of current round metrics and total rounds metrics in the result. If
      None, the `tff.templates.AggregationProcess` created by the
      `SumThenFinalizeFactory` with metric finalizers defined in the model is
      used.
    loop_implementation: Changes the implementation of the training loop
      generated. See `tff.learning.LoopImplementation` for more details.

  Returns:
    A `tff.learning.templates.LearningProcess` performs federated evaluation on
    clients, and returns updated state and metrics.

  Raises:
    TypeError: If any argument type mismatches.
  """
  if not isinstance(model_fn, functional.FunctionalModel):
    raise TypeError(
        '`model_fn` must be an instance '
        f'tff.learning.models.FunctionalModel. Got {type(model_fn)}'
    )

  @tensorflow_computation.tf_computation()
  def initial_model_weights_fn():
    trainable_weights, non_trainable_weights = model_fn.initial_weights
    return model_weights_lib.ModelWeights(
        tuple(tf.convert_to_tensor(w) for w in trainable_weights),
        tuple(tf.convert_to_tensor(w) for w in non_trainable_weights),
    )

  model_weights_type = initial_model_weights_fn.type_signature.result

  if model_distributor is None:
    model_distributor = distributors.build_broadcast_process(model_weights_type)
  else:
    py_typecheck.check_type(
        model_distributor, distributors.DistributionProcess, 'model_distributor'
    )

  client_work = _build_functional_fed_eval_client_work(
      model_fn,
      metrics_aggregation_process,
      model_weights_type,
      loop_implementation=loop_implementation,
  )

  client_work_result_type = federated_language.FederatedType(
      client_works.ClientResult(update=(), update_weight=()),
      federated_language.CLIENTS,
  )
  model_update_type = client_work_result_type.member.update  # pyrefly: ignore[missing-attribute]
  model_update_weight_type = client_work_result_type.member.update_weight  # pyrefly: ignore[missing-attribute]
  model_aggregator_factory = mean.MeanFactory()
  model_aggregator = model_aggregator_factory.create(
      model_update_type, model_update_weight_type
  )

  # The finalizer performs no update on model weights.
  finalizer = finalizers.build_identity_finalizer(
      model_weights_type,
      model_aggregator.next.type_signature.result.result.member,  # pyrefly: ignore[missing-attribute]
  )

  return composers.compose_learning_process(
      initial_model_weights_fn,
      model_distributor,
      client_work,
      model_aggregator,
      finalizer,
  )
