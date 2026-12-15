import math
from collections.abc import Sequence

from dow_guard.data import Sample


def _sigmoid(value: float) -> float:
    value = max(-30.0, min(30.0, value))
    return 1.0 / (1.0 + math.exp(-value))


def _probability(weights: Sequence[float], features: Sequence[float]) -> float:
    if len(weights) != len(features) + 1:
        raise ValueError("model weights do not match the feature count")
    return _sigmoid(weights[0] + sum(w * x for w, x in zip(weights[1:], features)))


def train_federated(
    clients: Sequence[Sequence[Sample]],
    *,
    rounds: int = 18,
    local_epochs: int = 2,
    learning_rate: float = 0.18,
    regularization: float = 0.001,
) -> list[float]:
    """Train logistic regression with FedAvg; only client weights are aggregated."""
    samples = [sample for client_samples in clients for sample in client_samples]
    if not samples:
        raise ValueError("clients must contain at least one sample")
    feature_names = samples[0].feature_names
    feature_count = len(samples[0].features)
    if len(feature_names) != feature_count or any(
        len(sample.features) != feature_count or sample.feature_names != feature_names
        for sample in samples
    ):
        raise ValueError("all samples must use the same feature names and feature count")
    global_weights = [0.0] * (feature_count + 1)

    for _ in range(rounds):
        weighted_updates = [0.0] * len(global_weights)
        total_samples = 0
        for client_samples in clients:
            if not client_samples:
                continue
            local_weights = global_weights.copy()
            for _ in range(local_epochs):
                gradients = [0.0] * len(local_weights)
                for sample in client_samples:
                    error = _probability(local_weights, sample.features) - sample.label
                    gradients[0] += error
                    for feature_index, value in enumerate(sample.features, start=1):
                        gradients[feature_index] += error * value
                sample_count = len(client_samples)
                gradients[0] /= sample_count
                for feature_index in range(1, len(gradients)):
                    gradients[feature_index] = (
                        gradients[feature_index] / sample_count
                        + regularization * local_weights[feature_index]
                    )
                local_weights = [
                    weight - learning_rate * gradient
                    for weight, gradient in zip(local_weights, gradients)
                ]

            client_size = len(client_samples)
            for index, weight in enumerate(local_weights):
                weighted_updates[index] += weight * client_size
            total_samples += client_size

        if total_samples:
            global_weights = [value / total_samples for value in weighted_updates]

    return global_weights


def predict_probability(weights: Sequence[float], features: Sequence[float]) -> float:
    return _probability(weights, features)


def _softmax_probabilities(
    weights: dict[str, Sequence[float]],
    features: Sequence[float],
) -> dict[str, float]:
    if not weights:
        raise ValueError("multiclass model must contain at least one class")
    if any(len(class_weights) != len(features) + 1 for class_weights in weights.values()):
        raise ValueError("model weights do not match the feature count")
    logits = {
        label: weights[label][0]
        + sum(weight * value for weight, value in zip(weights[label][1:], features))
        for label in weights
    }
    maximum = max(logits.values())
    exponentials = {label: math.exp(value - maximum) for label, value in logits.items()}
    denominator = sum(exponentials.values())
    return {label: value / denominator for label, value in exponentials.items()}


def train_federated_multiclass(
    clients: Sequence[Sequence[Sample]],
    classes: Sequence[str],
    *,
    rounds: int = 18,
    local_epochs: int = 2,
    learning_rate: float = 0.18,
    regularization: float = 0.001,
) -> dict[str, list[float]]:
    """Train a softmax classifier with FedAvg over labeled attack samples."""
    classes = tuple(classes)
    if len(classes) < 2 or len(classes) != len(set(classes)):
        raise ValueError("classes must contain at least two unique attack types")
    if any(not label.strip() or label.lower() == "normal" for label in classes):
        raise ValueError("classes must contain non-empty attack types other than normal")

    samples = [sample for client_samples in clients for sample in client_samples]
    if not samples:
        raise ValueError("clients must contain at least one sample")
    feature_names = samples[0].feature_names
    feature_count = len(samples[0].features)
    if len(feature_names) != feature_count or any(
        len(sample.features) != feature_count or sample.feature_names != feature_names
        for sample in samples
    ):
        raise ValueError("all samples must use the same feature names and feature count")
    if any(sample.label != 1 or sample.attack_type not in classes for sample in samples):
        raise ValueError("multiclass training samples must have a known attack_type label")
    if set(sample.attack_type for sample in samples) != set(classes):
        raise ValueError("training samples must contain every attack_type class")

    global_weights = {
        label: [0.0] * (feature_count + 1)
        for label in classes
    }
    for _ in range(rounds):
        weighted_updates = {
            label: [0.0] * (feature_count + 1)
            for label in classes
        }
        total_samples = 0
        for client_samples in clients:
            if not client_samples:
                continue
            local_weights = {
                label: class_weights.copy()
                for label, class_weights in global_weights.items()
            }
            for _ in range(local_epochs):
                gradients = {
                    label: [0.0] * (feature_count + 1)
                    for label in classes
                }
                for sample in client_samples:
                    probabilities = _softmax_probabilities(
                        local_weights,
                        sample.features,
                    )
                    for label in classes:
                        error = probabilities[label] - int(sample.attack_type == label)
                        gradients[label][0] += error
                        for feature_index, value in enumerate(sample.features, start=1):
                            gradients[label][feature_index] += error * value

                sample_count = len(client_samples)
                for label in classes:
                    gradients[label][0] /= sample_count
                    for feature_index in range(1, feature_count + 1):
                        gradients[label][feature_index] = (
                            gradients[label][feature_index] / sample_count
                            + regularization * local_weights[label][feature_index]
                        )
                    local_weights[label] = [
                        weight - learning_rate * gradient
                        for weight, gradient in zip(
                            local_weights[label],
                            gradients[label],
                        )
                    ]

            client_size = len(client_samples)
            for label in classes:
                for index, weight in enumerate(local_weights[label]):
                    weighted_updates[label][index] += weight * client_size
            total_samples += client_size

        if total_samples:
            global_weights = {
                label: [value / total_samples for value in weighted_updates[label]]
                for label in classes
            }

    return global_weights


def predict_multiclass_probabilities(
    weights: dict[str, Sequence[float]],
    features: Sequence[float],
) -> dict[str, float]:
    """Return one softmax probability per attack-type class."""
    return _softmax_probabilities(weights, features)


def predict_attack_type(
    weights: dict[str, Sequence[float]],
    features: Sequence[float],
) -> str:
    probabilities = predict_multiclass_probabilities(weights, features)
    return max(probabilities, key=probabilities.get)