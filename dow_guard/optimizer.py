import random
from collections.abc import Sequence


def _f1(scores: Sequence[float], labels: Sequence[int], threshold: float) -> float:
    true_positive = false_positive = false_negative = 0
    for score, label in zip(scores, labels):
        prediction = int(score >= threshold)
        true_positive += int(prediction == 1 and label == 1)
        false_positive += int(prediction == 1 and label == 0)
        false_negative += int(prediction == 0 and label == 1)
    denominator = 2 * true_positive + false_positive + false_negative
    return (2 * true_positive / denominator) if denominator else 0.0


def optimize_threshold(
    scores: Sequence[float],
    labels: Sequence[int],
    *,
    seed: int = 17,
    population_size: int = 24,
    iterations: int = 35,
) -> float:
    """Use mongoose-inspired search, then refine at observed score boundaries."""
    if not scores or len(scores) != len(labels):
        raise ValueError("scores and labels must be non-empty and have equal length")

    rng = random.Random(seed)
    population = [rng.uniform(0.1, 0.9) for _ in range(population_size)]
    population.extend((0.25, 0.5, 0.75))

    for iteration in range(iterations):
        population.sort(key=lambda value: _f1(scores, labels, value), reverse=True)
        leaders = population[: max(2, population_size // 5)]
        radius = 0.30 * (1.0 - iteration / max(iterations, 1)) + 0.015
        next_population = leaders.copy()
        while len(next_population) < population_size:
            leader = rng.choice(leaders)
            candidate = leader + rng.uniform(-radius, radius)
            next_population.append(min(0.99, max(0.01, candidate)))
        population = next_population

    best_threshold = 0.99
    best_f1 = _f1(scores, labels, best_threshold)
    for threshold in population:
        candidate_f1 = _f1(scores, labels, threshold)
        if (candidate_f1, threshold) > (best_f1, best_threshold):
            best_f1 = candidate_f1
            best_threshold = threshold
    true_positive = false_positive = 0
    groups: dict[float, list[int]] = {}
    for score, label in zip(scores, labels):
        if score >= 0.99:
            true_positive += label
            false_positive += 1 - label
        elif score >= 0.01:
            counts = groups.setdefault(score, [0, 0])
            counts[label] += 1

    total_positive = sum(labels)
    for threshold in sorted(groups, reverse=True):
        group_negative, group_positive = groups[threshold]
        true_positive += group_positive
        false_positive += group_negative
        denominator = 2 * true_positive + false_positive + total_positive - true_positive
        candidate_f1 = 2 * true_positive / denominator if denominator else 0.0
        if (candidate_f1, threshold) > (best_f1, best_threshold):
            best_f1 = candidate_f1
            best_threshold = threshold

    return best_threshold