from collections import Counter
import math
import random
from collections.abc import Sequence

from dow_guard.data import ATTACK_TYPES, Sample, generate_samples
from dow_guard.federated import (
    predict_attack_type,
    predict_probability,
    train_federated,
    train_federated_multiclass,
)
from dow_guard.optimizer import optimize_threshold


def _metrics(scores: list[float], labels: list[int], threshold: float) -> dict:
    counts = Counter()
    for score, label in zip(scores, labels):
        prediction = int(score >= threshold)
        counts[(prediction, label)] += 1
    tp = counts[(1, 1)]
    fp = counts[(1, 0)]
    fn = counts[(0, 1)]
    tn = counts[(0, 0)]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": round((tp + tn) / len(labels), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "confusion_matrix": {
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "true_negative": tn,
        },
    }


def _explain(sample: Sample, weights: list[float]) -> list[str]:
    contributions = [
        (weight * value, name, value)
        for name, weight, value in zip(sample.feature_names, weights[1:], sample.features)
    ]
    contributions.sort(key=lambda item: abs(item[0]), reverse=True)
    return [
        f"{name.replace('_', ' ')}={value:.2f} "
        f"{'raises' if impact >= 0 else 'lowers'} bot log-odds by {abs(impact):.3f}"
        for impact, name, value in contributions[:3]
    ]


def _explain_attack_type(
    sample: Sample,
    weights: dict[str, list[float]],
    predicted_type: str,
) -> list[str]:
    competitors = {
        label: class_weights[0]
        + sum(weight * value for weight, value in zip(class_weights[1:], sample.features))
        for label, class_weights in weights.items()
        if label != predicted_type
    }
    competing_type = max(competitors, key=competitors.get)
    type_weights = weights[predicted_type]
    competing_weights = weights[competing_type]
    contributions = [
        (
            (type_weight - competing_weight) * value,
            name,
            value,
        )
        for name, type_weight, competing_weight, value in zip(
            sample.feature_names,
            type_weights[1:],
            competing_weights[1:],
            sample.features,
        )
    ]
    contributions.sort(key=lambda item: abs(item[0]), reverse=True)
    return [
        f"{name.replace('_', ' ')}={value:.2f} "
        f"{'raises' if impact >= 0 else 'lowers'} the {predicted_type} vs "
        f"{competing_type} logit margin by {abs(impact):.3f}"
        for impact, name, value in contributions[:3]
    ]


def _multiclass_metrics(
    predictions: Sequence[str],
    labels: Sequence[str],
    classes: Sequence[str],
) -> dict:
    if not predictions or len(predictions) != len(labels):
        raise ValueError(
            "multiclass predictions and labels must have equal non-zero length"
        )
    confusion = {actual: {predicted: 0 for predicted in classes} for actual in classes}
    for prediction, label in zip(predictions, labels):
        if label not in confusion or prediction not in confusion[label]:
            raise ValueError("multiclass labels and predictions must match classes")
        confusion[label][prediction] += 1

    per_class = {}
    f1_values = []
    for label in classes:
        true_positive = confusion[label][label]
        false_positive = sum(
            confusion[actual][label] for actual in classes if actual != label
        )
        false_negative = sum(
            confusion[label][predicted]
            for predicted in classes
            if predicted != label
        )
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1_values.append(f1)
        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": sum(confusion[label].values()),
        }

    return {
        "accuracy": round(
            sum(prediction == label for prediction, label in zip(predictions, labels))
            / len(labels),
            4,
        ),
        "macro_f1": round(sum(f1_values) / len(f1_values), 4),
        "per_class": per_class,
        "confusion_matrix": confusion,
    }


def _attack_type_details(
    sample: Sample,
    weights: dict[str, list[float]] | None,
) -> dict:
    if weights is not None:
        attack_type = predict_attack_type(weights, sample.features)
        return {
            "attack_type": attack_type,
            "attack_subtype": attack_type,
            "attack_subtype_basis": [],
            "attack_type_reasons": _explain_attack_type(sample, weights, attack_type),
            "actual_attack_type": sample.attack_type,
            "attack_type_source": "federated multiclass model",
        }

    attack_type, basis, scores = _infer_attack_subtype(sample)
    return {
        "attack_type": attack_type,
        "attack_subtype": attack_type,
        "attack_subtype_basis": basis,
        "heuristic_scores": {
            label: round(score, 4) for label, score in scores.items()
        },
        "attack_type_reasons": [],
        "actual_attack_type": sample.attack_type,
        "attack_type_source": "unvalidated heuristic proxy scores",
    }


def _recommendations(sample: Sample) -> list[str]:
    feature_values = dict(zip(sample.feature_names, sample.features))
    actions = ["Notify the service owner and review this source's recent telemetry."]
    if feature_values.get("request_rate", 0.0) >= 0.65:
        actions.append("Consider a temporary, policy-approved rate limit for this source.")
    cpu_load = max(
        feature_values.get(name, 0.0)
        for name in ("compute_load", "max_cpu", "avg_cpu", "p95_max_cpu")
    )
    if (
        cpu_load >= 0.65
        or feature_values.get("cost_growth", 0.0) >= 0.65
    ):
        actions.append("Check budget and scaling guardrails before increasing capacity.")
    return actions


def _infer_attack_subtype(
    sample: Sample,
) -> tuple[str, list[str], dict[str, float]]:
    feature_values = dict(zip(sample.feature_names, sample.features))
    scores = {}
    evidence = {}

    peak_names = ("max_cpu", "p95_max_cpu")
    concurrency_names = (
        "active_functions_at_request",
        "active_functions_at_response",
    )
    peak_values = [feature_values[name] for name in peak_names if name in feature_values]
    concurrency_values = [
        feature_values[name] for name in concurrency_names if name in feature_values
    ]
    blast_signals = peak_values + concurrency_values
    if blast_signals:
        scores[ATTACK_TYPES[0]] = sum(blast_signals) / len(blast_signals)
        evidence[ATTACK_TYPES[0]] = [
            name for name in (*peak_names, *concurrency_names)
            if feature_values.get(name, 0.0) >= 0.65
        ]

    if "avg_cpu" in feature_values and peak_values:
        peak_cpu = sum(peak_values) / len(peak_values)
        sustained_cpu = feature_values["avg_cpu"]
        consistency = 1.0 - abs(peak_cpu - sustained_cpu)
        scores[ATTACK_TYPES[1]] = 0.7 * sustained_cpu + 0.3 * consistency
        evidence[ATTACK_TYPES[1]] = [
            name
            for name in ("avg_cpu", *peak_names)
            if feature_values.get(name, 0.0) >= 0.65
        ]

    background_trigger_names = (
        "function_trigger_notification",
        "function_trigger_storage",
        "function_trigger_stream",
    )
    latency_names = (
        "rtt",
        "invocation_delay",
        "response_delay",
        "function_duration",
    )
    available_triggers = [
        name for name in background_trigger_names if name in feature_values
    ]
    latency_values = [
        feature_values[name] for name in latency_names if name in feature_values
    ]
    if available_triggers and latency_values:
        trigger_score = max(feature_values[name] for name in available_triggers)
        latency_score = sum(latency_values) / len(latency_values)
        scores[ATTACK_TYPES[2]] = 0.7 * trigger_score + 0.3 * latency_score
        evidence[ATTACK_TYPES[2]] = [
            name
            for name in (*available_triggers, *latency_names)
            if feature_values.get(name, 0.0) >= 0.65
        ]

    ranked_scores = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    if (
        not ranked_scores
        or ranked_scores[0][1] < 0.65
        or (
            len(ranked_scores) > 1
            and ranked_scores[0][1] - ranked_scores[1][1] < 0.1
        )
    ):
        return "unclassified bot-labeled activity", [], scores

    attack_type = ranked_scores[0][0]
    return attack_type, evidence[attack_type], scores


def _estimate_cost_impact(sample: Sample) -> dict:
    values = dict(zip(sample.feature_names, sample.features))
    if "cost_growth" in values:
        signals = [
            ("cost_growth", values["cost_growth"], 0.4),
            ("compute_load", values.get("compute_load", 0.0), 0.35),
            ("request_rate", values.get("request_rate", 0.0), 0.25),
        ]
    else:
        cpu_load = max(
            values.get(name, 0.0)
            for name in ("max_cpu", "avg_cpu", "p95_max_cpu")
        )
        active_functions = max(
            values.get(name, 0.0)
            for name in ("active_functions_at_request", "active_functions_at_response")
        )
        signals = [
            ("cpu_utilization", cpu_load, 0.5),
            ("active_functions", active_functions, 0.3),
            ("function_duration", values.get("function_duration", 0.0), 0.2),
        ]

    relative_score = round(100 * sum(value * weight for _, value, weight in signals))
    level = (
        "high"
        if relative_score >= 75
        else "moderate"
        if relative_score >= 45
        else "low"
    )
    basis = [name for name, value, _ in signals if value >= 0.65]
    return {
        "level": level,
        "relative_score": relative_score,
        "currency_estimate": None,
        "basis": basis,
        "note": (
            "Relative cost-risk proxy from normalized utilization/activity; "
            "billing rates and monetary costs are not in the dataset."
        ),
    }


def _aggregate_cost_impact(
    alerts: list[dict],
    *,
    has_actual_cost: bool = False,
) -> dict:
    if not alerts:
        if has_actual_cost:
            return {
                "level": "not_applicable",
                "relative_score": 0,
                "billed_cost_usd": 0.0,
                "currency_estimate": None,
                "note": "No rows were flagged; observed billed cost for flagged rows is $0.00 USD.",
            }
        return {
            "level": "not_applicable",
            "relative_score": 0,
            "currency_estimate": None,
            "note": "No sources were classified as attacks.",
        }

    relative_score = round(
        sum(alert["cost_impact"]["relative_score"] for alert in alerts) / len(alerts)
    )
    level = (
        "high"
        if relative_score >= 75
        else "moderate"
        if relative_score >= 45
        else "low"
    )
    if has_actual_cost:
        billed_cost_usd = round(
            sum(alert["billed_cost_usd"] for alert in alerts),
            6,
        )
        return {
            "level": "reported",
            "relative_score": relative_score,
            "billed_cost_usd": billed_cost_usd,
            "currency_estimate": None,
            "note": (
                "Sum of dataset-provided USD charges for flagged rows; this is "
                "not necessarily the incremental cost caused by an attack."
            ),
        }
    return {
        "level": level,
        "relative_score": relative_score,
        "highest_source_score": max(
            alert["cost_impact"]["relative_score"] for alert in alerts
        ),
        "currency_estimate": None,
        "note": (
            "Relative cost-risk proxy across predicted attack sources; "
            "billing rates and monetary costs are not in the dataset."
        ),
    }


def run_demo(seed: int = 17, samples_per_client: int = 120) -> dict:
    if samples_per_client < 20:
        raise ValueError("samples_per_client must be at least 20")

    clients = [
        generate_samples(
            samples_per_client,
            client_id=client_id,
            seed=seed + client_id,
        )
        for client_id in range(1, 6)
    ]
    validation = generate_samples(
        max(100, samples_per_client), client_id=90, seed=seed + 100
    )
    test_samples = generate_samples(
        max(160, samples_per_client), client_id=91, seed=seed + 200
    )

    weights = train_federated(clients)
    validation_scores = [predict_probability(weights, sample.features) for sample in validation]
    threshold = optimize_threshold(
        validation_scores,
        [sample.label for sample in validation],
        seed=seed,
    )
    test_scores = [predict_probability(weights, sample.features) for sample in test_samples]
    metrics = _metrics(test_scores, [sample.label for sample in test_samples], threshold)

    alerts = []
    for sample, score in zip(test_samples, test_scores):
        if score < threshold:
            continue
        alerts.append(
            {
                "source_id": sample.source_id,
                "attack_detected": True,
                "attack_type": "simulated_denial_of_wallet",
                "risk_score": round(score, 4),
                "threshold": round(threshold, 4),
                "cost_impact": _estimate_cost_impact(sample),
                "reasons": _explain(sample, weights),
                "recommended_actions": _recommendations(sample),
            }
        )
    alerts.sort(key=lambda alert: alert["risk_score"], reverse=True)
    cost_impact = _aggregate_cost_impact(alerts)
    reason = (
        alerts[0]["reasons"][0]
        if alerts
        else "No sample exceeded the tuned alert threshold."
    )

    return {
        "mode": "synthetic offline demonstration",
        "attack_detected": bool(alerts),
        "attack_status": "ATTACK OCCURRED" if alerts else "NO ATTACK DETECTED",
        "attack_type": "simulated_denial_of_wallet" if alerts else "none_detected",
        "cost_impact": cost_impact,
        "reason": reason,
        "summary": (
            f"ATTACK OCCURRED: simulated Denial-of-Wallet activity. "
            f"Relative cost impact: {cost_impact['level']} "
            f"({cost_impact['relative_score']}/100). Reason: {reason}"
            if alerts
            else "NO ATTACK DETECTED in this evaluation set. "
            "Cost impact: not applicable."
        ),
        "federated_clients": len(clients),
        "training_samples_per_client": samples_per_client,
        "optimized_threshold": round(threshold, 4),
        "test_metrics": metrics,
        "alert_count": len(alerts),
        "alerts": alerts,
        "mitigation_note": "Actions are recommendations only; no IPs are blocked and no cloud resources are changed.",
    }


def _split_by_source(
    samples: Sequence[Sample],
    *,
    seed: int,
) -> tuple[dict[str, list[Sample]], dict[str, list[str]], dict[str, list[Sample]]]:
    groups: dict[str, list[Sample]] = {}
    for sample in samples:
        groups.setdefault(sample.source_id, []).append(sample)
    if len(groups) < 6:
        raise ValueError("dataset needs at least six distinct source IDs")

    has_attack_type_labels = any(sample.attack_type is not None for sample in samples)
    if has_attack_type_labels and any(
        sample.label == 1
        and (
            not sample.attack_type
            or sample.attack_type.strip().lower() == "normal"
        )
        for sample in samples
    ):
        raise ValueError("every positive sample must have a ground-truth attack_type")
    if has_attack_type_labels and any(
        sample.label == 1 and sample.attack_type not in ATTACK_TYPES
        for sample in samples
    ):
        raise ValueError(
            "attack_type labels must be one of: " + ", ".join(ATTACK_TYPES)
        )
    has_actual_cost = any(sample.cost_usd is not None for sample in samples)
    if has_actual_cost and any(
        sample.cost_usd is None
        or not math.isfinite(sample.cost_usd)
        or sample.cost_usd < 0
        for sample in samples
    ):
        raise ValueError("cost_usd must be present and non-negative for every row")

    sources_by_stratum: dict[str, list[str]] = (
        {} if has_attack_type_labels else {"0": [], "1": []}
    )
    for source_id, source_samples in groups.items():
        if has_attack_type_labels:
            class_counts = Counter(
                sample.attack_type if sample.label else "normal"
                for sample in source_samples
            )
            stratum = class_counts.most_common(1)[0][0]
        else:
            stratum = str(
                int(sum(sample.label for sample in source_samples) * 2 >= len(source_samples))
            )
        sources_by_stratum.setdefault(stratum, []).append(source_id)

    rng = random.Random(seed)
    split_sources = {"train": [], "validation": [], "test": []}
    for stratum, source_ids in sources_by_stratum.items():
        if len(source_ids) < 3:
            raise ValueError(
                f"dataset needs at least three source IDs for class {stratum!r}"
            )
        rng.shuffle(source_ids)
        train_count = max(1, int(len(source_ids) * 0.70))
        validation_count = max(1, int(len(source_ids) * 0.15))
        if train_count + validation_count >= len(source_ids):
            validation_count = 1
            train_count = len(source_ids) - 2
        split_sources["train"].extend(source_ids[:train_count])
        split_sources["validation"].extend(
            source_ids[train_count : train_count + validation_count]
        )
        split_sources["test"].extend(source_ids[train_count + validation_count :])

    split_samples = {
        split: [sample for source_id in source_ids for sample in groups[source_id]]
        for split, source_ids in split_sources.items()
    }
    for split, split_data in split_samples.items():
        if {sample.label for sample in split_data} != {0, 1}:
            raise ValueError(f"{split} split must contain both label classes")
        if has_attack_type_labels:
            split_types = {
                sample.attack_type
                for sample in split_data
                if sample.label == 1
            }
            all_types = {
                sample.attack_type
                for sample in samples
                if sample.label == 1
            }
            if split_types != all_types:
                raise ValueError(
                    f"{split} split must contain every ground-truth attack_type"
                )
    return split_samples, split_sources, groups


def run_dataset(samples: Sequence[Sample], seed: int = 17) -> dict:
    """Train and evaluate the labeled dataset with source-level holdout."""
    split_samples, split_sources, groups = _split_by_source(samples, seed=seed)
    has_attack_type_labels = any(sample.attack_type is not None for sample in samples)
    has_actual_cost = any(sample.cost_usd is not None for sample in samples)
    attack_type_classes = (
        sorted(
            {
                sample.attack_type
                for sample in samples
                if sample.label == 1 and sample.attack_type is not None
            }
        )
        if has_attack_type_labels
        else []
    )
    if has_attack_type_labels and set(attack_type_classes) != set(ATTACK_TYPES):
        raise ValueError(
            "multi-class detection needs ground-truth labels for all three classes: "
            + ", ".join(ATTACK_TYPES)
        )

    clients = [[] for _ in range(5)]
    rng = random.Random(seed)
    for label in (0, 1):
        source_ids = [
            source_id
            for source_id in split_sources["train"]
            if int(sum(sample.label for sample in groups[source_id]) * 2
                   >= len(groups[source_id])) == label
        ]
        rng.shuffle(source_ids)
        for index, source_id in enumerate(source_ids):
            clients[index % len(clients)].extend(groups[source_id])

    weights = train_federated(clients, rounds=18, local_epochs=2)
    attack_type_weights = None
    if has_attack_type_labels:
        type_clients = [
            [sample for sample in client_samples if sample.label == 1]
            for client_samples in clients
        ]
        attack_type_weights = train_federated_multiclass(
            type_clients,
            attack_type_classes,
            rounds=36,
            local_epochs=2,
        )
    validation = split_samples["validation"]
    validation_scores = [
        predict_probability(weights, sample.features) for sample in validation
    ]
    threshold = optimize_threshold(
        validation_scores,
        [sample.label for sample in validation],
        seed=seed,
    )

    test_samples = split_samples["test"]
    test_scores = [
        predict_probability(weights, sample.features) for sample in test_samples
    ]
    metrics = _metrics(
        test_scores,
        [sample.label for sample in test_samples],
        threshold,
    )
    attack_type_metrics = None
    if attack_type_weights is not None:
        typed_test_samples = [sample for sample in test_samples if sample.label == 1]
        attack_type_predictions = [
            predict_attack_type(attack_type_weights, sample.features)
            for sample in typed_test_samples
        ]
        attack_type_metrics = _multiclass_metrics(
            attack_type_predictions,
            [sample.attack_type for sample in typed_test_samples],
            attack_type_classes,
        )

    alerts_by_source = {}
    flagged_sample_count = 0
    for sample, score in zip(test_samples, test_scores):
        if score < threshold:
            continue
        flagged_sample_count += 1
        alert = alerts_by_source.get(sample.source_id)
        if alert is None:
            alert = {
                "source_id": sample.source_id,
                "attack_detected": True,
                "attack_category": "Denial-of-Wallet (DoW) risk candidate",
                **_attack_type_details(sample, attack_type_weights),
                "predicted_class": "bot",
                "actual_class": "bot" if sample.label else "non_bot",
                "risk_score": round(score, 4),
                "threshold": round(threshold, 4),
                "cost_impact": _estimate_cost_impact(sample),
                "reasons": _explain(sample, weights),
                "recommended_actions": _recommendations(sample),
                "flagged_samples": 0,
                "billed_cost_usd": 0.0 if has_actual_cost else None,
            }
            alerts_by_source[sample.source_id] = alert
        alert["flagged_samples"] += 1
        if sample.cost_usd is not None:
            alert["billed_cost_usd"] = round(
                alert["billed_cost_usd"] + sample.cost_usd,
                6,
            )
        if score > alert["risk_score"]:
            alert["risk_score"] = round(score, 4)
            alert["actual_class"] = "bot" if sample.label else "non_bot"
            alert.update(_attack_type_details(sample, attack_type_weights))
            alert["cost_impact"] = _estimate_cost_impact(sample)
            alert["reasons"] = _explain(sample, weights)
            alert["recommended_actions"] = _recommendations(sample)
    alerts = list(alerts_by_source.values())
    alerts.sort(key=lambda alert: alert["risk_score"], reverse=True)
    subtype_counts = Counter(alert["attack_subtype"] for alert in alerts)
    subtype_summary = ", ".join(
        f"{subtype} ({count} source{'s' if count != 1 else ''})"
        for subtype, count in sorted(subtype_counts.items())
    )
    cost_impact = _aggregate_cost_impact(
        alerts,
        has_actual_cost=has_actual_cost,
    )
    reason = (
        alerts[0]["reasons"][0]
        if alerts
        else "No source exceeded the tuned alert threshold."
    )
    cost_summary = (
        f"Observed billed cost: ${cost_impact['billed_cost_usd']:.2f} USD "
        "for flagged rows."
        if cost_impact.get("billed_cost_usd") is not None
        else f"Relative cost impact: {cost_impact['level']} "
             f"({cost_impact['relative_score']}/100)."
    )

    return {
        "mode": "labeled dataset classification",
        "positive_label": "bot (treated as the attack class)",
        "attack_detected": bool(alerts),
        "attack_status": "ATTACK OCCURRED" if alerts else "NO ATTACK DETECTED",
        "attack_category": (
            "Denial-of-Wallet (DoW) risk candidate" if alerts else "none_detected"
        ),
        "attack_type": (
            subtype_counts.most_common(1)[0][0] if alerts else "none_detected"
        ),
        "attack_subtypes": dict(subtype_counts),
        "cost_impact": cost_impact,
        "reason": reason,
        "summary": (
            f"ATTACK OCCURRED: {subtype_summary}. "
            f"{cost_summary} Reason: {reason}"
            if alerts
            else "NO ATTACK DETECTED in the held-out test set. "
            "Cost impact: not applicable."
        ),
        "type_inference_note": (
            "Attack types are predicted by a federated softmax classifier trained "
            "on the supplied ground-truth attack_type labels."
            if has_attack_type_labels
            else "Subtype scores are unvalidated telemetry proxies, not trained "
                 "research models or ground-truth labels. This data does not show "
                 "request sequences or function-call chains, so inconspicuous and "
                 "chained attack types cannot be verified."
        ),
        "attack_type_classes": attack_type_classes,
        "attack_type_metrics": attack_type_metrics,
        "split_strategy": "70/15/15 source-ID holdout",
        "federated_clients": len(clients),
        "training_samples": len(split_samples["train"]),
        "validation_samples": len(validation),
        "test_samples": len(test_samples),
        "test_sources": len(split_sources["test"]),
        "optimized_threshold": round(threshold, 4),
        "test_metrics": metrics,
        "alert_count": len(alerts),
        "flagged_sample_count": flagged_sample_count,
        "alerts": alerts,
        "mitigation_note": "Explanations are additive logistic-regression contributions, not causal proof. Actions are recommendations only; no IPs are blocked and no cloud resources are changed.",
    }