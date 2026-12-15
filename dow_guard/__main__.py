import argparse
import json
import math
import textwrap

from dow_guard.pipeline import run_dataset, run_demo
from dow_guard.preprocessing import load_preprocessed_dataset


def _format_text_result(result: dict, alert_limit: int) -> str:
    cost_impact = result["cost_impact"]
    lines = [
        f"ATTACK STATUS: {result['attack_status']}",
        f"ATTACK TYPE: {result['attack_type']}",
    ]
    if result.get("attack_category"):
        lines.append(f"ATTACK CATEGORY: {result['attack_category']}")
    if cost_impact.get("billed_cost_usd") is not None:
        lines.append(
            f"COST IMPACT: ${cost_impact['billed_cost_usd']:.2f} USD billed "
            "for flagged rows (not necessarily attack-caused)"
        )
    elif cost_impact["level"] == "not_applicable":
        lines.append("COST IMPACT: not applicable")
    else:
        lines.append(
            f"COST IMPACT: {cost_impact['level'].upper()} relative risk "
            f"({cost_impact['relative_score']}/100; not a currency estimate)"
        )
    lines.append(f"REASON: {result['reason']}")
    if result["attack_detected"]:
        lines.append(
            f"TYPE NOTE: {result.get('type_inference_note', 'Synthetic attack label.')}"
        )
    lines.append(
        f"TEST METRICS: accuracy={result['test_metrics']['accuracy']:.4f}, "
        f"precision={result['test_metrics']['precision']:.4f}, "
        f"recall={result['test_metrics']['recall']:.4f}, "
        f"F1={result['test_metrics']['f1']:.4f}"
    )
    lines.append("TOP ALERTS:")
    for alert in result["alerts"][:max(alert_limit, 0)]:
        lines.append(
            f"- {alert['source_id']}: {alert.get('attack_type', result['attack_type'])}; "
            f"risk={alert['risk_score']:.4f} "
            f"(threshold={alert['threshold']:.4f})"
        )
        for reason in alert["reasons"]:
            lines.append(f"  Reason: {reason}")
        lines.extend(_format_type_details(alert, indent="  "))
    return "\n".join(lines)


def _format_type_details(alert: dict, *, indent: str) -> list[str]:
    lines = [
        f"{indent}Type explanation: {reason}"
        for reason in alert.get("attack_type_reasons", [])
    ]
    evidence = alert.get("attack_subtype_basis", [])
    if evidence:
        lines.append(f"{indent}Type evidence: {', '.join(evidence)}")
    heuristic_scores = alert.get("heuristic_scores", {})
    if heuristic_scores:
        scores = ", ".join(
            f"{label}={score:.4f}"
            for label, score in sorted(
                heuristic_scores.items(),
                key=lambda item: item[1],
                reverse=True,
            )
        )
        lines.append(
            f"{indent}Subtype heuristic scores (not probabilities): {scores}"
        )
    return lines


def _format_inr(amount: float) -> str:
    whole, fraction = f"{amount:.2f}".split(".")
    if len(whole) > 3:
        last_group = whole[-3:]
        prefix = whole[:-3]
        groups = []
        while prefix:
            groups.append(prefix[-2:])
            prefix = prefix[:-2]
        whole = ",".join(reversed(groups)) + "," + last_group
    return f"INR {whole}.{fraction}"


def _format_simple_result(
    result: dict,
    *,
    usd_inr_rate: float | None = None,
) -> str:
    alerts = result["alerts"]
    attack_detected = result["attack_detected"]
    cost_impact = result["cost_impact"]
    attack_type = (
        alerts[0].get("attack_type", result["attack_type"])
        if alerts
        else result["attack_type"]
    )
    lines = [
        f"STATUS: {'ATTACK DETECTED' if attack_detected else 'NO ATTACK DETECTED'}",
        f"ATTACK TYPE: {attack_type}",
        "REASON:",
    ]

    reasons = alerts[0].get("reasons", [])[:2] if alerts else [result["reason"]]
    lines.extend(f"- {reason}" for reason in reasons)
    if alerts and alerts[0].get("attack_type_source"):
        lines.append(f"TYPE BASIS: {alerts[0]['attack_type_source']}")
        lines.extend(_format_type_details(alerts[0], indent=""))

    if cost_impact.get("billed_cost_usd") is not None:
        billed_cost_usd = cost_impact["billed_cost_usd"]
        if usd_inr_rate is None:
            lines.append(
                f"COST: ${billed_cost_usd:,.2f} USD billed for flagged rows"
            )
            lines.append("INR: not shown; supply --usd-inr-rate to convert")
        else:
            billed_cost_inr = billed_cost_usd * usd_inr_rate
            lines.append(
                f"COST: ${billed_cost_usd:,.2f} USD | "
                f"{_format_inr(billed_cost_inr)}"
            )
            lines.append(f"CONVERSION: 1 USD = {usd_inr_rate:g} INR")
        lines.append("NOTE: billed cost for flagged rows; not necessarily attack-caused")
    elif cost_impact["level"] == "not_applicable":
        lines.append("COST: not applicable")
    else:
        lines.append(
            f"COST: {cost_impact['level'].upper()} relative risk "
            f"({cost_impact['relative_score']}/100), not a currency amount"
        )
        lines.append("NOTE: add actual per-row cost_usd charges for a currency total")

    content_width = 72
    border = "+" + "-" * (content_width + 2) + "+"
    boxed_lines = [border, "|" + " " * (content_width + 2) + "|"]
    boxed_lines.append(
        "|"
        + " DoW GUARD | DETECTION REPORT ".center(content_width + 2)
        + "|"
    )
    boxed_lines.extend(("|" + " " * (content_width + 2) + "|", border))
    for line in lines:
        wrapped = textwrap.wrap(
            line,
            width=content_width,
            subsequent_indent="  ",
            break_long_words=True,
        ) or [""]
        boxed_lines.extend(
            f"| {part.ljust(content_width)} |"
            for part in wrapped
        )
    boxed_lines.append(border)
    return "\n".join(boxed_lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify DoW telemetry offline.")
    parser.add_argument(
        "--dataset",
        help="Preprocessed labeled CSV; omit to run the synthetic demo",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json", "simple"),
        default="text",
        help="Output format: text, json, or a compact simple report",
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--samples-per-client", type=int, default=120)
    parser.add_argument("--alerts", type=int, default=8, help="Maximum alerts to print")
    parser.add_argument(
        "--usd-inr-rate",
        type=float,
        help="INR per USD for approximate conversion in simple output",
    )
    args = parser.parse_args()
    if args.usd_inr_rate is not None and (
        not math.isfinite(args.usd_inr_rate) or args.usd_inr_rate <= 0
    ):
        parser.error("--usd-inr-rate must be a finite number greater than zero")

    if args.dataset:
        samples = load_preprocessed_dataset(args.dataset)
        result = run_dataset(samples, seed=args.seed)
    else:
        result = run_demo(seed=args.seed, samples_per_client=args.samples_per_client)
    result["alerts"] = result["alerts"][: max(args.alerts, 0)]
    if args.format == "json":
        print(json.dumps(result, indent=2))
    elif args.format == "simple":
        print(_format_simple_result(result, usd_inr_rate=args.usd_inr_rate))
    else:
        print(_format_text_result(result, args.alerts))


if __name__ == "__main__":
    main()