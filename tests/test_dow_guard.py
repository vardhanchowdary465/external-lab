import csv
from pathlib import Path
import tempfile
import unittest

from dow_guard.data import Sample, generate_samples, load_samples_from_csv
from dow_guard.federated import (
    predict_attack_type,
    predict_probability,
    train_federated,
    train_federated_multiclass,
)
from dow_guard.__main__ import _format_simple_result, _format_text_result
from dow_guard.optimizer import optimize_threshold
from dow_guard.pipeline import _infer_attack_subtype, run_dataset, run_demo
from dow_guard.preprocessing import (
    CATEGORICAL_COLUMNS,
    NUMERIC_COLUMNS,
    load_preprocessed_dataset,
    preprocess_dataset,
)


class FederatedTrainingTests(unittest.TestCase):
    def test_training_separates_clear_normal_and_attack_examples(self):
        clients = [
            generate_samples(100, client_id=index, seed=index, attack_fraction=0.5)
            for index in range(1, 4)
        ]
        weights = train_federated(clients)
        normal = (0.1, 0.1, 0.02, 0.1, 0.03, 0.1)
        attack = (0.95, 0.95, 0.8, 0.95, 0.95, 0.9)
        self.assertLess(predict_probability(weights, normal), 0.5)
        self.assertGreater(predict_probability(weights, attack), 0.5)

    def test_multiclass_training_distinguishes_attack_types(self):
        clients = [[], []]
        for index in range(40):
            clients[index % 2].append(
                Sample(
                    f"source-{index}",
                    (0.9,),
                    1,
                    ("signal",),
                    "blast",
                )
            )
            clients[index % 2].append(
                Sample(
                    f"source-{index}",
                    (0.1,),
                    1,
                    ("signal",),
                    "continual",
                )
            )

        weights = train_federated_multiclass(clients, ("blast", "continual"))

        self.assertEqual(predict_attack_type(weights, (0.9,)), "blast")
        self.assertEqual(predict_attack_type(weights, (0.1,)), "continual")


class CsvLoadingTests(unittest.TestCase):
    def test_loads_normalized_features_and_optional_source_id(self):
        csv_content = (
            "request_rate,path_diversity,error_rate,compute_load,cost_growth,"
            "cache_miss_rate,label,source_id\n"
            "0.1,0.2,0.0,0.3,0.1,0.2,0,source-a\n"
            "0.9,0.8,0.7,0.9,0.8,0.7,1,\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.csv"
            path.write_text(csv_content, encoding="utf-8")

            samples = load_samples_from_csv(path)

        self.assertEqual(samples[0].source_id, "source-a")
        self.assertEqual(samples[0].features, (0.1, 0.2, 0.0, 0.3, 0.1, 0.2))
        self.assertEqual(samples[0].label, 0)
        self.assertEqual(samples[1].source_id, "csv-row-3")
        self.assertEqual(samples[1].label, 1)

    def test_rejects_csv_with_missing_feature_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.csv"
            path.write_text("label,bot\n0,False\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "missing required columns"):
                load_samples_from_csv(path)

    def test_rejects_features_outside_normalized_range(self):
        csv_content = (
            "request_rate,path_diversity,error_rate,compute_load,cost_growth,"
            "cache_miss_rate,label\n"
            "1.1,0.2,0.0,0.3,0.1,0.2,0\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.csv"
            path.write_text(csv_content, encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "normalized between 0 and 1"):
                load_samples_from_csv(path)

    def test_rejects_positive_row_without_attack_type(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.csv"
            path.write_text(
                "signal,label,attack_type\n0.9,1,\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "invalid attack_type"):
                load_samples_from_csv(path, feature_names=("signal",))


class DatasetPreprocessingTests(unittest.TestCase):
    def test_preprocessing_normalizes_encodes_and_omits_raw_ips(self):
        headers = (
            "IP,bot,timestamp,SubmitTime,RTT,InvocationDelay,ResponseDelay,"
            "FunctionDuration,ActiveFunctionsAtRequest,ActiveFunctionsAtResponse,"
            "maxcpu,avgcpu,p95maxcpu,vmcorecountbucket,vmmemorybucket,"
            "FunctionId,functionTrigger,vmcategory"
        ).split(",")
        rows = [
            {
                "IP": "192.0.2.10",
                "bot": "False",
                "timestamp": "2022-01-02T03:00:00Z",
                "SubmitTime": "70",
                "RTT": "100",
                "InvocationDelay": "10",
                "ResponseDelay": "5",
                "FunctionDuration": "20",
                "ActiveFunctionsAtRequest": "2",
                "ActiveFunctionsAtResponse": "3",
                "maxcpu": "20",
                "avgcpu": "10",
                "p95maxcpu": "15",
                "vmcorecountbucket": "1",
                "vmmemorybucket": "4",
                "FunctionId": "2",
                "functionTrigger": "http",
                "vmcategory": "Interactive",
            },
            {
                "IP": "192.0.2.10",
                "bot": "True",
                "timestamp": "2022-01-02T15:00:00Z",
                "SubmitTime": "90",
                "RTT": "200",
                "InvocationDelay": "30",
                "ResponseDelay": "15",
                "FunctionDuration": "40",
                "ActiveFunctionsAtRequest": "4",
                "ActiveFunctionsAtResponse": "5",
                "maxcpu": "80",
                "avgcpu": "60",
                "p95maxcpu": "75",
                "vmcorecountbucket": "8",
                "vmmemorybucket": "16",
                "FunctionId": "3",
                "functionTrigger": "storage",
                "vmcategory": "Delay-insensitive",
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "raw.csv"
            output = Path(directory) / "processed.csv"
            with source.open("w", encoding="utf-8", newline="") as dataset:
                writer = csv.DictWriter(dataset, fieldnames=headers)
                writer.writeheader()
                writer.writerows(rows)

            row_count, feature_names = preprocess_dataset(source, output)
            samples = load_preprocessed_dataset(output)

            with output.open("r", encoding="utf-8", newline="") as dataset:
                processed_rows = list(csv.DictReader(dataset))
            processed_content = output.read_text(encoding="utf-8")

        self.assertEqual(row_count, 2)
        self.assertIn("avg_cpu", feature_names)
        self.assertIn("function_trigger_http", feature_names)
        self.assertNotIn("error_rate", feature_names)
        self.assertEqual(processed_rows[0]["avg_cpu"], "0.0")
        self.assertEqual(processed_rows[1]["avg_cpu"], "1.0")
        self.assertNotIn("192.0.2.10", processed_content)
        self.assertEqual(samples[0].source_id, samples[1].source_id)
        self.assertEqual([sample.label for sample in samples], [0, 1])
        self.assertEqual(samples[0].feature_names, feature_names)

    def test_preprocessing_preserves_optional_ground_truth_attack_types(self):
        headers = (
            "IP,bot,timestamp,attack_type,cost_usd,"
            + ",".join(NUMERIC_COLUMNS)
            + ","
            + ",".join(CATEGORICAL_COLUMNS)
        ).split(",")
        rows = []
        for bot, attack_type, cost_usd in (
            ("False", "", "0.01"),
            ("True", "blast", "0.03"),
        ):
            row = {
                "IP": "192.0.2.10",
                "bot": bot,
                "timestamp": "2022-01-02T03:00:00Z",
                "attack_type": attack_type,
                "cost_usd": cost_usd,
                **{column: "1" for column in NUMERIC_COLUMNS},
                **{column: "example" for column in CATEGORICAL_COLUMNS},
            }
            rows.append(row)

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "raw.csv"
            output = Path(directory) / "processed.csv"
            with source.open("w", encoding="utf-8", newline="") as dataset:
                writer = csv.DictWriter(dataset, fieldnames=headers)
                writer.writeheader()
                writer.writerows(rows)

            preprocess_dataset(source, output)
            samples = load_preprocessed_dataset(output)

        self.assertEqual(
            [sample.attack_type for sample in samples],
            ["normal", "Blast DoW"],
        )
        self.assertEqual([sample.cost_usd for sample in samples], [0.01, 0.03])


class OptimizerTests(unittest.TestCase):
    def test_threshold_search_is_deterministic_and_in_range(self):
        scores = [0.1, 0.2, 0.7, 0.8]
        labels = [0, 0, 1, 1]
        first = optimize_threshold(scores, labels, seed=4)
        second = optimize_threshold(scores, labels, seed=4)
        self.assertEqual(first, second)
        self.assertGreaterEqual(first, 0.01)
        self.assertLessEqual(first, 0.99)

    def test_threshold_refinement_finds_best_validation_boundary(self):
        scores = [0.1, 0.2, 0.7, 0.8]
        labels = [0, 0, 1, 1]

        threshold = optimize_threshold(scores, labels, seed=4)

        self.assertEqual(threshold, 0.7)


class PipelineTests(unittest.TestCase):
    def test_demo_returns_explanations_and_recommendations(self):
        result = run_demo(seed=8, samples_per_client=30)
        self.assertEqual(result["mode"], "synthetic offline demonstration")
        self.assertTrue(result["attack_detected"])
        self.assertEqual(result["attack_type"], "simulated_denial_of_wallet")
        self.assertEqual(result["federated_clients"], 5)
        self.assertIn("f1", result["test_metrics"])
        self.assertGreater(result["alert_count"], 0)
        self.assertTrue(result["alerts"][0]["reasons"])
        self.assertTrue(result["alerts"][0]["recommended_actions"])
        self.assertIn("no IPs are blocked", result["mitigation_note"])

    def test_dataset_mode_classifies_and_explains_held_out_sources(self):
        samples = []
        for label in (0, 1):
            for source_index in range(10):
                source_id = f"{label}-{source_index}"
                for _ in range(4):
                    signal = 0.9 if label else 0.1
                    samples.append(
                        Sample(
                            source_id,
                            (signal,),
                            label,
                            ("signal",),
                        )
                    )

        result = run_dataset(samples, seed=3)

        self.assertEqual(result["mode"], "labeled dataset classification")
        self.assertTrue(result["attack_detected"])
        self.assertEqual(
            result["attack_category"], "Denial-of-Wallet (DoW) risk candidate"
        )
        self.assertEqual(result["attack_type"], "unclassified bot-labeled activity")
        self.assertIn("ATTACK OCCURRED", result["summary"])
        self.assertIn("unclassified bot-labeled activity", result["attack_subtypes"])
        self.assertEqual(result["test_metrics"]["f1"], 1.0)
        self.assertEqual(result["test_sources"], 4)
        self.assertTrue(result["alerts"][0]["attack_detected"])
        self.assertEqual(result["alerts"][0]["predicted_class"], "bot")
        self.assertEqual(
            result["alerts"][0]["attack_subtype"],
            "unclassified bot-labeled activity",
        )
        report = _format_text_result(result, alert_limit=1)
        self.assertIn("ATTACK STATUS: ATTACK OCCURRED", report)
        self.assertIn("ATTACK TYPE: unclassified bot-labeled activity", report)
        self.assertIn("COST IMPACT:", report)
        self.assertIn("REASON:", report)
        self.assertIn("bot log-odds", result["alerts"][0]["reasons"][0])
        simple_report = _format_simple_result(result)
        self.assertIn("ATTACK DETECTED", simple_report)
        self.assertIn("COST:", simple_report)
        self.assertIn("ATTACK TYPE:", simple_report)

    def test_dataset_mode_trains_multiclass_attack_type_and_explains_it(self):
        samples = []
        for source_index in range(10):
            for _ in range(4):
                samples.append(
                    Sample(
                        f"normal-{source_index}",
                        (0.1, 0.1),
                        0,
                        ("signal_a", "signal_b"),
                        "normal",
                        0.01,
                    )
                )
        attack_examples = (
            ("Blast DoW", (0.9, 0.1)),
            ("Continual Inconspicuous DoW", (0.1, 0.9)),
            ("Background Chained DoW", (0.9, 0.9)),
        )
        for attack_type, signals in attack_examples:
            for source_index in range(10):
                for _ in range(4):
                    samples.append(
                        Sample(
                            f"{attack_type}-{source_index}",
                            signals,
                            1,
                            ("signal_a", "signal_b"),
                            attack_type,
                            0.03,
                        )
                    )

        result = run_dataset(samples, seed=3)

        self.assertEqual(
            result["attack_type_classes"],
            sorted(attack_type for attack_type, _ in attack_examples),
        )
        self.assertIn("billed_cost_usd", result["cost_impact"])
        self.assertGreater(result["cost_impact"]["billed_cost_usd"], 0)
        self.assertEqual(
            result["alerts"][0]["attack_type_source"],
            "federated multiclass model",
        )
        self.assertTrue(result["alerts"][0]["attack_type_reasons"])
        simple_report = _format_simple_result(result)
        self.assertIn("COST: $", simple_report)
        self.assertIn("INR: not shown", simple_report)
        converted_report = _format_simple_result(result, usd_inr_rate=86.0)
        self.assertIn("INR", converted_report)
        self.assertIn("1 USD = 86 INR", converted_report)
        report = _format_text_result(result, alert_limit=1)
        self.assertIn("Type explanation:", report)


class SubtypeHeuristicTests(unittest.TestCase):
    def test_proxy_scores_identify_burst_like_activity(self):
        sample = Sample(
            "burst",
            (0.95, 0.9, 0.4, 0.3),
            1,
            ("max_cpu", "p95_max_cpu", "avg_cpu", "active_functions_at_request"),
        )

        attack_type, evidence, scores = _infer_attack_subtype(sample)

        self.assertEqual(attack_type, "Blast DoW")
        self.assertIn("max_cpu", evidence)
        self.assertIn("Blast DoW", scores)

    def test_proxy_scores_identify_steady_cpu_activity(self):
        sample = Sample(
            "steady",
            (0.65, 0.7, 0.2),
            1,
            ("avg_cpu", "max_cpu", "active_functions_at_request"),
        )

        attack_type, _, _ = _infer_attack_subtype(sample)

        self.assertEqual(attack_type, "Continual Inconspicuous DoW")

    def test_proxy_scores_identify_background_trigger_with_latency(self):
        sample = Sample(
            "background",
            (1.0, 0.8, 0.7),
            1,
            ("function_trigger_storage", "response_delay", "avg_cpu"),
        )

        attack_type, evidence, _ = _infer_attack_subtype(sample)

        self.assertEqual(attack_type, "Background Chained DoW")
        self.assertIn("function_trigger_storage", evidence)

    def test_heuristic_abstains_without_matching_features(self):
        sample = Sample("unknown", (0.9,), 1, ("signal",))

        attack_type, evidence, scores = _infer_attack_subtype(sample)

        self.assertEqual(attack_type, "unclassified bot-labeled activity")
        self.assertEqual(evidence, [])
        self.assertEqual(scores, {})

    def test_text_report_shows_subtype_evidence_scores_and_alert_threshold(self):
        result = {
            "attack_status": "ATTACK OCCURRED",
            "attack_type": "Blast DoW",
            "attack_category": "Denial-of-Wallet (DoW) risk candidate",
            "cost_impact": {
                "level": "high",
                "relative_score": 80,
            },
            "reason": "max CPU raises bot log-odds",
            "attack_detected": True,
            "type_inference_note": "Heuristic; unvalidated.",
            "test_metrics": {
                "accuracy": 0.9,
                "precision": 0.9,
                "recall": 0.9,
                "f1": 0.9,
            },
            "alerts": [
                {
                    "source_id": "source-1",
                    "attack_type": "Blast DoW",
                    "risk_score": 0.8,
                    "threshold": 0.7,
                    "reasons": ["max CPU raises bot log-odds"],
                    "attack_subtype_basis": ["max_cpu"],
                    "heuristic_scores": {"Blast DoW": 0.8},
                }
            ],
        }

        report = _format_text_result(result, alert_limit=1)

        self.assertIn("threshold=0.7000", report)
        self.assertIn("Type evidence: max_cpu", report)
        self.assertIn("Subtype heuristic scores (not probabilities): Blast DoW=0.8000", report)


if __name__ == "__main__":
    unittest.main()