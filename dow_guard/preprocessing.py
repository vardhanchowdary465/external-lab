import argparse
import csv
from datetime import datetime
import math
import os
from pathlib import Path
import re
import tempfile
from collections.abc import Sequence

from dow_guard.data import Sample, load_samples_from_csv, normalize_attack_type


NUMERIC_COLUMNS = {
    "SubmitTime": "submit_time",
    "RTT": "rtt",
    "InvocationDelay": "invocation_delay",
    "ResponseDelay": "response_delay",
    "FunctionDuration": "function_duration",
    "ActiveFunctionsAtRequest": "active_functions_at_request",
    "ActiveFunctionsAtResponse": "active_functions_at_response",
    "maxcpu": "max_cpu",
    "avgcpu": "avg_cpu",
    "p95maxcpu": "p95_max_cpu",
    "vmcorecountbucket": "vm_core_count_bucket",
    "vmmemorybucket": "vm_memory_bucket",
}
CATEGORICAL_COLUMNS = {
    "FunctionId": "function_id",
    "functionTrigger": "function_trigger",
    "vmcategory": "vm_category",
}
REQUIRED_COLUMNS = (
    "IP",
    "bot",
    "timestamp",
    *NUMERIC_COLUMNS,
    *CATEGORICAL_COLUMNS,
)


def _read_label(value: str, row_number: int) -> int:
    normalized = value.strip().lower()
    if normalized in ("true", "1"):
        return 1
    if normalized in ("false", "0"):
        return 0
    raise ValueError(f"CSV row {row_number} has invalid bot label {value!r}")


def _read_attack_type(row: dict[str, str], row_number: int) -> str:
    if _read_label(row["bot"], row_number) == 0:
        return "normal"
    raw_attack_type = (row.get("attack_type") or "").strip()
    try:
        return normalize_attack_type(raw_attack_type)
    except ValueError as error:
        raise ValueError(
            f"CSV row {row_number} has invalid attack_type {raw_attack_type!r}"
        ) from error


def _read_cost_usd(row: dict[str, str], row_number: int) -> float:
    try:
        cost_usd = float(row["cost_usd"])
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"CSV row {row_number} has a missing or non-numeric cost_usd"
        ) from error
    if not math.isfinite(cost_usd) or cost_usd < 0:
        raise ValueError(
            f"CSV row {row_number} cost_usd must be finite and non-negative"
        )
    return cost_usd


def _read_timestamp_features(value: str, row_number: int) -> tuple[float, float]:
    try:
        timestamp = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"CSV row {row_number} has an invalid timestamp") from error

    hour = (
        timestamp.hour
        + timestamp.minute / 60
        + timestamp.second / 3600
        + timestamp.microsecond / 3_600_000_000
    )
    angle = 2 * math.pi * hour / 24
    return (math.sin(angle) + 1) / 2, (math.cos(angle) + 1) / 2


def _category_feature_name(prefix: str, value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")
    if not slug:
        raise ValueError(f"Cannot create a feature name from category {value!r}")
    return f"{prefix}_{slug}"


def _read_numeric_values(row: dict[str, str], row_number: int) -> dict[str, float]:
    values = {}
    for column in NUMERIC_COLUMNS:
        try:
            value = float(row[column])
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"CSV row {row_number} has a missing or non-numeric {column} value"
            ) from error
        if not math.isfinite(value):
            raise ValueError(f"CSV row {row_number} has a non-finite {column} value")
        values[column] = value
    return values


def _read_categories(row: dict[str, str], row_number: int) -> dict[str, str]:
    categories = {}
    for column in CATEGORICAL_COLUMNS:
        value = row[column].strip()
        if not value:
            raise ValueError(f"CSV row {row_number} has an empty {column} value")
        categories[column] = value
    return categories


def _validate_header(reader: csv.DictReader) -> None:
    if reader.fieldnames is None:
        raise ValueError("CSV file is empty or missing a header row")
    if len(reader.fieldnames) != len(set(reader.fieldnames)):
        raise ValueError("CSV contains duplicate column names")
    missing_columns = [name for name in REQUIRED_COLUMNS if name not in reader.fieldnames]
    if missing_columns:
        raise ValueError(
            f"CSV is missing required columns: {', '.join(missing_columns)}"
        )


def preprocess_dataset(input_path: str | Path, output_path: str | Path) -> tuple[int, tuple[str, ...]]:
    """Normalize measured values and encode categories without retaining IPs."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output paths must be different")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {output_path}")
    if not output_path.parent.is_dir():
        raise FileNotFoundError(f"Output directory does not exist: {output_path.parent}")

    ranges = {column: [math.inf, -math.inf] for column in NUMERIC_COLUMNS}
    categories = {column: set() for column in CATEGORICAL_COLUMNS}
    source_ids: dict[str, str] = {}
    row_count = 0
    has_attack_types = False
    has_cost_usd = False

    with input_path.open("r", encoding="utf-8-sig", newline="") as dataset:
        reader = csv.DictReader(dataset)
        _validate_header(reader)
        has_attack_types = "attack_type" in reader.fieldnames
        has_cost_usd = "cost_usd" in reader.fieldnames
        for row_number, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(f"CSV row {row_number} has more values than headers")
            ip = (row["IP"] or "").strip()
            if not ip:
                raise ValueError(f"CSV row {row_number} has an empty IP value")

            numeric_values = _read_numeric_values(row, row_number)
            row_categories = _read_categories(row, row_number)
            _read_label(row["bot"], row_number)
            if has_attack_types:
                _read_attack_type(row, row_number)
            if has_cost_usd:
                _read_cost_usd(row, row_number)
            _read_timestamp_features(row["timestamp"], row_number)

            source_ids.setdefault(ip, f"source-{len(source_ids) + 1:05d}")
            for column, value in numeric_values.items():
                ranges[column][0] = min(ranges[column][0], value)
                ranges[column][1] = max(ranges[column][1], value)
            for column, value in row_categories.items():
                categories[column].add(value)
            row_count += 1

    if not row_count:
        raise ValueError("CSV contains no data rows")

    feature_names = [*NUMERIC_COLUMNS.values(), "timestamp_hour_sin", "timestamp_hour_cos"]
    category_feature_names = {}
    for column, prefix in CATEGORICAL_COLUMNS.items():
        names = {
            value: _category_feature_name(prefix, value)
            for value in sorted(categories[column])
        }
        if len(set(names.values())) != len(names):
            raise ValueError(f"{column} categories produce duplicate feature names")
        category_feature_names[column] = names
        feature_names.extend(names.values())

    if len(feature_names) != len(set(feature_names)):
        raise ValueError("Generated feature names are not unique")

    output_header = [*feature_names, "label"]
    if has_attack_types:
        output_header.append("attack_type")
    if has_cost_usd:
        output_header.append("cost_usd")
    output_header.append("source_id")
    temporary_path = None
    try:
        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            dir=output_path.parent,
        )
        temporary_path = Path(temporary_name)
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=output_header)
            writer.writeheader()
            with input_path.open("r", encoding="utf-8-sig", newline="") as dataset:
                reader = csv.DictReader(dataset)
                _validate_header(reader)
                for row_number, row in enumerate(reader, start=2):
                    if None in row:
                        raise ValueError(
                            f"CSV row {row_number} has more values than headers"
                        )
                    numeric_values = _read_numeric_values(row, row_number)
                    row_categories = _read_categories(row, row_number)
                    hour_sin, hour_cos = _read_timestamp_features(
                        row["timestamp"], row_number
                    )

                    processed_row = {}
                    for column, feature_name in NUMERIC_COLUMNS.items():
                        minimum, maximum = ranges[column]
                        value = numeric_values[column]
                        processed_row[feature_name] = (
                            (value - minimum) / (maximum - minimum)
                            if maximum > minimum
                            else 0.0
                        )
                    processed_row["timestamp_hour_sin"] = hour_sin
                    processed_row["timestamp_hour_cos"] = hour_cos
                    for column, names in category_feature_names.items():
                        active_name = names[row_categories[column]]
                        for feature_name in names.values():
                            processed_row[feature_name] = int(feature_name == active_name)
                    processed_row["label"] = _read_label(row["bot"], row_number)
                    if has_attack_types:
                        processed_row["attack_type"] = _read_attack_type(row, row_number)
                    if has_cost_usd:
                        processed_row["cost_usd"] = _read_cost_usd(row, row_number)
                    processed_row["source_id"] = source_ids[(row["IP"] or "").strip()]
                    writer.writerow(processed_row)

        os.rename(temporary_path, output_path)
    except Exception:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
        raise

    return row_count, tuple(feature_names)


def load_preprocessed_dataset(path: str | Path) -> list[Sample]:
    """Load a dataset produced by preprocess_dataset with its inferred schema."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as dataset:
        reader = csv.DictReader(dataset)
        _validate_processed_header(reader)
        feature_names = tuple(
            name
            for name in reader.fieldnames
            if name not in ("label", "source_id", "attack_type", "cost_usd")
        )
    return load_samples_from_csv(path, feature_names=feature_names)


def _validate_processed_header(reader: csv.DictReader) -> None:
    if reader.fieldnames is None:
        raise ValueError("CSV file is empty or missing a header row")
    if len(reader.fieldnames) != len(set(reader.fieldnames)):
        raise ValueError("CSV contains duplicate column names")
    for column in ("label", "source_id"):
        if column not in reader.fieldnames:
            raise ValueError(f"Preprocessed CSV is missing required column: {column}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Preprocess a DoW telemetry CSV.")
    parser.add_argument("input", help="Path to the source dataset CSV")
    parser.add_argument("output", help="Path for the normalized output CSV")
    args = parser.parse_args(argv)

    rows, feature_names = preprocess_dataset(args.input, args.output)
    print(f"Processed {rows} rows with {len(feature_names)} features.")
    print(f"Output: {Path(args.output)}")


if __name__ == "__main__":
    main()
