from collections.abc import Sequence
import csv
from dataclasses import dataclass
import math
from pathlib import Path
import random


FEATURE_NAMES = (
    "request_rate",
    "path_diversity",
    "error_rate",
    "compute_load",
    "cost_growth",
    "cache_miss_rate",
)

FEATURE_DESCRIPTIONS = {
    "request_rate": "request rate is unusually high",
    "path_diversity": "many distinct paths are being requested",
    "error_rate": "the error rate is elevated",
    "compute_load": "compute utilization is elevated",
    "cost_growth": "estimated cost is growing quickly",
    "cache_miss_rate": "the cache miss rate is elevated",
}

ATTACK_TYPES = (
    "Blast DoW",
    "Continual Inconspicuous DoW",
    "Background Chained DoW",
)
_ATTACK_TYPE_ALIASES = {
    "blast": ATTACK_TYPES[0],
    "blast dow": ATTACK_TYPES[0],
    "continual": ATTACK_TYPES[1],
    "continual inconspicuous": ATTACK_TYPES[1],
    "continual inconspicuous dow": ATTACK_TYPES[1],
    "background chained": ATTACK_TYPES[2],
    "background chained dow": ATTACK_TYPES[2],
}


def normalize_attack_type(value: str) -> str:
    """Map supported attack labels and common short forms to canonical names."""
    normalized = value.strip().casefold()
    try:
        return _ATTACK_TYPE_ALIASES[normalized]
    except KeyError as error:
        raise ValueError(
            "attack_type must be one of: " + ", ".join(ATTACK_TYPES)
        ) from error


@dataclass(frozen=True)
class Sample:
    source_id: str
    features: tuple[float, ...]
    label: int
    feature_names: tuple[str, ...] = FEATURE_NAMES
    attack_type: str | None = None
    cost_usd: float | None = None


def load_samples_from_csv(
    path: str | Path,
    *,
    feature_names: Sequence[str] = FEATURE_NAMES,
) -> list[Sample]:
    """Load normalized feature columns, binary labels, and optional attack types."""
    feature_names = tuple(feature_names)
    if (
        not feature_names
        or len(feature_names) != len(set(feature_names))
        or "label" in feature_names
        or "source_id" in feature_names
        or "attack_type" in feature_names
        or "cost_usd" in feature_names
    ):
        raise ValueError(
            "feature_names must be non-empty, unique, and exclude label/source_id/"
            "attack_type/cost_usd"
        )
    required_columns = (*feature_names, "label")
    samples = []

    with Path(path).open("r", encoding="utf-8-sig", newline="") as dataset:
        reader = csv.DictReader(dataset)
        if reader.fieldnames is None:
            raise ValueError("CSV file is empty or missing a header row")

        missing_columns = [name for name in required_columns if name not in reader.fieldnames]
        if missing_columns:
            raise ValueError(
                f"CSV is missing required columns: {', '.join(missing_columns)}"
            )
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError("CSV contains duplicate column names")

        for row_number, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(f"CSV row {row_number} has more values than headers")

            try:
                features = tuple(float(row[name]) for name in feature_names)
                label_value = float(row["label"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"CSV row {row_number} contains a missing or non-numeric value"
                ) from error

            if any(not 0.0 <= value <= 1.0 for value in features):
                raise ValueError(
                    f"CSV row {row_number} features must be normalized between 0 and 1"
                )
            if label_value not in (0.0, 1.0):
                raise ValueError(f"CSV row {row_number} label must be 0 or 1")

            attack_type = None
            if "attack_type" in reader.fieldnames:
                if label_value == 0:
                    attack_type = "normal"
                else:
                    raw_attack_type = (row.get("attack_type") or "").strip()
                    try:
                        attack_type = normalize_attack_type(raw_attack_type)
                    except ValueError as error:
                        raise ValueError(
                            f"CSV row {row_number} has invalid attack_type "
                            f"{raw_attack_type!r}"
                        ) from error

            cost_usd = None
            if "cost_usd" in reader.fieldnames:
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

            source_id = (row.get("source_id") or "").strip() or f"csv-row-{row_number}"
            samples.append(
                Sample(
                    source_id,
                    features,
                    int(label_value),
                    feature_names,
                    attack_type,
                    cost_usd,
                )
            )

    if not samples:
        raise ValueError("CSV contains no data rows")
    return samples


def _bounded_normal(rng: random.Random, mean: float, spread: float) -> float:
    return min(1.0, max(0.0, rng.gauss(mean, spread)))


def generate_samples(
    count: int,
    *,
    client_id: int,
    seed: int,
    attack_fraction: float = 0.25,
) -> list[Sample]:
    """Create synthetic normalized telemetry; no traffic is sent anywhere."""
    rng = random.Random(seed)
    samples = []
    for index in range(count):
        label = int(rng.random() < attack_fraction)
        if label:
            means = (0.82, 0.78, 0.38, 0.78, 0.76, 0.68)
            spread = 0.14
        else:
            means = (0.22, 0.24, 0.08, 0.30, 0.14, 0.20)
            spread = 0.12

        features = tuple(_bounded_normal(rng, mean, spread) for mean in means)
        source_id = f"demo-client-{client_id}-source-{index % 12:02d}"
        samples.append(Sample(source_id, features, label))
    return samples