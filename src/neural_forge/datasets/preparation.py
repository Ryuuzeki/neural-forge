"""Immutable split manifests and training-only numeric preprocessing."""

import json
import math
import random
import shutil
from collections import defaultdict
from contextlib import closing
from dataclasses import asdict, dataclass
from statistics import median

from neural_forge.diagnostics import NFError

from .catalog import CATALOG_QUOTA, DatasetStore, canonical, digest

PARTITIONS = ("train", "val", "test")


def _partition_sizes(count: int, fractions: tuple[float, ...]) -> list[int]:
    if count < 3:
        raise NFError("E300_SPLIT_SMALL", "Three nonempty partitions require at least three eligible members")
    goals = [count * fraction for fraction in fractions]
    sizes = [max(1, math.floor(goal)) for goal in goals]
    while sum(sizes) < count:
        index = max(range(3), key=lambda position: goals[position] - sizes[position])
        sizes[index] += 1
    while sum(sizes) > count:
        index = max((position for position in range(3) if sizes[position] > 1),
                    key=lambda position: sizes[position] - goals[position])
        sizes[index] -= 1
    return sizes


def _divide(rows: list, fractions: tuple[float, ...]) -> tuple[list, list, list]:
    train, val, _ = _partition_sizes(len(rows), fractions)
    return rows[:train], rows[train:train + val], rows[train + val:]


@dataclass(frozen=True, slots=True)
class SplitSpec:
    version_id: str
    method: str
    seed: int
    fractions: tuple[float, ...]
    train_ids: tuple[str, ...]
    val_ids: tuple[str, ...]
    test_ids: tuple[str, ...]

    @property
    def split_id(self) -> str:
        return digest(asdict(self))

    def summary(self) -> dict[str, object]:
        return {"split_id": self.split_id, "version_id": self.version_id, "method": self.method,
                "seed": self.seed, "fractions": self.fractions, "train_count": len(self.train_ids),
                "val_count": len(self.val_ids), "test_count": len(self.test_ids)}


def make_split(
    catalog: DatasetStore, version_id: str, *, method: str = "random", seed: int = 42,
    fractions: tuple[float, ...] = (0.7, 0.15, 0.15),
) -> SplitSpec:
    if type(seed) is not int or not 0 <= seed <= 2**53 - 1:
        raise NFError("E100_SPLIT_SPEC", "Seed must be a nonnegative safe integer")
    if (not isinstance(fractions, (tuple, list)) or len(fractions) != 3
            or not all(type(value) in (float, int) and 0 < value < 1 for value in fractions)
            or not math.isclose(sum(fractions), 1, abs_tol=1e-9)):
        raise NFError("E100_SPLIT_SPEC", "Give three positive fractions adding up to one")
    if method not in ("random", "stratified", "group", "temporal"):
        raise NFError("E100_SPLIT_SPEC", "Choose a supported split policy")
    fractions = tuple(float(value) for value in fractions)
    version = catalog.get_version(version_id)
    if method == "stratified" and version.spec.task == "regression":
        raise NFError("E300_SPLIT_POLICY", "Stratification requires classification labels")
    if method == "group" and version.spec.group_column is None:
        raise NFError("E300_SPLIT_POLICY", "Group splitting requires a group column")
    if method == "temporal" and version.spec.time_column is None:
        raise NFError("E300_SPLIT_POLICY", "Temporal splitting requires a numeric time column")
    rng = random.Random(seed)
    rows = [(row.sample_id, row.content_hash, row.target, row.group, row.time)
            for row in catalog.iter_samples(version_id)]
    if method == "random":
        rng.shuffle(rows)
        partitions = _divide(rows, fractions)
    else:
        field = {"stratified": 2, "group": 3, "temporal": 4}[method]
        groups = defaultdict(list)
        for row in rows:
            groups[row[field]].append(row)
        partitions = ([], [], [])
        if method == "stratified":
            for label in sorted(groups):
                group = groups[label]
                rng.shuffle(group)
                if len(group) < 3:
                    raise NFError("E300_SPLIT_RARE_CLASS", "Every class needs at least three samples for stratification")
                for partition, members in zip(partitions, _divide(group, fractions)):
                    partition.extend(members)
        else:
            units = [groups[key] for key in sorted(groups)]
            if method == "group":
                rng.shuffle(units)
            for partition, selected in zip(partitions, _divide(units, fractions)):
                partition.extend(row for unit in selected for row in unit)
    locations = {}
    ids = []
    for index, partition in enumerate(partitions):
        ids.append(tuple(row[0] for row in partition))
        for _, content, *_ in partition:
            if locations.setdefault(content, index) != index:
                raise NFError("E300_SPLIT_LEAKAGE", "Identical sample content crosses partition boundaries",
                              hint="Keep related samples in one group or choose another split policy.")
    return SplitSpec(version_id, method, seed, fractions, *ids)


@dataclass(frozen=True, slots=True)
class FittedTransform:
    version_id: str
    fit_split_id: str
    fit_train_ids_digest: str
    imputation: str
    standardize: bool
    fill: tuple[float, ...]
    center: tuple[float, ...]
    scale: tuple[float, ...]
    constant: tuple[bool, ...]

    @property
    def transform_id(self) -> str:
        return digest(asdict(self))

    def summary(self) -> dict[str, object]:
        return {"transform_id": self.transform_id, "fitted_digest": self.transform_id,
                "version_id": self.version_id, "fit_split_id": self.fit_split_id,
                "fit_train_ids_digest": self.fit_train_ids_digest, "imputation": self.imputation,
                "standardize": self.standardize, "constant_columns": sum(self.constant)}

    def transform(self, values: tuple[float | None, ...]) -> tuple[float, ...]:
        if len(values) != len(self.fill):
            raise NFError("E300_TRANSFORM_SHAPE", "Dataset features do not match the fitted transform")
        result = []
        for index, value in enumerate(values):
            if value is None and self.imputation == "error":
                raise NFError("E300_TRANSFORM_MISSING", "Missing features require an explicit imputation policy")
            observed = self.fill[index] if value is None else value
            updated = (observed - self.center[index]) / self.scale[index] if self.standardize else observed
            if not math.isfinite(updated):
                raise NFError("E500_TRANSFORM_VALUE", "Preprocessing produced a non-finite value")
            result.append(updated)
        return tuple(result)


def fit_preprocessor(
    catalog: DatasetStore, split: SplitSpec, *, imputation: str = "error", standardize: bool = True,
) -> FittedTransform:
    if imputation not in ("error", "mean", "median") or type(standardize) is not bool:
        raise NFError("E100_TRANSFORM_SPEC", "Choose a supported numeric preprocessing policy")
    version = catalog.get_version(split.version_id)
    width = len(version.spec.feature_columns)
    counts, means, m2 = [0] * width, [0.0] * width, [0.0] * width
    observations = [[] for _ in range(width)] if imputation == "median" else None
    train_ids = set(split.train_ids)
    found = 0
    for sample in catalog.iter_samples(split.version_id):
        if sample.sample_id not in train_ids:
            continue
        found += 1
        for index, value in enumerate(sample.features):
            if value is None:
                if imputation == "error":
                    raise NFError("E300_TRANSFORM_MISSING", "Training data contains a missing feature",
                                  hint="Choose mean or median imputation.")
                continue
            counts[index] += 1
            delta = value - means[index]
            means[index] += delta / counts[index]
            m2[index] += delta * (value - means[index])
            if observations is not None:
                observations[index].append(value)
    if found != len(train_ids) or not found:
        raise NFError("E600_DATA_INTEGRITY", "The split training membership does not match the dataset")
    if not all(counts):
        raise NFError("E300_TRANSFORM_EMPTY_COLUMN", "A training feature has no observed values")
    fill, center, scale, constant = [], [], [], []
    for index in range(width):
        value = means[index] if observations is None else median(observations[index])
        missing = found - counts[index]
        shift = value - means[index]
        mean = means[index] + shift * (missing / found)
        variance = m2[index] / found
        if missing and imputation == "median":
            variance += shift * shift * (counts[index] / found) * (missing / found)
        if not all(math.isfinite(number) for number in (value, mean, variance)):
            raise NFError("E500_TRANSFORM_VALUE", "Training statistics are outside the supported numeric range")
        deviation = math.sqrt(max(0.0, variance))
        fill.append(value)
        center.append(mean)
        scale.append(max(1e-12, deviation) if deviation else 1.0)
        constant.append(deviation == 0.0)
    return FittedTransform(split.version_id, split.split_id, digest(split.train_ids), imputation,
                           standardize, tuple(fill), tuple(center), tuple(scale), tuple(constant))


class PreparationStore:
    """Keep split and fitted transform versions linked in the local catalog."""

    def __init__(self, catalog: DatasetStore) -> None:
        self.catalog = catalog

    def _add(self, key: str, kind: str, version_id: str, parent: str | None, value) -> None:
        body = canonical(asdict(value))
        with closing(self.catalog.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM preparations WHERE id = ?", (key,)).fetchone():
                return
            size = self.catalog.path.stat().st_size
            if size + len(body) > CATALOG_QUOTA or shutil.disk_usage(self.catalog.root).free < 3 * len(body) + (64 << 20):
                raise NFError("E600_DATA_QUOTA", "The local research catalog has insufficient disk space")
            db.execute("INSERT INTO preparations VALUES (?, ?, ?, ?, ?)",
                       (key, kind, version_id, parent, body.decode("utf-8")))

    def create_split(self, version_id: str, **options) -> SplitSpec:
        value = make_split(self.catalog, version_id, **options)
        self._add(value.split_id, "split", version_id, None, value)
        return value

    def create_transform(self, version_id: str, split_id: str, **options) -> FittedTransform:
        split = self.get_split(version_id, split_id)
        value = fit_preprocessor(self.catalog, split, **options)
        self._add(value.transform_id, "transform", version_id, split_id, value)
        return value

    @staticmethod
    def _decode(key, kind, body):
        raw = json.loads(body)
        if digest(raw) != key:
            raise NFError("E600_DATA_INTEGRITY", "The preparation checksum does not match")
        fields = {name: tuple(value) if isinstance(value, list) else value for name, value in raw.items()}
        return SplitSpec(**fields) if kind == "split" else FittedTransform(**fields)

    def _get(self, version_id: str, key: str, kind: str):
        with closing(self.catalog.connect()) as db:
            row = db.execute("SELECT body FROM preparations WHERE version_id = ? AND id = ? AND kind = ?",
                             (version_id, key, kind)).fetchone()
        if row is None:
            raise NFError("E600_PREPARATION_NOT_FOUND", "That preparation does not belong to the dataset version")
        return self._decode(key, kind, row[0])

    def get_split(self, version_id: str, key: str) -> SplitSpec:
        return self._get(version_id, key, "split")

    def get_transform(self, version_id: str, key: str) -> FittedTransform:
        return self._get(version_id, key, "transform")

    def summaries(self, version_id: str) -> dict[str, list]:
        self.catalog.get_version(version_id)
        result: dict[str, list] = {"splits": [], "transforms": []}
        with closing(self.catalog.connect()) as db:
            # Inspect records individually instead of fetching all memberships at once.
            for key, kind, body in db.execute(
                "SELECT id, kind, body FROM preparations WHERE version_id = ? ORDER BY rowid DESC LIMIT 100",
                (version_id,),
            ):
                result[f"{kind}s"].append(self._decode(key, kind, body).summary())
        return result
