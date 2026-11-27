"""Official OpenML folds and context-only preprocessing for the fixed 38 tasks."""
from __future__ import annotations

from pathlib import Path
import os

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.utils import resample

from .common import ROOT, digest, file_hash, jsonable, read_json, task_seeds, write_json


def feature_schema(frame, reported_categorical):
    # OpenML's boolean indicator covers nominal columns, but excludes string columns.
    # Column dtypes are schema information; category values are learned from context only.
    if len(reported_categorical) != frame.shape[1]:
        raise ValueError("Feature type indicators do not match the input columns")
    categorical = []
    for column, reported in zip(frame.columns, reported_categorical):
        dtype = frame[column].dtype
        text = (pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype)
                or isinstance(dtype, pd.CategoricalDtype))
        if not reported and not text and not pd.api.types.is_numeric_dtype(dtype):
            raise ValueError(f"Unsupported declared column type: {column}: {dtype}")
        categorical.append(bool(reported or text))
    return {"categorical": categorical, "reported_categorical": list(reported_categorical),
            "feature_dtypes": [str(dtype) for dtype in frame.dtypes],
            "feature_type_policy": "declared_nominal_or_string"}


def select_context(train_indices, y, limit, seed):
    train_indices = np.asarray(train_indices, dtype=np.int64)
    if len(train_indices) <= limit:
        selected = train_indices.copy()
    else:
        selected = resample(train_indices, replace=False, n_samples=limit,
                            stratify=np.asarray(y)[train_indices], random_state=seed)
    if not np.array_equal(np.unique(y[selected]), np.unique(y[train_indices])):
        raise ValueError("Proportional context sample omitted a class; inspect this task before evaluation")
    return selected


class ContextPreprocessor:
    def __init__(self, categorical):
        self.categorical = np.asarray(categorical, dtype=bool)
        self.numeric_imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        self.category_encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                               encoded_missing_value=-1, dtype=np.float32)

    def _numeric(self, frame):
        return frame.iloc[:, ~self.categorical].to_numpy(dtype=np.float64, na_value=np.nan)

    def _categorical(self, frame):
        values = frame.iloc[:, self.categorical].astype(object)
        return values.where(pd.notna(values), np.nan).to_numpy()

    def fit(self, context):
        self.columns = list(context.columns)
        self.categorical = np.asarray(feature_schema(context, self.categorical)["categorical"], dtype=bool)
        if (~self.categorical).any():
            self.numeric_imputer.fit(self._numeric(context))
        if self.categorical.any():
            self.category_encoder.fit(self._categorical(context))
        return self

    def transform(self, frame):
        if list(frame.columns) != self.columns:
            raise ValueError("Input columns differ from fitted context columns")
        result = np.empty((len(frame), len(self.columns)), dtype=np.float32)
        if (~self.categorical).any():
            result[:, ~self.categorical] = self.numeric_imputer.transform(self._numeric(frame))
        if self.categorical.any():
            result[:, self.categorical] = self.category_encoder.transform(self._categorical(frame))
        if not np.isfinite(result).all():
            raise ValueError("Non-finite values after context-fitted preprocessing")
        return result

    def metadata(self):
        categories = getattr(self.category_encoder, "categories_", [])
        result = jsonable({"schema_version": 2, "columns": self.columns,
                           "categorical": self.categorical,
                           "numeric_statistics": getattr(self.numeric_imputer, "statistics_", []),
                           "categories": categories,
                           # Distinguish missing np.nan from a literal category named "nan".
                           "category_missing_indices": [np.flatnonzero(pd.isna(values)).tolist()
                                                        for values in categories],
                           "unknown_and_missing_category": -1})
        validate_preprocessing_metadata(result)
        return result


def validate_preprocessing_metadata(metadata):
    """Reject incomplete parameter records before writing or reusing a fold."""
    if metadata.get("schema_version") != 2:
        raise ValueError("Preprocessing metadata must be rebuilt with schema_version=2")
    columns, categorical = metadata["columns"], metadata["categorical"]
    if (not isinstance(columns, list) or not all(isinstance(x, str) for x in columns)
            or len(set(columns)) != len(columns) or not isinstance(categorical, list)
            or len(categorical) != len(columns) or not all(type(x) is bool for x in categorical)):
        raise ValueError("Invalid preprocessing column schema")
    statistics = metadata["numeric_statistics"]
    if (not isinstance(statistics, list) or len(statistics) != categorical.count(False)
            or not all(type(x) in (int, float) and np.isfinite(x) for x in statistics)):
        raise ValueError("Invalid numeric preprocessing statistics")
    categories, missing = metadata["categories"], metadata["category_missing_indices"]
    if (not isinstance(categories, list) or not isinstance(missing, list)
            or len(categories) != sum(categorical) or len(missing) != len(categories)):
        raise ValueError("Invalid categorical preprocessing parameters")
    for values, indices in zip(categories, missing):
        if (not isinstance(values, list) or not values
                or not all(type(x) in (str, int, float, bool) for x in values)
                or not isinstance(indices, list) or len(indices) != len(set(indices))
                or not all(type(i) is int and 0 <= i < len(values) and values[i] == "nan"
                           for i in indices)):
            raise ValueError("Invalid category values or missing-category indices")
    if metadata["unknown_and_missing_category"] != -1:
        raise ValueError("Unexpected missing/unknown category encoding")


def real_identity(cfg):
    manifest_path = ROOT / cfg["real_evaluation"]["task_manifest"]
    return digest({"seed": cfg["seed"], "settings": cfg["real_evaluation"],
                   "task_manifest": read_json(manifest_path)})


def validate_split(train, query, context, y):
    n = len(y)
    for values in (train, query, context):
        if len(np.unique(values)) != len(values) or np.any(values < 0) or np.any(values >= n):
            raise ValueError("Invalid or duplicated split row indices")
    if np.intersect1d(train, query).size or not np.isin(context, train).all():
        raise ValueError("Context/query split leakage")
    if len(train) + len(query) != n:
        raise ValueError("Official fold does not cover every dataset row")
    if not np.array_equal(np.unique(y[context]), np.unique(y)):
        raise ValueError("Context does not cover all target classes")
    if not np.array_equal(np.unique(y[query]), np.unique(y)):
        raise ValueError("Official query fold does not cover all target classes")


def prepare_real(cfg, directory, cache_directory, task_ids=None):
    os.environ["OPENML_CACHE_DIR"] = str(Path(cache_directory).resolve())
    import openml
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    openml.config.set_root_cache_directory(str(Path(cache_directory).resolve()))
    protocol = cfg["real_evaluation"]
    tasks = read_json(ROOT / protocol["task_manifest"])["tasks"]
    requested = set(task_ids) if task_ids else {t["task_id"] for t in tasks}
    if not requested <= {t["task_id"] for t in tasks}:
        raise ValueError("Task outside the confirmed 38-task list")
    completed = []
    for item in tasks:
        task_id = item["task_id"]
        destination = directory / str(task_id)
        if task_id not in requested:
            continue
        if (destination / "manifest.json").exists():
            existing = read_json(destination / "manifest.json")
            verify_real_task(destination, cfg)
            frame = pd.read_parquet(destination / "X.parquet")
            schema = feature_schema(frame, existing.get("reported_categorical", existing["categorical"]))
            if any(existing.get(key) != value for key, value in schema.items()):
                existing.update(schema)
                write_json(destination / "manifest.json", existing)
            completed.append(existing)
            continue
        destination.mkdir(exist_ok=True)
        task = openml.tasks.get_task(task_id, download_data=False)
        if task.dataset_id != item["dataset_id"]:
            raise ValueError(f"Dataset identity changed for task {task_id}")
        dataset = task.get_dataset()
        X, y_raw, categorical, names = dataset.get_data(
            target=task.target_name, dataset_format="dataframe",
            include_row_id=False, include_ignore_attribute=False)
        if task.target_name in names or pd.isna(y_raw).any():
            raise ValueError("Target leaked into inputs or contains missing labels")
        label_encoder = LabelEncoder().fit(y_raw)
        y = label_encoder.transform(y_raw).astype(np.int64)
        if (len(X), X.shape[1], len(label_encoder.classes_)) != (
            item["rows"], item["features"], item["classes"]):
            raise ValueError(f"Public dataset shape/classes differ from recorded identity: {task_id}")
        repeats = (protocol["small_dataset_repeats"] if len(X) < protocol["small_dataset_threshold"]
                   else protocol["other_repeats"])
        available_repeats, available_folds, samples = task.get_split_dimensions()
        if available_repeats < repeats or available_folds != protocol["folds"] or samples < 1:
            raise ValueError(f"Official split dimensions do not support the protocol: {task_id}")
        X.to_parquet(destination / "X.parquet", index=False)
        np.save(destination / "y.npy", y, allow_pickle=False)
        splits = []
        for repeat in range(repeats):
            query_sets = []
            for fold in range(protocol["folds"]):
                train, query = task.get_train_test_split_indices(repeat=repeat, fold=fold, sample=0)
                train, query = np.asarray(train, dtype=np.int64), np.asarray(query, dtype=np.int64)
                split_id = task_id * 100 + repeat * 3 + fold
                seed = task_seeds(cfg["seed"], "real_context", split_id)[0]
                context = select_context(train, y, protocol["context_limit"], seed)
                validate_split(train, query, context, y)
                query_sets.append(query)
                filename = f"repeat-{repeat:02d}-fold-{fold}.npz"
                np.savez_compressed(destination / filename, train=train, query=query, context=context)
                splits.append({"repeat": repeat, "fold": fold, "sample": 0, "file": filename,
                               "sha256": file_hash(destination / filename), "context_seed": seed,
                               "context_rows": len(context), "query_rows": len(query)})
            if not np.array_equal(np.sort(np.concatenate(query_sets)), np.arange(len(y))):
                raise ValueError("Query folds do not partition the full dataset")
        metadata = {**item, "protocol_identity": real_identity(cfg), "target": task.target_name,
                    "dataset_version": dataset.version, **feature_schema(X, categorical),
                    "columns": names, "target_classes": label_encoder.classes_.tolist(),
                    "official_split_dimensions": [available_repeats, available_folds, samples],
                    "data_splits_url": task.estimation_procedure["data_splits_url"], "splits": splits,
                    "files": {f: file_hash(destination / f) for f in ["X.parquet", "y.npy"]}}
        write_json(destination / "manifest.json", metadata)
        completed.append(metadata)
        print(f"OpenML {task_id}: {len(splits)} official folds, {X.shape[1]} features", flush=True)
    # A complete suite manifest is only produced when every confirmed task is present and valid.
    all_manifests = []
    for item in tasks:
        path = directory / str(item["task_id"])
        if not (path / "manifest.json").exists():
            return {"complete": False, "prepared_tasks_this_call": len(completed)}
        all_manifests.append(verify_real_task(path, cfg))
    result = {"complete": True, "protocol_identity": real_identity(cfg),
              "tasks": [{"task_id": m["task_id"], "manifest_sha256": file_hash(
                  directory / str(m["task_id"]) / "manifest.json")} for m in all_manifests],
              "fold_evaluations": sum(len(m["splits"]) for m in all_manifests)}
    write_json(directory / "manifest.json", result)
    return result


def verify_real_task(directory, cfg):
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    if manifest["protocol_identity"] != real_identity(cfg):
        raise ValueError("Real task preparation protocol mismatch")
    files = dict(manifest["files"])
    files.update({s["file"]: s["sha256"] for s in manifest["splits"]})
    for name, expected in files.items():
        if file_hash(directory / name) != expected:
            raise ValueError(f"Real data checksum mismatch: {directory / name}")
    return manifest
