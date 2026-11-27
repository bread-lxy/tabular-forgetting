import numpy as np
import pandas as pd
import pytest

from nanopretrain.common import ROOT, read_json, write_json
from nanopretrain.real_data import (ContextPreprocessor, feature_schema, select_context,
                                   validate_preprocessing_metadata, validate_split)


def test_context_only_preprocessing_and_empty_columns(tmp_path):
    context = pd.DataFrame({"number": [1., np.nan, 3.], "empty": [np.nan] * 3,
                            "category": ["a", "b", np.nan]})
    query = pd.DataFrame({"number": [10000., np.nan], "empty": [10., np.nan],
                         "category": ["new", np.nan]})
    preprocessing = ContextPreprocessor([False, False, True]).fit(context)
    result = preprocessing.transform(query)
    assert result.shape == (2, 3)
    np.testing.assert_array_equal(result[:, 0], [10000, 2])
    np.testing.assert_array_equal(result[:, 1], [10, 0])
    np.testing.assert_array_equal(result[:, 2], [-1, -1])
    assert preprocessing.numeric_imputer.statistics_[0] == 2
    write_json(tmp_path / "preprocessor.json", preprocessing.metadata())
    saved = read_json(tmp_path / "preprocessor.json")
    assert saved["categorical"] == [False, False, True]
    assert saved["numeric_statistics"] == [2.0, 0.0]
    assert saved["categories"] == [["a", "b", "nan"]]
    assert saved["category_missing_indices"] == [[2]]
    np.testing.assert_array_equal(preprocessing.transform(query), result)


def test_metadata_distinguishes_literal_nan_and_rejects_broken_references():
    context = pd.DataFrame({"number": [1., 2., 3.], "first": ["nan", "other", np.nan],
                            "second": ["x", "y", "z"]})
    preprocessing = ContextPreprocessor([False, True, True]).fit(context)
    metadata = preprocessing.metadata()
    assert metadata["categories"] == [["nan", "other", "nan"], ["x", "y", "z"]]
    assert metadata["category_missing_indices"] == [[2], []]
    validate_preprocessing_metadata(metadata)
    metadata["numeric_statistics"] = {"$ref": "$/categorical"}
    with pytest.raises(ValueError, match="numeric preprocessing statistics"):
        validate_preprocessing_metadata(metadata)


def test_context_sampling_and_partition_checks():
    y = np.arange(1500) % 3
    train, query = np.arange(1200), np.arange(1200, 1500)
    context = select_context(train, y, 1000, 42)
    assert len(context) == 1000 and len(np.unique(context)) == 1000
    validate_split(train, query, context, y)
    np.testing.assert_array_equal(select_context(train, y, 2000, 42), train)
    with pytest.raises(ValueError):
        validate_split(train, query, np.r_[context[:-1], query[0]], y)


def test_openml_string_columns_are_context_encoded():
    context = pd.DataFrame({"age": [30, 40], "poutcome": ["unknown", "success"],
                            "numeric_category": pd.Categorical([1, 2])})
    schema = feature_schema(context, [False, False, True])
    assert schema["categorical"] == [False, True, True]
    assert schema["reported_categorical"] == [False, False, True]
    preprocessing = ContextPreprocessor(schema["reported_categorical"]).fit(context)
    query = pd.DataFrame({"age": [50], "poutcome": ["failure"],
                          "numeric_category": pd.Categorical([3])})
    np.testing.assert_array_equal(preprocessing.transform(query), [[50, -1, -1]])


def test_manifest_scope(cfg):
    tasks = read_json(ROOT / cfg["real_evaluation"]["task_manifest"])["tasks"]
    assert len(tasks) == 38 and len({t["task_id"] for t in tasks}) == 38
    assert sum(30 if t["rows"] < 2500 else 9 for t in tasks) == 594
    assert max(t["features"] for t in tasks) == 1776
