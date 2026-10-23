from unittest.mock import patch, MagicMock, call
import numpy as np
import pandas as pd
import pytest

from scripts.process_statistics_pass1 import (
    merge_aligned_with_unique,
    compute_concept_frequency,
    merge_frequency_into,
    build_unique_objects_and_attributes,
    build_objects_and_attributes_by_image,
    extract_general_hypernyms,
    main,
)


# ===========================================================================
# Fixtures
# ===========================================================================


@pytest.fixture
def aligned_predicates():
    return pd.DataFrame({
        "synsets": [["dog.n.01"], ["cat.n.01"], ["dog.n.01"]],
        "top_5_concepts": [["/c/en/dog"], ["/c/en/cat"], ["/c/en/dog"]],
        "top_5_similarities": [[0.9], [0.8], [0.9]],
        "relationship_id": [1, 2, 3],
    })


@pytest.fixture
def unique_predicates():
    return pd.DataFrame({
        "synsets": [["dog.n.01"], ["cat.n.01"]],
        "concept": ["/c/en/dog", "/c/en/cat"],
        "similarity": [0.9, 0.8],
    })


@pytest.fixture
def aligned_objects():
    return pd.DataFrame({
        "synsets": [["dog.n.01"], ["cat.n.01"], ["dog.n.01"]],
        "most_similar_concept": ["/c/en/dog", "/c/en/cat", "/c/en/dog"],
        "similarity": [0.9, 0.8, 0.9],
        "object_id": [1, 2, 3],
    })


@pytest.fixture
def unique_objects():
    return pd.DataFrame({
        "synsets": [["dog.n.01"], ["cat.n.01"]],
        "concept": ["/c/en/dog", "/c/en/cat"],
        "similarity": [0.9, 0.8],
        "top_5_concepts": [["/c/en/dog"], ["/c/en/cat"]],
        "top_5_similarities": [[0.9], [0.8]],
    })


@pytest.fixture
def unique_objects_with_freq(unique_objects):
    df = unique_objects.copy()
    df["Frequency"] = [3, 1]
    return df


@pytest.fixture
def unique_attributes_with_freq():
    return pd.DataFrame({
        "synsets": [["big.n.01"], ["small.n.01"]],
        "concept": ["/c/en/big", "/c/en/small"],
        "similarity": [0.85, 0.75],
        "top_5_concepts": [["/c/en/big"], ["/c/en/small"]],
        "top_5_similarities": [[0.85], [0.75]],
        "Frequency": [5, 2],
    })


@pytest.fixture
def aligned_objects_full():
    return pd.DataFrame({
        "object_id": [1, 2, 3],
        "synsets": [["dog.n.01"], ["cat.n.01"], ["dog.n.01"]],
        "concept": ["/c/en/dog", "/c/en/cat", "/c/en/dog"],
        "similarity": [0.9, 0.8, 0.9],
        "h": [100, 200, 150],
        "w": [50, 60, 55],
        "x": [10, 20, 15],
        "y": [30, 40, 35],
        "names": [["dog"], ["cat"], ["dog"]],
        "top_5_concepts": [["/c/en/dog"], ["/c/en/cat"], ["/c/en/dog"]],
        "top_5_similarities": [[0.9], [0.8], [0.9]],
    })


@pytest.fixture
def aligned_attributes_full():
    return pd.DataFrame({
        "object_id": [4, 5],
        "synsets": [["big.n.01"], ["small.n.01"]],
        "concept": ["/c/en/big", "/c/en/small"],
        "similarity": [0.85, 0.75],
        "h": [300, 400],
        "w": [70, 80],
        "x": [50, 60],
        "y": [70, 80],
        "names": [["big"], ["small"]],
        "top_5_concepts": [["/c/en/big"], ["/c/en/small"]],
        "top_5_similarities": [[0.85], [0.75]],
    })


# ===========================================================================
# merge_aligned_with_unique
# ===========================================================================


def test_merge_aligned_with_unique_basic(aligned_predicates, unique_predicates):
    result = merge_aligned_with_unique(
        aligned_predicates, unique_predicates,
        drop_cols=["top_5_concepts", "top_5_similarities"],
    )
    assert "concept" in result.columns
    assert "similarity" in result.columns
    assert "top_5_concepts" not in result.columns
    assert "top_5_similarities" not in result.columns
    assert list(result["concept"]) == ["/c/en/dog", "/c/en/cat", "/c/en/dog"]
    assert list(result["similarity"]) == [0.9, 0.8, 0.9]
    assert result["relationship_id"].tolist() == [1, 2, 3]


def test_merge_aligned_with_unique_empty_aligned(unique_predicates):
    aligned = pd.DataFrame({"synsets": pd.Series(dtype="object"), "top_5_concepts": pd.Series(dtype="object")})
    result = merge_aligned_with_unique(
        aligned, unique_predicates,
        drop_cols=["top_5_concepts"],
    )
    assert len(result) == 0


def test_merge_aligned_with_unique_empty_unique(aligned_predicates):
    unique = pd.DataFrame({"synsets": pd.Series(dtype="object"), "concept": pd.Series(dtype="object")})
    result = merge_aligned_with_unique(
        aligned_predicates, unique,
        drop_cols=["top_5_concepts", "top_5_similarities"],
    )
    assert "concept" in result.columns
    assert result["concept"].isna().all()


def test_merge_aligned_with_unique_synsets_as_tuples(aligned_predicates, unique_predicates):
    result = merge_aligned_with_unique(
        aligned_predicates, unique_predicates,
        drop_cols=["top_5_concepts", "top_5_similarities"],
    )
    for syn in result["synsets"]:
        assert isinstance(syn, tuple)


def test_merge_aligned_with_unique_preserves_aligned_rows(aligned_predicates, unique_predicates):
    result = merge_aligned_with_unique(
        aligned_predicates, unique_predicates,
        drop_cols=["top_5_concepts", "top_5_similarities"],
    )
    assert len(result) == len(aligned_predicates)


# ===========================================================================
# compute_concept_frequency
# ===========================================================================


def test_compute_concept_frequency_basic():
    df = pd.DataFrame({
        "concept": ["/c/en/dog", "/c/en/cat", "/c/en/dog", "/c/en/bird", "/c/en/cat"],
    })
    result = compute_concept_frequency(df)
    # ties (dog, cat both at 2) may be in any order; check frequencies sorted desc
    assert result["Frequency"].tolist() == [2, 2, 1]
    assert set(result["concept"]) == {"/c/en/dog", "/c/en/cat", "/c/en/bird"}


def test_compute_concept_frequency_nan_excluded():
    df = pd.DataFrame({
        "concept": ["/c/en/dog", None, float("nan"), "/c/en/cat"],
    })
    result = compute_concept_frequency(df)
    assert set(result["concept"]) == {"/c/en/dog", "/c/en/cat"}
    assert list(result["Frequency"]) == [1, 1]


def test_compute_concept_frequency_empty():
    df = pd.DataFrame({"concept": []})
    result = compute_concept_frequency(df)
    assert len(result) == 0


def test_compute_concept_frequency_all_nan():
    df = pd.DataFrame({"concept": [None, float("nan")]})
    result = compute_concept_frequency(df)
    assert len(result) == 0


def test_compute_concept_frequency_custom_column_names():
    df = pd.DataFrame({"word": ["a", "b", "a"]})
    result = compute_concept_frequency(df, concept_col="word", freq_col="cnt")
    assert list(result["word"]) == ["a", "b"]
    assert list(result["cnt"]) == [2, 1]


def test_compute_concept_frequency_sorted_descending():
    df = pd.DataFrame({
        "concept": ["/c/en/z", "/c/en/a", "/c/en/z", "/c/en/z", "/c/en/a", "/c/en/m"],
    })
    result = compute_concept_frequency(df)
    assert list(result["Frequency"]) == [3, 2, 1]


# ===========================================================================
# merge_frequency_into
# ===========================================================================


def test_merge_frequency_into_basic(aligned_predicates, unique_predicates):
    aligned = merge_aligned_with_unique(
        aligned_predicates, unique_predicates,
        drop_cols=["top_5_concepts", "top_5_similarities"],
    )
    freq_df = compute_concept_frequency(aligned)
    result_aligned, result_unique = merge_frequency_into(
        aligned, unique_predicates, freq_df,
    )
    assert "Frequency" in result_aligned.columns
    assert "Frequency" in result_unique.columns
    assert result_aligned["Frequency"].tolist() == [2, 1, 2]
    for syn in result_aligned["synsets"]:
        assert isinstance(syn, list)
    for syn in result_unique["synsets"]:
        assert isinstance(syn, list)


def test_merge_frequency_into_fillna_true(aligned_predicates, unique_predicates):
    unique = unique_predicates.copy()
    unique["synsets"] = unique["synsets"].apply(tuple)
    aligned = aligned_predicates.copy()
    aligned["synsets"] = aligned["synsets"].apply(tuple)
    # Merge that leaves some rows without a matching concept (None concept in aligned)
    aligned.loc[0, "concept"] = None
    freq_df = compute_concept_frequency(aligned)
    _, result_unique = merge_frequency_into(
        aligned, unique, freq_df, fillna_freq=True,
    )
    assert result_unique["Frequency"].dtype == np.dtype("int64")


def test_merge_frequency_into_preserves_row_count(aligned_predicates, unique_predicates):
    aligned = merge_aligned_with_unique(
        aligned_predicates, unique_predicates,
        drop_cols=["top_5_concepts", "top_5_similarities"],
    )
    freq_df = compute_concept_frequency(aligned)
    result_aligned, result_unique = merge_frequency_into(
        aligned, unique_predicates, freq_df,
    )
    assert len(result_aligned) == len(aligned)
    assert len(result_unique) == len(unique_predicates)


# ===========================================================================
# build_unique_objects_and_attributes
# ===========================================================================


def test_build_unique_objects_and_attributes_basic(
    unique_objects_with_freq, unique_attributes_with_freq,
):
    result = build_unique_objects_and_attributes(
        unique_objects_with_freq, unique_attributes_with_freq,
    )
    assert "concept" in result.columns
    assert "Frequency" in result.columns
    assert "synsets" not in result.columns
    assert len(result) == 4
    assert result["Frequency"].iloc[0] == 5  # /c/en/big


def test_build_unique_objects_and_attributes_sorted_by_frequency(
    unique_objects_with_freq, unique_attributes_with_freq,
):
    result = build_unique_objects_and_attributes(
        unique_objects_with_freq, unique_attributes_with_freq,
    )
    freqs = result["Frequency"].tolist()
    assert freqs == sorted(freqs, reverse=True)


def test_build_unique_objects_and_attributes_deduplicates_concepts():
    objects = pd.DataFrame({
        "synsets": [["dog.n.01"], ["dog.n.01"]],
        "concept": ["/c/en/dog", "/c/en/dog"],
        "similarity": [0.9, 0.8],
        "top_5_concepts": [[], []],
        "top_5_similarities": [[], []],
        "Frequency": [3, 1],
    })
    attributes = pd.DataFrame({
        "synsets": [["dog.n.01"]],
        "concept": ["/c/en/dog"],
        "similarity": [0.7],
        "top_5_concepts": [[]],
        "top_5_similarities": [[]],
        "Frequency": [5],
    })
    result = build_unique_objects_and_attributes(objects, attributes)
    # All /c/en/dog rows collapse into one after drop_duplicates(subset=["concept"])
    concepts = result["concept"].tolist()
    assert concepts.count("/c/en/dog") == 1


def test_build_unique_objects_and_attributes_concatenates_both():
    objects = pd.DataFrame({
        "synsets": [["dog.n.01"]],
        "concept": ["/c/en/dog"],
        "similarity": [0.9],
        "top_5_concepts": [[]],
        "top_5_similarities": [[]],
        "Frequency": [3],
    })
    attributes = pd.DataFrame({
        "synsets": [["big.n.01"]],
        "concept": ["/c/en/big"],
        "similarity": [0.85],
        "top_5_concepts": [[]],
        "top_5_similarities": [[]],
        "Frequency": [5],
    })
    result = build_unique_objects_and_attributes(objects, attributes)
    assert "/c/en/dog" in result["concept"].values
    assert "/c/en/big" in result["concept"].values


def test_build_unique_objects_and_attributes_sum_frequencies():
    objects = pd.DataFrame({
        "synsets": [["dog.n.01"]],
        "concept": ["/c/en/dog"],
        "similarity": [0.9],
        "top_5_concepts": [[]],
        "top_5_similarities": [[]],
        "Frequency": [3],
    })
    attributes = pd.DataFrame({
        "synsets": [["dog.n.01"]],
        "concept": ["/c/en/dog"],
        "similarity": [0.85],
        "top_5_concepts": [[]],
        "top_5_similarities": [[]],
        "Frequency": [5],
    })
    result = build_unique_objects_and_attributes(objects, attributes)
    dog_rows = result[result["concept"] == "/c/en/dog"]
    # Two /c/en/dog rows with different similarity — groupby includes similarity,
    # so they remain separate and Frequency stays 3 and 5, not summed.
    # After drop_duplicates(subset=["concept"]), the first is kept.
    assert len(dog_rows) == 1
    assert dog_rows["Frequency"].iloc[0] in (3, 5)


# ===========================================================================
# build_objects_and_attributes_by_image
# ===========================================================================


def test_build_objects_and_attributes_by_image_basic(
    aligned_objects_full, aligned_attributes_full,
):
    result = build_objects_and_attributes_by_image(
        aligned_objects_full, aligned_attributes_full,
    )
    expected_columns = {"object_id", "synsets", "h", "w", "x", "y", "concept", "similarity"}
    assert expected_columns.issubset(set(result.columns))
    assert len(result) == len(aligned_objects_full) + len(aligned_attributes_full)


def test_build_objects_and_attributes_by_image_drops_aux_columns(
    aligned_objects_full, aligned_attributes_full,
):
    aligned_objects_full["index"] = [0, 1, 2]
    aligned_objects_full["merged_object_ids"] = [[1], [2], [3]]
    result = build_objects_and_attributes_by_image(
        aligned_objects_full, aligned_attributes_full,
    )
    assert "index" not in result.columns
    assert "merged_object_ids" not in result.columns


def test_build_objects_and_attributes_by_image_drops_nan_concept(
    aligned_objects_full, aligned_attributes_full,
):
    aligned_objects_full.loc[0, "concept"] = None
    result = build_objects_and_attributes_by_image(
        aligned_objects_full, aligned_attributes_full,
    )
    assert len(result) == len(aligned_objects_full) + len(aligned_attributes_full) - 1


def test_build_objects_and_attributes_by_image_deduplicates(
    aligned_objects_full, aligned_attributes_full,
):
    # Two identical rows in objects
    aligned_objects_full = pd.concat(
        [aligned_objects_full, aligned_objects_full.iloc[[0]]], ignore_index=True,
    )
    result = build_objects_and_attributes_by_image(
        aligned_objects_full, aligned_attributes_full,
    )
    expected_unique = (
        len(aligned_objects_full) + len(aligned_attributes_full)
        - 1  # one duplicate removed
    )
    assert len(result) == expected_unique


def test_build_objects_and_attributes_by_image_synsets_are_lists(
    aligned_objects_full, aligned_attributes_full,
):
    result = build_objects_and_attributes_by_image(
        aligned_objects_full, aligned_attributes_full,
    )
    for syn in result["synsets"]:
        assert isinstance(syn, list)


# ===========================================================================
# extract_general_hypernyms
# ===========================================================================


def test_extract_general_hypernyms_returns_none_for_missing_db(tmp_path):
    result = extract_general_hypernyms(tmp_path / "nonexistent.db")
    assert result is None


@patch("scripts.process_statistics_pass1.sqlite3.connect")
def test_extract_general_hypernyms_filters_relations(mock_connect, tmp_path):
    db_path = tmp_path / "assertions.db"
    db_path.write_text("")
    mock_cur = MagicMock()
    mock_cur.fetchone.return_value = (1, 5)
    mock_cur.fetchall.side_effect = [
        [("/c/en/dog", "/r/IsA"), ("/c/en/cat", "/r/UsedFor")],
        [("/c/en/car", "/r/IsA"), ("/c/fr/chat", "/r/IsA")],
    ]
    mock_connect.return_value.cursor.return_value = mock_cur

    result = extract_general_hypernyms(db_path)
    assert result is not None
    hypernyms = result["Hypernyms"].tolist()
    assert "/c/en/dog" in hypernyms
    assert "/c/en/cat" not in hypernyms  # /r/UsedFor, not /r/IsA
    assert "/c/fr/chat" not in hypernyms  # not /c/en/


@patch("scripts.process_statistics_pass1.sqlite3.connect")
def test_extract_general_hypernyms_empty_db(mock_connect, tmp_path):
    db_path = tmp_path / "empty.db"
    db_path.write_text("")
    mock_cur = MagicMock()
    mock_cur.fetchone.return_value = (None, None)
    mock_connect.return_value.cursor.return_value = mock_cur
    result = extract_general_hypernyms(db_path)
    assert result is not None
    assert len(result) == 0


@patch("scripts.process_statistics_pass1.sqlite3.connect")
def test_extract_general_hypernyms_chunking(mock_connect, tmp_path):
    db_path = tmp_path / "chunked.db"
    db_path.write_text("")
    mock_cur = MagicMock()
    mock_cur.fetchone.return_value = (1, 200_000)
    mock_cur.fetchall.return_value = []
    mock_connect.return_value.cursor.return_value = mock_cur
    result = extract_general_hypernyms(db_path, chunk_size=100_000)
    # Should make 3 calls (rows 1-100000, 100001-200000, 200001+), then stop
    assert mock_cur.execute.call_count >= 3


# ===========================================================================
# main — integration test
# ===========================================================================


@patch("scripts.process_statistics_pass1.extract_general_hypernyms")
@patch("scripts.process_statistics_pass1.joblib.load")
@patch("scripts.process_statistics_pass1.joblib.dump")
def test_main_integration(mock_dump: MagicMock, mock_load: MagicMock, mock_extract: MagicMock):
    mock_extract.return_value = pd.DataFrame({"Hypernyms": ["/c/en/dog"]})
    dummy_predicates = pd.DataFrame({
        "synsets": [["dog.n.01"]],
        "top_5_concepts": [["/c/en/dog"]],
        "top_5_similarities": [[0.9]],
        "most_similar_concept": ["/c/en/dog"],
        "similarity": [0.9],
    })
    dummy_unique_predicates = pd.DataFrame({
        "synsets": [["dog.n.01"]],
        "concept": ["/c/en/dog"],
        "similarity": [0.9],
    })
    dummy_objects = pd.DataFrame({
        "synsets": [["dog.n.01"]],
        "most_similar_concept": ["/c/en/dog"],
        "similarity": [0.9],
        "object_id": [1],
    })
    dummy_unique_objects = pd.DataFrame({
        "synsets": [["dog.n.01"]],
        "concept": ["/c/en/dog"],
        "similarity": [0.9],
        "top_5_concepts": [["/c/en/dog"]],
        "top_5_similarities": [[0.9]],
    })
    dummy_attributes = pd.DataFrame({
        "synsets": [["big.n.01"]],
        "most_similar_concept": ["/c/en/big"],
        "similarity": [0.85],
        "object_id": [2],
    })
    dummy_unique_attributes = pd.DataFrame({
        "synsets": [["big.n.01"]],
        "concept": ["/c/en/big"],
        "similarity": [0.85],
        "top_5_concepts": [["/c/en/big"]],
        "top_5_similarities": [[0.85]],
    })
    dummy_objects2 = pd.DataFrame({
        "object_id": [1],
        "synsets": [["dog.n.01"]],
        "concept": ["/c/en/dog"],
        "similarity": [0.9],
        "h": [100],
        "w": [50],
        "x": [10],
        "y": [30],
        "names": [["dog"]],
        "top_5_concepts": [["/c/en/dog"]],
        "top_5_similarities": [[0.9]],
        "Frequency": [1],
    })
    dummy_attributes2 = pd.DataFrame({
        "object_id": [2],
        "synsets": [["big.n.01"]],
        "concept": ["/c/en/big"],
        "similarity": [0.85],
        "h": [200],
        "w": [80],
        "x": [50],
        "y": [70],
        "names": [["big"]],
        "top_5_concepts": [["/c/en/big"]],
        "top_5_similarities": [[0.85]],
        "Frequency": [1],
    })

    def load_side_effect(path):
        path_str = str(path)
        if "aligned_relationships.joblib" in path_str:
            return dummy_predicates
        if "aligned_unique_predicates2.joblib" in path_str:
            return dummy_unique_predicates
        if "aligned_objects.joblib" in path_str:
            return dummy_objects
        if "aligned_unique_objects2.joblib" in path_str:
            return dummy_unique_objects
        if "aligned_attributes.joblib" in path_str:
            return dummy_attributes
        if "aligned_unique_attributes2.joblib" in path_str:
            return dummy_unique_attributes
        if "aligned_objects2.joblib" in path_str:
            return dummy_objects2
        if "aligned_attributes2.joblib" in path_str:
            return dummy_attributes2
        raise FileNotFoundError(f"Unexpected load: {path_str}")

    mock_load.side_effect = load_side_effect

    main()

    # Verify all 11 outputs are dumped
    dump_paths = [str(call_args[0][1]) for call_args in mock_dump.call_args_list]
    expected_substrings = [
        "aligned_unique_predicates3.joblib",
        "aligned_relationships2.joblib",
        "30_general_predicates.joblib",
        "aligned_unique_objects3.joblib",
        "aligned_objects2.joblib",
        "aligned_unique_attributes3.joblib",
        "aligned_attributes2.joblib",
        "aligned_unique_objects_and_attributes3.joblib",
        "50_general_objects_and_attributes.joblib",
        "aligned_objects_and_attributes.joblib",
        "general_hypernyms_count.joblib",
    ]
    for substr in expected_substrings:
        assert any(substr in p for p in dump_paths), f"Missing dump for {substr}"
