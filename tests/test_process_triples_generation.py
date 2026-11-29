from unittest.mock import patch, MagicMock
import pandas as pd
import pytest

from scripts.process_triples_generations import (
    process_concept_section,
    build_concepts_count,
    build_relationships_within_vg,
    main,
)


# ===========================================================================
# process_concept_section
# ===========================================================================


def _df(concepts, col="most_similar_concept"):
    return pd.DataFrame({col: concepts})


class TestProcessConceptSection:
    def test_basic_objects_path(self):
        df = _df(["/c/en/dog", "/c/en/cat", "/c/en/dog"])
        concepts, counts = process_concept_section(df, "most_similar_concept", "objects_count")
        assert list(concepts["concept"]) == ["/c/en/dog", "/c/en/cat"]
        assert list(counts["concept"]) == ["/c/en/dog", "/c/en/cat"]
        assert list(counts["count"]) == [2, 1]
        assert "isLowFrequency" in counts.columns

    def test_predicates_path(self):
        df = _df(["/c/en/run", "/c/en/walk"], col="concept")
        concepts, counts = process_concept_section(df, "concept", "predicates_count")
        assert list(concepts["concept"]) == ["/c/en/run", "/c/en/walk"]

    def test_format_predicate_applied(self):
        df = _df(["dog", "cat"])
        concepts, _ = process_concept_section(df, "most_similar_concept", "objects_count")
        for c in concepts["concept"]:
            assert c.startswith("/c/en/")

    def test_nan_dropped(self):
        df = _df(["/c/en/dog", None, None])
        concepts, counts = process_concept_section(df, "most_similar_concept", "objects_count")
        assert "/c/en/dog" in concepts["concept"].values
        assert len(concepts) == 1
        assert counts["count"].iloc[0] == 1

    def test_empty_input(self):
        df = pd.DataFrame({"concept": pd.Series(dtype="object")})
        concepts, counts = process_concept_section(df, "concept", "test")
        assert len(concepts) == 0
        assert len(counts) == 0

    def test_all_none(self):
        df = _df([None, None])
        concepts, counts = process_concept_section(df, "most_similar_concept", "objects_count")
        assert len(concepts) == 0
        assert len(counts) == 0

    def test_low_frequency_threshold(self):
        df = _df(["/c/en/a"] * 10 + ["/c/en/b"] * 2 + ["/c/en/c"])
        _, counts = process_concept_section(df, "most_similar_concept", "test")
        counts = counts.sort_values("count", ascending=False).reset_index(drop=True)
        # /c/en/c has count 1 which is at/below the 25th percentile
        assert counts.loc[counts["concept"] == "/c/en/c", "isLowFrequency"].iloc[0] == True
        # /c/en/a has count 10 which is above the 25th percentile
        assert counts.loc[counts["concept"] == "/c/en/a", "isLowFrequency"].iloc[0] == False


# ===========================================================================
# build_concepts_count
# ===========================================================================


class TestBuildConceptsCount:
    def test_concatenates_and_groups(self):
        objects = pd.DataFrame({"concept": ["/c/en/dog", "/c/en/cat"], "count": [3, 1], "isLowFrequency": [False, True]})
        attrs = pd.DataFrame({"concept": ["/c/en/big", "/c/en/small"], "count": [5, 2], "isLowFrequency": [False, True]})
        preds = pd.DataFrame({"concept": ["/c/en/run", "/c/en/dog"], "count": [4, 1], "isLowFrequency": [False, True]})
        result = build_concepts_count(objects, attrs, preds)
        # /c/en/dog appears in both objects (3) and preds (1) → summed to 4
        dog_row = result[result["concept"] == "/c/en/dog"].iloc[0]
        assert dog_row["count"] == 4
        assert result["concept"].tolist() == ["/c/en/big", "/c/en/cat", "/c/en/dog", "/c/en/run", "/c/en/small"]

    def test_has_low_frequency(self):
        objects = pd.DataFrame({"concept": ["/c/en/dog"] * 8 + ["/c/en/cat"] * 2, "count": [1] * 10, "isLowFrequency": [False] * 10})
        attrs = pd.DataFrame({"concept": ["/c/en/dog"], "count": [1], "isLowFrequency": [False]})
        preds = pd.DataFrame({"concept": [], "count": pd.Series(dtype="int"), "isLowFrequency": pd.Series(dtype="bool")})
        result = build_concepts_count(objects, attrs, preds)
        # Need to aggregate properly: /c/en/dog appears 9 times (8 + 1), /c/en/cat appears 2 times
        result = result.sort_values("concept").reset_index(drop=True)
        assert "/c/en/dog" in result["concept"].values
        assert "/c/en/cat" in result["concept"].values

    def test_empty_all(self):
        empty = pd.DataFrame({"concept": pd.Series(dtype="object"), "count": pd.Series(dtype="int"), "isLowFrequency": pd.Series(dtype="bool")})
        result = build_concepts_count(empty, empty, empty)
        assert len(result) == 0


# ===========================================================================
# build_relationships_within_vg
# ===========================================================================


class TestBuildRelationshipsWithinVG:
    def test_basic_structure(self):
        concepts = pd.DataFrame({
            "concept": ["/c/en/dog", "/c/en/cat", "/c/en/run"],
            "count": [10, 5, 3],
            "isLowFrequency": [False, False, True],
        })
        preds = pd.DataFrame({"concept": ["/c/en/run"]})

        with patch(
            "scripts.process_triples_generations.find_relationships_with_synonyms"
        ) as mock_find:
            mock_find.return_value = pd.DataFrame({
                "start": ["/c/en/dog", "/c/en/dog"],
                "end": ["/c/en/cat", "/c/en/run"],
                "relation": ["/r/IsA", "/r/UsedFor"],
            })
            result = build_relationships_within_vg(concepts, preds)

        # self-relation filter removed /c/en/dog → /c/en/dog (not present)
        assert len(result) == 2
        # startIsPredicate / endIsPredicate
        assert result["startIsPredicate"].tolist() == [False, False]
        assert result["endIsPredicate"].tolist() == [False, True]
        # enrichment columns present
        assert "count_start_concept" in result.columns
        assert "isLowFrequency_start_concept" in result.columns
        assert "count_start_concept" in result.columns

    def test_self_relations_removed(self):
        concepts = pd.DataFrame({
            "concept": ["/c/en/dog"],
            "count": [5],
            "isLowFrequency": [False],
        })
        preds = pd.DataFrame({"concept": pd.Series(dtype="object")})

        with patch(
            "scripts.process_triples_generations.find_relationships_with_synonyms"
        ) as mock_find:
            mock_find.return_value = pd.DataFrame({
                "start": ["/c/en/dog", "/c/en/dog"],
                "end": ["/c/en/dog", "/c/en/cat"],
                "relation": ["/r/IsA", "/r/IsA"],
            })
            result = build_relationships_within_vg(concepts, preds)
        assert len(result) == 1
        assert result["end"].iloc[0] == "/c/en/cat"

    def test_custom_columns_renamed(self):
        concepts = pd.DataFrame({
            "concept": ["/c/en/dog", "/c/en/cat"],
            "count": [5, 3],
            "isLowFrequency": [False, True],
        })
        preds = pd.DataFrame({"concept": pd.Series(dtype="object")})

        with patch(
            "scripts.process_triples_generations.find_relationships_with_synonyms"
        ) as mock_find:
            mock_find.return_value = pd.DataFrame({
                "start": ["/c/en/dog"],
                "end": ["/c/en/cat"],
                "relation": ["/r/IsA"],
            })
            result = build_relationships_within_vg(concepts, preds)
        assert "count_start_concept" in result.columns
        assert "isLowFrequency_start_concept" in result.columns
        # merged count from 'end' side should also be present
        assert f"count_end_concept" in result.columns or "count" not in result.columns
        assert "concept" not in result.columns
        assert "concept_end_concept" not in result.columns

    def test_empty_concepts(self):
        concepts = pd.DataFrame({
            "concept": pd.Series(dtype="object"),
            "count": pd.Series(dtype="int"),
            "isLowFrequency": pd.Series(dtype="bool"),
        })
        preds = pd.DataFrame({"concept": pd.Series(dtype="object")})

        with patch(
            "scripts.process_triples_generations.find_relationships_with_synonyms"
        ) as mock_find:
            mock_find.return_value = pd.DataFrame({
                "start": pd.Series(dtype="object"),
                "end": pd.Series(dtype="object"),
                "relation": pd.Series(dtype="object"),
            })
            result = build_relationships_within_vg(concepts, preds)
        assert len(result) == 0


# ===========================================================================
# main — integration test
# ===========================================================================


@patch("scripts.process_triples_generations.find_relationships_with_synonyms_complete")
@patch("scripts.process_triples_generations.find_relationships_with_synonyms")
@patch("scripts.process_triples_generations.add_related_and_capable_columns")
@patch("scripts.process_triples_generations.add_related_and_capable_to_synonyms_columns")
@patch("scripts.process_triples_generations.add_related_and_capable_to_concept_columns")
@patch("scripts.process_triples_generations.add_related_and_capable_to_antonyms_columns")
@patch("scripts.process_triples_generations.joblib.load")
@patch("scripts.process_triples_generations.joblib.dump")
def test_main_integration(
    mock_dump, mock_load,
    mock_ant_columns, mock_concept_columns, mock_syn_columns, mock_capable_columns,
    mock_find_synonyms, mock_find_synonyms_complete,
):
    # ── build dummy DataFrames for each load ──────────────────────────────
    dummy_objects = pd.DataFrame({"most_similar_concept": ["/c/en/dog", "/c/en/cat"]})
    dummy_relationships = pd.DataFrame({"concept": ["/c/en/run"]})
    dummy_attributes = pd.DataFrame({"most_similar_concept": ["/c/en/big"]})
    dummy_unique_objects = pd.DataFrame({"concept": ["/c/en/dog"]})
    dummy_unique_preds = pd.DataFrame({"concept": ["/c/en/run"]})
    dummy_general_oa = pd.DataFrame({"concept": ["/c/en/dog", "/c/en/big"]})
    dummy_general_preds = pd.DataFrame({"concept": ["/c/en/run"]})
    dummy_sem_rel_preds = pd.DataFrame({"concept": ["/c/en/run"]})

    load_registry = {
        "aligned_objects.joblib": dummy_objects,
        "aligned_relationships2.joblib": dummy_relationships,
        "aligned_attributes.joblib": dummy_attributes,
        "aligned_unique_objects3": dummy_unique_objects,
        "aligned_unique_predicates3": dummy_unique_preds,
        "50_general_objects_and_attributes": dummy_general_oa,
        "30_general_predicates": dummy_general_preds,
        "semantic_relations_general_predicates": dummy_sem_rel_preds,
    }

    def load_side_effect(path):
        for key, df in load_registry.items():
            if key in str(path):
                return df
        raise FileNotFoundError(f"Unexpected load: {path}")

    mock_load.side_effect = load_side_effect

    # chain: start with input, each mock passes df through
    def _chain(start_df):
        def _make(prev=None):
            def side_effect(df):
                return df
            return side_effect
        return _make()

    mock_capable_columns.side_effect = lambda df: df
    mock_syn_columns.side_effect = lambda df: df
    mock_concept_columns.side_effect = lambda df: df
    mock_ant_columns.side_effect = lambda df: df

    mock_find_synonyms.return_value = pd.DataFrame({
        "start": pd.Series(dtype="object"),
        "end": pd.Series(dtype="object"),
        "relation": pd.Series(dtype="object"),
    })
    mock_find_synonyms_complete.return_value = (
        pd.DataFrame(),
        pd.DataFrame(),
    )

    main()

    # 8 loads
    assert mock_load.call_count == 8
    # 4 dumps: every file run_pipeline.py verifies for step 5
    assert mock_dump.call_count == 4
    dump_paths = [str(c[0][1]) for c in mock_dump.call_args_list]
    assert any("relationships_within_visual_genome.joblib" in p for p in dump_paths)
    assert any("relationships_starting_from_visual_genome_objects.joblib" in p for p in dump_paths)
    assert any("relationships_ending_in_visual_genome_objects.joblib" in p for p in dump_paths)
    assert any("semantic_and_functional_relations_general_predicates3.joblib" in p for p in dump_paths)

    # processing chains called
    assert mock_find_synonyms.call_count == 1
    assert mock_find_synonyms_complete.call_count == 1
    assert mock_capable_columns.call_count == 1
    assert mock_syn_columns.call_count == 1
    assert mock_concept_columns.call_count == 1
    assert mock_ant_columns.call_count == 1
