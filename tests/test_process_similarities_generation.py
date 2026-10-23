from unittest.mock import patch, MagicMock
import pandas as pd
import pytest

from scripts.process_similarities_generation import main


def _df(concepts, **extra):
    data = {"concept": concepts, "Frequency": [1] * len(concepts)}
    data.update(extra)
    return pd.DataFrame(data)


DUMMY_GENERAL_PREDICATES = _df(["/c/en/run", "/c/en/walk"])
DUMMY_PREDICATES = _df(["/c/en/love", "/c/en/hate"])
DUMMY_GENERAL_OA = _df(
    ["/c/en/dog", "/c/en/cat"],
    similarity=[0.9, 0.8],
    top_5_concepts=[[], []],
    top_5_similarities=[[], []],
)
DUMMY_OA = _df(
    ["/c/en/table", "/c/en/chair"],
    similarity=[0.9, 0.8],
    top_5_concepts=[[], []],
    top_5_similarities=[[], []],
)
DUMMY_OBJECTS = _df(["/c/en/dog", "/c/en/cat"])
DUMMY_ATTRIBUTES = _df(["/c/en/big", "/c/en/small"])


def _synonyms_side_effect(df, **kwargs):
    """Simulate find_extended_synonyms_in_df."""
    df = df.copy()
    df["extended_synonyms"] = [
        ["/c/en/animal", "/c/en/entity", "/c/en"] for _ in range(len(df))
    ]
    return df


def _antonyms_side_effect(df, **kwargs):
    """Simulate find_extended_antonyms_in_df."""
    df = df.copy()
    df["extended_antonyms"] = [["/c/en/nothing"] for _ in range(len(df))]
    return df


LOAD_REGISTRY = {
    "aligned_unique_objects3": DUMMY_OBJECTS,
    "aligned_unique_predicates3": DUMMY_PREDICATES,
    "aligned_unique_attributes3": DUMMY_ATTRIBUTES,
    "aligned_unique_objects_and_attributes3": DUMMY_OA,
    "50_general_objects_and_attributes": DUMMY_GENERAL_OA,
    "30_general_predicates": DUMMY_GENERAL_PREDICATES,
}


def _load_side_effect(path):
    for key, df in LOAD_REGISTRY.items():
        if key in str(path):
            return df
    raise FileNotFoundError(f"Unexpected load: {path}")


# ── integration test ────────────────────────────────────────────────────────


def test_main_calls_processing_functions():
    with patch(
        "scripts.process_similarities_generation.find_extended_synonyms_in_df",
        side_effect=_synonyms_side_effect,
    ) as mock_syn:
        with patch(
            "scripts.process_similarities_generation.find_extended_antonyms_in_df",
            side_effect=_antonyms_side_effect,
        ) as mock_ant:
            with patch(
                "scripts.process_similarities_generation.joblib.load",
                side_effect=_load_side_effect,
            ):
                with patch(
                    "scripts.process_similarities_generation.joblib.dump",
                ) as mock_dump:

                    main()

    # synonyms: called for all 6 blocks
    assert mock_syn.call_count == 6
    # antonyms: called only for blocks 1-2 (general_predicates + predicates)
    assert mock_ant.call_count == 2

    # 7 dump calls for 7 output files
    assert mock_dump.call_count == 7

    paths = [str(call[0][1]) for call in mock_dump.call_args_list]
    expected = [
        "semantic_relations_general_predicates.joblib",
        "semantic_relations_predicates2.joblib",
        "semantic_relations_general_objects_and_attributes.joblib",
        "semantic_relations_objects_and_attributes.joblib",
        "concepts_semantically_related_to_objects_and_attributes.joblib",
        "concepts_semantically_related_to_objects.joblib",
        "concepts_semantically_related_to_attributes.joblib",
    ]
    for substr in expected:
        assert any(substr in p for p in paths), f"Missing dump: {substr}"


def test_main_applies_c_en_filter_to_blocks_4_5_6():
    """Blocks 4-6 filter '/c/en' from extended_synonyms; blocks 1-3 do not."""
    with patch(
        "scripts.process_similarities_generation.find_extended_synonyms_in_df",
        side_effect=_synonyms_side_effect,
    ):
        with patch(
            "scripts.process_similarities_generation.find_extended_antonyms_in_df",
            side_effect=_antonyms_side_effect,
        ):
            with patch(
                "scripts.process_similarities_generation.joblib.load",
                side_effect=_load_side_effect,
            ):
                with patch(
                    "scripts.process_similarities_generation.joblib.dump",
                ) as mock_dump:

                    main()

    # Identify each dump by its output path
    dump_map = {}
    for call in mock_dump.call_args_list:
        path = str(call[0][1])
        df = call[0][0]
        dump_map[path] = df

    # Blocks 1-2 (general predicates + predicates) → NO filter → '/c/en' present
    gen_pred = dump_map[
        [p for p in dump_map if "semantic_relations_general_predicates.joblib" in p][0]
    ]
    pred = dump_map[
        [p for p in dump_map if "semantic_relations_predicates2.joblib" in p][0]
    ]
    for row in gen_pred["extended_synonyms"]:
        assert "/c/en" in row
    for row in pred["extended_synonyms"]:
        assert "/c/en" in row

    # Block 3 (general OA) → NO filter → '/c/en' present
    gen_oa = dump_map[
        [p for p in dump_map if "semantic_relations_general_objects_and_attributes.joblib" in p][0]
    ]
    for row in gen_oa["extended_synonyms"]:
        assert "/c/en" in row

    # Block 4 (OA) → FILTER applied → '/c/en' removed
    oa_key = [p for p in dump_map if "semantic_relations_objects_and_attributes.joblib" in p and "general" not in p][0]
    oa = dump_map[oa_key]
    for row in oa["extended_synonyms"]:
        assert "/c/en" not in row
        assert "/c/en/animal" in row and "/c/en/entity" in row

    # Block 5 (objects) → FILTER applied
    obj_key = [p for p in dump_map if "concepts_semantically_related_to_objects.joblib" in p][0]
    objs = dump_map[obj_key]
    for row in objs["extended_synonyms"]:
        assert "/c/en" not in row

    # Block 6 (attributes) → FILTER applied
    attr_key = [p for p in dump_map if "concepts_semantically_related_to_attributes.joblib" in p][0]
    attrs = dump_map[attr_key]
    for row in attrs["extended_synonyms"]:
        assert "/c/en" not in row

    # Block 4's second dump (concepts_semantically_related_to_objects_and_attributes)
    # should be identical to the first
    dup_key = [p for p in dump_map if "concepts_semantically_related_to_objects_and_attributes.joblib" in p][0]
    dup_df = dump_map[dup_key]
    pd.testing.assert_frame_equal(dup_df, oa)


# ── unit tests for the /c/en filter lambda ───────────────────────────────────


def test_c_en_filter_removes_sentinel():
    df = pd.DataFrame({
        "concept": ["/c/en/dog"],
        "extended_synonyms": [["/c/en/animal", "/c/en/entity", "/c/en"]],
    })
    df["extended_synonyms"] = df["extended_synonyms"].apply(
        lambda synonyms: [s for s in synonyms if s != "/c/en"]
    )
    assert df["extended_synonyms"].iloc[0] == ["/c/en/animal", "/c/en/entity"]


def test_c_en_filter_all_sentinel():
    df = pd.DataFrame({
        "concept": ["/c/en/x"],
        "extended_synonyms": [["/c/en", "/c/en"]],
    })
    df["extended_synonyms"] = df["extended_synonyms"].apply(
        lambda synonyms: [s for s in synonyms if s != "/c/en"]
    )
    assert df["extended_synonyms"].iloc[0] == []


def test_c_en_filter_empty_list():
    df = pd.DataFrame({
        "concept": ["/c/en/x"],
        "extended_synonyms": [[]],
    })
    df["extended_synonyms"] = df["extended_synonyms"].apply(
        lambda synonyms: [s for s in synonyms if s != "/c/en"]
    )
    assert df["extended_synonyms"].iloc[0] == []
