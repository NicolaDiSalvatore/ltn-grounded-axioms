from unittest.mock import patch, MagicMock
import pandas as pd
import pytest

from scripts.process_hierarchies_generation import main


def _df(concepts, col="concept"):
    return pd.DataFrame({col: list(concepts)})


# ── integration test ────────────────────────────────────────────────────────


@patch("scripts.process_hierarchies_generation.find_hierarchical_concepts_batch")
@patch("scripts.process_hierarchies_generation.joblib.load")
@patch("scripts.process_hierarchies_generation.joblib.dump")
def test_main_integration(mock_dump, mock_load, mock_find_hcb):
    dummy_objects = _df(["/c/en/dog", "/c/en/cat"])
    dummy_predicates = _df(["/c/en/run", "/c/en/walk"])
    dummy_attributes = _df(["/c/en/big", "/c/en/small"])
    dummy_oa = _df(["/c/en/dog", "/c/en/cat", "/c/en/big"],
                   col="concept")
    dummy_hypernyms = pd.DataFrame({"Hypernyms": ["/c/en/animal", "/c/en/entity"]})
    dummy_sem_func = pd.DataFrame({
        "related_to": [["/c/en/dog"]],
        "capable_of": [["/c/en/run"]],
        "not_capable_of": [["/c/en/fly"]],
    })

    load_registry = {
        "aligned_unique_objects3": dummy_objects,
        "aligned_unique_predicates3": dummy_predicates,
        "aligned_unique_attributes3": dummy_attributes,
        "aligned_unique_objects_and_attributes3": dummy_oa,
        "general_hypernyms_count": dummy_hypernyms,
        "semantic_and_functional_relations_general_predicates3": dummy_sem_func,
    }

    def load_side_effect(path):
        for key, df in load_registry.items():
            if key in str(path):
                return df
        raise FileNotFoundError(f"Unexpected load: {path}")

    mock_load.side_effect = load_side_effect

    fake_result = pd.DataFrame({"concept": [], "Hypernyms": [], "Hyponyms": []})
    mock_find_hcb.return_value = fake_result

    main()

    # 6 loads
    assert mock_load.call_count == 6

    # find_hierarchical_concepts_batch called 8 times (5 concept + 3 functional relation)
    assert mock_find_hcb.call_count == 8

    # 6 dumps
    assert mock_dump.call_count == 6

    dump_paths = [str(call[0][1]) for call in mock_dump.call_args_list]
    expected = [
        "objects_hierarchies3.joblib",
        "attributes_hierarchies.joblib",
        "objects_and_attributes_hierarchies3.joblib",
        "predicates_hierarchies.joblib",
        "general_hypernyms_hierarchies.joblib",
        "semantic_and_functional_relations_general_predicates_with_hierarchies.joblib",
    ]
    for substr in expected:
        assert any(substr in p for p in dump_paths), f"Missing dump: {substr}"


# ── verify the rename and call signatures ────────────────────────────────────


@patch("scripts.process_hierarchies_generation.find_hierarchical_concepts_batch")
@patch("scripts.process_hierarchies_generation.joblib.load")
@patch("scripts.process_hierarchies_generation.joblib.dump")
def test_general_hypernyms_rename(mock_dump, mock_load, mock_find_hcb):
    """general_hypernyms_count column 'Hypernyms' is renamed to 'concept' before calling find_hierarchical_concepts_batch."""
    dummy_objects = _df(["/c/en/dog"])
    dummy_predicates = _df(["/c/en/run"])
    dummy_attributes = _df(["/c/en/big"])
    dummy_oa = _df(["/c/en/dog"])
    dummy_hypernyms = pd.DataFrame({"Hypernyms": ["/c/en/animal", "/c/en/entity"]})
    dummy_sem_func = pd.DataFrame({
        "related_to": [[]], "capable_of": [[]], "not_capable_of": [[]],
    })

    load_registry = {
        "aligned_unique_objects3": dummy_objects,
        "aligned_unique_predicates3": dummy_predicates,
        "aligned_unique_attributes3": dummy_attributes,
        "aligned_unique_objects_and_attributes3": dummy_oa,
        "general_hypernyms_count": dummy_hypernyms,
        "semantic_and_functional_relations_general_predicates3": dummy_sem_func,
    }

    def load_side_effect(path):
        for key, df in load_registry.items():
            if key in str(path):
                return df
        raise FileNotFoundError(f"Unexpected load: {path}")

    mock_load.side_effect = load_side_effect
    mock_find_hcb.return_value = pd.DataFrame()
    mock_dump.return_value = None

    main()

    # The 5th call (index 4) should be general_hypernyms_hierarchies with 'concept' column
    call_args_list = mock_find_hcb.call_args_list
    gen_hyper_call = call_args_list[4]
    df_arg = gen_hyper_call[0][0]

    assert "concept" in df_arg.columns, "Hypernyms column should be renamed to 'concept'"
    assert "Hypernyms" not in df_arg.columns or all(
        c != "Hypernyms" for c in df_arg.columns[:1]
    )
    assert list(df_arg["concept"]) == ["/c/en/animal", "/c/en/entity"]


@patch("scripts.process_hierarchies_generation.find_hierarchical_concepts_batch")
@patch("scripts.process_hierarchies_generation.joblib.load")
@patch("scripts.process_hierarchies_generation.joblib.dump")
def test_functional_relation_chained_calls(mock_dump, mock_load, mock_find_hcb):
    """The 3 functional relation calls use the correct concept_column / hypernyms_column / hyponyms_column kwargs."""
    dummy_objects = _df(["/c/en/dog"])
    dummy_predicates = _df(["/c/en/run"])
    dummy_attributes = _df(["/c/en/big"])
    dummy_oa = _df(["/c/en/dog"])
    dummy_hypernyms = pd.DataFrame({"Hypernyms": ["/c/en/animal"]})
    dummy_sem_func = pd.DataFrame({
        "related_to": [["/c/en/dog"]],
        "capable_of": [["/c/en/run"]],
        "not_capable_of": [["/c/en/fly"]],
    })

    load_registry = {
        "aligned_unique_objects3": dummy_objects,
        "aligned_unique_predicates3": dummy_predicates,
        "aligned_unique_attributes3": dummy_attributes,
        "aligned_unique_objects_and_attributes3": dummy_oa,
        "general_hypernyms_count": dummy_hypernyms,
        "semantic_and_functional_relations_general_predicates3": dummy_sem_func,
    }

    def load_side_effect(path):
        for key, df in load_registry.items():
            if key in str(path):
                return df
        raise FileNotFoundError(f"Unexpected load: {path}")

    mock_load.side_effect = load_side_effect
    mock_find_hcb.side_effect = lambda df, **kwargs: df

    main()

    # Calls 6-8 (indices 5, 6, 7) are the functional relation calls
    calls = mock_find_hcb.call_args_list

    # related_to call
    assert calls[5][1].get("concept_column") == "related_to"
    assert calls[5][1].get("hypernyms_column") == "related_to_hypernyms"
    assert calls[5][1].get("hyponyms_column") == "related_to_hyponyms"

    # capable_of call
    assert calls[6][1].get("concept_column") == "capable_of"
    assert calls[6][1].get("hypernyms_column") == "capable_of_hypernyms"
    assert calls[6][1].get("hyponyms_column") == "capable_of_hyponyms"

    # not_capable_of call
    assert calls[7][1].get("concept_column") == "not_capable_of"
    assert calls[7][1].get("hypernyms_column") == "not_capable_of_hypernyms"
    assert calls[7][1].get("hyponyms_column") == "not_capable_of_hyponyms"
    assert calls[7][1].get("max_depth") == 1

    # related_to and capable_of should be limited to depth 4
    assert calls[5][1].get("max_depth") == 4
    assert calls[6][1].get("max_depth") == 4
