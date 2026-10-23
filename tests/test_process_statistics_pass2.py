from unittest.mock import patch, MagicMock
import numpy as np
import pandas as pd
import pytest

from scripts.process_statistics_pass2 import main


# ===========================================================================
# main — integration test
# ===========================================================================


@pytest.fixture
def mock_data():
    """Build minimal DataFrames for all joblib loads in main()."""
    # ── alignment metrics inputs (lines 53-58) ──────────────────────────────
    def alignment_df(concepts):
        return pd.DataFrame({
            "concept": concepts,
            "top_5_similarities": [[0.9, 0.8, 0.7, 0.6, 0.5]] * len(concepts),
            "similarity": [0.9] * len(concepts),
            "top_5_concepts": [[c] for c in concepts],
        })

    aligned_unique_objects_and_attributes = alignment_df(["/c/en/dog", "/c/en/cat"])
    aligned_unique_attributes = alignment_df(["/c/en/tall", "/c/en/short"])
    aligned_unique_objects = alignment_df(["/c/en/dog", "/c/en/cat"])
    aligned_unique_predicates = alignment_df(["/c/en/see", "/c/en/hear"])
    predicates_hierarchies = pd.DataFrame({
        "concept": ["/c/en/see"],
        "Hypernyms": [["/c/en/perceive"]],
    })

    # ── aligned_relationships2 (line 60) ────────────────────────────────────
    aligned_relationships = pd.DataFrame({
        "object_name": ["obj1", "obj2"],
        "subject_name": ["subj1", "subj2"],
        "top_5_concepts": [[], []],
        "top_5_similarities": [[], []],
        "object_synsets": [["cat.n.01"], ["dog.n.01"]],
        "subject_synsets": [["dog.n.01"], ["cat.n.01"]],
        "synsets": [["see.v.01"], ["hear.v.01"]],
        "subject_id": [1, 2],
        "subject_x": [0, 1],
        "subject_h": [50, 60],
        "subject_w": [50, 60],
        "subject_y": [10, 20],
        "object_id": [1, 2],
        "object_x": [0, 1],
        "object_h": [50, 60],
        "object_w": [50, 60],
        "object_y": [10, 20],
        "image_id_x": [1, 2],
        "image_id_y": [1, 2],
        "concept": ["/c/en/see", "/c/en/hear"],
        "Frequency": [5, 3],
    })

    # ── Axiom DataFrames (lines 63-89) ──────────────────────────────────────
    def axiom_df(axioms=None, has_axiom=True):
        if axioms is None:
            axioms = ["/c/en/see(x, y) → /c/en/animal(x)"]
        return pd.DataFrame({
            "concept": ["/c/en/see"],
            "axiom": axioms,
            "has_axiom": [has_axiom],
        })

    positive_domain_fol_axioms = axiom_df()
    positive_range_fol_axioms = axiom_df()
    positive_domain_using_capable_of_fol_axioms = axiom_df()
    negative_domain_using_not_capable_of_fol_axioms = axiom_df()
    hypernyms_fol_axioms = pd.DataFrame({
        "FOL_axioms_list": [["/c/en/dog(z) → /c/en/animal(z)"]],
    })
    hypernyms_fol_axioms2 = hypernyms_fol_axioms.copy()
    negative_axioms_with_predicates = pd.DataFrame({
        "negative_fol_axioms": ["¬/c/en/run(x,y) ∨ ¬/c/en/sit(x,y)"],
    })
    negative_axioms_with_predicates_antonyms = pd.DataFrame({
        "negative_fol_axioms": ["¬/c/en/walk(x,y) ∨ ¬/c/en/swim(x,y)"],
    })
    negative_axioms_with_general_objects_and_attributes = pd.DataFrame({
        "unique_axioms": ["¬dog(x) ∨ ¬cat(x)"],
    })
    equivalence_fol_axioms_for_objects_and_attributes = ["∀x (dog(x) ↔ canine(x))"]
    equivalence_fol_axioms_for_predicates = ["∀x ∀y (see(x, y) ↔ watch(x, y))"]
    objects_and_attributes_hypernyms_fol_axioms_extended = pd.DataFrame({
        "concept": ["/c/en/dog", "/c/en/cat"],
        "positive_domain_fol_axioms_with_hypernyms": [[], []],
        "positive_range_fol_axioms_with_hypernyms": [[], []],
        "positive_domain_using_capable_of_fol_axioms_list_with_hypernyms": [[], []],
        "negative_domain_using_not_capable_of_fol_axioms_list_with_hypernyms": [[], []],
        "negative_axioms_with_general_objects_and_attributes_list_with_hypernyms": [[], []],
        "equivalence_fol_axioms_for_objects_and_attributes_list_with_hypernyms": [[], []],
        "FOL_ontological_axioms": [[], []],
    })
    predicates_fol_axioms = pd.DataFrame({
        "concept": ["/c/en/see", "/c/en/hear"],
        "positive_domain_axiom": [None, None],
        "positive_range_axiom": [None, None],
        "positive_domain_using_capable_of_axiom": [None, None],
        "negative_domain_using_not_capable_of_axiom": [None, None],
        "negative_axioms_with_predicate": [None, None],
        "equivalence_axioms_with_predicate": [None, None],
    })

    # ── aligned_objects_and_attributes (line 131) ───────────────────────────
    aligned_objects_and_attributes = pd.DataFrame({
        "object_id": [1, 2],
        "x": [0, 1],
        "h": [50, 60],
        "w": [50, 60],
        "y": [10, 20],
        "synsets": [("dog.n.01",), ("cat.n.01",)],
        "concept": ["/c/en/dog", "/c/en/cat"],
        "similarity": [0.9, 0.8],
    })

    # ── ConceptNet / hierarchy files (lines 896-957) ────────────────────────
    aligned_objects = pd.DataFrame({
        "most_similar_concept": ["/c/en/dog", "/c/en/cat"],
    })
    aligned_attributes = pd.DataFrame({
        "most_similar_concept": ["/c/en/tall", "/c/en/short"],
    })
    aligned_relationships_rel = pd.DataFrame({
        "top_5_concepts": [["/c/en/see"], ["/c/en/hear"]],
        "most_similar_concept": ["/c/en/see", "/c/en/hear"],
    })
    objects_and_attributes_hierarchies = pd.DataFrame({
        "concept": ["/c/en/dog", "/c/en/cat"],
        "Hypernyms": [["/c/en/animal"], ["/c/en/animal"]],
        "Frequency": [1, 1],
    })
    aligned_objects2 = pd.DataFrame({"concept": ["/c/en/dog", "/c/en/cat"]})
    aligned_attributes2 = pd.DataFrame({"concept": ["/c/en/tall"]})
    hypernyms_count_loaded = pd.DataFrame({
        "Hypernyms": ["/c/en/animal"],
        "count": [2],
        "count_in_Visual_Genome": [1],
    })

    return {
        "aligned_unique_objects_and_attributes3": aligned_unique_objects_and_attributes,
        "aligned_unique_attributes3": aligned_unique_attributes,
        "aligned_unique_objects3": aligned_unique_objects,
        "aligned_unique_predicates3": aligned_unique_predicates,
        "predicates_hierarchies": predicates_hierarchies,
        "aligned_relationships2": aligned_relationships,
        "positive_domain_fol_axioms_limited": positive_domain_fol_axioms,
        "positive_range_fol_axioms_limited": positive_range_fol_axioms,
        "positive_domain_using_capable_of_fol_axioms_limited": (
            positive_domain_using_capable_of_fol_axioms
        ),
        "negative_domain_using_not_capable_of_fol_axioms_limited": (
            negative_domain_using_not_capable_of_fol_axioms
        ),
        "hypernyms_fol_axioms": hypernyms_fol_axioms,
        "hypernyms_fol_axioms2": hypernyms_fol_axioms2,
        "negative_axioms_with_predicates": negative_axioms_with_predicates,
        "negative_axioms_with_predicates_antonyms": negative_axioms_with_predicates_antonyms,
        "negative_axioms_with_general_objects_and_attributes": (
            negative_axioms_with_general_objects_and_attributes
        ),
        "equivalence_fol_axioms_for_objects_and_attributes": (
            equivalence_fol_axioms_for_objects_and_attributes
        ),
        "equivalence_fol_axioms_for_predicates": equivalence_fol_axioms_for_predicates,
        "hypernyms_fol_axioms_extended2": objects_and_attributes_hypernyms_fol_axioms_extended,
        "predicates_fol_axioms2": predicates_fol_axioms,
        "aligned_objects_and_attributes": aligned_objects_and_attributes,
        "aligned_predicates3": pd.DataFrame({
            "object_synsets": [("cat.n.01",)],
            "subject_synsets": [("dog.n.01",)],
            "synsets": [("see.v.01",)],
            "subject_id": [1],
            "subject_x": [0],
            "subject_h": [50],
            "subject_w": [50],
            "subject_y": [10],
            "object_id": [1],
            "object_x": [0],
            "object_h": [50],
            "object_w": [50],
            "object_y": [10],
            "image_id": [1],
            "Frequency": [5],
            "subject_concept": ["/c/en/dog"],
            "subject_similarity": [0.9],
            "object_concept": ["/c/en/cat"],
            "object_similarity": [0.8],
            "predicate_concept": ["/c/en/see"],
            "predicate_similarity": [0.9],
            "predicate_synsets": [("see.v.01",)],
            "positive_domain_fol_axioms_count": [1],
            "positive_range_fol_axioms_count": [1],
            "positive_domain_using_capable_of_fol_axioms_count": [1],
            "negative_domain_using_not_capable_of_fol_axioms_count": [1],
            "negative_axioms_with_predicates_count": [1],
            "equivalence_fol_axioms_for_predicates_count": [1],
        }),
        "aligned_objects": aligned_objects,
        "aligned_attributes": aligned_attributes,
        "aligned_relationships": aligned_relationships_rel,
        "objects_and_attributes_hierarchies3": objects_and_attributes_hierarchies,
        "aligned_objects2": aligned_objects2,
        "aligned_attributes2": aligned_attributes2,
        "hypernyms_count": hypernyms_count_loaded,
    }


def _lookup_key(path_str, registry):
    best_key = None
    best_len = -1
    for key in registry:
        if key in path_str and len(key) > best_len:
            best_key = key
            best_len = len(key)
    return best_key


@patch("scripts.process_statistics_pass2.plt")
@patch("scripts.process_statistics_pass2.sns")
@patch("scripts.process_statistics_pass2.calculate_alignment_metrics")
@patch("scripts.process_statistics_pass2.calculate_mean_std_alignment_metrics")
@patch("scripts.process_statistics_pass2.fetch_relationship_counts_optimized")
@patch("scripts.process_statistics_pass2.standardize_most_similar_concept")
@patch("scripts.process_statistics_pass2.count_strings_in_df_column")
@patch("scripts.process_statistics_pass2.count_strings_with_frequency")
@patch("scripts.process_statistics_pass2.joblib.load")
@patch("scripts.process_statistics_pass2.joblib.dump")
def test_main_integration(
    mock_dump,
    mock_load,
    mock_count_strings_freq,
    mock_count_strings_col,
    mock_standardize,
    mock_fetch_rels,
    mock_mean_std,
    mock_align_metrics,
    mock_sns,
    mock_plt,
    mock_data,
):
    def load_side_effect(path):
        path_str = str(path)
        key = _lookup_key(path_str, mock_data)
        if key:
            return mock_data[key]
        raise FileNotFoundError(f"Unexpected load: {path_str}")

    mock_load.side_effect = load_side_effect

    def _align_side_effect(df, top_k=5):
        df_out = df.copy()
        for col in ["mean_similarity", "ratio_to_mean", "similarity_dropoff", "difference_to_mean"]:
            df_out[col] = 0.0
        return df_out

    mock_align_metrics.side_effect = _align_side_effect

    def _mean_std_side_effect(df):
        return pd.DataFrame({
            "Mean": [0.0, 0.0, 0.0, 0.0],
            "Standard Deviation": [0.0, 0.0, 0.0, 0.0],
            "25th Percentile": [0.0, 0.0, 0.0, 0.0],
            "75th Percentile": [0.0, 0.0, 0.0, 0.0],
        }, index=["mean_similarity", "ratio_to_mean", "similarity_dropoff", "difference_to_mean"])

    mock_mean_std.side_effect = _mean_std_side_effect
    mock_fetch_rels.return_value = pd.DataFrame({"concept": ["/c/en/dog"]})
    mock_standardize.side_effect = lambda df, **kw: df
    def _count_strings_side_effect(df, col):
        if col == "concept":
            return pd.DataFrame({col: df[col].unique(), "count": [1] * len(df[col].unique())})
        return pd.DataFrame({col: ["/c/en/animal"], "count": [2]})

    mock_count_strings_col.side_effect = _count_strings_side_effect
    mock_count_strings_freq.return_value = pd.DataFrame({
        "Hypernyms": ["/c/en/animal"], "count_in_Visual_Genome": [1],
    })

    main()

    assert mock_load.call_count == 24
    assert mock_dump.call_count == 2

    assert mock_align_metrics.call_count == 4
    assert mock_mean_std.call_count == 4
    assert mock_standardize.call_count == 0
    assert mock_fetch_rels.call_count == 0
    assert mock_count_strings_col.call_count == 3
    assert mock_count_strings_freq.call_count == 1

    # Verify dump paths
    dump_paths = [str(c[0][1]) for c in mock_dump.call_args_list]
    expected_dumps = [
        "hypernyms_count",
        "fol_axioms_in_images2",
    ]
    for substr in expected_dumps:
        assert any(substr in p for p in dump_paths), f"Missing dump: {substr}"
