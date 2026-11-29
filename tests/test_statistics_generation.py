from unittest.mock import patch, MagicMock
import numpy as np
import pandas as pd
import pytest
from src.statistics_generation import (
    count_strings_in_df_column,
    count_strings_with_frequency,
    calculate_alignment_metrics,
    calculate_mean_std_alignment_metrics,
    count_predicate_in_lhs,
    count_negative_axioms_for_df,
    count_equivalence_axioms_for_df,
    process_row,
    clean_nan_from_lists,
    format_list_for_latex,
    wrap_labels,
    standardize_most_similar_concept,
    get_total_counts,
    categorize_relationships,
    safe_convert_to_int,
    load_joblib_file,
)


# ---------------------------------------------------------------------------
# count_strings_in_df_column
# ---------------------------------------------------------------------------

def test_count_strings_in_df_column_list_values():
    df = pd.DataFrame({'items': [['a', 'b'], ['a'], ['c', 'b']]})
    result = count_strings_in_df_column(df, 'items')
    assert list(result['items']) == ['a', 'b', 'c']
    assert list(result['count']) == [2, 2, 1]


def test_count_strings_in_df_column_string_values():
    df = pd.DataFrame({'items': ['a', 'b', 'a']})
    result = count_strings_in_df_column(df, 'items')
    assert list(result['items']) == ['a', 'b']
    assert list(result['count']) == [2, 1]


def test_count_strings_in_df_column_mixed():
    df = pd.DataFrame({'items': [['a', 'b'], 'a', 'c']})
    result = count_strings_in_df_column(df, 'items')
    assert result['count'].sum() == 4


def test_count_strings_in_df_column_empty_lists():
    df = pd.DataFrame({'items': [[], [], []]})
    result = count_strings_in_df_column(df, 'items')
    assert result.empty


def test_count_strings_in_df_column_empty_dataframe():
    df = pd.DataFrame({'items': []})
    result = count_strings_in_df_column(df, 'items')
    assert result.empty


# ---------------------------------------------------------------------------
# count_strings_with_frequency
# ---------------------------------------------------------------------------

def test_count_strings_with_frequency_list_values():
    df = pd.DataFrame({
        'items': [['a', 'b'], ['a']],
        'Frequency': [2, 3],
    })
    result = count_strings_with_frequency(df, 'items')
    assert result.loc[result['items'] == 'a', 'count_in_Visual_Genome'].iloc[0] == 5
    assert result.loc[result['items'] == 'b', 'count_in_Visual_Genome'].iloc[0] == 2


def test_count_strings_with_frequency_string_values():
    df = pd.DataFrame({
        'items': ['a', 'b', 'a'],
        'Frequency': [2, 1, 3],
    })
    result = count_strings_with_frequency(df, 'items')
    assert result.loc[result['items'] == 'a', 'count_in_Visual_Genome'].iloc[0] == 5
    assert result.loc[result['items'] == 'b', 'count_in_Visual_Genome'].iloc[0] == 1


def test_count_strings_with_frequency_zero_frequency():
    df = pd.DataFrame({
        'items': [['a', 'b'], ['a']],
        'Frequency': [0, 0],
    })
    result = count_strings_with_frequency(df, 'items')
    assert result.empty


# ---------------------------------------------------------------------------
# calculate_alignment_metrics
# ---------------------------------------------------------------------------

def test_calculate_alignment_metrics_adds_columns(sample_similarities_df):
    result = calculate_alignment_metrics(sample_similarities_df)
    for col in ['mean_similarity', 'ratio_to_mean', 'similarity_dropoff', 'difference_to_mean']:
        assert col in result.columns


def test_calculate_alignment_metrics_known_values():
    df = pd.DataFrame({'top_5_similarities': [[0.9, 0.8, 0.7, 0.6, 0.5]]})
    result = calculate_alignment_metrics(df)
    row = result.iloc[0]
    assert row['mean_similarity'] == pytest.approx(0.7)
    assert row['ratio_to_mean'] == pytest.approx(0.9 / np.mean([0.8, 0.7, 0.6, 0.5]))
    assert row['similarity_dropoff'] == pytest.approx(0.4)
    assert row['difference_to_mean'] == pytest.approx(0.9 - np.mean([0.8, 0.7, 0.6, 0.5]))


def test_calculate_alignment_metrics_single_element():
    df = pd.DataFrame({'top_5_similarities': [[0.9]]})
    result = calculate_alignment_metrics(df)
    row = result.iloc[0]
    assert row['similarity_dropoff'] == 0
    assert row['ratio_to_mean'] == 1.0
    assert row['difference_to_mean'] == 0.0
    assert row['mean_similarity'] == pytest.approx(0.9)


def test_calculate_alignment_metrics_keeps_original_columns(sample_similarities_df):
    result = calculate_alignment_metrics(sample_similarities_df)
    assert 'top_5_similarities' in result.columns


# ---------------------------------------------------------------------------
# calculate_mean_std_alignment_metrics
# ---------------------------------------------------------------------------

def test_calculate_mean_std_alignment_metrics_shape(metrics_df):
    result = calculate_mean_std_alignment_metrics(metrics_df)
    assert list(result.columns) == ['Mean', 'Standard Deviation', '25th Percentile', '75th Percentile']
    assert list(result.index) == ['mean_similarity', 'ratio_to_mean', 'similarity_dropoff', 'difference_to_mean']


def test_calculate_mean_std_alignment_metrics_values(metrics_df):
    result = calculate_mean_std_alignment_metrics(metrics_df)
    assert result.loc['mean_similarity', 'Mean'] == pytest.approx(0.773333, rel=1e-3)
    assert result.loc['similarity_dropoff', '25th Percentile'] == pytest.approx(0.195, rel=1e-3)
    assert result.loc['ratio_to_mean', '75th Percentile'] == pytest.approx(1.75, rel=1e-3)


def test_calculate_mean_std_alignment_metrics_single_row():
    df = pd.DataFrame({
        'mean_similarity': [0.5],
        'ratio_to_mean': [2.0],
        'similarity_dropoff': [0.3],
        'difference_to_mean': [0.2],
    })
    result = calculate_mean_std_alignment_metrics(df)
    assert pd.isna(result.loc['mean_similarity', 'Standard Deviation'])


# ---------------------------------------------------------------------------
# count_predicate_in_lhs
# ---------------------------------------------------------------------------

def test_count_predicate_in_lhs_matches_with_arrow(sample_axioms_df):
    assert count_predicate_in_lhs('climb', sample_axioms_df) == 1


def test_count_predicate_in_lhs_matches_with_dash(sample_axioms_df):
    assert count_predicate_in_lhs('walk', sample_axioms_df) == 1


def test_count_predicate_in_lhs_no_match(sample_axioms_df):
    assert count_predicate_in_lhs('fly', sample_axioms_df) == 0


def test_count_predicate_in_lhs_empty_dataframe():
    df = pd.DataFrame({'axiom': []})
    assert count_predicate_in_lhs('climb', df) == 0


def test_count_predicate_in_lhs_non_string_predicate(sample_axioms_df):
    assert count_predicate_in_lhs(None, sample_axioms_df) == 0
    assert count_predicate_in_lhs(123, sample_axioms_df) == 0


# ---------------------------------------------------------------------------
# count_negative_axioms_for_df
# ---------------------------------------------------------------------------

def test_count_negative_axioms_for_df_matches(sample_negative_axioms_df):
    assert count_negative_axioms_for_df('climb', sample_negative_axioms_df) == 1


def test_count_negative_axioms_for_df_no_match(sample_negative_axioms_df):
    assert count_negative_axioms_for_df('fly', sample_negative_axioms_df) == 0


def test_count_negative_axioms_for_df_no_disjunction():
    df = pd.DataFrame({'negative_fol_axioms': ['¬climb(x)']})
    assert count_negative_axioms_for_df('climb', df) == 0


def test_count_negative_axioms_for_df_non_string_predicate(sample_negative_axioms_df):
    assert count_negative_axioms_for_df(None, sample_negative_axioms_df) == 0


# ---------------------------------------------------------------------------
# count_equivalence_axioms_for_df
# ---------------------------------------------------------------------------

def test_count_equivalence_axioms_for_df_matches_both_sides(sample_equivalence_axioms_df):
    assert count_equivalence_axioms_for_df('/c/en/climb', sample_equivalence_axioms_df) == 2


def test_count_equivalence_axioms_for_df_matches_descend(sample_equivalence_axioms_df):
    assert count_equivalence_axioms_for_df('/c/en/descend', sample_equivalence_axioms_df) == 1


def test_count_equivalence_axioms_for_df_no_match(sample_equivalence_axioms_df):
    assert count_equivalence_axioms_for_df('/c/en/fly', sample_equivalence_axioms_df) == 0


# ---------------------------------------------------------------------------
# process_row
# ---------------------------------------------------------------------------

def test_process_row_subject_and_object_only():
    result = process_row(['a', 'b'], ['c'])
    assert sorted(result) == ['a', 'b', 'c']


def test_process_row_with_predicate_string():
    result = process_row(['a', 'b'], ['c'], 'd')
    assert sorted(result) == ['a', 'b', 'c', 'd']


def test_process_row_with_predicate_list():
    result = process_row(['a'], ['b'], ['c', 'd'])
    assert sorted(result) == ['a', 'b', 'c', 'd']


def test_process_row_deduplicates():
    result = process_row(['a', 'b'], ['a', 'c'], 'c')
    assert sorted(result) == ['a', 'b', 'c']


def test_process_row_none_predicate():
    result = process_row(['a'], ['b'], None)
    assert sorted(result) == ['a', 'b']


def test_process_row_empty_lists():
    result = process_row([], [])
    assert result == []


# ---------------------------------------------------------------------------
# clean_nan_from_lists
# ---------------------------------------------------------------------------

def test_clean_nan_from_lists_removes_nan():
    df = pd.DataFrame({'col': [[1.0, float('nan'), 2.0], [float('nan')]]})
    result = clean_nan_from_lists(df, ['col'])
    assert result['col'].iloc[0] == [1.0, 2.0]
    assert result['col'].iloc[1] == []


def test_clean_nan_from_lists_non_list_passthrough():
    df = pd.DataFrame({'col': ['hello', 42]})
    result = clean_nan_from_lists(df, ['col'])
    assert result['col'].iloc[0] == 'hello'
    assert result['col'].iloc[1] == 42


def test_clean_nan_from_lists_column_missing():
    df = pd.DataFrame({'a': [[1.0, float('nan')]]})
    result = clean_nan_from_lists(df, ['nonexistent'])
    row = result['a'].iloc[0]
    assert row[0] == 1.0
    assert pd.isna(row[1])


def test_clean_nan_from_lists_already_clean():
    df = pd.DataFrame({'col': [[1, 2], [3]]})
    result = clean_nan_from_lists(df, ['col'])
    assert result['col'].iloc[0] == [1, 2]
    assert result['col'].iloc[1] == [3]


# ---------------------------------------------------------------------------
# format_list_for_latex
# ---------------------------------------------------------------------------

def test_format_list_for_latex():
    result = format_list_for_latex(['a', 'b', 'c'], 'MyList')
    assert '\\begin{lstlisting}' in result
    assert 'MyList:' in result
    assert 'a' in result
    assert 'b' in result
    assert 'c' in result
    assert '\\end{lstlisting}' in result


def test_format_list_for_latex_empty():
    result = format_list_for_latex([], 'Empty')
    assert 'Empty:' in result


# ---------------------------------------------------------------------------
# wrap_labels
# ---------------------------------------------------------------------------

def test_wrap_labels_long_labels():
    labels = ['very long label', 'short']
    result = wrap_labels(labels, max_width=5)
    assert '\n' in result[0]
    assert '\n' not in result[1]


def test_wrap_labels_short_labels():
    labels = ['hi', 'ok']
    result = wrap_labels(labels, max_width=10)
    for r in result:
        assert '\n' not in r


# ---------------------------------------------------------------------------
# standardize_most_similar_concept
# ---------------------------------------------------------------------------

def test_standardize_most_similar_concept_none():
    df = pd.DataFrame({'most_similar_concept': [None]})
    result = standardize_most_similar_concept(df)
    assert result['most_similar_concept'].iloc[0] is None


def test_standardize_most_similar_concept_already_formatted():
    df = pd.DataFrame({'most_similar_concept': ['/c/en/dog']})
    result = standardize_most_similar_concept(df)
    assert result['most_similar_concept'].iloc[0] == '/c/en/dog'


def test_standardize_most_similar_concept_raw():
    df = pd.DataFrame({'most_similar_concept': ['dog']})
    result = standardize_most_similar_concept(df)
    assert result['most_similar_concept'].iloc[0] == '/c/en/dog'


def test_standardize_most_similar_concept_list():
    df = pd.DataFrame({'most_similar_concept': [['dog', 'cat']]})
    result = standardize_most_similar_concept(df)
    assert result['most_similar_concept'].iloc[0] == '/c/en/dog, /c/en/cat'


def test_standardize_most_similar_concept_comma_separated():
    df = pd.DataFrame({'most_similar_concept': ['dog, cat']})
    result = standardize_most_similar_concept(df)
    assert result['most_similar_concept'].iloc[0] == '/c/en/dog, /c/en/cat'


def test_standardize_most_similar_concept_mixed_formats():
    df = pd.DataFrame({'most_similar_concept': ['/c/en/dog, cat']})
    result = standardize_most_similar_concept(df)
    assert result['most_similar_concept'].iloc[0] == '/c/en/dog, /c/en/cat'


# ---------------------------------------------------------------------------
# get_total_counts
# ---------------------------------------------------------------------------

def test_get_total_counts_returns_transposed(sample_relationship_df):
    result = get_total_counts(sample_relationship_df)
    assert result.columns.tolist() == ['Total Count']
    assert '/r/IsA' in result.index


def test_get_total_counts_deduplicates_concepts(sample_relationship_df):
    result = get_total_counts(sample_relationship_df)
    assert result.loc['/r/IsA', 'Total Count'] == 8
    assert result.loc['/r/RelatedTo', 'Total Count'] == 13


# ---------------------------------------------------------------------------
# categorize_relationships
# ---------------------------------------------------------------------------

def test_categorize_relationships_maps_to_macrocategories():
    df = pd.DataFrame({
        'Total Count': [10, 5, 3],
    }, index=['/r/IsA', '/r/UsedFor', '/r/AtLocation'])
    result = categorize_relationships(df)
    assert 'Ontological Relationships' in result.index
    assert 'Functional Relationships' in result.index
    assert 'Spatial Relationships' in result.index
    assert result.loc['Ontological Relationships', 'Count'] == 10
    assert result.loc['Functional Relationships', 'Count'] == 5
    assert result.loc['Spatial Relationships', 'Count'] == 3


def test_categorize_relationships_unknown_relation():
    df = pd.DataFrame({
        'Total Count': [7],
    }, index=['/r/Unknown'])
    result = categorize_relationships(df)
    assert all(result['Count'] == 0)


# ---------------------------------------------------------------------------
# safe_convert_to_int
# ---------------------------------------------------------------------------

def test_safe_convert_to_int_valid():
    assert safe_convert_to_int('5') == 5
    assert safe_convert_to_int(5.0) == 5
    assert safe_convert_to_int('3.0') == 3


def test_safe_convert_to_int_nan():
    assert safe_convert_to_int(float('nan')) is None
    assert safe_convert_to_int(None) is None


def test_safe_convert_to_int_invalid():
    assert safe_convert_to_int('not_a_number') is None


# ---------------------------------------------------------------------------
# load_joblib_file
# ---------------------------------------------------------------------------

@patch('src.statistics_generation.joblib.load')
def test_load_joblib_file_success(mock_load: MagicMock):
    mock_load.return_value = {'key': 'value'}
    result = load_joblib_file('dummy.joblib')
    assert result == {'key': 'value'}


@patch('src.statistics_generation.joblib.load')
def test_load_joblib_file_failure(mock_load: MagicMock):
    mock_load.side_effect = FileNotFoundError('file not found')
    result = load_joblib_file('missing.joblib')
    assert result is None


def test_alignment_metrics_v2_fills_every_column():
    """statistics_generation2 used to leave difference_to_mean empty and fail."""
    from src.statistics_generation2 import (calculate_alignment_metrics as calc2,
                                            calculate_mean_std_alignment_metrics)

    df = pd.DataFrame({"top_5_similarities": [[1.0, 0.8, 0.6], [0.9, 0.9, 0.6]]}, index=[5, 7])
    out = calc2(df)
    assert len(out) == 2
    assert out["difference_to_mean"].tolist() == pytest.approx([0.3, 0.15])
    assert not calculate_mean_std_alignment_metrics(out).isna().any().any()
