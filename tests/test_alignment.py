from unittest.mock import patch, MagicMock
from typing import Any
import numpy as np
from numpy.typing import NDArray
import pandas as pd
import pytest
from src.alignment import (
    format_concept,
    load_numberbatch,
    get_synset_embedding,
    get_synset_embedding_with_pos,
    find_most_similar_batch,
    find_most_similar_hybrid,
    find_similar_concepts_in_dataframe,
    is_valid_concept,
    find_top_5_similar_batch,
    find_top_5_similar_hybrid,
    find_top_5_similar_concepts_in_dataframe,
)

# ---------------------------------------------------------------------------
# format_concept
# ---------------------------------------------------------------------------

def test_format_concept_none() -> None:
    assert format_concept(None) is None

def test_format_concept_already_formatted() -> None:
    assert format_concept('/c/en/dog') == '/c/en/dog'

def test_format_concept_raw() -> None:
    assert format_concept('dog') == '/c/en/dog'

def test_format_concept_empty_string() -> None:
    assert format_concept('') == '/c/en/'

# ---------------------------------------------------------------------------
# load_numberbatch
# ---------------------------------------------------------------------------

@patch('src.alignment.joblib.load')
def test_load_numberbatch_filters_english(mock_joblib_load: MagicMock) -> None:
    mock_joblib_load.return_value = {
        '/c/en/dog': np.array([0.1, 0.2]),
        '/c/en/cat': np.array([0.3, 0.4]),
        '/c/fr/chat': np.array([0.5, 0.6]),
        '/c/de/hund': np.array([0.7, 0.8]),
    }
    result = load_numberbatch('dummy.joblib')
    assert set(result.keys()) == {'/c/en/dog', '/c/en/cat'}

@patch('src.alignment.joblib.load')
def test_load_numberbatch_empty(mock_joblib_load: MagicMock) -> None:
    mock_joblib_load.return_value = {}
    result = load_numberbatch('dummy.joblib')
    assert result == {}

@patch('src.alignment.joblib.load')
def test_load_numberbatch_only_non_english(mock_joblib_load: MagicMock) -> None:
    mock_joblib_load.return_value = {
        '/c/fr/chat': np.array([0.1, 0.2]),
        '/c/de/hund': np.array([0.3, 0.4]),
    }
    result = load_numberbatch('dummy.joblib')
    assert result == {}

# ---------------------------------------------------------------------------
# load_numberbatch – plain-word key format (the fix for the empty pipeline)
# ---------------------------------------------------------------------------

@patch('src.alignment.joblib.load')
def test_load_numberbatch_plain_word_keys_transformed(mock_joblib_load: MagicMock) -> None:
    """Plain-word keys (e.g. 'dog') should be wrapped to /c/en/dog."""
    mock_joblib_load.return_value = {
        'dog': np.array([0.1, 0.2]),
        'cat': np.array([0.3, 0.4]),
    }
    result = load_numberbatch('dummy.joblib')
    assert '/c/en/dog' in result
    assert '/c/en/cat' in result
    assert len(result) == 2

@patch('src.alignment.joblib.load')
def test_load_numberbatch_plain_words_and_uris(mock_joblib_load: MagicMock) -> None:
    """If keys are already URI-prefixed, they should be filtered normally."""
    mock_joblib_load.return_value = {
        '/c/en/dog': np.array([0.1, 0.2]),
        '/c/en/cat': np.array([0.3, 0.4]),
    }
    result = load_numberbatch('dummy.joblib')
    assert '/c/en/dog' in result
    assert '/c/en/cat' in result
    assert '/c/fr/chat' not in result

@patch('src.alignment.joblib.load')
def test_load_numberbatch_plain_word_embedding_preserved(mock_joblib_load: MagicMock) -> None:
    """The vector values should be preserved through the transformation."""
    vec = np.array([0.1, 0.2, 0.3])
    mock_joblib_load.return_value = {'dog': vec}
    result = load_numberbatch('dummy.joblib')
    assert np.array_equal(result['/c/en/dog'], vec)

# ---------------------------------------------------------------------------
# get_synset_embedding
# ---------------------------------------------------------------------------

def test_get_synset_embedding_returns_average(embeddings_dict: dict[str, NDArray[np.float64]]) -> None:
    embedding = get_synset_embedding(['dog.n.01'], embeddings_dict)
    assert embedding is not None
    assert embedding.shape == (5,)

def test_get_synset_embedding_no_matches(embeddings_dict: dict[str, NDArray[np.float64]]) -> None:
    result = get_synset_embedding(['abacus.n.01'], {})
    assert result is None

def test_get_synset_embedding_empty_synsets(embeddings_dict: dict[str, NDArray[np.float64]]) -> None:
    result = get_synset_embedding([], embeddings_dict)
    assert result is None

# ---------------------------------------------------------------------------
# get_synset_embedding_with_pos
# ---------------------------------------------------------------------------

def test_get_synset_embedding_with_pos_returns_embedding_and_pos(
    embeddings_dict: dict[str, NDArray[np.float64]]
) -> None:
    embedding, pos = get_synset_embedding_with_pos(['dog.n.01'], embeddings_dict)
    assert embedding is not None
    assert embedding.shape == (5,)
    assert pos is not None

def test_get_synset_embedding_with_pos_no_matches() -> None:
    result, pos = get_synset_embedding_with_pos(['abacus.n.01'], {})
    assert result is None
    assert pos is None

# ---------------------------------------------------------------------------
# find_most_similar_batch
# ---------------------------------------------------------------------------

def test_find_most_similar_batch() -> None:
    vectors: NDArray[np.float64] = np.array(
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64
    )
    query: NDArray[np.float64] = np.array([1, 0.1, 0], dtype=np.float64)
    idx, sim = find_most_similar_batch(query, vectors, batch_size=2)
    assert idx == 0
    assert sim > 0.9

def test_find_most_similar_batch_none_embedding() -> None:
    idx, sim = find_most_similar_batch(None, np.array([[1, 0, 0]]))
    assert idx is None
    assert sim == 0.0

def test_find_most_similar_batch_ties() -> None:
    vectors: NDArray[np.float64] = np.array(
        [[1, 0, 0], [1, 0, 0]], dtype=np.float64
    )
    query: NDArray[np.float64] = np.array([1, 0, 0], dtype=np.float64)
    idx, sim = find_most_similar_batch(query, vectors, batch_size=3)
    assert idx is not None
    assert sim == pytest.approx(1.0)

# ---------------------------------------------------------------------------
# find_most_similar_hybrid
# ---------------------------------------------------------------------------

def test_find_most_similar_hybrid_falls_back_to_batch(
    embeddings_dict: dict[str, NDArray[np.float64]],
    concepts: list[str],
    vectors: NDArray[np.float64],
) -> None:
    synset_embedding = get_synset_embedding(['dog.n.01'], embeddings_dict)
    concept, sim = find_most_similar_hybrid(
        synset_embedding, vectors, embeddings_dict, concepts, ['dog.n.01']
    )
    assert concept is not None
    assert concept.startswith('/c/en/')
    assert 0 < sim <= 1.0
    assert 'dog' in concept.lower() or 'canis' in concept.lower()

def test_find_most_similar_hybrid_none_embedding(
    embeddings_dict: dict[str, NDArray[np.float64]],
    concepts: list[str],
    vectors: NDArray[np.float64],
) -> None:
    concept, sim = find_most_similar_hybrid(
        None, vectors, embeddings_dict, concepts, ['dog.n.01']
    )
    assert concept is None
    assert sim == 0.0

# ---------------------------------------------------------------------------
# find_similar_concepts_in_dataframe
# ---------------------------------------------------------------------------

def test_find_similar_concepts_in_dataframe_adds_columns(
    embeddings_dict: dict[str, NDArray[np.float64]],
    concepts: list[str],
    vectors: NDArray[np.float64],
    sample_df: pd.DataFrame,
) -> None:
    orig_cols = set(sample_df.columns)
    result = find_similar_concepts_in_dataframe(sample_df, embeddings_dict, vectors, concepts)
    assert 'most_similar_concept' in result.columns
    assert 'similarity' in result.columns
    assert orig_cols.issubset(set(result.columns))

def test_find_similar_concepts_in_dataframe_finds_dog(
    embeddings_dict: dict[str, NDArray[np.float64]],
    concepts: list[str],
    vectors: NDArray[np.float64],
) -> None:
    df: pd.DataFrame = pd.DataFrame({'synsets': [['dog.n.01']]})
    result: pd.DataFrame = find_similar_concepts_in_dataframe(df, embeddings_dict, vectors, concepts)
    row: pd.Series[Any] = result.iloc[0]
    assert row['most_similar_concept'] is not None
    assert 'dog' in row['most_similar_concept'].lower() or 'canis' in row['most_similar_concept'].lower()
    assert 0 < row['similarity'] <= 1.0

def test_find_similar_concepts_in_dataframe_empty_synsets(
    embeddings_dict: dict[str, NDArray[np.float64]],
    concepts: list[str],
    vectors: NDArray[np.float64],
) -> None:
    df: pd.DataFrame = pd.DataFrame({'synsets': [[]]})
    result: pd.DataFrame = find_similar_concepts_in_dataframe(df, embeddings_dict, vectors, concepts)
    assert result.iloc[0]['most_similar_concept'] is None
    assert result.iloc[0]['similarity'] == 0.0

# ---------------------------------------------------------------------------
# is_valid_concept
# ---------------------------------------------------------------------------

def test_is_valid_concept_valid_word() -> None:
    assert is_valid_concept('dog') is True

def test_is_valid_concept_non_alpha() -> None:
    assert is_valid_concept('123') is False
    assert is_valid_concept('dog-cat') is False
    assert is_valid_concept('') is False

def test_is_valid_concept_non_word() -> None:
    assert is_valid_concept('xyqzz') is False

# ---------------------------------------------------------------------------
# find_top_5_similar_batch
# ---------------------------------------------------------------------------

def test_find_top_5_similar_batch_basic() -> None:
    vectors: NDArray[np.float64] = np.array([
        [1, 0, 0], [0.9, 0.1, 0], [0.8, 0.2, 0],
        [0, 1, 0], [0, 0.9, 0.1],
    ], dtype=np.float64)
    concepts: list[str] = ['/c/en/dog', '/c/en/cat', '/c/en/run', '/c/en/table', '/c/en/chair']
    synset_embedding: NDArray[np.float64] = np.array([1, 0, 0], dtype=np.float64)
    top_concepts, top_sims = find_top_5_similar_batch(
        synset_embedding, vectors, concepts, None, batch_size=3
    )
    assert len(top_concepts) <= 5
    assert len(top_concepts) == len(top_sims)
    for s in top_sims:
        assert 0 <= s <= 1

@patch('src.alignment.is_valid_concept', return_value=True)
def test_find_top_5_similar_batch_searches_all_batches(_mock_valid: MagicMock) -> None:
    """Regression: the search used to stop after the first batch that yielded
    20 valid concepts, so a best match beyond the first batch was never found."""
    rng = np.random.default_rng(0)
    # First batch: 30 weakly similar concepts; best match sits in the last batch.
    weak = np.column_stack([np.full(30, 0.1), rng.random((30, 2))])
    vectors = np.vstack([weak, [[0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0]]])
    concepts = [f'/c/en/a{i}' for i in range(30)] + ['/c/en/zebra', '/c/en/table']
    top_concepts, top_sims = find_top_5_similar_batch(
        np.array([1.0, 0.0, 0.0]), vectors, concepts, None, batch_size=30
    )
    assert top_concepts[0] == '/c/en/table'
    assert top_sims[0] == pytest.approx(1.0)
    assert top_sims == sorted(top_sims, reverse=True)

def test_find_top_5_similar_batch_none_embedding() -> None:
    concepts_list: list[str] = ['/c/en/dog']
    result_c, result_s = find_top_5_similar_batch(
        None, np.array([[1, 0, 0]]), concepts_list, None
    )
    assert result_c == []
    assert result_s == []

# ---------------------------------------------------------------------------
# find_top_5_similar_hybrid
# ---------------------------------------------------------------------------

def test_find_top_5_similar_hybrid(
    embeddings_dict: dict[str, NDArray[np.float64]],
    concepts: list[str],
    vectors: NDArray[np.float64],
) -> None:
    synset_embedding, synset_pos = get_synset_embedding_with_pos(['dog.n.01'], embeddings_dict)
    top_concepts, top_sims = find_top_5_similar_hybrid(
        synset_embedding, vectors, embeddings_dict, concepts, ['dog.n.01'], synset_pos
    )
    assert len(top_concepts) == 5
    assert len(top_sims) == 5
    for c, s in zip(top_concepts, top_sims):
        assert c.startswith('/c/en/')
        assert 0 < s <= 1

@patch('src.alignment.is_valid_concept', return_value=True)
def test_find_top_5_similar_hybrid_lemma_ranks_first(_mock_valid: MagicMock) -> None:
    """The synset's own word stays the top-1 even when a near-synonym embeds
    closer; search results fill the remaining slots in similarity order."""
    emb = {
        '/c/en/inward': np.array([1.0, 0.0, 0.0]),
        '/c/en/in': np.array([0.6, 0.8, 0.0]),
        '/c/en/inside': np.array([0.9, 0.1, 0.0]),
        '/c/en/table': np.array([0.0, 0.0, 1.0]),
    }
    concepts = list(emb)
    vectors = np.array(list(emb.values()))
    top_c, top_s = find_top_5_similar_hybrid(
        np.array([1.0, 0.0, 0.0]), vectors, emb, concepts, ['in.r.01', 'in.r.02'], None)
    assert top_c[0] == '/c/en/in'
    assert top_c.count('/c/en/in') == 1
    assert top_c[1:3] == ['/c/en/inward', '/c/en/inside']
    assert top_s[1:] == sorted(top_s[1:], reverse=True)

def test_find_top_5_similar_hybrid_none_embedding(
    embeddings_dict: dict[str, NDArray[np.float64]],
    concepts: list[str],
    vectors: NDArray[np.float64],
) -> None:
    result_c, result_s = find_top_5_similar_hybrid(
        None, vectors, embeddings_dict, concepts, ['dog.n.01'], None
    )
    assert result_c == []
    assert result_s == []

# ---------------------------------------------------------------------------
# find_top_5_similar_concepts_in_dataframe
# ---------------------------------------------------------------------------

def test_find_top_5_similar_concepts_in_dataframe_adds_columns(
    embeddings_dict: dict[str, NDArray[np.float64]],
    concepts: list[str],
    vectors: NDArray[np.float64],
    sample_df: pd.DataFrame,
) -> None:
    orig_cols = set(sample_df.columns)
    result = find_top_5_similar_concepts_in_dataframe(sample_df, embeddings_dict, vectors, concepts)
    assert 'top_5_concepts' in result.columns
    assert 'top_5_similarities' in result.columns
    assert orig_cols.issubset(set(result.columns))

def test_find_top_5_similar_concepts_in_dataframe_returns_lists(
    embeddings_dict: dict[str, NDArray[np.float64]],
    concepts: list[str],
    vectors: NDArray[np.float64],
) -> None:
    df: pd.DataFrame = pd.DataFrame({'synsets': [['dog.n.01']]})
    result: pd.DataFrame = find_top_5_similar_concepts_in_dataframe(df, embeddings_dict, vectors, concepts)
    row: pd.Series[Any] = result.iloc[0]
    assert isinstance(row['top_5_concepts'], list)
    assert isinstance(row['top_5_similarities'], list)
    assert len(row['top_5_concepts']) == 5

def test_find_top_5_similar_concepts_in_dataframe_empty_synsets(
    embeddings_dict: dict[str, NDArray[np.float64]],
    concepts: list[str],
    vectors: NDArray[np.float64],
) -> None:
    df: pd.DataFrame = pd.DataFrame({'synsets': [[]]})
    result: pd.DataFrame = find_top_5_similar_concepts_in_dataframe(df, embeddings_dict, vectors, concepts)
    assert result.iloc[0]['top_5_concepts'] is None
    assert result.iloc[0]['top_5_similarities'] is None
