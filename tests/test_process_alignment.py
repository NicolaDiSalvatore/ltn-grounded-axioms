import numpy as np
import pandas as pd
import pytest
from scripts.process_alignment import extract_unique_alignment


# ---------------------------------------------------------------------------
# extract_unique_alignment — with most_similar_concept column present
# ---------------------------------------------------------------------------

def test_extract_unique_alignment_with_concept_column():
    df = pd.DataFrame({
        'synsets': [['dog.n.01'], ['cat.n.01']],
        'most_similar_concept': ['/c/en/dog', '/c/en/cat'],
        'similarity': [0.95, 0.90],
    })
    result = extract_unique_alignment(
        df, ['synsets', 'concept', 'similarity'])
    assert list(result.columns) == ['synsets', 'concept', 'similarity']
    assert len(result) == 2
    assert result['concept'].iloc[0] == '/c/en/dog'
    assert result['concept'].iloc[1] == '/c/en/cat'


def test_extract_unique_alignment_formats_raw_concept():
    df = pd.DataFrame({
        'synsets': [['dog.n.01']],
        'most_similar_concept': ['dog'],
        'similarity': [0.95],
    })
    result = extract_unique_alignment(
        df, ['synsets', 'concept', 'similarity'])
    assert result['concept'].iloc[0] == '/c/en/dog'


def test_extract_unique_alignment_drops_none_concept():
    df = pd.DataFrame({
        'synsets': [['dog.n.01'], ['cat.n.01']],
        'most_similar_concept': ['/c/en/dog', None],
        'similarity': [0.95, 0.0],
    })
    result = extract_unique_alignment(
        df, ['synsets', 'concept', 'similarity'])
    assert len(result) == 1
    assert result['concept'].iloc[0] == '/c/en/dog'


def test_extract_unique_alignment_keeps_different_concepts_per_synset():
    df = pd.DataFrame({
        'synsets': [['dog.n.01'], ['dog.n.01']],
        'most_similar_concept': ['/c/en/dog', '/c/en/canis_familiaris'],
        'similarity': [0.95, 0.85],
    })
    result = extract_unique_alignment(
        df, ['synsets', 'concept', 'similarity'])
    assert len(result) == 2


def test_extract_unique_alignment_empty_dataframe():
    df = pd.DataFrame({
        'synsets': pd.Series(dtype='object'),
        'most_similar_concept': pd.Series(dtype='object'),
        'similarity': pd.Series(dtype='float64'),
    })
    result = extract_unique_alignment(
        df, ['synsets', 'concept', 'similarity'])
    assert len(result) == 0
    assert list(result.columns) == ['synsets', 'concept', 'similarity']


# ---------------------------------------------------------------------------
# extract_unique_alignment — without most_similar_concept (relationships path)
# ---------------------------------------------------------------------------

def test_extract_unique_alignment_uses_top_5_concepts():
    df = pd.DataFrame({
        'synsets': [['dog.n.01'], ['cat.n.01']],
        'top_5_concepts': [['/c/en/dog', '/c/en/canis_familiaris'],
                           ['/c/en/cat', '/c/en/feline']],
        'top_5_similarities': [[0.95, 0.85], [0.90, 0.80]],
    })
    result = extract_unique_alignment(
        df, ['synsets', 'concept', 'similarity'])
    assert len(result) == 2
    assert result['concept'].iloc[0] == '/c/en/dog'
    assert result['concept'].iloc[1] == '/c/en/cat'


def test_extract_unique_alignment_top_5_empty_list():
    df = pd.DataFrame({
        'synsets': [['dog.n.01']],
        'top_5_concepts': [[]],
        'top_5_similarities': [[]],
    })
    result = extract_unique_alignment(
        df, ['synsets', 'concept', 'similarity'])
    assert len(result) == 0


def test_extract_unique_alignment_top_5_all_none():
    df = pd.DataFrame({
        'synsets': [['dog.n.01']],
        'top_5_concepts': [[None, None]],
        'top_5_similarities': [[0.0, 0.0]],
    })
    result = extract_unique_alignment(
        df, ['synsets', 'concept', 'similarity'])
    assert len(result) == 0


def test_extract_unique_alignment_empty_top_5_dataframe():
    df = pd.DataFrame({
        'synsets': pd.Series(dtype='object'),
        'top_5_concepts': pd.Series(dtype='object'),
        'top_5_similarities': pd.Series(dtype='object'),
    })
    result = extract_unique_alignment(
        df, ['synsets', 'concept', 'similarity'])
    assert len(result) == 0
    assert list(result.columns) == ['synsets', 'concept', 'similarity']


# ---------------------------------------------------------------------------
# extract_unique_alignment — column renaming
# ---------------------------------------------------------------------------

def test_extract_unique_alignment_custom_column_map():
    df = pd.DataFrame({
        'synsets': [['dog.n.01']],
        'most_similar_concept': ['/c/en/dog'],
        'similarity': [0.95],
    })
    result = extract_unique_alignment(
        df, ['my_synsets', 'my_concept', 'my_similarity'])
    assert list(result.columns) == ['my_synsets', 'my_concept', 'my_similarity']
