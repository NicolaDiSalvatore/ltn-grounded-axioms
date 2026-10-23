import pytest
import numpy as np
import pandas as pd


@pytest.fixture
def embeddings_dict():
    return {
        '/c/en/dog': np.array([0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float64),
        '/c/en/cat': np.array([0.2, 0.1, 0.4, 0.3, 0.6], dtype=np.float64),
        '/c/en/domestic_dog': np.array([0.15, 0.25, 0.35, 0.45, 0.55], dtype=np.float64),
        '/c/en/canis_familiaris': np.array([0.12, 0.22, 0.32, 0.42, 0.52], dtype=np.float64),
        '/c/en/feline': np.array([0.22, 0.12, 0.42, 0.32, 0.62], dtype=np.float64),
        '/c/en/run': np.array([0.5, 0.4, 0.3, 0.2, 0.1], dtype=np.float64),
        '/c/en/table': np.array([0.9, 0.1, 0.8, 0.2, 0.7], dtype=np.float64),
        '/c/en/chair': np.array([0.8, 0.2, 0.7, 0.3, 0.6], dtype=np.float64),
        '/c/en/sit': np.array([0.4, 0.5, 0.2, 0.1, 0.3], dtype=np.float64),
        '/c/en/object': np.array([0.5, 0.5, 0.5, 0.5, 0.5], dtype=np.float64),
    }


@pytest.fixture
def concepts(embeddings_dict):
    return list(embeddings_dict.keys())


@pytest.fixture
def vectors(embeddings_dict):
    raw = np.array(list(embeddings_dict.values()), dtype=np.float64)
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return raw / norms


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        'synsets': [
            ['dog.n.01'],
            ['cat.n.01'],
        ]
    })


# ---------------------------------------------------------------------------
# Statistics generation fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_similarities_df():
    return pd.DataFrame({
        'top_5_similarities': [
            [0.95, 0.70, 0.60, 0.50, 0.40],
            [0.90, 0.80, 0.75, 0.60, 0.55],
            [0.99, 0.98, 0.97, 0.96, 0.95],
        ]
    })


@pytest.fixture
def metrics_df():
    return pd.DataFrame({
        'mean_similarity': [0.63, 0.72, 0.97],
        'ratio_to_mean': [2.0, 1.5, 1.1],
        'similarity_dropoff': [0.55, 0.35, 0.04],
        'difference_to_mean': [0.40, 0.25, 0.02],
    })


@pytest.fixture
def sample_axioms_df():
    return pd.DataFrame({
        'axiom': [
            'climb(x) → climbable(x)',
            'sit(x) → sittable(x)',
            'run(x) → fast(x)',
            'walk(x) -> slow(x)',
            None,
        ]
    })


@pytest.fixture
def sample_negative_axioms_df():
    return pd.DataFrame({
        'negative_fol_axioms': [
            '¬climb(x, y) ∨ ¬climbable(y)',
            '¬sit(x, y) ∨ sittable(y)',
            'climbable(x) → ¬heavy(x)',
            None,
        ]
    })


@pytest.fixture
def sample_equivalence_axioms_df():
    return pd.DataFrame({
        'axiom': [
            'climb(x, y) ↔ ascend(x, y)',
            'descend(x, y) ↔ climb(x, y)',
            'sit(x, y) → rest(x, y)',
            None,
        ]
    })


@pytest.fixture
def sample_relationship_df():
    return pd.DataFrame({
        'concept': ['/c/en/dog', '/c/en/cat', '/c/en/dog'],
        '/r/IsA': [5, 3, 5],
        '/r/UsedFor': [2, 1, 2],
        '/r/AtLocation': [4, 2, 4],
        '/r/RelatedTo': [7, 6, 7],
    })
