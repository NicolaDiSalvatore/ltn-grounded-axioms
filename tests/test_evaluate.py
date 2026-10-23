import pytest
import torch
from unittest.mock import patch

from scripts.evaluate import (
    _batch_entity_embeddings,
    run_axiom_satisfaction_analysis,
    score_axioms,
    summarize_satisfaction,
)


def _axioms(n=5, rel_type="IsA", start=0):
    return [
        {
            "axiom_id": f"ax_{i:03d}",
            "relation_type": rel_type,
            "subject": f"subj{i}",
            "object": f"obj{i}",
            "confidence": 0.9,
        }
        for i in range(start, start + n)
    ]


class FakeEmbeddings:
    def __init__(self, n, dim):
        self.num_embeddings = n
        self.embedding_dim = dim
        self.weight = torch.randn(n, dim)
        self._w = self.weight

    def __call__(self, idx):
        return self._w[idx]


class FakeModel:
    def __init__(self, n=200, dim=16, sat_value=0.85):
        self.embedding_dim = dim
        self.entity_embeddings = FakeEmbeddings(n, dim)
        self.sat_value = sat_value
        self.calls = 0

    def axiom_satisfaction(self, ax, batch):
        self.calls += 1
        return torch.tensor(self.sat_value + 0.01 * (batch.shape[0] / 200.0))

    def load_state_dict(self, sd):
        self.loaded_state_dict = sd

    def eval(self):
        return self


class TestSummarizeSatisfaction:
    def test_grouped_by_relation_type(self):
        axioms = _axioms(2, "IsA", 0) + _axioms(2, "Synonym", 2) + _axioms(2, "Disjoint", 4)
        per_axiom = {f"ax_{i:03d}": 0.9 if i < 4 else 0.7 for i in range(6)}
        s = summarize_satisfaction(per_axiom, axioms)
        assert s["by_relation_type"]["IsA"]["count"] == 2
        assert s["by_relation_type"]["IsA"]["n_satisfied_80"] == 2
        assert s["by_relation_type"]["Synonym"]["count"] == 2
        assert s["by_relation_type"]["Disjoint"]["count"] == 2
        assert s["by_relation_type"]["Disjoint"]["n_satisfied_80"] == 0
        assert s["by_relation_type"]["Disjoint"]["fraction_satisfied_80"] == 0.0
        assert s["n_satisfied_80"] == 4

    def test_fraction_satisfied_80(self):
        axioms = _axioms(4)
        per_axiom = {f"ax_{i:03d}": 0.9 if i < 3 else 0.7 for i in range(4)}
        s = summarize_satisfaction(per_axiom, axioms)
        assert s["n_satisfied_80"] == 3
        assert s["fraction_satisfied_80"] == pytest.approx(0.75)
        assert s["by_relation_type"]["IsA"]["fraction_satisfied_80"] == pytest.approx(0.75)

    def test_consistency_flags_weak_axioms(self):
        axioms = _axioms(3, "IsA")
        per_axiom = {"ax_000": 0.95, "ax_001": 0.4, "ax_002": 0.2}
        s = summarize_satisfaction(per_axiom, axioms)
        cons = s["consistency"]
        assert cons["n_weak_axioms"] == 2
        assert {w["axiom_id"] for w in cons["weak_axioms"]} == {"ax_001", "ax_002"}
        assert cons["n_failed_positive_constraints"] == 2
        assert {w["axiom_id"] for w in cons["failed_positive_constraints"]} == {"ax_001", "ax_002"}

    def test_negative_constraints_not_failed_positive(self):
        axioms = _axioms(2, "IsA", 0) + _axioms(2, "Disjoint", 2)
        per_axiom = {"ax_000": 0.4, "ax_001": 0.9, "ax_002": 0.3, "ax_003": 0.3}
        s = summarize_satisfaction(per_axiom, axioms)
        cons = s["consistency"]
        assert cons["n_weak_axioms"] == 3
        assert cons["n_failed_positive_constraints"] == 1
        assert {w["axiom_id"] for w in cons["failed_positive_constraints"]} == {"ax_000"}

    def test_empty_inputs(self):
        s = summarize_satisfaction({}, [])
        assert s["n_axioms"] == 0
        assert s["mean_satisfaction"] is None
        assert s["by_relation_type"] == {}
        assert s["consistency"]["n_weak_axioms"] == 0
        assert s["consistency"]["n_failed_positive_constraints"] == 0


class TestScoreAxioms:
    def test_scores_all_axioms(self):
        axioms = _axioms(250)
        model = FakeModel()
        per_axiom = score_axioms(model, axioms, n_batches=2)
        assert len(per_axiom) == 250  # not capped at the old 200 limit

    def test_averages_over_batches(self):
        axioms = _axioms(2)
        model = FakeModel(n=200)
        per_axiom = score_axioms(model, axioms, n_batches=3)
        assert model.calls == 2 * 3
        assert all(abs(v - 0.86) < 1e-3 for v in per_axiom.values())

    def test_fixed_seed_reproducible(self):
        axioms = _axioms(5)
        m1 = FakeModel(n=200)
        m2 = FakeModel(n=200)
        a = score_axioms(m1, axioms, n_batches=3)
        b = score_axioms(m2, axioms, n_batches=3)
        assert a == b


class TestBatchEntityEmbeddings:
    def test_from_entity_embeddings(self):
        model = FakeModel(n=200, dim=16)
        rng = torch.Generator().manual_seed(7)
        batch = _batch_entity_embeddings(model, rng, 200)
        assert batch.shape == (200, 16)

    def test_random_fallback_when_no_embeddings(self):
        class NoEmbModel:
            embedding_dim = 16
            entity_embeddings = None

        rng = torch.Generator().manual_seed(7)
        batch = _batch_entity_embeddings(NoEmbModel(), rng, 200)
        assert batch.shape == (200, 16)

    def test_seeded_batches_reproducible(self):
        model = FakeModel(n=100, dim=8)
        rng1 = torch.Generator().manual_seed(42)
        b1 = _batch_entity_embeddings(model, rng1, 100)
        rng2 = torch.Generator().manual_seed(42)
        b2 = _batch_entity_embeddings(model, rng2, 100)
        assert torch.equal(b1, b2)


class TestRunAxiomSatisfactionAnalysis:
    def test_checkpoint_missing(self, tmp_path):
        axioms = _axioms(3)
        with patch("scripts.evaluate.CHECKPOINT_DIR", tmp_path):
            result = run_axiom_satisfaction_analysis(axioms)
        assert result["status"] == "checkpoint_missing"
        assert result["n_axioms"] == 3

    def test_checkpoint_ok(self, tmp_path, monkeypatch):
        ckpt_path = tmp_path / "ltn_best.pt"
        ckpt_path.write_bytes(b"placeholder")
        monkeypatch.setattr("scripts.evaluate.CHECKPOINT_DIR", tmp_path)

        ckpt = {
            "pred_names": ["dog", "animal"],
            "relation_names": [],
            "embedding_dim": 16,
            "model_state_dict": {"entity_embeddings.weight": torch.zeros(10, 16)},
        }
        monkeypatch.setattr(torch, "load", lambda *a, **k: ckpt)
        monkeypatch.setattr("scripts.train_ltn.KGLTNModel", lambda *a, **k: FakeModel(n=10))
        monkeypatch.setattr(torch.nn, "Embedding", FakeEmbeddings)

        axioms = _axioms(2, "IsA", 0) + _axioms(1, "Synonym", 2)
        result = run_axiom_satisfaction_analysis(axioms)
        assert result["status"] == "ok"
        assert result["n_axioms"] == 3
        assert result["by_relation_type"]["IsA"]["count"] == 2
        assert result["by_relation_type"]["Synonym"]["count"] == 1
        assert "per_axiom" in result
        assert result["per_axiom"]["ax_000"] is not None
