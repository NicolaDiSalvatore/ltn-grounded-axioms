import pytest
import torch
from unittest.mock import patch

import numpy as np

from scripts.evaluate import (
    _auc,
    _batch_entity_embeddings,
    corrupt_axioms,
    discrimination,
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
        per_axiom = score_axioms(model, axioms, n_batches=3, batch_size=200)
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
        from scripts.train_ltn import KGLTNModel

        monkeypatch.setattr("scripts.evaluate.CHECKPOINT_DIR", tmp_path)
        model = KGLTNModel(16, ["subj0", "obj0", "subj1", "obj1", "subj2", "obj2"], [], hidden=8)
        model.load_embeddings(np.random.randn(10, 16).astype(np.float32), {})
        torch.save(
            {
                "pred_names": ["subj0", "obj0", "subj1", "obj1", "subj2", "obj2"],
                "relation_names": [],
                "embedding_dim": 16,
                "hidden": 8,
                "model_state_dict": model.state_dict(),
            },
            tmp_path / "ltn_best.pt",
        )

        axioms = _axioms(2, "IsA", 0) + _axioms(1, "Synonym", 2)
        result = run_axiom_satisfaction_analysis(axioms, entity_to_id={})
        assert result["status"] == "ok"
        assert result["n_axioms"] == 3
        assert result["by_relation_type"]["IsA"]["count"] == 2
        assert result["by_relation_type"]["Synonym"]["count"] == 1
        assert result["per_axiom"]["ax_000"] is not None
        assert "untrained_model" in result["baselines"]
        assert "quantified_trained" in result["discrimination"]
        # no split field -> falls back to in-sample evaluation, and says so
        assert result["evaluated_on"] == "all_axioms_in_sample"


class TestFullDomainScoring:
    def test_full_domain_single_pass(self):
        model = FakeModel(n=50)
        score_axioms(model, _axioms(3))  # default batch_size=None -> full domain
        assert model.calls == 3

    def test_full_domain_batch_covers_all_entities(self):
        model = FakeModel(n=37, dim=4)
        rng = torch.Generator().manual_seed(0)
        assert _batch_entity_embeddings(model, rng, None).shape == (37, 4)


class TestAuc:
    def test_perfect_and_chance(self):
        assert _auc([0.9, 0.8], [0.1, 0.2]) == 1.0
        assert _auc([0.1], [0.9]) == 0.0
        assert _auc([0.5, 0.5], [0.5, 0.5]) == 0.5

    def test_empty(self):
        assert _auc([], [0.1]) is None


class TestCorruptAxioms:
    def _ax(self):
        return [
            {"axiom_id": "a", "relation_type": "IsA", "subject": "dog", "object": "animal",
             "objects": ["animal"], "arity": 1},
            {"axiom_id": "b", "relation_type": "IsA", "subject": "cat", "object": "pet",
             "objects": ["pet"], "arity": 1},
            {"axiom_id": "c", "relation_type": "Disjoint", "subject": "car", "object": "tree",
             "objects": ["tree"], "arity": 1},
            {"axiom_id": "d", "relation_type": "IsA", "subject": "oak", "object": "tree",
             "objects": ["tree"], "arity": 1},
        ]

    def test_only_positive_types_and_never_known_objects(self):
        axioms = self._ax()
        corrupted = corrupt_axioms(axioms, seed=1)
        assert {c["corrupted_from"] for c in corrupted} <= {"a", "b", "d"}
        for c in corrupted:
            assert c["object"] != c["subject"]
            original = next(a for a in axioms if a["axiom_id"] == c["corrupted_from"])
            assert c["object"] != original["object"]
            assert c["axiom_id"].startswith("corrupt_")

    def test_deterministic(self):
        assert corrupt_axioms(self._ax(), seed=3) == corrupt_axioms(self._ax(), seed=3)


class TestDiscrimination:
    def test_auc_per_type(self):
        true = [{"axiom_id": "a", "relation_type": "IsA"}, {"axiom_id": "b", "relation_type": "IsA"}]
        corr = [{"axiom_id": "ca", "relation_type": "IsA"}, {"axiom_id": "cb", "relation_type": "IsA"}]
        d = discrimination({"a": 0.9, "b": 0.8}, {"ca": 0.2, "cb": 0.85}, true, corr)
        assert d["auc"] == 0.75
        assert d["by_relation_type"]["IsA"]["n_true"] == 2


def test_corrupt_axioms_type_matched():
    """A class consequent is replaced by a class, and never by a true hypernym."""
    from scripts.evaluate import corrupt_axioms

    def ax(i, rel, s, o, split="test", arity=1):
        return {"axiom_id": f"a{i}", "relation_type": rel, "subject": s, "object": o,
                "objects": [o], "arity": arity, "split": split}

    classes = ["animal", "mammal", "furniture", "vehicle", "garment", "fruit", "tool"]
    axioms = [ax(i, "IsA", f"thing{i}", c) for i, c in enumerate(classes)]
    axioms += [ax(100, "IsA", "dog", "canine"),
               ax(101, "Synonym", "sofa", "couch"), ax(102, "Synonym", "car", "auto")]
    out = {c["corrupted_from"]: c for c in corrupt_axioms(axioms, type_matched=True)}
    dog = out["a100"]["object"]
    assert dog in classes + ["canine"] and dog not in ("animal", "mammal", "canine")
    assert out["a101"]["object"] not in classes + ["canine"]


def test_embedding_cosine_model_scores_similarity():
    """The no-training baseline scores B(e_A) by cos(e_A, e_B) and plugs into instance_scores."""
    import torch
    from scripts.evaluate import EmbeddingCosineModel, instance_scores

    e2i = {"/c/en/puppy": 0, "/c/en/dog": 1, "/c/en/table": 2, "/c/en/chair": 3}
    w = torch.tensor([[1.0, 0.1, 0.0], [0.9, 0.0, 0.1], [0.0, 1.0, 0.0], [0.1, 0.9, 0.2]])
    model = type("M", (), {})()
    model.entity_embeddings = torch.nn.Embedding.from_pretrained(w)
    cos = EmbeddingCosineModel(model, e2i)
    assert cos._safe_rel("on") is None
    axioms = [{"axiom_id": "t", "relation_type": "IsA", "subject": "puppy", "object": "dog", "arity": 1},
              {"axiom_id": "c", "relation_type": "IsA", "subject": "puppy", "object": "chair", "arity": 1},
              {"axiom_id": "u", "relation_type": "IsA", "subject": "puppy", "object": "unicorn", "arity": 1}]
    s = instance_scores(cos, axioms, e2i)
    assert s["t"] > s["c"]
    assert s["u"] == 0.0          # no KG entity: scored 0, item kept
