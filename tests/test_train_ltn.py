from unittest.mock import patch, MagicMock, mock_open
import json
import numpy as np
import torch
import pytest
from pathlib import Path

from scripts.train_ltn import (
    PredicateNet,
    RelationNet,
    KGLTNModel,
    NeurosymbolicLTN,
    LTNFormula,
    PredicateNetwork,
    load_pipeline_axioms,
    combine_axioms,
    run_ltn_training,
)


# ---------------------------------------------------------------------------
# PredicateNet
# ---------------------------------------------------------------------------

class TestPredicateNet:
    def test_forward_shape(self):
        net = PredicateNet(dim=16, hidden=32)
        x = torch.randn(8, 16)
        out = net(x)
        assert out.shape == (8,)

    def test_forward_range(self):
        net = PredicateNet(dim=4, hidden=8)
        x = torch.randn(100, 4)
        out = net(x)
        assert out.min() >= 0.0
        assert out.max() <= 1.0

    def test_different_batch_sizes(self):
        net = PredicateNet(dim=8, hidden=16)
        for bs in [1, 2, 16, 64]:
            out = net(torch.randn(bs, 8))
            assert out.shape == (bs,)


# ---------------------------------------------------------------------------
# RelationNet
# ---------------------------------------------------------------------------

class TestRelationNet:
    def test_forward_shape(self):
        net = RelationNet(dim=16, hidden=32)
        x = torch.randn(8, 16)
        y = torch.randn(8, 16)
        out = net(x, y)
        assert out.shape == (8,)

    def test_forward_range(self):
        net = RelationNet(dim=4, hidden=8)
        x = torch.randn(50, 4)
        y = torch.randn(50, 4)
        out = net(x, y)
        assert out.min() >= 0.0
        assert out.max() <= 1.0

    def test_different_batch_sizes(self):
        net = RelationNet(dim=8, hidden=16)
        for bs in [1, 2, 32]:
            out = net(torch.randn(bs, 8), torch.randn(bs, 8))
            assert out.shape == (bs,)

    def test_feature_concatenation(self):
        net = RelationNet(dim=4, hidden=16)
        x = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        y = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
        out = net(x, y)
        assert out.shape == (1,)


# ---------------------------------------------------------------------------
# LTNFormula (logical operations)
# ---------------------------------------------------------------------------

class TestLTNFormula:
    def test_implies_true(self):
        a = torch.tensor(1.0)
        b = torch.tensor(1.0)
        assert LTNFormula.implies(a, b).item() == 1.0

    def test_implies_false_antecedent(self):
        a = torch.tensor(0.0)
        b = torch.tensor(1.0)
        assert LTNFormula.implies(a, b).item() == 1.0

    def test_implies_breaks(self):
        a = torch.tensor(1.0)
        b = torch.tensor(0.0)
        assert LTNFormula.implies(a, b).item() == 0.0

    def test_not(self):
        assert LTNFormula.not_(torch.tensor(1.0)).item() == 0.0
        assert LTNFormula.not_(torch.tensor(0.0)).item() == 1.0
        assert LTNFormula.not_(torch.tensor(0.3)).item() == pytest.approx(0.7)

    def test_and(self):
        assert LTNFormula.and_(torch.tensor(1.0), torch.tensor(1.0)).item() == 1.0
        assert LTNFormula.and_(torch.tensor(1.0), torch.tensor(0.0)).item() == 0.0
        assert LTNFormula.and_(torch.tensor(0.5), torch.tensor(0.5)).item() == 0.25

    def test_and_batched(self):
        a = torch.tensor([1.0, 0.5, 0.0])
        b = torch.tensor([1.0, 0.5, 1.0])
        result = LTNFormula.and_(a, b)
        assert result[0].item() == 1.0
        assert result[1].item() == 0.25
        assert result[2].item() == 0.0


# ---------------------------------------------------------------------------
# PredicateNetwork (test support class)
# ---------------------------------------------------------------------------

class TestPredicateNetwork:
    def test_inherits_predicatenet(self):
        pn = PredicateNetwork(input_dim=16, hidden=32)
        assert isinstance(pn, PredicateNet)
        x = torch.randn(4, 16)
        assert pn(x).shape == (4,)


# ---------------------------------------------------------------------------
# KGLTNModel
# ---------------------------------------------------------------------------

class TestKGLTNModel:
    @pytest.fixture
    def model(self):
        m = KGLTNModel(
            embedding_dim=8,
            predicate_names=["dog", "cat", "animal", "can_run", "generic_object"],
            relation_names=["on", "near"],
        )
        embs = np.random.randn(10, 8).astype(np.float32)
        entity_to_id = {f"e{i}": i for i in range(10)}
        m.load_embeddings(embs, entity_to_id)
        return m

    def test_init(self, model):
        assert "dog" in model.predicates
        assert "cat" in model.predicates
        assert "on" in model.relations
        assert "near" in model.relations
        assert model.embedding_dim == 8

    def test_init_sanitizes_names(self):
        m = KGLTNModel(
            embedding_dim=4,
            predicate_names=["/c/en/dog", "has-a", "big cat"],
        )
        assert "/c/en/dog" not in m.predicates
        assert "_c_en_dog" in m.predicates
        assert "has_a" in m.predicates
        assert "big_cat" in m.predicates

    def test_load_embeddings(self, model):
        assert model.entity_embeddings is not None
        assert model.entity_embeddings.num_embeddings == 10
        assert model.entity_embeddings.embedding_dim == 8

    def test_safe_pred_found(self, model):
        p = model._safe_pred("dog")
        assert p is not None

    def test_safe_pred_not_found_fallback(self, model):
        p = model._safe_pred("nonexistent")
        assert p == model.predicates["generic_object"]

    def test_safe_pred_none_when_no_fallback(self):
        m = KGLTNModel(embedding_dim=4, predicate_names=["dog"])
        embs = np.random.randn(5, 4).astype(np.float32)
        m.load_embeddings(embs, {f"e{i}": i for i in range(5)})
        assert m._safe_pred("nonexistent") is None

    def test_relations_module_dict(self, model):
        assert "on" in model.relations
        assert "near" in model.relations

    def test_safe_rel_found(self, model):
        rel = model._safe_rel("on")
        assert rel is not None

    def test_sanitize_name(self):
        assert KGLTNModel._sanitize_name("/c/en/dog") == "_c_en_dog"
        assert KGLTNModel._sanitize_name("has-a") == "has_a"
        assert KGLTNModel._sanitize_name("big cat") == "big_cat"
        assert KGLTNModel._sanitize_name("simple") == "simple"

    def test_sanitize_name_dots(self):
        assert KGLTNModel._sanitize_name("/c/en/u.s") == "_c_en_u_s"
        assert KGLTNModel._sanitize_name("president_of_u.s.a") == "president_of_u_s_a"

    def test_init_with_dotted_predicate_names(self):
        m = KGLTNModel(
            embedding_dim=4,
            predicate_names=["u.s", "president_of_u.s.a", "fool's_gold"],
        )
        assert "u_s" in m.predicates
        assert "president_of_u_s_a" in m.predicates
        assert "fools_gold" in m.predicates

    def test_sanitize_name_reserved(self):
        assert KGLTNModel._sanitize_name("train") == "p_train"
        assert KGLTNModel._sanitize_name("eval") == "p_eval"
        assert KGLTNModel._sanitize_name("forward") == "p_forward"
        assert KGLTNModel._sanitize_name("type") == "p_type"
        assert KGLTNModel._sanitize_name("to") == "p_to"

    def test_sanitize_name_training(self):
        assert KGLTNModel._sanitize_name("training") == "p_training"
        assert "training" in KGLTNModel.RESERVED_NAMES

    def test_init_with_training_predicate(self):
        m = KGLTNModel(
            embedding_dim=4,
            predicate_names=["training", "dog", "generic_object"],
        )
        assert "training" not in m.predicates
        assert "p_training" in m.predicates
        assert "dog" in m.predicates

    def test_safe_rel_not_found(self, model):
        assert model._safe_rel("nonexistent") is None

    def test_axiom_satisfaction_isa(self, model):
        ax = {
            "axiom_id": "test_001",
            "relation_type": "IsA",
            "subject": "dog",
            "object": "animal",
            "confidence": 0.9,
        }
        batch = model.entity_embeddings(torch.arange(5))
        sat = model.axiom_satisfaction(ax, batch)
        assert sat.item() >= 0.0
        assert sat.item() <= 1.0

    def test_axiom_satisfaction_synonym(self, model):
        ax = {
            "axiom_id": "test_002",
            "relation_type": "Synonym",
            "subject": "dog",
            "object": "cat",
            "confidence": 0.8,
        }
        batch = model.entity_embeddings(torch.arange(5))
        sat = model.axiom_satisfaction(ax, batch)
        assert 0.0 <= sat.item() <= 1.0

    def test_axiom_satisfaction_capable_of(self, model):
        ax = {
            "axiom_id": "test_003",
            "relation_type": "CapableOf",
            "subject": "dog",
            "object": "run",
            "confidence": 0.85,
        }
        batch = model.entity_embeddings(torch.arange(5))
        sat = model.axiom_satisfaction(ax, batch)
        assert 0.0 <= sat.item() <= 1.0

    def test_axiom_satisfaction_not_capable_of(self, model):
        ax = {
            "axiom_id": "test_004",
            "relation_type": "NotCapableOf",
            "subject": "dog",
            "object": "run",
            "confidence": 0.9,
        }
        batch = model.entity_embeddings(torch.arange(5))
        sat = model.axiom_satisfaction(ax, batch)
        assert 0.0 <= sat.item() <= 1.0

    def test_axiom_satisfaction_unknown_predicate_no_fallback(self):
        m = KGLTNModel(embedding_dim=4, predicate_names=["dog", "cat"])
        embs = np.random.randn(5, 4).astype(np.float32)
        m.load_embeddings(embs, {f"e{i}": i for i in range(5)})
        ax = {
            "axiom_id": "test_005",
            "relation_type": "IsA",
            "subject": "nonexistent_subj",
            "object": "nonexistent_obj",
            "confidence": 0.5,
        }
        batch = m.entity_embeddings(torch.arange(5))
        sat = m.axiom_satisfaction(ax, batch)
        assert sat.item() == 0.5

    def test_axiom_satisfaction_with_binary_relation_flag_falls_back_to_unary(self, model):
        ax = {
            "axiom_id": "test_006",
            "relation_type": "on",
            "subject": "dog",
            "object": "animal",
            "confidence": 0.9,
        }
        batch = model.entity_embeddings(torch.arange(5))
        sat = model.axiom_satisfaction(ax, batch, batch_y=None)
        assert 0.0 <= sat.item() <= 1.0

    def test_forward(self, model):
        axioms = [
            {
                "axiom_id": "a1",
                "relation_type": "IsA",
                "subject": "dog",
                "object": "animal",
                "confidence": 0.9,
            },
            {
                "axiom_id": "a2",
                "relation_type": "CapableOf",
                "subject": "dog",
                "object": "run",
                "confidence": 0.8,
            },
        ]
        batch = model.entity_embeddings(torch.arange(8))
        out = model(batch, axioms)
        assert "loss" in out
        assert "mean_satisfaction" in out
        assert "sats" in out
        assert out["loss"].item() >= 0.0
        assert 0.0 <= out["mean_satisfaction"].item() <= 1.0
        assert len(out["sats"]) == 2

    def test_forward_empty_axioms(self, model):
        batch = model.entity_embeddings(torch.arange(4))
        out = model(batch, [])
        assert out["mean_satisfaction"].item() == 0.0

    def test_forward_with_multiple_axiom_types(self, model):
        axioms = [
            {
                "axiom_id": "b1",
                "relation_type": "AtLocation",
                "subject": "dog",
                "object": "animal",
                "confidence": 0.9,
            },
        ]
        batch = model.entity_embeddings(torch.arange(8))
        out = model(batch, axioms)
        assert "loss" in out


# ---------------------------------------------------------------------------
# Axiom satisfaction uses real fuzzy logic (not confidence * constant)
# ---------------------------------------------------------------------------


class _ConstPred(torch.nn.Module):
    def __init__(self, val):
        super().__init__()
        self.val = float(val)

    def forward(self, x):
        return torch.full((x.shape[0],), self.val)


def _model_with_const_preds(pred_values):
    names = list(pred_values.keys())
    m = KGLTNModel(embedding_dim=4, predicate_names=names + ["generic_object"])
    for n, v in pred_values.items():
        m.predicates[n] = _ConstPred(v)
    return m


class TestAxiomSatisfactionLogic:
    batch = torch.zeros(4, 4)

    def test_isa_implication_discriminates_and_ignores_confidence(self):
        m = _model_with_const_preds({"dog": 0.9, "animal": 0.3})
        ax = {"relation_type": "IsA", "subject": "dog",
              "object": "animal", "confidence": 0.5}
        # Lukasiewicz implication 1 - A + B = 1 - 0.9 + 0.3 = 0.4 (confidence unused)
        assert m.axiom_satisfaction(ax, self.batch).item() == pytest.approx(0.4)

    def test_isa_vacuous_truth_when_antecedent_false(self):
        m = _model_with_const_preds({"dog": 0.0, "animal": 0.5})
        ax = {"relation_type": "IsA", "subject": "dog",
              "object": "animal", "confidence": 0.9}
        # A=0 -> implication trivially true
        assert m.axiom_satisfaction(ax, self.batch).item() == pytest.approx(1.0)

    def test_disjoint_reflects_violation_not_half(self):
        m = _model_with_const_preds({"cat": 1.0, "dog": 0.0})
        ax = {"relation_type": "Disjoint", "subject": "cat",
              "object": "dog", "confidence": 0.5}
        # ¬(A ∧ B) = min(1, 2 - 1 - 0) = 1.0 (old branch forced 0.5)
        assert m.axiom_satisfaction(ax, self.batch).item() == pytest.approx(1.0)

    def test_disjoint_violated_when_overlapping(self):
        m = _model_with_const_preds({"cat": 0.9, "dog": 0.8})
        ax = {"relation_type": "Disjoint", "subject": "cat",
              "object": "dog", "confidence": 0.5}
        assert m.axiom_satisfaction(ax, self.batch).item() == pytest.approx(2.0 - 0.9 - 0.8)

    def test_synonym_uses_truth_closeness(self):
        m = _model_with_const_preds({"phone": 0.9, "phone_up": 1.0})
        ax = {"relation_type": "Synonym", "subject": "phone",
              "object": "phone_up", "confidence": 0.85}
        # equivalence = min(1, 1 - |A - B|) = 0.9 ; confidence not multiplied
        assert m.axiom_satisfaction(ax, self.batch).item() == pytest.approx(0.9)

    def test_high_confidence_does_not_inflate_satisfaction(self):
        m = _model_with_const_preds({"dog": 0.9, "animal": 0.9})
        ax = {"relation_type": "IsA", "subject": "dog",
              "object": "animal", "confidence": 0.5}
        # old formula: conf * exp(log(0.9/0.9)) = 0.5 ; new formula: 1 - 0.9 + 0.9 = 1.0
        assert m.axiom_satisfaction(ax, self.batch).item() == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# NeurosymbolicLTN
# ---------------------------------------------------------------------------

class TestNeurosymbolicLTN:
    @pytest.fixture
    def model(self):
        m = NeurosymbolicLTN(
            embedding_dim=8,
            predicate_names=["dog", "cat", "animal"],
            relation_names=["on"],
        )
        embs = np.random.randn(10, 8).astype(np.float32)
        m.load_embeddings(embs, {f"e{i}": i for i in range(10)})
        return m

    def test_compute_axiom_satisfaction(self, model):
        ax = {
            "axiom_id": "test",
            "relation_type": "IsA",
            "subject": "dog",
            "object": "animal",
            "confidence": 0.9,
        }
        batch = model.entity_embeddings(torch.arange(5))
        sat = model.compute_axiom_satisfaction(ax, batch)
        assert 0.0 <= sat.item() <= 1.0

    def test_relation_names_default(self):
        m = NeurosymbolicLTN(embedding_dim=4, predicate_names=["dog"])
        assert m.relation_names == []


# ---------------------------------------------------------------------------
# load_pipeline_axioms
# ---------------------------------------------------------------------------

class TestLoadPipelineAxioms:
    @pytest.fixture
    def mock_joblib_dir(self, tmp_path):
        d = tmp_path / "data"
        d.mkdir()
        return d

    @pytest.fixture
    def mock_axiom_dir(self, tmp_path):
        d = tmp_path / "axioms"
        d.mkdir()
        return d

    @patch("scripts.train_ltn.console")
    def test_no_files_returns_false(self, mock_console, tmp_path):
        joblib_dir = tmp_path / "data"
        joblib_dir.mkdir()
        axiom_dir = tmp_path / "axioms"
        axiom_dir.mkdir()

        with (
            patch("scripts.train_ltn.JOBLIB_DIR", joblib_dir),
            patch("scripts.train_ltn.AXIOM_DIR", axiom_dir),
        ):
            result = load_pipeline_axioms()
            assert result is False

    @patch("scripts.train_ltn.console")
    def test_loads_list_format(self, mock_console, tmp_path):
        """Match pipeline: equivalence_fol_axioms_for_predicates = list of str with ∀ prefix."""
        joblib_dir = tmp_path / "data"
        joblib_dir.mkdir()
        axiom_dir = tmp_path / "axioms"
        axiom_dir.mkdir()

        import joblib

        fname = joblib_dir / "equivalence_fol_axioms_for_predicates.joblib"
        data = [
            "∀x ∀y (dog(x, y) ↔ canine(x, y))",
            "∀x ∀y (cat(x, y) ↔ feline(x, y))",
        ]
        with open(fname, "wb") as f:
            joblib.dump(data, f)

        with (
            patch("scripts.train_ltn.JOBLIB_DIR", joblib_dir),
            patch("scripts.train_ltn.AXIOM_DIR", axiom_dir),
        ):
            result = load_pipeline_axioms()
            assert result is True

        out_path = axiom_dir / "axioms_thesis_pipeline.json"
        assert out_path.exists()
        with open(out_path) as f:
            axioms = json.load(f)
        assert len(axioms) == 2
        assert axioms[0]["source"] == "thesis_pipeline"
        assert axioms[0]["validation_status"] == "valid"
        assert axioms[0]["relation_type"] == "Synonym"
        assert axioms[0]["subject"] == "dog"

    @patch("scripts.train_ltn.console")
    def test_loads_list_format_objects(self, mock_console, tmp_path):
        """Match pipeline: equivalence_fol_axioms_for_objects_and_attributes = list of str."""
        joblib_dir = tmp_path / "data"
        joblib_dir.mkdir()
        axiom_dir = tmp_path / "axioms"
        axiom_dir.mkdir()

        import joblib

        fname = joblib_dir / "equivalence_fol_axioms_for_objects_and_attributes.joblib"
        data = [
            "∀x (dog(x) ↔ canine(x))",
            "∀x (cat(x) ↔ feline(x))",
        ]
        with open(fname, "wb") as f:
            joblib.dump(data, f)

        with (
            patch("scripts.train_ltn.JOBLIB_DIR", joblib_dir),
            patch("scripts.train_ltn.AXIOM_DIR", axiom_dir),
        ):
            result = load_pipeline_axioms()
            assert result is True

        out_path = axiom_dir / "axioms_thesis_pipeline.json"
        with open(out_path) as f:
            axioms = json.load(f)
        assert len(axioms) == 2
        assert axioms[0]["relation_type"] == "Synonym"

    @patch("scripts.train_ltn.console")
    def test_loads_df_unique_axioms(self, mock_console, tmp_path):
        """Match pipeline: negative_axioms_with_general_objects_and_attributes = DataFrame with unique_axioms col."""
        joblib_dir = tmp_path / "data"
        joblib_dir.mkdir()
        axiom_dir = tmp_path / "axioms"
        axiom_dir.mkdir()

        import joblib
        import pandas as pd

        df = pd.DataFrame({
            "unique_axioms": [
                "∀x (¬dog(x) ∨ ¬cat(x))",
                "∀x (¬car(x) ∨ ¬boat(x))",
            ]
        })
        fname = joblib_dir / "negative_axioms_with_general_objects_and_attributes.joblib"
        with open(fname, "wb") as f:
            joblib.dump(df, f)

        with (
            patch("scripts.train_ltn.JOBLIB_DIR", joblib_dir),
            patch("scripts.train_ltn.AXIOM_DIR", axiom_dir),
        ):
            result = load_pipeline_axioms()
            assert result is True

        out_path = axiom_dir / "axioms_thesis_pipeline.json"
        with open(out_path) as f:
            axioms = json.load(f)
        assert len(axioms) == 2
        assert axioms[0]["relation_type"] == "Disjoint"

    @patch("scripts.train_ltn.console")
    def test_loads_df_negative_fol_axioms(self, mock_console, tmp_path):
        """Match pipeline: negative_axioms_with_predicates = DataFrame with negative_fol_axioms col."""
        joblib_dir = tmp_path / "data"
        joblib_dir.mkdir()
        axiom_dir = tmp_path / "axioms"
        axiom_dir.mkdir()

        import joblib
        import pandas as pd

        df = pd.DataFrame({
            "negative_fol_axioms": [
                "∀x,y (¬run(x,y) ∨ ¬walk(x,y))",
                "∀x,y (¬eat(x,y) ∨ ¬drink(x,y))",
            ]
        })
        fname = joblib_dir / "negative_axioms_with_predicates.joblib"
        with open(fname, "wb") as f:
            joblib.dump(df, f)

        with (
            patch("scripts.train_ltn.JOBLIB_DIR", joblib_dir),
            patch("scripts.train_ltn.AXIOM_DIR", axiom_dir),
        ):
            result = load_pipeline_axioms()
            assert result is True

        out_path = axiom_dir / "axioms_thesis_pipeline.json"
        with open(out_path) as f:
            axioms = json.load(f)
        assert len(axioms) == 2

    @patch("scripts.train_ltn.console")
    def test_loads_df_fol_axioms_list(self, mock_console, tmp_path):
        """Match pipeline: hypernyms_fol_axioms = DataFrame with FOL_axioms_list col (no quantifier)."""
        joblib_dir = tmp_path / "data"
        joblib_dir.mkdir()
        axiom_dir = tmp_path / "axioms"
        axiom_dir.mkdir()

        import joblib
        import pandas as pd

        df = pd.DataFrame({
            "concept": ["/c/en/dog", "/c/en/cat"],
            "FOL_axioms_list": [
                ["dog(z) → animal(z)", "dog(z) → mammal(z)"],
                ["cat(z) → feline(z)", "cat(z) → mammal(z)"],
            ],
        })
        fname = joblib_dir / "hypernyms_fol_axioms.joblib"
        with open(fname, "wb") as f:
            joblib.dump(df, f)

        with (
            patch("scripts.train_ltn.JOBLIB_DIR", joblib_dir),
            patch("scripts.train_ltn.AXIOM_DIR", axiom_dir),
        ):
            result = load_pipeline_axioms()
            assert result is True

        out_path = axiom_dir / "axioms_thesis_pipeline.json"
        with open(out_path) as f:
            axioms = json.load(f)
        assert len(axioms) == 4
        assert axioms[0]["relation_type"] == "IsA"

    @patch("scripts.train_ltn.console")
    def test_loads_df_axiom_column(self, mock_console, tmp_path):
        """Match pipeline: positive_domain_fol_axioms = DataFrame with axiom col."""
        joblib_dir = tmp_path / "data"
        joblib_dir.mkdir()
        axiom_dir = tmp_path / "axioms"
        axiom_dir.mkdir()

        import joblib
        import pandas as pd

        df = pd.DataFrame({
            "concept": ["/c/en/sit_on", "/c/en/eat"],
            "has_axiom": [True, True],
            "axiom": [
                "sits_on(x, y) → furniture(x) ∨ object(x)",
                "eats(x, y) → food(y) ∨ organism(y)",
            ],
        })
        fname = joblib_dir / "positive_domain_fol_axioms.joblib"
        with open(fname, "wb") as f:
            joblib.dump(df, f)

        with (
            patch("scripts.train_ltn.JOBLIB_DIR", joblib_dir),
            patch("scripts.train_ltn.AXIOM_DIR", axiom_dir),
        ):
            result = load_pipeline_axioms()
            assert result is True

        out_path = axiom_dir / "axioms_thesis_pipeline.json"
        with open(out_path) as f:
            axioms = json.load(f)
        assert len(axioms) == 2
        assert axioms[0]["relation_type"] in ("PositiveDomain", "PositiveRange")

    @patch("scripts.train_ltn.console")
    def test_skips_missing_files(self, mock_console, tmp_path):
        joblib_dir = tmp_path / "data"
        joblib_dir.mkdir()
        axiom_dir = tmp_path / "axioms"
        axiom_dir.mkdir()

        with (
            patch("scripts.train_ltn.JOBLIB_DIR", joblib_dir),
            patch("scripts.train_ltn.AXIOM_DIR", axiom_dir),
        ):
            result = load_pipeline_axioms()
            assert result is False

    @patch("scripts.train_ltn.console")
    def test_handles_parsing_errors_gracefully(self, mock_console, tmp_path):
        joblib_dir = tmp_path / "data"
        joblib_dir.mkdir()
        axiom_dir = tmp_path / "axioms"
        axiom_dir.mkdir()

        import joblib

        fname = joblib_dir / "equivalence_fol_axioms_for_predicates.joblib"
        data = ["some garbage text"]
        with open(fname, "wb") as f:
            joblib.dump(data, f)

        with (
            patch("scripts.train_ltn.JOBLIB_DIR", joblib_dir),
            patch("scripts.train_ltn.AXIOM_DIR", axiom_dir),
        ):
            result = load_pipeline_axioms()
            assert result is True

        out_path = axiom_dir / "axioms_thesis_pipeline.json"
        with open(out_path) as f:
            axioms = json.load(f)
        assert axioms[0]["relation_type"] == "Unknown"

    @patch("scripts.train_ltn.console")
    def test_multiple_files_aggregated(self, mock_console, tmp_path):
        """Multiple joblib files are loaded and aggregated into one output."""
        joblib_dir = tmp_path / "data"
        joblib_dir.mkdir()
        axiom_dir = tmp_path / "axioms"
        axiom_dir.mkdir()

        import joblib
        import pandas as pd

        eq_data = ["∀x (dog(x) ↔ canine(x))"]
        with open(joblib_dir / "equivalence_fol_axioms_for_objects_and_attributes.joblib", "wb") as f:
            joblib.dump(eq_data, f)

        neg_data = pd.DataFrame({"unique_axioms": ["∀x (¬dog(x) ∨ ¬cat(x))"]})
        with open(joblib_dir / "negative_axioms_with_general_objects_and_attributes.joblib", "wb") as f:
            joblib.dump(neg_data, f)

        hyp_data = pd.DataFrame({
            "concept": ["/c/en/dog"],
            "FOL_axioms_list": [["dog(z) → animal(z)"]],
        })
        with open(joblib_dir / "hypernyms_fol_axioms.joblib", "wb") as f:
            joblib.dump(hyp_data, f)

        with (
            patch("scripts.train_ltn.JOBLIB_DIR", joblib_dir),
            patch("scripts.train_ltn.AXIOM_DIR", axiom_dir),
        ):
            result = load_pipeline_axioms()
            assert result is True

        out_path = axiom_dir / "axioms_thesis_pipeline.json"
        with open(out_path) as f:
            axioms = json.load(f)
        assert len(axioms) == 3


# ---------------------------------------------------------------------------
# combine_axioms
# ---------------------------------------------------------------------------

class TestCombineAxioms:
    @patch("scripts.train_ltn.console")
    def test_combines_thesis_and_llm_axioms(self, mock_console, tmp_path):
        axiom_dir = tmp_path / "axioms"
        axiom_dir.mkdir()

        thesis = [
            {"axiom_id": "thesis_000", "ltn_formula": "dog(x) → animal(x)"},
            {"axiom_id": "thesis_001", "ltn_formula": "cat(x) → feline(x)"},
        ]
        with open(axiom_dir / "axioms_thesis_pipeline.json", "w") as f:
            json.dump(thesis, f)

        with patch("scripts.train_ltn.AXIOM_DIR", axiom_dir):
            result = combine_axioms()

        assert len(result) == 2
        combined_path = axiom_dir / "axioms_combined.json"
        assert combined_path.exists()
        with open(combined_path) as f:
            combined = json.load(f)
        assert len(combined) == 2

    @patch("scripts.train_ltn.console")
    def test_no_thesis_axioms(self, mock_console, tmp_path):
        axiom_dir = tmp_path / "axioms"
        axiom_dir.mkdir()

        with patch("scripts.train_ltn.AXIOM_DIR", axiom_dir):
            result = combine_axioms()

        assert result == []
        combined_path = axiom_dir / "axioms_combined.json"
        assert combined_path.exists()
        with open(combined_path) as f:
            assert json.load(f) == []


# ---------------------------------------------------------------------------
# run_ltn_training
# ---------------------------------------------------------------------------

class TestRunLtnTraining:
    @patch("scripts.train_ltn.console")
    def test_training_without_embeddings(self, mock_console, tmp_path):
        emb_dir = tmp_path / "embeddings"
        emb_dir.mkdir()
        axiom_dir = tmp_path / "axioms"
        axiom_dir.mkdir()
        checkpoint_dir = tmp_path / "checkpoints"
        checkpoint_dir.mkdir()
        log_dir = tmp_path / "logs"
        log_dir.mkdir()

        axioms = [
            {
                "axiom_id": "test_000",
                "relation_type": "IsA",
                "subject": "dog",
                "object": "animal",
                "confidence": 0.9,
                "ltn_formula": "",
            },
            {
                "axiom_id": "test_001",
                "relation_type": "CapableOf",
                "subject": "dog",
                "object": "run",
                "confidence": 0.85,
                "ltn_formula": "",
            },
        ]

        with (
            patch("scripts.train_ltn.EMB_DIR", emb_dir),
            patch("scripts.train_ltn.AXIOM_DIR", axiom_dir),
            patch("scripts.train_ltn.CHECKPOINT_DIR", checkpoint_dir),
            patch("scripts.train_ltn.LOG_DIR", log_dir),
            patch("scripts.train_ltn.EPOCHS", 2),
            patch("scripts.train_ltn.BATCH_SIZE", 8),
        ):
            result = run_ltn_training(axioms)
            assert result is True

        assert (log_dir / "training_history.json").exists()
        with open(log_dir / "training_history.json") as f:
            history = json.load(f)
        assert len(history["epoch"]) == 2
        assert len(history["loss"]) == 2
        assert len(history["satisfaction"]) == 2

    @patch("scripts.train_ltn.console")
    def test_training_saves_best_checkpoint(self, mock_console, tmp_path):
        emb_dir = tmp_path / "embeddings"
        emb_dir.mkdir()
        axiom_dir = tmp_path / "axioms"
        axiom_dir.mkdir()
        checkpoint_dir = tmp_path / "checkpoints"
        checkpoint_dir.mkdir()
        log_dir = tmp_path / "logs"
        log_dir.mkdir()

        axioms = [
            {
                "axiom_id": "test_000",
                "relation_type": "IsA",
                "subject": "dog",
                "object": "animal",
                "confidence": 0.9,
                "ltn_formula": "",
            },
        ]

        with (
            patch("scripts.train_ltn.EMB_DIR", emb_dir),
            patch("scripts.train_ltn.AXIOM_DIR", axiom_dir),
            patch("scripts.train_ltn.CHECKPOINT_DIR", checkpoint_dir),
            patch("scripts.train_ltn.LOG_DIR", log_dir),
            patch("scripts.train_ltn.EPOCHS", 2),
            patch("scripts.train_ltn.BATCH_SIZE", 8),
        ):
            run_ltn_training(axioms)

        ckpt_path = checkpoint_dir / "ltn_best.pt"
        assert ckpt_path.exists()
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert "epoch" in ckpt
        assert "loss" in ckpt
        assert "satisfaction" in ckpt
        assert "model_state_dict" in ckpt
        assert "pred_names" in ckpt
        assert "embedding_dim" in ckpt
