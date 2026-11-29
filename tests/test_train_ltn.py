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


# ---------------------------------------------------------------------------
# Parser, grounding, quantifier, split (added with the grounded-LTN rewrite)
# ---------------------------------------------------------------------------

from scripts.train_ltn import (  # noqa: E402
    parse_axiom,
    concept_name,
    forall,
    build_grounding_facts,
    predicate_vocab,
    build_model_from_checkpoint,
    _allocate,
)


class TestParseAxiom:
    def test_keeps_full_concept_name_not_pos_tag(self):
        p = parse_axiom("/c/en/1,2_dibromoethane/n(z) → /c/en/spatial_thing/n(z)")
        assert p == {"relation_type": "IsA", "subject": "1,2_dibromoethane",
                     "objects": ["spatial_thing"], "arity": 1}

    def test_binary_disjoint_without_space(self):
        p = parse_axiom("∀x,y (¬/c/en/list(x,y) ∨ ¬/c/en/spill(x,y))")
        assert p["relation_type"] == "Disjoint"
        assert (p["subject"], p["objects"], p["arity"]) == ("list", ["spill"], 2)

    def test_unary_disjoint(self):
        p = parse_axiom("∀x (¬/c/en/cat(x) ∨ ¬/c/en/dog(x))")
        assert (p["relation_type"], p["arity"]) == ("Disjoint", 1)

    def test_binary_synonym(self):
        p = parse_axiom("∀x ∀y (dog(x, y) ↔ canine(x, y))")
        assert (p["relation_type"], p["arity"]) == ("Synonym", 2)

    def test_domain_keeps_all_disjuncts(self):
        p = parse_axiom("/c/en/along(x, y) → /c/en/walkway(x) ∨ /c/en/concrete_path(x)")
        assert p["relation_type"] == "PositiveDomain"
        assert p["objects"] == ["walkway", "concrete_path"]

    def test_range(self):
        p = parse_axiom("/c/en/wear(x, y) → /c/en/garment(y) ∨ /c/en/clothes(y)")
        assert p["relation_type"] == "PositiveRange"

    def test_negative_domain_with_spaced_negation(self):
        p = parse_axiom("/c/en/walk(x, y) → ¬ /c/en/plant(x) ∧ ¬ /c/en/rock(x)")
        assert p["relation_type"] == "NegativeDomain"
        assert p["objects"] == ["plant", "rock"]

    def test_mixed_variables_rejected(self):
        assert parse_axiom("a(x, y) → b(x) ∨ c(y)") is None

    def test_garbage_rejected(self):
        assert parse_axiom("some garbage text") is None
        assert parse_axiom("") is None

    def test_concept_name(self):
        assert concept_name("/c/en/video/n/opencyc/video_conceptual_work") == "video"
        assert concept_name("dog") == "dog"


class TestForall:
    def test_constant_equals_value(self):
        assert forall(torch.full((10,), 0.7)).item() == pytest.approx(0.7)

    def test_single_violation_is_penalised_more_than_mean(self):
        v = torch.ones(100)
        v[0] = 0.0
        assert forall(v).item() < v.mean().item()


class TestAllocate:
    def test_even_split_with_spill_over(self):
        alloc = _allocate({"a": 2, "b": 100, "c": 100}, 60)
        assert alloc["a"] == 2
        assert sum(alloc.values()) == 60
        assert abs(alloc["b"] - alloc["c"]) <= 1


class TestGroundingFacts:
    def test_facts_from_train_axioms(self):
        e2i = {"/c/en/dog": 0, "/c/en/animal": 1, "/c/en/car": 2}
        axioms = [
            {"relation_type": "IsA", "subject": "dog", "object": "animal", "arity": 1},
            {"relation_type": "Disjoint", "subject": "dog", "object": "car", "arity": 1},
        ]
        unary, _ = predicate_vocab(axioms)
        facts = build_grounding_facts(axioms, unary, e2i, neg_per_pred=0)
        f = {(p, e): t for p, e, t, _ in facts}
        assert f[("dog", 0)] == 1.0          # self-grounding
        assert f[("animal", 0)] == 1.0       # IsA: animal(e_dog)
        assert f[("dog", 2)] == 0.0          # Disjoint: dog(e_car) = 0
        assert f[("car", 0)] == 0.0

    def test_positive_wins_over_random_negative(self):
        e2i = {"/c/en/dog": 0}
        facts = build_grounding_facts([], ["dog"], e2i, neg_per_pred=5)
        assert [(p, e, t) for p, e, t, _ in facts] == [("dog", 0, 1.0)]


class TestSplitAndFiltering:
    @patch("scripts.train_ltn.console")
    def test_unparsed_and_tautologies_excluded(self, mock_console, tmp_path):
        axiom_dir = tmp_path / "axioms"
        axiom_dir.mkdir()
        thesis = [
            {"axiom_id": "t0", "validation_status": "valid", "relation_type": "IsA"},
            {"axiom_id": "t1", "validation_status": "unparsed", "relation_type": "Unknown"},
            {"axiom_id": "t2", "validation_status": "tautology", "relation_type": "IsA"},
        ]
        (axiom_dir / "axioms_thesis_pipeline.json").write_text(json.dumps(thesis))
        with patch("scripts.train_ltn.AXIOM_DIR", axiom_dir):
            result = combine_axioms()
        assert [a["axiom_id"] for a in result] == ["t0"]
        assert result[0]["split"] in ("train", "test")


class TestGroundedTrainingLearnsSomething:
    """End-to-end: a grounded LTN must separate held-out true IsA axioms from
    corrupted ones better than an untrained model (the old pipeline could not)."""

    @patch("scripts.train_ltn.console")
    def test_trained_beats_untrained(self, mock_console, tmp_path):
        from scripts.evaluate import score_axioms, instance_scores, corrupt_axioms, discrimination, _untrained_like

        rng = np.random.default_rng(0)
        dim = 8
        # two well-separated clusters: animals and vehicles
        animals = [f"animal{i}" for i in range(40)]
        vehicles = [f"vehicle{i}" for i in range(40)]
        names = animals + vehicles + ["animal", "vehicle"]
        centers = {"a": rng.normal(3, 0.3, dim), "v": rng.normal(-3, 0.3, dim)}
        embs = np.stack([
            centers["a" if n.startswith("animal") else "v"] + rng.normal(0, 0.3, dim) for n in names
        ]).astype(np.float32)
        emb_dir = tmp_path / "embeddings"
        emb_dir.mkdir()
        np.save(emb_dir / "pykeen_entity_embeddings.npy", embs)
        e2i = {f"/c/en/{n}": i for i, n in enumerate(names)}
        (emb_dir / "pykeen_entity_map.json").write_text(json.dumps(e2i))

        axioms = []
        for i, n in enumerate(animals + vehicles):
            obj = "animal" if n.startswith("animal") else "vehicle"
            axioms.append({"axiom_id": f"x{i}", "relation_type": "IsA", "subject": n,
                           "object": obj, "objects": [obj], "arity": 1, "confidence": 0.85,
                           "split": "test" if i % 4 == 0 else "train"})
        axioms.append({"axiom_id": "dj", "relation_type": "Disjoint", "subject": "animal",
                       "object": "vehicle", "objects": ["vehicle"], "arity": 1,
                       "confidence": 0.85, "split": "train"})

        ckpt_dir = tmp_path / "ckpt"
        ckpt_dir.mkdir()
        log_dir = tmp_path / "logs"
        log_dir.mkdir()
        with (
            patch("scripts.train_ltn.EMB_DIR", emb_dir),
            patch("scripts.train_ltn.CHECKPOINT_DIR", ckpt_dir),
            patch("scripts.train_ltn.LOG_DIR", log_dir),
            patch("scripts.train_ltn.EPOCHS", 60),
            patch("scripts.train_ltn.HIDDEN", 16),
            patch("scripts.train_ltn.LR", 1e-2),
        ):
            run_ltn_training(axioms)

        ckpt = torch.load(ckpt_dir / "ltn_best.pt", map_location="cpu", weights_only=False)
        model = build_model_from_checkpoint(ckpt)
        assert not model.entity_embeddings.weight.requires_grad  # frozen
        untrained = _untrained_like(model)
        test = [a for a in axioms if a["split"] == "test"]
        corrupted = [c for c in corrupt_axioms(axioms, seed=0)
                     if c["corrupted_from"] in {a["axiom_id"] for a in test}]
        d_tr = discrimination(instance_scores(model, test, e2i),
                              instance_scores(model, corrupted, e2i), test, corrupted)
        d_un = discrimination(instance_scores(untrained, test, e2i),
                              instance_scores(untrained, corrupted, e2i), test, corrupted)
        # Random corruptions may pick another same-cluster predicate (e.g.
        # "animal7"), which a generalising model scores high, so demand a clear
        # margin over the untrained model rather than perfect separation.
        assert d_tr["auc"] is not None and d_tr["auc"] >= 0.75
        assert d_tr["auc"] >= d_un["auc"] + 0.15, (d_tr["auc"], d_un["auc"])


class TestFactsOnlyBaseline:
    """LTN_AXIOM_WEIGHT=0: axioms are scored for logging but never optimised."""

    def _model(self):
        import scripts.train_ltn as t

        torch.manual_seed(0)
        model = t.KGLTNModel(4, ["cat", "animal"], hidden=8, backend="native")
        model.load_embeddings(np.random.default_rng(0).normal(size=(6, 4)).astype(np.float32),
                              {"/c/en/cat": 0, "/c/en/animal": 1})
        axioms = [{"axiom_id": "a", "relation_type": "IsA", "subject": "cat", "object": "animal",
                   "objects": ["animal"], "arity": 1, "confidence": 0.85}]
        facts = [("animal", 0, 1.0, 1.0), ("cat", 0, 1.0, 1.0), ("cat", 3, 0.0, 0.25)]
        batch = model.entity_embeddings(torch.arange(6))
        return model, batch, axioms, facts

    def test_loss_is_facts_only(self):
        model, batch, axioms, facts = self._model()
        model.eval()
        with patch("scripts.train_ltn.AXIOM_WEIGHT", 0.0):
            out = model(batch, axioms, facts)
        assert not out["mean_satisfaction"].requires_grad
        assert 0.0 <= float(out["mean_satisfaction"]) <= 1.0  # still measured
        assert out["loss"].item() == pytest.approx(1.0 - out["fact_satisfaction"].item())

    def test_axioms_give_no_gradient(self):
        model, batch, axioms, _ = self._model()
        with patch("scripts.train_ltn.AXIOM_WEIGHT", 0.0):
            out = model(batch, axioms)  # no facts: nothing to optimise
        assert not out["loss"].requires_grad
        out = model(batch, axioms)      # default weight: axioms are trained
        assert out["loss"].requires_grad

    def test_ablation_variant_env(self):
        from scripts.run_ablation import variant_env

        assert variant_env("pos_neg") == {"LTN_RELATIONAL_FACTS": "pos_neg",
                                          "LTN_AXIOM_WEIGHT": "1"}
        assert variant_env("pos_neg_noax") == {"LTN_RELATIONAL_FACTS": "pos_neg",
                                               "LTN_AXIOM_WEIGHT": "0"}

    def test_ablation_concepts_only_and_tag_name_the_runs(self, tmp_path):
        import sys
        from scripts import run_ablation

        calls = []
        def fake_run(cmd, cwd=None, env=None):
            calls.append((env["LTN_RUN_NAME"], env["LTN_CONCEPT_SPLIT"]))
            return type("R", (), {"returncode": 0})()
        argv = ["run_ablation.py", "--variants", "pos_neg,pos_neg_noax", "--seeds", "42",
                "--concepts-only", "--tag", "isa"]
        with (patch.object(sys, "argv", argv), patch("scripts.run_ablation.subprocess.run", fake_run),
              patch("scripts.run_ablation.summarize", return_value=None),
              patch("scripts.run_ablation.config.EVAL_DIR", tmp_path),
              patch("builtins.print")):
            run_ablation.main()
        names = list(dict.fromkeys(calls))
        assert names == [("pos_neg_isa_concepts", "on"), ("pos_neg_noax_isa_concepts", "on")]


class TestGroundFilter:
    """F4a: axioms whose subject has no KG entity are left out."""

    e2i = {"/c/en/dog": 0, "/c/en/animal": 1, "/c/en/cat": 2, "/c/en/person": 3}

    def ax(self, rel, subject, objects, arity=1):
        return {"axiom_id": f"{rel}_{subject}", "relation_type": rel, "subject": subject,
                "object": objects[0], "objects": objects, "arity": arity, "split": "test"}

    def test_isa_needs_subject_only(self):
        from scripts.train_ltn import ground_filter

        kept, dropped = ground_filter([self.ax("IsA", "dog", ["animal"]),
                                       self.ax("IsA", "dog", ["canine"]),
                                       self.ax("IsA", "puppy", ["dog"])], self.e2i)
        assert [a["objects"] for a in kept] == [["animal"], ["canine"]]
        assert dropped == {"IsA": 1}

    def test_synonym_and_disjoint_need_both_sides(self):
        from scripts.train_ltn import ground_filter

        kept, dropped = ground_filter([self.ax("Disjoint", "dog", ["cat"]),
                                       self.ax("Disjoint", "dog", ["teapot"]),
                                       self.ax("Synonym", "dog", ["doggy"])], self.e2i)
        assert [a["objects"] for a in kept] == [["cat"]]
        assert dropped == {"Disjoint": 1, "Synonym": 1}

    def test_domain_consequent_pruned(self):
        from scripts.train_ltn import ground_filter

        original = self.ax("PositiveDomain", "ride", ["person", "living_entities"], arity=2)
        kept, dropped = ground_filter([original,
                                       self.ax("PositiveRange", "ride", ["unknown"], arity=2),
                                       self.ax("Disjoint", "above", ["below"], arity=2)],
                                      self.e2i)
        assert kept[0]["objects"] == ["person"] and kept[0]["split"] == "test"
        assert original["objects"] == ["person", "living_entities"]  # input not modified
        assert kept[1]["relation_type"] == "Disjoint"  # binary disjointness kept
        assert dropped == {"PositiveRange": 1}


class TestClassNegatives:
    """F4b: full-weight negatives for class predicates from the hierarchy."""

    parents = {
        "dog": ["canine", "carnivore", "animal", "organism"],
        "wolf": ["canine", "carnivore", "animal", "organism"],
        "cat": ["feline", "carnivore", "animal", "organism"],
        "canine": ["carnivore", "animal"],
        "feline": ["carnivore", "animal"],
        "man": ["person", "organism"],
        "woman": ["person", "organism"],
        "person": ["organism", "living_thing"],
        "chair": ["seat", "furniture"],
        "table": ["furniture"],
        "teapot": ["pot", "vessel"],
    }
    terms = ["dog", "wolf", "cat", "canine", "feline", "man", "woman", "person",
             "chair", "table", "teapot", "carnivore", "animal", "organism", "furniture"]
    e2i = {f"/c/en/{t}": i for i, t in enumerate(terms)}

    def ax(self, rel, s, o, split="train", arity=1):
        return {"axiom_id": f"{rel}_{s}_{o}", "relation_type": rel, "subject": s,
                "object": o, "objects": [o], "arity": arity, "split": split}

    def negs(self, axioms, **kw):
        import random
        from scripts.train_ltn import class_negative_facts

        i2t = {v: k.split("/")[-1] for k, v in self.e2i.items()}
        preds = sorted({a["object"] for a in axioms} | {a["subject"] for a in axioms})
        kw.setdefault("per_class", 20)
        out = class_negative_facts(axioms, preds, self.e2i, self.parents, random.Random(0), **kw)
        assert all(f[2] == 0.0 and f[3] == 1.0 for f in out)
        return {(c, i2t[e]) for c, e, _, _ in out}

    def test_ancestor_closure(self):
        from scripts.train_ltn import ancestor_closure

        anc = ancestor_closure({"a": ["b"], "b": ["c"], "c": ["a"]})  # cycle-safe
        assert anc["a"] >= {"b", "c"}

    def test_class_predicates(self):
        from scripts.train_ltn import class_predicates

        axs = [self.ax("IsA", "dog", "animal"), self.ax("Synonym", "dog", "doggy"),
               self.ax("PositiveDomain", "ride", "person", arity=2)]
        assert class_predicates(axs, ["animal", "person", "dog", "doggy"]) == {"animal", "person"}

    def test_no_descendant_or_ancestor_is_a_negative(self):
        n = self.negs([self.ax("IsA", "chair", "furniture"), self.ax("IsA", "dog", "canine"),
                       self.ax("IsA", "man", "person")])
        canine_neg = {t for c, t in n if c == "canine"}
        person_neg = {t for c, t in n if c == "person"}
        assert canine_neg and person_neg
        assert not canine_neg & {"dog", "wolf", "canine", "carnivore", "animal", "organism"}
        assert not person_neg & {"man", "woman", "person", "organism"}
        assert "cat" in canine_neg  # same kind (under carnivore), not a canine

    def test_heldout_axiom_entities_are_never_negatives(self):
        n = self.negs([self.ax("IsA", "chair", "furniture"),
                       self.ax("IsA", "cat", "feline", split="test"),
                       self.ax("IsA", "teapot", "vessel", split="val")])
        used = {t for _, t in n}
        assert not used & {"cat", "feline", "teapot", "vessel"}

    def test_disjoint_train_axiom_negates_descendants(self):
        n = self.negs([self.ax("Disjoint", "person", "canine")], per_class=5,
                      senses={"dog": "dog.n.01", "wolf": "wolf.n.01"})
        assert ("person", "dog") in n and ("person", "wolf") in n
        assert ("canine", "man") in n or ("canine", "woman") in n

    def test_wordnet_related_uses_visual_genome_sense(self):
        from scripts.train_ltn import wordnet_related

        assert wordnet_related("person", "prime_minister")  # beyond step-6 depth
        assert wordnet_related("person", "dog")             # 'dog' = a man, rare sense
        assert not wordnet_related("person", "dog", {"dog": "dog.n.01"})

    def test_switch_off_gives_no_class_negatives(self):
        assert self.negs([self.ax("IsA", "dog", "canine")], per_class=0) == set()


class TestSharedPredicates:
    """F3: one network for all unary predicates, one for all binary ones."""

    names = ["dog", "animal", "cat", "ungrounded_thing"]
    rels = ["ride", "on"]
    e2i = {"/c/en/dog": 0, "/c/en/animal": 1, "/c/en/cat": 2, "/c/en/ride": 3, "/c/en/on": 4,
           "/c/en/man": 5}

    def model(self, backend="native"):
        from scripts.train_ltn import KGLTNModel

        torch.manual_seed(0)
        m = KGLTNModel(16, self.names, self.rels, backend=backend, shared=True,
                       pred_emb_dim=8, shared_hidden=32)
        m.load_embeddings(torch.randn(6, 16).numpy(), self.e2i)
        return m

    def test_views_and_shapes(self):
        m = self.model()
        x = m.entity_embeddings(torch.arange(6))
        assert m.predicates["dog"](x).shape == (6,)
        assert m.relations["ride"](x, x.roll(1, 0)).shape == (6,)
        assert m.shared_unary.kg_ids.tolist() == [0, 1, 2, -1]
        assert m.shared_binary.kg_ids.tolist() == [3, 4]

    def test_parameters_stored_once(self):
        m = self.model()
        keys = list(m.state_dict())
        assert not any(k.startswith("predicates.") or k.startswith("relations.") for k in keys)
        assert sum(k.startswith("shared_unary.net") for k in keys) == 6  # 3 linear layers

    def test_checkpoint_round_trip_and_untrained(self):
        from scripts.train_ltn import build_model_from_checkpoint
        from scripts.evaluate import _untrained_like

        m = self.model().eval()
        ckpt = {"model_state_dict": m.state_dict(), "pred_names": self.names,
                "relation_names": self.rels, "embedding_dim": 16, "ltn_backend": "native",
                "shared_predicates": True, "pred_emb_dim": 8, "shared_hidden": 32}
        m2 = build_model_from_checkpoint(ckpt)
        x = m.entity_embeddings(torch.arange(6))
        assert torch.allclose(m.predicates["cat"](x), m2.predicates["cat"](x))
        u = _untrained_like(m2)
        assert u.shared_unary.kg_ids.tolist() == [0, 1, 2, -1]
        assert not torch.allclose(u.predicates["cat"](x), m2.predicates["cat"](x))

    def test_learning_one_predicate_moves_another(self):
        """The point of F3: training `dog` changes `cat` (shared weights)."""
        m = self.model().train()
        x = m.entity_embeddings(torch.arange(6))
        before = m.predicates["cat"](x).detach().clone()
        opt = torch.optim.Adam(m.parameters(), lr=1e-2)
        for _ in range(20):
            opt.zero_grad()
            loss = ((m.predicates["dog"](x) - 1.0) ** 2).mean()
            loss.backward()
            opt.step()
        m.eval()
        assert not torch.allclose(before, m.predicates["cat"](x).detach())

    def test_axiom_satisfaction_both_backends(self):
        pytest.importorskip("ltn")
        ax = {"axiom_id": "a", "relation_type": "IsA", "subject": "dog", "object": "animal",
              "objects": ["animal"], "arity": 1}
        bx = {"axiom_id": "b", "relation_type": "PositiveDomain", "subject": "ride",
              "object": "animal", "objects": ["animal"], "arity": 2}
        for backend in ("native", "ltntorch"):
            m = self.model(backend)
            x = m.entity_embeddings(torch.arange(6))
            for a in (ax, bx):
                v = float(m.axiom_satisfaction(a, x))
                assert 0.0 <= v <= 1.0


class TestEntityFeatures:
    """F5: text vectors as entity features."""

    def _setup(self):
        e2i = {"/c/en/dog": 0, "/c/en/cat": 1, "/c/en/ice_cream": 2}
        rng = np.random.default_rng(0)
        kge = rng.normal(0, 0.4, (3, 6)).astype(np.float32)
        vectors = {"dog": rng.normal(size=4), "cat": rng.normal(size=4), "ice_cream": rng.normal(size=4)}
        return e2i, kge, vectors

    def test_text_rows_follow_entity_ids(self):
        from scripts.train_ltn import text_entity_features

        e2i, kge, vectors = self._setup()
        del vectors["cat"]
        m, missing = text_entity_features(e2i, 3, vectors=vectors)
        assert m.shape == (3, 4) and missing == 1
        np.testing.assert_allclose(m[2], vectors["ice_cream"], rtol=1e-6)
        assert not m[1].any()

    def test_modes(self):
        from scripts.train_ltn import entity_features, text_entity_features

        e2i, kge, vectors = self._setup()
        text, _ = text_entity_features(e2i, 3, vectors=vectors)
        assert entity_features(kge, e2i, "kge") is not None
        np.testing.assert_array_equal(entity_features(kge, e2i, "kge"), kge)
        t = entity_features(kge, e2i, "text", text=text)
        assert t.shape == (3, 4)
        assert abs(t.std() - kge.std()) < 1e-4          # rescaled to the KGE scale
        np.testing.assert_allclose(t.mean(axis=0), 0, atol=1e-5)
        b = entity_features(kge, e2i, "both", text=text)
        assert b.shape == (3, 10)
        np.testing.assert_array_equal(b[:, :6], kge)
        with pytest.raises(ValueError):
            entity_features(kge, e2i, "bogus", text=text)


class TestBestEpochs:
    def test_per_part_maxima(self):
        from scripts.train_ltn import best_epochs_by_part

        h = {"epoch": [1, 2, 3, 4],
             "validation": [None, {"score": 0.6, "axiom_instance_auc": 0.7, "relational_auc": 0.5},
                            None, {"score": 0.65, "axiom_instance_auc": 0.6, "relational_auc": 0.7}]}
        b = best_epochs_by_part(h)
        assert b["score"] == (4, 0.65)
        assert b["axiom_instance_auc"] == (2, 0.7)
        assert b["relational_auc"] == (4, 0.7)


class TestPartCheckpoints:
    """F6: checkpoint at the best epoch of one validation part."""

    def test_paths(self):
        from scripts.train_ltn import part_checkpoint_path

        assert part_checkpoint_path("instance", "").name == "ltn_best_instance.pt"
        assert part_checkpoint_path("instance", "pos_neg_s43").name == "ltn_best_pos_neg_s43_instance.pt"

    @patch("scripts.train_ltn.console")
    def test_train_id_and_stale_removal_and_loading(self, mock_console, tmp_path):
        from scripts import evaluate as ev

        dirs = {n: tmp_path / n for n in ("embeddings", "axioms", "checkpoints", "logs")}
        for d in dirs.values():
            d.mkdir()
        stale = dirs["checkpoints"] / "ltn_best_instance.pt"
        stale.write_bytes(b"old run")
        axioms = [{"axiom_id": "a0", "relation_type": "IsA", "subject": "dog", "object": "animal",
                   "confidence": 0.9, "ltn_formula": ""}]
        with (
            patch("scripts.train_ltn.EMB_DIR", dirs["embeddings"]),
            patch("scripts.train_ltn.AXIOM_DIR", dirs["axioms"]),
            patch("scripts.train_ltn.CHECKPOINT_DIR", dirs["checkpoints"]),
            patch("scripts.train_ltn.LOG_DIR", dirs["logs"]),
            patch("scripts.train_ltn.EPOCHS", 1),
            patch("scripts.train_ltn.BATCH_SIZE", 8),
        ):
            run_ltn_training(axioms)
        assert not stale.exists()          # no validation data -> no part checkpoint, stale one gone
        main = torch.load(dirs["checkpoints"] / "ltn_best.pt", map_location="cpu", weights_only=False)
        assert main["train_id"] and main["selected_by"] == "validation score"

        with patch("scripts.evaluate.CHECKPOINT_DIR", dirs["checkpoints"]):
            assert ev.load_part_checkpoint(main, "instance", "") == (None, None)
            torch.save({**main, "selected_by": "axiom_instance_auc"}, stale)
            model, ckpt = ev.load_part_checkpoint(main, "instance", "")
            assert model is not None and ckpt["selected_by"] == "axiom_instance_auc"
            torch.save({**main, "train_id": "another run"}, stale)
            assert ev.load_part_checkpoint(main, "instance", "") == (None, None)


class TestAxiomBudget:
    """F6: extra train-only axioms and a fixed number of steps per epoch."""

    def test_axiom_batches_cover_every_axiom_once_per_pass(self):
        import random
        from scripts.train_ltn import axiom_batches

        gen = axiom_batches(10, 4, random.Random(0))
        seen = [i for _ in range(5) for i in next(gen)]      # 20 = two passes
        assert all(len(b) == 4 for b in [next(gen) for _ in range(3)])
        assert sorted(seen[:10]) == list(range(10)) and sorted(seen[10:]) == list(range(10))
        assert next(axiom_batches(3, 256, random.Random(0))) != []

    def test_extra_axioms_skip_test_pairs_controls_heldout_and_duplicates(self):
        from scripts.train_ltn import extra_train_axioms

        base = [
            {"axiom_id": "b0", "ltn_formula": "/c/en/dog(x) → /c/en/animal(x)", "relation_type": "IsA",
             "subject": "dog", "object": "animal", "objects": ["animal"], "arity": 1, "split": "test"},
            {"axiom_id": "b1", "ltn_formula": "/c/en/cat(x) → /c/en/pet(x)", "relation_type": "IsA",
             "subject": "cat", "object": "pet", "objects": ["pet"], "arity": 1, "split": "train"},
        ]
        corrupt = [{"axiom_id": "corrupt_b0", "corrupted_from": "b0", "subject": "dog", "objects": ["vehicle"]}]
        texts = [
            "/c/en/cat(x) → /c/en/pet(x)",                    # already in base
            "∀x (¬/c/en/animal(x) ∨ ¬/c/en/dog(x))",          # pair of a test axiom
            "/c/en/dog(x) → /c/en/vehicle(x)",                # pair of a test control
            "/c/en/owl(x) → /c/en/bird(x)",                   # held-out concept
            "/c/en/rose(x) → /c/en/flower(x)",
            "/c/en/oak(x) → /c/en/tree(x)",
            "/c/en/oak(x) → /c/en/oak(x)",                    # tautology
            "/c/en/fir(x) → /c/en/tree(x)",                   # not grounded
        ]
        e2i = {f"/c/en/{c}": i for i, c in enumerate(["dog", "animal", "cat", "pet", "owl", "bird",
                                                       "rose", "flower", "oak", "tree", "vehicle"])}
        with patch("scripts.evaluate.corrupt_axioms", return_value=corrupt):
            out, stats = extra_train_axioms(base, n=-1, per_file={"f": texts}, entity_to_id=e2i,
                                            heldout_concepts=["owl"])
            assert sorted(a["subject"] for a in out) == ["oak", "rose"]
            assert all(a["split"] == "train" and a["extra"] for a in out)
            assert stats["validation/test or control pair"] == 2 and stats["held-out concept"] == 1
            assert stats["ungrounded"] == 1 and stats["unparsed or tautology"] == 1
            one, _ = extra_train_axioms(base, n=1, per_file={"f": texts}, entity_to_id=e2i,
                                        heldout_concepts=["owl"])
            assert len(one) == 1
            assert extra_train_axioms(base, n=0, per_file={"f": texts}) == ([], {})

    def test_extra_axiom_type_filter_keeps_the_same_axioms_of_that_type(self):
        from scripts.train_ltn import extra_train_axioms

        base = [{"axiom_id": "b0", "ltn_formula": "/c/en/cat(x) → /c/en/pet(x)", "relation_type": "IsA",
                 "subject": "cat", "object": "pet", "objects": ["pet"], "arity": 1, "split": "train"}]
        texts = ["/c/en/rose(x) → /c/en/flower(x)",
                 "∀x (¬/c/en/rose(x) ∨ ¬/c/en/tree(x))",
                 "/c/en/oak(x) → /c/en/tree(x)",
                 "∀x (¬/c/en/oak(x) ∨ ¬/c/en/flower(x))"]
        with patch("scripts.evaluate.corrupt_axioms", return_value=[]):
            every, _ = extra_train_axioms(base, n=-1, per_file={"f": texts}, heldout_concepts=[], types=())
            isa, stats = extra_train_axioms(base, n=-1, per_file={"f": texts}, heldout_concepts=[],
                                            types=("isa",))
            dis, _ = extra_train_axioms(base, n=-1, per_file={"f": texts}, heldout_concepts=[],
                                        types=("Disjoint",))
        assert {a["relation_type"] for a in every} == {"IsA", "Disjoint"}
        assert [a["ltn_formula"] for a in isa] == [a["ltn_formula"] for a in every if a["relation_type"] == "IsA"]
        assert [a["ltn_formula"] for a in dis] == [a["ltn_formula"] for a in every
                                                  if a["relation_type"] == "Disjoint"]
        assert stats["other relation type"] == 2 and len(isa) == 2

    @patch("scripts.train_ltn.console")
    def test_training_with_extras_keeps_steps_and_records_them(self, mock_console, tmp_path):
        dirs = {n: tmp_path / n for n in ("embeddings", "axioms", "checkpoints", "logs")}
        for d in dirs.values():
            d.mkdir()
        axioms = [{"axiom_id": "a0", "relation_type": "IsA", "subject": "dog", "object": "animal",
                   "confidence": 0.9, "ltn_formula": ""}]
        extras = [{"axiom_id": f"extra_{i}", "relation_type": "IsA", "subject": f"c{i}",
                   "object": "animal", "objects": ["animal"], "arity": 1, "ltn_formula": ""}
                  for i in range(5)]
        with (
            patch("scripts.train_ltn.EMB_DIR", dirs["embeddings"]),
            patch("scripts.train_ltn.AXIOM_DIR", dirs["axioms"]),
            patch("scripts.train_ltn.CHECKPOINT_DIR", dirs["checkpoints"]),
            patch("scripts.train_ltn.LOG_DIR", dirs["logs"]),
            patch("scripts.train_ltn.EPOCHS", 1),
            patch("scripts.train_ltn.BATCH_SIZE", 8),
            patch("scripts.train_ltn.AXIOM_BATCH", 2),
            patch("scripts.train_ltn.EXTRA_AXIOM_BATCH", 2),
        ):
            assert run_ltn_training(axioms, extras) is True
        ckpt = torch.load(dirs["checkpoints"] / "ltn_best.pt", map_location="cpu", weights_only=False)
        assert ckpt["n_extra_train_axioms"] == 5
        assert ckpt["steps_per_epoch"] == 1            # ceil(1 base train axiom / 2): extras add none
        assert ckpt["extra_axiom_batch"] == 2
        assert ckpt["n_train_axioms"] == 6
