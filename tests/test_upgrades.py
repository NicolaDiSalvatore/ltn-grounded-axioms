"""Tests for the component upgrades: sentence-embedding concept vectors,
RotatE/ComplEx output handling, SigLIP 2 wrapper and the LTNtorch backend."""
import json
import sys

import numpy as np
import pytest
import torch

from src import config
from src import concept_embeddings as ce
from src import vision_language as vl


# ---------------------------------------------------------------------------
# Concept embeddings (Numberbatch replacement)
# ---------------------------------------------------------------------------

class TestConceptEmbeddingPath:
    def test_backends(self):
        assert config.concept_embeddings_path("numberbatch") == config.NUMBERBATCH_JOBLIB
        assert config.concept_embeddings_path("sentence") == config.SENTENCE_EMBEDDINGS_JOBLIB

    def test_unknown_backend(self):
        with pytest.raises(ValueError):
            config.concept_embeddings_path("glove")


class TestEncodingHelpers:
    def test_label_text(self):
        assert ce.label_text("/c/en/ice_cream/n") == "ice cream"
        assert ce.label_text("pair_of_glasses") == "pair of glasses"

    def test_pooling_choice_and_prefix(self):
        assert ce.default_pooling("BAAI/bge-small-en-v1.5") == "cls"
        assert ce.default_pooling("sentence-transformers/all-MiniLM-L6-v2") == "mean"
        assert ce.default_prefix("intfloat/e5-base-v2") == "query: "
        assert ce.default_prefix("BAAI/bge-small-en-v1.5") == ""

    def test_cls_and_masked_mean_pooling(self):
        h = torch.tensor([[[3.0, 4.0], [1.0, 0.0], [100.0, 100.0]]])
        mask = torch.tensor([[1, 1, 0]])
        cls = ce.pool(h, mask, "cls")
        assert torch.allclose(cls, torch.tensor([[0.6, 0.8]]))
        mean = ce.pool(h, mask, "mean")  # padding token (100,100) ignored
        assert torch.allclose(mean, torch.nn.functional.normalize(torch.tensor([[2.0, 2.0]]), dim=-1))

    def test_build_is_numberbatch_compatible(self):
        class FakeEncoder:
            def encode(self, texts):
                return np.stack([np.full(4, len(t), np.float32) for t in texts])

        out = ce.build_concept_embeddings(["dog", "ice_cream"], FakeEncoder(), chunk=1)
        assert set(out) == {"dog", "ice_cream"}
        assert out["dog"].dtype == np.float16 and out["dog"].shape == (4,)
        assert out["ice_cream"][0] == len("ice cream")


def _random_vocab(n=1500, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    words = []
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    while len(words) < n:
        w = "".join(rng.choice(list(alphabet), 6))
        if w not in words:
            words.append(w)
    return {w: rng.standard_normal(dim).astype(np.float32) for w in words}


class TestThresholdCalibration:
    def test_quantile_matching_on_monotone_transform(self):
        ref = np.linspace(-1, 1, 10001)
        new = 0.3 * ref + 0.6  # compressed, shifted scale (like sentence models)
        t_new, q = ce.quantile_matched_threshold(ref, new, 0.7)
        assert q == pytest.approx(0.85, abs=1e-3)
        assert t_new == pytest.approx(0.3 * 0.7 + 0.6, abs=1e-3)

    def test_identical_embeddings_keep_thresholds(self):
        ref = _random_vocab()
        cal = ce.calibrate_thresholds(ref, dict(ref), n_random=5000, n_anchor=500, k_nn=5)
        for name, v in cal["thresholds"].items():
            assert v["sentence"] == pytest.approx(v["numberbatch"], abs=0.02), name

    def test_too_few_shared_labels(self):
        with pytest.raises(ValueError):
            ce.calibrate_thresholds({"a": np.ones(3)}, {"a": np.ones(3)})


class TestFolThresholds:
    def test_numberbatch_backend_keeps_original(self, tmp_path):
        thr = ce.fol_thresholds("numberbatch", tmp_path / "none.json")
        assert thr == ce.FOL_THRESHOLDS_NUMBERBATCH

    def test_reads_calibration_and_env_override(self, tmp_path, monkeypatch):
        cal = {"thresholds": {k: {"numberbatch": v, "sentence": v + 0.1}
                              for k, v in ce.FOL_THRESHOLDS_NUMBERBATCH.items()}}
        path = tmp_path / "cal.json"
        path.write_text(json.dumps(cal))
        monkeypatch.setenv("FOL_THRESHOLD_NEGATIVE_PREDICATES", "0.42")
        thr = ce.fol_thresholds("sentence", path)
        assert thr["equivalence_predicates"] == pytest.approx(0.8)
        assert thr["negative_predicates"] == 0.42

    def test_missing_calibration_fails_loudly(self, tmp_path, monkeypatch):
        for k in ce.FOL_THRESHOLDS_NUMBERBATCH:
            monkeypatch.delenv(f"FOL_THRESHOLD_{k.upper()}", raising=False)
        with pytest.raises(FileNotFoundError):
            ce.fol_thresholds("sentence", tmp_path / "missing.json")


# ---------------------------------------------------------------------------
# KG embeddings: RotatE / ComplEx produce complex vectors
# ---------------------------------------------------------------------------

class TestComplexToReal:
    def test_complex_concatenates_real_and_imag(self):
        from scripts.embeddings import complex_to_real

        z = np.array([[1 + 2j, 3 - 1j]], dtype=np.complex64)
        out = complex_to_real(z)
        assert out.dtype == np.float32
        assert out.tolist() == [[1.0, 3.0, 2.0, -1.0]]

    def test_real_passthrough(self):
        from scripts.embeddings import complex_to_real

        x = np.ones((2, 3), dtype=np.float64)
        assert complex_to_real(x).shape == (2, 3)

    def test_model_registry(self):
        from scripts.embeddings import KGE_MODELS

        assert KGE_MODELS["rotate"] == "RotatE" and KGE_MODELS["complex"] == "ComplEx"
        assert config.KGE_MODEL.lower() in KGE_MODELS


# ---------------------------------------------------------------------------
# SigLIP 2 wrapper
# ---------------------------------------------------------------------------

class TestVisionLanguageHelpers:
    def test_kind(self):
        assert vl.model_kind("siglip2") == "siglip"
        assert vl.model_kind("siglip") == "siglip"
        assert vl.model_kind("clip") == "clip"

    def test_prompts(self):
        assert vl.prompt_for("siglip", "traffic_light") == "This is a photo of traffic light."
        assert vl.prompt_for("clip", "apple") == "a photo of an apple"

    def test_siglip_text_padding(self):
        kw = vl.text_padding_kwargs("siglip")
        assert kw["padding"] == "max_length" and kw["max_length"] == 64

    def test_siglip_scores_are_independent_sigmoids(self):
        logits = torch.tensor([2.0, 2.0, -3.0])
        s = vl.scores_from_logits("siglip", logits)
        assert torch.allclose(s, torch.sigmoid(logits))
        assert s.sum() > 1.0  # multi-label, not a distribution
        c = vl.scores_from_logits("clip", logits)
        assert c.sum().item() == pytest.approx(1.0)

    def test_falls_back_and_records_reason(self, monkeypatch):
        loaded = []

        def fake_load(self, name):
            if "siglip2" in name:
                raise OSError("no such model in cache")
            loaded.append(name)
            self.model_name, self.kind = name, "clip"

        monkeypatch.setattr(vl.VisionLanguageModel, "_load", fake_load)
        m = vl.VisionLanguageModel("google/siglip2-base-patch16-224", "openai/clip-vit-base-patch32")
        assert loaded == ["openai/clip-vit-base-patch32"]
        assert "no such model" in m.describe()["fallback_reason"]

    def test_no_fallback_raises(self, monkeypatch):
        def fail(self, name):
            raise OSError("offline")

        monkeypatch.setattr(vl.VisionLanguageModel, "_load", fail)
        with pytest.raises(OSError):
            vl.VisionLanguageModel("google/siglip2-base-patch16-224", None)


class TestDemoNeverInventsDetections:
    def test_unavailable_model_returns_empty(self, monkeypatch):
        import scripts.demo as demo

        monkeypatch.setattr(demo, "_VLM", None)
        monkeypatch.setattr(demo, "_VLM_ERROR", "OSError: offline")
        assert demo.detect_concepts(object()) == []


# ---------------------------------------------------------------------------
# LTN backend selection + LTNtorch formulas
# ---------------------------------------------------------------------------

class TestBackendResolution:
    def test_auto_without_ltntorch_is_native(self, monkeypatch):
        from scripts import train_ltn

        monkeypatch.setitem(sys.modules, "ltn", None)  # import ltn -> ImportError
        assert train_ltn.resolve_backend("auto") == "native"

    def test_explicit_ltntorch_without_library_raises(self, monkeypatch):
        from scripts import train_ltn

        monkeypatch.setitem(sys.modules, "ltn", None)
        with pytest.raises(ImportError):
            train_ltn.resolve_backend("ltntorch")

    def test_native_forced(self):
        from scripts import train_ltn

        assert train_ltn.resolve_backend("native") == "native"

    def test_invalid_backend_in_model(self):
        from scripts.train_ltn import KGLTNModel

        with pytest.raises(ValueError):
            KGLTNModel(4, ["a"], backend="pytorch-lightning")

    def test_old_checkpoint_loads_as_native(self):
        from scripts.train_ltn import KGLTNModel, build_model_from_checkpoint

        m = KGLTNModel(4, ["dog"], hidden=8)
        m.load_embeddings(np.zeros((3, 4), np.float32), {})
        ckpt = {"embedding_dim": 4, "pred_names": ["dog"], "relation_names": [],
                "hidden": 8, "model_state_dict": m.state_dict()}
        assert build_model_from_checkpoint(ckpt).backend == "native"


class _Const(torch.nn.Module):
    def __init__(self, v):
        super().__init__()
        self.v = float(v)

    def forward(self, *xs):
        return torch.full((xs[0].shape[0],), self.v)


class TestLTNtorchFormulas:
    """Run only where LTNtorch is installed (pip install LTNtorch)."""

    @pytest.fixture(autouse=True)
    def _need_ltn(self):
        pytest.importorskip("ltn")

    def _model(self, values, rel_values=None):
        from scripts.train_ltn import KGLTNModel

        m = KGLTNModel(4, list(values), list(rel_values or {}), backend="ltntorch")
        for n, v in values.items():
            m.predicates[n] = _Const(v)
        for n, v in (rel_values or {}).items():
            m.relations[n] = _Const(v)
        return m

    def test_isa_is_reichenbach_implication(self):
        m = self._model({"dog": 0.9, "animal": 0.3})
        ax = {"relation_type": "IsA", "subject": "dog", "object": "animal"}
        # Reichenbach: 1 - a + a*b ; constant values -> pMeanError = value
        assert m.axiom_satisfaction(ax, torch.zeros(5, 4)).item() == pytest.approx(1 - 0.9 + 0.27, abs=1e-3)

    def test_disjoint_is_not_and_prod(self):
        m = self._model({"cat": 0.9, "dog": 0.8})
        ax = {"relation_type": "Disjoint", "subject": "cat", "object": "dog"}
        assert m.axiom_satisfaction(ax, torch.zeros(5, 4)).item() == pytest.approx(1 - 0.72, abs=1e-3)

    def test_binary_domain_with_disjunction(self):
        m = self._model({"furniture": 0.2, "object": 0.5}, {"sit_on": 1.0})
        ax = {"relation_type": "PositiveDomain", "subject": "sit_on",
              "objects": ["furniture", "object"], "arity": 2}
        # R=1 -> truth = Or_probsum(0.2, 0.5) = 0.6
        assert m.axiom_satisfaction(ax, torch.zeros(5, 4)).item() == pytest.approx(0.6, abs=1e-3)

    def test_facts_and_forward(self):
        m = self._model({"dog": 0.9, "animal": 0.3})
        m.load_embeddings(np.zeros((3, 4), np.float32), {})
        facts = [("dog", 0, 1.0, 1.0), ("animal", 1, 0.0, 1.0), ("dog", 2, 0.0, 0.25)]
        out = m(torch.zeros(3, 4), [{"axiom_id": "a", "relation_type": "IsA",
                                      "subject": "dog", "object": "animal"}], facts)
        assert 0.0 <= out["loss"].item() <= 1.0
        assert 0.0 <= out["fact_satisfaction"].item() <= 1.0


class TestOutOfRangeThreshold:
    def test_threshold_beyond_population_uses_zscore(self):
        ref = np.random.default_rng(0).uniform(-0.5, 0.5, 5000)
        new = 0.5 * ref + 0.5
        t_new, q = ce.quantile_matched_threshold(ref, new, 0.9)
        assert q == 1.0
        assert t_new == pytest.approx(0.5 * 0.9 + 0.5, abs=0.01)  # exact for affine maps
        assert t_new > new.max()  # does not collapse to the max similarity


# ── Step 10: triple filter ─────────────────────────────────────────────────────
def test_en_uri_normalises_and_drops_other_languages():
    from scripts.embeddings import en_uri
    assert en_uri("/c/en/Dog/n") == "/c/en/dog"
    assert en_uri("/c/en/spatial_thing") == "/c/en/spatial_thing"
    assert en_uri("/c/af/liefde") is None


def test_filter_triples_keeps_only_english_triples_between_axiom_concepts():
    import pandas as pd
    from scripts.embeddings import filter_triples
    df = pd.DataFrame({
        "start":    ["/c/en/dog/n", "/c/en/dog", "/c/af/hond", "/c/en/dog",   "/c/en/cat"],
        "relation": ["/r/IsA",      "/r/IsA",    "/r/IsA",     "/r/RelatedTo", "/r/IsA"],
        "end":      ["/c/en/animal", "/c/en/animal/n", "/c/en/animal", "/c/en/leash", "/c/en/cat/n"],
    })
    triples = filter_triples(df, {"dog", "animal", "cat"})
    # duplicates after normalisation collapse, the Afrikaans node, the
    # non-axiom neighbour 'leash' and the self-loop cat -> cat are dropped
    assert triples == [("/c/en/dog", "/r/IsA", "/c/en/animal")]
