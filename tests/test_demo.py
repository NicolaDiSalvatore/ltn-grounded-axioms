import numpy as np
import torch

from scripts.demo import find_active_axioms, scores_for_matching_axioms, top_k_concept_neighbours


class TestFindActiveAxioms:
    def test_fired_from_real_scores(self):
        axioms = [
            {"axiom_id": "a1", "relation_type": "IsA", "subject": "dog",
             "object": "animal", "natural_language": "Every dog is an animal"},
            {"axiom_id": "a2", "relation_type": "IsA", "subject": "cat",
             "object": "animal", "natural_language": "Every cat is an animal"},
        ]
        scores = {"a1": 0.95, "a2": 0.7}
        active = find_active_axioms(["dog", "cat"], axioms, scores)
        by_id = {a["axiom_id"]: a for a in active}
        assert by_id["a1"]["fired"] is True
        assert by_id["a1"]["satisfaction"] == 0.95
        assert by_id["a2"]["fired"] is False
        assert by_id["a2"]["satisfaction"] == 0.7

    def test_missing_score_is_unscored_not_random(self):
        axioms = [
            {"axiom_id": "a1", "relation_type": "IsA", "subject": "dog",
             "object": "animal", "natural_language": "Every dog is an animal"},
        ]
        active = find_active_axioms(["dog"], axioms, {})
        assert active[0]["satisfaction"] is None
        assert active[0]["fired"] is False

    def test_other_scores_do_not_leak_in(self):
        axioms = [
            {"axiom_id": "a1", "relation_type": "IsA", "subject": "dog",
             "object": "animal", "natural_language": "Every dog is an animal"},
        ]
        active = find_active_axioms(["dog"], axioms, {"other": 0.9})
        assert active[0]["satisfaction"] is None

    def test_fired_boundary_is_0_8(self):
        axioms = [
            {"axiom_id": "a1", "relation_type": "IsA", "subject": "dog",
             "object": "animal", "natural_language": "Every dog is an animal"},
        ]
        active = find_active_axioms(["dog"], axioms, {"a1": 0.8})
        assert active[0]["fired"] is True
        active = find_active_axioms(["dog"], axioms, {"a1": 0.799})
        assert active[0]["fired"] is False

    def test_matches_concept_substring(self):
        axioms = [
            {"axiom_id": "a1", "relation_type": "IsA", "subject": "car",
             "object": "vehicle", "natural_language": "Every car is a vehicle"},
            {"axiom_id": "a2", "relation_type": "IsA", "subject": "dog",
             "object": "animal", "natural_language": "Every dog is an animal"},
        ]
        scores = {"a1": 0.9, "a2": 0.9}
        active = find_active_axioms(["car"], axioms, scores)
        assert [a["axiom_id"] for a in active] == ["a1"]


class _Model:
    def __init__(self, emb):
        self.entity_embeddings = _Embeddings(emb)

    def __call__(self):
        pass


class _Embeddings:
    def __init__(self, emb):
        self.weight = torch.nn.Parameter(torch.tensor(emb, dtype=torch.float32))


class TestTopKConceptNeighbours:
    def test_cosine_ranking_and_self_exclusion(self):
        emb = np.array(
            [
                [1.0, 0.0],  # cat
                [0.0, 1.0],  # dog
                [0.9, 0.1],  # canine
                [0.1, 0.9],  # feline
            ],
            dtype=np.float32,
        )
        model = _Model(emb)
        entity_to_id = {"cat": 0, "dog": 1, "canine": 2, "feline": 3}
        results = top_k_concept_neighbours(["dog"], model, entity_to_id, k=3)
        assert [r["neighbour"] for r in results] == ["feline", "canine", "cat"]
        assert results[0]["concept"] == "dog"
        assert results[0]["score"] > 0.95

    def test_no_model_returns_empty(self):
        assert top_k_concept_neighbours(["dog"], None, {}) == []

    def test_missing_embeddings_returns_empty(self):
        class NoEmb:
            entity_embeddings = None

        assert top_k_concept_neighbours(["dog"], NoEmb(), {"dog": 0}) == []

    def test_unknown_concept_skipped(self):
        emb = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        model = _Model(emb)
        entity_to_id = {"cat": 0, "dog": 1}
        results = top_k_concept_neighbours(["dog", "unicorn"], model, entity_to_id, k=1)
        assert len(results) == 1
        assert results[0]["concept"] == "dog"

    def test_concept_key_normalized(self):
        emb = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        model = _Model(emb)
        entity_to_id = {"cat": 0, "dog": 1}
        results = top_k_concept_neighbours(["Cat"], model, entity_to_id, k=1)
        assert len(results) == 1
        assert results[0]["concept"] == "Cat"
        assert results[0]["neighbour"] == "dog"

    def test_concept_resolves_uri_key(self):
        """PyKEEN map uses ConceptNet URIs (/c/en/dog); bare lookups must resolve."""
        emb = np.array(
            [[1.0, 0.0], [0.0, 1.0], [0.0, 0.9]],  # cat, dog, canine
            dtype=np.float32,
        )
        model = _Model(emb)
        entity_to_id = {"/c/en/cat": 0, "/c/en/dog": 1, "/c/en/canine": 2}
        results = top_k_concept_neighbours(["dog"], model, entity_to_id, k=1)
        assert len(results) == 1
        assert results[0]["concept"] == "dog"
        assert results[0]["neighbour"] == "canine"


class TestFindActiveAxiomsDistribution:
    def test_round_robin_across_concepts(self):
        axioms = [
            {"axiom_id": "a1", "subject": "dog", "object": "animal"},
            {"axiom_id": "a2", "subject": "cat", "object": "animal"},
            {"axiom_id": "a3", "subject": "building", "object": "castle"},
            {"axiom_id": "a4", "subject": "building", "object": "house"},
        ]
        scores = {"a1": 0.9, "a2": 0.8, "a3": 0.7, "a4": 0.6}
        active = find_active_axioms(["building", "cat"], axioms, scores)
        ids = [a["axiom_id"] for a in active]
        assert ids[0] == "a3"  # first building axiom
        assert ids[1] == "a2"  # then cat — not crowded out by building
        assert ids[2] == "a4"  # remaining building axioms fill in after
        assert {a["matched_concept"] for a in active} == {"building", "cat"}

    def test_exact_match_does_not_leak_substring(self):
        axioms = [
            {"axiom_id": "a1", "subject": "phone_building", "object": "x"},
        ]
        active = find_active_axioms(["phone"], axioms, {})
        # 'phone' does not match 'phone_building' exactly -> no leak
        assert active == []

    def test_no_substring_leak_between_concepts(self):
        axioms = [
            {"axiom_id": "a1", "subject": "car", "object": "vehicle",
             "natural_language": "Every car is a vehicle"},
            {"axiom_id": "a2", "subject": "carrier", "object": "plane",
             "natural_language": "Every carrier is a plane"},
        ]
        active = find_active_axioms(["car"], axioms, {"a1": 0.9, "a2": 0.9})
        assert [a["axiom_id"] for a in active] == ["a1"]


class TestScoresForMatchingAxioms:
    def _ax(self, aid, s, r, o):
        return {"axiom_id": aid, "subject": s, "relation_type": r, "object": o}

    def test_score_kept_only_when_content_matches(self):
        # Ids are positional: a curated file from an older run reuses thesis_00655
        # for a different axiom than the one the current evaluation scored.
        shown = [self._ax("thesis_00655", "building", "IsA", "condominium"),
                 self._ax("thesis_00001", "tree", "IsA", "organism")]
        reference = [self._ax("thesis_00655", "department", "Disjoint", "extroverted"),
                     self._ax("thesis_00001", "tree", "IsA", "organism")]
        scores = {"thesis_00655": 0.97, "thesis_00001": 0.91}
        assert scores_for_matching_axioms(shown, reference, scores) == {"thesis_00001": 0.91}

    def test_mismatched_axiom_is_shown_unscored(self):
        shown = [self._ax("thesis_00655", "building", "IsA", "condominium")]
        reference = [self._ax("thesis_00655", "department", "Disjoint", "extroverted")]
        scores = scores_for_matching_axioms(shown, reference, {"thesis_00655": 0.97})
        active = find_active_axioms(["building"], shown, scores)
        assert active[0]["satisfaction"] is None and not active[0]["fired"]
