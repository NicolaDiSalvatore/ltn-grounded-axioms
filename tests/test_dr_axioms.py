import json

import pytest

from scripts import train_ltn as tl


def ax(i, rtype, subj, objs, split, arity=2):
    return {"axiom_id": f"t{i}", "relation_type": rtype, "subject": subj, "object": objs[0],
            "objects": objs, "arity": arity, "split": split, "ltn_formula": f"f{i}"}


BASE = [
    ax(0, "PositiveDomain", "ride", ["person"], "train"),
    ax(1, "PositiveRange", "ride", ["animal"], "train"),
    ax(2, "PositiveDomain", "wear", ["person"], "test"),      # held-out relation side
    ax(3, "IsA", "dog", ["animal"], "test", arity=1),
    ax(4, "IsA", "cat", ["animal"], "train", arity=1),
]


def row(rel, side, term, keep=True):
    return {"rel": rel, "side": side, "name": term or "?", "term": term, "keep_all": keep}


ROWS = [
    row("ride", "subject", "person"),
    row("ride", "subject", "child"),
    row("ride", "subject", "vehicle", keep=False),
    row("ride", "object", "horse"),
    row("ride", "object", None),                      # unmapped
    row("wear", "subject", "person"),                 # side held out in the thesis split
    row("ride", "object", "horse"),                   # duplicate
]


def test_llm_kept_groups_checked_classes_per_relation_side():
    out, stats = tl.llm_dr_axioms(ROWS, BASE, "llm_kept")
    by = {(a["subject"], a["relation_type"]): a for a in out}
    assert set(by) == {("ride", "PositiveDomain"), ("ride", "PositiveRange")}
    assert by[("ride", "PositiveDomain")]["objects"] == ["person", "child"]
    assert by[("ride", "PositiveRange")]["objects"] == ["horse"]
    assert all(a["split"] == "train" and a["llm"] for a in out)
    assert stats["unmapped"] == 1 and stats["rejected by the checks"] == 1
    assert stats["relation side held out"] == 1 and stats["duplicate"] == 1
    # the formula parses back to the same axiom
    p = tl.parse_axiom(by[("ride", "PositiveDomain")]["ltn_formula"])
    assert p["relation_type"] == "PositiveDomain" and p["objects"] == ["person", "child"]


def test_llm_all_keeps_rejected_proposals_and_blocks_test_pairs():
    out, _ = tl.llm_dr_axioms(ROWS, BASE, "llm_all")
    dom = next(a for a in out if a["relation_type"] == "PositiveDomain")
    assert "vehicle" in dom["objects"]
    # a pair stated by a test axiom (dog, animal) is never trained on
    out, stats = tl.llm_dr_axioms([row("dog", "object", "animal")], BASE, "llm_all")
    assert out == [] and stats["validation/test or control pair"] == 1
    with pytest.raises(ValueError):
        tl.llm_dr_axioms(ROWS, BASE, "thesis")


def test_apply_dr_axioms_replaces_only_thesis_train_domain_range(tmp_path, monkeypatch):
    monkeypatch.setattr(tl, "AXIOM_DIR", tmp_path)
    assert tl.apply_dr_axioms(BASE, mode="thesis") is BASE
    out = tl.apply_dr_axioms(BASE, mode="llm_kept", rows=ROWS)
    split = {a["axiom_id"]: a["split"] for a in out}
    assert split["t0"] == split["t1"] == "unused"           # thesis train domain/range
    assert split["t2"] == "test" and split["t4"] == "train"  # held-out and other types unchanged
    assert sum(a.get("llm", False) for a in out) == 2
    assert BASE[0]["split"] == "train"
    saved = json.loads((tmp_path / "axioms_dr_llm_kept.json").read_text(encoding="utf-8"))
    assert saved["n_thesis_train_replaced"] == 2 and len(saved["axioms"]) == 2
    both = tl.apply_dr_axioms(BASE, mode="both", rows=ROWS)
    assert {a["axiom_id"]: a["split"] for a in both}["t0"] == "train"
    assert sum(a.get("llm", False) for a in both) == 2
    with pytest.raises(ValueError):
        tl.apply_dr_axioms(BASE, mode="llm")
