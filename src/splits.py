"""
Train / validation / test splits shared by steps 10, 11 and 12.

Why a shared module: the knowledge-graph embeddings (step 10) are trained
BEFORE the LTN (step 11). If a ConceptNet edge such as (car, Synonym,
automobile) is used to train the embeddings while the axiom car ↔ automobile
is a test axiom, the frozen embeddings already encode the answer. Step 10
therefore computes the same split as step 11 and leaves out every edge
between the two concepts of a validation/test axiom (`excluded_pairs`).

Splits
  * Stratified by relation type: each type is split on its own with the same
    proportions, so small types are not all-or-nothing. Types with fewer than
    `min_per_type` axioms go entirely to train and are reported as too few to
    evaluate.
  * Held-out concepts: a seeded fraction of the unary concepts is flagged.
    Axioms mentioning one carry `heldout_concept: true`. In the concept-split
    experiment (LTN_CONCEPT_SPLIT=on) they are removed from training and form
    the separate split "concept_test": nothing about those concepts is
    trained except their KG vector. Their pairs are always excluded from the
    KG embeddings, so the main and concept-split runs share embeddings.

The split seed (LTN_SPLIT_SEED) is separate from the training seed (LTN_SEED):
repeating training with several seeds keeps the split, and therefore the
step-10 exclusions, valid.
"""

import hashlib
import random
from collections import defaultdict


def axiom_concepts(ax):
    """Concept names an axiom mentions (subject and objects)."""
    subj = (ax.get("subject") or "").lower().replace(" ", "_")
    objs = [(o or "").lower().replace(" ", "_") for o in (ax.get("objects") or [ax.get("object", "")])]
    return [c for c in [subj, *objs] if c]


def choose_heldout_concepts(axioms, fraction, seed):
    """A seeded `fraction` of the subjects of unary axioms."""
    if fraction <= 0:
        return set()
    pool = sorted({(a.get("subject") or "").lower().replace(" ", "_")
                   for a in axioms if a.get("arity", 1) == 1} - {""})
    rng = random.Random(seed)
    k = int(round(len(pool) * fraction))
    return set(rng.sample(pool, k)) if k else set()


def stratified_split(axioms, test_fraction, val_fraction, seed, min_per_type=10,
                     heldout_concepts=(), concept_split=False):
    """
    Assign `split` in place: "train" / "val" / "test" per relation type, and
    "concept_test" for axioms that mention a held-out concept when
    `concept_split` is on. Returns {relation_type: "too_few"} for types that
    were too small to split (all train).
    """
    # The stratified split always runs on ALL axioms and the concept split is
    # applied on top, so both experiments exclude the same pairs from the KG
    # embeddings (excluded_pairs) and can share them.
    heldout = set(heldout_concepts)
    by_type = defaultdict(list)
    for ax in axioms:
        ax["heldout_concept"] = bool(heldout & set(axiom_concepts(ax)))
        by_type[ax.get("relation_type", "Unknown")].append(ax)

    rng = random.Random(seed)
    notes = {}
    for rel in sorted(by_type):
        group = sorted(by_type[rel], key=lambda a: a["axiom_id"])
        rng.shuffle(group)
        if len(group) < min_per_type:
            for ax in group:
                ax["split"] = "train"
            notes[rel] = "too_few"
            continue
        n_test = int(round(len(group) * test_fraction))
        n_val = int(round((len(group) - n_test) * val_fraction))
        for i, ax in enumerate(group):
            ax["split"] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    if concept_split:
        for ax in axioms:
            if ax["heldout_concept"]:
                ax["split"] = "concept_test"
    return notes


def excluded_pairs(axioms):
    """
    Unordered concept pairs the KG embeddings must not see: subject-object
    pairs of every validation / test / concept-test axiom and of every axiom
    that mentions a held-out concept.
    """
    out = set()
    for ax in axioms:
        if ax.get("split") in ("val", "test", "concept_test") or ax.get("heldout_concept"):
            cs = axiom_concepts(ax)
            for o in cs[1:]:
                if o != cs[0]:
                    out.add(frozenset((cs[0], o)))
    return out


def pairs_hash(pairs):
    h = hashlib.sha1()
    for p in sorted("|".join(sorted(p)) for p in pairs):
        h.update(p.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def pair_grouped_split(triples, val_fraction, test_fraction, seed):
    """
    Split (p, s, o) triples so that all triples of one (s, o) pair land in the
    same split: a test pair was never seen together in training under any
    predicate. Returns {"train": [...], "val": [...], "test": [...]}.
    """
    groups = defaultdict(list)
    for t in triples:
        groups[(t[1], t[2])].append(t)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    total = len(triples)
    out = {"test": [], "val": [], "train": []}
    for k in keys:
        if len(out["test"]) < total * test_fraction:
            out["test"].extend(groups[k])
        elif len(out["val"]) < total * val_fraction:
            out["val"].extend(groups[k])
        else:
            out["train"].extend(groups[k])
    return out
