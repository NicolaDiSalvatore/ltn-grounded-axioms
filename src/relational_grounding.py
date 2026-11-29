"""
Relational grounding facts from Visual Genome (steps 11-12).

Domain/range axioms such as  carry(x, y) -> container(y) ∨ item(y)  use a
two-place predicate. Without facts about `carry`, the LTN satisfies every
such axiom by making carry(x, y) = 0 everywhere (0 -> z = 1), so their
satisfaction proved nothing. This module turns Visual Genome observations
("man carries bag") into facts for those predicates:

  positive   carry(e_man, e_bag) = 1          observed triples
  negative   carry(e_car, e_bag) = 0          subject corrupted
             carry(e_man, e_sky) = 0          object corrupted

Rules:
  * a triple is kept only if its predicate is a two-place predicate of the
    axioms, both concepts have a KG embedding, and it was observed at least
    `min_count` times;
  * unique triples are split train / validation / test with a fixed seed, so
    the test triples (and their domain/range checks) are never trained on;
  * a corrupted triple is never one observed anywhere in Visual Genome. Since
    a missing annotation does not prove a relationship false, negatives get a
    lower weight (NEG_WEIGHT) than observed positives.

The splits are written to data/axioms/relational_facts.json so evaluation
uses exactly the triples training held out.
"""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

NEG_WEIGHT = 0.5


def _term(uri):
    """`/c/en/carry/v` -> `carry` (matches train_ltn.concept_name + _norm)."""
    if not isinstance(uri, str):
        return None
    parts = [p for p in uri.split("/") if p]
    if len(parts) >= 3 and parts[0] == "c":
        return parts[2].lower()
    return uri.strip().lower().replace(" ", "_") or None


def _synset_key(synsets):
    if isinstance(synsets, (list, tuple)) and len(synsets):
        return tuple(sorted(synsets))
    return None


def synset_concept_map(*frames):
    """{sorted synset tuple: concept term} from step-2 alignment tables."""
    out = {}
    for df in frames:
        for syn, concept in zip(df["synsets"], df["concept"]):
            key, term = _synset_key(list(syn) if syn is not None else None), _term(concept)
            if key and term:
                out.setdefault(key, term)
    return out


def count_vg_triples(relationships, synset_to_concept):
    """
    Counter {(predicate, subject, object): n} over Visual Genome relationships,
    with every element mapped to its ConceptNet concept term.
    `relationships` needs columns concept (predicate concept), subject_synsets,
    object_synsets.
    """
    counts = Counter()
    for pred, ssyn, osyn in zip(relationships["concept"], relationships["subject_synsets"],
                                relationships["object_synsets"]):
        p = _term(pred)
        s = synset_to_concept.get(_synset_key(ssyn))
        o = synset_to_concept.get(_synset_key(osyn))
        if p and s and o:
            counts[(p, s, o)] += 1
    return counts


def build_relational_facts(counts, relation_names, entity_names, min_count=2,
                           val_fraction=0.1, test_fraction=0.1, seed=42,
                           parents=None, heldout_concepts=()):
    """
    Split observed triples and corrupt them.

    Split: by (subject, object) PAIR (src.splits.pair_grouped_split), so a test
    pair never occurs in training under any predicate.

    Negatives, for every positive and each side (subject, object):
      * "hard":   the argument is replaced by a concept of the SAME KIND that
                  is NEVER seen in that role of that predicate anywhere in
                  Visual Genome: a sibling in the step-6 hierarchy (shares one
                  of its nearest parents), e.g. man rides horse -> man rides cat
                  (an animal, but nothing ever rides a cat). Concepts observed
                  in that role (elephant, camel) are excluded: "man rides
                  elephant" may well be true and merely unannotated. Without
                  siblings, any concept never seen in that role is used and
                  marked "hard_fallback".
      * "random": any Visual Genome concept (man rides brie), as before.
      A negative is never a triple observed anywhere in Visual Genome.

    Facts mentioning a held-out concept carry heldout_concept=True (used by
    the concept-split experiment).

    :param counts: {(p, s, o): n} from count_vg_triples.
    :param relation_names: two-place predicate names used by the axioms.
    :param entity_names: concept terms that have a KG embedding.
    :param parents: {concept term: [nearest parent terms]} for hard negatives.
    :return: {"meta": {...}, "train"/"val"/"test": {"positive": [...], "negative": [...]}}
    """
    from src.splits import pair_grouped_split

    rels, ents = set(relation_names), set(entity_names)
    heldout = set(heldout_concepts)
    observed = set(counts)
    kept = sorted(t for t, n in counts.items()
                  if n >= min_count and t[0] in rels and t[1] in ents and t[2] in ents
                  and t[1] != t[2])
    parts = pair_grouped_split(kept, val_fraction, test_fraction, seed)
    rng = random.Random(seed)

    # Corrupt only with concepts that occur in Visual Genome triples, so
    # negatives are plausible scene objects rather than arbitrary KG nodes.
    pool = sorted({x for (_, s, o) in observed for x in (s, o)} & ents)
    pool_set = set(pool)
    in_role = {"subject": defaultdict(set), "object": defaultdict(set)}
    for (p, s, o) in observed:
        in_role["subject"][p].add(s)
        in_role["object"][p].add(o)
    parents = parents or {}
    children = defaultdict(set)
    for c, ps in parents.items():
        for par in ps[:3]:
            children[par].add(c)
    sib_cache = {}

    def siblings(c):
        if c not in sib_cache:
            out = set()
            for par in parents.get(c, [])[:3]:
                out |= children[par]
            sib_cache[c] = sorted((out & pool_set) - {c})
        return sib_cache[c]

    def draw(candidates, ok, tries=60):
        if not candidates:
            return None
        for _ in range(tries):
            c = candidates[rng.randrange(len(candidates))]
            if ok(c):
                return c
        return None

    stats = {"hard": 0, "hard_fallback": 0, "random": 0}
    out = {"meta": {
        "min_count": min_count, "seed": seed, "neg_weight": NEG_WEIGHT,
        "split": "grouped by (subject, object) pair",
        "n_observed_triples": len(observed), "n_kept_triples": len(kept),
        "relations_with_facts": len({t[0] for t in kept}),
        "relations_in_axioms": len(rels),
        "note": "negatives are corrupted triples never observed in Visual Genome; "
                "unobserved does not mean false, hence the lower weight",
    }}
    for split, triples in parts.items():
        pos, neg = [], []
        for p, s, o in triples:
            flag = bool(heldout & {s, o})
            pos.append({"rel": p, "s": s, "o": o, "count": counts[(p, s, o)],
                        "heldout_concept": flag})
            for side in ("subject", "object"):
                orig = s if side == "subject" else o
                role = in_role[side][p]

                def make(c, side=side):
                    return (p, c, o) if side == "subject" else (p, s, c)

                def unseen_in_role(c):
                    return c not in (s, o) and c not in role and make(c) not in observed

                def not_observed(c):
                    return c not in (s, o) and make(c) not in observed

                choices = []
                c = draw(siblings(orig), unseen_in_role)
                if c is not None:
                    choices.append(("hard", c))
                else:
                    c = draw(pool, unseen_in_role)
                    if c is not None:
                        choices.append(("hard_fallback", c))
                c = draw(pool, not_observed)
                if c is not None:
                    choices.append(("random", c))
                for kind, c in choices:
                    t = make(c)
                    neg.append({"rel": p, "s": t[1], "o": t[2], "corruption": side,
                                "kind": "hard" if kind != "random" else "random",
                                "hard_source": kind if kind != "random" else None,
                                "from": [s, o], "heldout_concept": flag or c in heldout})
                    stats[kind] += 1
        out[split] = {"positive": pos, "negative": neg}
    out["meta"].update({"n_hard_negatives_sibling": stats["hard"],
                        "n_hard_negatives_fallback": stats["hard_fallback"],
                        "n_random_negatives": stats["random"]})
    return out


def negative_kind_of(f):
    """'sibling', 'role' (hard fallback) or 'random'."""
    if f.get("kind") == "hard":
        return "sibling" if f.get("hard_source") == "hard" else "role"
    return "random"


def to_fact_tuples(split_facts, entity_id, include_negative=True, neg_weight=NEG_WEIGHT,
                   negative_kind=None, heldout=None):
    """
    [(rel, subject_id, object_id, target, weight)] for KGLTNModel; facts whose
    entities have no KG id are skipped.

    :param negative_kind: keep only one kind of negative: "sibling" (hard,
                          same-kind sibling), "role" (hard fallback: any concept
                          never seen in that role), "hard" (both) or "random".
    :param heldout: True = only facts that mention a held-out concept,
                    False = only facts that do not, None = all.
    """
    out = []
    groups = [("positive", 1.0, 1.0)]
    if include_negative:
        groups.append(("negative", 0.0, neg_weight))
    for key, target, weight in groups:
        for f in split_facts.get(key, []):
            if key == "negative" and negative_kind and negative_kind_of(f) != negative_kind                     and not (negative_kind == "hard" and f.get("kind") == "hard"):
                continue
            if heldout is not None and bool(f.get("heldout_concept")) != heldout:
                continue
            si, oi = entity_id(f["s"]), entity_id(f["o"])
            if si is not None and oi is not None:
                out.append((f["rel"], si, oi, target, weight))
    return out


def save(facts, path):
    Path(path).write_text(json.dumps(facts, indent=1, ensure_ascii=False), encoding="utf-8")


def load(path):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
