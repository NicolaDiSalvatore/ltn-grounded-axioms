"""
Axiom quality filters (F2, steps 7 and 8).

The original step-8 axioms were often false or trivially true:

  * Synonym: ConceptNet synonym chains of depth 2 plus an embedding
    threshold gave related words, not equivalents (`dark <-> night`,
    `television <-> television_program`, `male <-> human`).
  * Binary Disjoint: every pair of dissimilar predicates
    (`denounce` / `schedule`), true of almost any pair and so uninformative.
  * Domain/range: every hypernym above a frequency percentile, so broad or
    wrong classes (`digest(x, y) -> architectural_support(x)`).
  * IsA: most axioms came from 47k general ConceptNet hypernyms unrelated to
    Visual Genome (`calan_sr -> prescription_drug`).

With STRICT_AXIOMS=on (default) steps 7 and 8 use the stricter rules below;
STRICT_AXIOMS=off restores the original generation.
"""

import os
import re
from collections import Counter

from src.kg_filters import concept_term

STRICT_AXIOMS = os.getenv("STRICT_AXIOMS", "on").strip().lower() not in ("off", "0", "false", "no")

# Domain/range selection (see `specific_classes`).
DR_MIN_SUPPORT = int(os.getenv("DR_MIN_SUPPORT", "20"))
DR_MAX_GENERALITY = float(os.getenv("DR_MAX_GENERALITY", "0.3"))
DR_MIN_GAIN = float(os.getenv("DR_MIN_GAIN", "0.05"))
DR_TARGET_COVERAGE = float(os.getenv("DR_TARGET_COVERAGE", "0.9"))
DR_MIN_COVERAGE = float(os.getenv("DR_MIN_COVERAGE", "0.6"))
DR_MAX_CLASSES = int(os.getenv("DR_MAX_CLASSES", "4"))


def _wn():
    from nltk.corpus import wordnet as wn
    return wn


def _lemmas(synset):
    return {l.name().lower() for l in synset.lemmas()}


# ── Synonyms ────────────────────────────────────────────────────────────────
def strict_synonym(a, b, synset_map):
    """
    True when `a` and `b` (URIs or terms) are WordNet synonyms in the sense
    Visual Genome uses: one is a lemma of the other's aligned synset. A word
    without an aligned synset is checked against its first (most frequent)
    WordNet sense instead. `dark`/`night` and `thin`/`weak` fail;
    `chopper`/`helicopter` and `sidewalk`/`pavement` pass.
    """
    wn = _wn()
    ta = concept_term(a) if str(a).startswith("/c/") else str(a).lower()
    tb = concept_term(b) if str(b).startswith("/c/") else str(b).lower()
    if not ta or not tb or ta == tb:
        return False
    for x, other in ((ta, tb), (tb, ta)):
        name = synset_map.get(f"/c/en/{x}")
        if name:
            synset = wn.synset(name)
        else:
            senses = wn.synsets(x)
            synset = senses[0] if senses else None
        if synset is not None and other in _lemmas(synset):
            return True
    return False


_EQUIV = re.compile(r"^∀x \((.+)\(x\) ↔ (.+)\(x\)\)$")
_EQUIV_BINARY = re.compile(r"^∀x ∀y \((.+)\(x, ?y\) ↔ (.+)\(x, ?y\)\)$")


def filter_equivalence_axioms(axioms, synset_map):
    """
    Keep only equivalence axioms whose sides are strict synonyms: unary
    `∀x (A(x) ↔ B(x))` and binary `∀x ∀y (A(x, y) ↔ B(x, y))` (predicates;
    drops `ahead ↔ above`).
    """
    kept = []
    for ax in axioms:
        text = str(ax).strip()
        m = _EQUIV.match(text) or _EQUIV_BINARY.match(text)
        if m and strict_synonym(m.group(1), m.group(2), synset_map):
            kept.append(ax)
    return kept


# ── Predicate disjointness ──────────────────────────────────────────────────
def wordnet_antonym_disjointness(predicates):
    """
    Disjointness `∀x,y (¬A(x,y) ∨ ¬B(x,y))` between predicates whose aligned
    synsets have WordNet antonym lemmas (`above` / `below`), instead of every
    dissimilar pair. `predicates` has columns `concept` and `synsets`.
    Returns a DataFrame with the column `negative_fol_axioms`.
    """
    import pandas as pd

    wn = _wn()
    term_of = {}
    for concept, names in zip(predicates["concept"], predicates["synsets"]):
        t = concept_term(concept)
        for name in names if isinstance(names, (list, tuple)) else []:
            try:
                term_of.setdefault(t, set()).add(wn.synset(name))
            except Exception:
                continue
    known = set(term_of)
    out = set()
    for t, synsets in term_of.items():
        for s in synsets:
            for lemma in s.lemmas():
                for ant in lemma.antonyms():
                    u = ant.name().lower()
                    if u in known and u != t:
                        a, b = sorted((t, u))
                        out.add(f"∀x,y (¬/c/en/{a}(x,y) ∨ ¬/c/en/{b}(x,y))")
    return pd.DataFrame({"negative_fol_axioms": sorted(out)})


# ── Domain / range ──────────────────────────────────────────────────────────
def class_generality(concept_counts, concept_to_hypernyms):
    """
    {class: fraction of all Visual Genome occurrences that fall under it}.
    `concept_counts` counts subject and object occurrences per concept. A
    class with generality 0.6 (e.g. `artifact`) is true of most entities, so
    an axiom concluding it says almost nothing.
    """
    total = float(sum(concept_counts.values())) or 1.0
    mass = Counter()
    for c, n in concept_counts.items():
        for cls in {c, *concept_to_hypernyms.get(c, [])}:
            mass[cls] += n
    return {cls: m / total for cls, m in mass.items()}


def specific_classes(counts, concept_to_hypernyms, generality,
                     min_support=None, max_generality=None, min_gain=None,
                     target=None, min_coverage=None, max_classes=None):
    """
    The domain (or range) of one predicate: at most `max_classes` classes
    whose union covers most of its observed subjects (or objects).

    `counts` = {concept: occurrences in this role}. Greedy set cover over the
    concepts and their hypernyms: each step adds the class that covers the
    most still-uncovered occurrences, skipping classes more general than
    `max_generality` (true of most entities) and gains below `min_gain`.
    Stops at `target` coverage. Returns [] when the predicate has fewer than
    `min_support` observations or the classes cover less than `min_coverage`
    (no coherent domain, e.g. `on`).
    """
    min_support = DR_MIN_SUPPORT if min_support is None else min_support
    max_generality = DR_MAX_GENERALITY if max_generality is None else max_generality
    min_gain = DR_MIN_GAIN if min_gain is None else min_gain
    target = DR_TARGET_COVERAGE if target is None else target
    min_coverage = DR_MIN_COVERAGE if min_coverage is None else min_coverage
    max_classes = DR_MAX_CLASSES if max_classes is None else max_classes

    total = float(sum(counts.values()))
    if total < min_support:
        return []
    members = {}
    for c, n in counts.items():
        for cls in {c, *concept_to_hypernyms.get(c, [])}:
            if generality.get(cls, 0.0) <= max_generality:
                members.setdefault(cls, set()).add(c)

    chosen, covered = [], set()
    covered_mass = 0.0
    while len(chosen) < max_classes and covered_mass / total < target:
        best, best_key = None, None
        for cls, cs in members.items():
            if cls in chosen:
                continue
            gain = sum(counts[c] for c in cs - covered)
            key = (gain, -generality.get(cls, 0.0), cls)
            if best_key is None or key > best_key:
                best, best_key = cls, key
        if best is None or best_key[0] < min_gain * total:
            break
        chosen.append(best)
        covered |= members[best]
        covered_mass = sum(counts[c] for c in covered)
    return chosen if covered_mass / total >= min_coverage else []


def domain_range_classes(relationships, concept_to_hypernyms, predicate_col="concept",
                         subject_col="subject_concept", object_col="object_concept"):
    """
    {predicate: (domain classes, range classes)} from aligned Visual Genome
    relationships, with `specific_classes` on each role.
    """
    rel = relationships[[predicate_col, subject_col, object_col]]
    occ = Counter()
    for col in (subject_col, object_col):
        occ.update(rel[col].dropna().value_counts().to_dict())
    generality = class_generality(occ, concept_to_hypernyms)
    out = {}
    roles = {}
    for col in (subject_col, object_col):
        vc = rel.dropna(subset=[col]).groupby(predicate_col)[col].value_counts()
        roles[col] = {}
        for (pred, c), n in vc.items():
            roles[col].setdefault(pred, {})[c] = int(n)
    for pred in set(roles[subject_col]) | set(roles[object_col]):
        out[pred] = (
            specific_classes(roles[subject_col].get(pred, {}), concept_to_hypernyms, generality),
            specific_classes(roles[object_col].get(pred, {}), concept_to_hypernyms, generality),
        )
    return out, generality


# ── IsA ─────────────────────────────────────────────────────────────────────
def visual_genome_vocabulary(hierarchies, concept_col="concept", hypernyms_col="Hypernyms"):
    """Visual Genome concepts plus all their hypernyms (step 6)."""
    vocab = set(hierarchies[concept_col])
    for hyp in hierarchies[hypernyms_col]:
        if isinstance(hyp, (list, tuple)):
            vocab.update(hyp)
    return vocab


def restrict_hierarchy(df, vocab, concept_col="concept", hypernyms_col="Hypernyms",
                       confirm=True):
    """
    Rows whose concept is in `vocab`, with hypernyms restricted to `vocab`.
    Only plain `/c/en/<term>` URIs are kept on either side: sense-tagged
    ConceptNet nodes (`mountain/n`, `boundary/n/opencyc/...`) are dropped.
    With `confirm`, every edge must also pass the WordNet edge check of
    `src.kg_filters.keep_isa_edge` (drops `creator -> another_word_for_human_being`).
    """
    from src.kg_filters import clean_concept_uri, keep_isa_edge

    plain = {u for u in vocab if clean_concept_uri(u) == u}
    df = df[df[concept_col].isin(plain)].copy()
    df[hypernyms_col] = [
        [x for x in h if x in plain
         and (not confirm or keep_isa_edge(c, x, mode="wordnet", pos="n"))]
        if isinstance(h, (list, tuple)) else []
        for c, h in zip(df[concept_col], df[hypernyms_col])]
    return df.reset_index(drop=True)
