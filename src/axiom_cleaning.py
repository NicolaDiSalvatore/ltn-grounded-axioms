"""Curation of raw pipeline axioms for human-facing demo display.

The thesis pipeline axioms are converted from ConceptNet crawl output and
contain ConceptNet URIs, pseudo-synonyms (`phone ↔ phone_up`) and mutually
contradictory hypernyms (e.g. `building → castle` alongside
`building → very_large_house`). This module reduces the set to defensible
axioms for the demo while leaving the raw training artefacts untouched.
"""

import re

NEGATIVE_RELATIONS = {"Disjoint", "NotCapableOf", "NotPartOf", "NotUsedFor"}

# Tokens that indicate a ConceptNet relation-phrase rather than a class
# (e.g. `where_sex_happens`, `good_investment`, `where_king_stays`) or an
# artifact of the hypernym crawl. These are not IsA objects.
RELATION_PHRASE_TOKENS = {
    "where", "who", "what", "when", "how", "why",
    "good", "bad", "very", "more", "someone", "somebody", "something",
    "of", "for", "in", "at", "by", "with", "from", "used", "made", "called",
}

# Direction/state tokens that flag pseudo-synonyms such as `phone ↔ phone_up`.
SYNONYM_STATE_TOKENS = {"up", "down", "left", "right", "on", "off", "open", "closed"}

MAX_ISA_PER_SUBJECT = 4
MAX_WORDS_IN_ISA_OBJECT = 2

# A bare POS tag ("n", "a", "v", "r") means the ConceptNet label was lost at
# parse time (train_ltn's _clean only keeps the last URI segment, so
# `/c/en/band/n` became just "n"). These carry no meaning and are dropped.
POS_TAGS = {"n", "a", "v", "r"}


def clean_name(name):
    """Strip the `/c/en/` prefix and WordNet POS-tag segments from a URI.

    ConceptNet labels can carry a part-of-speech tag (`/c/en/band/n` refers to
    the noun sense of "band"); keep only the readable label.
    """
    if not name:
        return ""
    parts = [p for p in name.split("/") if p]
    if not parts:
        return ""
    label = parts[-1]
    while label in ("n", "a", "v", "r") and len(parts) > 1:
        parts.pop()
        label = parts[-1]
    return label


def _tokens(name):
    return re.split(r"[_\s]+", name.strip().lower())


def _is_relation_phrase(name):
    return any(tok in RELATION_PHRASE_TOKENS for tok in _tokens(name))


def is_clean_isa_object(name):
    """A hypernym object is kept only if it looks like a real class name."""
    parts = _tokens(name)
    if not parts or any(p.isdigit() for p in parts):
        return False
    if len(parts) > MAX_WORDS_IN_ISA_OBJECT:
        return False
    return not _is_relation_phrase(name)


def is_clean_synonym(subj, obj):
    """Reject tautologies and pseudo-synonyms with direction/state tokens."""
    if subj == obj:
        return False
    toks = _tokens(subj) + _tokens(obj)
    return not any(t in SYNONYM_STATE_TOKENS for t in toks)


def curate_demo_axioms(axioms, max_isa_per_subject=MAX_ISA_PER_SUBJECT):
    """Filter raw axioms down to a defensible set for the demo.

    Rules:
      1. Drop negative relation types (Disjoint, NotCapableOf, ...).
      2. Drop tautologies (subject == object).
      3. Clean `/c/en/` prefixes off subject/object names.
      4. Drop IsA axioms whose object is a relation-phrase or longer than
         MAX_WORDS_IN_ISA_OBJECT words (catches `building → where_sex_happens`).
      5. Drop pseudo-synonyms containing direction/state tokens
         (catches `phone ↔ phone_up`).
      6. For each subject, keep only the top `max_isa_per_subject` IsA objects
         ranked by global object frequency — generic superclasses recur across
         many subjects (house, shelter, place) while contradictory specifics
         (castle, very_large_house) are rare, so the most defensible class wins.
    """
    # Global object frequency across all IsA axioms — a proxy for genericity.
    isa_freq = {}
    for ax in axioms:
        if ax.get("relation_type") != "IsA":
            continue
        obj = clean_name(ax.get("object", ""))
        if obj:
            isa_freq[obj] = isa_freq.get(obj, 0) + 1

    # Decide which IsA (subject, object) pairs survive, most generic first.
    keep_isa = set()
    allowed_per_subject = {}
    isa_axioms = [a for a in axioms if a.get("relation_type") == "IsA"]
    isa_axioms.sort(
        key=lambda a: isa_freq.get(clean_name(a.get("object", "")), 0),
        reverse=True,
    )
    for ax in isa_axioms:
        subj = clean_name(ax.get("subject", ""))
        obj = clean_name(ax.get("object", ""))
        if not subj or not obj or subj == obj:
            continue
        if subj in POS_TAGS or obj in POS_TAGS:
            continue
        if not is_clean_isa_object(obj):
            continue
        if allowed_per_subject.get(subj, 0) >= max_isa_per_subject:
            continue
        allowed_per_subject[subj] = allowed_per_subject.get(subj, 0) + 1
        keep_isa.add((subj, obj))

    out = []
    seen = set()
    for ax in axioms:
        rel = ax.get("relation_type", "Unknown")
        if rel in NEGATIVE_RELATIONS:
            continue
        subj = clean_name(ax.get("subject", ""))
        obj = clean_name(ax.get("object", ""))
        if not subj or not obj or subj == obj:
            continue
        if subj in POS_TAGS or obj in POS_TAGS:
            continue
        if (rel, subj, obj) in seen:
            continue
        seen.add((rel, subj, obj))

        ax = dict(ax)
        ax["subject"] = subj
        ax["object"] = obj
        if rel == "IsA" and (subj, obj) not in keep_isa:
            continue
        if rel == "Synonym" and not is_clean_synonym(subj, obj):
            continue
        out.append(ax)
    return out
