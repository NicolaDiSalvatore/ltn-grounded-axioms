"""
Quality filters for ConceptNet knowledge (pipeline steps 4 and 6).

ConceptNet's crowd-sourced IsA edges contain jokes and opinions
(`dog IsA nice_friend`, `science IsA sober_business`, `sky IsA blue_sometimes`).
Following IsA chains spreads one such edge to everything below it
(puppy -> dog -> nice_friend). Edge weights do not separate good from bad
(`dog -> nice_friend` has weight 2.0, `cat -> animal` 1.0), so the filter
uses WordNet, which Visual Genome concepts are already aligned to:

  * the parent must be a WordNet word (drops `nice_friend`, `4_letter_word`);
  * if the child is itself a WordNet word, WordNet must confirm the link:
    some sense of the parent must lie in the hypernym closure of some sense
    of the child (drops `prime_minister -> thief`, keeps `puppy -> dog`).
    ConceptNet-only children (not in WordNet) keep any edge whose parent
    passes the first test.

Select with env HIERARCHY_FILTER = wordnet (default) | none (old behaviour).
"""

import os
import re
from functools import lru_cache

HIERARCHY_FILTER = os.getenv("HIERARCHY_FILTER", "wordnet").lower()

_VALID_TERM = re.compile(r"^[a-z0-9][a-z0-9_'.-]*$")


def concept_term(uri):
    """`/c/en/dog/n/wn/animal` -> `dog`; None for anything else."""
    if not isinstance(uri, str):
        return None
    parts = uri.strip().lower().split("/")
    if len(parts) < 4 or parts[1] != "c" or parts[2] != "en":
        return None
    return parts[3] or None


def clean_concept_uri(uri):
    """
    Normalise a ConceptNet URI to `/c/en/<term>` or return None when it is
    broken: empty (`/c/en`), wrongly decoded (`ain�t`), or not a word.
    """
    term = concept_term(uri)
    if term is None or "�" in term or not _VALID_TERM.match(term) or term.isdigit():
        return None
    return f"/c/en/{term}"


def clean_concept_list(uris):
    """Clean, de-duplicate and sort a list of ConceptNet URIs."""
    return sorted({c for c in (clean_concept_uri(u) for u in uris or []) if c})


@lru_cache(maxsize=None)
def _synsets(term, pos=None):
    from nltk.corpus import wordnet as wn
    try:
        return tuple(wn.synsets(term, pos=pos))
    except Exception:
        return ()


@lru_cache(maxsize=None)
def _hypernym_closure(term, pos=None):
    """Every synset above any sense of `term` (incl. instance hypernyms)."""
    closure = set()
    for s in _synsets(term, pos):
        closure.update(s.closure(lambda x: x.hypernyms() + x.instance_hypernyms()))
    return frozenset(closure)


def is_wordnet_term(term, pos=None):
    return bool(term) and bool(_synsets(term, pos))


@lru_cache(maxsize=None)
def wordnet_confirms(child, parent, pos=None):
    """True when some sense of `parent` is a WordNet ancestor of `child`
    (only senses of part of speech `pos` when given, e.g. 'n')."""
    parent_senses = set(_synsets(parent, pos))
    return bool(parent_senses & _hypernym_closure(child, pos))


def head_term(term):
    """
    The noun a (multi-word) concept is a kind of:
    `architectural_structure` -> `structure`, `group_of_tangible_things` -> `group`.
    """
    tokens = [t for t in (term or "").split("_") if t]
    if not tokens:
        return None
    if "of" in tokens[1:]:
        tokens = tokens[:tokens.index("of", 1)]
    return tokens[-1]


def keep_isa_edge(child_uri, parent_uri, mode=None, pos=None):
    """
    Whether the ConceptNet edge `child IsA parent` passes the quality filter.

      * the parent must be a clean URI without digits, and it or its head
        noun must be a WordNet word (`4_letter_word`, `blue_sometimes` fail);
      * when the child is a WordNet word, WordNet must confirm the parent,
        or the parent's head noun, as an ancestor of the child:
          puppy -> dog                         kept (dog is an ancestor)
          arch -> architectural_structure      kept (structure is an ancestor)
          dog -> nice_friend                   dropped (friend is not)
          prime_minister -> thief              dropped
      * a child that WordNet does not know keeps every edge that passes the
        first test.

    `pos` restricts the WordNet senses compared ('n' for object/attribute
    hierarchies, so `dress -> place` is not confirmed through the verb sense
    "dress = arrange = place"); None compares all senses (predicates).
    """
    mode = (mode or HIERARCHY_FILTER).lower()
    if mode == "none":
        return True
    if clean_concept_uri(parent_uri) is None:
        return False
    child, parent = concept_term(child_uri), concept_term(parent_uri)
    if any(ch.isdigit() for ch in parent):
        return False
    candidates = [t for t in dict.fromkeys([parent, head_term(parent)]) if is_wordnet_term(t)]
    if not candidates:
        return False
    if is_wordnet_term(child, pos):
        return any(wordnet_confirms(child, t, pos) for t in candidates)
    return True
