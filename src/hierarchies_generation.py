import logging
import os
import sqlite3
import pandas as pd
from functools import lru_cache
from pathlib import Path

from src.kg_filters import keep_isa_edge, clean_concept_uri, concept_term, HIERARCHY_FILTER

logger = logging.getLogger(__name__)

project_root = Path(__file__).resolve().parent.parent
data_dir = project_root / "data"

# Where hypernyms come from (step 6):
#   "wordnet" (default): for concepts whose Visual Genome synset is known, the
#       hypernym path of THAT synset in WordNet (hat.n.01 -> headdress ->
#       clothing). The sense is fixed by the alignment, so no word-sense
#       filter is needed. Other concepts fall back to ConceptNet.
#   "conceptnet": the old behaviour, filtered ConceptNet IsA edges only.
HIERARCHY_SOURCE = os.getenv("HIERARCHY_SOURCE", "wordnet").strip().lower()

# WordNet nodes too abstract to be useful classes (entity, physical_entity,
# abstraction, object, causal_agent, matter, group, ...): min_depth <= 2, plus
# a few depth-3 umbrella nodes. They are traversed but never emitted.
_TOO_ABSTRACT = {"whole.n.02", "thing.n.12", "physical_object"}
_MAX_ABSTRACT_DEPTH = 2


def _wn():
    from nltk.corpus import wordnet as wn
    return wn


def synset_uri(synset):
    """ConceptNet URI of a WordNet synset's first lemma (`canine.n.02` -> `/c/en/canine`)."""
    return clean_concept_uri(f"/c/en/{synset.lemmas()[0].name().lower()}")


def _is_useful_class(synset):
    return (synset.name() not in _TOO_ABSTRACT
            and (synset.pos() == "v" or synset.min_depth() > _MAX_ABSTRACT_DEPTH))


def pick_synset(concept, synset_names):
    """
    The WordNet synset a concept was aligned from, or None.

    A Visual Genome row can carry several synsets (`[man.n.01, spectacles.n.01]`
    aligned to `glasses`): prefer the synset that has the concept's word as a
    lemma, then a sole synset, then any listed synset that is a sense of the word.
    """
    wn = _wn()
    term = concept_term(concept)
    synsets = []
    for name in synset_names or []:
        try:
            synsets.append(wn.synset(name))
        except Exception:
            continue
    if not synsets or not term:
        return None
    for s in synsets:
        if term in (l.name().lower() for l in s.lemmas()):
            return s
    if len(synsets) == 1:
        return synsets[0]
    own = set(wn.synsets(term))
    return next((s for s in synsets if s in own), None)


def concept_synset_map(*dfs):
    """
    {concept URI: synset name} from step-2/3 alignment tables (columns
    `concept`, `synsets`, optional `Frequency`). Earlier tables win (pass
    objects before attributes); within a table the most frequent row wins.
    """
    best = {}
    for priority, df in enumerate(dfs):
        if df is None or "synsets" not in df.columns:
            continue
        freqs = df["Frequency"] if "Frequency" in df.columns else [0] * len(df)
        for concept, names, freq in zip(df["concept"], df["synsets"], freqs):
            s = pick_synset(concept, list(names) if names is not None else [])
            if s is None:
                continue
            key = (priority, -float(freq or 0))
            if concept not in best or key < best[concept][0]:
                best[concept] = (key, s.name())
    return {c: name for c, (_, name) in best.items()}


@lru_cache(maxsize=None)
def wordnet_hierarchy(synset_name, max_depth=4):
    """
    (hypernym URIs nearest first, direct hyponym URIs) of one WordNet synset.
    Hypernyms include instance hypernyms and skip overly abstract nodes.
    """
    wn = _wn()
    root = wn.synset(synset_name)
    seen, frontier, ordered = {root}, [root], []
    depth = 0
    while frontier and (max_depth is None or depth < max_depth):
        nxt = []
        for node in frontier:
            parents = sorted(node.hypernyms() + node.instance_hypernyms(), key=lambda x: x.name())
            for p in parents:
                if p in seen:
                    continue
                seen.add(p)
                nxt.append(p)
                if _is_useful_class(p):
                    uri = synset_uri(p)
                    if uri and uri not in ordered:
                        ordered.append(uri)
        frontier = nxt
        depth += 1
    own = synset_uri(root)
    hyponyms = sorted({u for h in root.hyponyms() + root.instance_hyponyms()
                       for u in [synset_uri(h)] if u and u != own})
    return [u for u in ordered if u != own], hyponyms


def wordnet_hypernym_uris(df, hypernyms_column="Hypernyms", source_column="Hierarchy_source"):
    """Every hypernym of the rows whose hierarchy came from WordNet. Steps 7 and 8
    add them to their admissible-hypernym lists, which were built from ConceptNet
    IsA targets and would otherwise drop WordNet classes such as `/c/en/canine`."""
    if source_column not in df.columns:
        return set()
    out = set()
    for hyp, src in zip(df[hypernyms_column], df[source_column]):
        if src == "wordnet" and isinstance(hyp, (list, tuple)):
            out.update(hyp)
    return out


def find_hierarchical_concepts_batch(df, concept_column='concept', hypernyms_column='Hypernyms',
                                     hyponyms_column='Hyponyms', db_path=data_dir / "assertions.db",
                                     max_depth=None, pos=None, filter_mode=None,
                                     synset_map=None, source=None):
    """
    Add the ConceptNet IsA hypernyms (up to `max_depth` hops) and direct
    hyponyms of every concept.

    Each IsA edge must pass `src.kg_filters.keep_isa_edge` (WordNet-checked;
    env HIERARCHY_FILTER=none restores the unfiltered behaviour), so one bad
    crowd-sourced edge can no longer spread down a chain. Hypernyms are
    returned nearest first (breadth-first, then alphabetical), so callers that
    keep the first k hypernyms keep the most specific ones; before, the order
    came from a Python set and was arbitrary.

    :param pos: WordNet part of speech used by the filter ('n' for objects and
                attributes, None for predicates).
    :param synset_map: {concept URI: synset name} (see `concept_synset_map`).
                With source "wordnet", a concept whose synset has WordNet
                hypernyms takes its hierarchy from that synset; the others
                use ConceptNet. Adds a `Hierarchy_source` column.
    """
    mode = (filter_mode or HIERARCHY_FILTER).lower()
    source = (source or HIERARCHY_SOURCE).lower()
    use_wordnet = source == "wordnet" and bool(synset_map)
    conn = sqlite3.connect(db_path)
    hyper_q = "SELECT end FROM conceptnet WHERE start = ? AND relation = '/r/IsA' AND end LIKE '/c/en/%'"
    hypo_q = "SELECT start FROM conceptnet WHERE end = ? AND relation = '/r/IsA' AND start LIKE '/c/en/%'"
    stats = {"kept": 0, "dropped": 0, "wordnet": 0, "conceptnet": 0}

    def parents(concept):
        out = []
        for (end,) in conn.execute(hyper_q, (concept,)).fetchall():
            if keep_isa_edge(concept, end, mode=mode, pos=pos):
                out.append(end)
                stats["kept"] += 1
            else:
                stats["dropped"] += 1
        return sorted(set(out))

    cache = {}

    def get_hierarchies(concept):
        """Breadth-first walk up the filtered IsA graph, nearest first."""
        if concept in cache:
            return cache[concept]
        seen = {concept}
        ordered = []
        frontier = [concept]
        depth = 0
        while frontier and (max_depth is None or depth < max_depth):
            nxt = []
            for c in frontier:
                for p in parents(c):
                    if p not in seen:
                        seen.add(p)
                        ordered.append(p)
                        nxt.append(p)
            frontier = sorted(nxt)
            depth += 1
        cache[concept] = ordered
        return ordered

    def get_filtered_hierarchies(concept):
        if not isinstance(concept, str):
            return [], [], None
        concept_name = concept.split('/')[-1]
        if concept_name.isdigit():
            return [], [], None
        if use_wordnet and concept in synset_map:
            wn_hyper, wn_hypo = wordnet_hierarchy(synset_map[concept], max_depth)
            if wn_hyper:
                stats["wordnet"] += 1
                return wn_hyper, wn_hypo, "wordnet"

        hypernyms = get_hierarchies(concept)
        hyponyms = sorted({
            row[0] for row in conn.execute(hypo_q, (concept,)).fetchall()
            if mode == "none" or (clean_concept_uri(row[0])
                                  and keep_isa_edge(row[0], concept, mode=mode, pos=pos))
        })
        stats["conceptnet"] += 1
        return hypernyms, hyponyms, "conceptnet"

    hierarchies = df[concept_column].apply(get_filtered_hierarchies)
    df[hypernyms_column] = hierarchies.apply(lambda x: x[0])
    df[hyponyms_column] = hierarchies.apply(lambda x: x[1])
    if use_wordnet:
        df["Hierarchy_source"] = hierarchies.apply(lambda x: x[2])

    conn.close()
    total = stats["kept"] + stats["dropped"]
    if use_wordnet:
        logger.info(f"Hierarchy source: WordNet for {stats['wordnet']:,} concepts, "
                    f"ConceptNet for {stats['conceptnet']:,}")
    if total:
        logger.info(f"IsA filter ({mode}): kept {stats['kept']:,} of {total:,} edges "
                    f"({100 * stats['kept'] / total:.1f}%)")

    return df
