import pandas as pd


def flatten_attribute_synsets(data):
    flattened_data = [{'attribute_name': key, 'synset': value} for key, value in data.items()]
    return pd.DataFrame(flattened_data)


def flatten_attributes(data):
    rows = []
    for entry in data:
        image_id = entry['image_id']
        for attr in entry['attributes']:
            row = {
                'image_id': image_id,
                'object_id': attr.get('object_id'),
                'synsets': attr.get('synsets'),
                'h': attr.get('h'),
                'w': attr.get('w'),
                'x': attr.get('x'),
                'y': attr.get('y'),
                'names': attr.get('names')
            }
            rows.append(row)
    return pd.DataFrame(rows)


def flatten_relationships(data):
    rows = []
    for entry in data:
        image_id = entry.get('image_id')
        for rel in entry.get('relationships', []):
            obj = rel.get('object', {})
            subj = rel.get('subject', {})
            row = {
                'image_id': image_id,  # needed by step 9's per-image axiom statistics
                'relationship_id': rel.get('relationship_id'),
                'predicate': rel.get('predicate'),
                'object_id': obj.get('object_id'),
                'object_name': obj.get('name') or (obj.get('names') or [None])[0],
                'object_synsets': obj.get('synsets'),
                'object_h': obj.get('h'),
                'object_w': obj.get('w'),
                'object_x': obj.get('x'),
                'object_y': obj.get('y'),
                'subject_id': subj.get('object_id'),
                'subject_name': subj.get('name') or (subj.get('names') or [None])[0],
                'subject_synsets': subj.get('synsets'),
                'subject_h': subj.get('h'),
                'subject_w': subj.get('w'),
                'subject_x': subj.get('x'),
                'subject_y': subj.get('y'),
                'synsets': rel.get('synsets'),
            }
            rows.append(row)
    return pd.DataFrame(rows)

# ── F8: predicate synset remap ───────────────────────────────────────────────
# Visual Genome's predicate synsets are wrong for its commonest predicates,
# and the alignment (step 2) names a predicate after its synset's first word:
#   "on"      -> along.r.01      (lemmas: along, on)     -> concept `along`
#   "riding"  -> depend_on.v.01  (lemmas: depend_on, ride) -> `depend_on`
#   "near"    -> about.r.07, "around" -> approximately.r.01, "carrying" ->
#   transport.v.02, "growing on" -> turn.v.07, "says" -> state.v.01, ...
# The tables below replace them with a synset named after the intended word.
# For adverbs/prepositions only the name matters (they have no WordNet
# hypernyms); for verbs the sense is chosen to match the visual meaning.
# Disable with PREDICATE_REMAP=off (keeps Visual Genome's synsets).

import os
import re

PREDICATE_REMAP = os.getenv("PREDICATE_REMAP", "on").strip().lower() not in ("off", "0", "false", "no")

# Normalised predicate text -> synset. Applied first, whatever VG assigned
# (also fills rows where VG gave no synset or the generic be.v.01).
PREDICATE_SYNSETS = {
    **dict.fromkeys(["on", "on top of", "on side of", "on front of", "on back of",
                     "are on", "is on", "painted on", "parked on", "mounted on"], "on.r.02"),
    **dict.fromkeys(["in front of", "in front"], "ahead.r.01"),
    **dict.fromkeys(["are in", "is in"], "in.r.01"),
    **dict.fromkeys(["next to", "beside"], "next.r.01"),
    **dict.fromkeys(["inside", "inside of"], "inside.r.01"),
    "near": "near.r.01",
    "around": "around.r.02",
    **dict.fromkeys(["riding", "rides", "riding on", "riding in"], "ride.v.02"),
    **dict.fromkeys(["holding", "holds", "holding up"], "hold.v.02"),
    **dict.fromkeys(["carrying", "carries"], "carry.v.02"),
    **dict.fromkeys(["covering", "covers"], "cover.v.02"),
    "crossing": "cross.v.01",
    **dict.fromkeys(["growing on", "growing in", "growing from"], "grow.v.03"),
    **dict.fromkeys(["laying on", "laying in", "lying on", "lying in", "laying", "lying"],
                    "lie.v.01"),
    **dict.fromkeys(["says", "saying"], "say.v.08"),
    "part of": "part.n.01",
    **dict.fromkeys(["hanging on", "hanging from", "hanging in", "hanging over"], "hang.v.01"),
}

# VG synset -> [(keyword in the predicate, replacement)]: VG's systematic
# sense errors for every other predicate carrying that synset. The first
# matching keyword wins; "*" matches any predicate; no match keeps VG's synset.
SYNSET_FIXES = {
    "along.r.01": [("along", "along.r.01"), ("*", "on.r.02")],
    "about.r.07": [("near", "near.r.01")],
    "approximately.r.01": [("around", "around.r.02")],
    "depend_on.v.01": [("rid", "ride.v.02")],
    "transport.v.02": [("carr", "carry.v.02")],
    "turn.v.07": [("grow", "grow.v.03")],
    "put.v.01": [("lay", "lie.v.01"), ("lying", "lie.v.01")],
    "state.v.01": [("say", "say.v.08")],
    "depart.v.03": [("part", "part.n.01")],
    "traverse.v.01": [("cover", "cover.v.02"), ("cross", "cross.v.01")],
    "have.v.01": [("hold", "hold.v.02")],
}

_ARTICLE = re.compile(r"\s+(a|an|the)$")


def normalize_predicate(predicate):
    """'On Top Of  a' -> 'on top of'."""
    if not isinstance(predicate, str):
        return ""
    return _ARTICLE.sub("", re.sub(r"\s+", " ", predicate.lower().strip()))


def remap_synsets(predicate, synsets):
    """The predicate synsets to use for one relationship (see tables above)."""
    p = normalize_predicate(predicate)
    if p in PREDICATE_SYNSETS:
        return [PREDICATE_SYNSETS[p]]
    if not isinstance(synsets, (list, tuple)) or not synsets:
        return synsets
    out = []
    for s in synsets:
        for keyword, new in SYNSET_FIXES.get(s, []):
            if keyword == "*" or keyword in p:
                s = new
                break
        out.append(s)
    return out


def remap_predicate_synsets(df, enabled=None):
    """
    Replace Visual Genome's predicate synsets (`synsets` column) using the
    remap tables; the original synsets are kept in `vg_synsets`.
    Returns (df, number of changed rows).
    """
    enabled = PREDICATE_REMAP if enabled is None else enabled
    if not enabled or "synsets" not in df.columns:
        return df, 0
    df = df.copy()
    df["vg_synsets"] = df["synsets"]
    cache = {}

    def remap(predicate, synsets):
        key = (normalize_predicate(predicate),
               tuple(synsets) if isinstance(synsets, (list, tuple)) else None)
        if key not in cache:
            cache[key] = remap_synsets(predicate, synsets)
        return cache[key]

    df["synsets"] = [remap(p, s) for p, s in zip(df["predicate"], df["synsets"])]
    changed = sum(
        (list(a) if isinstance(a, (list, tuple)) else a) != (list(b) if isinstance(b, (list, tuple)) else b)
        for a, b in zip(df["synsets"], df["vg_synsets"]))
    return df, int(changed)
