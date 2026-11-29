"""
Phase 4: Load pipeline-generated axioms + LTN training.

Step A — Load pre-generated FOL axiom .joblib files from pipeline step 8,
         parse them into a structured form (subject, consequents, arity,
         relation type) and write data/axioms/axioms_thesis_pipeline.json.
         Sampling is stratified across all 13 axiom files and seeded.

Step B — Keep only well-formed, non-tautological axioms and split them into
         a train and a held-out test set (written to axioms_combined.json).
         NOTE: no LLM-generated axioms are produced by this repository; the
         combined file contains thesis-pipeline axioms only.

Step C — Train the Logic Tensor Network. Unary predicates are *grounded*:
         `dog(e_/c/en/dog) = 1`, IsA/Synonym train axioms give positive facts,
         Disjoint train axioms and sampled entities give negative facts.
         Without grounding, "every predicate is false" satisfies every axiom
         and satisfaction is meaningless. KG entity embeddings are frozen.

LTN backend (LTN_BACKEND): "auto" (default) uses LTNtorch when installed —
formulas are built with ltn.Variable / ltn.Predicate / ltn.Connective /
ltn.Quantifier in the stable product configuration of Badreddine et al.
(2022): NotStandard, AndProd, OrProbSum, ImpliesReichenbach, Equiv, ∀ =
pMeanError(p=2), aggregated with SatAgg. "native" is the built-in
Lukasiewicz implementation kept for environments without LTNtorch.
"""

import functools
import json
import math
import os
import random
from collections import Counter
import re
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

load_dotenv()

# Rich + legacy Windows consoles crash on non-cp1252 glyphs (e.g. "→") unless
# the streams are forced to UTF-8. Pipes/redirection fall back to the shell
# codepage otherwise.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

console = Console()

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config
from src.axiom_cleaning import clean_name

LTN_BACKENDS = ("ltntorch", "native")


def resolve_backend(requested=None):
    """
    "auto" -> "ltntorch" if LTNtorch is importable, else "native" (warned).
    "ltntorch" without LTNtorch installed raises ImportError (no silent switch).
    """
    requested = (requested or config.LTN_BACKEND or "auto").lower()
    if requested == "native":
        return "native"
    try:
        import ltn  # noqa: F401  (package name of LTNtorch)
        return "ltntorch"
    except ImportError:
        if requested == "ltntorch":
            raise ImportError("LTN_BACKEND=ltntorch but LTNtorch is not installed "
                              "(pip install LTNtorch)")
        if requested != "auto":
            raise ValueError(f"LTN_BACKEND must be auto|ltntorch|native, got {requested!r}")
        console.print("  [yellow]LTNtorch not installed — using the native LTN backend "
                      "(pip install LTNtorch to use the reference library)[/yellow]")
        return "native"


_LTN_OPS = None


def ltn_ops(p=None):
    """LTNtorch connectives/quantifiers (stable product configuration)."""
    global _LTN_OPS
    if _LTN_OPS is None:
        import ltn

        fo = ltn.fuzzy_ops
        _LTN_OPS = {
            "Not": ltn.Connective(fo.NotStandard()),
            "And": ltn.Connective(fo.AndProd()),
            "Or": ltn.Connective(fo.OrProbSum()),
            "Implies": ltn.Connective(fo.ImpliesReichenbach()),
            "Equiv": ltn.Connective(fo.Equiv(fo.AndProd(), fo.ImpliesReichenbach())),
            "Forall": ltn.Quantifier(fo.AggregPMeanError(p=p or P_FORALL), quantifier="f"),
            "AggForall": fo.AggregPMeanError(p=p or P_FORALL),
            "SatAgg": fo.SatAgg(),
        }
    return _LTN_OPS

JOBLIB_DIR = config.JOBLIB_DIR
EMB_DIR = config.EMB_DIR
AXIOM_DIR = config.AXIOM_DIR
CHECKPOINT_DIR = config.CHECKPOINT_DIR
LOG_DIR = config.LOG_DIR

for d in [AXIOM_DIR, CHECKPOINT_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

DEVICE = os.getenv("DEVICE", "cpu")
# Training seed (initialisation, batches). Repeating training with several
# seeds keeps the split fixed: that is set by SPLIT_SEED.
SEED = int(os.getenv("LTN_SEED", "42"))
# Seed for the axiom sample and every train/val/test split (also used by
# step 10 to leave held-out pairs out of the KG embeddings).
SPLIT_SEED = int(os.getenv("LTN_SPLIT_SEED", "42"))
# 50 epochs stopped while the loss was still falling; the best checkpoint is
# now chosen on the validation split (see VAL_EVERY), so more epochs are safe.
EPOCHS = int(os.getenv("LTN_EPOCHS", "100"))
# Number of entities sampled per step to ground the universal quantifier.
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "64"))
# Number of axioms per optimisation step (an epoch covers every train axiom).
AXIOM_BATCH = int(os.getenv("LTN_AXIOM_BATCH", "256"))
# Number of grounding facts per optimisation step.
FACT_BATCH = int(os.getenv("LTN_FACT_BATCH", "1024"))
LR = float(os.getenv("LTN_LR", "1e-3"))
# One MLP per predicate (~2.8k unary + ~1k binary on the real data): keep it
# small, the 64-wide variant (55M params) swaps on a 16 GB machine.
HIDDEN = int(os.getenv("LTN_HIDDEN", "32"))
# pMeanError exponent of the universal quantifier (Badreddine et al., 2022).
P_FORALL = float(os.getenv("LTN_P_FORALL", "2"))
# Pipeline files contain hundreds of thousands of axioms; cap the total and
# allocate the budget evenly across files so every relation family is present.
MAX_AXIOMS = int(os.getenv("LTN_MAX_AXIOMS", "3000"))
# F6 axiom budget: extra TRAIN-only axioms drawn from the step-8 axioms left
# out of the MAX_AXIOMS sample ("all" = every eligible one). The split, the
# test/validation axioms and their corrupted controls stay exactly those of
# axioms_combined.json, so step 10 does not have to be rerun. Filters in
# `extra_train_axioms`; saved to axioms_extra_train.json.
_EXTRA = os.getenv("LTN_EXTRA_TRAIN_AXIOMS", "0").strip().lower()
EXTRA_TRAIN_AXIOMS = -1 if _EXTRA == "all" else int(_EXTRA or 0)
# Relation types the extras may have, comma-separated (e.g. "IsA" or
# "Disjoint"; case-insensitive); empty = all types. The filter is applied
# before sampling, so with LTN_EXTRA_TRAIN_AXIOMS=all the chosen extras of one
# type are exactly those of that type in a run without the filter.
EXTRA_AXIOM_TYPES = tuple(t.strip() for t in os.getenv("LTN_EXTRA_AXIOM_TYPES", "").split(",")
                          if t.strip())
# Extra axioms added to each optimisation step. The steps per epoch and the
# base batches stay those of the base train axioms (one pass per epoch, same
# random stream), so the base schedule is identical to a run without extras;
# the extra axioms come from their own stream and are cycled through over
# several epochs (43k extras at 256 per step: one pass every ~24 epochs).
EXTRA_AXIOM_BATCH = int(os.getenv("LTN_EXTRA_AXIOM_BATCH", str(AXIOM_BATCH)))
# Round 5: source of the positive domain/range TRAIN axioms.
#   thesis    the step-8 axioms (default)
#   llm_kept  the LLM-proposed classes that passed every check of
#             scripts/llm_axioms.py, instead of the thesis train ones
#   llm_all   every LLM proposal mapped to a concept, unchecked, instead
#   both      thesis train axioms plus llm_kept
# Validation/test axioms, their controls and the relational facts stay the
# thesis ones, so every mode is evaluated on the same items. See `llm_dr_axioms`.
DR_AXIOMS = os.getenv("LTN_DR_AXIOMS", "thesis").strip().lower()
DR_AXIOM_MODES = ("thesis", "llm_kept", "llm_all", "both")
LLM_AXIOMS_FILE = Path(os.getenv(
    "LTN_LLM_AXIOMS_FILE",
    str(config.EVAL_DIR / "llm_axioms" / "openai_gpt-oss-120b" / "results.json")))
TEST_FRACTION = float(os.getenv("LTN_TEST_FRACTION", "0.2"))
# Share of the NON-test axioms held out as a validation split for checkpoint
# selection (never trained on, never used as the final test).
VAL_FRACTION = float(os.getenv("LTN_VAL_FRACTION", "0.1"))
# Validation is computed every VAL_EVERY epochs (and at the last epoch).
VAL_EVERY = int(os.getenv("LTN_VAL_EVERY", "5"))
# Relational grounding from Visual Genome triples (src/relational_grounding.py):
#   none     no relational facts (the v2.2 model; ablation baseline)
#   pos      observed triples only, R(s, o) = 1
#   pos_neg  observed triples + subject/object-corrupted negatives (default)
RELATIONAL_FACTS = os.getenv("LTN_RELATIONAL_FACTS", "pos_neg").lower()
REL_MIN_COUNT = int(os.getenv("LTN_REL_MIN_COUNT", "2"))
# Observed training pairs added to each binary axiom's ∀ batch per step.
REL_PAIRS_PER_AXIOM = int(os.getenv("LTN_REL_PAIRS_PER_AXIOM", "32"))
# Optional run name: checkpoint ltn_best_<name>.pt, history and evaluation
# outputs suffixed likewise (used by scripts/run_ablation.py).
RUN_NAME = os.getenv("LTN_RUN_NAME", "").strip()
# Relation types with fewer axioms than this are not split (all train) and
# reported as too few to evaluate.
MIN_PER_TYPE = int(os.getenv("LTN_MIN_PER_TYPE", "10"))
# Held-out concepts: this fraction of unary concepts is flagged. Their pairs
# are always kept out of the KG embeddings; with LTN_CONCEPT_SPLIT=on every
# axiom and fact mentioning them is removed from training and evaluated as
# the separate "concept_test" split (generalisation to unseen concepts).
HELDOUT_CONCEPT_FRACTION = float(os.getenv("LTN_HELDOUT_CONCEPT_FRACTION", "0.1"))
CONCEPT_SPLIT = os.getenv("LTN_CONCEPT_SPLIT", "off").lower() in ("on", "1", "true", "yes")
# The concept-split experiment never overwrites the main checkpoint/report.
RUN_NAME = RUN_NAME or ("concept_split" if CONCEPT_SPLIT else "")
# F4a: leave out axioms whose subject has no KG entity. Such a predicate gets
# no positive fact, learns "never true", and every implication starting from
# it is satisfied for free. Applied after the split (step 10 computes the same
# split before the embeddings exist), in training and in evaluate.py alike.
REQUIRE_GROUNDED = os.getenv("LTN_REQUIRE_GROUNDED", "on").strip().lower() not in (
    "off", "0", "false", "no")
# Random negative facts per unary predicate (open-world prior, low weight).
NEG_PER_PREDICATE = int(os.getenv("LTN_NEG_PER_PREDICATE", "4"))
RANDOM_NEG_WEIGHT = 0.25
FACT_WEIGHT = 1.0
# Weight of the ∀-quantified axiom term in the loss. 0 = facts-only baseline
# ("MLP-only"): same networks, grounding facts and relational facts, but no
# axiom is ever optimised; axiom satisfaction is still measured and logged.
AXIOM_WEIGHT = float(os.getenv("LTN_AXIOM_WEIGHT", "1"))
# F4b: full-weight negative facts for class predicates (consequents of IsA and
# domain/range axioms), from the step-6 hierarchy and the Disjoint train axioms,
# so broad classes (`person`) cannot be true of every entity. See
# `class_negative_facts`.
CLASS_NEGATIVES = os.getenv("LTN_CLASS_NEGATIVES", "off").strip().lower() not in (
    "off", "0", "false", "no")
CLASS_NEG_PER_CLASS = int(os.getenv("LTN_CLASS_NEG_PER_CLASS", "16"))
CLASS_NEG_HARD_FRACTION = float(os.getenv("LTN_CLASS_NEG_HARD_FRACTION", "0.5"))
# F3: one unary and one binary network shared by all predicates, conditioned on
# a predicate vector (KG vector of the predicate's concept, projected, plus a
# small learned part). "off" = one MLP per predicate (rounds 0-2).
SHARED_PREDICATES = os.getenv("LTN_SHARED_PREDICATES", "on").strip().lower() not in (
    "off", "0", "false", "no")
SHARED_HIDDEN = int(os.getenv("LTN_SHARED_HIDDEN", "256"))
PRED_EMB_DIM = int(os.getenv("LTN_PRED_EMB_DIM", "64"))
# F5: entity features. kge = step-10 KG embeddings (RotatE); text = sentence
# vectors of the concept labels (bge-small, data/concept_embeddings.joblib);
# both = the two side by side. The entity ids stay those of step 10.
ENTITY_FEATURES = os.getenv("LTN_ENTITY_FEATURES", "kge").strip().lower()
# F6: decoupled weight decay (AdamW) on the trainable networks; 0 = plain Adam
# as in rounds 0-2.
WEIGHT_DECAY = float(os.getenv("LTN_WEIGHT_DECAY", "0"))
# F6: extra checkpoints, each at the best epoch of one validation part (the
# main checkpoint is chosen on their mean). The parts peak at different epochs
# (axiom instance AUC around epoch 10, relational AUC at 100), so one
# checkpoint cannot serve both. Comma-separated suffixes from PART_CHECKPOINT_KEYS,
# or "off".
PART_CHECKPOINT_KEYS = {"instance": "axiom_instance_auc", "relational": "relational_auc"}
PART_CHECKPOINTS = [s.strip() for s in os.getenv("LTN_PART_CHECKPOINTS", "instance").lower().split(",")
                    if s.strip() and s.strip() not in ("off", "0", "false", "no", "none")]

AXIOM_SOURCES = [
    ("equivalence_fol_axioms_for_predicates.joblib", "list"),
    ("equivalence_fol_axioms_for_objects_and_attributes.joblib", "list"),
    ("negative_axioms_with_general_objects_and_attributes.joblib", "df:unique_axioms"),
    ("negative_axioms_with_predicates.joblib", "df:negative_fol_axioms"),
    ("negative_axioms_with_predicates_antonyms.joblib", "df:negative_fol_axioms"),
    ("hypernyms_fol_axioms.joblib", "df:FOL_axioms_list"),
    ("hypernyms_fol_axioms2.joblib", "df:FOL_axioms_list"),
    ("positive_domain_fol_axioms.joblib", "df:axiom"),
    ("positive_range_fol_axioms.joblib", "df:axiom"),
    ("negative_domain_fol_axioms.joblib", "df:axiom"),
    ("negative_range_fol_axioms.joblib", "df:axiom"),
    ("positive_domain_using_capable_of_fol_axioms.joblib", "df:axiom"),
    ("negative_domain_using_not_capable_of_fol_axioms.joblib", "df:axiom"),
]

POSITIVE_TYPES = {"IsA", "Synonym", "PositiveDomain", "PositiveRange"}
NEGATIVE_TYPES = {"Disjoint", "NegativeDomain", "NegativeRange"}


# ── Axiom parsing ────────────────────────────────────────────────────────────
_QUANT_RE = re.compile(r"^\s*(?:∀\s*\w+(?:\s*,\s*\w+)*\s*)+")
# An atom: optional negation, a predicate name (anything but whitespace,
# parentheses and connectives), and an argument list "(x)", "(x, y)", "(x,y)".
_ATOM_RE = re.compile(r"(¬\s*)?([^\s()¬∨∧↔→]+)\(\s*(\w+)\s*(?:,\s*(\w+)\s*)?\)")


def _strip_outer_parens(s):
    s = s.strip()
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        for i, ch in enumerate(s):
            depth += ch == "("
            depth -= ch == ")"
            if depth == 0 and i < len(s) - 1:
                return s  # the first "(" closes before the end: not a wrapper
        s = s[1:-1].strip()
    return s


def concept_name(name):
    """
    Readable concept label. ConceptNet URIs are /c/<lang>/<label>[/<pos>[/…]],
    so the label is always the third segment (`/c/en/spatial_thing/n` ->
    `spatial_thing`, `/c/en/video/n/opencyc/x` -> `video`). The old parser took
    the *last* segment and turned 300+ hypernym axioms into `n → n`.
    """
    parts = [p for p in name.split("/") if p]
    if len(parts) >= 3 and parts[0] == "c":
        return parts[2].lower()
    return clean_name(name).lower()


def _atoms(s):
    """Parse a string of atoms joined by one connective kind."""
    out = []
    for neg, name, a1, a2 in _ATOM_RE.findall(s):
        args = (a1,) if not a2 else (a1, a2)
        out.append({"neg": bool(neg), "name": concept_name(name), "args": args})
    return out


def parse_axiom(text):
    """
    Parse a thesis-pipeline FOL string into a structured axiom.

    Returns a dict {relation_type, subject, objects, arity} or None when the
    string does not match a supported pattern. Concept names keep their full
    label (`/c/en/spatial_thing/n` -> `spatial_thing`), never just the last
    URI segment.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    body = _strip_outer_parens(_QUANT_RE.sub("", text.strip()))

    if "↔" in body:
        lhs, rhs = body.split("↔", 1)
        la, ra = _atoms(lhs), _atoms(rhs)
        if len(la) != 1 or len(ra) != 1 or la[0]["neg"] or ra[0]["neg"]:
            return None
        if len(la[0]["args"]) != len(ra[0]["args"]):
            return None
        return {"relation_type": "Synonym", "subject": la[0]["name"],
                "objects": [ra[0]["name"]], "arity": len(la[0]["args"])}

    if "→" in body:
        lhs, rhs = body.split("→", 1)
        la, ra = _atoms(lhs), _atoms(rhs)
        if len(la) != 1 or la[0]["neg"] or not ra:
            return None
        ant = la[0]
        if any(len(a["args"]) != 1 for a in ra):
            return None
        negs = {a["neg"] for a in ra}
        if len(negs) != 1:
            return None
        negated = negs.pop()
        if len(ra) > 1 and (("∧" in rhs) != negated or ("∨" in rhs) == negated):
            # positive consequents must be a disjunction, negated ones a conjunction
            return None
        objects = [a["name"] for a in ra]
        if len(ant["args"]) == 1:
            if negated or len(ra) != 1 or ra[0]["args"][0] != ant["args"][0]:
                return None
            return {"relation_type": "IsA", "subject": ant["name"],
                    "objects": objects, "arity": 1}
        x, y = ant["args"]
        variables = {a["args"][0] for a in ra}
        if variables == {x}:
            side = "Domain"
        elif variables == {y}:
            side = "Range"
        else:
            return None
        rel = ("Negative" if negated else "Positive") + side
        return {"relation_type": rel, "subject": ant["name"],
                "objects": objects, "arity": 2}

    if "∨" in body:
        atoms = _atoms(body)
        if len(atoms) == 2 and all(a["neg"] for a in atoms) and \
                len(atoms[0]["args"]) == len(atoms[1]["args"]):
            return {"relation_type": "Disjoint", "subject": atoms[0]["name"],
                    "objects": [atoms[1]["name"]], "arity": len(atoms[0]["args"])}
    return None


def _natural_language(p):
    s, objs, rel = p["subject"], p["objects"], p["relation_type"]
    o = objs[0]
    if rel == "IsA":
        return f"every {s} is a {o}"
    if rel == "Synonym":
        return f"{s} is equivalent to {o}"
    if rel == "Disjoint":
        return f"nothing is both {s} and {o}"
    if rel == "PositiveDomain":
        return f"the subject of '{s}' is one of: {', '.join(objs)}"
    if rel == "PositiveRange":
        return f"the object of '{s}' is one of: {', '.join(objs)}"
    if rel == "NegativeDomain":
        return f"the subject of '{s}' is none of: {', '.join(objs)}"
    if rel == "NegativeRange":
        return f"the object of '{s}' is none of: {', '.join(objs)}"
    return f"{s} relates to {o}"


def _flatten(data, method):
    if method == "list":
        items = data if isinstance(data, list) else list(data)
    elif method.startswith("df:"):
        col = method.split(":", 1)[1]
        items = []
        for item in data[col].dropna().tolist():
            if isinstance(item, (list, tuple, np.ndarray)):
                items.extend(item)
            else:
                items.append(item)
    else:
        items = []
    return [t for t in items if isinstance(t, str) and t.strip()]


def _allocate(sizes, budget):
    """Water-filling: split `budget` as evenly as possible across sources."""
    alloc = {k: 0 for k in sizes}
    remaining = budget
    open_keys = [k for k, n in sizes.items() if n > 0]
    while remaining > 0 and open_keys:
        share = max(1, remaining // len(open_keys))
        for k in list(open_keys):
            take = min(share, sizes[k] - alloc[k], remaining)
            alloc[k] += take
            remaining -= take
            if alloc[k] >= sizes[k]:
                open_keys.remove(k)
            if remaining <= 0:
                break
    return alloc


def _load_axiom_files():
    """{file name: axiom strings} for every step-8 file in AXIOM_SOURCES."""
    per_file = {}
    for fname, method in AXIOM_SOURCES:
        p = JOBLIB_DIR / fname
        if not p.exists():
            console.print(f"  [yellow]{fname} not found — skipping[/yellow]")
            continue
        try:
            per_file[fname] = _flatten(joblib.load(p), method)
        except Exception as e:
            console.print(f"  [yellow]{fname} failed: {e}[/yellow]")
    return per_file


def _axiom_record(axiom_id, fname, ax):
    """One axiom string parsed into the unified axioms JSON format."""
    parsed = parse_axiom(ax)
    if parsed is None:
        status = "unparsed"
        parsed = {"relation_type": "Unknown", "subject": "unknown",
                  "objects": ["unknown"], "arity": 1}
    elif parsed["subject"] in parsed["objects"]:
        status = "tautology"
    else:
        status = "valid"
    return {
        "axiom_id": axiom_id,
        "ltn_formula": ax,
        "natural_language": _natural_language(parsed) if status != "unparsed" else ax,
        "source": "thesis_pipeline",
        "source_file": fname,
        "validation_status": status,
        "confidence": 0.85,
        "relation_type": parsed["relation_type"],
        "subject": parsed["subject"],
        "object": parsed["objects"][0],
        "objects": parsed["objects"],
        "arity": parsed["arity"],
    }


# ── Step A: Load pipeline-generated axioms ──────────────────────────────────
def load_pipeline_axioms():
    """
    Load pre-generated FOL axiom .joblib files from pipeline step 8, sample a
    stratified, seeded subset and parse it into the unified axioms JSON format.
    Unparseable strings and tautologies are kept in the file for transparency
    but flagged via `validation_status` so they never reach training.
    """
    console.print("\n[bold]Step A: Loading pipeline-generated axioms[/bold]")
    console.print(f"  [dim]Budget: {MAX_AXIOMS} axioms, stratified across files "
                  f"(set LTN_MAX_AXIOMS to change)[/dim]")

    out_path = AXIOM_DIR / "axioms_thesis_pipeline.json"

    per_file = _load_axiom_files()

    if not any(per_file.values()):
        console.print("  [yellow]No pipeline axiom files found — skipping[/yellow]")
        return False

    alloc = _allocate({k: len(v) for k, v in per_file.items()}, MAX_AXIOMS)
    rng = random.Random(SPLIT_SEED)
    sampled = []
    for fname, texts in per_file.items():
        k = alloc.get(fname, 0)
        if k >= len(texts):
            chosen = texts
        else:
            idx = sorted(rng.sample(range(len(texts)), k))
            chosen = [texts[i] for i in idx]
        sampled.extend((fname, t) for t in chosen)
        console.print(f"  [green]{fname}: {len(chosen)} / {len(texts)} axioms[/green]")

    thesis_axioms = [_axiom_record(f"thesis_{i:05d}", fname, ax)
                     for i, (fname, ax) in enumerate(sampled)]
    n_bad = sum(a["validation_status"] != "valid" for a in thesis_axioms)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(thesis_axioms, f, indent=2, ensure_ascii=False)
    console.print(f"  [green]{len(thesis_axioms)} thesis axioms → {out_path.name}[/green]"
                  f"  [dim]({n_bad} unparsed/tautological, excluded from training)[/dim]")
    return True


# ── Step B: Filter + train/test split ───────────────────────────────────────
def combine_axioms():
    """
    Keep well-formed axioms and assign a seeded train/test split.

    Only thesis-pipeline axioms exist; there is no LLM axiom source in this
    repository. Axioms flagged `unparsed`/`tautology` are dropped.
    """
    console.print("\n[bold]Step B: Filtering axioms + train/test split[/bold]")

    all_axioms = []
    thesis_path = AXIOM_DIR / "axioms_thesis_pipeline.json"
    if thesis_path.exists():
        with open(thesis_path, encoding="utf-8") as f:
            thesis = json.load(f)
        kept = [a for a in thesis if a.get("validation_status", "valid") == "valid"]
        all_axioms.extend(kept)
        console.print(f"  Thesis axioms: {len(thesis):,}  (kept {len(kept):,})")
    else:
        console.print("  [yellow]No thesis axioms found — training with empty set[/yellow]")

    # Stratified by relation type, plus held-out concepts (src/splits.py).
    from src import splits

    heldout = splits.choose_heldout_concepts(all_axioms, HELDOUT_CONCEPT_FRACTION, SPLIT_SEED)
    notes = splits.stratified_split(all_axioms, TEST_FRACTION, VAL_FRACTION, SPLIT_SEED,
                                    min_per_type=MIN_PER_TYPE, heldout_concepts=heldout,
                                    concept_split=CONCEPT_SPLIT)
    excluded = splits.excluded_pairs(all_axioms)
    meta = {"split_seed": SPLIT_SEED, "test_fraction": TEST_FRACTION,
            "val_fraction": VAL_FRACTION, "min_per_type": MIN_PER_TYPE,
            "too_few_to_split": notes, "concept_split": CONCEPT_SPLIT,
            "heldout_concept_fraction": HELDOUT_CONCEPT_FRACTION,
            "heldout_concepts": sorted(heldout),
            "n_excluded_kge_pairs": len(excluded),
            "excluded_pairs_hash": splits.pairs_hash(excluded)}

    combined_path = combined_axioms_path()
    with open(combined_path, "w", encoding="utf-8") as f:
        json.dump(all_axioms, f, indent=2, ensure_ascii=False)
    with open(AXIOM_DIR / "split_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    counts = {k: sum(a.get("split") == k for a in all_axioms)
              for k in ("train", "val", "test", "concept_test")}
    console.print(f"  [green]Combined: {len(all_axioms):,} (train {counts['train']:,}, "
                  f"validation {counts['val']:,}, test {counts['test']:,}"
                  + (f", concept test {counts['concept_test']:,}" if CONCEPT_SPLIT else "")
                  + f") → {combined_path.name}[/green]")
    console.print(f"  Stratified by relation type (split seed {SPLIT_SEED}); "
                  f"{len(heldout)} held-out concepts; {len(excluded):,} concept pairs kept "
                  f"out of the KG embeddings"
                  + (f"; too few to split: {', '.join(notes)}" if notes else ""))
    return all_axioms


def _axiom_key(ax):
    objs = ax.get("objects") or [ax.get("object", "")]
    return (ax.get("relation_type"), ax.get("arity", 1), KGLTNModel._norm(ax.get("subject", "")),
            tuple(sorted(KGLTNModel._norm(o) for o in objs)))


def _concept_pairs(ax):
    """Unordered (subject, object) concept pairs of an axiom."""
    from src import splits

    cs = splits.axiom_concepts(ax)
    return {frozenset((cs[0], o)) for o in cs[1:] if o != cs[0]} if cs else set()


def _blocked_pairs(base_axioms):
    """Concept pairs a train-only axiom must not state: those of validation /
    test axioms (and held-out concepts) and of their corrupted controls."""
    from src import splits
    from scripts.evaluate import corrupt_axioms

    blocked = splits.excluded_pairs(base_axioms)
    held_ids = {a["axiom_id"] for a in base_axioms
                if a.get("split") in ("val", "test", "concept_test")}
    for c in corrupt_axioms(base_axioms):
        if c["corrupted_from"] in held_ids:
            blocked |= _concept_pairs(c)
    return blocked


DR_TYPES = {"subject": "PositiveDomain", "object": "PositiveRange"}


def llm_dr_axioms(rows, base_axioms, mode, heldout_concepts=()):
    """
    Domain/range TRAIN axioms from the rows of scripts/llm_axioms.py
    (results.json): one axiom per relation and side, r(x, y) → C1(x) ∨ … ∨ Ck(x)
    (Range: of y), over the LLM classes (`term`) that
      * pass every check (`keep_all`), for llm_kept / both, or are merely
        mapped to a concept, for llm_all;
      * are not a held-out concept and do not share a concept pair with a
        validation/test axiom or one of their controls (as for the F6 extras);
    and only for a relation and side that has no validation/test thesis
    axiom, so the held-out domain/range axioms stay as unseen as in the thesis
    run. Returns (axioms, {reason: count}).
    """
    norm = KGLTNModel._norm
    if mode not in DR_AXIOM_MODES or mode == "thesis":
        raise ValueError(f"LTN_DR_AXIOMS must be one of {', '.join(DR_AXIOM_MODES)}; "
                         f"llm_dr_axioms needs an LLM mode, got {mode!r}")
    held_sides = {(norm(a.get("subject", "")), a["relation_type"]) for a in base_axioms
                  if a.get("relation_type") in DR_TYPES.values()
                  and a.get("split") in ("val", "test", "concept_test")}
    blocked = _blocked_pairs(base_axioms)
    heldout = {norm(c) for c in heldout_concepts}
    stats = Counter()
    classes = {}
    for r in rows:
        stats["proposals"] += 1
        term = r.get("term")
        if not term:
            stats["unmapped"] += 1
            continue
        if mode != "llm_all" and not r.get("keep_all"):
            stats["rejected by the checks"] += 1
            continue
        rel, term, rtype = norm(r["rel"]), norm(term), DR_TYPES[r["side"]]
        if (rel, rtype) in held_sides:
            stats["relation side held out"] += 1
            continue
        if rel in heldout or term in heldout:
            stats["held-out concept"] += 1
            continue
        if frozenset((rel, term)) in blocked:
            stats["validation/test or control pair"] += 1
            continue
        objs = classes.setdefault((rel, rtype), [])
        if term in objs or term == rel:
            stats["duplicate"] += 1
            continue
        objs.append(term)
    out = []
    for i, ((rel, rtype), objs) in enumerate(sorted(classes.items())):
        var = "x" if rtype == "PositiveDomain" else "y"
        out.append({
            "axiom_id": f"llm_dr_{i:05d}",
            "ltn_formula": f"{rel}(x, y) → " + " ∨ ".join(f"{o}({var})" for o in objs),
            "natural_language": _natural_language({"relation_type": rtype, "subject": rel,
                                                   "objects": objs}),
            "source": f"llm_{mode}", "source_file": str(LLM_AXIOMS_FILE.name),
            "validation_status": "valid", "confidence": 0.85,
            "relation_type": rtype, "subject": rel, "object": objs[0], "objects": objs,
            "arity": 2, "split": "train", "heldout_concept": False, "llm": True,
        })
    stats["classes"] = sum(len(o) for o in classes.values())
    stats["axioms"] = len(out)
    return out, dict(stats)


def apply_dr_axioms(axioms, mode=None, rows=None):
    """
    Step B3 (LTN_DR_AXIOMS): replace or extend the positive domain/range TRAIN
    axioms with LLM-proposed ones. Replaced thesis axioms get split "unused":
    they keep their predicates (so evaluation can still score their classes)
    but are never trained on. Returns the new axiom list.
    """
    mode = DR_AXIOMS if mode is None else mode
    if mode not in DR_AXIOM_MODES:
        raise ValueError(f"LTN_DR_AXIOMS must be one of {', '.join(DR_AXIOM_MODES)}, got {mode!r}")
    if mode == "thesis":
        return axioms
    console.print(f"\n[bold]Step B3: Domain/range train axioms from the LLM ({mode})[/bold]")
    if rows is None:
        if not LLM_AXIOMS_FILE.exists():
            raise FileNotFoundError(f"{LLM_AXIOMS_FILE} not found: run scripts/llm_axioms.py "
                                    "first, or set LTN_LLM_AXIOMS_FILE")
        rows = json.loads(LLM_AXIOMS_FILE.read_text(encoding="utf-8"))["rows"]
    meta_path = AXIOM_DIR / "split_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    heldout = meta.get("heldout_concepts", []) if CONCEPT_SPLIT else []
    llm, stats = llm_dr_axioms(rows, axioms, "llm_kept" if mode == "both" else mode, heldout)
    out, n_unused = [], 0
    for a in axioms:
        if mode != "both" and a.get("relation_type") in DR_TYPES.values() \
                and a.get("split", "train") == "train":
            a = dict(a, split="unused")
            n_unused += 1
        out.append(a)
    out += llm
    path = AXIOM_DIR / (f"axioms_dr_{mode}_{RUN_NAME}.json" if RUN_NAME else f"axioms_dr_{mode}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"mode": mode, "source": str(LLM_AXIOMS_FILE), "stats": stats,
                   "n_thesis_train_replaced": n_unused, "axioms": llm}, f, indent=2, ensure_ascii=False)
    console.print(f"  [green]{len(llm):,} LLM domain/range axioms ({stats.get('classes', 0):,} classes)"
                  f" → {path.name}[/green]; thesis train domain/range axioms "
                  + (f"replaced: {n_unused:,}" if n_unused else "kept"))
    console.print("  [dim]Left out: " + ", ".join(
        f"{k} {v:,}" for k, v in sorted(stats.items())
        if k not in ("proposals", "classes", "axioms")) + "[/dim]")
    return out


def extra_train_axioms(base_axioms, n=None, per_file=None, entity_to_id=None,
                       heldout_concepts=None, seed=None, types=None):
    """
    F6 axiom budget: up to `n` extra TRAIN axioms (-1 = all eligible) from the
    step-8 axioms that are not in `base_axioms` (the split axioms of step B).

    A candidate is left out when it
      * does not parse or is a tautology;
      * mentions a held-out concept (so the concept split stays clean);
      * shares a concept pair with a validation/test axiom (the pairs step 10
        keeps out of the KG embeddings), or with a corrupted control of one
        (a train axiom must not state, or deny, a control's exact pair);
      * duplicates a base axiom;
      * is not grounded (F4a), when `entity_to_id` is given;
      * has a relation type outside `types` (LTN_EXTRA_AXIOM_TYPES; empty = all).
    The budget is split evenly across files (`_allocate`) with a seeded sample.
    Returns (axioms with split "train" and extra=True, {reason: count}).
    """
    from src import splits
    from scripts.evaluate import corrupt_axioms

    n = EXTRA_TRAIN_AXIOMS if n is None else n
    if n == 0:
        return [], {}
    per_file = _load_axiom_files() if per_file is None else per_file
    seed = SPLIT_SEED if seed is None else seed
    if heldout_concepts is None:
        meta_path = AXIOM_DIR / "split_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        heldout_concepts = meta.get("heldout_concepts", [])
    heldout = set(heldout_concepts)
    types = EXTRA_AXIOM_TYPES if types is None else types
    allowed = {t.lower() for t in types}

    pairs = _concept_pairs
    blocked = _blocked_pairs(base_axioms)
    used = {a.get("ltn_formula") for a in base_axioms}
    known = {_axiom_key(a) for a in base_axioms}

    stats = Counter()
    pools = {}
    for fname, texts in per_file.items():
        ok = []
        for text in dict.fromkeys(texts):
            if text in used:
                continue
            ax = _axiom_record("", fname, text)
            if ax["validation_status"] != "valid":
                stats["unparsed or tautology"] += 1
                continue
            if allowed and str(ax["relation_type"]).lower() not in allowed:
                stats["other relation type"] += 1
                continue
            if heldout & set(splits.axiom_concepts(ax)):
                stats["held-out concept"] += 1
                continue
            if pairs(ax) & blocked:
                stats["validation/test or control pair"] += 1
                continue
            key = _axiom_key(ax)
            if key in known:
                stats["duplicate"] += 1
                continue
            if entity_to_id is not None:
                kept, _ = ground_filter([ax], entity_to_id)
                if not kept:
                    stats["ungrounded"] += 1
                    continue
                ax = kept[0]
            known.add(key)
            ok.append(ax)
        pools[fname] = ok

    available = sum(len(v) for v in pools.values())
    alloc = _allocate({k: len(v) for k, v in pools.items()}, available if n < 0 else n)
    rng = random.Random(seed + 1)
    out = []
    for fname, ok in pools.items():
        k = alloc.get(fname, 0)
        out.extend(ok if k >= len(ok) else [ok[i] for i in sorted(rng.sample(range(len(ok)), k))])
    for i, ax in enumerate(out):
        ax.update(axiom_id=f"extra_{i:06d}", split="train", extra=True, heldout_concept=False)
    stats["eligible"] = available
    stats["chosen"] = len(out)
    return out, dict(stats)


def add_extra_train_axioms(axioms):
    """Step B2: the extra train axioms of LTN_EXTRA_TRAIN_AXIOMS (saved for transparency)."""
    if EXTRA_TRAIN_AXIOMS == 0:
        return []
    console.print("\n[bold]Step B2: Extra train axioms (F6 axiom budget)[/bold]")
    if EXTRA_AXIOM_TYPES:
        console.print(f"  Relation types: {', '.join(EXTRA_AXIOM_TYPES)} (LTN_EXTRA_AXIOM_TYPES)")
    map_path = EMB_DIR / "pykeen_entity_map.json"
    e2i = None
    if REQUIRE_GROUNDED and map_path.exists():
        with open(map_path) as f:
            e2i = json.load(f)
    extras, stats = extra_train_axioms(axioms, entity_to_id=e2i)
    out_path = AXIOM_DIR / "axioms_extra_train.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"requested": EXTRA_TRAIN_AXIOMS, "types": list(EXTRA_AXIOM_TYPES) or "all",
                   "stats": stats, "axioms": extras},
                  f, indent=2, ensure_ascii=False)
    by_type = Counter(a["relation_type"] for a in extras)
    console.print(f"  [green]{len(extras):,} extra train axioms → {out_path.name}[/green] "
                  f"({', '.join(f'{k} {v:,}' for k, v in sorted(by_type.items()))})")
    console.print("  [dim]Left out: " + ", ".join(
        f"{k} {v:,}" for k, v in sorted(stats.items()) if k not in ("eligible", "chosen"))
        + f"; eligible {stats.get('eligible', 0):,}. Test/validation axioms and controls "
          "unchanged.[/dim]")
    return extras


def axiom_batches(n, batch, rng):
    """
    Endless batches of indices into `n` extra axioms: shuffled passes, each
    axiom once per pass, carried over from one epoch to the next. A batch at
    the end of a pass is completed from the next pass.
    """
    order, pos = [], 0
    take = min(batch, n)
    while True:
        out = []
        while len(out) < take:
            if pos >= len(order):
                order = list(range(n))
                rng.shuffle(order)
                pos = 0
            seg = order[pos:pos + take - len(out)]
            pos += len(seg)
            out.extend(seg)
        yield out


def combined_axioms_path():
    """The concept-split experiment writes its own file, so it never
    overwrites the main split used by step 12 and the demo."""
    return AXIOM_DIR / ("axioms_combined_concept_split.json" if CONCEPT_SPLIT
                        else "axioms_combined.json")


# ── LTN Model ─────────────────────────────────────────────────────────────
class PredicateNet(nn.Module):
    def __init__(self, dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class RelationNet(nn.Module):
    def __init__(self, dim, hidden=128):
        super().__init__()
        # Use [x; y; x-y] as features for binary relations
        self.net = nn.Sequential(
            nn.Linear(dim * 3, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x, y):
        features = torch.cat([x, y, x - y], dim=-1)
        return self.net(features).squeeze(-1)


class _SharedNet(nn.Module):
    """
    Base of the F3 shared networks. Predicate i has the vector
        q_i = W · kg(i) + r_i
    kg(i) = frozen KG embedding of the predicate's concept (zero if it has no
    entity), W a learned projection, r_i a learned residual (small for
    grounded predicates, so similar concepts start with similar predicates).
    """

    def __init__(self, dim, n, pdim):
        super().__init__()
        self.register_buffer("kg_ids", torch.full((n,), -1, dtype=torch.long))
        self.residual = nn.Embedding(n, pdim)
        nn.init.normal_(self.residual.weight, std=0.1)
        self.kg_proj = nn.Linear(dim, pdim, bias=False)
        self.__dict__["_kg"] = None   # frozen entity embeddings, not a submodule

    def set_kg(self, embedding, kg_ids=None):
        self.__dict__["_kg"] = embedding
        if kg_ids is not None:
            ids = torch.as_tensor(kg_ids, dtype=torch.long)
            self.kg_ids.copy_(ids)
            with torch.no_grad():
                grounded = ids >= 0
                self.residual.weight[grounded] *= 0.1

    def pred_vec(self, i):
        q = self.residual.weight[i]
        kid = int(self.kg_ids[i])
        if kid >= 0 and self._kg is not None:
            q = q + self.kg_proj(self._kg.weight[kid])
        return q


class SharedPredicateNet(_SharedNet):
    """P_i(x) = MLP([x; q_i; (U x) ⊙ q_i]) for every unary predicate i."""

    def __init__(self, dim, n, pdim=64, hidden=256):
        super().__init__(dim, n, pdim)
        self.ent_proj = nn.Linear(dim, pdim)
        self.net = nn.Sequential(
            nn.Linear(dim + 2 * pdim, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, 1), nn.Sigmoid())

    def forward(self, x, i):
        q = self.pred_vec(i).expand(*x.shape[:-1], -1)
        return self.net(torch.cat([x, q, self.ent_proj(x) * q], dim=-1)).squeeze(-1)


class SharedRelationNet(_SharedNet):
    """R_i(x, y) = MLP([x; y; x − y; q_i; (U x) ⊙ q_i; (V y) ⊙ q_i])."""

    def __init__(self, dim, n, pdim=64, hidden=256):
        super().__init__(dim, n, pdim)
        self.subj_proj = nn.Linear(dim, pdim)
        self.obj_proj = nn.Linear(dim, pdim)
        self.net = nn.Sequential(
            nn.Linear(3 * dim + 3 * pdim, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, 1), nn.Sigmoid())

    def forward(self, x, y, i):
        q = self.pred_vec(i).expand(*x.shape[:-1], -1)
        f = torch.cat([x, y, x - y, q, self.subj_proj(x) * q, self.obj_proj(y) * q], dim=-1)
        return self.net(f).squeeze(-1)


class PredicateView(nn.Module):
    """
    One predicate of a shared network, callable like a PredicateNet /
    RelationNet (`model.predicates[name](x)`), so the logic, LTNtorch and
    evaluation code work unchanged. Holds no parameters: the shared network is
    kept outside the module tree, so the state dict stores it only once.
    """

    def __init__(self, shared, index):
        super().__init__()
        self.__dict__["_shared"] = shared
        self.index = index

    def forward(self, *args):
        return self._shared(*args, self.index)


def forall(values, p=P_FORALL):
    """LTN universal quantifier: pMeanError, 1 - (mean((1 - v)^p))^(1/p)."""
    return 1.0 - torch.clamp(1.0 - values, min=0.0).pow(p).mean().pow(1.0 / p)


class KGLTNModel(nn.Module):
    # All attribute/method names exposed by a live Module/ModuleDict/ModuleList/
    # Sequential instance (dir(instance) includes instance attrs like `training`,
    # which dir(class) misses). Keys colliding with any of these would raise
    # "KeyError: attribute 'X' already exists" inside nn.ModuleDict.add_module.
    RESERVED_NAMES = frozenset(
        attr
        for _inst in (nn.Module(), nn.ModuleDict(), nn.ModuleList(), nn.Sequential())
        for attr in dir(_inst)
    )

    @staticmethod
    def _sanitize_name(name):
        safe = (
            name.replace("/", "_")
            .replace("-", "_")
            .replace(" ", "_")
            .replace(".", "_")
            .replace("'", "")
        )
        if safe in KGLTNModel.RESERVED_NAMES:
            safe = f"p_{safe}"
        return safe

    def __init__(self, embedding_dim, predicate_names, relation_names=None, hidden=128,
                 backend="native", shared=False, pred_emb_dim=None, shared_hidden=None):
        super().__init__()
        if backend not in LTN_BACKENDS:
            raise ValueError(f"backend must be one of {LTN_BACKENDS}")
        self.embedding_dim = embedding_dim
        self.hidden = hidden
        self.backend = backend
        self.entity_embeddings = None
        self.entity_to_id = {}
        self.shared = bool(shared)
        self.predicate_names = list(predicate_names)
        self.relation_names = list(relation_names or [])
        if self.shared:
            self.pred_emb_dim = pred_emb_dim or PRED_EMB_DIM
            self.shared_hidden = shared_hidden or SHARED_HIDDEN
            self.shared_unary = SharedPredicateNet(embedding_dim, max(1, len(self.predicate_names)),
                                                   self.pred_emb_dim, self.shared_hidden)
            self.shared_binary = SharedRelationNet(embedding_dim, max(1, len(self.relation_names)),
                                                   self.pred_emb_dim, self.shared_hidden)
            self.predicates = nn.ModuleDict({self._sanitize_name(n): PredicateView(self.shared_unary, i)
                                             for i, n in enumerate(self.predicate_names)})
            self.relations = nn.ModuleDict({self._sanitize_name(n): PredicateView(self.shared_binary, i)
                                            for i, n in enumerate(self.relation_names)})
            return
        self.predicates = nn.ModuleDict(
            {
                self._sanitize_name(n): PredicateNet(embedding_dim, hidden)
                for n in predicate_names
            }
        )
        self.relations = nn.ModuleDict(
            {
                self._sanitize_name(n): RelationNet(embedding_dim, hidden)
                for n in (relation_names or [])
            }
        )

    def load_embeddings(self, embs, entity_to_id, freeze=True):
        """KG embeddings are frozen by default: letting the logic loss move
        them lets the optimiser collapse entities onto a trivially satisfying
        region instead of learning predicates."""
        self.entity_to_id = entity_to_id
        self.entity_embeddings = nn.Embedding.from_pretrained(
            torch.as_tensor(np.asarray(embs), dtype=torch.float32), freeze=freeze
        )
        if self.shared:
            # With an entity map (training) the predicate vectors are tied to
            # their concepts; without one (checkpoint) the ids come from the
            # state dict.
            for net, names in ((self.shared_unary, self.predicate_names),
                               (self.shared_binary, self.relation_names)):
                ids = None
                if entity_to_id:
                    ids = [entity_id(entity_to_id, n) for n in names] or [None]
                    ids = [-1 if v is None else v for v in ids]
                net.set_kg(self.entity_embeddings, ids)

    def _safe_pred(self, name):
        safe = self._sanitize_name(name)
        if safe in self.predicates:
            return self.predicates[safe]
        generic = self._sanitize_name("generic_object")
        if generic in self.predicates:
            return self.predicates[generic]
        return None

    def _safe_rel(self, name):
        safe = self._sanitize_name(name)
        if safe in self.relations:
            return self.relations[safe]
        return None

    @staticmethod
    def _impl(a, b):
        """Lukasiewicz implication A → B = min(1, 1 - A + B)."""
        return torch.clamp(1.0 - a + b, min=0.0, max=1.0)

    @staticmethod
    def _norm(name):
        return (name or "").lower().replace(" ", "_")

    def _binary_satisfaction(self, axiom, batch_x, batch_y):
        rel_type = axiom.get("relation_type", "")
        subj = self._norm(axiom.get("subject", ""))
        objects = [self._norm(o) for o in (axiom.get("objects") or [axiom.get("object", "")])]
        r = self._safe_rel(subj)
        if r is None:
            return torch.tensor(0.5)
        rv = r(batch_x, batch_y)
        if rel_type in ("Synonym", "Disjoint"):
            r2 = self._safe_rel(objects[0])
            if r2 is None:
                return torch.tensor(0.5)
            r2v = r2(batch_x, batch_y)
            if rel_type == "Synonym":
                return forall(1.0 - torch.abs(rv - r2v)).clamp(0.0, 1.0)
            return forall(torch.clamp(2.0 - rv - r2v, 0.0, 1.0)).clamp(0.0, 1.0)

        target = batch_x if rel_type.endswith("Domain") else batch_y
        preds = [self._safe_pred(o) for o in objects]
        preds = [p for p in preds if p is not None]
        if not preds:
            return torch.tensor(0.5)
        vals = torch.stack([p(target) for p in preds])
        if rel_type.startswith("Negative"):
            consequent = (1.0 - vals).min(dim=0).values   # ¬h1 ∧ ¬h2 ∧ … (Gödel ∧)
        else:
            consequent = vals.max(dim=0).values           # h1 ∨ h2 ∨ … (Gödel ∨)
        return forall(self._impl(rv, consequent)).clamp(0.0, 1.0)

    def axiom_satisfaction(self, axiom, batch_x, batch_y=None):
        """
        Fuzzy truth value of an axiom, universally quantified over a batch of
        entity embeddings with the pMeanError aggregator.

        Satisfaction reflects the logical operators themselves (Lukasiewicz
        implication, De Morgan for disjointness, truth-closeness for
        synonymy), NOT the axiom's prior confidence. `confidence` is used only
        as a training weight in `forward`.

        Binary axioms (`arity == 2`, i.e. predicate(x, y)) are evaluated with
        relation networks over entity pairs (batch_x[i], batch_y[i]); when no
        batch_y is given, pairs are formed by rolling batch_x.
        """
        if self.backend == "ltntorch":
            return self._ltntorch_satisfaction(axiom, batch_x, batch_y)

        rel_type = axiom.get("relation_type", "IsA")

        if axiom.get("arity", 1) == 2:
            if batch_y is None:
                batch_y = torch.roll(batch_x, shifts=1, dims=0)
            return self._binary_satisfaction(axiom, batch_x, batch_y)

        subj = self._norm(axiom.get("subject", ""))
        objects = [self._norm(o) for o in (axiom.get("objects") or [axiom.get("object", "")])]
        obj = objects[0]
        subj_p = self._safe_pred(subj)
        obj_p = self._safe_pred(obj)
        if subj_p is None or obj_p is None:
            return torch.tensor(0.5)

        sv = subj_p(batch_x)
        ov = obj_p(batch_x)

        if rel_type == "Synonym":
            # Equivalence A ↔ B = min(1, 1 − |A − B|): both directions close.
            vals = torch.clamp(1.0 - torch.abs(sv - ov), min=0.0, max=1.0)
        elif rel_type == "Disjoint":
            # ¬(A ∧ B) = ¬A ∨ ¬B = min(1, 2 − A − B) under Lukasiewicz logic.
            vals = torch.clamp(2.0 - sv - ov, min=0.0, max=1.0)
        elif rel_type == "CapableOf":
            cap_p = self._safe_pred(f"can_{obj}") or obj_p
            vals = self._impl(sv, cap_p(batch_x))
        elif rel_type == "NotCapableOf":
            vals = self._impl(sv, 1.0 - ov)
        else:
            # IsA, PartOf, AtLocation, UsedFor, HasA, Unknown: A → B
            vals = self._impl(sv, ov)

        return forall(vals).clamp(0.0, 1.0)

    def _ltntorch_satisfaction(self, axiom, batch_x, batch_y=None):
        """Same axioms, built as LTNtorch formulas (product configuration)."""
        import ltn

        ops = ltn_ops()
        Not, And, Or = ops["Not"], ops["And"], ops["Or"]
        Implies, Equiv, Forall = ops["Implies"], ops["Equiv"], ops["Forall"]
        rel_type = axiom.get("relation_type", "IsA")
        subj = self._norm(axiom.get("subject", ""))
        objects = [self._norm(o) for o in (axiom.get("objects") or [axiom.get("object", "")])]

        if axiom.get("arity", 1) == 2:
            if batch_y is None:
                batch_y = torch.roll(batch_x, shifts=1, dims=0)
            r = self._safe_rel(subj)
            if r is None:
                return torch.tensor(0.5)
            # diag() relabels x and y in place and must run BEFORE any
            # predicate is applied, otherwise the consequent H(x) keeps "x"
            # as a separate free variable and ∀ leaves it unquantified.
            x, y = ltn.diag(ltn.Variable("x", batch_x), ltn.Variable("y", batch_y))
            R = ltn.Predicate(r)
            if rel_type in ("Synonym", "Disjoint"):
                r2 = self._safe_rel(objects[0])
                if r2 is None:
                    return torch.tensor(0.5)
                R2 = ltn.Predicate(r2)
                body = (Equiv(R(x, y), R2(x, y)) if rel_type == "Synonym"
                        else Not(And(R(x, y), R2(x, y))))
                return Forall(ltn.diag(x, y), body).value
            var = x if rel_type.endswith("Domain") else y
            preds = [ltn.Predicate(p) for p in (self._safe_pred(o) for o in objects) if p is not None]
            if not preds:
                return torch.tensor(0.5)
            if rel_type.startswith("Negative"):
                cons = Not(preds[0](var))
                for P in preds[1:]:
                    cons = And(cons, Not(P(var)))
            else:
                cons = preds[0](var)
                for P in preds[1:]:
                    cons = Or(cons, P(var))
            return Forall(ltn.diag(x, y), Implies(R(x, y), cons)).value

        subj_p, obj_p = self._safe_pred(subj), self._safe_pred(objects[0])
        if subj_p is None or obj_p is None:
            return torch.tensor(0.5)
        x = ltn.Variable("x", batch_x)
        S, O = ltn.Predicate(subj_p), ltn.Predicate(obj_p)
        if rel_type == "Synonym":
            body = Equiv(S(x), O(x))
        elif rel_type == "Disjoint":
            body = Not(And(S(x), O(x)))
        elif rel_type == "CapableOf":
            C = ltn.Predicate(self._safe_pred(f"can_{objects[0]}") or obj_p)
            body = Implies(S(x), C(x))
        elif rel_type == "NotCapableOf":
            body = Implies(S(x), Not(O(x)))
        else:
            body = Implies(S(x), O(x))
        return Forall(x, body).value

    def fact_satisfaction(self, facts):
        """
        Truth of grounding facts: mean of 1 - |P(e) - target|, weighted.

        `facts` is a list of (predicate_name, entity_id, target, weight).
        Facts are grouped by predicate so each network runs once per call.
        """
        if not facts or self.entity_embeddings is None:
            return torch.tensor(0.0)
        if self.backend == "ltntorch":
            return self._ltntorch_fact_satisfaction(facts)
        groups = {}
        for name, eid, tgt, w in facts:
            groups.setdefault(name, []).append((eid, tgt, w))
        total = torch.tensor(0.0)
        wsum = 0.0
        for name, rows in groups.items():
            p = self.predicates[self._sanitize_name(name)] \
                if self._sanitize_name(name) in self.predicates else None
            if p is None:
                continue
            idx = torch.tensor([r[0] for r in rows], dtype=torch.long)
            tgt = torch.tensor([r[1] for r in rows], dtype=torch.float32)
            w = torch.tensor([r[2] for r in rows], dtype=torch.float32)
            out = p(self.entity_embeddings(idx))
            total = total + (w * (1.0 - torch.abs(out - tgt))).sum()
            wsum += float(w.sum())
        return total / max(wsum, 1e-6)

    def _fact_truths(self, facts):
        """Truth of each fact: P(e) for positives, 1 - P(e) (¬P) for negatives."""
        groups = {}
        for i, (name, eid, tgt, w) in enumerate(facts):
            groups.setdefault(name, []).append((i, eid, tgt))
        truths = torch.zeros(len(facts))
        keep = torch.zeros(len(facts), dtype=torch.bool)
        for name, rows in groups.items():
            safe = self._sanitize_name(name)
            if safe not in self.predicates:
                continue
            pos = torch.tensor([r[0] for r in rows], dtype=torch.long)
            idx = torch.tensor([r[1] for r in rows], dtype=torch.long)
            tgt = torch.tensor([r[2] for r in rows], dtype=torch.float32)
            out = self.predicates[safe](self.entity_embeddings(idx))
            truths = truths.index_put((pos,), tgt * out + (1.0 - tgt) * (1.0 - out))
            keep[pos] = True
        return truths, keep

    def _ltntorch_fact_satisfaction(self, facts):
        """
        LTN-style labelled examples: ∀ over positives P(e), ∀ over curated
        negatives ¬P(e), ∀ over sampled negatives — combined with SatAgg, so
        the many random negatives cannot swamp the few positives.
        """
        ops = ltn_ops()
        truths, keep = self._fact_truths(facts)
        sets = []
        for sel in (
            [f[2] == 1.0 for f in facts],
            [f[2] == 0.0 and f[3] >= 1.0 for f in facts],
            [f[2] == 0.0 and f[3] < 1.0 for f in facts],
        ):
            m = torch.tensor(sel) & keep
            if m.any():
                sets.append(ops["AggForall"](truths[m], dim=0))
        return ops["SatAgg"](*sets) if sets else torch.tensor(0.0)

    def relation_truths(self, rel_facts):
        """
        Truth value R(s, o) of each relational fact
        (rel, subject_id, object_id, target, weight); NaN where the relation
        has no network. Returns (truths, keep_mask).
        """
        truths = torch.zeros(len(rel_facts))
        keep = torch.zeros(len(rel_facts), dtype=torch.bool)
        groups = {}
        for i, (rel, si, oi, _t, _w) in enumerate(rel_facts):
            groups.setdefault(rel, []).append((i, si, oi))
        for rel, rows in groups.items():
            net = self._safe_rel(rel)
            if net is None:
                continue
            pos = torch.tensor([r[0] for r in rows], dtype=torch.long)
            s = self.entity_embeddings(torch.tensor([r[1] for r in rows], dtype=torch.long))
            o = self.entity_embeddings(torch.tensor([r[2] for r in rows], dtype=torch.long))
            truths = truths.index_put((pos,), net(s, o))
            keep[pos] = True
        return truths, keep

    def relation_fact_satisfaction(self, rel_facts):
        """
        Satisfaction of relational facts: R(s, o) for observed triples, ¬R(s, o)
        for corrupted ones. Native backend: weighted mean of fact truths;
        LTNtorch: ∀ over positives and ∀ over negatives, combined with SatAgg.
        """
        if not rel_facts or self.entity_embeddings is None:
            return None
        out, keep = self.relation_truths(rel_facts)
        tgt = torch.tensor([f[3] for f in rel_facts], dtype=torch.float32)
        w = torch.tensor([f[4] for f in rel_facts], dtype=torch.float32)
        truth = tgt * out + (1.0 - tgt) * (1.0 - out)
        if not keep.any():
            return None
        if self.backend == "ltntorch":
            ops = ltn_ops()
            sets = [ops["AggForall"](truth[m & keep], dim=0)
                    for m in (tgt == 1.0, tgt == 0.0) if (m & keep).any()]
            return ops["SatAgg"](*sets)
        return (w[keep] * truth[keep]).sum() / w[keep].sum().clamp_min(1e-6)

    def forward(self, batch, axioms, facts=None, rel_facts=None, pairs=None):
        """
        `pairs` = {relation: (subject_embs, object_embs)}: observed training
        pairs added to the ∀ batch of that relation's domain/range axioms, so
        their consequent is checked on real subject-object pairs and not only
        on random ones.
        """
        sats = {}
        total = torch.tensor(0.0)
        weight_total = 0.0
        roll = torch.roll(batch, shifts=1, dims=0)

        # With AXIOM_WEIGHT = 0 (facts-only baseline) the axioms are scored
        # for logging only: no gradient flows through them.
        use_axioms = AXIOM_WEIGHT > 0
        with torch.set_grad_enabled(use_axioms and torch.is_grad_enabled()):
            for ax in axioms:
                extra = pairs.get(self._norm(ax.get("subject", ""))) if (
                    pairs and ax.get("arity", 1) == 2) else None
                if extra is not None:
                    s = self.axiom_satisfaction(ax, torch.cat([batch, extra[0]]),
                                                torch.cat([roll, extra[1]]))
                else:
                    s = self.axiom_satisfaction(ax, batch)
                sats[ax["axiom_id"]] = s
                # Confidence only weights how much an axiom contributes to the
                # training loss — it is never multiplied into the truth value.
                w = float(ax.get("confidence", 0.8))
                total = total + w * s
                weight_total += w

            mean_sat = total / max(weight_total, 1e-6)
            if self.backend == "ltntorch" and sats:
                # LTN aggregates closed formulas with SatAgg (pMeanError) rather
                # than a confidence-weighted mean.
                mean_sat = ltn_ops()["SatAgg"](*sats.values())
        terms = [(AXIOM_WEIGHT, mean_sat)] if use_axioms else []
        fact_sat = self.fact_satisfaction(facts) if facts else None
        if fact_sat is not None:
            terms.append((FACT_WEIGHT, fact_sat))
        rel_sat = self.relation_fact_satisfaction(rel_facts) if rel_facts else None
        if rel_sat is not None:
            terms.append((FACT_WEIGHT, rel_sat))
        if terms:
            combined = sum(w * v for w, v in terms) / sum(w for w, _ in terms)
        else:  # no axioms in the loss and no facts: nothing to optimise
            combined = torch.tensor(0.0)
        return {"loss": 1.0 - combined, "mean_satisfaction": mean_sat,
                "fact_satisfaction": fact_sat, "relation_fact_satisfaction": rel_sat,
                "sats": sats}


# ── Helpers shared with evaluate.py / demo.py ───────────────────────────────
def predicate_vocab(axioms):
    """Unary predicate names and binary relation names used by the axioms."""
    unary, binary = set(), set()
    for ax in axioms:
        subj = KGLTNModel._norm(ax.get("subject", ""))
        objects = [KGLTNModel._norm(o) for o in (ax.get("objects") or [ax.get("object", "")])]
        rel = ax.get("relation_type", "")
        if ax.get("arity", 1) == 2:
            if subj:
                binary.add(subj)
            if rel in ("Synonym", "Disjoint"):
                binary.update(o for o in objects if o)
            else:
                unary.update(o for o in objects if o)
        else:
            if subj:
                unary.add(subj)
            unary.update(o for o in objects if o)
            if rel == "CapableOf" and objects and objects[0]:
                unary.add(f"can_{objects[0]}")
    unary = sorted(p for p in unary if len(p) > 1)
    binary = sorted(p for p in binary if len(p) > 1)
    return unary, binary


def text_entity_features(entity_to_id, n, vectors=None):
    """
    Sentence vectors of the entities' labels (`/c/en/ice_cream` -> `ice_cream`),
    one row per KG entity id. `vectors` = {label: vector}; by default the
    concept embeddings of steps 2-8 (`config.SENTENCE_EMBEDDINGS_JOBLIB`).
    Entities without a vector get a zero row. Returns (matrix, n_missing).
    """
    from src.kg_filters import concept_term

    if vectors is None:
        vectors = joblib.load(config.SENTENCE_EMBEDDINGS_JOBLIB)
    dim = len(next(iter(vectors.values())))
    out = np.zeros((n, dim), dtype=np.float32)
    missing = 0
    for uri, i in entity_to_id.items():
        v = vectors.get(concept_term(uri) or str(uri).lower())
        if v is None:
            missing += 1
        else:
            out[i] = np.asarray(v, dtype=np.float32)
    return out, missing


def entity_features(kge, entity_to_id, mode=None, text=None):
    """
    Entity feature matrix for `LTN_ENTITY_FEATURES` (F5): `kge` returns the KG
    embeddings unchanged; `text` the label vectors; `both` the two
    concatenated. Text vectors are centred and rescaled to the overall
    standard deviation of the KG embeddings, so the networks see inputs on the
    same scale in every mode (bge vectors are unit-length and anisotropic:
    column std about 0.03 against 0.43 for RotatE).
    """
    mode = (mode or ENTITY_FEATURES).strip().lower()
    if mode not in ("kge", "text", "both"):
        raise ValueError("LTN_ENTITY_FEATURES must be kge, text or both")
    kge = np.asarray(kge, dtype=np.float32)
    if mode == "kge":
        return kge
    if text is None:
        text, missing = text_entity_features(entity_to_id, kge.shape[0])
        if missing:
            console.print(f"  [yellow]{missing} entities have no text vector (zero row)[/yellow]")
    t = np.asarray(text, dtype=np.float32)
    t = t - t.mean(axis=0, keepdims=True)
    t = t * (float(kge.std()) / (float(t.std()) + 1e-12))
    return t if mode == "text" else np.concatenate([kge, t], axis=1)


def entity_id(entity_to_id, name):
    """Map a predicate name to its KG entity id (ConceptNet URI or bare)."""
    for key in (f"/c/en/{name}", name):
        if key in entity_to_id:
            return int(entity_to_id[key])
    return None


def build_grounding_facts(train_axioms, unary_preds, entity_to_id, rng=None,
                          neg_per_pred=None, exclude=()):
    """
    Grounding facts that tie predicate truth values to KG entities.

      * self-grounding    P(e_P) = 1            for every unary predicate P
      * IsA  A → B        B(e_A) = 1            (train axioms only)
      * Synonym A ↔ B     B(e_A) = 1, A(e_B) = 1
      * Disjoint A, B     A(e_B) = 0, B(e_A) = 0
      * random negatives  P(e) = 0 for a few random entities (weight 0.25)

    Positives win over negatives for the same (predicate, entity) pair.
    Only *train* axioms contribute, so held-out axioms are never leaked.
    Predicates in `exclude` (held-out concepts in the concept-split
    experiment) get no self-grounding and no random negatives.
    """
    rng = rng or random.Random(SEED)
    neg_per_pred = NEG_PER_PREDICATE if neg_per_pred is None else neg_per_pred
    unary_set = set(unary_preds)
    pos, neg = {}, {}

    def add(d, pred, eid, w=1.0):
        if pred in unary_set and eid is not None:
            d[(pred, eid)] = max(w, d.get((pred, eid), 0.0))

    exclude = set(exclude)
    for p in unary_preds:
        if p not in exclude:
            add(pos, p, entity_id(entity_to_id, p))
    for ax in train_axioms:
        if ax.get("arity", 1) != 1:
            continue
        rel = ax.get("relation_type")
        a = KGLTNModel._norm(ax.get("subject", ""))
        b = KGLTNModel._norm(ax.get("object", ""))
        ea, eb = entity_id(entity_to_id, a), entity_id(entity_to_id, b)
        if rel == "IsA":
            add(pos, b, ea)
        elif rel == "Synonym":
            add(pos, b, ea)
            add(pos, a, eb)
        elif rel == "Disjoint":
            add(neg, a, eb)
            add(neg, b, ea)

    n_ent = len(entity_to_id)
    if n_ent and neg_per_pred:
        ids = sorted(int(v) for v in entity_to_id.values())
        for p in unary_preds:
            if p in exclude:
                continue
            for eid in rng.sample(ids, min(neg_per_pred, len(ids))):
                if (p, eid) not in neg:
                    neg[(p, eid)] = RANDOM_NEG_WEIGHT

    facts = [(p, e, 1.0, w) for (p, e), w in pos.items()]
    facts += [(p, e, 0.0, w) for (p, e), w in neg.items() if (p, e) not in pos]
    return facts


def class_predicates(axioms, unary_preds):
    """Unary predicates used as classes: IsA consequents and domain/range classes."""
    out = set()
    for ax in axioms:
        rel = ax.get("relation_type")
        if rel == "IsA" and ax.get("arity", 1) == 1:
            out.add(KGLTNModel._norm(ax.get("object", "")))
        elif rel in ("PositiveDomain", "PositiveRange"):
            out |= {KGLTNModel._norm(o) for o in (ax.get("objects") or [ax.get("object", "")])}
    return out & set(unary_preds)


def ancestor_closure(parents):
    """{term: set of all ancestors} from {term: [parent terms]}."""
    memo = {}

    def anc(t, stack=()):
        if t in memo:
            return memo[t]
        out = set()
        for p in parents.get(t, ()):
            if p != t and p not in stack:
                out.add(p)
                out |= anc(p, stack + (t,))
        memo[t] = out
        return out

    return {t: anc(t) for t in parents}


@functools.lru_cache(maxsize=None)
def _wordnet_closure(term, synset_name=None):
    """(lemmas of the noun senses of `term`, lemmas of all their hypernyms at
    any depth), or None when WordNet does not know the word. With
    `synset_name` (the Visual Genome sense) only that sense is used."""
    try:
        from nltk.corpus import wordnet as wn
        senses = [wn.synset(synset_name)] if synset_name else wn.synsets(term, pos="n")
    except Exception:
        return None
    if not senses:
        return None
    own, up = set(), set()
    for s in senses:
        own |= {l.name().lower() for l in s.lemmas()}
        for h in s.closure(lambda x: x.hypernyms() + x.instance_hypernyms()):
            up |= {l.name().lower() for l in h.lemmas()}
    return frozenset(own), frozenset(up)


def wordnet_related(a, b, senses=None):
    """True when some WordNet noun sense of `a` and of `b` are the same or one is
    a hypernym of the other (`prime_minister` / `person`). `senses` maps a term
    to its Visual Genome synset, used instead of all its senses (otherwise
    `dog`, informally 'a man', would be related to `person`). Without a known
    sense every sense counts, so the check errs towards 'related'."""
    senses = senses or {}
    ca, cb = _wordnet_closure(a, senses.get(a)), _wordnet_closure(b, senses.get(b))
    if ca is None or cb is None:
        return False
    return bool(b in ca[0] or a in cb[0] or b in ca[1] or a in cb[1])


def class_negative_facts(axioms, unary_preds, entity_to_id, parents, rng=None,
                         per_class=None, hard_fraction=None, exclude=(), senses=None):
    """
    F4b. Negative facts C(e) = 0 at full weight for class predicates C, so a
    broad class is not true of everything (`person` at `cat`).

    For each class C, up to `per_class` entities e whose concept is in the
    step-6 hierarchy and has no C among its ancestors:
      * hard    (`hard_fraction`): e is under C's parent or grandparent in
                the hierarchy but not under C (siblings and cousins: `dog`
                for `cat`, animals for `person`);
      * random  the rest, any other hierarchy concept;
    plus, for each Disjoint *train* axiom A, B: A(e_d) = 0 for descendants d
    of B and vice versa (same cap). A pair is never a negative when either
    concept is an ancestor of the other in the step-6 hierarchy or, at any
    depth and in any sense, in WordNet (`wordnet_related`): the step-6 lists
    stop at depth 4 and would make `prime_minister` a non-person.

    Leak protection: the subjects and objects of val/test axioms are never
    negatives, so no held-out axiom (or its corrupted version, which keeps the
    subject) is trained on. Concepts in `exclude` (concept split) get none.
    Returns a list of (predicate, entity id, 0.0, 1.0).
    """
    rng = rng or random.Random(SEED)
    per_class = CLASS_NEG_PER_CLASS if per_class is None else per_class
    hard_fraction = CLASS_NEG_HARD_FRACTION if hard_fraction is None else hard_fraction
    if per_class <= 0 or not parents:
        return []
    norm = KGLTNModel._norm
    exclude = set(exclude)
    protected = set(exclude)
    synonyms = set()
    for ax in axioms:
        if ax.get("arity", 1) != 1:
            continue
        a, b = norm(ax.get("subject", "")), norm(ax.get("object", ""))
        if ax.get("split", "train") != "train":
            protected |= {a, b}
        if ax.get("relation_type") == "Synonym":
            synonyms |= {(a, b), (b, a)}

    anc = ancestor_closure(parents)
    candidates = sorted(t for t in anc if t not in protected
                        and entity_id(entity_to_id, t) is not None)
    under = {}   # class -> concepts that have it as an ancestor (or are it)
    for t, a in anc.items():
        for c in a | {t}:
            under.setdefault(c, set()).add(t)
    cand_set = set(candidates)

    def ok(c, t):
        return (t != c and c not in anc.get(t, ()) and t not in anc.get(c, ())
                and (c, t) not in synonyms and not wordnet_related(c, t, senses))

    out = {}

    def add(c, ts, k):
        n = 0
        for t in ts:
            if n >= k:
                break
            if (c, t) in out or not ok(c, t):
                continue
            out[(c, t)] = entity_id(entity_to_id, t)
            n += 1

    for c in sorted(class_predicates(axioms, unary_preds) - exclude):
        # Same kind: under C's parent or grandparent (nearest first), not under C.
        same_kind = set().union(*(under.get(p, set()) for p in parents.get(c, ())[:2]))
        hard = sorted((same_kind & cand_set) - under.get(c, set()))
        n_hard = int(round(per_class * hard_fraction))
        add(c, rng.sample(hard, min(len(hard), 4 * n_hard)), n_hard)
        k = per_class - sum(1 for (cc, _) in out if cc == c)
        add(c, rng.sample(candidates, min(len(candidates), 4 * per_class)), k)

    unary = set(unary_preds)
    for ax in axioms:
        if ax.get("relation_type") != "Disjoint" or ax.get("arity", 1) != 1 \
                or ax.get("split", "train") != "train":
            continue
        a, b = norm(ax.get("subject", "")), norm(ax.get("object", ""))
        for x, y in ((a, b), (b, a)):
            if x in unary and x not in exclude:
                ds = sorted(under.get(y, set()) & cand_set)
                add(x, rng.sample(ds, min(len(ds), per_class)), per_class)

    return [(c, eid, 0.0, 1.0) for (c, _t), eid in out.items()]


def ground_filter(axioms, entity_to_id):
    """
    Axioms whose truth can actually be tested on KG entities (F4a).

      * IsA A -> B (unary): A must have an entity. B may lack one: it still
        gets positive facts B(e_A) from its instances.
      * Synonym / Disjoint (unary): both sides must have an entity.
      * Domain / range (binary): ungrounded classes are dropped from the
        consequent; the axiom is dropped when none is left.
      * Binary Synonym / Disjoint: kept (relations are grounded on Visual
        Genome pairs, not on single entities).

    Returns (kept axioms, {relation_type: number dropped}). Axioms are copied
    when their consequent is pruned; the split labels are unchanged.
    """
    def grounded(name):
        return entity_id(entity_to_id, KGLTNModel._norm(name)) is not None

    kept, dropped = [], {}
    for ax in axioms:
        rel = ax.get("relation_type", "")
        objects = ax.get("objects") or [ax.get("object", "")]
        ok = True
        if ax.get("arity", 1) == 1:
            ok = grounded(ax.get("subject", ""))
            if ok and rel in ("Synonym", "Disjoint"):
                ok = grounded(objects[0])
        elif rel.endswith("Domain") or rel.endswith("Range"):
            pruned = [o for o in objects if grounded(o)]
            ok = bool(pruned)
            if ok and len(pruned) < len(objects):
                ax = {**ax, "objects": pruned, "object": pruned[0]}
        if ok:
            kept.append(ax)
        else:
            dropped[rel] = dropped.get(rel, 0) + 1
    return kept, dropped


def build_model_from_checkpoint(ckpt):
    """Rebuild a KGLTNModel (incl. frozen entity embeddings) from a checkpoint dict."""
    sd = ckpt["model_state_dict"]
    model = KGLTNModel(
        ckpt.get("embedding_dim", 128),
        ckpt.get("pred_names", []),
        ckpt.get("relation_names", []),
        hidden=ckpt.get("hidden", 128),  # pre-2.1 checkpoints used hidden=128
        # A checkpoint trained with LTNtorch must be scored with LTNtorch.
        backend=resolve_backend(ckpt.get("ltn_backend", "native")),
        shared=ckpt.get("shared_predicates", False),
        pred_emb_dim=ckpt.get("pred_emb_dim"),
        shared_hidden=ckpt.get("shared_hidden"),
    )
    if "entity_embeddings.weight" in sd:
        model.load_embeddings(sd["entity_embeddings.weight"].cpu().numpy(),
                              ckpt.get("entity_to_id", {}))
    model.load_state_dict(sd)
    model.eval()
    return model


def _anchor_ids(axioms, entity_to_id):
    ids = set()
    for ax in axioms:
        if ax.get("arity", 1) == 1:
            eid = entity_id(entity_to_id, KGLTNModel._norm(ax.get("subject", "")))
            if eid is not None:
                ids.add(eid)
    return ids


# ── Step C: LTN training ───────────────────────────────────────────────────
def checkpoint_path(run_name=None):
    run_name = RUN_NAME if run_name is None else run_name
    return CHECKPOINT_DIR / (f"ltn_best_{run_name}.pt" if run_name else "ltn_best.pt")


def part_checkpoint_path(part, run_name=None):
    """`ltn_best_instance.pt`, `ltn_best_<run>_instance.pt`: the checkpoint at
    the best epoch of one validation part (see PART_CHECKPOINTS)."""
    main = checkpoint_path(run_name)
    return main.with_name(f"{main.stem}_{part}{main.suffix}")


def history_path(run_name=None):
    run_name = RUN_NAME if run_name is None else run_name
    return LOG_DIR / (f"training_history_{run_name}.json" if run_name else "training_history.json")


RELATIONAL_FACTS_PATH = AXIOM_DIR / "relational_facts.json"


def _vg_triple_counts():
    """
    {(predicate, subject, object): n} over all Visual Genome relationships,
    mapped to ConceptNet concept terms with the step-2 alignment tables.
    Cached in vg_triple_counts.joblib (rebuilt when an input is newer).
    """
    from src import relational_grounding as rg

    rel_path = JOBLIB_DIR / "aligned_relationships2.joblib"
    tables = [JOBLIB_DIR / "aligned_unique_objects3.joblib",
              JOBLIB_DIR / "aligned_unique_attributes3.joblib"]
    cache = JOBLIB_DIR / "vg_triple_counts.joblib"
    inputs = [p for p in [rel_path, *tables] if p.exists()]
    if not rel_path.exists() or not tables[0].exists():
        return None
    if cache.exists() and cache.stat().st_mtime >= max(p.stat().st_mtime for p in inputs):
        return joblib.load(cache)
    console.print("  Counting Visual Genome triples (cached afterwards) ...")
    syn_map = rg.synset_concept_map(*[joblib.load(p) for p in tables if p.exists()])
    rels = joblib.load(rel_path)[["concept", "subject_synsets", "object_synsets"]]
    counts = rg.count_vg_triples(rels, syn_map)
    del rels
    joblib.dump(dict(counts), cache)
    return dict(counts)


def _concept_senses():
    """{concept term: Visual Genome WordNet synset name} (objects, then attributes)."""
    from src import relational_grounding as rg
    from src.hierarchies_generation import concept_synset_map

    dfs = [joblib.load(p) for p in (JOBLIB_DIR / "aligned_unique_objects3.joblib",
                                    JOBLIB_DIR / "aligned_unique_attributes3.joblib") if p.exists()]
    if not dfs:
        return {}
    return {rg._term(c): s for c, s in concept_synset_map(*dfs).items() if rg._term(c)}


def _concept_parents():
    """{concept term: [nearest parent terms]} from the step-6 hierarchy."""
    from src import relational_grounding as rg

    path = JOBLIB_DIR / "objects_and_attributes_hierarchies3.joblib"
    if not path.exists():
        return {}
    df = joblib.load(path)
    out = {}
    for c, hyp in zip(df["concept"], df["Hypernyms"]):
        t = rg._term(c)
        if t and isinstance(hyp, (list, tuple)) and len(hyp):
            out[t] = [x for x in (rg._term(h) for h in hyp) if x]
    return out


def filter_facts(split_facts, heldout):
    """Keep only facts with heldout_concept == heldout (None keeps all)."""
    if heldout is None or not split_facts:
        return split_facts
    return {k: [f for f in v if bool(f.get("heldout_concept")) == heldout]
            for k, v in split_facts.items()}


def prepare_relational_facts(rel_names, entity_to_id, heldout_concepts=()):
    """Build, split and save the Visual Genome relational facts (or None)."""
    from src import relational_grounding as rg

    counts = _vg_triple_counts()
    if not counts:
        console.print("  [yellow]No aligned Visual Genome relationships — "
                      "no relational facts.[/yellow]")
        return None
    ent_names = {rg._term(k) for k in entity_to_id}
    facts = rg.build_relational_facts(counts, rel_names, ent_names, min_count=REL_MIN_COUNT,
                                      val_fraction=0.1, test_fraction=0.1, seed=SPLIT_SEED,
                                      parents=_concept_parents(),
                                      heldout_concepts=heldout_concepts)
    rg.save(facts, RELATIONAL_FACTS_PATH)
    m = facts["meta"]
    console.print(
        f"  Relational facts: {m['n_kept_triples']:,} of {m['n_observed_triples']:,} observed "
        f"triples kept (count ≥ {REL_MIN_COUNT}, predicate in axioms, both concepts embedded); "
        f"{m['relations_with_facts']} of {m['relations_in_axioms']} binary predicates covered; "
        f"split {len(facts['train']['positive']):,} / {len(facts['val']['positive']):,} / "
        f"{len(facts['test']['positive']):,} train / val / test (grouped by subject-object pair); "
        f"negatives: {m['n_hard_negatives_sibling']:,} hard (sibling), "
        f"{m['n_hard_negatives_fallback']:,} hard (unseen in role), {m['n_random_negatives']:,} random")
    return facts


def check_embedding_split(excluded_hash):
    """Warn when the KG embeddings were not built for this split (possible leak)."""
    meta_path = EMB_DIR / "kge_metrics.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    got = meta.get("excluded_pairs_hash")
    if got == excluded_hash:
        console.print("  [green]KG embeddings were trained without the held-out concept pairs "
                      "of this split (no leak).[/green]")
        return True
    console.print("  [bold red]WARNING: the KG embeddings were not trained for this split "
                  "(missing or different held-out pairs); validation/test axioms may have "
                  "leaked into them. Re-run step 10.[/bold red]")
    return False


def relational_auc(model, split_facts, entity_to_id):
    """ROC-AUC of R(s, o) on observed vs corrupted triples of one split."""
    from scripts.evaluate import _auc
    from src import relational_grounding as rg

    tuples = rg.to_fact_tuples(split_facts, lambda n: entity_id(entity_to_id, n))
    if not tuples:
        return None
    with torch.no_grad():
        truths, keep = model.relation_truths(tuples)
    pos = [float(t) for t, k, f in zip(truths, keep, tuples) if k and f[3] == 1.0]
    neg = [float(t) for t, k, f in zip(truths, keep, tuples) if k and f[3] == 0.0]
    return _auc(pos, neg)


def validation_score(model, val_axioms, corrupted_val, rel_val, entity_to_id):
    """
    Checkpoint-selection score on data never trained on: the mean of
      * instance ROC-AUC of validation IsA/Synonym axioms vs their corrupted
        versions (is B true of e_A, and less so for a random B?);
      * ROC-AUC of observed vs corrupted validation Visual Genome triples.
    Returns (score or None, parts).
    """
    from scripts.evaluate import instance_scores, discrimination

    model.eval()
    parts = {}
    if val_axioms:
        d = discrimination(instance_scores(model, val_axioms, entity_to_id),
                           instance_scores(model, corrupted_val, entity_to_id),
                           val_axioms, corrupted_val)
        if d["auc"] is not None:
            parts["axiom_instance_auc"] = d["auc"]
    if rel_val:
        auc = relational_auc(model, rel_val, entity_to_id)
        if auc is not None:
            parts["relational_auc"] = auc
    model.train()
    return (float(np.mean(list(parts.values()))) if parts else None), parts


def best_epochs_by_part(history):
    """
    {validation part: (epoch, value)} at its maximum, for the overall score
    and each part (`axiom_instance_auc`, `relational_auc`). The parts can peak
    at different epochs; the checkpoint is chosen on the overall score only.
    """
    best = {}
    for ep, v in zip(history["epoch"], history["validation"]):
        for part, val in (v or {}).items():
            if isinstance(val, (int, float)) and (part not in best or val > best[part][1]):
                best[part] = (ep, float(val))
    return best


def run_ltn_training(axioms, extra_axioms=()):
    from src import relational_grounding as rg

    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    # Extra train axioms (F6) are trained like the others but never change the
    # split: relational facts, validation controls and the embedding check
    # are built from the base axioms only.
    extra_axioms = [dict(a, split="train", extra=True, heldout_concept=False)
                    for a in (extra_axioms or ())]
    axioms = list(axioms) + extra_axioms
    train_axioms = [a for a in axioms if a.get("split", "train") == "train"]
    val_axioms = [a for a in axioms if a.get("split") == "val"]
    console.print(f"\n[bold]Step C: LTN training ({len(train_axioms)} train axioms, "
                  f"{len(val_axioms)} validation, "
                  f"{sum(a.get('split') in ('test', 'concept_test') for a in axioms)} test, "
                  + (f"{sum(a.get('split') == 'unused' for a in axioms)} replaced (LTN_DR_AXIOMS), "
                     if DR_AXIOMS != "thesis" else "")
                  + f"{EPOCHS} epochs, "
                  f"relational facts: {RELATIONAL_FACTS}"
                  f"{', run ' + RUN_NAME if RUN_NAME else ''})[/bold]")
    if extra_axioms:
        console.print(f"  Extra train axioms (F6 axiom budget): {len(extra_axioms):,}")
    if RELATIONAL_FACTS not in ("none", "pos", "pos_neg"):
        raise ValueError("LTN_RELATIONAL_FACTS must be none, pos or pos_neg")

    # Load embeddings
    emb_path = EMB_DIR / "pykeen_entity_embeddings.npy"
    map_path = EMB_DIR / "pykeen_entity_map.json"
    if emb_path.exists() and map_path.exists():
        embeddings = np.load(emb_path)
        with open(map_path) as f:
            entity_to_id = json.load(f)
        embeddings = entity_features(embeddings, entity_to_id)
        embedding_dim = embeddings.shape[1]
        console.print(f"  Loaded embeddings: {embeddings.shape} (entity features: {ENTITY_FEATURES})")
    else:
        console.print("  [red]No embeddings found — using RANDOM vectors (run step 10 first). "
                      "Results are not meaningful.[/red]")
        embedding_dim = 128
        n = 100
        embeddings = np.random.default_rng(SEED).standard_normal((n, embedding_dim)).astype(np.float32)
        entity_to_id = {f"e{i}": i for i in range(n)}

    # Predicates for every axiom (incl. held-out ones, so they can be scored),
    # but grounding facts come from train axioms only.
    pred_names, rel_names = predicate_vocab(axioms)
    from src import splits

    split_meta_path = AXIOM_DIR / "split_meta.json"
    split_meta = json.loads(split_meta_path.read_text(encoding="utf-8"))         if split_meta_path.exists() else {}
    heldout = set(split_meta.get("heldout_concepts", []))
    check_embedding_split(splits.pairs_hash(splits.excluded_pairs(axioms)))
    if ENTITY_FEATURES != "kge" and emb_path.exists():
        console.print("  [yellow]Entity features include pretrained text vectors (F5): they were "
                      "not trained without the held-out pairs, and step 8 chose synonym "
                      "candidates by the same vectors, so absolute test AUCs can be inflated. "
                      "Compare against the facts-only run and the embedding-cosine baseline "
                      "with the same features.[/yellow]")
    n_ungrounded, grounded_applied = 0, False
    # Without real KG embeddings (random fallback) nothing is grounded, so the
    # filter would remove every axiom; it is skipped there.
    if REQUIRE_GROUNDED and emb_path.exists() and map_path.exists():
        axioms, dropped = ground_filter(axioms, entity_to_id)
        grounded_applied = True
        if not axioms:
            console.print("  [red]No axiom has a KG entity for its subject — nothing to train. "
                          "Re-run step 10, or set LTN_REQUIRE_GROUNDED=off.[/red]")
            return False
        n_ungrounded = sum(dropped.values())
        train_axioms = [a for a in axioms if a.get("split", "train") == "train"]
        val_axioms = [a for a in axioms if a.get("split") == "val"]
        pred_names, rel_names = predicate_vocab(axioms)
        console.print(f"  Ungrounded axioms left out (F4a): {n_ungrounded:,}"
                      + (f" ({', '.join(f'{k} {v}' for k, v in sorted(dropped.items()))})"
                         if dropped else "")
                      + f"; {len(train_axioms):,} train / {len(val_axioms):,} validation remain")
    dr_train_axioms = [a for a in axioms if a.get("llm")]
    # Concept split: nothing about held-out concepts is trained except their KG vector.
    facts = build_grounding_facts(train_axioms, pred_names, entity_to_id, rng,
                                  exclude=heldout if CONCEPT_SPLIT else ())
    n_class_neg, class_neg_facts = 0, []
    if CLASS_NEGATIVES and emb_path.exists() and map_path.exists():
        cneg = class_negative_facts(axioms, pred_names, entity_to_id, _concept_parents(), rng,
                                    exclude=heldout if CONCEPT_SPLIT else (),
                                    senses=_concept_senses())
        # Positives (self-grounding, train IsA/Synonym) win over class negatives;
        # a curated negative for the same pair is replaced by the full-weight one.
        positive = {(f[0], f[1]) for f in facts if f[2] == 1.0}
        cneg = [f for f in cneg if (f[0], f[1]) not in positive]
        keys = {(f[0], f[1]) for f in cneg}
        facts = [f for f in facts if f[2] == 1.0 or (f[0], f[1]) not in keys]
        class_neg_facts = cneg
        n_class_neg = len(cneg)
        console.print(f"  Class negatives (F4b): {n_class_neg:,} for "
                      f"{len({f[0] for f in cneg}):,} class predicates")

    backend = resolve_backend()
    console.print(f"  LTN backend: [bold]{backend}[/bold]")
    if AXIOM_WEIGHT <= 0:
        console.print("  [yellow]Facts-only baseline (LTN_AXIOM_WEIGHT=0): axioms are not in "
                      "the loss; only grounding and relational facts are trained.[/yellow]")
    model = KGLTNModel(embedding_dim, pred_names, rel_names, hidden=HIDDEN,
                       backend=backend, shared=SHARED_PREDICATES).to(DEVICE)
    if SHARED_PREDICATES:
        console.print(f"  Shared predicate networks (F3): predicate vectors of size {PRED_EMB_DIM}, "
                      f"hidden {SHARED_HIDDEN}")
    if WEIGHT_DECAY > 0:
        console.print(f"  Weight decay (F6): {WEIGHT_DECAY} (AdamW)")
    model.load_embeddings(embeddings, entity_to_id, freeze=True)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_grounded = sum(entity_id(entity_to_id, p) is not None for p in pred_names)
    console.print(f"  Trainable parameters: {n_params:,}  |  Unary predicates: {len(pred_names)} "
                  f"({n_grounded} with a KG entity)  |  Binary relations: {len(rel_names)}")
    console.print(f"  Grounding facts: {len(facts) + n_class_neg:,}  "
                  f"({sum(f[2] == 1.0 for f in facts):,} positive)")
    # Class negatives are sampled as a separate batch at the same per-fact
    # rate, so the other facts are seen as often as without F4b.
    class_neg_batch = (min(len(class_neg_facts),
                           max(1, round(FACT_BATCH * len(class_neg_facts) / max(len(facts), 1))))
                       if class_neg_facts else 0)

    # Relational facts (Visual Genome). The splits are always built and saved
    # so that every ablation variant is evaluated on the same test triples.
    # LLM domain/range axioms (LTN_DR_AXIOMS) are left out too, so every mode
    # has the same relational facts and validation controls.
    base_axioms = [a for a in axioms if not a.get("extra") and not a.get("llm")]
    _, base_rel_names = predicate_vocab(base_axioms)
    rel_facts_all = (prepare_relational_facts(base_rel_names, entity_to_id, heldout)
                     if base_rel_names else None)
    keep_flag = False if CONCEPT_SPLIT else None
    eid = (lambda name: entity_id(entity_to_id, name))
    rel_train, train_pairs = [], {}
    if rel_facts_all and RELATIONAL_FACTS != "none":
        rel_train = rg.to_fact_tuples(filter_facts(rel_facts_all["train"], keep_flag), eid,
                                      include_negative=(RELATIONAL_FACTS == "pos_neg"))
        for rel, si, oi, tgt, _w in rel_train:
            if tgt == 1.0:
                train_pairs.setdefault(rel, []).append((si, oi))
        console.print(f"  Relational training facts: {len(rel_train):,} "
                      f"({sum(f[3] == 1.0 for f in rel_train):,} positive)")
    elif rel_names:
        console.print("  [yellow]No relational facts used (LTN_RELATIONAL_FACTS=none): binary "
                      "predicates are trained on sampled entity pairs only.[/yellow]")
    rel_val = filter_facts(rel_facts_all["val"], keep_flag) if rel_facts_all else None

    from scripts.evaluate import corrupt_axioms
    val_ids = {a["axiom_id"] for a in val_axioms}
    corrupted_val = [c for c in corrupt_axioms(base_axioms) if c["corrupted_from"] in val_ids]

    # W&B
    wandb_run = None
    wandb_key = os.getenv("WANDB_API_KEY", "")
    if wandb_key and "your_" not in wandb_key:
        try:
            import wandb

            wandb.login(key=wandb_key)
            wandb_run = wandb.init(
                project=os.getenv("WANDB_PROJECT", "kg-ltn-2026"),
                config={
                    "epochs": EPOCHS,
                    "embedding_dim": embedding_dim,
                    "n_axioms": len(train_axioms),
                    "n_facts": len(facts),
                    "relational_facts": RELATIONAL_FACTS,
                    "device": DEVICE,
                },
                name=f"ltn_run_{RUN_NAME or 'main'}_{int(time.time())}",
            )
            console.print(f"  W&B run: {wandb_run.url}")
        except Exception as e:
            console.print(f"  [yellow]W&B failed: {e}[/yellow]")

    trainable = [p for p in model.parameters() if p.requires_grad]
    if WEIGHT_DECAY > 0:
        optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=WEIGHT_DECAY, foreach=True)
    else:
        optimizer = torch.optim.Adam(trainable, lr=LR, foreach=True)
    history = {"epoch": [], "loss": [], "satisfaction": [], "fact_satisfaction": [],
               "relation_fact_satisfaction": [], "validation": []}
    best_key, best_epoch = None, None
    n_ent = model.entity_embeddings.num_embeddings
    # Extra train axioms (F6) are kept apart: the base loop below is the same
    # as without them, and each step adds EXTRA_AXIOM_BATCH extras.
    extra_train = [a for a in train_axioms if a.get("extra")]
    train_axioms = [a for a in train_axioms if not a.get("extra")]
    n_extra = len(extra_train)
    steps_per_epoch = max(1, math.ceil(len(train_axioms) / AXIOM_BATCH))
    extra_batches = (axiom_batches(n_extra, EXTRA_AXIOM_BATCH, random.Random(SEED + 1))
                     if n_extra and EXTRA_AXIOM_BATCH > 0 else None)
    if extra_batches:
        console.print(f"  Per step: {AXIOM_BATCH} base + {min(EXTRA_AXIOM_BATCH, n_extra)} extra axioms, "
                      f"{steps_per_epoch} steps per epoch (as without extras); one pass over the "
                      f"{n_extra:,} extras every "
                      f"{n_extra / (steps_per_epoch * min(EXTRA_AXIOM_BATCH, n_extra)):.1f} epochs")
    ckpt_path = checkpoint_path()
    # Ties the part checkpoints to this training run, so evaluation never pairs
    # a main checkpoint with a stale part checkpoint of an earlier run.
    train_id = f"{time.time():.6f}-{SEED}-{RUN_NAME}"
    for part in PART_CHECKPOINT_KEYS:
        stale = part_checkpoint_path(part)
        if stale.exists():
            stale.unlink()
    part_best = {}

    def save_checkpoint(epoch, loss_val, sat_val, fact_val, val_score, val_parts,
                        path=None, selected_by="validation score"):
        torch.save(
            {
                "epoch": epoch,
                "loss": loss_val,
                "satisfaction": sat_val,
                "fact_satisfaction": fact_val,
                "validation_score": val_score,
                "validation_parts": val_parts,
                # No optimizer state: it doubles the file (~0.7 GB) and
                # nothing resumes from it.
                "model_state_dict": model.state_dict(),
                "pred_names": pred_names,
                "relation_names": rel_names,
                "embedding_dim": embedding_dim,
                "hidden": HIDDEN,
                "ltn_backend": backend,
                "seed": SEED,
                "p_forall": P_FORALL,
                "n_train_axioms": len(train_axioms) + n_extra,
                "n_facts": len(facts) + n_class_neg,
                "relational_facts": RELATIONAL_FACTS,
                "axiom_weight": AXIOM_WEIGHT,
                "n_relational_facts": len(rel_train),
                "run_name": RUN_NAME,
                "split_seed": SPLIT_SEED,
                "concept_split": CONCEPT_SPLIT,
                "require_grounded": grounded_applied,
                "n_ungrounded_axioms": n_ungrounded,
                "class_negatives": n_class_neg,
                "shared_predicates": model.shared,
                "pred_emb_dim": getattr(model, "pred_emb_dim", None),
                "shared_hidden": getattr(model, "shared_hidden", None),
                "entity_features": ENTITY_FEATURES if emb_path.exists() else "random",
                "weight_decay": WEIGHT_DECAY,
                "n_extra_train_axioms": n_extra,
                "dr_axioms": DR_AXIOMS,
                "dr_train_axioms": dr_train_axioms,
                "steps_per_epoch": steps_per_epoch,
                "extra_axiom_batch": EXTRA_AXIOM_BATCH if n_extra else 0,
                "extra_axiom_types": sorted({a["relation_type"] for a in extra_train}),
                "train_id": train_id,
                "selected_by": selected_by,
            },
            path or ckpt_path,
        )

    t_start = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = list(range(len(train_axioms)))
        rng.shuffle(order)
        ep_loss, ep_sat, ep_fact, ep_rel = [], [], [], []
        for step in range(steps_per_epoch):
            chunk = [train_axioms[i] for i in order[step * AXIOM_BATCH:(step + 1) * AXIOM_BATCH]]
            if extra_batches:
                chunk += [extra_train[i] for i in next(extra_batches)]
            # Universal quantifier is grounded on random entities plus the
            # entities that name the antecedents, so ∀ is never vacuous.
            idx = set(torch.randint(0, n_ent, (min(BATCH_SIZE, n_ent),)).tolist())
            idx |= _anchor_ids(chunk, entity_to_id)
            batch = model.entity_embeddings(torch.tensor(sorted(idx), dtype=torch.long))
            fact_batch = rng.sample(facts, min(FACT_BATCH, len(facts))) if facts else None
            if class_neg_batch:
                fact_batch = (fact_batch or []) + rng.sample(class_neg_facts, class_neg_batch)
            rel_batch = rng.sample(rel_train, min(FACT_BATCH, len(rel_train))) if rel_train else None
            # Binary axioms are also quantified over observed training pairs of their relation.
            pairs = {}
            if train_pairs:
                for ax in chunk:
                    rel = KGLTNModel._norm(ax.get("subject", ""))
                    if ax.get("arity", 1) == 2 and rel in train_pairs and rel not in pairs:
                        sample = rng.sample(train_pairs[rel], min(REL_PAIRS_PER_AXIOM,
                                                                  len(train_pairs[rel])))
                        pairs[rel] = (
                            model.entity_embeddings(torch.tensor([p[0] for p in sample])),
                            model.entity_embeddings(torch.tensor([p[1] for p in sample])))

            optimizer.zero_grad()
            out = model(batch, chunk, fact_batch, rel_batch, pairs or None)
            if out["loss"].requires_grad:
                out["loss"].backward()
                optimizer.step()
            ep_loss.append(out["loss"].item())
            ep_sat.append(out["mean_satisfaction"].item())
            if out["fact_satisfaction"] is not None:
                ep_fact.append(out["fact_satisfaction"].item())
            if out["relation_fact_satisfaction"] is not None:
                ep_rel.append(out["relation_fact_satisfaction"].item())

        loss_val = float(np.mean(ep_loss))
        sat_val = float(np.mean(ep_sat))
        fact_val = float(np.mean(ep_fact)) if ep_fact else None
        rel_val_sat = float(np.mean(ep_rel)) if ep_rel else None
        history["epoch"].append(epoch)
        history["loss"].append(loss_val)
        history["satisfaction"].append(sat_val)
        history["fact_satisfaction"].append(fact_val)
        history["relation_fact_satisfaction"].append(rel_val_sat)

        val_score, val_parts = None, {}
        if epoch % VAL_EVERY == 0 or epoch == EPOCHS:
            val_score, val_parts = validation_score(model, val_axioms, corrupted_val,
                                                    rel_val, entity_to_id)
        history["validation"].append({"score": val_score, **val_parts} if val_parts else None)

        if wandb_run:
            wandb_run.log({"loss": loss_val, "satisfaction": sat_val,
                           "fact_satisfaction": fact_val,
                           "relation_fact_satisfaction": rel_val_sat,
                           "validation_score": val_score, "epoch": epoch})

        if epoch % 10 == 0 or epoch == 1:
            fact_s = f"  facts={fact_val:.4f}" if fact_val is not None else ""
            rel_s = f"  rel_facts={rel_val_sat:.4f}" if rel_val_sat is not None else ""
            val_s = f"  val={val_score:.4f}" if val_score is not None else ""
            console.print(
                f"  Epoch {epoch:3d}/{EPOCHS}  loss={loss_val:.4f}  axiom_sat={sat_val:.4f}"
                f"{fact_s}{rel_s}{val_s}  [{time.time() - t_start:.0f}s]"
            )

        # Checkpoint selection: highest validation score when validation data
        # exists (checked every VAL_EVERY epochs), otherwise lowest training loss.
        has_val = bool(val_axioms or rel_val)
        if has_val:
            if val_score is not None and (best_key is None or val_score > best_key):
                best_key, best_epoch = val_score, epoch
                save_checkpoint(epoch, loss_val, sat_val, fact_val, val_score, val_parts)
            for part in PART_CHECKPOINTS:
                key = PART_CHECKPOINT_KEYS.get(part)
                v = val_parts.get(key) if key else None
                if v is not None and (part not in part_best or v > part_best[part]):
                    part_best[part] = v
                    save_checkpoint(epoch, loss_val, sat_val, fact_val, val_score, val_parts,
                                    path=part_checkpoint_path(part), selected_by=key)
        elif best_key is None or loss_val < best_key:
            best_key, best_epoch = loss_val, epoch
            save_checkpoint(epoch, loss_val, sat_val, fact_val, None, {})

    if wandb_run:
        wandb_run.finish()

    history["best_epochs"] = best_epochs_by_part(history)
    with open(history_path(), "w") as f:
        json.dump(history, f, indent=2)

    t = Table(title="Training summary")
    t.add_column("Metric", style="bold")
    t.add_column("Value")
    t.add_row("Final loss", f"{history['loss'][-1]:.4f}")
    t.add_row("Final train-axiom satisfaction", f"{history['satisfaction'][-1]:.4f}")
    if history["fact_satisfaction"][-1] is not None:
        t.add_row("Final grounding-fact satisfaction", f"{history['fact_satisfaction'][-1]:.4f}")
    if history["relation_fact_satisfaction"][-1] is not None:
        t.add_row("Final relational-fact satisfaction",
                  f"{history['relation_fact_satisfaction'][-1]:.4f}")
    t.add_row("Train axioms", f"{len(train_axioms)}"
              + (f" + {n_extra:,} extra (F6 axiom budget)" if n_extra else ""))
    t.add_row("Selected epoch", f"{best_epoch} "
              f"({'validation score' if (val_axioms or rel_val) else 'training loss'} "
              f"{best_key:.4f})" if best_key is not None else "-")
    for part, (ep, val) in history["best_epochs"].items():
        t.add_row(f"Best epoch for {part}", f"{ep} ({val:.4f})")
    t.add_row("Checkpoint", str(ckpt_path))
    for part in PART_CHECKPOINTS:
        if part_checkpoint_path(part).exists():
            t.add_row(f"Checkpoint best on {PART_CHECKPOINT_KEYS.get(part, part)}",
                      str(part_checkpoint_path(part)))
    console.print(t)
    console.print("  [dim]Train satisfaction is not a validation metric — see evaluate.py "
                  "(held-out axioms vs untrained/corrupted baselines).[/dim]")
    return True


# ── Test support classes ────────────────────────────────────────────────────
class PredicateNetwork(PredicateNet):
    def __init__(self, input_dim, hidden=128):
        super().__init__(input_dim, hidden)


class LTNFormula:
    @staticmethod
    def implies(a, b):
        return torch.clamp(1.0 - a + b, 0.0, 1.0)

    @staticmethod
    def not_(a):
        return 1.0 - a

    @staticmethod
    def and_(a, b):
        return a * b


class NeurosymbolicLTN(KGLTNModel):
    def __init__(self, embedding_dim, predicate_names, relation_names=None):
        super().__init__(embedding_dim, predicate_names)
        self.relation_names = relation_names or []

    def compute_axiom_satisfaction(self, axiom, batch):
        return self.axiom_satisfaction(axiom, batch)


# ── Main ───────────────────────────────────────────────────────────────────
def main():
    console.print(
        Panel.fit(
            "[bold]KG-LTN — Phase 4: Axiom loading + grounded LTN training[/bold]",
            border_style="#FFBF00",
        )
    )

    load_pipeline_axioms()
    axioms = combine_axioms()
    extras = add_extra_train_axioms(axioms)
    if DR_AXIOMS in ("llm_kept", "llm_all"):  # no thesis domain/range axioms through the extras
        extras = [e for e in extras if e["relation_type"] not in DR_TYPES.values()]
    axioms = apply_dr_axioms(axioms)
    run_ltn_training(axioms, extras)

    console.print()
    console.print(
        Panel("[bold green]Phase 4 complete![/bold green]\n"
              "Run next: [bold]python scripts/evaluate.py[/bold]",
              border_style="green"))


if __name__ == "__main__":
    main()
