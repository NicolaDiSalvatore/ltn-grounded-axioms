"""
Phase 5: Neuro-symbolic evaluation — LTN axiom validation over the knowledge graph.

What is reported (data/evaluation/metrics.json):
  - Axiom satisfaction of the trained LTN, universally quantified over the
    FULL entity domain (no sampling noise), by split and relation type.
  - Baselines that make the number interpretable:
      * an UNTRAINED model with the same architecture and embeddings;
      * CORRUPTED axioms (the consequent replaced by a random predicate of the
        same arity) scored by the trained model.
  - Discrimination on HELD-OUT axioms: ROC-AUC of true vs corrupted axioms,
    both for the quantified satisfaction and for the instance-level check
    B(e_A) of IsA/Synonym axioms (is `animal` true of the entity `dog`?).
    AUC ≈ 0.5 means the LTN cannot tell true from false knowledge.
  - Thesis statistics (src/statistics_generation2.py) and alignment metrics.

Why the baselines: with ungrounded predicates every axiom is satisfied by
"all predicates false", so a high mean satisfaction alone proves nothing (the
previous version reported 0.99 for a randomly initialised model).
"""

import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass


class _NumpyEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


load_dotenv()
console = Console()

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config

JOBLIB_DIR = config.JOBLIB_DIR
EMB_DIR = config.EMB_DIR
AXIOM_DIR = config.AXIOM_DIR
EVAL_DIR = config.EVAL_DIR
CHECKPOINT_DIR = config.CHECKPOINT_DIR
EVAL_DIR.mkdir(parents=True, exist_ok=True)

# ── Axiom validation thresholds ─────────────────────────────────────────────
SATISFIED_THRESHOLD = 0.8
WEAK_THRESHOLD = 0.5
# Positive constraint types for which HIGHER satisfaction is good.
POSITIVE_CONSTRAINT_TYPES = {
    "IsA",
    "Synonym",
    "PositiveDomain",
    "PositiveRange",
    "PartOf",
    "HasA",
    "AtLocation",
    "UsedFor",
}
# Corrupting a Disjoint/Negative* axiom with a random predicate usually yields
# another TRUE statement (most random concept pairs are disjoint), so only
# positive axiom types enter the true-vs-corrupted discrimination test.
DISCRIMINATION_TYPES = {"IsA", "Synonym", "PositiveDomain", "PositiveRange"}
# Corrupted controls replace a class by a class (see corrupt_axioms). "off"
# gives the controls of rounds 0-1 (any predicate), for comparison.
CORRUPTION_TYPE_MATCHED = os.getenv("EVAL_CORRUPTION_TYPE_MATCHED", "on").strip().lower() not in (
    "off", "0", "false", "no")
SATISFACTION_SEED = 42
# None = quantify over the full entity domain (deterministic).
N_SATISFACTION_BATCHES = 1
SATISFACTION_BATCH_SIZE = None
# Binary predicates are quantified over a fixed sample of entity pairs.
N_BINARY_PAIRS = 4096


# ── Thesis statistics utilities ────────────────────────────────────────────


def run_thesis_statistics(axioms):
    """
    Use the original thesis statistics functions to analyse axiom distributions.
    Calls src/statistics_generation2.py.
    """
    console.print("\n[bold]Thesis pipeline statistics[/bold]")

    try:
        from src.statistics_generation2 import count_strings_in_df_column
        import pandas as pd
    except ImportError as e:
        console.print(f"  [yellow]statistics_generation2 not available: {e}[/yellow]")
        return {}

    results = {}
    axioms_df = pd.DataFrame(axioms)

    if "source" in axioms_df.columns:
        try:
            source_counts = count_strings_in_df_column(axioms_df, "source")
            console.print("  Axiom source distribution:")
            for _, row in source_counts.iterrows():
                console.print(f"    {row['source']:<35} {int(row['count']):>6}")
            results["source_distribution"] = source_counts.to_dict("records")
        except Exception as e:
            console.print(f"  [yellow]Source count failed: {e}[/yellow]")

    if "relation_type" in axioms_df.columns:
        try:
            rel_counts = count_strings_in_df_column(axioms_df, "relation_type")
            console.print("  Relation type distribution:")
            for _, row in rel_counts.iterrows():
                bar = "█" * min(int(row["count"]) // 20 + 1, 30)
                console.print(f"    {row['relation_type']:<25} {int(row['count']):>5}  {bar}")
            results["relation_distribution"] = rel_counts.to_dict("records")
        except Exception as e:
            console.print(f"  [yellow]Relation count failed: {e}[/yellow]")

    if "subject" in axioms_df.columns:
        # Axioms per antecedent predicate, for the most frequent ones. Counted
        # on the parsed `subject` field: the legacy string counter
        # (`count_predicate_in_lhs`) expects "A(x) → B(x)" without quantifiers
        # or URIs and returned 0 for every predicate.
        subjects = axioms_df["subject"].dropna().map(lambda s: str(s).lower().replace(" ", "_"))
        lhs_counts = {k: int(v) for k, v in subjects.value_counts().head(10).items()}
        if lhs_counts:
            console.print("  Most frequent antecedent predicates:")
            for pred, c in lhs_counts.items():
                console.print(f"    {pred:<25} {c}")
            results["lhs_predicate_counts"] = lhs_counts

    return results


# ── Alignment metrics ──────────────────────────────────────────────────────


def run_alignment_metrics():
    """Use calculate_alignment_metrics from the thesis statistics module."""
    console.print("\n[bold]Alignment quality metrics[/bold]")

    try:
        from src.statistics_generation2 import (
            calculate_alignment_metrics,
            calculate_mean_std_alignment_metrics,
        )
    except ImportError as e:
        console.print(f"  [yellow]Skipped (statistics_generation2 not available: {e})[/yellow]")
        return {}

    # Step 2 writes *2.joblib, step 3 writes *3.joblib; the un-suffixed name
    # used previously is never produced by the pipeline.
    candidates = [JOBLIB_DIR / f"aligned_unique_predicates{s}.joblib" for s in ("2", "3", "")]
    aligned_path = next((p for p in candidates if p.exists()), None)
    if aligned_path is None:
        console.print("  [yellow]No aligned predicates found — skipping[/yellow]")
        return {}

    try:
        df = joblib.load(aligned_path)
        if "top_5_similarities" not in df.columns:
            console.print(f"  [yellow]No top_5_similarities column in {aligned_path.name} — skipping[/yellow]")
            return {}
        metrics_df = calculate_alignment_metrics(df)
        summary = calculate_mean_std_alignment_metrics(metrics_df)
        console.print(summary.to_string())
        return {"source_file": aligned_path.name,
                "alignment_metrics_summary": summary.to_dict()}
    except Exception as e:
        console.print(f"  [yellow]Alignment metrics failed: {e}[/yellow]")
        return {}


# ── Axiom satisfaction ─────────────────────────────────────────────────────


def _batch_entity_embeddings(model, rng, batch_size=None):
    """Entity-embedding batch: the full domain when batch_size is None,
    otherwise a seeded random sample; falls back to random vectors."""
    import torch

    n = model.entity_embeddings.num_embeddings if model.entity_embeddings else 0
    if n:
        if batch_size is None or batch_size >= n:
            return model.entity_embeddings(torch.arange(n))
        idx = torch.randint(0, n, (batch_size,), generator=rng)
        return model.entity_embeddings(idx)
    return torch.randn(batch_size or 200, model.embedding_dim, generator=rng)


def score_axioms(model, axioms, n_batches=N_SATISFACTION_BATCHES,
                 batch_size=SATISFACTION_BATCH_SIZE, seed=SATISFACTION_SEED):
    """
    Score every axiom with an LTN model.

    Unary axioms are quantified over the full entity domain (batch_size=None)
    or averaged over `n_batches` seeded samples. Binary axioms are quantified
    over a fixed, seeded sample of entity pairs.
    """
    import torch

    rng = torch.Generator().manual_seed(seed)
    full = batch_size is None
    batches = [_batch_entity_embeddings(model, rng, batch_size)
               for _ in range(1 if full else n_batches)]

    pair_x = pair_y = None
    if any(ax.get("arity", 1) == 2 for ax in axioms):
        n = model.entity_embeddings.num_embeddings if model.entity_embeddings else 0
        if n:
            prng = torch.Generator().manual_seed(seed + 1)
            ix = torch.randint(0, n, (N_BINARY_PAIRS,), generator=prng)
            iy = torch.randint(0, n, (N_BINARY_PAIRS,), generator=prng)
            pair_x, pair_y = model.entity_embeddings(ix), model.entity_embeddings(iy)

    per_axiom = {}
    with torch.no_grad():
        for ax in axioms:
            if ax.get("arity", 1) == 2 and pair_x is not None:
                sats = [model.axiom_satisfaction(ax, pair_x, pair_y).item()]
            else:
                sats = [model.axiom_satisfaction(ax, b).item() for b in batches]
            per_axiom[ax["axiom_id"]] = round(float(np.mean(sats)), 4)
    return per_axiom


def instance_scores(model, axioms, entity_to_id):
    """
    Instance-level check for unary IsA/Synonym axioms A → B: the truth of
    B at the entity that names A, B(e_A). Returns {axiom_id: score} for the
    axioms whose subject has a KG entity.
    """
    import torch
    from scripts.train_ltn import entity_id, KGLTNModel

    out = {}
    if model.entity_embeddings is None or not entity_to_id:
        return out
    with torch.no_grad():
        for ax in axioms:
            if ax.get("arity", 1) != 1 or ax.get("relation_type") not in ("IsA", "Synonym"):
                continue
            eid = entity_id(entity_to_id, KGLTNModel._norm(ax.get("subject", "")))
            pred = model._safe_pred(KGLTNModel._norm(ax.get("object", "")))
            if eid is None or pred is None:
                continue
            e = model.entity_embeddings(torch.tensor([eid]))
            out[ax["axiom_id"]] = round(float(pred(e).item()), 4)
    return out


def corrupt_axioms(axioms, seed=SATISFACTION_SEED, type_matched=None):
    """
    Negative controls: for every positive axiom, replace its consequent(s) by
    random predicates of the same arity that are never stated as consequents
    of that subject anywhere in the axiom set.

    Type-matched (default, CORRUPTION_TYPE_MATCHED): a class consequent (IsA
    consequent or domain/range class, `class_predicates`) is replaced by
    another class, any other one by a non-class predicate, and a class that
    WordNet relates to the subject (`dog -> mammal`, true but unstated) is
    never used. Without this, 91 % of true consequents but only a third of
    the corrupted ones were classes, and the AUC partly measured "is the
    consequent a class predicate" (a class that is true of many entities
    scores high at any subject).
    """
    from scripts.train_ltn import predicate_vocab, KGLTNModel, class_predicates, wordnet_related

    type_matched = CORRUPTION_TYPE_MATCHED if type_matched is None else type_matched
    rng = random.Random(seed)
    unary, binary = predicate_vocab(axioms)
    classes = sorted(class_predicates(axioms, unary)) if type_matched else []
    class_set = set(classes)
    non_classes = [p for p in unary if p not in class_set]
    known = defaultdict(set)
    for ax in axioms:
        for o in ax.get("objects") or [ax.get("object", "")]:
            known[KGLTNModel._norm(ax.get("subject", ""))].add(KGLTNModel._norm(o))

    corrupted = []
    for ax in axioms:
        if ax.get("relation_type") not in DISCRIMINATION_TYPES:
            continue
        subj = KGLTNModel._norm(ax.get("subject", ""))
        objs = [KGLTNModel._norm(o) for o in (ax.get("objects") or [ax.get("object", "")])]
        k = len(objs)
        if ax.get("arity", 1) == 2 and ax["relation_type"] == "Synonym":
            pool = binary
        elif type_matched and classes and all(o in class_set for o in objs):
            pool = classes
        elif type_matched and non_classes and not any(o in class_set for o in objs):
            pool = non_classes
        else:
            pool = unary
        banned = known[subj] | {subj}
        candidates = []
        for _ in range(50 * k):
            c = rng.choice(pool) if pool else None
            if c and c not in banned and c not in candidates and not (
                    type_matched and ax.get("arity", 1) == 1 and wordnet_related(subj, c)):
                candidates.append(c)
            if len(candidates) == k:
                break
        if len(candidates) < k:
            continue
        c = dict(ax)
        c["axiom_id"] = f"corrupt_{ax['axiom_id']}"
        c["objects"] = candidates
        c["object"] = candidates[0]
        c["source"] = "corrupted_control"
        c["corrupted_from"] = ax["axiom_id"]
        corrupted.append(c)
    return corrupted


def _auc(pos, neg):
    """ROC-AUC = P(score(true) > score(corrupted)), ties count 1/2."""
    if not len(pos) or not len(neg):
        return None
    from scipy.stats import rankdata

    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    ranks = rankdata(np.concatenate([pos, neg]))
    r_pos = ranks[: len(pos)].sum()
    return round(float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))), 4)


# Bootstrap resamples for confidence intervals (env EVAL_BOOTSTRAP, 0 = off).
N_BOOTSTRAP = int(os.getenv("EVAL_BOOTSTRAP", "1000"))


def _auc_ci(pos, neg, n=None, seed=SATISFACTION_SEED, level=0.95):
    """Percentile bootstrap CI of the AUC: positives and negatives are
    resampled independently. Returns [low, high] or None."""
    n = N_BOOTSTRAP if n is None else n
    if not n or len(pos) < 2 or len(neg) < 2:
        return None
    rng = np.random.default_rng(seed)
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    vals = [_auc(pos[rng.integers(0, len(pos), len(pos))], neg[rng.integers(0, len(neg), len(neg))])
            for _ in range(n)]
    lo, hi = np.percentile(vals, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return [round(float(lo), 4), round(float(hi), 4)]


def _mean_ci(values, n=None, seed=SATISFACTION_SEED, level=0.95):
    """Percentile bootstrap CI of a mean. Returns [low, high] or None."""
    n = N_BOOTSTRAP if n is None else n
    v = np.asarray(values, float)
    if not n or len(v) < 2:
        return None
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(axis=1)
    lo, hi = np.percentile(means, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return [round(float(lo), 4), round(float(hi), 4)]


def discrimination(true_scores, corrupt_scores, true_axioms, corrupted):
    """AUC of true vs corrupted scores, overall and per relation type."""
    by_rel = defaultdict(lambda: ([], []))
    for ax in true_axioms:
        s = true_scores.get(ax["axiom_id"])
        if s is not None and ax.get("relation_type") in DISCRIMINATION_TYPES:
            by_rel[ax["relation_type"]][0].append(s)
    for ax in corrupted:
        s = corrupt_scores.get(ax["axiom_id"])
        if s is not None:
            by_rel[ax["relation_type"]][1].append(s)
    all_pos = [s for p, _ in by_rel.values() for s in p]
    all_neg = [s for _, n in by_rel.values() for s in n]
    return {
        "auc": _auc(all_pos, all_neg),
        "auc_ci95": _auc_ci(all_pos, all_neg),
        "n_true": len(all_pos),
        "n_corrupted": len(all_neg),
        "mean_true": round(float(np.mean(all_pos)), 4) if all_pos else None,
        "mean_corrupted": round(float(np.mean(all_neg)), 4) if all_neg else None,
        "by_relation_type": {
            rel: {"auc": _auc(p, n), "n_true": len(p), "n_corrupted": len(n)}
            for rel, (p, n) in sorted(by_rel.items())
        },
    }


def summarize_satisfaction(per_axiom, axioms):
    """
    Summarize per-axiom satisfaction: overall, by relation type, and a
    consistency report flagging axioms the LTN cannot satisfy.
    """
    by_axiom_id = {ax["axiom_id"]: ax for ax in axioms}
    vals = [per_axiom[a["axiom_id"]] for a in axioms
            if per_axiom.get(a["axiom_id"]) is not None]

    summary = {
        "mean_satisfaction": round(float(np.mean(vals)), 4) if vals else None,
        "mean_satisfaction_ci95": _mean_ci(vals),
        "min_satisfaction": round(float(np.min(vals)), 4) if vals else None,
        "max_satisfaction": round(float(np.max(vals)), 4) if vals else None,
        "n_axioms": len(vals),
        "n_satisfied_80": sum(1 for v in vals if v >= SATISFIED_THRESHOLD),
        "fraction_satisfied_80": round(
            sum(1 for v in vals if v >= SATISFIED_THRESHOLD) / max(len(vals), 1), 4
        ),
        "thresholds": {
            "satisfied": SATISFIED_THRESHOLD,
            "weak": WEAK_THRESHOLD,
        },
    }

    by_type = defaultdict(list)
    for ax in axioms:
        by_type[ax.get("relation_type", "Unknown")].append(per_axiom.get(ax["axiom_id"]))
    summary["by_relation_type"] = {}
    for rel, sats in sorted(by_type.items()):
        scored = [s for s in sats if s is not None]
        summary["by_relation_type"][rel] = {
            "count": len(scored),
            "mean_satisfaction": round(float(np.mean(scored)), 4) if scored else None,
            "n_satisfied_80": sum(1 for s in scored if s >= SATISFIED_THRESHOLD),
            "fraction_satisfied_80": round(
                sum(1 for s in scored if s >= SATISFIED_THRESHOLD) / max(len(scored), 1), 4
            ),
        }

    in_set = {ax["axiom_id"] for ax in axioms}
    weak = sorted(
        (
            {
                "axiom_id": aid,
                "satisfaction": s,
                "relation_type": by_axiom_id.get(aid, {}).get("relation_type", "Unknown"),
            }
            for aid, s in per_axiom.items()
            if aid in in_set and s is not None and s < WEAK_THRESHOLD
        ),
        key=lambda d: d["satisfaction"],
    )
    failed_positive = [
        {"axiom_id": w["axiom_id"], "satisfaction": w["satisfaction"]}
        for w in weak if w["relation_type"] in POSITIVE_CONSTRAINT_TYPES
    ]
    summary["consistency"] = {
        "note": (
            "For IsA/Synonym/domain axioms higher satisfaction is good; "
            f"satisfaction < {WEAK_THRESHOLD} flags logical knowledge the LTN cannot satisfy."
        ),
        "n_weak_axioms": len(weak),
        "weak_axioms": weak,
        "n_failed_positive_constraints": len(failed_positive),
        "failed_positive_constraints": failed_positive,
    }
    return summary


def _untrained_like(model, seed=SATISFACTION_SEED):
    """Same architecture + same frozen embeddings, freshly initialised predicates."""
    import torch
    from scripts.train_ltn import KGLTNModel

    torch.manual_seed(seed)
    shared = getattr(model, "shared", False)
    base = KGLTNModel(
        model.embedding_dim,
        model.predicate_names if shared else list(model.predicates.keys()),
        model.relation_names if shared else list(model.relations.keys()),
        hidden=getattr(model, "hidden", 128),
        backend=getattr(model, "backend", "native"),
        shared=shared,
        pred_emb_dim=getattr(model, "pred_emb_dim", None),
        shared_hidden=getattr(model, "shared_hidden", None),
    )
    if model.entity_embeddings is not None:
        base.load_embeddings(model.entity_embeddings.weight.detach().cpu().numpy(),
                             model.entity_to_id)
    if shared:  # same predicate-to-concept ties as the trained model
        for name in ("shared_unary", "shared_binary"):
            getattr(base, name).kg_ids.copy_(getattr(model, name).kg_ids)
    base.eval()
    return base


class EmbeddingCosineModel:
    """
    No-training baseline on the model's own entity vectors: a class or
    predicate P is scored at entity x by cos(x, e_P), the cosine between x and
    the vector of P's concept (vectors centred on the entity mean first). It
    answers `_safe_pred` like the LTN, so `instance_scores` and
    `domain_range_instance_scores` run on it unchanged. A trained model that
    does not beat it has learned nothing about the axioms beyond the
    similarity already in its input. P without a KG entity scores 0, so the
    items match the trained model's. It has no relations (`_safe_rel` = None).
    """

    def __init__(self, model, entity_to_id):
        import torch

        w = model.entity_embeddings.weight.detach().cpu().float()
        self._mean_vec = w.mean(dim=0, keepdim=True)
        self._unit = self._normalize(w)
        self.entity_embeddings = model.entity_embeddings
        self.entity_to_id = entity_to_id
        self._torch = torch

    def _normalize(self, x):
        x = x.detach().cpu().float() - self._mean_vec
        return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-9)

    def _safe_pred(self, name):
        from scripts.train_ltn import entity_id

        i = entity_id(self.entity_to_id, name)
        if i is None:
            return lambda x: self._torch.zeros(x.shape[0])
        target = self._unit[i]
        return lambda x: self._normalize(x) @ target

    def _safe_rel(self, name):
        return None


def load_part_checkpoint(main_checkpoint, part, run_name=None):
    """
    (model, checkpoint) of the part checkpoint `part` (e.g. "instance", the
    epoch with the best validation instance AUC) saved by the same training
    run as `main_checkpoint`, or (None, None) when there is none or it belongs
    to another run (different `train_id`).
    """
    import torch
    from scripts.train_ltn import build_model_from_checkpoint, part_checkpoint_path

    path = CHECKPOINT_DIR / part_checkpoint_path(part, run_name).name
    if not path.exists() or not main_checkpoint.get("train_id"):
        return None, None
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("train_id") != main_checkpoint["train_id"]:
        console.print(f"  [yellow]{path.name} is from another training run - ignored[/yellow]")
        return None, None
    model = build_model_from_checkpoint(ckpt)
    model.eval()
    return model, ckpt


def _mean(v):
    return round(float(np.mean(v)), 4) if len(v) else None


def domain_range_instance_scores(model, triples, axioms, entity_to_id):
    """
    For each triple (rel, s, o) and each PositiveDomain / PositiveRange axiom of
    `rel`, the truth of the axiom's consequent at the actual argument:
        PositiveDomain  rel(x, y) → C1(x) ∨ … ∨ Ck(x)   →  max_i Ci(e_s)
        PositiveRange   rel(x, y) → C1(y) ∨ … ∨ Ck(y)   →  max_i Ci(e_o)
    Returns {"PositiveDomain": [...], "PositiveRange": [...]} of consequent
    truths and, under "implication", the truth of R(s, o) → consequent with the
    model's own R (Reichenbach: 1 - r + r·c).
    """
    import torch
    from scripts.train_ltn import entity_id, KGLTNModel

    by_rel = defaultdict(list)
    for ax in axioms:
        if ax.get("arity", 1) == 2 and ax.get("relation_type") in ("PositiveDomain", "PositiveRange"):
            by_rel[KGLTNModel._norm(ax.get("subject", ""))].append(ax)
    out = {"PositiveDomain": [], "PositiveRange": [], "implication": []}
    with torch.no_grad():
        for t in triples:
            axs = by_rel.get(t["rel"])
            si, oi = entity_id(entity_to_id, t["s"]), entity_id(entity_to_id, t["o"])
            if not axs or si is None or oi is None:
                continue
            es = model.entity_embeddings(torch.tensor([si]))
            eo = model.entity_embeddings(torch.tensor([oi]))
            net = model._safe_rel(t["rel"])
            r = float(net(es, eo).item()) if net is not None else None
            for ax in axs:
                preds = [p for p in (model._safe_pred(KGLTNModel._norm(o))
                                     for o in ax.get("objects") or [ax.get("object", "")])
                         if p is not None]
                if not preds:
                    continue
                arg = es if ax["relation_type"] == "PositiveDomain" else eo
                c = max(float(p(arg).item()) for p in preds)
                out[ax["relation_type"]].append(c)
                if r is not None:
                    out["implication"].append(1.0 - r + r * c)
    return out


# Negative kinds reported separately, hardest first (src/relational_grounding.py).
NEG_KINDS = ("sibling", "role", "random")


def relational_eval_set(facts, concept_split):
    """
    The facts to evaluate: the TEST split (grouped by subject-object pair),
    or, in the concept-split experiment, every fact that mentions a held-out
    concept (none of them was trained on).
    """
    if not concept_split:
        return facts["test"], "test split (unseen subject-object pairs)"
    out = {"positive": [], "negative": []}
    for split in ("train", "val", "test"):
        for k in out:
            out[k] += [f for f in facts[split][k] if f.get("heldout_concept")]
    return out, "facts mentioning held-out concepts (never trained on)"


def run_relational_evaluation(model, untrained, axioms, entity_to_id, concept_split=False,
                              own_axioms=None):
    """
    Relational grounding on Visual Genome triples that were never trained on
    (see src/relational_grounding.py), three separate measurements:

      1. positive grounding   R(s, o) on observed triples;
      2. negative grounding   R(s, o) on corrupted triples and the ROC-AUC
                              observed vs corrupted, separately for SIBLING
                              negatives (same kind, never seen in that role:
                              man rides cat), ROLE negatives (any concept never
                              seen in that role) and RANDOM ones (man rides brie);
      3. domain/range         the consequent of each PositiveDomain/Range axiom
                              of R at the real subject/object vs at the
                              corrupted one (hard and random), plus the
                              implication R(s, o) → consequent on observed pairs.
    Each is reported for the trained and the untrained model, AUCs and means
    with 95% bootstrap confidence intervals.

    `own_axioms` (LTN_DR_AXIOMS != thesis): the LLM domain/range axioms the
    model was trained with; measurement 3 is then repeated with their classes
    ("domain_range_own"), for the model and the cosine baseline.
    """
    from src import relational_grounding as rg
    from scripts.train_ltn import entity_id, RELATIONAL_FACTS_PATH

    facts = rg.load(RELATIONAL_FACTS_PATH)
    if not facts:
        return {"status": "no_relational_facts"}
    ev, ev_name = relational_eval_set(facts, concept_split)
    eid = (lambda n: entity_id(entity_to_id, n))

    def truths_of(m, tuples):
        import torch
        with torch.no_grad():
            t, keep = m.relation_truths(tuples)
        return [float(v) for v, k in zip(t, keep) if k]

    def grounding(m):
        pos = truths_of(m, rg.to_fact_tuples(ev, eid, include_negative=False))
        res = {"positive_mean": _mean(pos), "positive_mean_ci95": _mean_ci(pos),
               "positive_fraction_ge_0.5": _mean([v >= 0.5 for v in pos]),
               "n_positive": len(pos)}
        for kind in NEG_KINDS:
            tuples = [t for t in rg.to_fact_tuples(ev, eid, negative_kind=kind) if t[3] == 0.0]
            neg = truths_of(m, tuples)
            res[kind] = {"negative_mean": _mean(neg),
                         "auc_observed_vs_corrupted": _auc(pos, neg),
                         "auc_ci95": _auc_ci(pos, neg), "n_negative": len(neg)}
        return res

    def domain_range(m, axs=axioms):
        true = domain_range_instance_scores(m, ev["positive"], axs, entity_to_id)
        res = {}
        for rel, side in (("PositiveDomain", "subject"), ("PositiveRange", "object")):
            res[rel] = {"consequent_mean_observed": _mean(true[rel]), "n_observed": len(true[rel])}
            for kind in NEG_KINDS:
                corrupt = [n for n in ev["negative"]
                           if n.get("corruption") == side and rg.negative_kind_of(n) == kind]
                neg = domain_range_instance_scores(m, corrupt, axs, entity_to_id)[rel]
                res[rel][kind] = {"consequent_mean_corrupted": _mean(neg),
                                  "auc_observed_vs_corrupted": _auc(true[rel], neg),
                                  "auc_ci95": _auc_ci(true[rel], neg), "n_corrupted": len(neg)}
        res["implication_mean_observed"] = _mean(true["implication"])
        res["implication_mean_ci95"] = _mean_ci(true["implication"])
        res["implication_fraction_ge_0.8"] = _mean([v >= SATISFIED_THRESHOLD
                                                   for v in true["implication"]])
        return res

    out = {
        "status": "ok",
        "evaluated_on": ev_name,
        "meta": facts.get("meta", {}),
        "n_eval_triples": len(ev["positive"]),
        "trained": {"grounding": grounding(model), "domain_range": domain_range(model)},
        "untrained": {"grounding": grounding(untrained), "domain_range": domain_range(untrained)},
    }
    if model.entity_embeddings is not None:
        out["cosine"] = {"domain_range": domain_range(EmbeddingCosineModel(model, entity_to_id))}
    if own_axioms:
        out["trained"]["domain_range_own"] = domain_range(model, own_axioms)
        if "cosine" in out:
            out["cosine"]["domain_range_own"] = domain_range(
                EmbeddingCosineModel(model, entity_to_id), own_axioms)
    g, dr = out["trained"]["grounding"], out["trained"]["domain_range"]
    gu, dru = out["untrained"]["grounding"], out["untrained"]["domain_range"]
    t = Table(title=f"Relational grounding — {ev_name}: {out['n_eval_triples']:,} triples")
    t.add_column("Measurement", style="bold")
    t.add_column("Trained", justify="right")
    t.add_column("Untrained", justify="right")
    t.add_row("1. Positive grounding: mean R(s,o)", _fmt_ci(g["positive_mean"], g["positive_mean_ci95"]),
              _fmt_ci(gu["positive_mean"], gu["positive_mean_ci95"]))
    for kind in NEG_KINDS:
        t.add_row(f"2. AUC observed vs {kind} negatives",
                  _fmt_ci(g[kind]["auc_observed_vs_corrupted"], g[kind]["auc_ci95"]),
                  _fmt_ci(gu[kind]["auc_observed_vs_corrupted"], gu[kind]["auc_ci95"]))
    for rel in ("PositiveDomain", "PositiveRange"):
        for kind in NEG_KINDS:
            t.add_row(f"3. {rel} AUC vs {kind}",
                      _fmt_ci(dr[rel][kind]["auc_observed_vs_corrupted"], dr[rel][kind]["auc_ci95"]),
                      _fmt_ci(dru[rel][kind]["auc_observed_vs_corrupted"], dru[rel][kind]["auc_ci95"]))
    t.add_row("   R(s,o) → consequent, observed pairs",
              _fmt_ci(dr["implication_mean_observed"], dr["implication_mean_ci95"]),
              _fmt_ci(dru["implication_mean_observed"], dru["implication_mean_ci95"]))
    if "cosine" in out:
        drc = out["cosine"]["domain_range"]
        for rel in ("PositiveDomain", "PositiveRange"):
            for kind in NEG_KINDS:
                t.add_row(f"   {rel} AUC vs {kind}, embedding cosine",
                          _fmt_ci(drc[rel][kind]["auc_observed_vs_corrupted"], drc[rel][kind]["auc_ci95"]), "")
    console.print(t)
    return out


def _fmt_ci(v, ci):
    if not isinstance(v, (int, float)):
        return "-"
    return f"{v:.3f} [{ci[0]:.3f}–{ci[1]:.3f}]" if ci else f"{v:.3f}"


def run_axiom_satisfaction_analysis(axioms, entity_to_id=None):
    """Load the trained LTN, score axioms and compare against baselines."""
    console.print("\n[bold]Axiom satisfaction analysis[/bold]")

    from scripts.train_ltn import checkpoint_path as _ckpt_path
    checkpoint_path = CHECKPOINT_DIR / _ckpt_path().name
    if not checkpoint_path.exists():
        console.print("  [yellow]No checkpoint found — run Phase 4 first[/yellow]")
        return {"status": "checkpoint_missing", "n_axioms": len(axioms)}

    try:
        import torch
        from scripts.train_ltn import build_model_from_checkpoint

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model = build_model_from_checkpoint(checkpoint)
    except Exception as e:
        console.print(f"  [yellow]Model load failed: {e}[/yellow]")
        return {"status": "model_load_failed", "n_axioms": len(axioms)}

    if entity_to_id is None:
        map_path = EMB_DIR / "pykeen_entity_map.json"
        entity_to_id = json.loads(map_path.read_text()) if map_path.exists() else {}

    # F4a: score the same axioms the model was trained on (ungrounded ones
    # are satisfied for free and would inflate every satisfaction number).
    grounding_filter = None
    if checkpoint.get("require_grounded"):
        from scripts.train_ltn import ground_filter

        n_before = len(axioms)
        axioms, dropped = ground_filter(axioms, entity_to_id)
        grounding_filter = {"n_before": n_before, "n_after": len(axioms), "dropped": dropped}
        console.print(f"  Ungrounded axioms left out (F4a): {n_before - len(axioms):,} "
                      f"of {n_before:,}")

    test_axioms = [a for a in axioms if a.get("split") == "test"]
    if not test_axioms:
        console.print("  [yellow]No held-out split in the axiom file — "
                      "discrimination is computed on ALL axioms (in-sample).[/yellow]")
    eval_axioms = test_axioms or axioms

    per_axiom = score_axioms(model, axioms)
    sat_summary = summarize_satisfaction(per_axiom, axioms)
    sat_summary["status"] = "ok"
    sat_summary["grounding_filter"] = grounding_filter
    sat_summary["per_axiom"] = per_axiom
    sat_summary["held_out"] = summarize_satisfaction(per_axiom, test_axioms) if test_axioms else None

    # Baselines -----------------------------------------------------------
    untrained = _untrained_like(model)
    per_axiom_untrained = score_axioms(untrained, eval_axioms)
    corrupted = corrupt_axioms(axioms)
    corrupted_eval = [c for c in corrupted
                      if c["corrupted_from"] in {a["axiom_id"] for a in eval_axioms}]
    per_corrupt_trained = score_axioms(model, corrupted_eval)
    per_corrupt_untrained = score_axioms(untrained, corrupted_eval)

    inst_true = instance_scores(model, eval_axioms, entity_to_id)
    inst_corrupt = instance_scores(model, corrupted_eval, entity_to_id)
    inst_true_u = instance_scores(untrained, eval_axioms, entity_to_id)
    inst_corrupt_u = instance_scores(untrained, corrupted_eval, entity_to_id)
    cosine = EmbeddingCosineModel(model, entity_to_id) if model.entity_embeddings is not None else None
    # F6: instance AUC also at the epoch chosen on validation instance AUC.
    inst_model, inst_ckpt = load_part_checkpoint(checkpoint, "instance")
    inst_true_p = instance_scores(inst_model, eval_axioms, entity_to_id) if inst_model else {}
    inst_corrupt_p = instance_scores(inst_model, corrupted_eval, entity_to_id) if inst_model else {}
    inst_true_c = instance_scores(cosine, eval_axioms, entity_to_id) if cosine else {}
    inst_corrupt_c = instance_scores(cosine, corrupted_eval, entity_to_id) if cosine else {}

    sat_summary["evaluated_on"] = "held_out_test_split" if test_axioms else "all_axioms_in_sample"
    sat_summary["baselines"] = {
        "untrained_model": summarize_satisfaction(per_axiom_untrained, eval_axioms),
        "corrupted_axioms_trained_model": summarize_satisfaction(per_corrupt_trained, corrupted_eval),
    }
    sat_summary["discrimination"] = {
        "note": "ROC-AUC of true vs corrupted positive axioms; 0.5 = chance.",
        "quantified_trained": discrimination(per_axiom, per_corrupt_trained, eval_axioms, corrupted_eval),
        "quantified_untrained": discrimination(per_axiom_untrained, per_corrupt_untrained,
                                               eval_axioms, corrupted_eval),
        "instance_trained": discrimination(inst_true, inst_corrupt, eval_axioms, corrupted_eval),
        "instance_untrained": discrimination(inst_true_u, inst_corrupt_u, eval_axioms, corrupted_eval),
        "instance_cosine": discrimination(inst_true_c, inst_corrupt_c, eval_axioms, corrupted_eval),
    }
    if inst_model is not None:
        sat_summary["discrimination"]["instance_part_checkpoint"] = {
            **discrimination(inst_true_p, inst_corrupt_p, eval_axioms, corrupted_eval),
            "epoch": inst_ckpt.get("epoch"), "selected_by": inst_ckpt.get("selected_by")}

    held = sat_summary["held_out"] or sat_summary
    base = sat_summary["baselines"]["untrained_model"]
    t = Table(title=f"Axiom satisfaction ({sat_summary['evaluated_on']})")
    t.add_column("Metric", style="bold")
    t.add_column("Trained", justify="right")
    t.add_column("Untrained", justify="right")
    t.add_column("Corrupted axioms", justify="right")
    cor = sat_summary["baselines"]["corrupted_axioms_trained_model"]

    def _f(v):
        return f"{v:.4f}" if isinstance(v, (int, float)) else "-"

    t.add_row("Mean satisfaction", _f(held["mean_satisfaction"]),
              _f(base["mean_satisfaction"]), _f(cor["mean_satisfaction"]))
    t.add_row("Fraction ≥ 0.8", _f(held["fraction_satisfied_80"]),
              _f(base["fraction_satisfied_80"]), _f(cor["fraction_satisfied_80"]))
    console.print(t)

    d = sat_summary["discrimination"]
    dt = Table(title="True vs corrupted discrimination (ROC-AUC, 0.5 = chance)")
    dt.add_column("Score", style="bold")
    dt.add_column("Trained", justify="right")
    dt.add_column("Untrained", justify="right")
    dt.add_row("Quantified ∀ satisfaction", _f(d["quantified_trained"]["auc"]),
               _f(d["quantified_untrained"]["auc"]))
    dt.add_row("Instance B(e_A) (IsA/Synonym)", _f(d["instance_trained"]["auc"]),
               _f(d["instance_untrained"]["auc"]))
    dt.add_row("Instance, embedding cosine (no training)", _f(d["instance_cosine"]["auc"]), "")
    if "instance_part_checkpoint" in d:
        dt.add_row(f"Instance, checkpoint best on val. instance AUC "
                   f"(epoch {d['instance_part_checkpoint']['epoch']})",
                   _f(d["instance_part_checkpoint"]["auc"]), "")
    console.print(dt)

    rt = Table(title="Satisfaction by relation type (all axioms, trained)")
    rt.add_column("Relation type", style="bold")
    rt.add_column("Count", justify="right")
    rt.add_column("Mean sat.", justify="right")
    rt.add_column("≥ 0.8", justify="right")
    for rel, r in sat_summary["by_relation_type"].items():
        rt.add_row(rel, str(r["count"]), _f(r["mean_satisfaction"]),
                   f"{r['n_satisfied_80']}/{r['count']}")
    console.print(rt)

    if sat_summary["consistency"]["n_failed_positive_constraints"]:
        console.print(
            f"  [red]Failed positive constraints (IsA/Synonym/domain): "
            f"{sat_summary['consistency']['n_failed_positive_constraints']}[/red]"
        )

    concept_split = bool(checkpoint.get("concept_split", False))
    if concept_split:
        sat_summary["concept_test"] = concept_test_analysis(
            model, untrained, axioms, corrupted, per_axiom, entity_to_id)
    sat_summary["relational"] = run_relational_evaluation(
        model, untrained, axioms, entity_to_id, concept_split=concept_split,
        own_axioms=checkpoint.get("dr_train_axioms") or None)
    sat_summary["model"] = {
        "epoch": checkpoint.get("epoch"),
        "relational_facts": checkpoint.get("relational_facts", "none"),
        "axiom_weight": checkpoint.get("axiom_weight", 1.0),
        "require_grounded": checkpoint.get("require_grounded", False),
        "class_negatives": checkpoint.get("class_negatives", 0),
        "shared_predicates": checkpoint.get("shared_predicates", False),
        "entity_features": checkpoint.get("entity_features", "kge"),
        "weight_decay": checkpoint.get("weight_decay", 0.0),
        "n_extra_train_axioms": checkpoint.get("n_extra_train_axioms", 0),
        "dr_axioms": checkpoint.get("dr_axioms", "thesis"),
        "steps_per_epoch": checkpoint.get("steps_per_epoch"),
        "extra_axiom_batch": checkpoint.get("extra_axiom_batch", 0),
        "extra_axiom_types": checkpoint.get("extra_axiom_types"),
        "validation_score": checkpoint.get("validation_score"),
        "run_name": checkpoint.get("run_name", ""),
        "seed": checkpoint.get("seed"),
        "split_seed": checkpoint.get("split_seed"),
        "concept_split": concept_split,
    }
    return sat_summary


def concept_test_analysis(model, untrained, axioms, corrupted, per_axiom, entity_to_id):
    """
    Concept-split experiment: axioms about held-out concepts, of which the
    model saw nothing but the KG vector. Same measures as the main test.
    """
    cx = [a for a in axioms if a.get("split") == "concept_test"]
    ids = {a["axiom_id"] for a in cx}
    cc = [c for c in corrupted if c["corrupted_from"] in ids]
    out = {
        "n_axioms": len(cx),
        "satisfaction": summarize_satisfaction(per_axiom, cx),
        "quantified_trained": discrimination(per_axiom, score_axioms(model, cc), cx, cc),
        "instance_trained": discrimination(instance_scores(model, cx, entity_to_id),
                                           instance_scores(model, cc, entity_to_id), cx, cc),
        "instance_untrained": discrimination(instance_scores(untrained, cx, entity_to_id),
                                             instance_scores(untrained, cc, entity_to_id), cx, cc),
    }
    console.print(f"  Concept test ({len(cx)} axioms about held-out concepts): instance AUC "
                  f"{_fmt_ci(out['instance_trained']['auc'], out['instance_trained']['auc_ci95'])} "
                  f"(untrained {_fmt_ci(out['instance_untrained']['auc'], out['instance_untrained']['auc_ci95'])})")
    return out


# ── Source comparison ─────────────────────────────────────────────────────


def compare_axiom_sources(axioms):
    by_src = defaultdict(list)
    for ax in axioms:
        by_src[ax.get("source", "unknown")].append(ax)

    comparison = {}
    for src, axs in by_src.items():
        confs = [ax.get("confidence", 0.5) for ax in axs]
        rel_dist = defaultdict(int)
        for ax in axs:
            rel_dist[ax.get("relation_type", "unknown")] += 1
        comparison[src] = {
            "count": len(axs),
            "mean_confidence": round(float(np.mean(confs)), 3),
            "unique_subjects": len({ax.get("subject") for ax in axs}),
            "unique_objects": len({ax.get("object") for ax in axs}),
            "relation_distribution": dict(rel_dist),
        }

    t = Table(title="Axiom sources")
    t.add_column("Source", style="bold")
    t.add_column("Count", justify="right")
    t.add_column("Mean conf.", justify="right")
    t.add_column("Unique subjects", justify="right")
    t.add_column("Unique objects", justify="right")
    for src, d in comparison.items():
        t.add_row(src, str(d["count"]), f"{d['mean_confidence']:.3f}",
                  str(d["unique_subjects"]), str(d["unique_objects"]))
    console.print(t)
    return comparison


# ── Report ─────────────────────────────────────────────────────────────────


def _fmt(v):
    return f"{v:.4f}" if isinstance(v, (int, float)) else "n/a"


def build_report(all_results):
    sat = all_results["axiom_satisfaction"]
    lines = [
        "KG-LTN — Evaluation Report",
        "=" * 42,
        f"Date: {all_results['timestamp']}",
        f"Axioms evaluated: {all_results['n_axioms']}",
        f"Status: {sat.get('status')}",
    ]
    m = sat.get("model") or {}
    if m:
        lines.append(f"Model: epoch {m.get('epoch')}, relational facts = {m.get('relational_facts')}, "
                     f"training seed {m.get('seed')}, split seed {m.get('split_seed')}"
                     + (", CONCEPT SPLIT" if m.get("concept_split") else "")
                     + (", FACTS-ONLY BASELINE (no axioms in the loss)"
                        if m.get("axiom_weight", 1.0) <= 0 else ""))
    gf = sat.get("grounding_filter")
    if gf:
        lines.append(f"Ungrounded axioms left out (F4a): {gf['n_before'] - gf['n_after']} "
                     f"of {gf['n_before']}; {gf['n_after']} scored")
    if m.get("shared_predicates"):
        lines.append("Predicate networks: shared (F3)")
    if m.get("entity_features", "kge") != "kge":
        lines.append(f"Entity features (F5): {m['entity_features']} "
                     "(text = bge-small vectors of the concept labels)")
    if m.get("weight_decay"):
        lines.append(f"Weight decay (F6): {m['weight_decay']}")
    if m.get("n_extra_train_axioms"):
        lines.append(f"Extra train axioms (F6 axiom budget): {m['n_extra_train_axioms']:,}, "
                     f"{m.get('extra_axiom_batch')} per step on top of the base batch; "
                     "test axioms unchanged"
                     + (f"; types {', '.join(m['extra_axiom_types'])}"
                        if m.get("extra_axiom_types") else ""))
    if m.get("class_negatives"):
        lines.append(f"Class negatives in training (F4b): {m['class_negatives']:,}")
    lines += ["Intervals in [ ] are 95% bootstrap confidence intervals.", ""]
    if sat.get("status") != "ok":
        return "\n".join(lines)
    held = sat.get("held_out") or sat
    base = sat["baselines"]["untrained_model"]
    cor = sat["baselines"]["corrupted_axioms_trained_model"]
    d = sat["discrimination"]
    ci = lambda v, c: _fmt_ci(v, c)  # noqa: E731
    lines += [
        f"Axiom satisfaction ({sat['evaluated_on']}, ∀ over full entity domain)",
        "-" * 42,
        f"  Trained model    mean {ci(held['mean_satisfaction'], held.get('mean_satisfaction_ci95'))}"
        f"   ≥0.8 {_fmt(held['fraction_satisfied_80'])}",
        f"  Untrained model  mean {ci(base['mean_satisfaction'], base.get('mean_satisfaction_ci95'))}"
        f"   ≥0.8 {_fmt(base['fraction_satisfied_80'])}",
        f"  Corrupted axioms mean {ci(cor['mean_satisfaction'], cor.get('mean_satisfaction_ci95'))}"
        f"   ≥0.8 {_fmt(cor['fraction_satisfied_80'])}",
        "",
        "True vs corrupted discrimination (ROC-AUC, 0.5 = chance)",
        "-" * 42,
        f"  Quantified satisfaction: trained {ci(d['quantified_trained']['auc'], d['quantified_trained'].get('auc_ci95'))}"
        f"   untrained {ci(d['quantified_untrained']['auc'], d['quantified_untrained'].get('auc_ci95'))}",
        f"  Instance B(e_A):         trained {ci(d['instance_trained']['auc'], d['instance_trained'].get('auc_ci95'))}"
        f"   untrained {ci(d['instance_untrained']['auc'], d['instance_untrained'].get('auc_ci95'))}"
        f"   (n={d['instance_trained']['n_true']} true / {d['instance_trained']['n_corrupted']} corrupted)",
    ]
    dc = d.get("instance_cosine") or {}
    if dc.get("auc") is not None:
        lines.append(f"  Instance, embedding cosine (no training): "
                     f"{ci(dc['auc'], dc.get('auc_ci95'))}   (same items; cos(e_A, e_B))")
    dp = d.get("instance_part_checkpoint") or {}
    if dp.get("auc") is not None:
        lines.append(f"  Instance, checkpoint best on validation instance AUC (epoch {dp['epoch']}): "
                     f"{ci(dp['auc'], dp.get('auc_ci95'))}")
    lines += [
        "",
        "Satisfaction by relation type (all axioms, trained)",
        "-" * 42,
    ]
    lines += [
        f"  {rel}: {r['n_satisfied_80']}/{r['count']} ≥ 0.8 (mean {_fmt(r['mean_satisfaction'])})"
        for rel, r in sat.get("by_relation_type", {}).items()
    ]
    ct = sat.get("concept_test")
    if ct:
        lines += [
            "",
            f"Concept test: {ct['n_axioms']} axioms about held-out concepts (only their KG vector was seen)",
            "-" * 42,
            f"  Mean satisfaction {ci(ct['satisfaction']['mean_satisfaction'], ct['satisfaction'].get('mean_satisfaction_ci95'))}",
            f"  Quantified AUC    {ci(ct['quantified_trained']['auc'], ct['quantified_trained'].get('auc_ci95'))}",
            f"  Instance AUC      trained {ci(ct['instance_trained']['auc'], ct['instance_trained'].get('auc_ci95'))}"
            f"   untrained {ci(ct['instance_untrained']['auc'], ct['instance_untrained'].get('auc_ci95'))}",
        ]
    rel = sat.get("relational") or {}
    if rel.get("status") == "ok":
        g, gu = rel["trained"]["grounding"], rel["untrained"]["grounding"]
        dr, dru = rel["trained"]["domain_range"], rel["untrained"]["domain_range"]
        lines += [
            "",
            f"Relational grounding — {rel['evaluated_on']}: {rel['n_eval_triples']} triples",
            "-" * 42,
            f"  {'':44s}{'trained':>26s}{'untrained':>26s}",
            f"  {'1. Positive grounding: mean R(s,o)':44s}"
            f"{ci(g['positive_mean'], g['positive_mean_ci95']):>26s}"
            f"{ci(gu['positive_mean'], gu['positive_mean_ci95']):>26s}",
        ]
        for kind in NEG_KINDS:
            lines.append(f"  {'2. AUC observed vs ' + kind + ' negatives':44s}"
                         f"{ci(g[kind]['auc_observed_vs_corrupted'], g[kind]['auc_ci95']):>26s}"
                         f"{ci(gu[kind]['auc_observed_vs_corrupted'], gu[kind]['auc_ci95']):>26s}")
        for r_ in ("PositiveDomain", "PositiveRange"):
            for kind in NEG_KINDS:
                lines.append(f"  {'3. ' + r_ + ' AUC vs ' + kind:44s}"
                             f"{ci(dr[r_][kind]['auc_observed_vs_corrupted'], dr[r_][kind]['auc_ci95']):>26s}"
                             f"{ci(dru[r_][kind]['auc_observed_vs_corrupted'], dru[r_][kind]['auc_ci95']):>26s}")
        lines.append(f"  {'   R(s,o) → consequent, observed pairs':44s}"
                     f"{ci(dr['implication_mean_observed'], dr['implication_mean_ci95']):>26s}"
                     f"{ci(dru['implication_mean_observed'], dru['implication_mean_ci95']):>26s}")
        drc = (rel.get("cosine") or {}).get("domain_range")
        if drc:
            lines.append("  Embedding cosine baseline (no training; class C scored by cos(e_x, e_C)):")
            for r_ in ("PositiveDomain", "PositiveRange"):
                for kind in NEG_KINDS:
                    lines.append(f"  {'3. ' + r_ + ' AUC vs ' + kind:44s}"
                                 f"{ci(drc[r_][kind]['auc_observed_vs_corrupted'], drc[r_][kind]['auc_ci95']):>26s}")
        own, own_c = rel["trained"].get("domain_range_own"), (rel.get("cosine") or {}).get("domain_range_own")
        if own:
            lines.append(f"  With the classes of the LLM axioms trained on (LTN_DR_AXIOMS={m.get('dr_axioms')}):")
            for r_ in ("PositiveDomain", "PositiveRange"):
                for kind in NEG_KINDS:
                    c_ = own_c[r_][kind] if own_c else None
                    lines.append(f"  {'3. ' + r_ + ' AUC vs ' + kind:44s}"
                                 f"{ci(own[r_][kind]['auc_observed_vs_corrupted'], own[r_][kind]['auc_ci95']):>26s}"
                                 + (f"   cosine {ci(c_['auc_observed_vs_corrupted'], c_['auc_ci95'])}" if c_ else ""))
        lines += ["  Negatives: sibling = same kind of concept never seen in that role",
                  "  (man rides cat), the hardest; role = any concept never seen in that",
                  "  role (no sibling available); random = any concept (man rides brie)."]
    if m.get("relational_facts", "none") == "none":
        lines += [
            "",
            "NOTE: this model has no relational facts, so its two-place predicates",
            "are ~false everywhere and the PositiveDomain/Range satisfaction above",
            "is (largely) vacuous: 0 → anything is true.",
        ]
    lines += [
        "",
        "Consistency",
        "-" * 16,
        f"  Weak axioms (sat < {WEAK_THRESHOLD}): {sat['consistency']['n_weak_axioms']}",
        f"  Failed positive constraints: {sat['consistency']['n_failed_positive_constraints']}",
        "",
        "Interpretation: satisfaction is only evidence of learned knowledge when it",
        "exceeds the untrained and corrupted baselines and the AUC is clearly > 0.5",
        "(the confidence interval should not include 0.5).",
    ]
    return "\n".join(lines)


# ── Main ───────────────────────────────────────────────────────────────────


def main():
    from scripts.train_ltn import RUN_NAME

    console.print(
        Panel.fit("[bold]KG-LTN — Phase 5: Evaluation[/bold]"
                  + (f"  (run {RUN_NAME})" if RUN_NAME else ""), border_style="blue")
    )
    out_dir = EVAL_DIR / RUN_NAME if RUN_NAME else EVAL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    from scripts.train_ltn import combined_axioms_path
    combined_path = AXIOM_DIR / combined_axioms_path().name
    if combined_path.exists():
        with open(combined_path, encoding="utf-8") as f:
            axioms = json.load(f)
    else:
        axioms = [
            {"axiom_id": "demo_0", "relation_type": "IsA", "subject": "dog",
             "object": "animal", "confidence": 0.9, "source": "demo",
             "natural_language": "Every dog is an animal"},
            {"axiom_id": "demo_1", "relation_type": "IsA", "subject": "car",
             "object": "vehicle", "confidence": 0.9, "source": "rule_based_fallback",
             "natural_language": "Every car is a vehicle"},
        ]
        console.print("[yellow]No axioms_combined.json — using demo axioms (run step 11 first)[/yellow]")

    console.print(f"\nEvaluating {len(axioms)} axioms ...\n")

    thesis_stats = run_thesis_statistics(axioms)
    alignment_stats = run_alignment_metrics()
    sat = run_axiom_satisfaction_analysis(axioms)
    comparison = compare_axiom_sources(axioms)

    all_results = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_axioms": len(axioms),
        "evaluation": (
            "neuro-symbolic axiom validation via LTN satisfaction on held-out axioms, "
            "with untrained-model and corrupted-axiom baselines"
        ),
        "axiom_satisfaction": {k: v for k, v in sat.items() if k != "per_axiom"},
        "axiom_source_comparison": comparison,
        "thesis_statistics": thesis_stats,
        "alignment_metrics": alignment_stats,
    }

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, cls=_NumpyEncoder, ensure_ascii=False)
    with open(out_dir / "per_axiom_satisfaction.json", "w", encoding="utf-8") as f:
        json.dump(sat.get("per_axiom", {}), f, indent=2, cls=_NumpyEncoder)

    (out_dir / "evaluation_report.txt").write_text(build_report(all_results), encoding="utf-8")

    console.print()
    console.print(
        Panel(
            "[bold green]Phase 5 complete![/bold green]\n"
            f"Results saved to [dim]{out_dir}[/dim]\n"
            "Run next: [bold]python scripts/demo.py[/bold]",
            border_style="green",
        )
    )


if __name__ == "__main__":
    main()
