"""
Round 5, item 4 (annotation-only version): predicate prediction.

Downstream use of the learned knowledge, without images. For every Visual
Genome subject-object pair of the evaluation set, hide the predicate and rank
all candidate relations; the gold relations of the pair should come first.

Scorers (higher = more likely), all on the same queries:

  freq        log P(r), the global training frequency of the relation;
  prior       a count baseline from the training triples, no learning:
              log p(r | s) + log p(r | o) - log P(r), with p(r | s) the share of
              r among the training triples with subject s, smoothed towards
              P(r) (an unseen concept backs off to P(r));
  R           the LTN's relation predicate, log R(s, o);
  freq+DR     freq + alpha * DR, the knowledge without pair counts (what is
              left for an unseen concept; DR alone has no base rate and
              prefers narrow relations);
  R+DR        log R(s, o) + alpha * DR;
  prior+DR    prior + alpha * (log D_r(s) + log G_r(o)), the domain/range
              knowledge: D_r(s) is the consequent of r's PositiveDomain axioms
              at s (max over each axiom's classes, mean over the axioms),
              G_r(o) likewise for PositiveRange; each log term is centred on
              its mean over all concepts, so it says "s fits r's domain better
              than a typical concept" (0 where r has no such axiom);
  prior+R     prior + beta * log R(s, o);
  prior+R+DR  both.

DR is computed with each model's own class predicates, and with the
embedding-cosine baseline, so the same axioms (the same knowledge) are used by
every model; the comparison measures how well the class predicates were
learned. alpha and beta are tuned on the validation pairs (MRR), then fixed.

Metrics, with the filtered rank of each gold relation (other gold relations of
the pair removed): MRR, Recall@1/5/10, mean per-predicate Recall@5 (mR@5,
the scene-graph metric that rewards rare predicates), and MRR on the tail
(gold relation outside the 10 most frequent). 95 % intervals and paired
differences from a bootstrap over pairs; with several seeds, the mean over
seeds with the same resamples.

Two settings:
  standard   tune on the val pairs, evaluate on the test pairs (pairs never
             trained on; the concepts are known);
  --concepts the held-out-concept checkpoints: evaluate on every triple with
             a held-out concept (never trained on), tune on the val pairs
             without one; the prior is counted without held-out triples, so
             for an unseen concept it falls back to P(r).

Usage:
    python scripts/predicate_ranking.py [--seeds 42,43,44]
    python scripts/predicate_ranking.py --concepts
    python scripts/predicate_ranking.py --smoke      (tiny run, one seed)
"""
import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EVAL = ROOT / "data" / "evaluation"
OUT_DIR = EVAL / "predicate_ranking"
EPS = 1e-6
N_HEAD = 10
ALPHAS = (0.0, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
BETAS = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
SMOOTH = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0)

# {config: {seed: checkpoint}}
STANDARD = {
    "axioms": {s: EVAL / "f5_both_seeds_2026-11-22/checkpoints" / f"ltn_best_pos_neg_s{s}.pt" for s in (42, 43, 44)},
    "facts_only": {s: EVAL / "f5_both_seeds_2026-11-22/checkpoints" / f"ltn_best_pos_neg_noax_s{s}.pt" for s in (42, 43, 44)},
    "isa_axioms": {42: EVAL / "axiom_type_filter_2026-11-24/checkpoints/ltn_best_pos_neg_isa.pt",
                   **{s: EVAL / "isa_seeds_2026-11-25/checkpoints" / f"ltn_best_pos_neg_s{s}.pt" for s in (43, 44)}},
    "isa_facts_only": {s: EVAL / "isa_seeds_2026-11-25/checkpoints" / f"ltn_best_pos_neg_noax_s{s}.pt" for s in (42, 43, 44)},
}
_HC = EVAL / "heldout_concepts_2026-11-26/checkpoints"
CONCEPTS = {
    "axioms": {42: _HC / "ltn_best_pos_neg_noextra_concepts.pt"},
    "facts_only": {42: _HC / "ltn_best_pos_neg_noax_noextra_concepts.pt"},
    "isa_axioms": {42: _HC / "ltn_best_pos_neg_isa_concepts.pt"},
    "isa_facts_only": {42: _HC / "ltn_best_pos_neg_noax_isa_concepts.pt"},
}
COMPARISONS = (  # (label, (scorer, config a), (scorer, config b))
    ("freq+DR - freq, no extras", ("freq+DR", "axioms"), ("freq", None)),
    ("freq+DR: axioms - facts only", ("freq+DR", "axioms"), ("freq+DR", "facts_only")),
    ("freq+DR: axioms - cosine", ("freq+DR", "axioms"), ("freq+DR", "cosine")),
    ("R+DR - R, no extras", ("R+DR", "axioms"), ("R", "axioms")),
    ("R+DR: axioms - facts only", ("R+DR", "axioms"), ("R+DR", "facts_only")),
    ("prior+DR - prior, no extras", ("prior+DR", "axioms"), ("prior", None)),
    ("prior+DR: axioms - facts only", ("prior+DR", "axioms"), ("prior+DR", "facts_only")),
    ("prior+DR: axioms - cosine", ("prior+DR", "axioms"), ("prior+DR", "cosine")),
    ("prior+DR: no extras - IsA (axioms)", ("prior+DR", "axioms"), ("prior+DR", "isa_axioms")),
    ("prior+R+DR - prior, no extras", ("prior+R+DR", "axioms"), ("prior", None)),
    ("prior+R+DR: axioms - facts only", ("prior+R+DR", "axioms"), ("prior+R+DR", "facts_only")),
    ("prior+R - prior, no extras", ("prior+R", "axioms"), ("prior", None)),
    ("R: axioms - facts only", ("R", "axioms"), ("R", "facts_only")),
    ("R: IsA axioms - IsA facts only", ("R", "isa_axioms"), ("R", "isa_facts_only")),
    ("prior+R: axioms - facts only", ("prior+R", "axioms"), ("prior+R", "facts_only")),
    ("prior+R: IsA axioms - IsA facts only", ("prior+R", "isa_axioms"), ("prior+R", "isa_facts_only")),
    ("prior - freq", ("prior", None), ("freq", None)),
)


# ── Queries ──────────────────────────────────────────────────────────────


def split_facts(facts, concepts):
    """(train positives for the prior, tuning positives, evaluation positives)."""
    if not concepts:
        return facts["train"]["positive"], facts["val"]["positive"], facts["test"]["positive"]
    train = [t for t in facts["train"]["positive"] if not t.get("heldout_concept")]
    tune = [t for t in facts["val"]["positive"] if not t.get("heldout_concept")]
    ev = [t for s in ("train", "val", "test") for t in facts[s]["positive"] if t.get("heldout_concept")]
    return train, tune, ev


def build_pairs(positives, rel_index, has_entity):
    """[(s, o, frozenset(gold relation indices))] over pairs with known entities."""
    gold = defaultdict(set)
    for t in positives:
        if t["rel"] in rel_index and has_entity(t["s"]) and has_entity(t["o"]):
            gold[(t["s"], t["o"])].add(rel_index[t["rel"]])
    return [(s, o, frozenset(g)) for (s, o), g in sorted(gold.items())]


# ── Count scorers ────────────────────────────────────────────────────────


class Prior:
    """Count baseline from training triples (one count per fact)."""

    def __init__(self, train, rel_index):
        n = len(rel_index)
        self.n = n
        rc = np.zeros(n)
        self.sc, self.oc = defaultdict(lambda: np.zeros(n)), defaultdict(lambda: np.zeros(n))
        for t in train:
            j = rel_index.get(t["rel"])
            if j is None:
                continue
            rc[j] += 1
            self.sc[t["s"]][j] += 1
            self.oc[t["o"]][j] += 1
        self.p = (rc + 1.0) / (rc.sum() + n)
        self.rel_counts = rc

    def _cond(self, table, key, k):
        c = table[key] if key in table else np.zeros(self.n)
        return (c + k * self.p) / (c.sum() + k)

    def freq(self, pairs):
        return np.tile(np.log(self.p), (len(pairs), 1))

    def score(self, pairs, k=1.0):
        out = np.empty((len(pairs), self.n))
        lp = np.log(self.p)
        for i, (s, o, _) in enumerate(pairs):
            out[i] = np.log(self._cond(self.sc, s, k)) + np.log(self._cond(self.oc, o, k)) - lp
        return out


# ── Model scorers ────────────────────────────────────────────────────────


def dr_axioms(axioms, rel_index):
    """{(rel index, 'PositiveDomain'|'PositiveRange'): [[class, ...], ...]}."""
    from scripts.train_ltn import KGLTNModel
    out = defaultdict(list)
    for ax in axioms:
        if ax.get("arity", 1) == 2 and ax.get("relation_type") in ("PositiveDomain", "PositiveRange"):
            j = rel_index.get(KGLTNModel._norm(ax.get("subject", "")))
            if j is not None:
                classes = [KGLTNModel._norm(c) for c in (ax.get("objects") or [ax.get("object", "")])]
                out[(j, ax["relation_type"])].append(classes)
    return out


def model_matrices(model, pairs, rels, dr, e2i, ref_ids, relations=True):
    """
    (log R [pairs x rels] or None, DR [pairs x rels]) with
    DR = log D_r(s) + log G_r(o), each term centred on its mean over the
    reference concepts `ref_ids` (all concepts of the relational facts; no
    labels), so a relation with broad classes is not preferred for every pair
    and a relation without the axiom scores 0 (neutral).
    `model` is an LTN or an EmbeddingCosineModel (cosine c mapped to (c+1)/2).
    """
    import torch
    from scripts.train_ltn import entity_id

    cosine = not hasattr(model, "relations")
    s_ids = torch.tensor([entity_id(e2i, p[0]) for p in pairs])
    o_ids = torch.tensor([entity_id(e2i, p[1]) for p in pairs])
    uniq, inv = torch.unique(torch.cat([s_ids, o_ids]), return_inverse=True)
    si, oi = inv[: len(pairs)], inv[len(pairs):]
    n_u = len(uniq)
    with torch.no_grad():
        emb = model.entity_embeddings(torch.cat([uniq, torch.as_tensor(ref_ids)]))
        cls_cache = {}

        def cls(name):
            if name not in cls_cache:
                p = model._safe_pred(name)
                v = None if p is None else p(emb).reshape(-1).float()
                if v is not None and cosine:
                    v = (v + 1.0) / 2.0
                cls_cache[name] = v
            return cls_cache[name]

        def consequent(j, rel_type):
            vals = []
            for classes in dr.get((j, rel_type), []):
                vs = [v for v in (cls(c) for c in classes) if v is not None]
                if vs:
                    vals.append(torch.stack(vs).max(dim=0).values)
            return torch.stack(vals).mean(dim=0) if vals else None

        log_dr = np.zeros((len(pairs), len(rels)))
        for j in range(len(rels)):
            for rel_type, idx in (("PositiveDomain", si), ("PositiveRange", oi)):
                c = consequent(j, rel_type)
                if c is not None:
                    lc = np.log(np.clip(c.numpy(), EPS, 1.0))
                    log_dr[:, j] += lc[idx.numpy()] - lc[n_u:].mean()
        log_r = None
        if relations and not cosine:
            es, eo = emb[si], emb[oi]
            log_r = np.zeros((len(pairs), len(rels)))
            for j, rel in enumerate(rels):
                net = model._safe_rel(rel)
                v = np.full(len(pairs), 0.5) if net is None else net(es, eo).reshape(-1).float().numpy()
                log_r[:, j] = np.log(np.clip(v, EPS, 1.0))
    return log_r, log_dr


# ── Ranking metrics ──────────────────────────────────────────────────────


def ranks(scores, pairs):
    """Filtered rank per (pair, gold relation): ties count half. Returns
    (rank array, pair index array, gold relation array)."""
    rk, pi, gj = [], [], []
    for i, (_, _, gold) in enumerate(pairs):
        row = scores[i]
        mask = np.ones(row.shape[0], dtype=bool)
        mask[list(gold)] = False
        others = row[mask]
        for g in sorted(gold):
            rk.append(1.0 + (others > row[g]).sum() + 0.5 * (others == row[g]).sum())
            pi.append(i)
            gj.append(g)
    return np.array(rk), np.array(pi), np.array(gj)


METRICS = ("MRR", "R@1", "R@5", "R@10", "mR@5", "tail MRR")


def metric_matrix(rk, gj, head, W=None):
    """
    METRICS of the query ranks `rk` under query weights W [B x Q] (bootstrap
    multiplicities; None = each query once). Returns [B x len(METRICS)].
    mR@5 averages Recall@5 over the predicates present in each resample.
    """
    W = np.ones((1, len(rk))) if W is None else np.atleast_2d(W)
    tot = W.sum(axis=1)
    cols = [W @ (1.0 / rk) / tot] + [W @ (rk <= k).astype(float) / tot for k in (1, 5, 10)]
    onehot = np.zeros((len(rk), int(gj.max()) + 1))
    onehot[np.arange(len(rk)), gj] = 1.0
    cnt, hit = W @ onehot, (W * (rk <= 5)) @ onehot
    with np.errstate(invalid="ignore", divide="ignore"):
        cols.append(np.nanmean(np.where(cnt > 0, hit / cnt, np.nan), axis=1))
    tail = (~np.isin(gj, list(head))).astype(float)
    cols.append((W * tail) @ (1.0 / rk) / np.maximum(W @ tail, 1e-12))
    return np.stack(cols, axis=1)


def metrics(rk, gj, head):
    return dict(zip(METRICS, metric_matrix(rk, gj, head)[0].tolist()))


def boot_weights(pi, n_pairs, n_boot, seed=0):
    """Per-query multiplicities from resampling pairs, shape [n_boot, n_queries]."""
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, len(pi)))
    for b in range(n_boot):
        out[b] = np.bincount(rng.integers(0, n_pairs, n_pairs), minlength=n_pairs)[pi]
    return out


# ── Tuning ───────────────────────────────────────────────────────────────


def combine(base, log_r=None, log_dr=None, beta=0.0, alpha=0.0):
    s = base.copy()
    if log_r is not None and beta:
        s += beta * log_r
    if log_dr is not None and alpha:
        s += alpha * log_dr
    return s


def tune(base, pairs, log_r=None, log_dr=None, alphas=ALPHAS, betas=BETAS):
    """(alpha, beta) with the best validation MRR."""
    best = (-1.0, 0.0, 0.0)
    for a, b in itertools.product(alphas if log_dr is not None else (0.0,),
                                  betas if log_r is not None else (0.0,)):
        rk, _, _ = ranks(combine(base, log_r, log_dr, b, a), pairs)
        m = float(np.mean(1.0 / rk))
        if m > best[0] + 1e-12:
            best = (m, a, b)
    return best[1], best[2]


# ── Main ─────────────────────────────────────────────────────────────────


def load_inputs():
    from scripts import evaluate as ev
    from scripts.train_ltn import ground_filter, combined_axioms_path, RELATIONAL_FACTS_PATH
    from src import relational_grounding as rg

    axioms = json.load(open(ev.AXIOM_DIR / combined_axioms_path().name, encoding="utf-8"))
    e2i = json.loads((ev.EMB_DIR / "pykeen_entity_map.json").read_text())
    axioms, _ = ground_filter(axioms, e2i)
    return axioms, e2i, rg.load(RELATIONAL_FACTS_PATH)


def run(configs, concepts=False, n_boot=1000, limit=None, log=print):
    import torch
    from scripts import evaluate as ev
    from scripts.train_ltn import build_model_from_checkpoint, entity_id

    axioms, e2i, facts = load_inputs()
    models = {(c, s): build_model_from_checkpoint(torch.load(p, map_location="cpu", weights_only=False))
              for c, seeds in configs.items() for s, p in seeds.items()}
    for m in models.values():
        m.eval()
    # Candidates: relations with training facts and a network in every model.
    train, tune_pos, eval_pos = split_facts(facts, concepts)
    with_net = set.intersection(*[{r for r in {t["rel"] for t in train} if m._safe_rel(r) is not None}
                                  for m in models.values()])
    rels = sorted(with_net)
    rel_index = {r: j for j, r in enumerate(rels)}
    has = lambda n: entity_id(e2i, n) is not None
    tune_pairs, eval_pairs = build_pairs(tune_pos, rel_index, has), build_pairs(eval_pos, rel_index, has)
    if limit:
        tune_pairs, eval_pairs = tune_pairs[:limit], eval_pairs[:limit]
    prior = Prior(train, rel_index)
    head = set(np.argsort(-prior.rel_counts)[:N_HEAD].tolist())
    dr = dr_axioms(axioms, rel_index)
    ref_ids = sorted({i for s in ("train", "val", "test") for k in ("positive", "negative")
                      for t in facts[s][k] for n in (t["s"], t["o"]) if (i := entity_id(e2i, n)) is not None})
    n_dr = sum(1 for j in range(len(rels)) if (j, "PositiveDomain") in dr or (j, "PositiveRange") in dr)
    log(f"Candidates: {len(rels)} relations ({n_dr} with domain/range axioms); "
        f"tuning pairs {len(tune_pairs):,}, evaluation pairs {len(eval_pairs):,} "
        f"({sum(len(p[2]) for p in eval_pairs):,} queries)")

    k = max(SMOOTH, key=lambda k: float(np.mean(1.0 / ranks(prior.score(tune_pairs, k), tune_pairs)[0])))
    base_t, base_e = prior.score(tune_pairs, k), prior.score(eval_pairs, k)
    freq_t, freq_e = prior.freq(tune_pairs), prior.freq(eval_pairs)
    scores = {("freq", None, None): freq_e, ("prior", None, None): base_e}
    params = {"prior smoothing k": k}
    seeds = sorted({s for _, s in models})
    for (c, s), m in models.items():
        lr_t, ldr_t = model_matrices(m, tune_pairs, rels, dr, e2i, ref_ids)
        lr_e, ldr_e = model_matrices(m, eval_pairs, rels, dr, e2i, ref_ids)
        scores[("R", c, s)] = lr_e
        a, _ = tune(freq_t, tune_pairs, None, ldr_t)  # global frequency + knowledge, no pair counts
        scores[("freq+DR", c, s)] = combine(freq_e, None, ldr_e, 0.0, a)
        params[f"freq+DR {c} s{s}"] = {"alpha": a}
        a, _ = tune(np.zeros_like(lr_t), tune_pairs, lr_t, ldr_t, betas=(1.0,))
        scores[("R+DR", c, s)] = combine(np.zeros_like(lr_e), lr_e, ldr_e, 1.0, a)
        params[f"R+DR {c} s{s}"] = {"alpha": a, "beta": 1.0}
        for name, use_r, use_dr in (("prior+R", True, False), ("prior+DR", False, True), ("prior+R+DR", True, True)):
            a, b = tune(base_t, tune_pairs, lr_t if use_r else None, ldr_t if use_dr else None)
            scores[(name, c, s)] = combine(base_e, lr_e, ldr_e, b, a)
            params[f"{name} {c} s{s}"] = {"alpha": a, "beta": b}
        if c == next(iter(configs)):  # cosine DR on the first config's entity vectors (frozen, the same in all)
            cos = ev.EmbeddingCosineModel(m, e2i)
            _, cdr_t = model_matrices(cos, tune_pairs, rels, dr, e2i, ref_ids, relations=False)
            _, cdr_e = model_matrices(cos, eval_pairs, rels, dr, e2i, ref_ids, relations=False)
            a, _ = tune(base_t, tune_pairs, None, cdr_t)
            scores[("prior+DR", "cosine", s)] = combine(base_e, None, cdr_e, 0.0, a)
            a, _ = tune(freq_t, tune_pairs, None, cdr_t)
            scores[("freq+DR", "cosine", s)] = combine(freq_e, None, cdr_e, 0.0, a)
            params[f"freq+DR cosine s{s}"] = {"alpha": a}
            params[f"prior+DR cosine s{s}"] = {"alpha": a}
        log(f"  scored {c} seed {s}")

    rk = {key: ranks(v, eval_pairs) for key, v in scores.items()}
    _, pi, gj = next(iter(rk.values()))
    W = boot_weights(pi, len(eval_pairs), n_boot)

    def seed_ranks(scorer, config):
        if config is None:
            return [rk[(scorer, None, None)][0]]
        return [rk[(scorer, config, s)][0] for s in seeds if (scorer, config, s) in rk]

    def summary(rs):
        point = {m: float(np.mean([metrics(r, gj, head)[m] for r in rs])) for m in METRICS}
        bs = np.mean([metric_matrix(r, gj, head, W) for r in rs], axis=0)
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        return point, {m: (float(lo[i]), float(hi[i])) for i, m in enumerate(METRICS)}, bs

    rows, boots = {}, {}
    for scorer, config in sorted({(k[0], k[1]) for k in rk}, key=lambda x: (str(x[1]), x[0])):
        rs = seed_ranks(scorer, config)
        point, ci, bs = summary(rs)
        per_seed = {s: metrics(rk[(scorer, config, s)][0], gj, head)["MRR"]
                    for s in seeds if (scorer, config, s) in rk} if config else {}
        rows[f"{scorer} | {config or '-'}"] = {"point": point, "ci95": ci, "per_seed_MRR": per_seed}
        boots[(scorer, config)] = (point, bs)
    diffs = {}
    for label, a, b in COMPARISONS:
        if a not in boots or b not in boots:
            continue
        pa, ba = boots[a]
        pb, bb = boots[b]
        d = ba - bb
        lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
        diffs[label] = {m: (pa[m] - pb[m], float(lo[i]), float(hi[i])) for i, m in enumerate(METRICS)}
    return {"setting": "concepts" if concepts else "standard", "seeds": seeds, "n_relations": len(rels),
            "n_relations_with_dr": n_dr, "n_eval_pairs": len(eval_pairs), "n_queries": int(len(gj)),
            "n_tail_queries": int((~np.isin(gj, list(head))).sum()), "head_relations": [rels[j] for j in sorted(head)],
            "n_boot": n_boot, "params": params, "rows": rows, "differences": diffs}


def report(res):
    lines = [f"Predicate ranking (round 5, annotation-only) - {res['setting']} setting",
             "=" * 60,
             f"{res['n_relations']} candidate relations ({res['n_relations_with_dr']} with domain/range axioms); "
             f"{res['n_eval_pairs']:,} pairs, {res['n_queries']:,} queries ({res['n_tail_queries']:,} tail); "
             f"seeds {', '.join(map(str, res['seeds']))} (mean); bootstrap over pairs, {res['n_boot']} resamples",
             f"Head relations (top {N_HEAD}): {', '.join(res['head_relations'])}", "",
             f"{'scorer | config':34s}" + "".join(f"{m:>17s}" for m in METRICS)]
    for name, r in res["rows"].items():
        lines.append(f"{name:34s}" + "".join(f"{r['point'][m]:>17.3f}" for m in METRICS))
    lines += ["", "95% intervals (MRR, R@5, mR@5, tail MRR):"]
    for name, r in res["rows"].items():
        lines.append(f"  {name:32s} " + "  ".join(
            f"{m} [{r['ci95'][m][0]:.3f}, {r['ci95'][m][1]:.3f}]" for m in ("MRR", "R@5", "mR@5", "tail MRR")))
    lines += ["", "Paired differences [95% CI]:"]
    for label, d in res["differences"].items():
        lines.append(f"  {label:38s} " + "  ".join(
            f"{m} {d[m][0]:+.3f} [{d[m][1]:+.3f}, {d[m][2]:+.3f}]" for m in ("MRR", "R@5", "mR@5", "tail MRR")))
    lines += ["", "Tuned weights (validation MRR): " + json.dumps(res["params"])]
    per_seed = {n: r["per_seed_MRR"] for n, r in res["rows"].items() if len(r["per_seed_MRR"]) > 1}
    if per_seed:
        lines += ["", "MRR per seed:"] + [f"  {n:32s} " + " / ".join(f"{v:.3f}" for v in s.values())
                                          for n, s in per_seed.items()]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Predicate ranking with and without the axioms' knowledge")
    ap.add_argument("--concepts", action="store_true", help="held-out-concept checkpoints and triples")
    ap.add_argument("--seeds", default=None, help="comma-separated subset of seeds, e.g. 42")
    ap.add_argument("--configs", default=None, help="comma-separated subset of configs")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--smoke", action="store_true", help="seed 42, 2 configs, 200 pairs, 50 resamples")
    args = ap.parse_args(argv)

    configs = CONCEPTS if args.concepts else STANDARD
    seeds = {int(s) for s in args.seeds.split(",")} if args.seeds else None
    names = args.configs.split(",") if args.configs else list(configs)
    limit = None
    if args.smoke:
        seeds, names, limit, args.boot = {42}, ["axioms", "facts_only"], 200, 50
    configs = {c: {s: p for s, p in configs[c].items() if seeds is None or s in seeds} for c in names}
    missing = [str(p) for c in configs.values() for p in c.values() if not p.exists()]
    if missing:
        sys.exit("Missing checkpoints:\n  " + "\n  ".join(missing))
    res = run(configs, concepts=args.concepts, n_boot=args.boot, limit=limit)
    text = report(res)
    print("\n" + text)
    out = OUT_DIR / (("concepts" if args.concepts else "standard") + ("_smoke" if args.smoke else ""))
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.txt").write_text(text + "\n", encoding="utf-8")
    (out / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(f"\nSaved {out / 'report.txt'}")


if __name__ == "__main__":
    main()
