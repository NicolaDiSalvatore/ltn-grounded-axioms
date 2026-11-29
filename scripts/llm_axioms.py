"""
Round 5, item 3: LLM-generated domain/range axioms, verified by the pipeline.

Today every axiom comes from rules (step 8). Here an LLM proposes the axioms
and the pipeline acts as a filter that catches the wrong ones:

  1. Generate.  For each Visual Genome relation (asked with its most frequent
                original predicate string and one training example), the LLM
                lists up to 4 classes of typical subjects and of typical
                objects: proposals  r(x, y) -> C(x)  and  r(x, y) -> C(y).
  2. Map.       The class name is mapped to a concept term (WordNet noun or KG
                entity); names that map to nothing are rejected (unmapped).
  3. Check, on training data only:
       symbolic  C must be a WordNet noun, and must not contradict the thesis
                 axioms of r: rejected when C is disjoint from every thesis
                 class of the same relation and role (non-overlapping coarse
                 WordNet categories such as person / artifact / food, or a
                 Disjoint train axiom);
       evidence  coverage = share of r's training arguments (count-weighted)
                 that fall under C (step-6 hierarchy or WordNet, Visual Genome
                 sense); lift = coverage / share of all arguments under C.
                 Passes with coverage >= 0.1 and lift >= 1.5;
       LTN       the trained domain/range model scores C at r's validation
                 arguments vs random negatives (zero-shot for classes
                 it has no predicate for: the shared network's predicate
                 vector from C's KG vector). Passes with AUC >= 0.6.
                 Negatives are the RANDOM ones (base rate): a domain class says
                 "typical subjects are C", which sibling negatives (same kind
                 as the real subject) cannot test.
  4. Evaluate on the held-out TEST triples (never used by any check): an
     axiom holds when C covers >= 10 % of r's test arguments and at least
     1.5 times as many as of their random negatives. Reports how well each
     check predicts this, the precision of kept vs rejected axioms, and the
     agreement with the thesis axioms. `--export-labels` writes a sample to
     label by hand (true/false); `--labels FILE` adds precision against
     those human labels, the real ground truth.

Usage:
    python scripts/llm_axioms.py --dry-run          (relations and prompt, no API call)
    python scripts/llm_axioms.py                    (generate, cached, then check and evaluate)
    python scripts/llm_axioms.py --export-labels    (also write label_sample.csv)
    python scripts/llm_axioms.py --labels data/evaluation/llm_axioms/label_sample.csv
"""
import argparse
import csv
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.llm_judge import GroqJudge, DEFAULT_MODEL, load_vg_predicate_strings  # noqa: E402  (also loads .env)

OUT_DIR = ROOT / "data" / "evaluation" / "llm_axioms"
DEFAULT_CKPT = ROOT / "data/evaluation/f5_both_seeds_2026-11-22/checkpoints/ltn_best_pos_neg_s42.pt"
MIN_TRAIN = 20          # relations with at least this many training triples
PER_REQUEST = 10        # relations per request
MAX_CLASSES = 4
MIN_COVERAGE, MIN_LIFT, MIN_LTN_AUC = 0.1, 1.5, 0.6
TRUTH_COVERAGE, TRUTH_LIFT, MIN_TEST = 0.1, 1.5, 5
SIDES = (("subject", "s", "PositiveDomain"), ("object", "o", "PositiveRange"))

SYSTEM_PROMPT = (
    "You write domain and range constraints for relations seen in captions of everyday photos. "
    "For each numbered relation, list the general classes of things that typically appear as its "
    "subject and as its object in photos, at most 4 each, most typical first. Use common English "
    "nouns that are WordNet classes (for example person, animal, vehicle, clothing, furniture, food, "
    "plant, building, body_part, container, device, surface), singular, lowercase, with underscores "
    "instead of spaces. Answer only with JSON of the form "
    '{"1": {"subject": ["person"], "object": ["animal", "vehicle"]}, ...} with one entry per relation.'
)


# ── Data ─────────────────────────────────────────────────────────────────


def role_counts(positives):
    """{rel: {"s": Counter(subject), "o": Counter(object)}} weighted by VG count."""
    out = defaultdict(lambda: {"s": Counter(), "o": Counter()})
    for t in positives:
        w = t.get("count", 1)
        out[t["rel"]]["s"][t["s"]] += w
        out[t["rel"]]["o"][t["o"]] += w
    return out


def random_args(negatives):
    """{rel: {"s": [corrupted subjects], "o": [corrupted objects]}} from the RANDOM
    negatives: any Visual Genome concept, i.e. the base rate of a role. (Sibling
    negatives are the same kind as the real argument, so a correct class such as
    `person` for `wear` covers them too; they test roles, not classes.)"""
    from src import relational_grounding as rg
    out = defaultdict(lambda: {"s": [], "o": []})
    for t in negatives:
        if rg.negative_kind_of(t) == "random":
            side = "s" if t.get("corruption") == "subject" else "o"
            out[t["rel"]][side].append(t[side])
    return out


class Hierarchy:
    """is_under(x, C): C is x, a step-6 ancestor of x, or a WordNet hypernym lemma
    of x's Visual Genome sense (all noun senses when the sense is unknown)."""

    def __init__(self, parents, senses):
        from scripts.train_ltn import ancestor_closure
        self.anc = ancestor_closure(parents)
        self.senses = senses
        self._memo = {}

    def up(self, x):
        if x not in self._memo:
            from scripts.train_ltn import _wordnet_closure
            s = {x} | self.anc.get(x, set())
            wn = _wordnet_closure(x, self.senses.get(x))
            if wn is not None:
                s |= set(wn[0]) | set(wn[1])
            self._memo[x] = s
        return self._memo[x]

    def is_under(self, x, c):
        return c in self.up(x)


def coverage(counter, c, h):
    tot = sum(counter.values())
    return sum(n for x, n in counter.items() if h.is_under(x, c)) / tot if tot else 0.0


# ── Generation ───────────────────────────────────────────────────────────


def relation_prompt(items):
    """items: [(index, predicate string, example triple)]."""
    return "\n".join(f'{i}. "{p}" (e.g. "{ex}")' for i, p, ex in items)


def parse_proposals(text, n):
    """{index: {"subject": [...], "object": [...]}} from the model's JSON (lenient)."""
    try:
        obj = json.loads(text)
    except ValueError:
        m = re.search(r"\{.*\}", text, re.S)
        try:
            obj = json.loads(m.group(0)) if m else {}
        except ValueError:
            obj = {}
    out = {}
    for k, v in (obj.items() if isinstance(obj, dict) else []):
        try:
            i = int(k)
        except ValueError:
            continue
        if 1 <= i <= n and isinstance(v, dict):
            out[i] = {side: [str(c) for c in v.get(side, []) if isinstance(c, str)][:MAX_CLASSES]
                      for side in ("subject", "object")}
    return out


def generate(rels, vg_strings, examples, client, per_request=PER_REQUEST):
    """{rel: {"subject": [...], "object": [...]}}, cached in client.cache by relation."""
    todo = [r for r in rels if r not in client.cache]
    for rnd in range(2):  # second round retries relations the model skipped
        missing = []
        for i in range(0, len(todo), per_request):
            chunk = todo[i:i + per_request]
            items = [(j + 1, vg_strings.get(r, r.replace("_", " ")), examples[r]) for j, r in enumerate(chunk)]
            payload = {"model": client.model, "temperature": 0,
                       "response_format": {"type": "json_object"},
                       "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                    {"role": "user", "content": relation_prompt(items)}]}
            if client.reasoning_effort:
                payload["reasoning_effort"] = client.reasoning_effort
            got = parse_proposals(client._post(payload), len(chunk))
            for j, r in enumerate(chunk):
                if j + 1 in got:
                    client.cache[r] = got[j + 1]
                else:
                    missing.append(r)
            client.save()
            print(f"  {len(client.cache):,} relations answered ({client.requests} requests)", flush=True)
        todo = missing
        if not todo:
            break
    return {r: client.cache[r] for r in rels if r in client.cache}


# ── Mapping and checks ───────────────────────────────────────────────────


def map_class(name, known):
    """Concept term for an LLM class name, or None. `known(term)` says whether the
    term is a WordNet noun or a KG entity."""
    t = re.sub(r"[^a-z0-9_ \-]", "", name.strip().lower())
    t = re.sub(r"^(a|an|the)\s+", "", t).strip().replace("-", "_").replace(" ", "_")
    if not t:
        return None
    if known(t):
        return t
    try:
        from nltk.corpus import wordnet as wn
        base = wn.morphy(t, wn.NOUN)
    except Exception:
        base = None
    return base if base and known(base) else None


# Coarse, mutually exclusive WordNet categories for the symbolic check.
CATEGORIES = ("person.n.01", "animal.n.01", "plant.n.02", "food.n.01", "food.n.02",
              "body_part.n.01", "artifact.n.01", "natural_object.n.01", "location.n.01",
              "substance.n.01", "body_of_water.n.01", "geological_formation.n.01")


def _lexnames(term):
    from nltk.corpus import wordnet as wn
    return {s.lexname() for s in wn.synsets(term, pos="n")}


def categories(term):
    """Coarse categories of the first (most frequent) WordNet noun sense of `term`;
    empty for broad classes above them (entity, object, organism, ...)."""
    from nltk.corpus import wordnet as wn
    senses = wn.synsets(term, pos="n")
    if not senses:
        return frozenset()
    s = senses[0]
    up = {s} | set(s.closure(lambda x: x.hypernyms() + x.instance_hypernyms()))
    return frozenset(c for c in CATEGORIES if wn.synset(c) in up)


def clashes(c, d, disjoint_pairs):
    """True when class c contradicts class d: a Disjoint train axiom, or both fall
    in coarse WordNet categories and these do not overlap (person vs vehicle =
    artifact). A broad class (no category) clashes with nothing."""
    if c == d:
        return False
    if (c, d) in disjoint_pairs or (d, c) in disjoint_pairs:
        return True
    cc, cd = categories(c), categories(d)
    return bool(cc) and bool(cd) and not (cc & cd)


def symbolic_check(c, rel, side_type, thesis, disjoint_pairs):
    """'ok', 'not_noun' or 'contradicts_thesis'."""
    if not _lexnames(c):
        return "not_noun"
    classes = thesis.get((rel, side_type), [])
    if classes and all(clashes(c, d, disjoint_pairs) for d in classes):
        return "contradicts_thesis"
    return "ok"


def auc(pos, neg):
    from sklearn.metrics import roc_auc_score
    if not pos or not neg:
        return None
    return float(roc_auc_score([1] * len(pos) + [0] * len(neg), list(pos) + list(neg)))


def ltn_class_scorer(model, e2i):
    """f(class term, [concept terms]) -> truths of the class at those concepts, or
    None. Uses the model's predicate for the class when it has one, otherwise the
    shared unary network with the predicate vector W·kg(class) (zero residual)."""
    import torch
    from scripts.train_ltn import entity_id, KGLTNModel

    shared = getattr(model, "shared_unary", None)

    def score(c, terms):
        ids = [entity_id(e2i, t) for t in terms]
        keep = [i for i in ids if i is not None]
        if not keep:
            return None
        with torch.no_grad():
            x = model.entity_embeddings(torch.tensor(keep))
            safe = model._sanitize_name(KGLTNModel._norm(c))
            if safe in model.predicates:
                v = model.predicates[safe](x)
            else:
                cid = entity_id(e2i, c)
                if shared is None or cid is None or shared._kg is None:
                    return None
                q = shared.kg_proj(shared._kg.weight[cid]).expand(x.shape[0], -1)
                v = shared.net(torch.cat([x, q, shared.ent_proj(x) * q], dim=-1)).squeeze(-1)
        out, it = [], iter(v.reshape(-1).tolist())
        return [next(it) if i is not None else None for i in ids]

    return score


# ── Evaluation ───────────────────────────────────────────────────────────


def truth_on_test(c, rel, side, test_pos, test_neg, h):
    """(holds: bool | None, test coverage, random-negative coverage) on the held-out triples."""
    pos = test_pos.get(rel, {}).get(side, Counter())
    if sum(pos.values()) < MIN_TEST:
        return None, None, None
    cp = coverage(pos, c, h)
    neg = test_neg.get(rel, {}).get(side, [])
    cn = coverage(Counter(neg), c, h) if neg else 0.0
    return bool(cp >= TRUTH_COVERAGE and cp >= TRUTH_LIFT * max(cn, 1e-9)), cp, cn


def precision(rows, keep_key, truth_key="holds"):
    kept = [r[truth_key] for r in rows if r[keep_key] and r[truth_key] is not None]
    rej = [r[truth_key] for r in rows if not r[keep_key] and r[truth_key] is not None]
    f = lambda v: (float(np.mean(v)) if v else None, len(v))
    return {"kept": f(kept), "rejected": f(rej)}


def evaluate(rows):
    res = {"n": len(rows), "funnel": {}, "precision": {}, "score_auc": {}}
    fun = res["funnel"]
    fun["proposed"] = len(rows)
    fun["mapped"] = sum(r["term"] is not None for r in rows)
    fun["symbolic ok"] = sum(r["symbolic"] == "ok" for r in rows)
    fun["evidence ok"] = sum(r["keep_evidence"] for r in rows)
    fun["LTN ok"] = sum(r["keep_ltn"] for r in rows)
    fun["kept (all checks)"] = sum(r["keep_all"] for r in rows)
    for k in ("keep_symbolic", "keep_evidence", "keep_ltn", "keep_all"):
        res["precision"][k] = precision(rows, k)
    labelled = [r for r in rows if r.get("label") is not None]
    if labelled:
        for k in ("keep_symbolic", "keep_evidence", "keep_ltn", "keep_all"):
            res["precision"][k + " (human)"] = precision(labelled, k, "label")
    for k in ("coverage", "lift", "ltn_auc"):
        sc = [(r[k], r["holds"]) for r in rows if r[k] is not None and r["holds"] is not None]
        res["score_auc"][k] = (auc([s for s, t in sc if t], [s for s, t in sc if not t]), len(sc))
    with_truth = [r for r in rows if r["holds"] is not None]
    res["base_rate_holds"] = float(np.mean([r["holds"] for r in with_truth])) if with_truth else None
    res["thesis_agreement"] = float(np.mean([r["in_thesis"] for r in rows if r["term"]])) if fun["mapped"] else None
    res["symbolic_reasons"] = dict(Counter(r["symbolic"] for r in rows))
    return res


def report(res, thesis_res, model_name):
    p = lambda v: "-" if v[0] is None else f"{v[0]:.2f} (n={v[1]})"
    lines = [f"LLM-generated domain/range axioms, verified (round 5, item 3) - {model_name}", "=" * 72,
             "Funnel: " + ", ".join(f"{k} {v:,}" for k, v in res["funnel"].items()),
             f"Symbolic outcomes: {res['symbolic_reasons']}",
             f"Share of mapped LLM classes that are also a thesis class of the same relation and role: "
             f"{res['thesis_agreement']:.2f}" if res["thesis_agreement"] is not None else "",
             "", f"Held-out truth (test triples): {res['base_rate_holds']:.2f} of the LLM axioms with "
             f"enough test triples hold" if res["base_rate_holds"] is not None else "",
             f"Thesis axioms for comparison: {thesis_res:.2f} hold" if thesis_res is not None else "",
             "", "Precision (share that holds on test) of kept vs rejected axioms:"]
    for k, v in res["precision"].items():
        lines.append(f"  {k:26s} kept {p(v['kept'])}   rejected {p(v['rejected'])}")
    lines += ["", "How well each check score predicts 'holds on test' (AUC, n):"]
    for k, (a, n) in res["score_auc"].items():
        lines.append(f"  {k:10s} {'-' if a is None else f'{a:.3f}'}  (n={n})")
    lines += ["", "Caveat: 'holds on test' uses the same hierarchy as the evidence check, on other triples;",
              "human labels (--export-labels / --labels) are the independent ground truth."]
    return "\n".join(l for l in lines if l is not None)


# ── Main ─────────────────────────────────────────────────────────────────


def load_context():
    from scripts import evaluate as ev
    from scripts.train_ltn import (combined_axioms_path, RELATIONAL_FACTS_PATH, _concept_parents,
                                   _concept_senses, entity_id, KGLTNModel)
    from src import relational_grounding as rg

    axioms = json.load(open(ev.AXIOM_DIR / combined_axioms_path().name, encoding="utf-8"))
    e2i = json.loads((ev.EMB_DIR / "pykeen_entity_map.json").read_text())
    facts = rg.load(RELATIONAL_FACTS_PATH)
    thesis = defaultdict(list)
    for a in axioms:
        if a.get("arity") == 2 and a.get("relation_type") in ("PositiveDomain", "PositiveRange"):
            thesis[(KGLTNModel._norm(a["subject"]), a["relation_type"])] += [
                KGLTNModel._norm(o) for o in (a.get("objects") or [a.get("object", "")])]
    disjoint = {(a["subject"], a["object"]) for a in axioms
                if a.get("relation_type") == "Disjoint" and a.get("arity") == 1 and a.get("split") == "train"}
    h = Hierarchy(_concept_parents(), _concept_senses())
    return axioms, e2i, facts, dict(thesis), disjoint, h, (lambda t: entity_id(e2i, t) is not None)


def check_all(proposals, ctx, model):
    axioms, e2i, facts, thesis, disjoint, h, has_entity = ctx

    def known(t):
        return has_entity(t) or bool(_lexnames(t))

    train, val, test = (role_counts(facts[s]["positive"]) for s in ("train", "val", "test"))
    val_neg, test_neg = random_args(facts["val"]["negative"]), random_args(facts["test"]["negative"])
    all_args = Counter()
    for rel in train.values():
        all_args.update(rel["s"])
        all_args.update(rel["o"])
    gen_cache = {}
    scorer = ltn_class_scorer(model, e2i) if model is not None else None
    rows, seen = [], set()
    for rel, prop in sorted(proposals.items()):
        for side_name, side, side_type in SIDES:
            for rank, name in enumerate(prop.get(side_name, [])):
                term = map_class(name, known)
                if term and (rel, side_name, term) in seen:
                    continue
                seen.add((rel, side_name, term))
                row = {"rel": rel, "side": side_name, "rank": rank, "name": name, "term": term,
                       "symbolic": "unmapped", "coverage": None, "lift": None, "ltn_auc": None,
                       "holds": None, "test_cov": None, "random_cov": None,
                       "in_thesis": bool(term) and term in thesis.get((rel, side_type), [])}
                if term:
                    row["symbolic"] = symbolic_check(term, rel, side_type, thesis, disjoint)
                    cov = coverage(train[rel][side], term, h)
                    if term not in gen_cache:
                        gen_cache[term] = coverage(all_args, term, h)
                    row["coverage"], row["lift"] = cov, cov / max(gen_cache[term], 1e-9)
                    if scorer is not None:
                        pos_terms = list(val.get(rel, {}).get(side, Counter()))
                        neg_terms = val_neg.get(rel, {}).get(side, [])
                        sp, sn = scorer(term, pos_terms), scorer(term, neg_terms)
                        if sp is not None and sn is not None:
                            row["ltn_auc"] = auc([v for v in sp if v is not None], [v for v in sn if v is not None])
                    row["holds"], row["test_cov"], row["random_cov"] = truth_on_test(term, rel, side, test, test_neg, h)
                row["keep_symbolic"] = row["symbolic"] == "ok"
                row["keep_evidence"] = row["keep_symbolic"] and (row["coverage"] or 0) >= MIN_COVERAGE \
                    and (row["lift"] or 0) >= MIN_LIFT
                row["keep_ltn"] = row["keep_symbolic"] and row["ltn_auc"] is not None and row["ltn_auc"] >= MIN_LTN_AUC
                row["keep_all"] = row["keep_evidence"] and (row["ltn_auc"] is None or row["ltn_auc"] >= MIN_LTN_AUC)
                rows.append(row)
    return rows


def thesis_holds(ctx):
    """Share of the thesis domain/range classes that hold on test, same truth rule."""
    axioms, e2i, facts, thesis, disjoint, h, _ = ctx
    test = role_counts(facts["test"]["positive"])
    test_neg = random_args(facts["test"]["negative"])
    side_of = {t: s for _, s, t in SIDES}
    vals = []
    for (rel, side_type), classes in thesis.items():
        for c in set(classes):
            holds, _, _ = truth_on_test(c, rel, side_of[side_type], test, test_neg, h)
            if holds is not None:
                vals.append(holds)
    return float(np.mean(vals)) if vals else None


def main(argv=None):
    ap = argparse.ArgumentParser(description="LLM-generated domain/range axioms, verified by the pipeline")
    ap.add_argument("--model", default=os.getenv("LLM_JUDGE_MODEL", DEFAULT_MODEL))
    ap.add_argument("--rpm", type=int, default=15)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--checkpoint", default=str(DEFAULT_CKPT), help="LTN for the zero-shot class check ('none' to skip)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--export-labels", type=int, nargs="?", const=150, default=0,
                    help="write a random sample of N proposals to label by hand (default 150)")
    ap.add_argument("--labels", default=None, help="CSV with a 'label' column (1 = true, 0 = false)")
    args = ap.parse_args(argv)

    from scripts.train_ltn import RELATIONAL_FACTS_PATH  # noqa: F401  (import check)
    ctx = load_context()
    facts = ctx[2]
    train = role_counts(facts["train"]["positive"])
    rels = sorted(r for r, c in train.items() if sum(c["s"].values()) >= MIN_TRAIN)
    examples = {}
    for t in sorted(facts["train"]["positive"], key=lambda t: -t.get("count", 1)):
        examples.setdefault(t["rel"], f'{t["s"].replace("_", " ")} {{p}} {t["o"].replace("_", " ")}')
    vg = load_vg_predicate_strings()
    examples = {r: examples[r].replace("{p}", vg.get(r, r.replace("_", " "))) for r in rels}

    out = OUT_DIR / args.model.replace("/", "_")
    client = GroqJudge(args.model, out / "proposals_cache.json", rpm=args.rpm,
                       reasoning_effort=args.reasoning_effort)
    todo = [r for r in rels if r not in client.cache]
    print(f"Relations with >= {MIN_TRAIN} training triples: {len(rels)}; cached {len(rels) - len(todo)}; "
          f"about {-(-len(todo) // PER_REQUEST)} requests of {PER_REQUEST}")
    if args.dry_run:
        print("\nSystem prompt:\n" + SYSTEM_PROMPT + "\n\nFirst request:\n"
              + relation_prompt([(i + 1, vg.get(r, r), examples[r]) for i, r in enumerate(rels[:PER_REQUEST])]))
        return
    proposals = generate(rels, vg, examples, client)

    model = None
    if args.checkpoint.lower() != "none":
        import torch
        from scripts.train_ltn import build_model_from_checkpoint
        model = build_model_from_checkpoint(torch.load(args.checkpoint, map_location="cpu", weights_only=False))
        model.eval()
    rows = check_all(proposals, ctx, model)
    if args.labels:
        lab = {}
        with open(args.labels, encoding="utf-8-sig", newline="") as f:  # Excel: BOM, ';' in some locales
            text = f.read()
            delim = ";" if text.splitlines()[0].count(";") > text.splitlines()[0].count(",") else ","
            for r in csv.DictReader(text.splitlines(), delimiter=delim):
                if r.get("label", "").strip() in ("0", "1"):
                    lab[(r["rel"], r["side"], r["name"])] = r["label"].strip() == "1"
        for r in rows:
            r["label"] = lab.get((r["rel"], r["side"], r["name"]))
    res = evaluate(rows)
    text = report(res, thesis_holds(ctx), args.model)
    print("\n" + text)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.txt").write_text(text + "\n", encoding="utf-8")
    (out / "results.json").write_text(json.dumps({"summary": res, "rows": rows}, indent=1, default=str),
                                      encoding="utf-8")
    kept = [{"relation": r["rel"], "side": r["side"], "class": r["term"], "coverage": r["coverage"],
             "lift": r["lift"], "ltn_auc": r["ltn_auc"]} for r in rows if r["keep_all"]]
    (out / "axioms_llm_kept.json").write_text(json.dumps(kept, indent=1), encoding="utf-8")
    if args.export_labels:
        sample = random.Random(0).sample(rows, min(args.export_labels, len(rows)))
        with open(out / "label_sample.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["rel", "side", "name", "predicate_string", "example", "label"])
            for r in sample:
                w.writerow([r["rel"], r["side"], r["name"], vg.get(r["rel"], r["rel"]), examples[r["rel"]], ""])
        print(f"Label sample: {out / 'label_sample.csv'} (fill 'label' with 1 = true, 0 = false)")
    print(f"\nSaved {out / 'report.txt'}")


if __name__ == "__main__":
    main()
