"""
Round 4, item 1: LLM-judge baseline.

An LLM scores, without any training, the same held-out items as step 12:

  * instance items: the IsA / Synonym test axioms A -> B and their type-matched
    corrupted controls ("A dog is an animal." / "A dog is a vehicle.");
  * domain / range: for a fixed random sample of Visual Genome test triples and
    their sibling negatives, the class of each PositiveDomain / PositiveRange
    axiom of the relation at the real vs the corrupted subject / object
    ("A man is a person." / "A cat is a person."), max over the axiom's classes,
    exactly as `evaluate.domain_range_instance_scores` scores the LTN.

The LLM gives a probability 0-100 per statement (temperature 0, statements in
shuffled batches so true and corrupted items are mixed). Scores are ROC-AUCs
with 95 % bootstrap intervals, comparable item by item with the LTN
(`--compare` adds paired differences against LTN checkpoints).

Provider: Groq's OpenAI-compatible API. The key is read from GROQ_API_KEY (shell or .env) and
never written anywhere. Answers are cached per model in
data/evaluation/llm_judge/<model>/cache.json, so an interrupted run (rate limit,
daily quota) resumes where it stopped.

Caveat: an LLM has seen ConceptNet / WordNet-like knowledge in pretraining, so
this is an upper reference, not a like-for-like competitor.

Usage:
    GROQ_API_KEY in <repo>/.env (git-ignored) or: set GROQ_API_KEY=...
    python scripts/llm_judge.py --list-models
    python scripts/llm_judge.py --dry-run
    python scripts/llm_judge.py [--model openai/gpt-oss-120b] [--dr-sample 300]
    python scripts/llm_judge.py --compare checkpoints/ltn_best_pos_neg_s42.pt ...
"""
import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:  # GROQ_API_KEY from <repo>/.env (git-ignored); a variable already set in the shell wins
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
except ImportError:
    pass

API_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-120b"
BATCH = 25
SEED = 0
OUT_DIR = ROOT / "data" / "evaluation" / "llm_judge"

SYSTEM_PROMPT = (
    "You judge short commonsense statements about everyday concepts. For each "
    "numbered statement, give the probability (an integer from 0 to 100) that it "
    "is true in the ordinary sense of the words. Judge each statement on its own. "
    'Answer only with JSON of the form {"scores": {"1": 90, "2": 5, ...}} '
    "with one entry per statement."
)


# ── Items ────────────────────────────────────────────────────────────────


def label(name):
    """ConceptNet-style name -> plain words ('/c/en/tv_set' -> 'tv set')."""
    name = str(name)
    if name.startswith("/c/"):
        parts = name.split("/")
        name = parts[3] if len(parts) > 3 else name
    return name.replace("_", " ").strip()


def _article(phrase):
    return "an" if phrase[:1].lower() in "aeiou" else "a"


def statement(rel_type, a, b):
    """The sentence the LLM scores for A -> B."""
    a, b = label(a), label(b)
    if rel_type == "Synonym":
        return f'"{a}" and "{b}" mean the same thing.'
    return f"{_article(a).capitalize()} {a} is {_article(b)} {b}."


def instance_items(axioms, corrupted):
    """(item_id, is_true, [statement]) for the IsA/Synonym test axioms and their controls."""
    test = [a for a in axioms if a.get("split") == "test" and a.get("arity", 1) == 1
            and a.get("relation_type") in ("IsA", "Synonym")]
    ids = {a["axiom_id"] for a in test}
    ctrl = [c for c in corrupted if c.get("corrupted_from") in ids
            and c.get("relation_type") in ("IsA", "Synonym")]
    out = [(a["axiom_id"], True, [statement(a["relation_type"], a["subject"], a["object"])]) for a in test]
    out += [(c["axiom_id"], False, [statement(c["relation_type"], c["subject"], c["object"])]) for c in ctrl]
    return out


def dr_items(facts, axioms, n, seed=SEED):
    """
    Domain/range items on a fixed sample: for PositiveDomain the real subjects
    of n positive triples vs the subjects of n subject-side sibling negatives;
    likewise PositiveRange with objects. One item per (triple, axiom), scored
    by the max over the axiom's classes. Returns {rel_type: [(id, is_true,
    [statements])]}.
    """
    from src import relational_grounding as rg
    from scripts.train_ltn import KGLTNModel

    norm = KGLTNModel._norm
    by_rel = {}
    for ax in axioms:
        if ax.get("arity", 1) == 2 and ax.get("relation_type") in ("PositiveDomain", "PositiveRange"):
            by_rel.setdefault((norm(ax.get("subject", "")), ax["relation_type"]), []).append(ax)
    rng = random.Random(seed)
    out = {}
    for rel_type, side, arg in (("PositiveDomain", "subject", "s"), ("PositiveRange", "object", "o")):
        pos = [t for t in facts["positive"] if (t["rel"], rel_type) in by_rel]
        neg = [t for t in facts["negative"] if t.get("corruption") == side
               and rg.negative_kind_of(t) == "sibling" and (t["rel"], rel_type) in by_rel]
        items = []
        for tag, pool, truth in (("pos", pos, True), ("neg", neg, False)):
            idx = sorted(rng.sample(range(len(pool)), min(n, len(pool))))
            for i in idx:
                t = pool[i]
                for k, ax in enumerate(by_rel[(t["rel"], rel_type)]):
                    objs = ax.get("objects") or [ax.get("object", "")]
                    items.append((f"{rel_type}:{tag}:{i}:{k}", truth,
                                  [statement("IsA", t[arg], c) for c in objs], t, ax))
        out[rel_type] = items
    return out


# Predicate names that are not a relation one can phrase (adverbs left over from
# the WordNet remapping of Visual Genome predicates, F8); reported separately.
UNCLEAR_RELATIONS = {"approximately", "fully", "properly", "much", "long", "no"}


def role_statement(rel, arg, side):
    """Role plausibility, independent of the other argument and of any class:
    'A man can be the subject of "ride", as in "man ride ...".'"""
    r, x = label(rel), label(arg)
    if side == "subject":
        return f'{_article(x).capitalize()} {x} can be the subject of "{r}", as in "{x} {r} …".'
    return f'{_article(x).capitalize()} {x} can be the object of "{r}", as in "… {r} {x}".'


def role_items(dr):
    """
    The domain/range items asked as a role question instead of a class
    question. Same item ids (so the LTN's domain/range scores pair with them),
    plus '_clear' subsets of class and role items without UNCLEAR_RELATIONS.
    Returns {group: items} and {group: LTN group to compare with}.
    """
    groups, ltn_group = {}, {}
    for rel_type, role, side, arg in (("PositiveDomain", "RoleDomain", "subject", "s"),
                                      ("PositiveRange", "RoleRange", "object", "o")):
        items = dr.get(rel_type, [])
        role_its = [(i, truth, [role_statement(t["rel"], t[arg], side)], t, ax)
                    for i, truth, _, t, ax in items]
        clear = lambda its: [it for it in its if it[3]["rel"] not in UNCLEAR_RELATIONS]
        groups.update({role: role_its, f"{rel_type}_clear": clear(items), f"{role}_clear": clear(role_its)})
        for g in (role, f"{rel_type}_clear", f"{role}_clear"):
            ltn_group[g] = rel_type
    return groups, ltn_group


VG_PREDICATES_PATH = ROOT / "data" / "axioms" / "vg_predicate_strings.json"


def build_vg_predicate_strings(path=VG_PREDICATES_PATH):
    """
    {relation name: {"total": n, "top": [[original VG predicate, count], ...]}}
    from the step-2 alignment table: the relation names are WordNet-remapped
    concepts (F8), several of them wrong senses ('solve' is "licking"), so the
    LLM is also asked with the most frequent original Visual Genome string.
    Loads aligned_relationships2.joblib once (about a minute) and saves `path`.
    """
    import joblib
    from collections import Counter, defaultdict
    from src import config
    from src.relational_grounding import _term

    d = joblib.load(Path(config.JOBLIB_DIR) / "aligned_relationships2.joblib")[["predicate", "concept"]]
    counts = defaultdict(Counter)
    for pred, concept in zip(d["predicate"], d["concept"]):
        t = _term(concept)
        if t and isinstance(pred, str) and pred.strip():
            counts[t][re.sub(r"\s+", " ", pred.strip().lower())] += 1
    out = {t: {"total": sum(c.values()), "top": [list(x) for x in c.most_common(5)]}
           for t, c in sorted(counts.items())}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


def load_vg_predicate_strings(path=VG_PREDICATES_PATH):
    """{relation name: most frequent original VG predicate}, building the file once if needed."""
    path = Path(path)
    table = (json.loads(path.read_text(encoding="utf-8")) if path.exists()
             else build_vg_predicate_strings(path))
    out = {}
    for rel, v in table.items():
        if v.get("top"):
            out[rel] = re.sub(r"\s+(a|an|the)$", "", v["top"][0][0]).strip() or v["top"][0][0]
    return out


def vg_role_items(dr, vg_strings):
    """The role items with the original VG predicate in place of the relation name
    (groups RoleVGDomain / RoleVGRange, same item ids); relations without a string
    keep their name."""
    groups, ltn_group = {}, {}
    for rel_type, g, side, arg in (("PositiveDomain", "RoleVGDomain", "subject", "s"),
                                   ("PositiveRange", "RoleVGRange", "object", "o")):
        groups[g] = [(i, truth, [role_statement(vg_strings.get(t["rel"], t["rel"]), t[arg], side)], t, ax)
                     for i, truth, _, t, ax in dr.get(rel_type, [])]
        ltn_group[g] = rel_type
    return groups, ltn_group


# ── Groq client ──────────────────────────────────────────────────────────


class GroqJudge:
    def __init__(self, model, cache_path, rpm=25, api_key=None, session=None, max_retries=8,
                 reasoning_effort="low"):
        import requests
        self.model = model
        # gpt-oss models reason before answering; 'low' keeps the free-tier token use small
        self.reasoning_effort = reasoning_effort if "gpt-oss" in model else None
        self.cache_path = Path(cache_path) if cache_path else None   # None: no cache (--list-models)
        self.key = (api_key if api_key is not None else os.getenv("GROQ_API_KEY", "")).strip()
        self.http = session or requests.Session()
        self.interval = 60.0 / rpm if rpm > 0 else 0.0
        self.max_retries = max_retries
        self.cache = {}
        if self.cache_path and self.cache_path.is_file():
            text = self.cache_path.read_text(encoding="utf-8").strip()
            self.cache = json.loads(text) if text else {}
        self._last = 0.0
        self.requests = 0

    def _headers(self):
        if not self.key or self.key == "paste_your_key_here":
            raise SystemExit("GROQ_API_KEY is not set (put it in .env or set GROQ_API_KEY=... in this terminal).")
        return {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}

    def list_models(self):
        r = self.http.get(f"{API_URL}/models", headers=self._headers(), timeout=30)
        r.raise_for_status()
        return sorted(m["id"] for m in r.json().get("data", []))

    def _post(self, payload):
        for attempt in range(self.max_retries):
            wait = self._last + self.interval - time.time()
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            r = self.http.post(f"{API_URL}/chat/completions", headers=self._headers(),
                               json=payload, timeout=120)
            self.requests += 1
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"]
            if r.status_code in (429, 500, 502, 503, 504):
                retry = r.headers.get("retry-after")
                delay = float(retry) if retry and re.fullmatch(r"[\d.]+", retry) else min(60, 2 ** attempt * 5)
                if r.status_code == 429 and delay > 600:
                    raise SystemExit(f"Groq rate limit: retry after {delay:.0f} s (daily quota?). "
                                     "Rerun later; cached answers are kept.")
                print(f"  HTTP {r.status_code}, waiting {delay:.0f} s", flush=True)
                time.sleep(delay)
                continue
            if r.status_code == 404 and "model_not_found" in r.text:
                try:
                    avail = "\n  ".join(self.list_models())
                except Exception:  # listing is only a hint
                    avail = "(could not list them; run --list-models)"
                raise SystemExit(f"Groq: model {self.model!r} is not available to this key. "
                                 f"Available models:\n  {avail}\nRerun with --model <name>.")
            raise SystemExit(f"Groq error {r.status_code}: {r.text[:300]}")
        raise SystemExit("Groq: too many retries; rerun later, cached answers are kept.")

    @staticmethod
    def parse(text, n):
        """{index: probability in [0, 1]} from the model's JSON (lenient)."""
        scores = {}
        try:
            obj = json.loads(text)
            obj = obj.get("scores", obj) if isinstance(obj, dict) else {}
            for k, v in obj.items():
                scores[int(k)] = float(v)
        except (ValueError, TypeError, AttributeError):
            for k, v in re.findall(r'"?(\d+)"?\s*:\s*(\d+(?:\.\d+)?)', text):
                scores[int(k)] = float(v)
        return {k: min(max(v, 0.0), 100.0) / 100.0 for k, v in scores.items() if 1 <= k <= n}

    def score(self, statements, batch=BATCH, seed=SEED):
        """{statement: probability} for all statements, using and filling the cache."""
        todo = [s for s in dict.fromkeys(statements) if s not in self.cache]
        random.Random(seed).shuffle(todo)
        for rnd in range(2):  # second round retries statements the model skipped
            missing = []
            for i in range(0, len(todo), batch):
                chunk = todo[i:i + batch]
                prompt = "\n".join(f"{j + 1}. {s}" for j, s in enumerate(chunk))
                payload = {"model": self.model, "temperature": 0,
                           "response_format": {"type": "json_object"},
                           "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                        {"role": "user", "content": prompt}]}
                if self.reasoning_effort:
                    payload["reasoning_effort"] = self.reasoning_effort
                text = self._post(payload)
                got = self.parse(text, len(chunk))
                for j, s in enumerate(chunk):
                    if j + 1 in got:
                        self.cache[s] = got[j + 1]
                    else:
                        missing.append(s)
                self.save()
                print(f"  {len(self.cache):,} statements scored ({self.requests} requests)", flush=True)
            todo = missing
            if not todo:
                break
        return {s: self.cache.get(s) for s in statements}

    def save(self):
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.cache, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.cache_path)


# ── Scoring ──────────────────────────────────────────────────────────────


def item_scores(items, probs):
    """{item_id: score} (max over the item's statements); items with an unanswered statement are left out."""
    out = {}
    for it in items:
        vals = [probs.get(s) for s in it[2]]
        if vals and all(v is not None for v in vals):
            out[it[0]] = max(vals)
    return out


def auc_ci(pos, neg, b=2000, seed=0):
    from sklearn.metrics import roc_auc_score
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return None, (None, None)
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    a = roc_auc_score(y, np.r_[pos, neg])
    if b <= 0:
        return float(a), (None, None)
    rng = np.random.default_rng(seed)
    bs = [roc_auc_score(y, np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(b)]
    return float(a), tuple(float(x) for x in np.percentile(bs, [2.5, 97.5]))


def split_scores(items, scores):
    pos = [scores[i[0]] for i in items if i[1] and i[0] in scores]
    neg = [scores[i[0]] for i in items if not i[1] and i[0] in scores]
    return pos, neg


def ltn_scores(ckpt_path, inst, dr, axioms, e2i):
    """The LTN's scores on exactly the judge's items, {group: {item_id: score}}."""
    import torch
    from scripts import evaluate as ev
    from scripts.train_ltn import build_model_from_checkpoint

    model = build_model_from_checkpoint(torch.load(ckpt_path, map_location="cpu", weights_only=False))
    by_id = {a["axiom_id"]: a for a in axioms}
    by_id.update({c["axiom_id"]: c for c in ev.corrupt_axioms(axioms)})
    out = {"instance": ev.instance_scores(model, [by_id[i[0]] for i in inst], e2i)}
    for rel_type, items in dr.items():
        sc = {}
        for it in items:
            v = ev.domain_range_instance_scores(model, [it[3]], [it[4]], e2i)[rel_type]
            if v:
                sc[it[0]] = v[0]
        out[rel_type] = sc
    return out


def paired_diff(items, a, b, n_boot=2000, seed=0):
    """AUC(a) - AUC(b) on the items scored by both, paired bootstrap."""
    from sklearn.metrics import roc_auc_score
    keep = [i for i in items if i[0] in a and i[0] in b]
    y = np.array([1.0 if i[1] else 0.0 for i in keep])
    sa, sb = np.array([a[i[0]] for i in keep]), np.array([b[i[0]] for i in keep])
    p, n = np.where(y == 1)[0], np.where(y == 0)[0]
    d = roc_auc_score(y, sa) - roc_auc_score(y, sb)
    rng = np.random.default_rng(seed)
    ds = []
    for _ in range(n_boot):
        idx = np.r_[rng.choice(p, len(p)), rng.choice(n, len(n))]
        ds.append(roc_auc_score(y[idx], sa[idx]) - roc_auc_score(y[idx], sb[idx]))
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return float(d), float(lo), float(hi), len(keep)


# ── Main ─────────────────────────────────────────────────────────────────


def load_items(dr_sample):
    from scripts import evaluate as ev
    from scripts.train_ltn import ground_filter, combined_axioms_path, RELATIONAL_FACTS_PATH
    from src import relational_grounding as rg

    axioms = json.load(open(ev.AXIOM_DIR / combined_axioms_path().name, encoding="utf-8"))
    e2i = json.loads((ev.EMB_DIR / "pykeen_entity_map.json").read_text())
    axioms, _ = ground_filter(axioms, e2i)
    inst = instance_items(axioms, ev.corrupt_axioms(axioms))
    dr = dr_items(rg.load(RELATIONAL_FACTS_PATH)["test"], axioms, dr_sample)
    return axioms, e2i, inst, dr


def main(argv=None):
    ap = argparse.ArgumentParser(description="LLM-judge baseline (Groq)")
    ap.add_argument("--model", default=os.getenv("LLM_JUDGE_MODEL", DEFAULT_MODEL))
    ap.add_argument("--dr-sample", type=int, default=300,
                    help="positive and sibling-negative triples per side (domain, range)")
    ap.add_argument("--batch", type=int, default=BATCH, help="statements per request")
    ap.add_argument("--rpm", type=float, default=15, help="max requests per minute")
    ap.add_argument("--reasoning-effort", default="low", choices=["low", "medium", "high"],
                    help="for gpt-oss models (ignored for others)")
    ap.add_argument("--list-models", action="store_true", help="list the models of this Groq key and exit")
    ap.add_argument("--dry-run", action="store_true", help="count the statements, show a prompt, call nothing")
    ap.add_argument("--compare", nargs="*", default=[], metavar="CKPT",
                    help="LTN checkpoints for paired differences on the same items")
    args = ap.parse_args(argv)

    if args.list_models:
        print("\n".join(GroqJudge(args.model, None).list_models()))
        return

    axioms, e2i, inst, dr = load_items(args.dr_sample)
    extra, ltn_group = role_items(dr)
    vg_extra, vg_ltn = vg_role_items(dr, load_vg_predicate_strings())
    extra.update(vg_extra)
    ltn_group.update(vg_ltn)
    groups = {"instance": inst, **dr, **extra}
    statements = [s for items in groups.values() for it in items for s in it[2]]
    out_dir = OUT_DIR / re.sub(r"[^\w.-]+", "_", args.model)
    judge = None if args.dry_run else GroqJudge(args.model, out_dir / "cache.json", rpm=args.rpm,
                                                    reasoning_effort=args.reasoning_effort)
    unique_st = list(dict.fromkeys(statements))
    cache = judge.cache if judge else GroqJudge(args.model, out_dir / "cache.json", api_key="-").cache
    cached = sum(st in cache for st in unique_st)
    unique = len(unique_st)
    print(f"Items: instance {sum(i[1] for i in inst)} true / {sum(not i[1] for i in inst)} corrupted; "
          + "; ".join(f"{k} {sum(i[1] for i in v)} / {sum(not i[1] for i in v)}" for k, v in groups.items()
                      if k != "instance"))
    print(f"Statements: {unique:,} unique, {cached:,} cached; about {-(-(unique - cached) // args.batch)} "
          f"requests of {args.batch} (model {args.model})")
    if args.dry_run:
        print("\nSystem prompt:\n" + SYSTEM_PROMPT + "\n\nFirst batch:")
        order = list(dict.fromkeys(statements))
        random.Random(SEED).shuffle(order)      # the order score() sends them in
        print("\n".join(f"{j + 1}. {s}" for j, s in enumerate(order[:args.batch])))
        return

    probs = judge.score(statements, batch=args.batch)
    scores = {g: item_scores(items, probs) for g, items in groups.items()}
    lines = ["LLM-judge baseline (round 4)", "=" * 28, f"Model: {args.model} (Groq), temperature 0, "
             f"{args.batch} statements per request; {judge.requests} requests this run",
             f"Domain/range sample: {args.dr_sample} positive and {args.dr_sample} sibling-negative "
             "triples per side (seed 0)",
             "Positive*: class statement ('A man is a person.'); Role*: role statement ('A man can be the",
             "subject of \"ride\" ...'); RoleVG*: the same with the most frequent original Visual Genome",
             "predicate ('... subject of \"riding\" ...'); *_clear: without the relations "
             + ", ".join(sorted(UNCLEAR_RELATIONS)),
             "", "ROC-AUC [95% bootstrap CI], n true / n corrupted:"]
    result = {"model": args.model, "batch": args.batch, "dr_sample": args.dr_sample, "groups": {}}
    for g, items in groups.items():
        pos, neg = split_scores(items, scores[g])
        a, ci = auc_ci(pos, neg)
        result["groups"][g] = {"auc": a, "auc_ci95": ci, "n_true": len(pos), "n_corrupted": len(neg),
                               "unanswered": len(items) - len(pos) - len(neg)}
        if a is not None:
            lines.append(f"  {g:20s} {a:.3f} [{ci[0]:.3f}-{ci[1]:.3f}]   {len(pos)} / {len(neg)}")
    if inst:
        by_type = {}
        ax_type = {a["axiom_id"]: a["relation_type"] for a in axioms}
        for it in inst:
            base = it[0][len("corrupt_"):] if it[0].startswith("corrupt_") else it[0]
            by_type.setdefault(ax_type.get(base, "?"), []).append(it)
        for t, items in sorted(by_type.items()):
            a, ci = auc_ci(*split_scores(items, scores["instance"]))
            if a is not None:
                lines.append(f"    instance, {t:9s} {a:.3f} [{ci[0]:.3f}-{ci[1]:.3f}]")
    if args.compare:
        lines += ["", "Paired difference LLM - LTN on the items both score [95% CI]:"]
        result["compare"] = {}
        for ck in args.compare:
            ltn = ltn_scores(ck, inst, dr, axioms, e2i)
            result["compare"][ck] = {}
            for g, items in groups.items():
                lg = ltn[ltn_group.get(g, g)]
                d, lo, hi, n = paired_diff(items, scores[g], lg)
                result["compare"][ck][g] = {"diff": d, "ci95": [lo, hi], "n_items": n,
                                            "ltn_auc": auc_ci(*split_scores(items, lg), b=0)[0]}
                lines.append(f"  {Path(ck).name:40s} {g:20s} LTN {result['compare'][ck][g]['ltn_auc']:.3f}  "
                             f"LLM - LTN {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  ({n} items)")
    lines += ["", "Caveat: the LLM has seen ConceptNet/WordNet-like knowledge in pretraining;",
              "read it as an upper reference, not a like-for-like competitor."]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scores.json").write_text(json.dumps({"result": result, "scores": scores}, indent=1), encoding="utf-8")
    (out_dir / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
