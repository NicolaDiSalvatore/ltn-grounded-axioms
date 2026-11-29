"""
Logic of the KG-LTN demo (no UI): loads the exported assets and answers the
four questions the demo asks. `app.py` is the Gradio front end.

Assets are written by `scripts/export_demo_assets.py` into `<build>/assets/`.
In the repository the model code is imported from `scripts/` and `src/`; in
the exported Space a copy of those modules sits next to this file.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE if (HERE / "scripts").exists() else HERE.parent))

DOMAIN, RANGE = "PositiveDomain", "PositiveRange"
EPS = 1e-6


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class CosineModel:
    """The embedding-cosine baseline of evaluate.py: class C at entity x =
    cos(x, e_C) on mean-centred entity vectors, mapped to [0, 1]."""

    def __init__(self, weight):
        import torch

        w = weight.detach().cpu().float()
        self._mean = w.mean(dim=0, keepdim=True)
        self._unit = self._normalize(w)
        self._torch = torch

    def _normalize(self, x):
        x = x.detach().cpu().float() - self._mean
        return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-9)

    def score(self, x_vecs, class_id):
        u = self._unit[class_id]
        return ((self._normalize(x_vecs) @ (u.T if u.dim() == 2 else u)) + 1.0) / 2.0


class Demo:
    def __init__(self, assets_dir):
        import torch
        from scripts.train_ltn import build_model_from_checkpoint, KGLTNModel

        self.dir = Path(assets_dir)
        self.manifest = _load_json(self.dir / "manifest.json")
        self.e2i = _load_json(self.dir / "entity_map.json")
        self.norm = KGLTNModel._norm
        self.sanitize = KGLTNModel._sanitize_name
        self.models, self.labels = {}, {}
        for key, spec in self.manifest["models"].items():
            ckpt = torch.load(self.dir / spec["file"], map_location="cpu", weights_only=False)
            m = build_model_from_checkpoint(ckpt)
            m.eval()
            self.models[key] = m
            self.labels[key] = spec["label"]
        first = next(iter(self.models.values()))
        self.cosine = CosineModel(first.entity_embeddings.weight)

        self.relations = _load_json(self.dir / "relations.json")          # [{rel, label, n_train}]
        self.rel_label = {r["rel"]: r["label"] for r in self.relations}
        self.concepts = [c for c, _ in _load_json(self.dir / "concepts.json")]
        self.classes = _load_json(self.dir / "classes.json")
        self.dr = defaultdict(list)                                         # (rel, type) -> [[classes]]
        for a in _load_json(self.dir / "dr_axioms.json"):
            self.dr[(a["rel"], a["type"])].append(a["classes"])
        self.llm_rows = _load_json(self.dir / "llm_axioms.json")
        self.triples = Counter()
        for rel, s, o, n in _load_json(self.dir / "train_triples.json"):
            self.triples[(rel, s, o)] += n
        self.pair_rels = defaultdict(set)
        for (rel, s, o) in self.triples:
            self.pair_rels[(s, o)].add(rel)
        self._prior = None
        self._vlm = None

    # ── helpers ──────────────────────────────────────────────────────────
    def eid(self, name):
        for key in (f"/c/en/{name}", name):
            if key in self.e2i:
                return int(self.e2i[key])
        return None

    def has_class(self, model, name):
        return self.sanitize(self.norm(name)) in model.predicates

    def _vec(self, model, name):
        import torch

        i = self.eid(self.norm(name))
        if i is None:
            raise ValueError(f"'{name}' has no knowledge-graph vector")
        return model.entity_embeddings(torch.tensor([i]))

    def class_truth(self, key, name, x):
        """Truth of class `name` at concept `x` for a model key or 'cosine'
        (None when the model has no such class)."""
        import torch

        with torch.no_grad():
            if key == "cosine":
                ci = self.eid(self.norm(name))
                if ci is None:
                    return None
                first = next(iter(self.models.values()))
                return float(self.cosine.score(self._vec(first, x), ci)[0])
            m = self.models[key]
            if not self.has_class(m, name):
                return None
            return float(m._safe_pred(self.norm(name))(self._vec(m, x)).reshape(-1)[0])

    def relation_truth(self, key, rel, s, o):
        import torch

        m = self.models[key]
        net = m._safe_rel(rel)
        if net is None:
            return None
        with torch.no_grad():
            return float(net(self._vec(m, s), self._vec(m, o)).reshape(-1)[0])

    def axiom_classes(self, rel, rtype):
        """The thesis classes of `rel` for one side, merged over its axioms."""
        out = []
        for classes in self.dr.get((rel, rtype), []):
            out += [c for c in classes if c not in out]
        return out

    def best_class(self, key, rel, rtype, x):
        """(max truth, class) over the thesis consequent classes, as in the
        evaluation: an axiom C1 ∨ … ∨ Ck holds at x as much as its best class."""
        vals = [(v, c) for c in self.axiom_classes(rel, rtype)
                if (v := self.class_truth(key, c, x)) is not None]
        return max(vals) if vals else (None, None)

    # ── 1. Roles ─────────────────────────────────────────────────────────
    def role_check(self, s, rel, o):
        s, rel, o = self.norm(s), self.norm(rel), self.norm(o)
        for n in (s, o):
            if self.eid(n) is None:
                raise ValueError(f"'{n}' has no knowledge-graph vector")
        rows = []
        for key in list(self.models) + ["cosine"]:
            dv, dc = self.best_class(key, rel, DOMAIN, s)
            rv, rc = self.best_class(key, rel, RANGE, o)
            rows.append({"model": key, "label": self.labels.get(key, "Embedding cosine (no training)"),
                         "relation": None if key == "cosine" else self.relation_truth(key, rel, s, o),
                         "domain": dv, "domain_class": dc, "range": rv, "range_class": rc})
        llm = [r for r in self.llm_rows if r["rel"] == rel]
        return {
            "rows": rows,
            "domain_classes": self.axiom_classes(rel, DOMAIN),
            "range_classes": self.axiom_classes(rel, RANGE),
            "seen_in_training": self.triples.get((rel, s, o), 0),
            "pair_relations": sorted(self.pair_rels.get((s, o), ())),
            "llm_subject": [r["name"] for r in llm if r["side"] == "subject"],
            "llm_object": [r["name"] for r in llm if r["side"] == "object"],
        }

    # ── 2. Membership ────────────────────────────────────────────────────
    def membership(self, x, c, top_k=5):
        x, c = self.norm(x), self.norm(c)
        if self.eid(x) is None:
            raise ValueError(f"'{x}' has no knowledge-graph vector")
        rows = []
        for key in list(self.models) + ["cosine"]:
            rows.append({"model": key, "label": self.labels.get(key, "Embedding cosine (no training)"),
                         "truth": self.class_truth(key, c, x), "top": self.top_classes(key, x, top_k)})
        return {"rows": rows}

    def top_classes(self, key, x, k=5):
        """The k classes (of the demo's class list) most true of x."""
        import torch

        with torch.no_grad():
            if key == "cosine":
                first = next(iter(self.models.values()))
                ids = [(c, self.eid(c)) for c in self.classes]
                ids = [(c, i) for c, i in ids if i is not None and c != x]
                v = self.cosine.score(self._vec(first, x), torch.tensor([i for _, i in ids]))
                vals = [(float(t), c) for t, (c, _) in zip(v.reshape(-1), ids)]
            else:
                m = self.models[key]
                e = self._vec(m, x)
                vals = [(float(m._safe_pred(c)(e).reshape(-1)[0]), c) for c in self.classes
                        if c != x and self.has_class(m, c)]
        return sorted(vals, reverse=True)[:k]

    # ── 3. LLM axioms ────────────────────────────────────────────────────
    def llm_axioms(self, rel):
        rel = self.norm(rel)
        rows = [r for r in self.llm_rows if r["rel"] == rel]
        return {"rows": rows, "domain_classes": self.axiom_classes(rel, DOMAIN),
                "range_classes": self.axiom_classes(rel, RANGE)}

    def llm_relations(self):
        return sorted({r["rel"] for r in self.llm_rows})

    # ── 4. Predicate prediction ──────────────────────────────────────────
    def _ranking_setup(self):
        if self._prior is None:
            from scripts.predicate_ranking import Prior

            m = self.models[self.manifest["ranking"]["model"]]
            rels = [r["rel"] for r in self.relations if m._safe_rel(r["rel"]) is not None]
            idx = {r: j for j, r in enumerate(rels)}
            # One count per distinct training triple, as in predicate_ranking.py.
            train = [{"rel": rel, "s": s, "o": o} for (rel, s, o) in self.triples]
            self._prior = (Prior(train, idx), rels)
        return self._prior

    def predict(self, s, o, k=5):
        import torch

        s, o = self.norm(s), self.norm(o)
        prior, rels = self._ranking_setup()
        cfg = self.manifest["ranking"]
        m = self.models[cfg["model"]]
        p = prior.score([(s, o, frozenset())], k=cfg["smoothing"])[0]
        es, eo = self._vec(m, s), self._vec(m, o)
        with torch.no_grad():
            r = np.array([float(m._safe_rel(rel)(es, eo).reshape(-1)[0]) for rel in rels])
        log_r = np.log(np.clip(r, EPS, 1.0))
        both = p + cfg["beta"] * log_r

        def top(scores):
            return [(rels[j], float(scores[j])) for j in np.argsort(-scores)[:k]]

        return {"prior": top(p), "ltn": [(rel, float(np.exp(v))) for rel, v in top(log_r)],
                "combined": top(both), "observed": sorted(self.pair_rels.get((s, o), ())),
                "beta": cfg["beta"]}

    # ── Image → concepts (optional) ──────────────────────────────────────
    def has_vision(self):
        return (self.dir / "vision_text_features.npy").exists()

    def detect(self, image, k=8):
        """The k vocabulary concepts closest to the image (SigLIP 2 cosine)."""
        import torch

        if image is None or not self.has_vision():
            return []
        if self._vlm is None:
            from src.vision_language import VisionLanguageModel

            vision = self.manifest["vision"]
            self._vlm = (VisionLanguageModel(vision["model"]),
                         np.load(self.dir / "vision_text_features.npy").astype(np.float32),
                         vision["labels"])
        vlm, text, labels = self._vlm
        inputs = vlm.processor(images=image.convert("RGB"), return_tensors="pt")
        with torch.no_grad():
            f = vlm.model.get_image_features(**inputs)
        f = getattr(f, "pooler_output", f)
        f = torch.nn.functional.normalize(f, dim=-1).cpu().numpy()[0]
        sims = text @ f
        return [(labels[i], float(sims[i])) for i in np.argsort(-sims)[:k]]
