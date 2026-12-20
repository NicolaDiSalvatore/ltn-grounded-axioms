"""
Build the static (browser-only) demo, a Hugging Face *static* Space:

    python scripts/export_demo_assets.py --no-vision   # the Gradio assets it reads
    python scripts/export_static_demo.py [--assets demo/build/assets] [--out demo/static_build]

The four LTN models run in the browser (demo/static/core.js); this script
writes their weights as float16 with the first layer folded per class and per
relation:

    unary   P_k(x)    = MLP([x; q_k; (U x) ⊙ q_k])
            layer 1   = A x + c_k + Wu ((U x) ⊙ q_k),        c_k = Wq q_k + b1
    binary  R_i(x, y) = MLP([x; y; x − y; q_i; (U x) ⊙ q_i; (V y) ⊙ q_i])
            layer 1   = A x + B y + c_i + Wu ((U x) ⊙ q_i) + Wv ((V y) ⊙ q_i),
            A = Wx + Wd, B = Wy − Wd

where q is the predicate vector (residual + projected KG embedding). Only the
demo's classes and relations are kept. About 12 MB in all; no image upload.

Serve locally with `python -m http.server -d demo/static_build`.
"""

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

STATIC_SRC = ROOT / "demo" / "static"
FILES = ["index.html", "style.css", "core.js", "app.js", "nds.png", "README.md"]


class Packer:
    """Concatenates float16 arrays into one buffer and records their offsets."""

    def __init__(self):
        self.parts, self.index, self.n = [], {}, 0

    def add(self, name, arr):
        a = np.ascontiguousarray(np.asarray(arr, dtype=np.float32)).astype("<f2")
        self.index[name] = {"offset": self.n, "shape": list(a.shape)}
        self.parts.append(a.reshape(-1))
        self.n += a.size

    def write(self, path):
        np.concatenate(self.parts).tofile(path)


def pred_vectors(net, ids, entity_weight):
    """q_i = residual_i + W kg(i) for the predicate indices `ids` (a missing
    index gives a zero row; its `has` flag is false)."""
    import torch

    with torch.no_grad():
        out = np.zeros((len(ids), net.residual.weight.shape[1]), dtype=np.float32)
        for row, i in enumerate(ids):
            if i is None:
                continue
            q = net.residual.weight[i].clone()
            kid = int(net.kg_ids[i])
            if kid >= 0:
                q = q + net.kg_proj(entity_weight[kid])
            out[row] = q.numpy()
    return out


def export_model(model, classes, relations, sanitize, norm, path):
    import torch

    pred_ix = {sanitize(n): i for i, n in enumerate(model.predicate_names)}
    rel_ix = {sanitize(n): i for i, n in enumerate(model.relation_names)}
    cls_ids = [pred_ix.get(sanitize(norm(c))) for c in classes]
    rel_ids = [rel_ix.get(sanitize(norm(r))) for r in relations]
    E = model.entity_embeddings.weight.detach()
    d = model.embedding_dim
    p = Packer()
    with torch.no_grad():
        u = model.shared_unary
        W1, b1 = u.net[0].weight.numpy(), u.net[0].bias.numpy()
        pd = u.residual.weight.shape[1]
        q = pred_vectors(u, cls_ids, E)
        p.add("u.A", W1[:, :d])
        p.add("u.U", u.ent_proj.weight.numpy())
        p.add("u.Ub", u.ent_proj.bias.numpy())
        p.add("u.Wu", W1[:, d + pd:d + 2 * pd])
        p.add("u.W2", u.net[3].weight.numpy())
        p.add("u.b2", u.net[3].bias.numpy())
        p.add("u.w3", u.net[5].weight.numpy().reshape(-1))
        p.add("u.b3", u.net[5].bias.numpy())
        p.add("u.q", q)
        p.add("u.c", q @ W1[:, d:d + pd].T + b1)

        r = model.shared_binary
        W1, b1 = r.net[0].weight.numpy(), r.net[0].bias.numpy()
        Wx, Wy, Wd = W1[:, :d], W1[:, d:2 * d], W1[:, 2 * d:3 * d]
        o = 3 * d
        q = pred_vectors(r, rel_ids, E)
        p.add("r.A", Wx + Wd)
        p.add("r.B", Wy - Wd)
        p.add("r.U", r.subj_proj.weight.numpy())
        p.add("r.Ub", r.subj_proj.bias.numpy())
        p.add("r.V", r.obj_proj.weight.numpy())
        p.add("r.Vb", r.obj_proj.bias.numpy())
        p.add("r.Wu", W1[:, o + pd:o + 2 * pd])
        p.add("r.Wv", W1[:, o + 2 * pd:o + 3 * pd])
        p.add("r.W2", r.net[3].weight.numpy())
        p.add("r.b2", r.net[3].bias.numpy())
        p.add("r.w3", r.net[5].weight.numpy().reshape(-1))
        p.add("r.b3", r.net[5].bias.numpy())
        p.add("r.q", q)
        p.add("r.c", q @ W1[:, o:o + pd].T + b1)
    p.write(path)
    return {"index": p.index, "hasClass": [i is not None for i in cls_ids],
            "hasRel": [i is not None for i in rel_ids]}


def rule_classes(rel_names, norm):
    """
    {rel: {type: every class of its domain/range rule}}, including the classes that
    have no KG vector and so are never scored; the Roles tab shows the whole rule.
    """
    rels, rules = set(rel_names), defaultdict(dict)
    path = ROOT / "data" / "axioms" / "axioms_combined.json"
    for a in json.loads(path.read_text(encoding="utf-8")):
        rel, kind = norm(a.get("subject", "")), a.get("relation_type")
        if kind not in ("PositiveDomain", "PositiveRange") or rel not in rels:
            continue
        classes = rules[rel].setdefault(kind, [])
        classes += [c for c in map(norm, a["objects"]) if c not in classes]
    return rules


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assets", default=str(ROOT / "demo" / "build" / "assets"))
    ap.add_argument("--out", default=str(ROOT / "demo" / "static_build"))
    args = ap.parse_args()

    import torch
    from scripts.train_ltn import KGLTNModel, build_model_from_checkpoint

    assets, out = Path(args.assets), Path(args.out)
    if not (assets / "manifest.json").exists():
        sys.exit(f"No Gradio demo assets in {assets}: run python scripts/export_demo_assets.py --no-vision first")
    load = lambda name: json.loads((assets / name).read_text(encoding="utf-8"))
    manifest, e2i = load("manifest.json"), load("entity_map.json")
    norm, sanitize = KGLTNModel._norm, KGLTNModel._sanitize_name

    def eid(name):
        for key in (f"/c/en/{name}", name):
            if key in e2i:
                return int(e2i[key])
        return None

    if out.exists():
        shutil.rmtree(out)
    (out / "data").mkdir(parents=True)
    for f in FILES:
        shutil.copy2(STATIC_SRC / f, out / f)

    concepts = load("concepts.json")                      # [[name, count]] with a KG vector
    classes = load("classes.json")
    relations = load("relations.json")
    rel_names = [r["rel"] for r in relations]

    # Entity table: the selectable concepts, then the classes that are not concepts.
    names = [c for c, _ in concepts]
    names += [c for c in classes if c not in set(names)]
    ids = [eid(n) for n in names]
    assert all(i is not None for i in ids)

    models, weight = [], None
    for key, spec in manifest["models"].items():
        ck = torch.load(assets / spec["file"], map_location="cpu", weights_only=False)
        m = build_model_from_checkpoint(ck)
        if weight is None:
            weight = m.entity_embeddings.weight.detach().float()
        elif not torch.equal(weight, m.entity_embeddings.weight.detach().float()):
            sys.exit(f"Model {key} has different entity embeddings; the static demo assumes one table")
        info = export_model(m, classes, rel_names, sanitize, norm, out / "data" / f"model_{key}.bin")
        models.append({"key": key, "label": spec["label"], "file": f"data/model_{key}.bin", **info})
        print(f"Model {key}: {sum(info['hasClass'])}/{len(classes)} classes, "
              f"{sum(info['hasRel'])}/{len(rel_names)} relations")
    emb = weight[ids].numpy()
    emb.astype("<f2").tofile(out / "data" / "entities.bin")

    # Training triples (with names that may have no KG vector: they still count in the prior).
    tnames, tix = [], {}
    def ti(n):
        if n not in tix:
            tix[n] = len(tnames)
            tnames.append(n)
        return tix[n]
    agg = defaultdict(int)
    for rel, s, o, n in load("train_triples.json"):
        agg[(rel, s, o)] += n
    rix = {r: j for j, r in enumerate(rel_names)}
    triples = [[rix[r], ti(s), ti(o), n] for (r, s, o), n in agg.items() if r in rix]
    skipped = len(agg) - len(triples)

    dr = defaultdict(lambda: {"PositiveDomain": [], "PositiveRange": []})
    for a in load("dr_axioms.json"):
        side = dr[a["rel"]][a["type"]]
        side += [c for c in a["classes"] if c not in side]

    data = {
        "dim": int(weight.shape[1]),
        "entities": names, "nConcepts": len(concepts), "conceptCounts": [n for _, n in concepts],
        "mean": [round(float(v), 6) for v in weight.mean(dim=0)],
        "classes": classes, "relations": relations, "dr": dr,
        "rules": rule_classes(rel_names, norm),
        "llm": load("llm_axioms.json"),
        "tripleNames": tnames, "triples": triples, "triplesSkipped": skipped,
        "models": models, "ranking": manifest["ranking"], "presets": manifest["presets"],
    }
    (out / "data" / "data.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")),
                                            encoding="utf-8")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    print(f"Static demo written to {out} ({size:.1f} MB): {len(names):,} entities, {len(classes)} classes, "
          f"{len(rel_names)} relations, {len(triples):,} training triples")
    print(f"Serve: python -m http.server -d {out}")


if __name__ == "__main__":
    main()
