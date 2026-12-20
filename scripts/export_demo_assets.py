"""
Build the self-contained demo (a Hugging Face Space folder) from the
pipeline outputs:

    python scripts/export_demo_assets.py [--out demo/build] [--no-vision]

The folder holds the Gradio app (`demo/app.py`, `demo/demo_core.py`), a copy
of the model code it imports (`scripts/train_ltn.py`, ...), and `assets/`:
four LTN checkpoints (domain/range and membership model, each with its
facts-only twin, seed 42), the entity map, the thesis domain/range axioms,
the class and concept lists, the Visual Genome training triples (for the
count prior), the verified LLM axioms and, unless --no-vision, SigLIP 2 text
features of the most frequent concepts (for image upload). About 100 MB.

Run it locally with `python demo/build/app.py`; deploy by uploading the folder
to a Gradio Space (see demo/README.md).
"""

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EVAL = ROOT / "data" / "evaluation"
CKPT = ROOT / "checkpoints"
# key: (checkpoint candidates, label). The first existing candidate is used:
# a retrained model (README "Final configurations": LTN_RUN_NAME=dr,
# dr_noax, membership, membership_noax) wins over the thesis checkpoint.
MODELS = {
    "dr": ([CKPT / "ltn_best_dr.pt",
            EVAL / "f5_both_seeds_2026-11-22/checkpoints/ltn_best_pos_neg_s42.pt"],
           "Domain/range model (axioms)"),
    "dr_facts": ([CKPT / "ltn_best_dr_noax.pt",
                  EVAL / "f5_both_seeds_2026-11-22/checkpoints/ltn_best_pos_neg_noax_s42.pt"],
                 "Domain/range model, facts only"),
    "isa": ([CKPT / "ltn_best_membership.pt",
             EVAL / "axiom_type_filter_2026-11-24/checkpoints/ltn_best_pos_neg_isa.pt"],
            "Membership model (axioms + 19k IsA)"),
    "isa_facts": ([CKPT / "ltn_best_membership_noax.pt",
                   EVAL / "isa_seeds_2026-11-25/checkpoints/ltn_best_pos_neg_noax_s42.pt"],
                  "Membership model, facts only"),
}


def resolve_checkpoint(candidates):
    """The first candidate that exists, or None."""
    return next((p for p in candidates if p.exists()), None)
LLM_RESULTS = EVAL / "llm_axioms" / "openai_gpt-oss-120b" / "results.json"
RANKING = EVAL / "predicate_ranking" / "standard" / "results.json"
CODE = ["scripts/__init__.py", "scripts/train_ltn.py", "scripts/predicate_ranking.py",
        "src/__init__.py", "src/config.py", "src/axiom_cleaning.py", "src/vision_language.py"]
APP = ["app.py", "demo_core.py", "requirements.txt", "README.md"]
N_VISION = 1500

ROLE_PRESETS = [("man", "ride", "horse"), ("man", "ride", "cat"), ("male_child", "ride", "bicycle"),
                ("male_child", "ride", "patio"), ("man", "wear", "shoe"), ("man", "wear", "comforter")]
MEMBERSHIP_PRESETS = [("poodle", "canine"), ("poodle", "furniture"), ("hat", "clothing"), ("hat", "canine"),
                      ("school_bus", "bus"), ("toad", "animal")]  # held-out IsA test axioms and swaps
PREDICT_PRESETS = [("man", "horse"), ("cup", "table"), ("dog", "frisbee"), ("woman", "umbrella")]
LLM_PRESETS = ["wear", "ride", "fly", "eat", "neglect"]


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "demo" / "build"))
    ap.add_argument("--no-vision", action="store_true", help="skip the SigLIP 2 text features")
    args = ap.parse_args()

    from scripts.train_ltn import (AXIOM_DIR, EMB_DIR, RELATIONAL_FACTS_PATH, KGLTNModel,
                                   class_predicates, entity_id, ground_filter)

    out = Path(args.out)
    assets = out / "assets"
    models = {key: (resolve_checkpoint(cands), label) for key, (cands, label) in MODELS.items()}
    missing = [" or ".join(str(p) for p in cands)
               for key, (cands, _) in MODELS.items() if models[key][0] is None]
    missing +=[str(p) for p in (LLM_RESULTS, RANKING, RELATIONAL_FACTS_PATH) if not p.exists()]
    if missing:
        sys.exit("Missing inputs:\n  " + "\n  ".join(missing))
    if out.exists():
        shutil.rmtree(out)
    (assets / "checkpoints").mkdir(parents=True)

    # Code: the app and the modules it imports.
    for f in APP:
        shutil.copy2(ROOT / "demo" / f, out / f)
    for f in CODE:
        (out / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, out / f)

    # Models.
    import torch

    manifest = {"models": {}}
    pred_sets = []
    for key, (path, label) in models.items():
        print(f"Model {key}: {path.relative_to(ROOT)}")
        shutil.copy2(path, assets / "checkpoints" / f"{key}.pt")
        ck = torch.load(path, map_location="cpu", weights_only=False)
        pred_sets.append(set(ck["pred_names"]))
        manifest["models"][key] = {"file": f"checkpoints/{key}.pt", "label": label,
                                   "source": str(path.relative_to(ROOT)),
                                   "axiom_weight": ck.get("axiom_weight"),
                                   "n_extra_train_axioms": ck.get("n_extra_train_axioms", 0)}
    e2i = json.loads((EMB_DIR / "pykeen_entity_map.json").read_text())
    write(assets / "entity_map.json", e2i)
    norm = KGLTNModel._norm
    has = lambda n: entity_id(e2i, n) is not None

    # Axioms: thesis domain/range (all splits, deduplicated) and the class list.
    axioms = json.load(open(AXIOM_DIR / "axioms_combined.json", encoding="utf-8"))
    axioms, _ = ground_filter(axioms, e2i)
    dr, seen = [], set()
    for a in axioms:
        if a.get("relation_type") in ("PositiveDomain", "PositiveRange"):
            key = (norm(a["subject"]), a["relation_type"], tuple(norm(o) for o in a["objects"]))
            if key not in seen:
                seen.add(key)
                dr.append({"rel": key[0], "type": key[1], "classes": list(key[2]), "split": a.get("split")})
    write(assets / "dr_axioms.json", dr)
    common = set.intersection(*pred_sets)
    classes = sorted(c for c in class_predicates(axioms, sorted(common)) if has(c))
    write(assets / "classes.json", classes)

    # Visual Genome: training triples, concepts by frequency, relations.
    facts = json.load(open(RELATIONAL_FACTS_PATH, encoding="utf-8"))
    train = facts["train"]["positive"]
    write(assets / "train_triples.json", [[t["rel"], t["s"], t["o"], t.get("count", 1)] for t in train])
    freq = Counter()
    for split in ("train", "val", "test"):
        for t in facts[split]["positive"]:
            freq[t["s"]] += t.get("count", 1)
            freq[t["o"]] += t.get("count", 1)
    concepts = [(c, n) for c, n in freq.most_common() if has(c)]
    write(assets / "concepts.json", concepts)
    strings = json.loads((AXIOM_DIR / "vg_predicate_strings.json").read_text(encoding="utf-8"))
    n_rel = Counter(t["rel"] for t in train)
    relations = []
    for rel, n in sorted(n_rel.items(), key=lambda kv: -kv[1]):
        top = [s for s, _ in strings.get(rel, {}).get("top", [])[:3]]
        label = f"{rel}  ({', '.join(repr(s) for s in top)})" if top else rel
        relations.append({"rel": rel, "label": label, "vg": top, "n_train": n})
    write(assets / "relations.json", relations)

    # LLM axioms (compact rows) and the predicate-ranking weights.
    keep = ("rel", "side", "name", "term", "symbolic", "coverage", "lift", "ltn_auc", "keep_evidence",
            "keep_ltn", "keep_all", "holds", "test_cov", "random_cov", "in_thesis", "label")
    rows = json.loads(LLM_RESULTS.read_text(encoding="utf-8"))["rows"]
    write(assets / "llm_axioms.json", [{k: r.get(k) for k in keep} for r in rows])
    params = json.loads(RANKING.read_text(encoding="utf-8"))["params"]
    manifest["ranking"] = {"model": "dr", "smoothing": params["prior smoothing k"],
                           "beta": params["prior+R axioms s42"]["beta"]}

    # Presets that exist in this data.
    rels = {r["rel"] for r in relations}
    manifest["presets"] = {
        "roles": [list(p) for p in ROLE_PRESETS if has(p[0]) and has(p[2]) and p[1] in rels],
        "membership": [list(p) for p in MEMBERSHIP_PRESETS if has(p[0]) and p[1] in classes],
        "predict": [list(p) for p in PREDICT_PRESETS if has(p[0]) and has(p[1])],
        "llm": [r for r in LLM_PRESETS if any(x["rel"] == r for x in rows)],
    }

    # Optional: SigLIP 2 text features of the most frequent concepts.
    if not args.no_vision:
        try:
            import numpy as np
            from src import config
            from src.vision_language import VisionLanguageModel

            vlm = VisionLanguageModel(config.VLM_MODEL)
            labels = [c for c, _ in concepts[:N_VISION]]
            feats = vlm.encode_text([c.replace("_", " ") for c in labels])
            np.save(assets / "vision_text_features.npy", feats.astype(np.float16))
            manifest["vision"] = {"model": vlm.model_name, "labels": labels}
            print(f"Vision: {len(labels)} concept prompts encoded with {vlm.model_name}")
        except Exception as e:  # offline, missing model ...
            print(f"Vision features skipped ({type(e).__name__}: {e}); image upload will be hidden")
    write(assets / "manifest.json", manifest)

    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    print(f"Demo written to {out} ({size:.0f} MB): {len(concepts):,} concepts, {len(relations)} relations, "
          f"{len(classes):,} classes, {len(dr)} domain/range axioms, {len(rows):,} LLM proposals")
    print("Run: python " + str((out / "app.py").relative_to(ROOT) if out.is_relative_to(ROOT) else out / "app.py"))


if __name__ == "__main__":
    main()
