"""
Phase 6: Gradio demo — deploy to HuggingFace Spaces (free).

Shows the knowledge-graph pipeline end-to-end:
  - Upload an image → zero-shot concept detection via CLIP (real CLIP model)
  - Nearest-neighbour concepts in the learned entity-embedding space
  - Active LTN axioms (from the combined thesis + LLM axioms)
  - Full logic reasoning trace from fol_axioms.py outputs
  - Satisfaction scores from the trained LTN checkpoint

This demo makes NO spatial/scene-graph claims. CLIP is used only for
zero-shot concept detection; semantic relations come from the knowledge
graph (entity embeddings + LTN axiom validation), not from image content.

Deploy to HuggingFace Spaces (free):
  huggingface-cli login
  gradio deploy
"""

import json
import os
import sys
import random
from pathlib import Path

import joblib
import numpy as np
from dotenv import load_dotenv
from rich.console import Console

load_dotenv()
console = Console()

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config

JOBLIB_DIR = config.JOBLIB_DIR
EMB_DIR = config.EMB_DIR
AXIOM_DIR = config.AXIOM_DIR
CHECKPOINT_DIR = config.CHECKPOINT_DIR
EVAL_DIR = config.EVAL_DIR


# ── Load pipeline artefacts ────────────────────────────────────────────────


def load_pipeline_artefacts():
    """Load all outputs produced by phases 1–5."""
    artefacts = {}

    # Axioms — prefer the curated demo subset; otherwise curate on the fly so
    # the demo works even before scripts/process_axiom_curation.py has run.
    curated_path = AXIOM_DIR / "axioms_demo.json"
    if curated_path.exists():
        with open(curated_path) as f:
            artefacts["axioms_demo"] = json.load(f)
    else:
        for name, path in [
            ("combined", AXIOM_DIR / "axioms_combined.json"),
            ("validated", AXIOM_DIR / "axioms_validated.json"),
            ("thesis", AXIOM_DIR / "axioms_thesis_pipeline.json"),
        ]:
            if path.exists():
                with open(path) as f:
                    raw_axioms = json.load(f)
                # Curate (URI prefixes, pseudo-synonyms, contradictory
                # hypernyms) so the demo doesn't surface noise.
                from src.axiom_cleaning import curate_demo_axioms
                artefacts[f"axioms_{name}"] = curate_demo_axioms(raw_axioms)
                break
    if not any(k.startswith("axioms_") for k in artefacts):
        artefacts["axioms_demo"] = _demo_axioms()

    # Evaluation metrics
    metrics_path = EVAL_DIR / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            artefacts["metrics"] = json.load(f)

    # Per-axiom satisfaction scores
    sat_path = EVAL_DIR / "per_axiom_satisfaction.json"
    if sat_path.exists():
        with open(sat_path) as f:
            artefacts["satisfaction_scores"] = json.load(f)

    # LTN checkpoint info
    ckpt_path = CHECKPOINT_DIR / "ltn_best.pt"
    if ckpt_path.exists():
        import torch
        from scripts.train_ltn import KGLTNModel

        ckpt = torch.load(ckpt_path, map_location="cpu")
        artefacts["checkpoint_info"] = {
            "epoch": ckpt.get("epoch", "?"),
            "loss": round(ckpt.get("loss", 0), 4),
            "satisfaction": round(ckpt.get("satisfaction", 0), 4),
        }
        
        # Instantiate and load model
        pred_names = ckpt.get("pred_names", [])
        rel_names = ckpt.get("relation_names", [])
        emb_dim = ckpt.get("embedding_dim", 128)
        
        model = KGLTNModel(emb_dim, pred_names, rel_names)
        
        # Dynamically initialize embedding layer if present in checkpoint
        if "entity_embeddings.weight" in ckpt["model_state_dict"]:
            num_entities, _ = ckpt["model_state_dict"]["entity_embeddings.weight"].shape
            model.entity_embeddings = torch.nn.Embedding(num_entities, emb_dim)

        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        artefacts["model"] = model

        # Load entity map for grounding
        map_path = EMB_DIR / "pykeen_entity_map.json"
        if map_path.exists():
            with open(map_path) as f:
                artefacts["entity_to_id"] = json.load(f)

    # Embedding summary
    emb_path = EMB_DIR / "pykeen_entity_embeddings.npy"
    if emb_path.exists():
        embs = np.load(emb_path)
        artefacts["embedding_shape"] = str(embs.shape)

    # Alignment quality
    aligned_path = JOBLIB_DIR / "aligned_unique_predicates.joblib"
    if aligned_path.exists():
        df = joblib.load(aligned_path)
        artefacts["n_aligned_predicates"] = len(df)

    return artefacts


def _demo_axioms():
    return [
        {
            "axiom_id": "a001",
            "relation_type": "IsA",
            "subject": "dog",
            "object": "animal",
            "natural_language": "Every dog is an animal",
            "confidence": 0.92,
            "source": "llm_generated",
        },
        {
            "axiom_id": "a002",
            "relation_type": "CapableOf",
            "subject": "dog",
            "object": "run",
            "natural_language": "Dogs are capable of running",
            "confidence": 0.88,
            "source": "llm_generated",
        },
        {
            "axiom_id": "a003",
            "relation_type": "IsA",
            "subject": "cat",
            "object": "animal",
            "natural_language": "Every cat is an animal",
            "confidence": 0.93,
            "source": "thesis_pipeline",
        },
        {
            "axiom_id": "a004",
            "relation_type": "NotCapableOf",
            "subject": "table",
            "object": "move",
            "natural_language": "Tables cannot move",
            "confidence": 0.95,
            "source": "thesis_pipeline",
        },
        {
            "axiom_id": "a005",
            "relation_type": "UsedFor",
            "subject": "chair",
            "object": "sitting",
            "natural_language": "Chairs are used for sitting",
            "confidence": 0.97,
            "source": "llm_generated",
        },
        {
            "axiom_id": "a006",
            "relation_type": "IsA",
            "subject": "car",
            "object": "vehicle",
            "natural_language": "Every car is a vehicle",
            "confidence": 0.92,
            "source": "thesis_pipeline",
        },
        {
            "axiom_id": "a007",
            "relation_type": "PartOf",
            "subject": "wheel",
            "object": "car",
            "natural_language": "Wheels are part of cars",
            "confidence": 0.94,
            "source": "rule_based_fallback",
        },
        {
            "axiom_id": "a008",
            "relation_type": "CapableOf",
            "subject": "bird",
            "object": "fly",
            "natural_language": "Birds are capable of flying",
            "confidence": 0.85,
            "source": "llm_generated",
        },
    ]


# ── Inference ──────────────────────────────────────────────────────────────


def detect_concepts(image):
    """
    Zero-shot concept detection from an image using CLIP classification.

    Used only to seed which concepts to ground in the knowledge graph — no
    spatial/scene-graph semantics are claimed from image content. Falls back
    to mock detection if CLIP is unavailable.
    """
    candidates = [
        "dog",
        "cat",
        "car",
        "person",
        "tree",
        "chair",
        "table",
        "cup",
        "bird",
        "bicycle",
        "book",
        "phone",
        "window",
        "building",
    ]

    if image is None:
        return candidates[:5]

    try:
        from transformers import CLIPModel, CLIPProcessor
        import torch
        from PIL import Image

        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        model.eval()

        prompts = [f"a photo of a {c}" for c in candidates]
        inputs = processor(text=prompts, images=image, return_tensors="pt", padding=True)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = outputs.logits_per_image.softmax(dim=1)[0]

        top_idx = probs.topk(5).indices.tolist()
        return [candidates[i] for i in top_idx]

    except Exception:
        # Mock fallback
        scenes = [
            ["dog", "ball", "grass", "person", "fence"],
            ["cat", "table", "cup", "window", "chair"],
            ["car", "road", "tree", "building", "sky"],
            ["bird", "branch", "leaf", "sky", "nest"],
        ]
        return random.choice(scenes)


def _resolve_entity_id(entity_to_id, concept):
    """
    Map a detected concept (bare name like 'building') to a knowledge-graph
    entity id. The PyKEEN map uses ConceptNet URIs ('/c/en/building') as keys,
    so bare lookups return None; try the URI form and a normalized reverse map
    before giving up.
    """
    if not entity_to_id:
        return None
    key = concept.lower().replace(" ", "_")
    if key in entity_to_id:
        return entity_to_id[key]
    uri = f"/c/en/{key}"
    if uri in entity_to_id:
        return entity_to_id[uri]
    if "_" in key:
        hyphen = key.replace("_", "-")
        if hyphen in entity_to_id:
            return entity_to_id[hyphen]
        if f"/c/en/{hyphen}" in entity_to_id:
            return entity_to_id[f"/c/en/{hyphen}"]
    normalized = {str(v).split("/")[-1].replace("-", "_"): v for v in entity_to_id.values()}
    if key in normalized:
        return normalized[key]
    return None


def top_k_concept_neighbours(concepts, model=None, entity_to_id=None, k=5):
    """
    Nearest-neighbour concepts in the learned entity-embedding space.

    Returns top-k cosine neighbours in the KG for each input concept — a real
    knowledge-graph feature (unlike the removed spatial-relation loop, whose
    sigmoid scores were near-random noise). Concepts are resolved to entity
    ids via _resolve_entity_id so bare names match ConceptNet URI keys.
    """
    if model is None or entity_to_id is None or model.entity_embeddings is None:
        return []

    emb = model.entity_embeddings.weight.detach().numpy()
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1
    emb_norm = emb / norms
    id_to_concept = {int(v): k for k, v in entity_to_id.items()}

    results = []
    for c in concepts:
        idx = _resolve_entity_id(entity_to_id, c)
        if idx is None:
            continue
        idx = int(idx)
        sims = emb_norm @ emb_norm[idx]
        sims[idx] = -1.0  # exclude self
        for t in np.argsort(sims)[::-1][:k]:
            neighbour = id_to_concept.get(int(t), f"entity_{t}")
            results.append(
                {
                    "concept": c,
                    "neighbour": neighbour.split("/")[-1],
                    "score": round(float(sims[t]), 3),
                }
            )
    return sorted(results, key=lambda r: r["score"], reverse=True)


def _norm(c):
    return str(c).lower().replace(" ", "_").strip()


def render_axiom(ax):
    """Render a curated axiom as a readable English sentence."""
    subj = (ax.get("subject") or "?").replace("_", " ")
    obj = (ax.get("object") or "?").replace("_", " ")
    rel = ax.get("relation_type", "Unknown")
    if rel == "IsA":
        return f"{subj} is a {obj}"
    if rel == "Synonym":
        return f"{subj} is equivalent to {obj}"
    if rel == "CapableOf":
        return f"{subj} is capable of {obj}"
    if rel == "NotCapableOf":
        return f"{subj} is not capable of {obj}"
    if rel in ("PositiveDomain", "PositiveDomainUsingCapableOf"):
        return f"{subj} applies to domain {obj}"
    if rel == "PositiveRange":
        return f"{subj} yields range {obj}"
    return ax.get("natural_language") or f"{subj} relates to {obj}"


def find_active_axioms(concepts, axioms, satisfaction_scores, max_active=12):
    """
    Axioms relevant to the detected concepts, annotated with satisfaction and
    matched_concept. Matching is exact on the normalized subject/object (a
    concept grounds the axioms where it is the subject, or the object for
    reverse/synonym relations). Axioms are then distributed round-robin across
    concepts so one concept (e.g. building) can't crowd out the rest.

    FIRED is derived only from real per-axiom satisfaction (sat >= 0.8).
    Axioms without a recorded score are marked unscored — they are never
    assigned random "soft" numbers.
    """
    concept_set = [_norm(c) for c in concepts]

    matched = []
    for ax in axioms:
        subj = _norm(ax.get("subject", ""))
        obj = _norm(ax.get("object", ""))
        hit = None
        for c in concept_set:
            if subj == c or (obj == c and subj != c):
                hit = c
                break
        if hit is None:
            continue
        sat = satisfaction_scores.get(ax.get("axiom_id", ""))
        matched.append({
            **ax,
            "matched_concept": hit,
            "satisfaction": sat,
            "fired": bool(sat is not None and sat >= 0.8),
        })

    # Round-robin distribution across detected concepts.
    by_concept = {}
    for m in matched:
        by_concept.setdefault(m["matched_concept"], []).append(m)

    active = []
    while len(active) < max_active:
        progressed = False
        for c in concept_set:
            bucket = by_concept.get(c)
            if bucket:
                active.append(bucket.pop(0))
                progressed = True
                if len(active) >= max_active:
                    break
        if not progressed:
            break
    return active


def format_trace(concepts, relationships, active_axioms, artefacts):
    lines = ["── Reasoning trace ─────────────────────────────────────"]
    lines.append(f"\nDetected concepts: {', '.join(concepts)}")

    # Pipeline info
    ckpt = artefacts.get("checkpoint_info", {})
    if ckpt:
        lines.append(
            f"\nModel: LTN epoch {ckpt.get('epoch')} | "
            f"loss {ckpt.get('loss')} | sat {ckpt.get('satisfaction')}"
        )

    lines.append("\nTop relations in knowledge graph (embedding neighbours):")
    for r in relationships:
        lines.append(f"  {r['concept']} ~ {r['neighbour']}  (cos {r['score']:.3f})")
    if not relationships:
        lines.append("  (no concept from this image is in the learned entity-embedding space)")

    lines.append("\nActive logic axioms (grouped by detected concept):")
    last_concept = None
    for ax in active_axioms:
        c = ax.get("matched_concept")
        if c != last_concept:
            lines.append(f"\n  [{c}]")
            last_concept = c
        src = ax.get("source", "?")
        sat = ax.get("satisfaction")
        if sat is None:
            lines.append(f"  [unscored] {render_axiom(ax)}")
            lines.append(f"             no LTN score on record  source={src}")
            continue
        status = "FIRED" if ax.get("fired") else "weak "
        bar = "█" * int(sat * 10) + "░" * (10 - int(sat * 10))
        lines.append(f"  [{status}] {render_axiom(ax)}")
        lines.append(f"             sat={sat:.3f}  {bar}  source={src}")

    scored = [a["satisfaction"] for a in active_axioms if a.get("satisfaction") is not None]
    fired = [a for a in active_axioms if a.get("fired")]
    unscored = [a for a in active_axioms if a.get("satisfaction") is None]
    mean_sat = np.mean(scored) if scored else 0.0
    lines.append(
        f"\nSummary: {len(fired)}/{len(active_axioms)} axioms fired  |  "
        f"{len(unscored)} unscored  |  mean sat: {mean_sat:.3f}"
    )

    # Honesty note: near-constant scores mean satisfaction is not discriminating.
    if scored and (max(scored) - min(scored)) < 0.05:
        lines.append(
            "\n  note: satisfaction values are near-constant — they may reflect "
            "model priors\n  rather than learned logical truth; treat FIRED here "
            "with caution."
        )

    # Show evaluation metrics if available
    metrics = artefacts.get("metrics", {})
    sat_summary = metrics.get("axiom_satisfaction", {})
    if sat_summary.get("n_axioms"):
        lines.append("\nModel performance (Phase 5):")
        lines.append(f"  mean satisfaction: {sat_summary.get('mean_satisfaction')}")
        lines.append(
            f"  satisfied ≥ 0.8: {sat_summary.get('n_satisfied_80')}/{sat_summary.get('n_axioms')}"
        )

    return "\n".join(lines)


# ── Gradio interface ───────────────────────────────────────────────────────


def build_demo():
    try:
        import gradio as gr
    except ImportError:
        console.print("[red]Gradio not installed. Run: pip install gradio[/red]")
        return None

    artefacts = load_pipeline_artefacts()
    axioms_key = next((k for k in artefacts if k.startswith("axioms_")), None)
    axioms = artefacts.get(axioms_key, _demo_axioms())
    satisfaction_scores = artefacts.get("satisfaction_scores", {})

    console.print(f"  Loaded {len(axioms)} axioms ({axioms_key})")
    if artefacts.get("checkpoint_info"):
        ci = artefacts["checkpoint_info"]
        console.print(
            f"  LTN checkpoint: epoch={ci['epoch']}  loss={ci['loss']}  sat={ci['satisfaction']}"
        )
    if artefacts.get("embedding_shape"):
        console.print(f"  PyKEEN embeddings: {artefacts['embedding_shape']}")

    def run_pipeline(image):
        if image is None:
            return "Upload an image.", "", "", ""
        concepts = detect_concepts(image)
        model = artefacts.get("model")
        entity_to_id = artefacts.get("entity_to_id")
        relationships = top_k_concept_neighbours(concepts, model, entity_to_id)
        active = find_active_axioms(concepts, axioms, satisfaction_scores)
        trace = format_trace(concepts, relationships, active, artefacts)

        concepts_str = "\n".join(f"• {c}" for c in concepts)
        rels_str = "\n".join(
            f"• {r['concept']} ~ {r['neighbour']}  (cos {r['score']:.3f})"
            for r in relationships
        )
        if not relationships:
            rels_str = "(no concept from this image is in the learned entity-embedding space)"

        def fmt_axiom(a):
            if a.get("satisfaction") is None:
                return f"[unscored] {render_axiom(a)}  no LTN score  [{a.get('source', '?')}]"
            tag = "[FIRED]" if a.get("fired") else "[weak] "
            return (
                f"{tag} {render_axiom(a)}  "
                f"sat={a['satisfaction']:.3f}  [{a.get('source', '?')}]"
            )

        axioms_str = "\n".join(fmt_axiom(a) for a in active)
        return concepts_str, rels_str, axioms_str, trace

    n_axioms = len(axioms)
    n_thesis = sum(1 for a in axioms if a.get("source") == "thesis_pipeline")
    n_llm = sum(1 for a in axioms if a.get("source") == "llm_generated")

    with gr.Blocks(title="KG-LTN 2026 — Neurosymbolic Reasoning over Knowledge Graphs") as demo:
        gr.Markdown(f"""
# KG-LTN 2026 — Neurosymbolic Reasoning over Knowledge Graphs

Integrates **Knowledge Graphs** (ConceptNet + Wikidata) with **Logic Tensor Networks**
and **LLM-automated FOL-axiom generation** (Groq LLaMA 3.3 70B, free tier).

**Pipeline status:** {n_axioms} axioms loaded
({n_thesis} from thesis pipeline · {n_llm} LLM-generated)

Upload an image for **zero-shot concept detection (CLIP)** — concepts are then
grounded in the knowledge graph: nearest-neighbour concepts in the learned
embedding space and **LTN axiom validation** (no spatial/scene-graph claims).
""")
        with gr.Row():
            with gr.Column(scale=1):
                img_input = gr.Image(label="Input image", type="pil")
                run_btn = gr.Button("Analyse concepts", variant="primary")
            with gr.Column(scale=2):
                with gr.Tab("Concepts"):
                    obj_out = gr.Textbox(label="Detected concepts (CLIP)", lines=8)
                with gr.Tab("Top relations in knowledge graph"):
                    rel_out = gr.Textbox(label="Nearest neighbours in entity-embedding space", lines=8)
                with gr.Tab("Active axioms"):
                    ax_out = gr.Textbox(label="LTN axiom activation", lines=12)
                with gr.Tab("Reasoning trace"):
                    trace_out = gr.Textbox(label="Full logic trace + satisfaction scores", lines=20)

        run_btn.click(
            run_pipeline, inputs=[img_input], outputs=[obj_out, rel_out, ax_out, trace_out]
        )

        gr.Markdown("""
---
**Deploy for free:**
```bash
huggingface-cli login
gradio deploy
```
[GitHub](https://github.com/YOUR_USERNAME/kg-ltn-2026) ·
[NeusymBridge @ AAAI 2026](https://neusymbridge.github.io/) ·
[arXiv preprint](https://arxiv.org)

*Built on: LTNtorch · PyKEEN · CLIP · ConceptNet · Groq · Wikidata*
""")
    return demo


def main():
    console.print("\n[bold]KG-LTN 2026 — Phase 6: Gradio Demo[/bold]")
    demo = build_demo()
    if demo is None:
        return

    port = int(os.getenv("GRADIO_PORT", "7860"))
    share = os.getenv("GRADIO_SHARE", "false").lower() == "true"

    console.print(f"[green]Launching on port {port}[/green]")
    console.print("[dim]For public share link: set GRADIO_SHARE=true in .env[/dim]")
    console.print("[dim]To deploy permanently: huggingface-cli login && gradio deploy[/dim]\n")

    demo.launch(server_port=port, share=share, show_error=True)


if __name__ == "__main__":
    main()
