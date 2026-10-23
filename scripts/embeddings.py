"""
Phase 3: Hierarchy generation, semantic relations, triples, domain/range, and embeddings.

Runs the original thesis pipeline steps in order:
  Step E — PyKEEN embeddings          (NEW — replaces static Numberbatch)
  Step F — CLIP text embeddings       (NEW — for visual grounding)
  Step G — Wikidata enrichment        (NEW — secondary KG source)

All .joblib outputs go to data/joblib/ to mirror the original project layout.
"""

import os
import sys
import json
import time
from pathlib import Path
from src import config
import joblib
import numpy as np
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

load_dotenv()
console = Console()
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


JOBLIB_DIR = config.JOBLIB_DIR
EMB_DIR = config.EMB_DIR
JOBLIB_DIR.mkdir(parents=True, exist_ok=True)
EMB_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = os.getenv("DEVICE", "cpu")

OUTPUTS_DIR = Path(os.getenv("PIPELINE_OUTPUTS_DIR", ""))
if not OUTPUTS_DIR.exists():
    outputs_candidates = sorted((Path(__file__).resolve().parent.parent / "outputs").glob("*"))
    if outputs_candidates:
        OUTPUTS_DIR = outputs_candidates[-1]


# ── Entity extraction from pipeline .txt axiom files ──────────────────────
def load_entities_from_axiom_txt(outputs_dir=None):
    if outputs_dir is None:
        outputs_dir = OUTPUTS_DIR
    entities = set()
    if not outputs_dir or not outputs_dir.exists():
        console.print(f"  [dim]No outputs dir at {outputs_dir}[/dim]")
        return entities
    for txt_path in sorted(outputs_dir.glob("*_axioms.txt")):
        try:
            for line in txt_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = line.replace("(", " ").replace(")", " ").split()
                for p in parts:
                    if p.startswith("/c/en/"):
                        entities.add(p)
        except Exception as e:
            console.print(f"  [yellow]Skipping {txt_path.name}: {e}[/yellow]")
    if entities:
        console.print(f"  Loaded {len(entities)} entities from axiom .txt files")
    return entities


# ── Step E: PyKEEN embeddings (NEW) ───────────────────────────────────────
def run_pykeen_embeddings():
    """Train TransE embeddings on ConceptNet triples using PyKEEN (free)."""
    console.print("\n[bold]Step E: PyKEEN TransE embeddings (replaces Numberbatch)[/bold]")

    out_emb = EMB_DIR / "pykeen_entity_embeddings.npy"
    out_map = EMB_DIR / "pykeen_entity_map.json"
    if out_emb.exists() and out_map.exists():
        console.print("  [dim]SKIP — PyKEEN embeddings already computed[/dim]")
        return True

    try:
        from pykeen.pipeline import pipeline
        from pykeen.triples import TriplesFactory
    except ImportError:
        console.print("  [yellow]PyKEEN not installed — pip install pykeen[/yellow]")
        return False

    # Load triples from aligned data
    triples = _load_triples_for_pykeen()
    if len(triples) < 10:
        raise ValueError("Less than 10 triples")

    dim = int(os.getenv("EMBEDDING_DIM", "128"))
    epochs = 30
    console.print(f"  Training TransE (dim={dim}, epochs={epochs}, {len(triples):,} triples) ...")
    t0 = time.time()

    try:
        tf = TriplesFactory.from_labeled_triples(np.array(triples), create_inverse_triples=True)
        training, validation, testing = tf.split([0.8, 0.1, 0.1], random_state=42)
        result = pipeline(
            training=training,
            validation=validation,
            testing=testing,
            model="TransE",
            model_kwargs={"embedding_dim": dim},
            training_kwargs={"num_epochs": epochs, "batch_size": 512},
            optimizer="Adam",
            optimizer_kwargs={"lr": 1e-3},
            device=DEVICE,
            random_seed=42,
        )
        entity_embs = result.model.entity_representations[0](indices=None).detach().cpu().numpy()
        entity_to_id = {k: int(v) for k, v in result.training.entity_to_id.items()}

        np.save(out_emb, entity_embs)
        with open(out_map, "w") as f:
            json.dump(entity_to_id, f)
        console.print(
            f"  [green]PyKEEN embeddings: {entity_embs.shape} saved  ({(time.time() - t0) / 60:.1f} min)[/green]"
        )
    except Exception as e:
        console.print(f"  [red]PyKEEN failed: {e}[/red]")

    return True


def _load_triples_for_pykeen():
    """Load ConceptNet triples from existing .joblib files or fall back to assertions.db."""
    triples = []
    rels_path = JOBLIB_DIR / "relationships_within_visual_genome.joblib"
    if rels_path.exists():
        df = joblib.load(rels_path)
        if all(c in df.columns for c in ["start", "relation", "end"]):
            axiom_entities = load_entities_from_axiom_txt()
            if axiom_entities:
                mask = (
                    df["start"].isin(axiom_entities)
                    | df["end"].isin(axiom_entities)
                )
                df = df[mask]
                console.print(
                    f"  Filtered to {len(df)} triples involving axiom entities"
                )
            for _, row in df.iterrows():
                triples.append((str(row["start"]), str(row["relation"]), str(row["end"])))
    else:
        console.print("  relationships_within_visual_genome.joblib not found — falling back to assertions.db")
        triples = _load_triples_from_assertions_db()
    if not triples:
        raise ValueError("Missing triples")
    return triples


def _load_triples_from_assertions_db():
    """Query assertions.db directly for ConceptNet triples between aligned concepts."""
    import sqlite3

    db_path = JOBLIB_DIR / "assertions.db"
    if not db_path.exists():
        console.print(f"  [yellow]assertions.db not found at {db_path}[/yellow]")
        return []

    # Gather concepts from available aligned data files
    concepts = set()
    for fname in [
        "aligned_unique_objects3.joblib",
        "aligned_unique_predicates3.joblib",
        "aligned_unique_attributes3.joblib",
    ]:
        p = JOBLIB_DIR / fname
        if p.exists():
            try:
                df = joblib.load(p)
                if "concept" in df.columns:
                    concepts.update(df["concept"].dropna().tolist())
            except Exception:
                pass

    if not concepts:
        console.print("  [yellow]No concepts loaded — using demo triples[/yellow]")
        return list(DEMO_TRIPLES)

    console.print(f"  Querying assertions.db for {len(concepts):,} concepts ...")
    conn = sqlite3.connect(str(db_path))
    c = conn.cursor()

    triples = []
    batch_size = 500
    concept_list = list(concepts)
    for i in range(0, len(concept_list), batch_size):
        batch = concept_list[i : i + batch_size]
        placeholders = ",".join("?" for _ in batch)
        query = (
            f"SELECT relation, start, end FROM conceptnet "
            f"WHERE (start IN ({placeholders}) AND end IN ({placeholders}))"
        )
        try:
            c.execute(query, batch + batch)
            while True:
                chunk = c.fetchmany(10000)
                if not chunk:
                    break
                for rel, start, end in chunk:
                    triples.append((start, rel, end))
        except Exception as e:
            console.print(f"  [yellow]Query batch {i} failed: {e}[/yellow]")

    conn.close()
    console.print(f"  Loaded {len(triples):,} triples from assertions.db")
    return triples


def _save_demo_embeddings(dim=128):
    entities = [
        "dog",
        "cat",
        "car",
        "tree",
        "person",
        "animal",
        "vehicle",
        "chair",
        "table",
        "bird",
        "cup",
        "window",
        "building",
        "road",
    ]
    entity_to_id = {e: i for i, e in enumerate(entities)}
    np.random.seed(42)
    embs = np.random.randn(len(entities), dim).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    np.save(EMB_DIR / "pykeen_entity_embeddings.npy", embs)
    with open(EMB_DIR / "pykeen_entity_map.json", "w") as f:
        json.dump(entity_to_id, f)
    console.print(f"  [yellow]Demo embeddings saved: {embs.shape}[/yellow]")


# ── Step F: CLIP text embeddings (NEW) ────────────────────────────────────


def run_clip_embeddings():
    """Compute CLIP text embeddings for top VG entities (free, HuggingFace)."""
    console.print("\n[bold]Step F: CLIP text embeddings[/bold]")

    out_emb = EMB_DIR / "clip_text_embeddings.npy"
    out_map = EMB_DIR / "clip_entity_map.json"
    if out_emb.exists() and out_map.exists():
        console.print("  [dim]SKIP — CLIP embeddings already computed[/dim]")
        return True

    try:
        from transformers import CLIPModel, CLIPProcessor
        import torch

        console.print("  Loading openai/clip-vit-base-patch32 (downloads ~600 MB first time)...")
        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
        processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        model.eval()
    except ImportError:
        console.print("  [yellow]transformers not installed — skipping CLIP[/yellow]")
        return False
    except Exception as e:
        console.print(f"  [yellow]CLIP load failed: {e}[/yellow]")
        return False

    # Get entities from PyKEEN map or fallback
    map_path = EMB_DIR / "pykeen_entity_map.json"
    if map_path.exists():
        with open(map_path) as f:
            entity_to_id = json.load(f)
        entities = list(entity_to_id.keys())[:500]
    else:
        entities = [
            "dog",
            "cat",
            "car",
            "person",
            "tree",
            "chair",
            "table",
            "bird",
            "cup",
            "window",
            "building",
            "road",
            "animal",
            "vehicle",
        ]

    console.print(f"  Computing CLIP embeddings for {len(entities)} entities...")
    all_embs = []
    batch_size = 64
    import torch

    for i in range(0, len(entities), batch_size):
        batch = [f"a photo of a {e.replace('_', ' ')}" for e in entities[i : i + batch_size]]
        try:
            inputs = processor(text=batch, return_tensors="pt", padding=True, truncation=True)
            inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
            with torch.no_grad():
                embs = model.get_text_features(**inputs).pooler_output
                embs = embs / embs.norm(dim=-1, keepdim=True)
            all_embs.append(embs.cpu().numpy())
        except Exception as e:
            console.print(f"  [yellow]CLIP batch {i} failed: {e}[/yellow]")

    if all_embs:
        result = np.vstack(all_embs)
        np.save(out_emb, result)
        with open(out_map, "w") as f:
            json.dump({e: i for i, e in enumerate(entities[: len(result)])}, f)
        console.print(f"  [green]CLIP embeddings: {result.shape} saved[/green]")
    return True


# ── Step G: Wikidata enrichment (NEW) ─────────────────────────────────────


def run_wikidata_enrichment():
    """Enrich top entities with Wikidata instance-of types (free SPARQL endpoint)."""
    console.print("\n[bold]Step G: Wikidata entity enrichment[/bold]")

    out_path = EMB_DIR / "wikidata_enrichment.json"
    if out_path.exists():
        console.print("  [dim]SKIP — Wikidata enrichment already done[/dim]")
        return True

    map_path = EMB_DIR / "pykeen_entity_map.json"
    if map_path.exists():
        with open(map_path) as f:
            entity_to_id = json.load(f)
        entities = list(entity_to_id.keys())[:30]
    else:
        entities = ["dog", "cat", "car", "tree", "person", "bird", "chair"]

    try:
        from SPARQLWrapper import SPARQLWrapper, JSON as SPARQL_JSON

        sparql = SPARQLWrapper("https://query.wikidata.org/sparql")
        sparql.setReturnFormat(SPARQL_JSON)
        sparql.setTimeout(15)
        sparql.addCustomHttpHeader("User-Agent", "KG-LTN-2026-Research/1.0")
    except ImportError:
        console.print("  [yellow]SPARQLWrapper not installed — skipping Wikidata[/yellow]")
        return False

    enriched = {}
    for entity in entities[:20]:
        query = f"""
        SELECT ?typeLabel WHERE {{
          ?item rdfs:label "{entity}"@en .
          ?item wdt:P31 ?type .
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
        }} LIMIT 3
        """
        try:
            sparql.setQuery(query)
            results = sparql.query().convert()
            types = [
                b["typeLabel"]["value"] for b in results.get("results", {}).get("bindings", [])
            ]
            if types:
                enriched[entity] = types
        except Exception:
            pass

    with open(out_path, "w") as f:
        json.dump(enriched, f, indent=2)
    console.print(f"  [green]Wikidata types for {len(enriched)} entities -> {out_path.name}[/green]")
    return True


# ── Test support functions ──────────────────────────────────────────────────

DEMO_TRIPLES = [
    ("dog", "IsA", "animal"),
    ("cat", "IsA", "animal"),
    ("car", "IsA", "vehicle"),
    ("dog", "CapableOf", "run"),
    ("bird", "CapableOf", "fly"),
    ("chair", "UsedFor", "sitting"),
    ("table", "HasA", "legs"),
    ("bird", "IsA", "animal"),
    ("car", "HasA", "wheel"),
    ("person", "CapableOf", "walk"),
]


def _demo_triples():
    return list(DEMO_TRIPLES)


def _demo_embeddings(triples=None, dim=128):
    if triples is None:
        triples = DEMO_TRIPLES
    entities = sorted(set(e for triple in triples for e in (triple[0], triple[2])))
    rng = np.random.default_rng(42)
    embs = rng.standard_normal((len(entities), dim)).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    entity_to_id = {e: i for i, e in enumerate(entities)}
    return triples, embs, entity_to_id


# ── Main ───────────────────────────────────────────────────────────────────


def main():
    console.print(
        Panel.fit(
            "[bold]KG-LTN 2026 — Pipeline Step 10: PyKEEN, CLIP & Wikidata Embeddings[/bold]",
            border_style="#FF7F50",
        )
    )

    run_pykeen_embeddings()
    run_clip_embeddings()
    run_wikidata_enrichment()

    console.print()
    console.print(
        Panel(
            "[bold green]Phase 3 complete![/bold green]\n"
            "Run next: [bold]python scripts/train_ltn.py[/bold]",
            border_style="green",
        )
    )


if __name__ == "__main__":
    main()
