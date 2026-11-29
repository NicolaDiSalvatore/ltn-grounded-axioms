"""
Pipeline step 10: KG embeddings, vision-language text embeddings, Wikidata.

  Step E — PyKEEN KG embeddings (KGE_MODEL: RotatE (default) | ComplEx | TransE).
           RotatE/ComplEx entity embeddings are complex; they are stored as
           real vectors [Re; Im] (2 × EMBEDDING_DIM). Link-prediction metrics
           (MRR, Hits@k on the held-out 10 %) go to kge_metrics.json.
  Step F — Text embeddings with SigLIP 2 (VLM_MODEL, CLIP fallback), stored as
           vlm_text_embeddings.npy + vlm_entity_map.json + vlm_model.json.
  Step G — Wikidata enrichment (instance-of types).
"""






import os
import sys
import json
import time
from pathlib import Path

import joblib
import numpy as np
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

# Must precede `from src import ...` so the script also runs without PYTHONPATH.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config

load_dotenv()
console = Console()


JOBLIB_DIR = config.JOBLIB_DIR
EMB_DIR = config.EMB_DIR
JOBLIB_DIR.mkdir(parents=True, exist_ok=True)
EMB_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = os.getenv("DEVICE", "cpu")


def concept_label(entity):
    """'/c/en/ice_cream/n' -> 'ice cream' (ConceptNet label is the 3rd URI segment)."""
    parts = [p for p in str(entity).split("/") if p]
    label = parts[2] if len(parts) >= 3 and parts[0] == "c" else str(entity)
    return label.replace("_", " ")


# ── Step E: PyKEEN KG embeddings ─────────────────────────────────────────
KGE_MODELS = {"rotate": "RotatE", "complex": "ComplEx", "transe": "TransE"}


def complex_to_real(embs):
    """Complex (n, d) embeddings -> real (n, 2d) as [Re | Im]; real input is returned as-is."""
    embs = np.asarray(embs)
    if np.iscomplexobj(embs):
        return np.concatenate([embs.real, embs.imag], axis=-1).astype(np.float32)
    return embs.astype(np.float32)


def _entity_matrix(model):
    import torch

    t = model.entity_representations[0](indices=None).detach().cpu()
    if torch.is_complex(t):
        t = t.resolve_conj()  # numpy() refuses tensors with a lazy conjugate bit
    return complex_to_real(t.numpy())


def _link_prediction_metrics(result):
    """MRR / Hits@k (both directions, realistic ranks) on the test split."""
    out = {}
    try:
        mr = result.metric_results
        for name, key in [("mrr", "both.realistic.inverse_harmonic_mean_rank"),
                          ("hits@1", "both.realistic.hits_at_1"),
                          ("hits@3", "both.realistic.hits_at_3"),
                          ("hits@10", "both.realistic.hits_at_10")]:
            out[name] = float(mr.get_metric(key))
    except Exception as e:
        out["error"] = str(e)
    return out


def _remove_heldout_pairs(triples):
    """
    Leave out every triple between the two concepts of a validation / test /
    held-out-concept axiom (in either direction, any relation), so the frozen
    KG embeddings cannot already encode held-out axioms. The split is the one
    step 11 uses (src/splits.py, same seed); step 11 checks the stored hash.
    Returns (kept triples, number removed, hash of the excluded pairs).
    """
    from src import splits
    from scripts import train_ltn

    console.print("  Computing the step-11 axiom split to keep held-out pairs out of the embeddings ...")
    train_ltn.load_pipeline_axioms()
    axioms = train_ltn.combine_axioms()
    excluded = splits.excluded_pairs(axioms)

    def term(uri):
        parts = [p for p in uri.split("/") if p]
        return parts[2].lower() if len(parts) >= 3 else uri.lower()

    kept = [t for t in triples if frozenset((term(t[0]), term(t[2]))) not in excluded]
    n_removed = len(triples) - len(kept)
    console.print(f"  Removed {n_removed:,} triples linking the {len(excluded):,} held-out concept pairs")
    return kept, n_removed, splits.pairs_hash(excluded)


def _sweep_configs(default_dim):
    """
    (lr, dim) pairs to try. KGE_SWEEP="lr:dim,lr:dim,..." (default below);
    KGE_SWEEP=off trains the single configuration KGE_LR / EMBEDDING_DIM.
    """
    spec = os.getenv("KGE_SWEEP", "1e-2:64,5e-3:64,1e-3:64,5e-3:128").strip()
    if spec.lower() in ("", "off", "0", "false", "none"):
        return [(float(os.getenv("KGE_LR", "1e-3")), default_dim)]
    out = []
    for item in spec.split(","):
        lr, _, d = item.strip().partition(":")
        out.append((float(lr), int(d) if d else default_dim))
    return out


def _random_baseline(n_entities):
    """Expected link-prediction metrics of a model that ranks entities at random."""
    n = max(int(n_entities), 1)
    return {"mrr": round(float(np.sum(1.0 / np.arange(1, n + 1)) / n), 6),
            **{f"hits@{k}": round(min(k, n) / n, 6) for k in (1, 3, 10)}}


def _fingerprint(triples, model_name, configs, epochs):
    import hashlib

    h = hashlib.sha1()
    for t in triples:
        h.update("\t".join(t).encode("utf-8"))
        h.update(b"\n")
    h.update(repr((model_name, configs, epochs)).encode("utf-8"))
    return h.hexdigest()


def run_pykeen_embeddings():
    """Train KG embeddings (RotatE by default) on ConceptNet triples using PyKEEN."""
    model_name = KGE_MODELS.get(config.KGE_MODEL.lower())
    if model_name is None:
        raise ValueError(f"KGE_MODEL must be one of {sorted(KGE_MODELS.values())}, got {config.KGE_MODEL!r}")
    console.print(f"\n[bold]Step E: PyKEEN {model_name} KG embeddings[/bold]")

    out_emb = EMB_DIR / "pykeen_entity_embeddings.npy"
    out_map = EMB_DIR / "pykeen_entity_map.json"
    out_meta = EMB_DIR / "kge_metrics.json"

    try:
        from pykeen.pipeline import pipeline
        from pykeen.triples import TriplesFactory
        from pykeen.evaluation import RankBasedEvaluator
    except ImportError:
        console.print("  [yellow]PyKEEN not installed — pip install pykeen[/yellow]")
        return False

    triples = _load_triples_for_pykeen()
    triples, n_removed, pairs_hash = _remove_heldout_pairs(triples)
    if len(triples) < 10:
        raise ValueError("Less than 10 triples")

    # For RotatE/ComplEx this is the COMPLEX dimension; stored vectors are 2×dim.
    default_dim = int(os.getenv("EMBEDDING_DIM", "64" if model_name != "TransE" else "128"))
    configs = _sweep_configs(default_dim)
    epochs = int(os.getenv("KGE_EPOCHS", "300"))
    fingerprint = _fingerprint(triples, model_name, configs, epochs)

    # Reuse the embeddings only when they were trained on exactly these triples
    # with these settings; otherwise (new axioms, new model, new sweep) keep
    # the old files as *.bak and retrain.
    if out_emb.exists() and out_map.exists():
        meta = json.loads(out_meta.read_text()) if out_meta.exists() else {}
        if meta.get("fingerprint") == fingerprint:
            console.print(f"  [dim]SKIP — {model_name} embeddings already computed for these triples[/dim]")
            return True
        old = meta.get("model", "TransE")
        console.print(f"  [yellow]Existing {old} embeddings were trained on different triples or "
                      f"settings; retraining (old files kept as *.{old}.bak).[/yellow]")
        for p in (out_emb, out_map, out_meta):
            if p.exists():
                p.replace(p.with_name(f"{p.name}.{old}.bak"))

    t0 = time.time()
    try:
        # RotatE models relation inversion itself; inverse triples are only
        # added for TransE, which cannot represent it.
        tf = TriplesFactory.from_labeled_triples(
            np.array(triples), create_inverse_triples=(model_name == "TransE"))
        training, validation, testing = tf.split([0.8, 0.1, 0.1], random_state=42)
        # Ranking one triple scores it against every entity, so a full
        # validation pass costs |val| x |entities| (≈14 h on CPU for 59k x 240k).
        # Early stopping, model selection and the test metrics use fixed seeded samples.
        n_eval = int(os.getenv("KGE_EVAL_TRIPLES", "2000"))
        validation = _subsample_triples(validation, n_eval, seed=0)
        testing = _subsample_triples(testing, n_eval, seed=1)
        console.print(f"  Split: {training.num_triples:,} train / {validation.num_triples:,} validation / "
                      f"{testing.num_triples:,} test triples (eval capped at {n_eval:,}), "
                      f"{tf.num_entities:,} entities")
        console.print(f"  Sweep (lr, dim): {configs}; up to {epochs} epochs each, early stopping")

        sweep, best = [], None
        for lr, dim in configs:
            t1 = time.time()
            result = pipeline(
                training=training,
                validation=validation,
                testing=testing,
                model=model_name,
                model_kwargs={"embedding_dim": dim},
                training_kwargs={"num_epochs": epochs, "batch_size": 512},
                optimizer="Adam",
                optimizer_kwargs={"lr": lr},
                negative_sampler="basic",
                stopper="early",
                stopper_kwargs={"frequency": 10, "patience": 3},
                # Explicit size: PyKEEN's automatic search is unsafe on CPU.
                evaluation_kwargs={"batch_size": 256},
                device=DEVICE,
                random_seed=42,
            )
            # Model selection on the VALIDATION sample; the test sample is only reported.
            val = RankBasedEvaluator().evaluate(
                result.model, validation.mapped_triples, batch_size=256, use_tqdm=False,
                additional_filter_triples=[training.mapped_triples])
            val_mrr = float(val.get_metric("both.realistic.inverse_harmonic_mean_rank"))
            row = {"lr": lr, "embedding_dim": dim,
                   "epochs_trained": len(result.losses),
                   "validation_mrr": round(val_mrr, 6),
                   "test_metrics": _link_prediction_metrics(result),
                   "minutes": round((time.time() - t1) / 60, 1)}
            sweep.append(row)
            console.print(f"    lr={lr:g} dim={dim}: val MRR {val_mrr:.4f} after "
                          f"{row['epochs_trained']} epochs ({row['minutes']} min)")
            if best is None or val_mrr > best[0]:
                best = (val_mrr, row, result)

        _, best_row, result = best
        entity_embs = _entity_matrix(result.model)
        entity_to_id = {k: int(v) for k, v in result.training.entity_to_id.items()}
        metrics = best_row["test_metrics"]

        np.save(out_emb, entity_embs)
        with open(out_map, "w") as f:
            json.dump(entity_to_id, f)
        out_meta.write_text(json.dumps({
            "model": model_name,
            "embedding_dim": best_row["embedding_dim"],
            "stored_dim": int(entity_embs.shape[1]),
            "lr": best_row["lr"],
            "epochs_trained": best_row["epochs_trained"],
            "max_epochs": epochs,
            "n_triples": len(triples),
            "n_entities": int(entity_embs.shape[0]),
            "n_eval_triples": testing.num_triples,
            "test_metrics": metrics,
            "random_baseline": _random_baseline(entity_embs.shape[0]),
            "sweep": sweep,
            "selected_by": "validation MRR",
            "fingerprint": fingerprint,
            "n_triples_removed_heldout_pairs": n_removed,
            "excluded_pairs_hash": pairs_hash,
        }, indent=2))
        console.print(
            f"  [green]{model_name} embeddings: {entity_embs.shape} saved  "
            f"(lr={best_row['lr']:g}, dim={best_row['embedding_dim']}, "
            f"{(time.time() - t0) / 60:.1f} min)  test {metrics}  "
            f"random baseline {_random_baseline(entity_embs.shape[0])}[/green]"
        )
    except Exception as e:
        console.print(f"  [red]PyKEEN failed: {e}[/red]")
        return False

    return True


def _subsample_triples(factory, n, seed=0):
    """At most `n` triples of a PyKEEN TriplesFactory, chosen with a fixed seed."""
    if n <= 0 or factory.num_triples <= n:
        return factory
    import torch

    gen = torch.Generator().manual_seed(seed)
    idx = torch.randperm(factory.num_triples, generator=gen)[:n]
    return factory.clone_and_exchange_triples(factory.mapped_triples[idx])


def axiom_concepts():
    """Concept names (e.g. 'dog', 'spatial_thing') used in the step-8 axiom files.

    Parsed with the same sources and regex as step 11, so the KG embeds exactly
    the concepts the LTN will ground.
    """
    from scripts.train_ltn import AXIOM_SOURCES, _ATOM_RE, _flatten, concept_name as ax_name

    names = set()
    for fname, method in AXIOM_SOURCES:
        p = JOBLIB_DIR / fname
        if not p.exists():
            continue
        for text in _flatten(joblib.load(p), method):
            for _neg, name, _a, _b in _ATOM_RE.findall(text):
                names.add(ax_name(name))
    return names


def en_uri(uri):
    """'/c/en/dog/n' -> '/c/en/dog' (the key step 11 looks up); non-English -> None."""
    parts = [p for p in str(uri).split("/") if p]
    if len(parts) >= 3 and parts[0] == "c" and parts[1] == "en":
        return f"/c/en/{parts[2].lower()}"
    return None


def filter_triples(df, concepts):
    """English triples whose BOTH ends are axiom concepts, as normalised (h, r, t) tuples.

    Keeping triples with only one axiom-concept end pulls in ~217k neighbour
    entities, and evaluation cost grows with the number of entities.
    """
    keep = {f"/c/en/{c}" for c in concepts}
    out = set()
    for h, r, t in zip(df["start"], df["relation"], df["end"]):
        h, t = en_uri(h), en_uri(t)
        if h in keep and t in keep and h != t:
            out.add((h, str(r), t))
    return sorted(out)


def _load_triples_for_pykeen():
    """ConceptNet triples among the step-8 axiom concepts (falls back to assertions.db)."""
    triples = []
    rels_path = JOBLIB_DIR / "relationships_within_visual_genome.joblib"
    if rels_path.exists():
        df = joblib.load(rels_path)
        if all(c in df.columns for c in ["start", "relation", "end"]):
            concepts = axiom_concepts()
            if not concepts:
                raise ValueError("No step-8 axiom files found: run step 8 before step 10 "
                                 "(training on all triples would take days).")
            triples = filter_triples(df, concepts)
            ents = {e for h, _, t in triples for e in (h, t)}
            console.print(f"  Kept {len(triples):,} of {len(df):,} triples: English, both ends among "
                          f"{len(concepts):,} axiom concepts ({len(ents):,} entities)")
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


def run_vlm_text_embeddings():
    """Text embeddings of KG entities with SigLIP 2 (CLIP fallback)."""
    console.print(f"\n[bold]Step F: vision-language text embeddings ({config.VLM_MODEL})[/bold]")

    out_emb = EMB_DIR / "vlm_text_embeddings.npy"
    out_map = EMB_DIR / "vlm_entity_map.json"
    out_meta = EMB_DIR / "vlm_model.json"
    if out_emb.exists() and out_map.exists():
        console.print("  [dim]SKIP — text embeddings already computed[/dim]")
        return True

    try:
        from src.vision_language import VisionLanguageModel

        vlm = VisionLanguageModel(config.VLM_MODEL, config.VLM_FALLBACK_MODEL, device=DEVICE)
    except ImportError:
        console.print("  [yellow]transformers not installed — skipping text embeddings[/yellow]")
        return False
    except Exception as e:
        console.print(f"  [yellow]Vision-language model load failed: {e}[/yellow]")
        return False
    if vlm.fallback_reason:
        console.print(f"  [yellow]Using fallback {vlm.model_name}: {vlm.fallback_reason}[/yellow]")

    map_path = EMB_DIR / "pykeen_entity_map.json"
    if map_path.exists():
        with open(map_path) as f:
            entity_to_id = json.load(f)
        # Skip numeric ConceptNet nodes ('/c/en/2') that dominate the head of the map.
        entities = [e for e in entity_to_id if not concept_label(e).replace(" ", "").isdigit()][:500]
    else:
        entities = ["dog", "cat", "car", "person", "tree", "chair", "table", "bird",
                    "cup", "window", "building", "road", "animal", "vehicle"]

    console.print(f"  Computing {vlm.kind} text embeddings for {len(entities)} entities...")
    try:
        result = vlm.encode_text([concept_label(e) for e in entities])
    except Exception as e:
        console.print(f"  [red]Text embedding failed: {e}[/red]")
        return False

    np.save(out_emb, result)
    with open(out_map, "w") as f:
        json.dump({e: i for i, e in enumerate(entities[: len(result)])}, f)
    out_meta.write_text(json.dumps(vlm.describe(), indent=2))
    console.print(f"  [green]{vlm.model_name} text embeddings: {result.shape} saved[/green]")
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
        entities = [e for e in entity_to_id if not concept_label(e).replace(" ", "").isdigit()][:30]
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
        # Query by the human label, not the ConceptNet URI ('/c/en/dog' never
        # matches an rdfs:label); escape quotes to keep the SPARQL well-formed.
        label = concept_label(entity).replace("\\", "\\\\").replace('"', '\\"')
        query = f"""
        SELECT ?typeLabel WHERE {{
          ?item rdfs:label "{label}"@en .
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
        except Exception as e:
            console.print(f"  [dim]Wikidata query failed for {entity}: {e}[/dim]")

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
            "[bold]KG-LTN — Pipeline Step 10: KG (RotatE/ComplEx), SigLIP 2 & Wikidata embeddings[/bold]",
            border_style="#FF7F50",
        )
    )

    run_pykeen_embeddings()
    run_vlm_text_embeddings()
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
