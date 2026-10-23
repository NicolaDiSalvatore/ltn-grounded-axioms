# Thesis Improvement 2.0

This project performs **neuro-symbolic reasoning over knowledge graphs**: it aligns concepts (from Visual Genome) with ConceptNet and WordNet, builds conceptual hierarchies, automatically constructs first-order logic (FOL) axioms (thesis pipeline + LLM), trains a **Logic Tensor Network (LTN)** over the learned entity embeddings, and **validates the axioms via LTN satisfaction** (mean, per-relation-type, and consistency summary). No spatial/scene-graph semantics are claimed — the defensible contribution is automated FOL-axiom construction and neuro-symbolic validation of a knowledge graph.

## Folder Structure

- **`src/`** — Core library modules implementing the logic (imported by scripts).
- **`scripts/`** — Orchestration entry points that load data, call `src` functions, and save results.

---

## `scripts/` — Entry Points

| Script | Description |
|---|---|
| `process_flattening.py` | Loads raw Visual Genome JSON files, flattens nested structures (objects, attributes, relationships, scene graphs) into DataFrames and saves merged `.joblib` files. |
| `process_alignment.py` | Aligns WordNet synsets from VG concepts to ConceptNet via Numberbatch embeddings, computing top-1 and top-5 most similar concepts. |
| `process_similarities_generation.py` | Queries ConceptNet for extended synonyms and antonyms of VG concepts (predicates, objects, attributes). |
| `process_hierarchies_generation.py` | Builds hypernym/hyponym hierarchies for VG concepts by following `/r/IsA` chains in ConceptNet. |
| `process_PD_PR_ND_NR_generations.py` | Constructs positive/negative domain and range lists for each predicate using VG relationships expanded with hypernyms. |
| `process_triples_generations.py` | Generates semantic triples between aligned concepts by querying ConceptNet (including synonym-expanded and `RelatedTo`/`CapableOf` relations). |
| `process_fol_axioms.py` | Generates all types of first-order logic axioms (equivalence, negative, ontological, domain, range) using Numberbatch embeddings and precomputed semantic structures. |
| `process_statistics_generation.py` | Computes alignment metrics, axiom counts, aggregate statistics, and produces visualizations (histograms, distributions). |
| `embeddings.py` | Trains PyKEEN (TransE) embeddings on the KG triples, computes CLIP text embeddings, and enriches concepts with Wikidata types. |
| `train_ltn.py` | Loads pipeline axioms, combines thesis + LLM-generated axioms, and trains the Logic Tensor Network (LTN). |
| `evaluate.py` | Neuro-symbolic validation: scores every axiom with the trained LTN over a fixed-seed multi-batch entity sample, reports satisfaction by relation type, flags weak/failed axioms. |
| `demo.py` | Gradio demo: zero-shot concept detection (CLIP) grounded in the KG via nearest-neighbour embeddings and LTN axiom validation. |
| `ex.py` | Minimal test/debug script that configures logging and prints a sample data path. |

---

---

## Running the Pipeline

An orchestrator script is provided at the project root:

```bash
# Show usage
python run_pipeline.py --help

# Check required input files (without running anything)
python run_pipeline.py --check

# Run the full pipeline (steps 1-9)
python run_pipeline.py

# Run a subset of steps
python run_pipeline.py --steps 1-5
python run_pipeline.py --step 7
python run_pipeline.py --steps 1,3,5

# Use a different Python interpreter
python run_pipeline.py --python python3.11
```

### Required Input Files

| File | Source | Location |
|---|---|---|
| **12 Visual Genome JSON files** (`attributes.json`, `objects.json`, `relationships.json`, etc.) | [Visual Genome API](https://homes.cs.washington.edu/~ranjay/visualgenome/api.html) | `data/` |
| **`numberbatch.joblib`** | ConceptNet Numberbatch embeddings (pre-downloaded) | Project root |
| **`assertions.db`** | ConceptNet SQLite assertions database | Project root |

### Pipeline Steps

| Step | Script | Description |
|------|--------|-------------|
| 1 | `process_flattening.py` | Flatten 12 VG JSON files into `.joblib` DataFrames and merge them |
| 2 | `process_alignment.py` | Align VG synsets to ConceptNet via Numberbatch embeddings |
| 3 | `process_statistics_generation.py` (pass 1) | Generate intermediate frequency data & concept lists needed by later steps |
| 4 | `process_similarities_generation.py` | Query ConceptNet for extended synonyms/antonyms |
| 5 | `process_hierarchies_generation.py` | Build hypernym/hyponym hierarchies via `/r/IsA` chains |
| 6 | `process_triples_generations.py` | Generate ConceptNet triples (`RelatedTo`, `CapableOf`, etc.) |
| 7 | `process_PD_PR_ND_NR_generations.py` | Build positive/negative domain & range lists for predicates |
| 8 | `process_fol_axioms.py` | Generate all FOL axioms (equivalence, negative, ontological, domain, range) |
| 9 | `process_statistics_generation.py` (pass 2) | Compute final stats, metrics, and produce visualizations |
| 10 | `embeddings.py` | Generate PyKEEN, CLIP & Wikidata embeddings for the KG concepts |
| 11 | `train_ltn.py` | Load pipeline axioms, combine with LLM axioms, train the KGLTN model |
| 12 | `evaluate.py` | Neuro-symbolic axiom validation: LTN satisfaction by relation type, consistency summary |

> **Note:** Many scripts have `joblib.dump()` output lines commented out. You may need to uncomment the ones relevant to your stage. Step 3 (`process_statistics_generation.py`) serves double duty — it generates intermediate data on first pass and produces final statistics on second pass.

> **Evaluation scope:** `evaluate.py` reports **axiom satisfaction** (LTN truth values over entity embeddings) — not scene-graph Recall@K. Synthetic Recall@K metrics were removed because they were not grounded in real scene-graph predictions.

## `src/` — Core Modules

| Module | Description |
|---|---|
| `flattening.py` | Provides `load_json()` and 12 flattening functions that transform each Visual Genome JSON file type into flat DataFrames. |
| `alignment.py` | Loads Numberbatch embeddings, computes mean synset embeddings from WordNet lemmas, and finds the most similar ConceptNet concepts via cosine similarity. |
| `similarities_generation.py` | Recursively queries ConceptNet for Synonym / Antonym relations to a configurable depth. |
| `hierarchies_generation.py` | Iteratively follows `/r/IsA` edges in ConceptNet to retrieve hypernyms and hyponyms for each concept. |
| `PD_PR_ND_NR_generations.py` | Builds and filters domain/range lists for predicates (hypernym expansion, thresholding). |
| `triples_generation.py` | Queries ConceptNet for relationships between aligned concepts, expands via synonyms, and adds `RelatedTo` / `CapableOf` / `NotCapableOf` columns. |
| `fol_axioms.py` | Implements FOL axiom generators: equivalence (synonym pairs above a threshold), negative (antonym/low-similarity pairs), ontological (hypernym implications), domain, and range axioms. |
| `statistics_generation.py` | Utility functions for counting, alignment metrics (mean, std, ratio, dropoff), predicate/axiom counting, and LaTeX-formatted output. |
| `statistics_generation2.py` | Overlapping variant of `statistics_generation.py`; appears to be an in-progress refactor. |
| `hypernyms_clustering.py` | Experimental clustering of hypernyms using k-means / agglomerative clustering on Numberbatch embeddings with Kneedle elbow-point detection. |
| `__init__.py` | Sets up package-level logging (INFO level, StreamHandler). |
