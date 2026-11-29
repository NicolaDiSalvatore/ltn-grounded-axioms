# Thesis Improvement 2.0

**Neuro-symbolic validation of a knowledge graph.** The pipeline turns Visual Genome (VG), ConceptNet and WordNet into **first-order logic (FOL) axioms**, trains a **Logic Tensor Network (LTN)** on them, and tests on held-out data whether the network learned something from the axioms that it would not learn from the facts alone.

All trained axioms come from the rule-based pipeline; LLM-proposed axioms are only verified, not trained on (finding 5).

---

## Architecture

```
Visual Genome ─┐                                   ┌─► RotatE KG embeddings ─┐
ConceptNet ────┼─► alignment ─► hierarchies ─► FOL ┤                         ├─► LTN ─► evaluation
WordNet ───────┘   (steps 1-3)  (4-7)   axioms (8) └─► bge text vectors ─────┘  (11)    (12)
                                                        (step 10)
```

**1. Symbolic stage (steps 0-9): from data to axioms.**
- ConceptNet goes into SQLite; every label gets a bge-small sentence vector.
- VG's predicate senses are often wrong ("riding" → `depend_on`), so frequent predicates are remapped first.
- Each VG WordNet synset is then aligned to its closest ConceptNet concepts.
- Hierarchies follow the aligned WordNet sense (`hat` → headdress → clothing), with ConceptNet edges as a WordNet-checked fallback.
- **Domain/range** per relation: a greedy cover of the observed subjects (objects) by at most 4 hypernym classes, each adding ≥ 5% coverage, ≥ 60% in total. Example: `wear(x,y) → person(x)`, `wear(x,y) → clothing(y) ∨ covering(y) ∨ device(y)`.
- Step 8 writes five axiom families: IsA `A → B`, synonymy `A ↔ B`, disjointness `¬(A ∧ B)`, and positive/negative domain and range.

**2. Embeddings (step 10).**
- RotatE is trained on the ConceptNet subgraph between axiom concepts (about 58k triples, 6k entities).
- Every triple between the two concepts of a validation or test axiom is removed first, so the vectors cannot leak held-out knowledge.
- Optional bge text vectors of the concept labels sit side by side with them (`LTN_ENTITY_FEATURES=both`).

**3. LTN (step 11).**
- **Model:** each predicate is a fuzzy-truth network over the frozen concept vectors. One shared unary network and one shared binary network are conditioned on a predicate vector (the predicate's own KG vector, projected), so a class never trained can still be scored.
- **Facts** prevent "everything false" from satisfying every implication:
  - *grounding facts*: P(e_P) = 1, IsA positives, Disjoint and hierarchy-based class negatives;
  - *relational facts*: VG triples R(s, o) = 1 plus corrupted pairs = 0.
- **Logic:** the axioms enter the loss as ∀-quantified formulas (LTNtorch: Reichenbach implication, pMeanError p = 2).
- **Checkpoint:** chosen on a validation split.

**4. Evaluation (step 12 and scripts).**
- **Splits** are seeded and shared by steps 10–12:
  - axioms: 70/10/20 train/validation/test, stratified by type;
  - VG triples: split by subject–object pair, so a test pair is never seen in training;
  - optionally, 10% of concepts are held out entirely.
- **Negatives** are *sibling* concepts never seen in that role (man rides *cat*), not only random ones.
- **Baselines:** an untrained network, corrupted axioms, the **facts-only** model (same network and facts, axiom loss removed), embedding cosine, and an LLM.
- All differences are paired bootstraps with 95% intervals, over three training seeds.

---

## Results

Scores are ROC-AUC on held-out data (0.5 = chance, 1 = perfect), mean of three training seeds unless stated. *Membership* = "is a puppy a dog?". *Domain/range* = "can a man ride a horse?" against a hard negative of the same kind that never occurs in that role ("man rides cat").

| | Domain/range model | Membership model (+19k IsA axioms) | Embedding cosine | LLM (gpt-oss-120b) |
|---|---|---|---|---|
| Membership | 0.808 | **0.912** | 0.774 | **0.940** |
| Domain / range | **0.844 / 0.810** | 0.708 / 0.650 | 0.679 / 0.647 | 0.711 / 0.684 ¹ |

¹ Best prompt, on a sample where the domain/range model scores 0.872 / 0.835.

1. **The axioms teach "who does what", not "what is what".** Against the facts-only model, the axioms add **+0.17 / +0.17** to domain/range, in every seed and also for concepts never seen in training. They add nothing to membership: an IsA axiom "puppy → dog" also enters training as the fact dog(puppy), so the facts-only model already has it.
2. **Taxonomy and roles pull against each other.** 19k extra IsA axioms raise membership (0.81 → 0.91) but lower domain/range (0.84 → 0.71). With much taxonomy, "animal" means *is an animal* (a cat qualifies, so "man rides cat" looks fine); without it, "animal" means *the kind of animal that gets ridden*. Hence two final models.
3. **An LLM knows the taxonomy but not the roles.** The LLM matches the best LTN on membership (0.94) but stays 0.16 / 0.15 below the domain/range model even with its best prompt. The LLM judges what is *possible*; the LTN learns what *typically appears in images*: grounded, data-specific knowledge.
4. **Downstream benefit is real but small.** Predicting the hidden relation of a subject–object pair (MRR, ~300 candidates), the axioms improve the relation network (+0.046; +0.108 for unseen concepts), but simple co-occurrence counts are much stronger (0.636 vs 0.422), and on top of them the axioms add little.
5. **The pipeline turns LLM knowledge into grounded knowledge.** Asked for the typical subject/object classes of 175 relations, the LLM is plausible to a human 81% of the time, but only 32% of its classes hold in held-out VG triples. The pipeline's evidence and LTN checks keep 406 of 1,214, of which 63% hold (16% of the rejected). They do not separate human-plausible from implausible (0.84 vs 0.80): they filter for *typical in images*, not for hallucinations.

| Supporting numbers | |
|---|---|
| Domain/range AUC, axioms vs facts only | 0.844 / 0.810 vs 0.67 / 0.64 (+0.17 / +0.17, all seeds) |
| Same, concepts never trained on (one seed) | 0.826 / 0.807 vs 0.783 / 0.672 (+0.04 / +0.14) |
| Predicate ranking MRR (relation network / count prior / both) | 0.422 / 0.636 / 0.643; unseen concepts 0.393 / 0.460 / 0.490 |
| Relation network, axioms − facts only | +0.046 [+0.040, +0.053]; unseen concepts +0.108 |
| LLM axioms holding in held-out VG triples (all / kept / rejected) | 0.32 / 0.63 / 0.16 (rule-based axioms 0.49) |
| LLM axioms judged plausible by a human (all / kept / rejected, n = 150) | 0.81 / 0.84 / 0.80 |

**In one sentence:** automatically built axioms give the network knowledge of which kinds of things play which role in real images, knowledge that facts alone, embedding similarity and an LLM do not provide; they do not help plain taxonomy, and co-occurrence counts remain the stronger practical predictor.

---

## Installation

```bash
pip install -r requirements.txt          # or: pip install -e ".[dev]"
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('wordnet'); nltk.download('words')"
```

- `data/*.joblib` files need **pandas ≥ 2.3 / numpy 2**.
- Inputs in `data/`: the [Visual Genome](https://homes.cs.washington.edu/~ranjay/visualgenome/api.html) JSON files, ConceptNet 5.7 `assertions.csv.gz`, and `numberbatch.txt.gz` (step 0 converts them). `python run_pipeline.py --check` verifies them.
- On a machine with HTTPS scanning (e.g. Avast), model downloads fail with `CERTIFICATE_VERIFY_FAILED`. Point Python at a bundle that also holds the scanner's root certificate (verification stays on):
  ```powershell
  $b = "$env:USERPROFILE\ca-bundle-avast.pem"
  Get-Content (python -c "import certifi;print(certifi.where())"), "C:\ProgramData\Avast Software\Avast\wscert.pem" | Set-Content $b
  $env:SSL_CERT_FILE = $b; $env:REQUESTS_CA_BUNDLE = $b
  ```

## Running

```bash
python run_pipeline.py                    # full pipeline, steps 0-12
python run_pipeline.py --steps 1-5        # a range (also --step 11, --steps 1,3,5)
python run_pipeline.py --resume           # skip completed steps (--status, --reset-state, --retry 2)
```

A killed run leaves `.pipeline.lock` behind; delete it if no pipeline process is running.

| Step | Script | What it does |
|---|---|---|
| 0 | `process_conceptnet_data.py` | ConceptNet database, label embeddings, step-8 threshold calibration |
| 1 | `process_flattening.py` | Flatten the VG JSON into DataFrames |
| 2 | `process_alignment.py` | Align VG synsets to ConceptNet |
| 3, 9 | `process_statistics_pass1/2.py` | Concept lists, final statistics and plots |
| 4-5 | `process_similarities_generation.py`, `process_triples_generations.py` | Synonyms/antonyms and triples from ConceptNet |
| 6 | `process_hierarchies_generation.py` | WordNet-checked IsA hierarchies |
| 7 | `process_PD_PR_ND_NR_generations.py` | Domain/range lists for relations |
| 8 | `process_fol_axioms.py` | The FOL axioms |
| 10 | `embeddings.py` | RotatE KG embeddings, SigLIP 2 text embeddings |
| 11 | `train_ltn.py` | Train the grounded LTN |
| 12 | `evaluate.py` | Held-out evaluation against the baselines |

Changing the concept embeddings changes the alignment, so re-run steps 0-12.

### Demo

```bash
python scripts/export_demo_assets.py      # builds demo/build/ (~90 MB, a ready Hugging Face Space)
python demo/build/app.py
```

A Gradio app over the two final models and their facts-only twins: **Roles** (can *X* do *R* to *Y*? relation truth and domain/range classes per model), **Membership** (is *X* a *C*? plus each model's top classes), **LLM axioms** (the LLM's proposals for a relation and the pipeline's verdicts), **Predict the relation** (count prior vs LTN). Subject and object can also be picked from an uploaded image (SigLIP 2). Deployment: `demo/README.md`. The older `scripts/demo.py` shows the axioms around concepts detected in an image.

### Final configurations

```bash
# Domain/range model
set LTN_ENTITY_FEATURES=both
set LTN_CLASS_NEGATIVES=on
python run_pipeline.py --steps 11-12

# Membership model: the same, plus
set LTN_EXTRA_TRAIN_AXIOMS=all
set LTN_EXTRA_AXIOM_TYPES=IsA
set LTN_EXTRA_AXIOM_BATCH=113
```

### Experiments

| Script | Purpose |
|---|---|
| `scripts/run_ablation.py --variants pos_neg,pos_neg_noax --seeds 42,43,44` | Axioms vs facts only over several seeds (`--concepts-only` for held-out concepts, `--tag` to name runs) |
| `scripts/llm_judge.py [--compare CKPT ...]` | LLM baseline on the same items (Groq; key `GROQ_API_KEY` in the git-ignored `.env`; answers cached) |
| `scripts/predicate_ranking.py [--concepts]` | Downstream predicate prediction |
| `scripts/llm_axioms.py [--dry-run] [--export-labels]` | LLM-proposed domain/range axioms, verified by the pipeline |

### Main settings

| Variable | Default | Meaning |
|---|---|---|
| `LTN_ENTITY_FEATURES` | `kge` | Concept vectors: `kge` (RotatE), `text` (bge), `both` |
| `LTN_SHARED_PREDICATES` | `on` | One shared network for all predicates (`off`: one MLP each) |
| `LTN_RELATIONAL_FACTS` | `pos_neg` | VG triples (and corrupted ones) as training facts |
| `LTN_CLASS_NEGATIVES` | `off` | Negative examples for class predicates |
| `LTN_EXTRA_TRAIN_AXIOMS` / `_TYPES` / `LTN_EXTRA_AXIOM_BATCH` | 0 / all / 256 | Extra train-only axioms |
| `LTN_AXIOM_WEIGHT` | 1 | 0 = facts-only baseline |
| `LTN_DR_AXIOMS` | `thesis` | Domain/range train axioms: `thesis`, `llm_kept` (LLM classes that passed `llm_axioms.py`), `llm_all` (all LLM classes), `both` (thesis + `llm_kept`); test items unchanged |
| `LTN_CONCEPT_SPLIT` | `off` | Hold out 10% of concepts entirely |
| `LTN_SEED` / `LTN_SPLIT_SEED` | 42 / 42 | Training seed / split seed |
| `LTN_EPOCHS`, `LTN_MAX_AXIOMS`, `LTN_BACKEND` | 100, 3000, `auto` | Epochs, axiom sample, LTNtorch or native |
| `CONCEPT_EMBEDDINGS`, `KGE_MODEL`, `VLM_MODEL` | `sentence` (bge-small), RotatE, SigLIP 2 | Swappable components |

Every other option is documented where it is read: the top of `scripts/train_ltn.py` (LTN) and `src/config.py` (steps 0-10).

---

## Repository

- `src/`: library modules: alignment, hierarchies and KG filters (`kg_filters.py`), axiom generation and quality filters (`fol_axioms.py`, `axiom_quality.py`), shared splits (`splits.py`), VG relational facts (`relational_grounding.py`), embeddings and vision-language wrappers.
- `scripts/`: pipeline steps and experiments.
- `tests/`: pytest suite (`pytest`).
- `old_src/`, `old_scripts/`: original thesis code, for reference only.

## Limitations

- **Domain/range means "typical in Visual Genome", not "possible".** A hard negative can be true but unannotated (*temple has roof*).
- **Coverage:** only relations that occur in VG with both concepts embedded are grounded by triples; many relation names are WordNet senses that misname the VG predicate (`solve` = "licking"), though the data defines them.
- **Variance:** three training seeds and bootstrap intervals; held-out-concept results use one seed; variance over splits is not measured.
- **Pretrained features:** bge vectors are not split-aware; comparisons with facts only and cosine use the same features and stay fair.
- **ConceptNet 5.7 is unmaintained and noisy**; the filters remove most, not all, of the noise.
