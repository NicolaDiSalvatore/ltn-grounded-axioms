# Grounded Axioms for Logic Tensor Networks

![Python](https://img.shields.io/badge/python-%E2%89%A53.9-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Tests: pytest](https://img.shields.io/badge/tests-pytest-informational)
[![Demo on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20demo-Hugging%20Face%20Space-yellow)](https://huggingface.co/spaces/NicolaDiSalvatore/ltn-grounded-axioms)

**Neuro-symbolic validation of a knowledge graph.** The pipeline turns Visual Genome, ConceptNet and WordNet into **first-order logic axioms**, trains a **Logic Tensor Network** on them, and tests on held-out data whether the axioms teach anything the facts alone do not.

It extends my MSc thesis, [*Integrating Knowledge Graphs With Logic Tensor Networks*](https://webthesis.biblio.polito.it/33407/) (Politecnico di Torino, 2024), adding shared splits, held-out concepts, facts-only twins, embedding and LLM baselines, and a downstream task.

**Live demo:** [huggingface.co/spaces/NicolaDiSalvatore/ltn-grounded-axioms](https://huggingface.co/spaces/NicolaDiSalvatore/ltn-grounded-axioms), the final models running in the browser.

[![The Roles section of the demo: "man ride horse" checked by models trained with and without the rules](demo/demo.gif)](https://huggingface.co/spaces/NicolaDiSalvatore/ltn-grounded-axioms)

---

## How it works

```
Visual Genome ─┐                                   ┌─► RotatE KG embeddings (10) ─┐
ConceptNet ────┼─► alignment ─► hierarchies ─► FOL ┤                              ├─► LTN ─► evaluation
WordNet ───────┘   (steps 0-3)  (4-7)   axioms (8) └─► bge label vectors (0) ─────┘  (11)    (12)
```

1. **Symbolic stage (steps 0-9).** VG synsets are aligned to ConceptNet (after remapping misnamed VG predicates); hierarchies follow WordNet (`hat` → headdress → clothing). Each relation's domain/range is a greedy cover of its observed subjects/objects by ≤ 4 hypernym classes (`wear(x,y) → person(x)`). Step 8 writes IsA, synonymy, disjointness and positive/negative domain/range axioms.
2. **Embeddings (step 10).** RotatE on the ConceptNet subgraph (~58k triples, 6k entities), with every held-out axiom pair removed to prevent leakage; optionally alongside bge label vectors.
3. **LTN (step 11).** One network scores all classes and another all relations. Each takes the predicate's KG embedding as input, so classes with no training axioms can still be scored from their position in the graph. Each axiom enters the loss as a "for all" formula with a truth score between 0 and 1 (LTNtorch, Reichenbach implication, pMeanError p = 2). Because an implication is true whenever its premise is false, a network that answers "false" to everything would satisfy such axioms; training also on known facts (class memberships from the graph, and VG triples with corrupted copies as negatives) rules this out.
4. **Evaluation (step 12).** Axioms are split 70/10/20 into train/validation/test with a fixed seed. VG triples are split by subject–object pair, so a test pair never appears in training under any relation; optionally, 10% of concepts are held out entirely. Negatives are hard: one argument is swapped for a *sibling* concept, so *man rides horse* becomes *man rides cat*. The model is compared with an untrained network, embedding cosine, an LLM and its **facts-only twin** (same network and facts, but no axioms in the loss: `LTN_AXIOM_WEIGHT=0`), which isolates what the axioms add; corrupted axioms serve as a control. Differences are reported with 95% paired-bootstrap intervals over three training seeds (one seed for held-out concepts).

---

## Results

Scores are ROC-AUC on held-out examples, averaged over three training seeds: the probability that the model ranks a random true example above a random false one (1 = perfect, 0.5 = chance). *Membership* asks what things are ("is a puppy a dog?"). *Domain/range* asks who can do what to what: "man rides horse" should score above a hard negative such as "man rides cat".

| | Domain/range model | Membership model (+19k IsA axioms) | Embedding cosine | LLM (gpt-oss-120b) |
|---|---|---|---|---|
| Membership | 0.808 | **0.912** | 0.774 | **0.940** |
| Domain / range | **0.844 / 0.810** | 0.708 / 0.650 | 0.679 / 0.647 | 0.711 / 0.684 ¹ |

¹ Best prompt, on a sample where the domain/range model scores 0.872 / 0.835.

1. **Axioms teach "who does what", not "what is what".** +0.17 / +0.17 on domain/range over the facts-only twin, in every seed (+0.04 / +0.14 on unseen concepts); nothing on membership, since each IsA axiom is already a training fact.
2. **Taxonomy and roles pull against each other.** 19k extra IsA axioms raise membership (0.81 → 0.91) but lower domain/range (0.84 → 0.71): "animal" drifts from *ridden kind of animal* to *any animal*. Hence two final models.
3. **An LLM knows the taxonomy, not the roles.** It matches the LTN on membership but trails by 0.16 / 0.15 on domain/range: it judges what is *possible*, the LTN what is *typical in images*.
4. **Downstream gain is real but small.** For relation prediction (MRR), axioms add +0.046 [+0.040, +0.053] (+0.108 on unseen concepts), but co-occurrence counts are far stronger (0.636 vs 0.422; 0.643 combined).
5. **The pipeline grounds LLM knowledge.** LLM-proposed domain/range classes are 81% human-plausible but only 32% hold in held-out VG (rule-based: 49%). The checks keep 406 of 1,214, of which 63% hold; they filter for typicality, not hallucination. Trained axioms all come from the rule-based pipeline.

### The two final models

Same architecture, features (`LTN_ENTITY_FEATURES=both`), facts and step-8 axioms; each has a facts-only twin (`*_noax*`).

| | Domain/range model | Membership model |
|---|---|---|
| Answers | "Can *X* do *R* to *Y*?" (`ride(man, horse)`) | "Is *X* a *C*?" (`dog(puppy)`) |
| Training | Step-8 axioms + facts | The same, **plus** extra train-only IsA axioms (113 per step) |
| Thesis checkpoint | `data/evaluation/f5_both_seeds_2026-11-22/checkpoints/ltn_best_pos_neg_s42.pt` | `data/evaluation/axiom_type_filter_2026-11-24/checkpoints/ltn_best_pos_neg_isa.pt` |

---

## Installation

```bash
pip install -r requirements.txt          # or: pip install -e ".[dev]"
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('wordnet'); nltk.download('words')"
```

- Requires **pandas ≥ 2.3 / numpy 2** (for `data/*.joblib`).
- Put in `data/`: the [Visual Genome](https://homes.cs.washington.edu/~ranjay/visualgenome/api.html) JSON files, ConceptNet 5.7 `assertions.csv.gz` and `numberbatch.txt.gz`; check with `python run_pipeline.py --check`.
- Behind an HTTPS-scanning antivirus, set `SSL_CERT_FILE` and `REQUESTS_CA_BUNDLE` to `certifi`'s bundle plus the scanner's root certificate.

## Running

```bash
python run_pipeline.py                    # full pipeline, steps 0-12
python run_pipeline.py --steps 1-5        # a range (also --step 11, --steps 1,3,5)
python run_pipeline.py --resume           # skip completed steps (--status, --reset-state, --retry 2)
```

Delete a stale `.pipeline.lock` after a killed run. Changing the concept embeddings requires re-running steps 0-12.

| Step | Script | What it does |
|---|---|---|
| 0 | `process_conceptnet_data.py` | ConceptNet database, bge label embeddings |
| 1 | `process_flattening.py` | Flatten the VG JSON |
| 2 | `process_alignment.py` | Align VG synsets to ConceptNet |
| 3, 9 | `process_statistics_pass1/2.py` | Concept lists, statistics, plots |
| 4-5 | `process_similarities_generation.py`, `process_triples_generations.py` | Synonyms/antonyms, triples |
| 6 | `process_hierarchies_generation.py` | IsA hierarchies |
| 7 | `process_PD_PR_ND_NR_generations.py` | Domain/range lists |
| 8 | `process_fol_axioms.py` | FOL axioms |
| 10 | `embeddings.py` | RotatE and SigLIP 2 embeddings |
| 11 | `train_ltn.py` | Train the LTN |
| 12 | `evaluate.py` | Held-out evaluation |

### Final configurations

`LTN_RUN_NAME` keeps each run's checkpoint and evaluation separate. In PowerShell use `$env:NAME="value"`.

```bash
# Domain/range model
LTN_RUN_NAME=dr LTN_ENTITY_FEATURES=both LTN_CLASS_NEGATIVES=on \
  python run_pipeline.py --steps 11-12

# Membership model: the same, plus the extra IsA axioms
LTN_RUN_NAME=membership LTN_ENTITY_FEATURES=both LTN_CLASS_NEGATIVES=on \
LTN_EXTRA_TRAIN_AXIOMS=all LTN_EXTRA_AXIOM_TYPES=IsA LTN_EXTRA_AXIOM_BATCH=113 \
  python run_pipeline.py --steps 11-12
```

For the facts-only twins add `LTN_AXIOM_WEIGHT=0` and name the runs `dr_noax` / `membership_noax`. The demo export uses these checkpoints if present, otherwise the thesis ones.

### Demo

The [live demo](https://huggingface.co/spaces/NicolaDiSalvatore/ltn-grounded-axioms) compares both models, their twins and embedding cosine across four tabs: **Roles** (`man ride horse` vs `man ride cat`), **Membership** (`poodle → canine`), **LLM axioms** (`wear`) and **Predict the relation** (`dog ? frisbee`).

```bash
python scripts/export_demo_assets.py      # Gradio app with image upload: demo/build/
python demo/build/app.py
python scripts/export_static_demo.py      # browser-only version (the live demo): demo/static_build/
```

The static version runs the networks in JavaScript (float16), within 0.001 of Python. Deployment: `demo/README.md`, `demo/static/README.md`.

### Experiments

| Script | Purpose |
|---|---|
| `scripts/run_ablation.py --variants pos_neg,pos_neg_noax --seeds 42,43,44` | Axioms vs facts only over seeds (`--concepts-only`, `--tag`) |
| `scripts/llm_judge.py [--compare CKPT ...]` | LLM baseline (Groq; `GROQ_API_KEY` in `.env`) |
| `scripts/predicate_ranking.py [--concepts]` | Downstream relation prediction |
| `scripts/llm_axioms.py [--dry-run] [--export-labels]` | LLM-proposed domain/range axioms |

### Main settings

| Variable | Default | Meaning |
|---|---|---|
| `LTN_ENTITY_FEATURES` | `kge` | `kge` (RotatE), `text` (bge), `both` |
| `LTN_CLASS_NEGATIVES` | `off` | Negative examples for class predicates |
| `LTN_EXTRA_TRAIN_AXIOMS` / `_TYPES` / `LTN_EXTRA_AXIOM_BATCH` | 0 / all / 256 | Extra train-only axioms |
| `LTN_AXIOM_WEIGHT` | 1 | 0 = facts-only twin |
| `LTN_DR_AXIOMS` | `thesis` | Domain/range axioms: `thesis`, `llm_kept`, `llm_all`, `both` |
| `LTN_CONCEPT_SPLIT` | `off` | Hold out 10% of concepts |
| `LTN_SEED` / `LTN_SPLIT_SEED` | 42 / 42 | Training / split seed |

All other options are documented at the top of `scripts/train_ltn.py` and in `src/config.py`.

---

## Tests and repository

```bash
pytest                           # whole suite (after pip install -e ".[dev]")
```

- `src/`: alignment, hierarchies, KG and axiom filters, splits, relational grounding, embeddings.
- `scripts/`: pipeline steps and experiments. `demo/`: Gradio and static front ends. `tests/`: one module per step, plus splits, training, evaluation, LLM and demo tests.

## Limitations

- Domain/range means "typical in Visual Genome", not "possible": some hard negatives are true but unannotated.
- Only relations occurring in VG are grounded by triples; many WordNet-based relation names misname the VG predicate (`solve` = "licking").
- Rule classes without a knowledge-graph vector are dropped before training: 386 of the 439 training domain/range rules lose at least one class, and 57 lose all of them. `ride` keeps only *event* and *board* as objects, so the score says how well a concept fits the role, not what it is.
- Held-out-concept results use one seed; variance over splits is not measured.
- ConceptNet 5.7 is noisy; the filters remove most, not all, of it.
- **Next:** training on verified LLM axioms (runs pending), and using the domain/range model as a plausibility prior for scene graph generation, the thesis's original goal.

---

## Credits

**Author:** Nicola Di Salvatore ([GitHub](https://github.com/NicolaDiSalvatore)). **Thesis** supervisor: Lia Morra; code, PDF and slides in the [thesis repository](https://github.com/NicolaDiSalvatore/integrating-knowledge-graphs-with-logic-tensor-networks).

Visual Genome (Krishna et al., 2017), ConceptNet 5.7 (Speer et al., 2017), WordNet (Miller, 1995), Logic Tensor Networks (Badreddine et al., 2022) via [LTNtorch](https://github.com/tommasocarraro/LTNtorch), RotatE (Sun et al., 2019), bge-small (Xiao et al., 2023), SigLIP 2 (Tschannen et al., 2025), gpt-oss-120b via Groq.

## Citation

Cite the thesis for the method and the software for this code ([`CITATION.cff`](CITATION.cff)).

```bibtex
@mastersthesis{disalvatore2024integrating,
  author = {Di Salvatore, Nicola},
  title  = {Integrating Knowledge Graphs With Logic Tensor Networks},
  school = {Politecnico di Torino},
  type   = {{MSc} thesis},
  year   = {2024},
  url    = {https://webthesis.biblio.polito.it/id/eprint/33407}
}

@software{disalvatore2026ltngroundedaxioms,
  author  = {Di Salvatore, Nicola},
  title   = {Grounded Axioms for Logic Tensor Networks: Neuro-symbolic Validation of a Knowledge Graph},
  year    = {2026},
  license = {MIT},
  url     = {https://github.com/NicolaDiSalvatore/ltn-grounded-axioms}
}
```

## License

Code: [MIT](LICENSE). Datasets keep their licenses (Visual Genome: CC BY 4.0; ConceptNet: CC BY-SA 4.0). Bug reports and questions are welcome as [issues](https://github.com/NicolaDiSalvatore/ltn-grounded-axioms/issues).
