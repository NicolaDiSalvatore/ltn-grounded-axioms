---
title: Grounded LTN axioms
emoji: 🧩
colorFrom: indigo
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Logic Tensor Networks trained on grounded KG axioms
---

# Grounded axioms in a Logic Tensor Network

Logic Tensor Networks trained on axioms built automatically from Visual Genome, ConceptNet
and WordNet, each next to the same network trained on facts only. The four models run in
the browser (plain JavaScript, float16 weights, about 12 MB).

- **Roles**: can *X* do *R* to *Y*? Relation truth and domain/range classes.
- **Membership**: is *X* a *C*? Each model's truth value and top classes.
- **LLM axioms**: the classes an LLM proposed for a relation and the pipeline's verdict on each.
- **Predict the relation**: top relations for a subject–object pair (count prior, LTN, both).

Code and results: <https://github.com/NicolaDiSalvatore/ltn-grounded-axioms>.

## Build and run locally

```bash
python scripts/export_demo_assets.py --no-vision   # model assets (shared with the Gradio demo)
python scripts/export_static_demo.py               # writes demo/static_build/
python -m http.server -d demo/static_build         # open http://localhost:8000
```

## Deploy

```bash
hf repos create <user>/<space-name> --repo-type space --space-sdk static
hf upload <user>/<space-name> demo/static_build . --repo-type space
```
