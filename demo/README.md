---
title: KG-LTN grounded axioms
emoji: 🧩
colorFrom: indigo
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
---

# KG-LTN demo

Logic Tensor Networks trained on axioms built automatically from Visual Genome, ConceptNet
and WordNet, each next to the same network trained on facts only.

- **Roles**: can *X* do *R* to *Y*? Relation truth and domain/range classes, for the
  domain/range model, the membership model, their facts-only twins and embedding cosine.
- **Membership**: is *X* a *C*? The same models, plus each model's top classes.
- **LLM axioms**: the classes an LLM proposed for a relation and the pipeline's verdict on each.
- **Predict the relation**: top relations for a subject–object pair (count prior, LTN, both).

## Build and run locally

```bash
python scripts/export_demo_assets.py      # writes demo/build/ (about 100 MB)
python demo/build/app.py
```

## Deploy to Hugging Face Spaces

```bash
huggingface-cli login
huggingface-cli upload <user>/<space-name> demo/build . --repo-type space
```

Create the Space first (SDK: Gradio, free CPU hardware). The checkpoints are uploaded with
Git LFS automatically.
