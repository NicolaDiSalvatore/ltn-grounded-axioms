---
title: KG-LTN grounded axioms
emoji: 🧩
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: 6.12.0
python_version: "3.11"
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
hf auth login                                                   # a token with write access
hf repos create <user>/<space-name> --repo-type space --space-sdk gradio
hf upload <user>/<space-name> demo/build . --repo-type space --exclude "**/__pycache__/**"
```

Gradio Spaces on free CPU hardware now need a Hugging Face PRO account; the free
alternative is the browser-only version in `demo/static/` (see its README), which is
what the live demo runs. Large files (the checkpoints) are stored with Xet/LFS
automatically. Re-run `hf upload` after a new export to update the Space.
