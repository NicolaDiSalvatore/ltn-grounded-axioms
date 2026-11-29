"""
KG-LTN demo (Gradio). Build the assets first:

    python scripts/export_demo_assets.py
    python demo/build/app.py
"""

from pathlib import Path

import gradio as gr

from demo_core import Demo

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets" if (HERE / "assets").exists() else HERE / "build" / "assets"

ABOUT = """
### What this is

A neuro-symbolic pipeline turns **Visual Genome**, **ConceptNet** and **WordNet** into
first-order-logic axioms, e.g. *ride(x, y) → person(x)* ("whatever rides is a person"),
and trains a **Logic Tensor Network** (LTN) on them: every class and relation is a small
network over frozen concept vectors that outputs a truth value in [0, 1].

Each model here has a **facts-only twin**: the same network, trained on the same facts, with the
axiom loss removed. The difference between the two is what the axioms taught.

### Findings (held-out data, ROC-AUC, mean of three seeds)

| | Domain/range model | Membership model | Embedding cosine | LLM (gpt-oss-120b) |
|---|---|---|---|---|
| Membership ("is a poodle a canine?") | 0.808 | **0.912** | 0.774 | **0.940** |
| Domain / range ("can a man ride a cat?") | **0.844 / 0.810** | 0.708 / 0.650 | 0.679 / 0.647 | 0.711 / 0.684 |

1. **The axioms teach "who does what", not "what is what"**: +0.17 / +0.17 domain/range AUC over
   facts only, in every seed and for unseen concepts; nothing for membership.
2. **Taxonomy and roles pull against each other**: 19k extra IsA axioms raise membership
   (0.81 → 0.91) but lower domain/range (0.84 → 0.71), hence two models.
3. **An LLM knows the taxonomy but not the roles** of things in images.
4. **Downstream**: the axioms improve relation prediction from the LTN (+0.046 MRR, +0.108 for
   unseen concepts), but co-occurrence counts stay stronger.
5. **The pipeline grounds LLM knowledge**: 81% of the LLM's domain/range proposals look right to
   a human, but only 32% hold in held-out images; the checks keep the ones that do (63% vs 16%).

Embedding cosine is shown as (cos + 1) / 2 and ranks, but is not a truth value.

Relation names are the pipeline's internal WordNet-based names; the original Visual Genome
phrases are shown in brackets (`neglect` = "overlooking"). Truth values ≥ 0.5 are marked ✓.
"""


def fmt(v, mark=True):
    if v is None:
        return "–"
    return f"{v:.2f}" + ((" ✓" if v >= 0.5 else " ✗") if mark else "")


def build(demo):
    rel_choices = [(r["label"], r["rel"]) for r in demo.relations]
    concepts = demo.concepts
    presets = demo.manifest["presets"]

    def role(s, rel, o):
        try:
            r = demo.role_check(s, rel, o)
        except Exception as e:
            return f"**Error:** {e}"
        lab = demo.rel_label.get(rel, rel)
        lines = [f"### {s} — {lab} — {o}", ""]
        seen = r["seen_in_training"]
        lines.append(f"Visual Genome training data: this triple appears **{seen}** time(s)." if seen
                     else "Visual Genome training data: this triple **never** appears.")
        if r["pair_relations"]:
            lines.append(f"Relations seen for this pair: {', '.join(r['pair_relations'])}.")
        lines += ["",
                  f"**Thesis axioms:** subject is one of *{', '.join(r['domain_classes']) or '— (no axiom)'}*; "
                  f"object is one of *{', '.join(r['range_classes']) or '— (no axiom)'}*.", "",
                  "| Model | R(s, o) | Subject in domain | Object in range |", "|---|---|---|---|"]
        for x in r["rows"]:
            mk = x["model"] != "cosine"  # a mapped cosine, not a truth value: no ✓/✗
            d = fmt(x["domain"], mk) + (f" ({x['domain_class']})" if x["domain_class"] else "")
            g = fmt(x["range"], mk) + (f" ({x['range_class']})" if x["range_class"] else "")
            lines.append(f"| {x['label']} | {fmt(x['relation'])} | {d} | {g} |")
        if r["llm_subject"] or r["llm_object"]:
            lines += ["", f"LLM proposals for this relation: subject *{', '.join(r['llm_subject'])}*; "
                          f"object *{', '.join(r['llm_object'])}* (see the LLM-axioms tab)."]
        lines += ["", "_Try a hard negative of the same kind (man rides **cat**): the axiom-trained "
                      "domain/range model separates it from the real role best._"]
        return "\n".join(lines)

    def member(x, c):
        try:
            r = demo.membership(x, c)
        except Exception as e:
            return f"**Error:** {e}"
        lines = [f"### Is a {x} a {c}?", "", "| Model | Truth | Top classes for this concept |", "|---|---|---|"]
        for row in r["rows"]:
            top = ", ".join(f"{cl} {v:.2f}" for v, cl in row["top"])
            lines.append(f"| {row['label']} | {fmt(row['truth'], row['model'] != 'cosine')} | {top} |")
        lines += ["", "_The membership model (many IsA axioms) is the best here; the domain/range model "
                      "trades some of this for role knowledge._"]
        return "\n".join(lines)

    def llm(rel):
        r = demo.llm_axioms(rel)
        lab = demo.rel_label.get(rel, rel)
        lines = [f"### {lab}", "",
                 f"**Thesis (rule-based) classes:** subject *{', '.join(r['domain_classes']) or '—'}*; "
                 f"object *{', '.join(r['range_classes']) or '—'}*.", "",
                 "| Side | LLM class | Concept | Symbolic | VG coverage | Lift | LTN AUC | Kept | Holds on test | Human |",
                 "|---|---|---|---|---|---|---|---|---|---|"]
        yn = lambda b: "–" if b is None else ("✓" if b else "✗")
        for x in r["rows"]:
            lines.append(f"| {x['side']} | {x['name']} | {x['term'] or '—'} | {x['symbolic']} | "
                         f"{fmt(x['coverage'], False)} | {fmt(x['lift'], False)} | {fmt(x['ltn_auc'], False)} | "
                         f"**{yn(x['keep_all'])}** | {yn(x['holds'])} | {yn(x['label'])} |")
        lines += ["", "*Kept* = passes all checks on training data: a noun not contradicting the thesis "
                      "axioms (symbolic), covers ≥ 10% of the relation's arguments with lift ≥ 1.5 (VG "
                      "evidence), and the LTN scores it AUC ≥ 0.6. *Holds on test* uses held-out triples; "
                      "*Human* is a hand label on a random sample (– = not labelled).",
                  "", "Over all 1,214 proposals: kept 63% hold on test vs 16% of rejected; humans find "
                      "81% plausible, kept or not. The checks select what is *typical in images*."]
        return "\n".join(lines)

    def predict(s, o):
        try:
            r = demo.predict(s, o)
        except Exception as e:
            return f"**Error:** {e}"
        lab = lambda rel: demo.rel_label.get(rel, rel)
        lines = [f"### {s} — ? — {o}", ""]
        if r["observed"]:
            lines.append(f"Seen in training with: {', '.join(lab(x) for x in r['observed'])}.")
        lines += ["", "| # | Count prior | LTN relation network | Prior + LTN |", "|---|---|---|---|"]
        for i, (a, b, c) in enumerate(zip(r["prior"], r["ltn"], r["combined"]), 1):
            lines.append(f"| {i} | {lab(a[0])} | {lab(b[0])} ({b[1]:.3f}) | {lab(c[0])} |")
        lines += ["", f"_Prior: log p(r|s) + log p(r|o) − log P(r) from training counts; combined: prior + "
                      f"{r['beta']} · log R(s, o). On held-out pairs the prior is stronger (MRR 0.636 vs 0.422); "
                      f"adding the LTN helps most for unseen concepts._"]
        return "\n".join(lines)

    def detect(image):
        found = demo.detect(image)
        if not found:
            return "No image, or the vision model is unavailable.", gr.update(), gr.update()
        text = "Detected: " + ", ".join(f"{c} ({v:.2f})" for c, v in found)
        return text, gr.update(value=found[0][0]), gr.update(value=found[1][0] if len(found) > 1 else None)

    def image_block(sub, obj):
        if not demo.has_vision():
            return
        with gr.Accordion("…or pick the concepts from an image (SigLIP 2)", open=False):
            img = gr.Image(type="pil", label="Image")
            btn = gr.Button("Detect concepts")
            out = gr.Markdown()
            btn.click(detect, img, [out, sub, obj])

    with gr.Blocks(title="KG-LTN demo") as app:
        gr.Markdown("# Grounded axioms in a Logic Tensor Network\n"
                    "Which kinds of things play which role in images, learned from automatically built "
                    "axioms, compared with the same network trained on facts only.")
        with gr.Tab("1 · Roles"):
            with gr.Row():
                s = gr.Dropdown(concepts, value="man", label="Subject", filterable=True)
                rel = gr.Dropdown(rel_choices, value="ride", label="Relation", filterable=True)
                o = gr.Dropdown(concepts, value="horse", label="Object", filterable=True)
            image_block(s, o)
            go = gr.Button("Check", variant="primary")
            out = gr.Markdown()
            go.click(role, [s, rel, o], out)
            if presets["roles"]:
                gr.Examples(presets["roles"], [s, rel, o], out, role, run_on_click=True)
        with gr.Tab("2 · Membership"):
            with gr.Row():
                x = gr.Dropdown(concepts, value="poodle", label="Concept", filterable=True)
                c = gr.Dropdown(demo.classes, value="canine" if "canine" in demo.classes else None,
                                label="Class", filterable=True)
            go2 = gr.Button("Check", variant="primary")
            out2 = gr.Markdown()
            go2.click(member, [x, c], out2)
            if presets["membership"]:
                gr.Examples(presets["membership"], [x, c], out2, member, run_on_click=True)
        with gr.Tab("3 · LLM axioms"):
            llm_rels = [(demo.rel_label.get(r, r), r) for r in demo.llm_relations()]
            r3 = gr.Dropdown(llm_rels, value=presets["llm"][0] if presets["llm"] else None,
                             label="Relation", filterable=True)
            out3 = gr.Markdown()
            r3.change(llm, r3, out3)
            if presets["llm"]:
                gr.Examples([[p] for p in presets["llm"]], [r3], out3, llm, run_on_click=True)
        with gr.Tab("4 · Predict the relation"):
            with gr.Row():
                s4 = gr.Dropdown(concepts, value="man", label="Subject", filterable=True)
                o4 = gr.Dropdown(concepts, value="horse", label="Object", filterable=True)
            image_block(s4, o4)
            go4 = gr.Button("Rank relations", variant="primary")
            out4 = gr.Markdown()
            go4.click(predict, [s4, o4], out4)
            if presets["predict"]:
                gr.Examples(presets["predict"], [s4, o4], out4, predict, run_on_click=True)
        with gr.Tab("About"):
            gr.Markdown(ABOUT)
    app.handlers = {"role": role, "member": member, "llm": llm, "predict": predict, "detect": detect}
    return app


def main():
    if not (ASSETS / "manifest.json").exists():
        raise SystemExit(f"No demo assets in {ASSETS}: run python scripts/export_demo_assets.py first")
    build(Demo(ASSETS)).launch()


if __name__ == "__main__":
    main()
