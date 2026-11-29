"""
Relational-grounding ablation (steps 11-12, repeated).

Trains and evaluates three LTN variants on the SAME axioms, embeddings and
Visual Genome train/val/test triples, differing only in the relational facts:

    none     no relational facts (the v2.2 model; baseline)
    pos      observed Visual Genome triples, R(s, o) = 1
    pos_neg  observed triples + corrupted negatives (hard and random)

A "_noax" suffix (pos_noax, pos_neg_noax) gives the facts-only ("MLP-only")
baseline of that variant: the same networks, grounding facts and relational
facts, with the axiom term removed from the loss (LTN_AXIOM_WEIGHT=0). If it
matches the full model, the axioms add nothing. It is not run by default:

    python scripts/run_ablation.py --variants pos_neg,pos_neg_noax

--seeds 42,43,44 repeats every variant with several TRAINING seeds (the split
seed stays fixed, so the step-10 embeddings remain valid) and reports
mean ± standard deviation across seeds next to the bootstrap intervals of
each run. --concept-split also runs the held-out-concepts experiment for
the listed variants (LTN_CONCEPT_SPLIT=on); --concepts-only runs only that
experiment. --tag NAME adds NAME to the run names (pos_neg_NAME[_concepts]),
so runs with different settings (e.g. extra axioms) do not overwrite each other.

Each run writes checkpoints/ltn_best_<run>.pt and data/evaluation/<run>/;
the comparison goes to data/evaluation/ablation_report.txt and ablation.json.

Usage (each run takes about as long as step 11):
    python scripts/run_ablation.py [--variants none,pos,pos_neg,pos_neg_noax] [--seeds 42]
                                   [--concept-split | --concepts-only] [--tag NAME] [--epochs N]
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402

VARIANTS = ("none", "pos", "pos_neg")
# Facts-only baselines: same relational facts, axioms removed from the loss.
NO_AXIOM_SUFFIX = "_noax"
NO_AXIOM_VARIANTS = tuple(v + NO_AXIOM_SUFFIX for v in ("pos", "pos_neg"))


def variant_env(variant):
    """Environment that selects a variant in train_ltn.py / evaluate.py."""
    no_axioms = variant.endswith(NO_AXIOM_SUFFIX)
    facts = variant[:-len(NO_AXIOM_SUFFIX)] if no_axioms else variant
    return {"LTN_RELATIONAL_FACTS": facts, "LTN_AXIOM_WEIGHT": "0" if no_axioms else "1"}


def _get(d, *keys):
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def summarize(run):
    path = config.EVAL_DIR / run / "metrics.json"
    if not path.exists():
        return None
    m = json.loads(path.read_text(encoding="utf-8"))
    sat = m.get("axiom_satisfaction", {})
    rel = sat.get("relational", {})
    held = sat.get("held_out") or sat
    g = _get(rel, "trained", "grounding") or {}
    dr = _get(rel, "trained", "domain_range") or {}
    return {
        "run": run,
        "selected_epoch": _get(sat, "model", "epoch"),
        "extra_train_axioms": _get(sat, "model", "n_extra_train_axioms"),
        "validation_score": _get(sat, "model", "validation_score"),
        "heldout_mean_satisfaction": held.get("mean_satisfaction"),
        "auc_quantified": _get(sat, "discrimination", "quantified_trained", "auc"),
        "auc_instance": _get(sat, "discrimination", "instance_trained", "auc"),
        "auc_instance_ci95": _get(sat, "discrimination", "instance_trained", "auc_ci95"),
        "auc_instance_cosine": _get(sat, "discrimination", "instance_cosine", "auc"),
        "auc_instance_part": _get(sat, "discrimination", "instance_part_checkpoint", "auc"),
        "instance_part_epoch": _get(sat, "discrimination", "instance_part_checkpoint", "epoch"),
        "concept_test_auc_instance": _get(sat, "concept_test", "instance_trained", "auc"),
        "rel_positive_mean": g.get("positive_mean"),
        "rel_auc_hard": _get(g, "sibling", "auc_observed_vs_corrupted"),
        "rel_auc_hard_ci95": _get(g, "sibling", "auc_ci95"),
        "rel_auc_random": _get(g, "random", "auc_observed_vs_corrupted"),
        "domain_auc_hard": _get(dr, "PositiveDomain", "sibling", "auc_observed_vs_corrupted"),
        "range_auc_hard": _get(dr, "PositiveRange", "sibling", "auc_observed_vs_corrupted"),
        "domain_auc_random": _get(dr, "PositiveDomain", "random", "auc_observed_vs_corrupted"),
        "range_auc_random": _get(dr, "PositiveRange", "random", "auc_observed_vs_corrupted"),
        "domain_auc_hard_cosine": _get(rel, "cosine", "domain_range", "PositiveDomain", "sibling",
                                       "auc_observed_vs_corrupted"),
        "range_auc_hard_cosine": _get(rel, "cosine", "domain_range", "PositiveRange", "sibling",
                                      "auc_observed_vs_corrupted"),
        "implication_observed": dr.get("implication_mean_observed"),
        "domain_quantified_sat": _get(sat, "held_out", "by_relation_type", "PositiveDomain",
                                      "mean_satisfaction"),
        "range_quantified_sat": _get(sat, "held_out", "by_relation_type", "PositiveRange",
                                     "mean_satisfaction"),
    }


COLUMNS = [("Extra train axioms (F6)", "extra_train_axioms"),
           ("Selected epoch", "selected_epoch"), ("Validation score", "validation_score"),
           ("Held-out axiom satisfaction", "heldout_mean_satisfaction"),
           ("AUC axioms, quantified", "auc_quantified"),
           ("AUC axioms, instance B(e_A)", "auc_instance"),
           ("   same, embedding cosine (no training)", "auc_instance_cosine"),
           ("   same, checkpoint best on val. instance", "auc_instance_part"),
           ("   epoch of that checkpoint", "instance_part_epoch"),
           ("AUC held-out concepts, instance", "concept_test_auc_instance"),
           ("1. Positive grounding mean R(s,o)", "rel_positive_mean"),
           ("2. AUC observed vs sibling negatives", "rel_auc_hard"),
           ("   AUC observed vs random negatives", "rel_auc_random"),
           ("3. Domain AUC vs sibling neg.", "domain_auc_hard"),
           ("   Range AUC vs sibling neg.", "range_auc_hard"),
           ("   Domain AUC vs random", "domain_auc_random"),
           ("   Range AUC vs random", "range_auc_random"),
           ("   Domain vs sibling, embedding cosine", "domain_auc_hard_cosine"),
           ("   Range vs sibling, embedding cosine", "range_auc_hard_cosine"),
           ("   R(s,o) -> consequent, observed", "implication_observed"),
           ("Domain sat. (quantified, held-out)", "domain_quantified_sat"),
           ("Range sat. (quantified, held-out)", "range_quantified_sat")]


def aggregate(rows_by_group):
    """{group: [rows]} -> {group: {key: (mean, std, n)}} over seeds."""
    out = {}
    for group, rows in rows_by_group.items():
        out[group] = {}
        for _, key in COLUMNS:
            vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
            if vals:
                out[group][key] = (float(np.mean(vals)), float(np.std(vals)), len(vals))
    return out


def report(groups, agg):
    lines = ["Relational-grounding ablation", "=" * 30,
             f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}",
             "All measurements on held-out data: test axioms, Visual Genome test",
             "triples (unseen subject-object pairs) and, for *_concepts runs,",
             "held-out concepts. Values are mean ± std over training seeds",
             "(n = number of seeds); single runs show the value only.", ""]
    names = list(groups)
    lines.append(f"{'':40s}" + "".join(f"{g:>18s}" for g in names))
    for label, key in COLUMNS:
        cells = []
        for g in names:
            v = agg[g].get(key)
            if v is None:
                cells.append(f"{'-':>18s}")
            elif v[2] > 1:
                cells.append(f"{v[0]:>9.4f} ±{v[1]:.4f}".rjust(18))
            else:
                cells.append(f"{v[0]:>18.4f}")
        lines.append(f"{label:40s}" + "".join(cells))
    lines += ["",
              "Reading: 'none' satisfies domain/range axioms by making two-place",
              "predicates false everywhere, so its quantified domain/range numbers",
              "are vacuous. Rows 1-3 show whether relational facts make the model",
              "recognise real relationships, and whether real subjects/objects fit",
              "the predicate's domain/range better than hard (same kind, never in",
              "that role) and random corrupted ones. A difference between variants",
              "is real only if it exceeds the spread across seeds and the bootstrap",
              "intervals in each run's evaluation_report.txt.",
              "",
              "'*_noax' columns are the facts-only baseline: the same model with the",
              "axioms removed from the loss. The axioms contribute only where the",
              "column without '_noax' is better by more than that spread."]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Relational-grounding ablation")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--seeds", default="42", help="training seeds, e.g. 42,43,44")
    ap.add_argument("--concept-split", action="store_true",
                    help="also run the held-out-concepts experiment for each variant")
    ap.add_argument("--concepts-only", action="store_true",
                    help="run only the held-out-concepts experiment (implies --concept-split)")
    ap.add_argument("--tag", default="",
                    help="suffix for the run names, e.g. 'isa' -> pos_neg_isa_concepts_s42")
    ap.add_argument("--epochs", type=int, default=None, help="override LTN_EPOCHS")
    args = ap.parse_args()
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    for v in variants:
        if v not in VARIANTS + NO_AXIOM_VARIANTS:
            raise SystemExit(f"unknown variant {v!r}; choose from "
                             f"{VARIANTS + NO_AXIOM_VARIANTS}")

    runs = []  # (group, run name, env)
    for v in variants:
        modes = ([True] if args.concepts_only else [False, True] if args.concept_split else [False])
        for concept in modes:
            base = f"{v}_{args.tag}" if args.tag else v
            group = f"{base}_concepts" if concept else base
            for seed in seeds:
                name = group if len(seeds) == 1 else f"{group}_s{seed}"
                env = {**variant_env(v), "LTN_RUN_NAME": name, "LTN_SEED": str(seed),
                       "LTN_CONCEPT_SPLIT": "on" if concept else "off"}
                runs.append((group, name, env))

    for group, name, extra in runs:
        env = dict(os.environ, PYTHONIOENCODING="utf-8", **extra)
        if args.epochs:
            env["LTN_EPOCHS"] = str(args.epochs)
        for script in ("train_ltn.py", "evaluate.py"):
            print(f"\n=== {name}: {script} ===", flush=True)
            r = subprocess.run([sys.executable, str(ROOT / "scripts" / script)], cwd=ROOT, env=env)
            if r.returncode:
                raise SystemExit(f"{script} failed for run {name} (exit {r.returncode})")

    groups = {}
    for group, name, _ in runs:
        row = summarize(name)
        if row:
            groups.setdefault(group, []).append(row)
    agg = aggregate(groups)
    text = report(groups, agg)
    (config.EVAL_DIR / "ablation_report.txt").write_text(text, encoding="utf-8")
    (config.EVAL_DIR / "ablation.json").write_text(
        json.dumps({"runs": groups, "aggregate": {g: {k: {"mean": v[0], "std": v[1], "n": v[2]}
                                                      for k, v in a.items()}
                                                  for g, a in agg.items()}}, indent=2),
        encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()
