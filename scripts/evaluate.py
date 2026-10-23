"""
Phase 5: Neuro-symbolic evaluation — LTN axiom validation over the knowledge graph.

Uses:
  - src/eval/statistics_generation2.py — original thesis evaluation utilities
    (count_strings_in_df_column, calculate_alignment_metrics,
     count_predicate_in_lhs, count_negative_axioms_for_df, …)
  - LTN axiom satisfaction over a fixed-seed multi-batch entity sample,
    grouped by relation type (IsA, Disjoint, Synonym, PositiveDomain,
    PositiveRange, Unknown) with a consistency summary that flags axioms the
    LTN cannot satisfy.
  - LLM vs thesis pipeline axiom comparison (paper Table 1)

No synthetic scene-graph metrics (Recall@K) are reported — they were not
grounded in real scene-graph predictions and have been dropped.
"""

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
import joblib
import numpy as np
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table


class _NumpyEncoder(json.JSONEncoder):
    def default(self, o):
        import numpy as np

        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)




load_dotenv()
console = Console()

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config

JOBLIB_DIR = config.JOBLIB_DIR
EMB_DIR = config.EMB_DIR
AXIOM_DIR = config.AXIOM_DIR
EVAL_DIR = config.EVAL_DIR
CHECKPOINT_DIR = config.CHECKPOINT_DIR
EVAL_DIR.mkdir(parents=True, exist_ok=True)

# ── Axiom validation thresholds ─────────────────────────────────────────────
# Satisfaction is the LTN truth value of an axiom over a sample of entity
# embeddings. >= 0.8 counts as satisfied; < 0.5 flags logical knowledge the
# LTN cannot represent (weak signal / failed logical knowledge).
SATISFIED_THRESHOLD = 0.8
WEAK_THRESHOLD = 0.5
# Positive constraint types for which HIGHER satisfaction is good (the axiom
# is meant to hold everywhere). Disjoint/negative constraints are also
# validated, but low satisfaction there means the disjointness is violated.
POSITIVE_CONSTRAINT_TYPES = {
    "IsA",
    "Synonym",
    "PositiveDomain",
    "PositiveRange",
    "PartOf",
    "HasA",
    "AtLocation",
    "UsedFor",
}
SATISFACTION_SEED = 42
N_SATISFACTION_BATCHES = 3
SATISFACTION_BATCH_SIZE = 200


# ── Thesis statistics utilities ────────────────────────────────────────────


def run_thesis_statistics(axioms):
    """
    Use the original thesis statistics functions to analyse axiom distributions.
    Calls src/eval/statistics_generation2.py.
    """
    console.print("\n[bold]Thesis pipeline statistics[/bold]")

    try:
        from src.eval.statistics_generation2 import (
            count_strings_in_df_column,
            count_strings_with_frequency,
            calculate_alignment_metrics,
            count_predicate_in_lhs,
        )
        import pandas as pd

        thesis_stats_available = True
    except ImportError as e:
        console.print(f"  [yellow]statistics_generation2 not available: {e}[/yellow]")
        thesis_stats_available = False

    if not thesis_stats_available:
        return {}

    results = {}

    # Axiom source distribution (uses count_strings_in_df_column logic)

    axioms_df = pd.DataFrame(axioms)

    if "source" in axioms_df.columns:
        try:
            source_counts = count_strings_in_df_column(axioms_df, "source")
            console.print("  Axiom source distribution:")
            for _, row in source_counts.iterrows():
                console.print(f"    {row['source']:<35} {int(row['count']):>6}")
            results["source_distribution"] = source_counts.to_dict("records")
        except Exception as e:
            console.print(f"  [yellow]Source count failed: {e}[/yellow]")

    if "relation_type" in axioms_df.columns:
        try:
            rel_counts = count_strings_in_df_column(axioms_df, "relation_type")
            console.print("  Relation type distribution:")
            for _, row in rel_counts.iterrows():
                bar = "█" * min(int(row["count"]), 30)
                console.print(f"    {row['relation_type']:<25} {int(row['count']):>5}  {bar}")
            results["relation_distribution"] = rel_counts.to_dict("records")
        except Exception as e:
            console.print(f"  [yellow]Relation count failed: {e}[/yellow]")

    # Axiom LHS predicate analysis (count_predicate_in_lhs)
    if "natural_language" in axioms_df.columns or "ltn_formula" in axioms_df.columns:
        col = "ltn_formula" if "ltn_formula" in axioms_df.columns else "natural_language"
        lhs_df = axioms_df.rename(columns={col: "FOL_axioms"})
        sample_preds = (
            axioms_df["subject"].dropna().unique()[:5].tolist()
            if "subject" in axioms_df.columns
            else []
        )
        lhs_counts = {}
        for pred in sample_preds:
            try:
                c = count_predicate_in_lhs(pred, lhs_df)
                lhs_counts[pred] = c
            except Exception:
                pass
        if lhs_counts:
            console.print("  Sample LHS predicate counts:")
            for pred, c in lhs_counts.items():
                console.print(f"    {pred:<25} {c}")
            results["lhs_predicate_counts"] = lhs_counts

    return results


# ── Alignment metrics ──────────────────────────────────────────────────────


def run_alignment_metrics():
    """Use calculate_alignment_metrics from thesis statistics module."""
    console.print("\n[bold]Alignment quality metrics[/bold]")

    try:
        from src.eval.statistics_generation2 import (
            calculate_alignment_metrics,
            calculate_mean_std_alignment_metrics,
        )
        import pandas as pd
    except ImportError:
        console.print("  [yellow]Skipped (statistics_generation2 not available)[/yellow]")
        return {}

    # Load aligned predicates with top-5 similarities if available
    aligned_path = JOBLIB_DIR / "aligned_unique_predicates.joblib"
    if not aligned_path.exists():
        console.print("  [yellow]No aligned predicates found — skipping[/yellow]")
        return {}

    try:
        df = joblib.load(aligned_path)
        if "top_5_similarities" not in df.columns:
            console.print("  [yellow]No top_5_similarities column — skipping[/yellow]")
            return {}

        metrics_df = calculate_alignment_metrics(df)
        summary = calculate_mean_std_alignment_metrics(metrics_df)
        console.print(summary.to_string())

        return {"alignment_metrics_summary": summary.to_dict()}
    except Exception as e:
        console.print(f"  [yellow]Alignment metrics failed: {e}[/yellow]")
        return {}


# ── Axiom satisfaction ─────────────────────────────────────────────────────


def _batch_entity_embeddings(model, rng, batch_size=SATISFACTION_BATCH_SIZE):
    """Draw one entity-embedding batch; falls back to random vectors."""
    import torch

    n = model.entity_embeddings.num_embeddings if model.entity_embeddings else 0
    if n:
        idx = torch.randint(0, n, (min(batch_size, n),), generator=rng)
        return model.entity_embeddings(idx)
    return torch.randn(batch_size, model.embedding_dim, generator=rng)


def score_axioms(model, axioms, n_batches=N_SATISFACTION_BATCHES,
                 batch_size=SATISFACTION_BATCH_SIZE, seed=SATISFACTION_SEED):
    """
    Score every axiom with the trained LTN model.

    Each axiom is evaluated on `n_batches` random entity-embedding batches
    drawn from a fixed-seed generator; the reported score is the mean over
    batches, which reduces the batch-level noise of a single-sample estimate.
    """
    import torch

    rng = torch.Generator().manual_seed(seed)
    per_axiom = {}
    with torch.no_grad():
        for ax in axioms:
            sats = []
            for _ in range(n_batches):
                batch = _batch_entity_embeddings(model, rng, batch_size)
                sats.append(model.axiom_satisfaction(ax, batch).item())
            per_axiom[ax["axiom_id"]] = round(float(np.mean(sats)), 3)
    return per_axiom


def summarize_satisfaction(per_axiom, axioms):
    """
    Summarize per-axiom satisfaction: overall, by relation type, and a
    consistency report flagging axioms the LTN cannot satisfy.
    """
    by_axiom_id = {ax["axiom_id"]: ax for ax in axioms}
    vals = [v for v in per_axiom.values() if v is not None]

    summary = {
        "mean_satisfaction": round(float(np.mean(vals)), 4) if vals else None,
        "min_satisfaction": round(float(np.min(vals)), 4) if vals else None,
        "max_satisfaction": round(float(np.max(vals)), 4) if vals else None,
        "n_axioms": len(vals),
        "n_satisfied_80": sum(1 for v in vals if v >= SATISFIED_THRESHOLD),
        "fraction_satisfied_80": round(
            sum(1 for v in vals if v >= SATISFIED_THRESHOLD) / max(len(vals), 1), 4
        ),
        "thresholds": {
            "satisfied": SATISFIED_THRESHOLD,
            "weak": WEAK_THRESHOLD,
        },
    }

    # Group by relation type (IsA, Disjoint, Synonym, PositiveDomain,
    # PositiveRange, Unknown, …) with the fraction >= 0.8 per type.
    by_type = defaultdict(list)
    for ax in axioms:
        by_type[ax.get("relation_type", "Unknown")].append(
            per_axiom.get(ax["axiom_id"])
        )
    summary["by_relation_type"] = {}
    for rel, sats in sorted(by_type.items()):
        scored = [s for s in sats if s is not None]
        summary["by_relation_type"][rel] = {
            "count": len(scored),
            "mean_satisfaction": round(float(np.mean(scored)), 4) if scored else None,
            "n_satisfied_80": sum(1 for s in scored if s >= SATISFIED_THRESHOLD),
            "fraction_satisfied_80": round(
                sum(1 for s in scored if s >= SATISFIED_THRESHOLD) / max(len(scored), 1), 4
            ),
        }

    # Consistency summary. For IsA/Synonym/domain axioms higher satisfaction is
    # good; flag any axiom the LTN cannot satisfy (weak signal / failed logical
    # knowledge) so unsound knowledge is not silently assumed valid.
    weak = sorted(
        (
            {
                "axiom_id": aid,
                "satisfaction": s,
                "relation_type": by_axiom_id.get(aid, {}).get("relation_type", "Unknown"),
            }
            for aid, s in per_axiom.items()
            if s is not None and s < WEAK_THRESHOLD
        ),
        key=lambda d: d["satisfaction"],
    )
    failed_positive = sorted(
        (
            {"axiom_id": aid, "satisfaction": s}
            for aid, s in per_axiom.items()
            if s is not None
            and by_axiom_id.get(aid, {}).get("relation_type", "") in POSITIVE_CONSTRAINT_TYPES
            and s < WEAK_THRESHOLD
        ),
        key=lambda d: d["satisfaction"],
    )
    summary["consistency"] = {
        "note": (
            "For IsA/Synonym/domain axioms higher satisfaction is good; "
            f"satisfaction < {WEAK_THRESHOLD} flags logical knowledge the LTN cannot satisfy."
        ),
        "n_weak_axioms": len(weak),
        "weak_axioms": weak,
        "n_failed_positive_constraints": len(failed_positive),
        "failed_positive_constraints": failed_positive,
    }
    return summary


def run_axiom_satisfaction_analysis(axioms):
    """Load the trained LTN checkpoint and compute axiom satisfaction scores."""
    console.print("\n[bold]Axiom satisfaction analysis[/bold]")

    checkpoint_path = CHECKPOINT_DIR / "ltn_best.pt"
    if not checkpoint_path.exists():
        console.print("  [yellow]No checkpoint found — run Phase 4 first[/yellow]")
        return {"status": "checkpoint_missing", "n_axioms": len(axioms)}

    try:
        import torch

        from scripts.train_ltn import KGLTNModel

        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        pred_names = checkpoint.get("pred_names", ["generic_object"])
        rel_names = checkpoint.get("relation_names", [])
        embedding_dim = checkpoint.get("embedding_dim", 128)

        model = KGLTNModel(embedding_dim, pred_names, rel_names)

        # Dynamically initialize embedding layer if present in checkpoint
        if "entity_embeddings.weight" in checkpoint["model_state_dict"]:
            num_entities, _ = checkpoint["model_state_dict"]["entity_embeddings.weight"].shape
            model.entity_embeddings = torch.nn.Embedding(num_entities, embedding_dim)

        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
    except Exception as e:
        console.print(f"  [yellow]Model load failed: {e}[/yellow]")
        return {"status": "model_load_failed", "n_axioms": len(axioms)}

    per_axiom = score_axioms(model, axioms)
    sat_summary = summarize_satisfaction(per_axiom, axioms)
    sat_summary["status"] = "ok"
    sat_summary["per_axiom"] = per_axiom

    t = Table(title="Axiom satisfaction")
    t.add_column("Metric", style="bold")
    t.add_column("Value")
    t.add_row("Mean satisfaction", f"{sat_summary['mean_satisfaction']:.4f}")
    t.add_row("Min satisfaction", f"{sat_summary['min_satisfaction']:.4f}")
    t.add_row("Max satisfaction", f"{sat_summary['max_satisfaction']:.4f}")
    t.add_row("Satisfied ≥ 0.8", f"{sat_summary['n_satisfied_80']} / {sat_summary['n_axioms']}")
    console.print(t)

    rt = Table(title="Satisfaction by relation type")
    rt.add_column("Relation type", style="bold")
    rt.add_column("Count", justify="right")
    rt.add_column("Mean sat.", justify="right")
    rt.add_column("≥ 0.8", justify="right")
    for rel, d in sat_summary["by_relation_type"].items():
        rt.add_row(
            rel,
            str(d["count"]),
            f"{d['mean_satisfaction']:.4f}" if d["mean_satisfaction"] is not None else "-",
            f"{d['n_satisfied_80']}/{d['count']}",
        )
    console.print(rt)

    if sat_summary["consistency"]["n_weak_axioms"]:
        console.print(
            f"  [yellow]Weak axioms (sat < {WEAK_THRESHOLD}): "
            f"{sat_summary['consistency']['n_weak_axioms']}[/yellow]"
        )
    if sat_summary["consistency"]["n_failed_positive_constraints"]:
        console.print(
            f"  [red]Failed positive constraints (IsA/Synonym/domain): "
            f"{sat_summary['consistency']['n_failed_positive_constraints']}[/red]"
        )
    return sat_summary


# ── Source comparison (paper Table 1) ─────────────────────────────────────


def compare_axiom_sources(axioms):
    by_src = defaultdict(list)
    for ax in axioms:
        by_src[ax.get("source", "unknown")].append(ax)

    comparison = {}
    for src, axs in by_src.items():
        confs = [ax.get("confidence", 0.5) for ax in axs]
        rel_dist = defaultdict(int)
        for ax in axs:
            rel_dist[ax.get("relation_type", "unknown")] += 1
        comparison[src] = {
            "count": len(axs),
            "mean_confidence": round(float(np.mean(confs)), 3),
            "unique_subjects": len({ax.get("subject") for ax in axs}),
            "unique_objects": len({ax.get("object") for ax in axs}),
            "relation_distribution": dict(rel_dist),
        }

    t = Table(title="Axiom source comparison (paper Table 1)")
    t.add_column("Source", style="bold")
    t.add_column("Count", justify="right")
    t.add_column("Mean conf.", justify="right")
    t.add_column("Unique subjects", justify="right")
    t.add_column("Unique objects", justify="right")
    for src, d in comparison.items():
        t.add_row(
            src,
            str(d["count"]),
            f"{d['mean_confidence']:.3f}",
            str(d["unique_subjects"]),
            str(d["unique_objects"]),
        )
    console.print(t)
    return comparison


# ── Main ───────────────────────────────────────────────────────────────────


def main():
    console.print(
        Panel.fit(
            "[bold]KG-LTN 2026 — Phase 5: Evaluation & Benchmarking[/bold]", border_style="blue"
        )
    )

    # Load combined axioms
    combined_path = AXIOM_DIR / "axioms_combined.json"
    if combined_path.exists():
        with open(combined_path) as f:
            axioms = json.load(f)
    else:
        axioms = [
            {
                "axiom_id": "demo_0",
                "relation_type": "IsA",
                "subject": "dog",
                "object": "animal",
                "confidence": 0.9,
                "source": "demo",
                "natural_language": "Every dog is an animal",
            },
            {
                "axiom_id": "demo_1",
                "relation_type": "IsA",
                "subject": "car",
                "object": "vehicle",
                "confidence": 0.9,
                "source": "rule_based_fallback",
                "natural_language": "Every car is a vehicle",
            },
        ]
        console.print(
            "[yellow]No axioms_combined.json — using demo axioms (run Phases 2+4 first)[/yellow]"
        )

    console.print(f"\nEvaluating {len(axioms)} axioms ...\n")

    # Thesis statistics
    thesis_stats = run_thesis_statistics(axioms)

    # Alignment metrics
    alignment_stats = run_alignment_metrics()

    # Axiom satisfaction
    sat = run_axiom_satisfaction_analysis(axioms)

    # Source comparison
    comparison = compare_axiom_sources(axioms)

    # Save all results
    all_results = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_axioms": len(axioms),
        "evaluation": (
            "neuro-symbolic axiom validation via LTN satisfaction "
            "(no synthetic scene-graph metrics)"
        ),
        "axiom_satisfaction": {k: v for k, v in sat.items() if k != "per_axiom"},
        "axiom_source_comparison": comparison,
        "thesis_statistics": thesis_stats,
        "alignment_metrics": alignment_stats,
    }

    metrics_path = EVAL_DIR / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(all_results, f, indent=2, cls=_NumpyEncoder)

    per_axiom_path = EVAL_DIR / "per_axiom_satisfaction.json"
    with open(per_axiom_path, "w") as f:
        json.dump(sat.get("per_axiom", {}), f, indent=2, cls=_NumpyEncoder)

    report_lines = (
        [
            "KG-LTN 2026 — Evaluation Report",
            "=" * 42,
            f"Date: {all_results['timestamp']}",
            f"Axioms evaluated: {len(axioms)}",
            "",
            "Axiom Satisfaction (neuro-symbolic validation)",
            "-" * 42,
            f"  Mean: {sat.get('mean_satisfaction', 0):.4f}",
            f"  Min: {sat.get('min_satisfaction', 0):.4f}",
            f"  Max: {sat.get('max_satisfaction', 0):.4f}",
            f"  Satisfied ≥ 0.8: {sat.get('n_satisfied_80', 0)}/{sat.get('n_axioms', 0)}",
        ]
        + [
            "",
            "Satisfaction by relation type",
            "-" * 28,
        ]
        + [
            f"  {rel}: {d['n_satisfied_80']}/{d['count']} ≥ 0.8 "
            f"(mean {d['mean_satisfaction']:.4f})"
            for rel, d in sat.get("by_relation_type", {}).items()
        ]
        + [
            "",
            "Consistency",
            "-" * 16,
            f"  Weak axioms (sat < 0.5): {sat.get('consistency', {}).get('n_weak_axioms', 0)}",
            f"  Failed positive constraints: "
            f"{sat.get('consistency', {}).get('n_failed_positive_constraints', 0)}",
        ]
    )
    (EVAL_DIR / "evaluation_report.txt").write_text("\n".join(report_lines), encoding="utf-8")

    console.print()
    console.print(
        Panel(
            "[bold green]Phase 5 complete![/bold green]\n"
            f"Results saved to [dim]{EVAL_DIR}[/dim]\n"
            "Run next: [bold]python scripts/demo.py[/bold]",
            border_style="green",
        )
    )


if __name__ == "__main__":
    main()
