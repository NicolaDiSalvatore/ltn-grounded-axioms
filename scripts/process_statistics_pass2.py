"""Pass 2: Compute alignment metrics, axiom statistics, and visualizations (Step 9).

Loads the frequency-ranked concept lists (from step 3 / pass 1) and all axiom
files (from steps 4-8) to produce:
  - fol_axioms_in_images2.joblib (needs image_id from step 1)
  - hypernyms_count.joblib
  - Various plots and console statistics
  - One text file per axiom category (e.g. positive_domain_axioms.txt)
"""

import gc
import logging
from datetime import datetime
import os
import joblib
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter
import time
import seaborn as sns
import pandas as pd
import numpy as np
import re
from itertools import chain
from concurrent.futures import ThreadPoolExecutor, as_completed

from src.statistics_generation import (
    count_strings_in_df_column,
    count_strings_with_frequency,
    get_total_counts,
    categorize_relationships,
    standardize_most_similar_concept,
    fetch_relationship_counts_optimized,
    calculate_alignment_metrics,
    calculate_mean_std_alignment_metrics,
    count_equivalence_axioms_for_df,
    count_negative_axioms_for_df,
    count_predicate_in_lhs,
    precompute_lhs_counts,
    precompute_negative_counts,
    precompute_equivalence_counts,
    process_row,
    clean_nan_from_lists,
    format_list_for_latex,
    wrap_labels,
    columns as AXIOM_COLUMNS,
)

logger = logging.getLogger("scripts.process_statistics_pass2")


def _merge_axiom_category(df, extended_df, predicates_df, cfg):
    """Merge one axiom category into *df* using dict lookups and return processed list + count columns.

    Uses dictionary lookups instead of DataFrame merges to avoid creating
    multiple ~2 GB temporary DataFrames during processing.

    *cfg* keys:
        ext_col     — column name in *extended_df* containing the axiom list
        pred_col    — column name in *predicates_df* containing the predicate axiom
        result_col  — name for the result column in *df*
        subj_rename — unused (kept for API compatibility)
        obj_rename  — unused (kept for API compatibility)
        pred_rename — unused (kept for API compatibility)
        has_pred    — whether this category has a predicate component (default True)
    """
    logger.info("    _merge_axiom_category: %s (%d rows)", cfg["result_col"], len(df))
    ext_lookup = dict(zip(extended_df["concept"], extended_df[cfg["ext_col"]]))

    subj_vals = [ext_lookup.get(c) for c in df["subject_concept"]]
    obj_vals = [ext_lookup.get(c) for c in df["object_concept"]]

    if cfg.get("has_pred", True):
        pred_lookup = dict(zip(predicates_df["concept"], predicates_df[cfg["pred_col"]]))
        pred_vals = [pred_lookup.get(c) for c in df["predicate_concept"]]
        results = [process_row(s, o, p) for s, o, p in zip(subj_vals, obj_vals, pred_vals)]
    else:
        results = [process_row(s, o) for s, o in zip(subj_vals, obj_vals)]

    df[cfg["result_col"]] = results
    df[f"{cfg['result_col']}_count"] = [len(r) if r else 0 for r in results]
    logger.info("    _merge_axiom_category: %s done", cfg["result_col"])
    return df


def _fetch_rels(name, db_path, df):
    """Helper for parallel dispatch: standardize and fetch ConceptNet counts."""
    data = standardize_most_similar_concept(df)
    result = fetch_relationship_counts_optimized(db_path, data)
    return name, result


def main():
    logger.info("Section 1/17: Loading input files...")

    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    outputs_dir = project_root / "outputs" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    outputs_dir.mkdir(parents=True, exist_ok=True)

    aligned_unique_objects_and_attributes = joblib.load( data_dir /
        "aligned_unique_objects_and_attributes3.joblib"
    )
    aligned_unique_attributes = joblib.load(data_dir / "aligned_unique_attributes3.joblib")
    aligned_unique_objects = joblib.load(data_dir / "aligned_unique_objects3.joblib")
    aligned_unique_predicates = joblib.load(data_dir / "aligned_unique_predicates3.joblib")
    predicates_hierarchies = joblib.load(data_dir / "predicates_hierarchies.joblib")
    aligned_predicates = joblib.load(data_dir / "aligned_relationships2.joblib")

    # Axiom files (limited versions for counting in triples)
    positive_domain_fol_axioms = joblib.load(data_dir / "positive_domain_fol_axioms_limited.joblib")
    positive_range_fol_axioms = joblib.load(data_dir / "positive_range_fol_axioms_limited.joblib")
    positive_domain_using_capable_of_fol_axioms = joblib.load(data_dir /
        "positive_domain_using_capable_of_fol_axioms_limited.joblib"
    )
    negative_domain_using_not_capable_of_fol_axioms = joblib.load(data_dir /
        "negative_domain_using_not_capable_of_fol_axioms_limited.joblib"
    )
    hypernyms_fol_axioms = joblib.load(data_dir / "hypernyms_fol_axioms.joblib")
    hypernyms_fol_axioms2 = joblib.load(data_dir / "hypernyms_fol_axioms2.joblib")
    negative_axioms_with_predicates = joblib.load(data_dir / "negative_axioms_with_predicates.joblib")
    negative_axioms_with_predicates_antonyms = joblib.load(data_dir /
        "negative_axioms_with_predicates_antonyms.joblib"
    )
    negative_axioms_with_general_objects_and_attributes = joblib.load(data_dir /
        "negative_axioms_with_general_objects_and_attributes.joblib"
    )
    equivalence_fol_axioms_for_objects_and_attributes = joblib.load(data_dir /
        "equivalence_fol_axioms_for_objects_and_attributes.joblib"
    )
    equivalence_fol_axioms_for_predicates = joblib.load(data_dir /
        "equivalence_fol_axioms_for_predicates.joblib"
    )
    objects_and_attributes_hypernyms_fol_axioms_extended = joblib.load(data_dir /
        "hypernyms_fol_axioms_extended2.joblib"
    )
    predicates_fol_axioms = joblib.load(data_dir / "predicates_fol_axioms2.joblib")
    logger.info("Section 1/17: Input files loaded.")

    # ========================================================================
    # 2. Calculate alignment metrics for all entity types
    # ========================================================================
    logger.info("Section 2/17: Calculating alignment metrics...")
    # ========================================================================
    aligned_unique_predicates = calculate_alignment_metrics(aligned_unique_predicates)
    column_to_move = "top_5_concepts"
    aligned_unique_predicates.insert(3, column_to_move, aligned_unique_predicates.pop(column_to_move))

    aligned_unique_objects = calculate_alignment_metrics(aligned_unique_objects)
    aligned_unique_objects.insert(3, column_to_move, aligned_unique_objects.pop(column_to_move))

    aligned_unique_attributes = calculate_alignment_metrics(aligned_unique_attributes)
    aligned_unique_attributes.insert(3, column_to_move, aligned_unique_attributes.pop(column_to_move))

    aligned_unique_objects_and_attributes = calculate_alignment_metrics(
        aligned_unique_objects_and_attributes
    )
    aligned_unique_objects_and_attributes.insert(
        3, column_to_move, aligned_unique_objects_and_attributes.pop(column_to_move)
    )

    objects_alignment_performance = calculate_mean_std_alignment_metrics(aligned_unique_objects)
    attributes_alignment_performance = calculate_mean_std_alignment_metrics(aligned_unique_attributes)
    predicates_alignment_performance = calculate_mean_std_alignment_metrics(aligned_unique_predicates)
    objects_and_attributes_alignment_performance = calculate_mean_std_alignment_metrics(
        aligned_unique_objects_and_attributes
    )
    logger.info("Section 2/17: Alignment metrics done.")

    # ========================================================================
    # 3. Build aligned_predicates (merge relationships with objects_and_attributes)
    #    -> aligned_predicates2
    # ========================================================================
    logger.info("Section 3/17: Building aligned_predicates...")
    aligned_objects_and_attributes = joblib.load(data_dir / "aligned_objects_and_attributes.joblib")
    # vg_synsets: Visual Genome's original predicate synsets, kept by the
    # step-1 remap (F8); lists must become tuples for drop_duplicates.
    for col in [c for c in ["object_synsets", "subject_synsets", "synsets", "vg_synsets"]
                if c in aligned_predicates.columns]:
        aligned_predicates[col] = aligned_predicates[col].apply(
            lambda x: tuple(x) if isinstance(x, (list, tuple, str)) else (x,)
        )
    aligned_objects_and_attributes["synsets"] = aligned_objects_and_attributes["synsets"].apply(
        lambda x: tuple(x) if isinstance(x, (list, tuple, str)) else (x,)
    )

    aligned_predicates = aligned_predicates.drop(
        columns=["object_name", "subject_name", "top_5_concepts", "top_5_similarities"]
    )
    aligned_predicates = aligned_predicates.drop_duplicates()
    aligned_predicates = aligned_predicates.merge(
        aligned_objects_and_attributes,
        left_on=[
            "subject_id",
            "subject_x",
            "subject_h",
            "subject_w",
            "subject_y",
            "subject_synsets",
        ],
        right_on=["object_id", "x", "h", "w", "y", "synsets"],
        how="inner",
    )
    aligned_predicates = aligned_predicates.drop(
        columns=["object_id_y", "synsets_y", "h", "w", "y", "x"]
    )
    aligned_predicates = aligned_predicates.rename(
        columns={
            "concept_y": "subject_concept",
            "similarity_y": "subject_similarity",
            "object_id_x": "object_id",
            "synsets_x": "predicate_synsets",
            "concept_x": "predicate_concept",
            "similarity_x": "predicate_similarity",
        }
    )
    aligned_predicates = aligned_predicates.merge(
        aligned_objects_and_attributes,
        left_on=["object_id", "object_x", "object_h", "object_w", "object_y", "object_synsets"],
        right_on=["object_id", "x", "h", "w", "y", "synsets"],
        how="inner",
    )
    aligned_predicates = aligned_predicates.drop(columns=["synsets", "h", "w", "y", "x"])
    aligned_predicates = aligned_predicates.rename(
        columns={
            "concept": "object_concept",
            "similarity": "object_similarity",
        }
    )

    if "image_id_x" in aligned_predicates.columns:
        aligned_predicates = aligned_predicates.drop("image_id_x", axis=1)
        aligned_predicates = aligned_predicates.rename(columns={"image_id_y": "image_id"})
    logger.info("Section 3/17: aligned_predicates built (%d rows).", len(aligned_predicates))

    # ========================================================================
    # 4. Count axioms per predicate -> aligned_predicates3
    # ========================================================================
    logger.info("Section 4/17: Counting axioms per predicate...")
    positive_domain_fol_axioms_df = pd.DataFrame(positive_domain_fol_axioms).dropna().drop_duplicates()
    positive_range_fol_axioms_df = pd.DataFrame(positive_range_fol_axioms).dropna().drop_duplicates()
    positive_domain_using_capable_of_fol_axioms_df = (
        pd.DataFrame(positive_domain_using_capable_of_fol_axioms).dropna().drop_duplicates()
    )
    negative_domain_using_not_capable_of_fol_axioms_df = (
        pd.DataFrame(negative_domain_using_not_capable_of_fol_axioms).dropna().drop_duplicates()
    )
    negative_axioms_with_predicates_df = (
        pd.DataFrame(negative_axioms_with_predicates).dropna().drop_duplicates()
    )
    equivalence_fol_axioms_for_predicates_df = (
        pd.DataFrame(equivalence_fol_axioms_for_predicates, columns=['axiom']).dropna().drop_duplicates()
    )

    # Precompute lookup dicts once for vectorized counting
    _pd_lhs = precompute_lhs_counts(positive_domain_fol_axioms_df)
    _pr_lhs = precompute_lhs_counts(positive_range_fol_axioms_df)
    _pdc_lhs = precompute_lhs_counts(positive_domain_using_capable_of_fol_axioms_df)
    _ndnc_lhs = precompute_lhs_counts(negative_domain_using_not_capable_of_fol_axioms_df)
    _neg_counts = precompute_negative_counts(negative_axioms_with_predicates_df)
    _eq_counts = precompute_equivalence_counts(equivalence_fol_axioms_for_predicates_df)

    pred_concept = aligned_predicates["predicate_concept"]

    aligned_predicates["positive_domain_fol_axioms_count"] = (
        pred_concept.map(_pd_lhs).fillna(0).astype(int)
    )
    aligned_predicates["positive_range_fol_axioms_count"] = (
        pred_concept.map(_pr_lhs).fillna(0).astype(int)
    )
    aligned_predicates["positive_domain_using_capable_of_fol_axioms_count"] = (
        pred_concept.map(_pdc_lhs).fillna(0).astype(int)
    )
    aligned_predicates["negative_domain_using_not_capable_of_fol_axioms_count"] = (
        pred_concept.map(_ndnc_lhs).fillna(0).astype(int)
    )
    aligned_predicates["negative_axioms_with_predicates_count"] = (
        pred_concept.map(lambda x: x.split("/")[-1] if isinstance(x, str) else x)
        .map(_neg_counts)
        .fillna(0)
        .astype(int)
    )
    aligned_predicates["equivalence_fol_axioms_for_predicates_count"] = (
        pred_concept.map(lambda x: x.split("/")[-1] if isinstance(x, str) else x)
        .map(_eq_counts)
        .fillna(0)
        .astype(int)
    )
    logger.info("Section 4/17: Axiom counts done.")

    # ========================================================================
    # 5. Build aligned_predicates_extended (merge with hypernyms-extended data)
    # ========================================================================
    logger.info("Section 5/17: Building aligned_predicates_extended...")
    aligned_predicates = aligned_predicates.drop(
        columns=["Frequency", "subject_similarity", "object_similarity"], errors="ignore"
    )
    aligned_predicates = aligned_predicates.drop_duplicates()

    AXIS_CFG = [
        {
            "ext_col": "positive_domain_fol_axioms_with_hypernyms",
            "pred_col": "positive_domain_axiom",
            "result_col": "positive_domain_axioms_in_triple",
            "subj_rename": "subject_positive_domain_axioms",
            "obj_rename": "object_positive_domain_axioms",
            "pred_rename": "predicate_positive_domain_axiom",
        },
        {
            "ext_col": "positive_range_fol_axioms_with_hypernyms",
            "pred_col": "positive_range_axiom",
            "result_col": "positive_range_axioms_in_triple",
            "subj_rename": "subject_positive_range_axioms",
            "obj_rename": "object_positive_range_axioms",
            "pred_rename": "predicate_positive_range_axiom",
        },
        {
            "ext_col": "positive_domain_using_capable_of_fol_axioms_list_with_hypernyms",
            "pred_col": "positive_domain_using_capable_of_axiom",
            "result_col": "positive_domain_using_capable_of_fol_axioms",
            "subj_rename": "subject_positive_domain_using_capable_of_axioms",
            "obj_rename": "object_positive_domain_using_capable_of_axioms",
            "pred_rename": "predicate_positive_domain_using_capable_of_axiom",
        },
        {
            "ext_col": "negative_domain_using_not_capable_of_fol_axioms_list_with_hypernyms",
            "pred_col": "negative_domain_using_not_capable_of_axiom",
            "result_col": "negative_domain_using_not_capable_of_fol_axioms",
            "subj_rename": "subject_negative_domain_using_not_capable_of_axioms",
            "obj_rename": "object_negative_domain_using_not_capable_of_axioms",
            "pred_rename": "predicate_negative_domain_using_not_capable_of_axiom",
        },
        {
            "ext_col": "FOL_ontological_axioms",
            "pred_col": None,
            "result_col": "ontological_fol_axioms",
            "subj_rename": "subject_ontological_axioms",
            "obj_rename": "object_ontological_axioms",
            "pred_rename": None,
            "has_pred": False,
        },
        # {
        #     "ext_col": "negative_axioms_with_general_objects_and_attributes_list_with_hypernyms",
        #     "pred_col": "negative_axioms_with_predicate",
        #     "result_col": "negative_fol_axioms",
        #     "subj_rename": "subject_negative_axioms",
        #     "obj_rename": "object_negative_axioms",
        #     "pred_rename": "predicate_negative_axioms",
        # },
        {
            "ext_col": "equivalence_fol_axioms_for_objects_and_attributes_list_with_hypernyms",
            "pred_col": "equivalence_axioms_with_predicate",
            "result_col": "equivalence_fol_axioms",
            "subj_rename": "subject_equivalence_axioms",
            "obj_rename": "object_equivalence_axioms",
            "pred_rename": "predicate_equivalence_axioms",
        },
    ]

    for cfg in AXIS_CFG:
        logger.info("  Merging axiom category: %s", cfg["result_col"])
        aligned_predicates = _merge_axiom_category(
            aligned_predicates,
            objects_and_attributes_hypernyms_fol_axioms_extended,
            predicates_fol_axioms,
            cfg,
        )
        gc.collect()
        logger.info("  Merged %s: done", cfg["result_col"])
    logger.info("Section 5/17: aligned_predicates_extended built.")

    TOTAL_AXIOM_COLS = [
        "positive_domain_axioms_in_triple",
        "positive_range_axioms_in_triple",
        "positive_domain_using_capable_of_fol_axioms",
        "negative_domain_using_not_capable_of_fol_axioms",
        "ontological_fol_axioms",
        # "negative_fol_axioms",
        "equivalence_fol_axioms",
    ]

    aligned_predicates["total_axioms"] = [
        list(set(chain.from_iterable(row)))
        for _, row in aligned_predicates[TOTAL_AXIOM_COLS].iterrows()
    ]
    aligned_predicates["total_axioms_count"] = aligned_predicates["total_axioms"].apply(len)

    # # ========================================================================
    # # 6. Save aligned_predicates_extended and build aligned_predicates_extended2
    # # ========================================================================
    # logger.info("Section 6/17: Saving aligned_predicates_extended...")
    # joblib.dump(aligned_predicates, data_dir / "aligned_predicates_extended.joblib")
    #
    # _active_axiom_cols = [
    #     col for col in AXIOM_COLUMNS
    #     if col != "negative_fol_axioms"
    # ]
    # aligned_predicates = clean_nan_from_lists(aligned_predicates, _active_axiom_cols)
    #
    # for col in _active_axiom_cols:
    #     aligned_predicates[f"{col}_count"] = aligned_predicates[col].map(
    #         lambda x: len(x) if isinstance(x, list) else 0
    #     )
    #
    # joblib.dump(aligned_predicates, data_dir / "aligned_predicates_extended2.joblib")
    # logger.info("aligned_predicates_extended2 saved.")

    # ========================================================================
    # 7. Triples-level axiom statistics
    # ========================================================================
    logger.info("Section 7/17: Computing triples axiom statistics...")
    count_cols = [
        "positive_domain_axioms_in_triple_count",
        "positive_range_axioms_in_triple_count",
        "positive_domain_using_capable_of_fol_axioms_count",
        "negative_domain_using_not_capable_of_fol_axioms_count",
        "ontological_fol_axioms_count",
        # "negative_fol_axioms_count",
        "equivalence_fol_axioms_count",
        "total_axioms_count",
    ]

    triples_axioms_statistics = aligned_predicates[count_cols].agg(["mean", "std"])
    triples_axioms_statistics.loc["25%"] = aligned_predicates[count_cols].quantile(0.25)
    triples_axioms_statistics.loc["75%"] = aligned_predicates[count_cols].quantile(0.75)
    logger.info(f"Triples axiom statistics:\n{triples_axioms_statistics}")

    # ========================================================================
    # 8. Plot distributions (triples)
    # ========================================================================
    logger.info("Section 8/17: Plotting triples distributions...")
    plot_cols = [
        ("positive_domain_axioms_in_triple_count", "Positive Domain Axioms In Triple Count"),
        (
            "positive_domain_using_capable_of_fol_axioms_count",
            "Positive Domain Using Capable Of Axioms Count",
        ),
        ("positive_range_axioms_in_triple_count", "Positive Range Axioms In Triple Count"),
        (
            "negative_domain_using_not_capable_of_fol_axioms_count",
            "Negative Domain Using Not Capable Of Axioms Count",
        ),
        ("ontological_fol_axioms_count", "Ontological Axioms Count"),
        # ("negative_fol_axioms_count", "Negative Axioms Count"),
        ("equivalence_fol_axioms_count", "Equivalence Axioms Count"),
        ("total_axioms_count", "Total Axioms Count"),
    ]

    for i, (col, xlabel) in enumerate(plot_cols, 1):
        plt.figure(i)
        sns.histplot(aligned_predicates[col], bins=20, kde=False)
        plt.xlabel(xlabel)
        plt.ylabel("Frequency")
        max_val = aligned_predicates[col].max()
        if max_val > 0:
            plt.xlim(0, max_val)
        if col == "equivalence_fol_axioms_count":
            max_freq = aligned_predicates[col].value_counts().max()
            plt.ylim(0, max_freq * 1.2)
        safe_name = col.replace("_", " ")
        plt.savefig(outputs_dir / f"triples_{safe_name}.png", dpi=150, bbox_inches="tight")
        plt.close()
    logger.info("Section 8/17: Triples plots done.")

    # ========================================================================
    # 9. Aggregate axiom lists per category
    # ========================================================================
    logger.info("Section 9/17: Aggregating axiom lists per category...")
    # ========================================================================
    positive_domain_fol_axioms_list = list(
        set(
            v
            for v in positive_domain_fol_axioms_df["axiom"]
            if v is not None and len(v) > 0
        )
    )
    positive_range_fol_axioms_list = list(
        set(
            v
            for v in positive_range_fol_axioms_df["axiom"]
            if v is not None and len(v) > 0
        )
    )
    positive_domain_using_capable_of_fol_axioms_list = list(
        set(
            v
            for v in positive_domain_using_capable_of_fol_axioms_df["axiom"]
            if v is not None and len(v) > 0
        )
    )
    negative_domain_using_not_capable_of_fol_axioms_list = list(
        set(
            v
            for v in negative_domain_using_not_capable_of_fol_axioms_df["axiom"]
            if v is not None and len(v) > 0
        )
    )

    hypernyms_fol_axioms_list = list(
        set(
            item
            for value in hypernyms_fol_axioms["FOL_axioms_list"]
            if value is not None and len(value) > 0
            for item in value
        )
    )

    negative_axioms_with_predicates_list = list(
        set(
            v
            for v in negative_axioms_with_predicates_df["negative_fol_axioms"]
            if v is not None and len(v) > 0
        )
    )
    negative_axioms_with_predicates_antonyms_list = list(
        set(
            v
            for v in negative_axioms_with_predicates_antonyms["negative_fol_axioms"]
            if v is not None and len(v) > 0
        )
    )
    negative_axioms_with_general_objects_and_attributes_list = list(
        set(
            v
            for v in negative_axioms_with_general_objects_and_attributes["unique_axioms"]
            if v is not None and len(v) > 0
        )
    )

    negative_axioms_total_list = list(
        set(negative_axioms_with_predicates_list)
        | set(negative_axioms_with_predicates_antonyms_list)
        | set(negative_axioms_with_general_objects_and_attributes_list)
    )

    equivalence_axioms_list = list(
        set(equivalence_fol_axioms_for_objects_and_attributes)
        | set(equivalence_fol_axioms_for_predicates)
    )

    logger.info("Section 9/17: Axiom list aggregation done.")

    # ========================================================================
    # 10. Save axiom lists as text files
    # ========================================================================
    logger.info("Section 10/17: Saving axiom text files...")
    axiom_lists = {
        "positive_domain_axioms.txt": positive_domain_fol_axioms_list,
        "positive_domain_using_capable_of_axioms.txt": positive_domain_using_capable_of_fol_axioms_list,
        "positive_range_axioms.txt": positive_range_fol_axioms_list,
        "negative_domain_using_not_capable_of_axioms.txt": negative_domain_using_not_capable_of_fol_axioms_list,
        "ontological_axioms.txt": hypernyms_fol_axioms_list,
        "negative_axioms.txt": negative_axioms_total_list,
        "equivalence_axioms.txt": equivalence_axioms_list,
    }
    for filename, axiom_list in axiom_lists.items():
        (outputs_dir / filename).write_text("\n".join(axiom_list), encoding="utf-8")
        logger.info("Saved %d axioms to %s", len(axiom_list), outputs_dir)

    logger.info("Section 10/17: Axiom text files saved.")

    # ========================================================================
    # 11. Bar chart of axiom categories (log count)
    # ========================================================================
    logger.info("Section 11/17: Plotting axiom bar chart...")
    positive_domain_count = len(
        positive_domain_fol_axioms_df[positive_domain_fol_axioms_df["has_axiom"] == True]
    )
    positive_domain_using_capable_of_count = len(
        positive_domain_using_capable_of_fol_axioms_df[
            positive_domain_using_capable_of_fol_axioms_df["has_axiom"] == True
        ]
    )
    positive_range_count = len(
        positive_range_fol_axioms_df[positive_range_fol_axioms_df["has_axiom"] == True]
    )
    negative_domain_using_not_capable_count = len(
        negative_domain_using_not_capable_of_fol_axioms_df[
            negative_domain_using_not_capable_of_fol_axioms_df["has_axiom"] == True
        ]
    )
    hypernyms_count_len = len(hypernyms_fol_axioms_list)
    negative_count = len(negative_axioms_total_list)
    equivalence_count = len(equivalence_axioms_list)

    data = pd.DataFrame(
        {
            "First-Order Logic Axioms": [
                "Positive Domain",
                "Positive Domain Using Capable Of",
                "Positive Range",
                "Negative Domain Using Not Capable Of",
                "Ontological",
                "Negative",
                "Equivalence",
            ],
            "Log(Count)": [
                np.log(positive_domain_count),
                np.log(positive_domain_using_capable_of_count),
                np.log(positive_range_count),
                np.log(negative_domain_using_not_capable_count),
                np.log(hypernyms_count_len),
                np.log(negative_count),
                np.log(equivalence_count),
            ],
        }
    )

    pal = [
        "#167288",
        "#8cdaec",
        "#b45248",
        "#d48c84",
        "#a89a49",
        "#d6cfa2",
        "#3cb464",
        "#9bddb1",
        "#643c6a",
        "#836394",
    ]

    plt.figure(figsize=(14, 9))
    pl = sns.barplot(x="First-Order Logic Axioms", y="Log(Count)", data=data, palette=pal)
    wrapped_labels = wrap_labels([label.get_text() for label in pl.get_xticklabels()], max_width=10)
    pl.set_xticklabels(wrapped_labels)
    plt.xticks(rotation=0, ha="center", fontsize=10)
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.28)
    plt.savefig(outputs_dir / "axiom_categories_bar_chart.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Section 11/17: Bar chart done.")

    # ========================================================================
    # 12. Build fol_axioms_in_images (per-image aggregates)
    # ========================================================================
    logger.info("Section 12/17: Building fol_axioms_in_images...")
    aligned_predicates = aligned_predicates.rename(
        columns={
            "positive_domain_axioms_in_triple": "positive_domain_axioms",
            "positive_range_axioms_in_triple": "positive_range_axioms",
        }
    )
    axiom_cols = [
        "positive_domain_axioms",
        "positive_range_axioms",
        "positive_domain_using_capable_of_fol_axioms",
        "negative_domain_using_not_capable_of_fol_axioms",
        "ontological_fol_axioms",
        # "negative_fol_axioms",
        "equivalence_fol_axioms",
        "total_axioms",
    ]

    # image_id comes from step 1 (src/flattening.py). Data flattened before that
    # column was added has none: skip the per-image statistics and write no file
    # (an empty placeholder would hide the problem from run_pipeline's checks).
    if "image_id" not in aligned_predicates.columns:
        logger.error(
            "Section 12/17: 'image_id' column not found; fol_axioms_in_images2 NOT written. "
            "Re-run steps 1-9 so relationships.joblib carries image_id."
        )
    else:
        # Union of each column's per-triple axiom lists, one list per image.
        # Explicit per-column agg: the former nested groupby().apply(df.apply(...))
        # let pandas expand equal-length lists into rows (and drop all-empty
        # images), leaving NaN cells that crashed the len() below.
        def _union_lists(series):
            return list({a for lst in series if isinstance(lst, (list, tuple, set)) for a in lst})

        fol_axioms_in_images = (
            aligned_predicates.groupby("image_id")[axiom_cols]
            .agg({col: _union_lists for col in axiom_cols})
            .reset_index()
        )

        for col in axiom_cols:
            fol_axioms_in_images[col] = fol_axioms_in_images[col].apply(
                lambda x: [i for i in x if i is not None] if isinstance(x, list) else x
            )

        fol_axioms_in_images = clean_nan_from_lists(fol_axioms_in_images, axiom_cols)

        for col in axiom_cols:
            fol_axioms_in_images[f"{col}_count"] = fol_axioms_in_images[col].apply(len)

        images_count_cols = [
            "positive_domain_axioms_count",
            "positive_range_axioms_count",
            "positive_domain_using_capable_of_fol_axioms_count",
            "negative_domain_using_not_capable_of_fol_axioms_count",
            "ontological_fol_axioms_count",
            # "negative_fol_axioms_count",
            "equivalence_fol_axioms_count",
            "total_axioms_count",
        ]

        images_axioms_statistics = fol_axioms_in_images[images_count_cols].agg(["mean", "std"])
        images_axioms_statistics.loc["25%"] = fol_axioms_in_images[images_count_cols].quantile(0.25)
        images_axioms_statistics.loc["75%"] = fol_axioms_in_images[images_count_cols].quantile(0.75)

        # Plot image-level distributions
        image_plot_cols = [
            ("positive_domain_axioms_count", "Positive Domain Axioms Count"),
            (
                "positive_domain_using_capable_of_fol_axioms_count",
                "Positive Domain Using Capable Of Axioms Count",
            ),
            ("positive_range_axioms_count", "Positive Range Axioms Count"),
            (
                "negative_domain_using_not_capable_of_fol_axioms_count",
                "Negative Domain Using Not Capable Of Axioms Count",
            ),
            ("ontological_fol_axioms_count", "Ontological Axioms Count"),
            # ("negative_fol_axioms_count", "Negative Axioms Count"),
            ("equivalence_fol_axioms_count", "Equivalence Axioms Count"),
            ("total_axioms_count", "Total Axioms Count"),
        ]

        for i, (col, xlabel) in enumerate(image_plot_cols, 1):
            plt.figure(i)
            sns.histplot(fol_axioms_in_images[col], bins=20, kde=False)
            plt.xlabel(xlabel)
            plt.ylabel("Frequency")
            max_val = fol_axioms_in_images[col].max()
            if max_val > 0:
                plt.xlim(0, max_val)
            safe_name = col.replace("_", " ")
            plt.savefig(outputs_dir / f"image_{safe_name}.png", dpi=150, bbox_inches="tight")
            plt.close()

        joblib.dump(fol_axioms_in_images, data_dir / "fol_axioms_in_images2.joblib")
        logger.info("fol_axioms_in_images2 saved.")

        logger.info("Section 12/17: fol_axioms_in_images done.")

    # # ========================================================================
    # # 13. ConceptNet relationship counts for objects, attributes, predicates
    # # ========================================================================
    # logger.info("Section 13/17: Fetching ConceptNet relationship counts...")
    # db_path = data_dir / "assertions.db"
    #
    # aligned_objects = joblib.load(data_dir / "aligned_objects.joblib")
    # aligned_attributes = joblib.load(data_dir / "aligned_attributes.joblib")
    # aligned_predicates_rel = joblib.load(data_dir / "aligned_relationships.joblib")
    # aligned_predicates_rel["most_similar_concept"] = aligned_predicates_rel["top_5_concepts"].apply(
    #     lambda x: x[0] if isinstance(x, list) and len(x) > 0 else None
    # )
    #
    # with ThreadPoolExecutor(max_workers=3) as executor:
    #     futures = {
    #         executor.submit(_fetch_rels, "objects", db_path, aligned_objects): "objects",
    #         executor.submit(_fetch_rels, "attributes", db_path, aligned_attributes): "attributes",
    #         executor.submit(_fetch_rels, "predicates", db_path, aligned_predicates_rel): "predicates",
    #     }
    #     results = {}
    #     for future in as_completed(futures):
    #         name, result = future.result()
    #         results[name] = result
    #
    # joblib.dump(results["objects"], data_dir / "objects_Conceptnet_relationships_count.joblib")
    # joblib.dump(results["attributes"], data_dir / "attributes_Conceptnet_relationships_count.joblib")
    # joblib.dump(results["predicates"], data_dir / "predicates_Conceptnet_relationships_count.joblib")
    # logger.info("Section 13/17: ConceptNet counts saved.")

    # ========================================================================
    # 14. Hierarchy concept frequency
    # ========================================================================
    logger.info("Section 14/17: Computing hierarchy concept frequency...")
    objects_and_attributes_hierarchies = joblib.load(data_dir / "objects_and_attributes_hierarchies3.joblib")
    all_concepts = [
        concept
        for sublist in objects_and_attributes_hierarchies["Hypernyms"]
        for concept in sublist
    ]
    concept_counts = Counter(all_concepts)
    concept_freq_df = pd.DataFrame(concept_counts.items(), columns=["Concept", "Frequency"])
    objects_and_attributes_hierarchies_freq_df = concept_freq_df.sort_values(
        by="Frequency", ascending=False
    ).reset_index(drop=True)
    logger.info("Section 14/17: Hierarchy frequency done.")

    # ========================================================================
    # 15. Hierarchy string counts
    # ========================================================================
    logger.info("Section 15/17: Computing hierarchy string counts...")
    hypernyms_count_df = count_strings_in_df_column(objects_and_attributes_hierarchies, "Hypernyms")
    objects_count = count_strings_in_df_column(
        joblib.load(data_dir / "aligned_objects2.joblib"), "concept"
    )
    attributes_count = count_strings_in_df_column(
        joblib.load(data_dir / "aligned_attributes2.joblib"), "concept"
    )
    objects_and_attributes_count = pd.concat([objects_count, attributes_count])
    objects_and_attributes_count = (
        objects_and_attributes_count.groupby("concept", as_index=False).sum()
    )
    objects_and_attributes_count = objects_and_attributes_count.sort_values(
        by="count", ascending=False
    ).reset_index(drop=True)
    hypernyms_count_df2 = count_strings_with_frequency(
        objects_and_attributes_hierarchies, "Hypernyms"
    )
    hypernyms_count_df = hypernyms_count_df.merge(hypernyms_count_df2, on="Hypernyms", how="left")
    joblib.dump(hypernyms_count_df, data_dir / "hypernyms_count.joblib")
    logger.info("Section 15/17: Hierarchy counts saved.")

    # ========================================================================
    # 16. Hypernyms count distributions
    # ========================================================================
    logger.info("Section 16/17: Plotting hypernyms distributions...")
    hypernyms_count = joblib.load(data_dir / "hypernyms_count.joblib")

    sns.set_theme(style="darkgrid")

    plt.figure(1)
    sns.histplot(hypernyms_count["count"], bins=20, kde=True)
    plt.xlabel("Count")
    plt.ylabel("Frequency")
    plt.xlim(hypernyms_count["count"].min(), hypernyms_count["count"].max())
    plt.savefig(outputs_dir / "hypernyms_count.png", dpi=150, bbox_inches="tight")
    plt.close()

    log_counts = np.log10(hypernyms_count["count"] + 1)
    plt.figure(2)
    sns.histplot(log_counts, bins=20, kde=True)
    plt.xlabel("Log10(Count)")
    plt.ylabel("Frequency")
    plt.savefig(outputs_dir / "hypernyms_log_count.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(3)
    sns.histplot(hypernyms_count["count_in_Visual_Genome"], bins=20, kde=True)
    plt.xlabel("Count in Visual Genome")
    plt.ylabel("Frequency")
    plt.xlim(
        hypernyms_count["count_in_Visual_Genome"].min(),
        hypernyms_count["count_in_Visual_Genome"].max(),
    )
    plt.savefig(outputs_dir / "hypernyms_vg_count.png", dpi=150, bbox_inches="tight")
    plt.close()

    log_counts_vg = np.log10(hypernyms_count["count_in_Visual_Genome"] + 1)
    plt.figure(4)
    sns.histplot(log_counts_vg, bins=20, kde=True)
    plt.xlabel("Log10(Count in Visual Genome)")
    plt.ylabel("Frequency")
    plt.savefig(outputs_dir / "hypernyms_log_vg_count.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Section 16/17: Hypernyms plots done.")

    # ========================================================================
    # 17. Similarity distribution plots
    # ========================================================================
    logger.info("Section 17/17: Plotting similarity distributions...")
    plt.figure(1)
    sns.histplot(aligned_unique_objects["similarity"], bins=20, kde=True)
    plt.xlabel("Similarity")
    plt.ylabel("Frequency")
    plt.title("Distribution of the best similarity for unique objects")
    plt.xlim(aligned_unique_objects["similarity"].min(), aligned_unique_objects["similarity"].max())
    plt.savefig(outputs_dir / "similarity_objects.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(2)
    sns.histplot(aligned_unique_attributes["similarity"], bins=20, kde=True)
    plt.xlabel("Similarity")
    plt.ylabel("Frequency")
    plt.title("Distribution of the best similarity for unique attributes")
    plt.xlim(
        aligned_unique_attributes["similarity"].min(), aligned_unique_attributes["similarity"].max()
    )
    plt.savefig(outputs_dir / "similarity_attributes.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(3)
    sns.histplot(aligned_unique_objects_and_attributes["similarity"], bins=20, kde=True)
    plt.xlabel("Similarity")
    plt.ylabel("Frequency")
    plt.title("Distribution of the best similarity for unique objects and attributes")
    plt.xlim(
        aligned_unique_objects_and_attributes["similarity"].min(),
        aligned_unique_objects_and_attributes["similarity"].max(),
    )
    plt.savefig(outputs_dir / "similarity_objects_and_attributes.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(4)
    sns.histplot(aligned_unique_predicates["similarity"], bins=20, kde=True)
    plt.xlabel("Similarity")
    plt.ylabel("Frequency")
    plt.title("Distribution of the best similarity for unique predicates")
    plt.xlim(
        aligned_unique_predicates["similarity"].min(),
        aligned_unique_predicates["similarity"].max(),
    )
    plt.savefig(outputs_dir / "similarity_predicates.png", dpi=150, bbox_inches="tight")
    plt.close()

    # --- Excluding similarity == 1 ---
    aligned_unique_objects = aligned_unique_objects[aligned_unique_objects["similarity"] < 1]
    aligned_unique_attributes = aligned_unique_attributes[
        aligned_unique_attributes["similarity"] < 1
    ]
    aligned_unique_objects_and_attributes = aligned_unique_objects_and_attributes[
        aligned_unique_objects_and_attributes["similarity"] < 1
    ]
    aligned_unique_predicates = aligned_unique_predicates[
        aligned_unique_predicates["similarity"] < 1
    ]

    fig_titles = [
        "Distribution of the best similarity for unique objects (excluding values equals to 1)",
        "Distribution of the best similarity for unique attributes (excluding values equals to 1)",
        "Distribution of the best similarity for unique objects and attributes (excluding values equals to 1)",
        "Distribution of the best similarity for unique predicates (excluding values equals to 1)",
    ]
    figs_data = [
        aligned_unique_objects,
        aligned_unique_attributes,
        aligned_unique_objects_and_attributes,
        aligned_unique_predicates,
    ]
    names = ["objects_no1", "attributes_no1", "objects_and_attributes_no1", "predicates_no1"]
    for i, (fdata, ftitle, fname) in enumerate(zip(figs_data, fig_titles, names), 1):
        plt.figure(i)
        sns.histplot(fdata["similarity"], bins=20, kde=True)
        plt.xlabel("Similarity")
        plt.ylabel("Frequency")
        plt.title(ftitle)
        plt.xlim(fdata["similarity"].min(), fdata["similarity"].max())
        plt.savefig(outputs_dir / f"similarity_{fname}.png", dpi=150, bbox_inches="tight")
        plt.close()

    logger.info("Pass 2 complete.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    main()
