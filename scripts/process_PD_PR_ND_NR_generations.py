"""Generates domain/range FOL axioms for aligned Visual Genome predicates.

Pipeline steps:
  1. Load data
  2. Merge subject/object synsets with aligned concepts
  3. Positive Domain & Range (via VG relationships)
  4. Hypernym expansion (via ConceptNet hierarchies)
  5. Thresholds and admissible-hypernym filtering
  6. Positive domain via CapableOf
  7. Negative Domain & Range (via NotCapableOf)
  8. Save outputs
"""

import logging
from pathlib import Path

import joblib
import pandas as pd

from src.PD_PR_ND_NR_generations import (
    load_numberbatch,
    add_hypernyms_to_domain_and_range,
    apply_thresholds,
    filter_hypernyms_list,
)

logger = logging.getLogger(__name__)


# ── helpers ──────────────────────────────────────────────────────────────────


def build_oa_to_join(aligned_unique_objects):
    """Build a deduplicated DataFrame mapping synsets (as tuples) → concept."""
    oa = aligned_unique_objects[["synsets", "concept"]].copy()
    oa = oa.dropna(subset=["synsets"])
    oa["synsets"] = oa["synsets"].apply(tuple)
    oa = oa.drop_duplicates().reset_index(drop=True)
    return oa


def merge_subject_object_concepts(relationships, oa_to_join):
    """Left-join subject_synsets → subject_concept and object_synsets → object_concept."""
    relationships = relationships.dropna(subset=["subject_synsets", "object_synsets"])
    relationships["subject_synsets"] = relationships["subject_synsets"].apply(tuple)
    relationships["object_synsets"] = relationships["object_synsets"].apply(tuple)

    oa_for_subject = oa_to_join.rename(columns={"concept": "subject_concept"})
    relationships = relationships.merge(
        oa_for_subject,
        left_on="subject_synsets",
        right_on="synsets",
        how="left",
    )

    oa_for_object = oa_to_join.rename(columns={"concept": "object_concept"})
    relationships = relationships.merge(
        oa_for_object,
        left_on="object_synsets",
        right_on="synsets",
        how="left",
    )
    return relationships


def agg_domain_or_range(relationships, group_col, agg_col, target_col):
    """Group *relationships* by *group_col* and collect non-NaN *agg_col* values."""
    result = (
        relationships.groupby(group_col)[agg_col]
        .agg(lambda x: [c for c in x if pd.notna(c)])
        .reset_index()
        .rename(columns={agg_col: target_col})
    )
    result[target_col] = (
        result[target_col].fillna("").apply(lambda x: x if isinstance(x, list) else [])
    )
    return result


def apply_filter_chain(series, admissible_hypernyms):
    """Apply ``apply_thresholds`` then ``filter_hypernyms_list`` to each element."""
    return series.apply(apply_thresholds).apply(
        filter_hypernyms_list, args=(admissible_hypernyms,)
    )


# ── main pipeline ────────────────────────────────────────────────────────────


def main():

    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"

    logger.info("Loading input data...")
    aligned_unique_objects = joblib.load(
        data_dir / "aligned_unique_objects3.joblib"
    )
    aligned_unique_predicates = joblib.load(
        data_dir / "aligned_unique_predicates3.joblib"
    )
    aligned_vg_relationships = joblib.load(
        data_dir / "aligned_relationships2.joblib"
    )
    general_objects_and_attributes = joblib.load(
        data_dir / "50_general_objects_and_attributes.joblib"
    )
    general_predicates = joblib.load(
        data_dir / "30_general_predicates.joblib"
    )
    objects_and_attributes_hierarchies = joblib.load(
        data_dir / "objects_and_attributes_hierarchies3.joblib"
    )
    general_hypernyms_count = joblib.load(
        data_dir / "general_hypernyms_count.joblib"
    )
    semantic_relations_general_objects_and_attributes = joblib.load(
        data_dir / "semantic_relations_general_objects_and_attributes.joblib"
    )
    semantic_and_functional_relations_general_predicates = joblib.load(
        data_dir / "semantic_and_functional_relations_general_predicates3.joblib"
    )
    semantic_and_functional_relations_general_predicates_with_hierarchies = joblib.load(
        data_dir
        / "semantic_and_functional_relations_general_predicates_with_hierarchies.joblib"
    )

    from src import config
    embedding_dict = load_numberbatch(config.concept_embeddings_path())

    # ── Merge subject/object synsets with aligned concepts ──────────────────
    logger.info("Merging subject/object synsets with aligned concepts...")
    oa_to_join = build_oa_to_join(aligned_unique_objects)
    aligned_vg_relationships = merge_subject_object_concepts(
        aligned_vg_relationships, oa_to_join
    )

    # ── Positive Domain & Range ──────────────────────────────────────────────
    logger.info("Generating positive domain and range...")
    range_and_domain_classes_for_general_predicates = (
        aligned_unique_predicates.copy()
    )
    range_and_domain_classes_for_general_predicates = (
        range_and_domain_classes_for_general_predicates.merge(
            semantic_and_functional_relations_general_predicates[
                ["concept", "capable_of"]
            ],
            on="concept",
            how="left",
        )
    )

    domain_agg = agg_domain_or_range(
        aligned_vg_relationships, "concept", "subject_concept", "positive_domain"
    )
    range_and_domain_classes_for_general_predicates = (
        range_and_domain_classes_for_general_predicates.merge(
            domain_agg, on="concept", how="left"
        )
    )

    range_agg = agg_domain_or_range(
        aligned_vg_relationships, "concept", "object_concept", "positive_range"
    )
    range_and_domain_classes_for_general_predicates = (
        range_and_domain_classes_for_general_predicates.merge(
            range_agg, on="concept", how="left"
        )
    )

    # ── Hypernym expansion ───────────────────────────────────────────────────
    logger.info("Adding hypernyms to domain and range...")
    concept_to_hypernyms = dict(
        zip(
            objects_and_attributes_hierarchies["concept"],
            objects_and_attributes_hierarchies["Hypernyms"],
        )
    )

    range_and_domain_classes_for_general_predicates = (
        add_hypernyms_to_domain_and_range(
            range_and_domain_classes_for_general_predicates, concept_to_hypernyms
        )
    )

    # ── Thresholds and filtering ─────────────────────────────────────────────
    # WordNet-derived hypernyms (step 6) are admissible even when no ConceptNet
    # IsA edge ends in exactly that URI.
    from src.hierarchies_generation import wordnet_hypernym_uris

    general_hypernyms_list = list(general_hypernyms_count["Hypernyms"])
    general_hypernyms_list += sorted(
        wordnet_hypernym_uris(objects_and_attributes_hierarchies) - set(general_hypernyms_list))
    general_hypernyms_list = set(general_hypernyms_list)  # membership tests only

    for suffix in ["positive_domain", "positive_range"]:
        range_and_domain_classes_for_general_predicates[
            f"{suffix}_with_filtered_hypernyms"
        ] = apply_filter_chain(
            range_and_domain_classes_for_general_predicates[
                f"{suffix}_with_hypernyms"
            ],
            general_hypernyms_list,
        )

    # F2 (STRICT_AXIOMS=on): domain/range = the most specific classes that
    # cover the predicate's observed Visual Genome subjects/objects, skipping
    # classes true of most entities (src/axiom_quality.py). Replaces the
    # percentile-filtered hypernym lists above.
    from src.axiom_quality import STRICT_AXIOMS, domain_range_classes

    if STRICT_AXIOMS:
        dr_classes, _ = domain_range_classes(aligned_vg_relationships, concept_to_hypernyms)
        for i, suffix in enumerate(["positive_domain", "positive_range"]):
            range_and_domain_classes_for_general_predicates[
                f"{suffix}_with_filtered_hypernyms"
            ] = range_and_domain_classes_for_general_predicates["concept"].map(
                lambda c, i=i: list(dr_classes.get(c, ([], []))[i]))
        n_dom = sum(1 for d, _ in dr_classes.values() if d)
        n_rng = sum(1 for _, r in dr_classes.values() if r)
        logger.info(f"Strict domain/range: {n_dom} predicates with a domain, "
                    f"{n_rng} with a range, of {len(dr_classes)}")

    # ── Positive domain via CapableOf ────────────────────────────────────────
    logger.info("Generating positive domain using CapableOf...")
    capable_of_to_subjects = (
        aligned_vg_relationships.groupby("concept")["subject_concept"]
        .agg(list)
        .to_dict()
    )
    range_and_domain_classes_for_general_predicates[
        "positive_domain_using_capable_of"
    ] = (
        range_and_domain_classes_for_general_predicates["capable_of"]
        .map(capable_of_to_subjects)
        .apply(lambda x: x if isinstance(x, list) else [])
    )

    # ── Negative Domain & Range via NotCapableOf ─────────────────────────────
    logger.info("Generating negative domain and range...")
    range_and_domain_classes_for_general_predicates = (
        range_and_domain_classes_for_general_predicates.merge(
            semantic_and_functional_relations_general_predicates_with_hierarchies[
                ["concept", "not_capable_of", "not_capable_of_hypernyms"]
            ],
            on="concept",
            how="left",
        )
    )

    for col, src in [
        ("negative_domain", "not_capable_of"),
        ("negative_range", "not_capable_of"),
        ("negative_domain_with_hypernyms", "not_capable_of_hypernyms"),
        ("negative_range_with_hypernyms", "not_capable_of_hypernyms"),
    ]:
        range_and_domain_classes_for_general_predicates[col] = (
            range_and_domain_classes_for_general_predicates[src].apply(
                lambda x: x if isinstance(x, list) else []
            )
        )

    for col in ["negative_domain_with_hypernyms", "negative_range_with_hypernyms"]:
        range_and_domain_classes_for_general_predicates[col] = (
            range_and_domain_classes_for_general_predicates[col].apply(
                apply_thresholds
            )
        )

    for suffix in ["negative_domain", "negative_range"]:
        range_and_domain_classes_for_general_predicates[
            f"{suffix}_with_filtered_hypernyms"
        ] = apply_filter_chain(
            range_and_domain_classes_for_general_predicates[
                f"{suffix}_with_hypernyms"
            ],
            general_hypernyms_list,
        )

    # ── Save positive domain/range output ────────────────────────────────────
    positive_domain_and_range_for_predicates = range_and_domain_classes_for_general_predicates[
        [
            "concept",
            "positive_domain_with_filtered_hypernyms",
            "positive_range_with_filtered_hypernyms",
        ]
    ]
    joblib.dump(
        positive_domain_and_range_for_predicates,
        data_dir / "positive_domain_and_range_for_predicates.joblib",
    )

    # ── Filter hypernym columns in semantic relations ────────────────────────
    logger.info("Filtering hypernym columns in semantic relations...")
    for src_col, dst_col, admissible in [
        (
            "related_to_hypernyms",
            "filtered_related_to_hypernyms",
            general_hypernyms_list,
        ),
        (
            "capable_of_hypernyms",
            "filtered_capable_of_hypernyms",
            general_hypernyms_list,
        ),
        (
            "not_capable_of_hypernyms",
            "filtered_not_capable_of_hypernyms",
            general_hypernyms_list,
        ),
    ]:
        semantic_and_functional_relations_general_predicates_with_hierarchies[
            dst_col
        ] = semantic_and_functional_relations_general_predicates_with_hierarchies[
            src_col
        ].apply(
            filter_hypernyms_list, args=(admissible,)
        )

    joblib.dump(
        semantic_and_functional_relations_general_predicates_with_hierarchies,
        data_dir
        / "semantic_and_functional_relations_general_predicates_with_hierarchies.joblib",
    )

    # ── Save full range and domain DataFrame ─────────────────────────────────
    joblib.dump(
        range_and_domain_classes_for_general_predicates,
        data_dir / "range_and_domain_classes_for_general_predicates2.joblib",
    )

    logger.info("Done.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    main()
