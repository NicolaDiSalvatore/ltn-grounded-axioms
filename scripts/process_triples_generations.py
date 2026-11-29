"""
This script generates triples between aligned Visual Genome concepts leveraging ConceptNet.

Step-by-step overview of the script:

1. Imports utilities and libraries.
2. Load Data.
3. Prepare and Clean Aligned Concept Lists.
5. Generate Relationships Between Concepts.
6. Expand Relationships Beyond VG Pairs.
"""

import joblib
from src.triples_generation import (
    add_related_and_capable_to_concept_columns,
    add_related_and_capable_columns,
    add_related_and_capable_to_synonyms_columns,
    add_related_and_capable_to_antonyms_columns,
    format_predicate,
    find_relationships_with_synonyms,
    find_relationships_with_synonyms_complete,
)
import logging
import pandas as pd
from pathlib import Path

logger = logging.getLogger("scripts.process_triples_generations")


# ── helpers (extracted for testability) ──────────────────────────────────────


def process_concept_section(df, concept_col, name):
    """Extract, format, count, and threshold a concept column.

    Returns
    -------
    (concepts_df, count_df)
        concepts_df : DataFrame with a single 'concept' column (unique).
        count_df    : DataFrame with columns ['concept', 'count', 'isLowFrequency'].
    """
    col = df[concept_col]
    col = col.dropna()
    col = col.apply(format_predicate)
    col = col.to_frame()
    col = col.dropna()
    count_df = col.value_counts()
    count_df = count_df.to_frame(name=f"{name}_count").reset_index()
    count_df.columns = ["concept", "count"]
    low_threshold = count_df["count"].quantile(0.25)
    count_df["isLowFrequency"] = count_df["count"] <= low_threshold
    concepts = col.drop_duplicates()
    concepts.columns = ["concept"]
    return concepts, count_df


def build_concepts_count(objects_count, attributes_count, predicates_count):
    """Concatenate per-type counts, groupby sum, and compute low-frequency threshold."""
    concepts_count = pd.concat(
        [objects_count, attributes_count, predicates_count]
    )
    concepts_count = concepts_count.groupby("concept", as_index=False).sum()
    low_threshold = concepts_count["count"].quantile(0.25)
    concepts_count["isLowFrequency"] = concepts_count["count"] <= low_threshold
    return concepts_count


def build_relationships_within_vg(concepts_count, predicates_concepts):
    """Find ConceptNet relationships within VG concepts and enrich with metadata."""
    relationships = find_relationships_with_synonyms(concepts_count)
    relationships = relationships[
        relationships["start"] != relationships["end"]
    ]
    relationships["startIsPredicate"] = relationships["start"].isin(
        predicates_concepts["concept"]
    )
    relationships["endIsPredicate"] = relationships["end"].isin(
        predicates_concepts["concept"]
    )
    relationships = pd.merge(
        relationships,
        concepts_count,
        left_on="start",
        right_on="concept",
        how="left",
    )
    relationships = pd.merge(
        relationships,
        concepts_count,
        left_on="end",
        right_on="concept",
        how="left",
        suffixes=("", "_end_concept"),
    )
    relationships.rename(
        columns={
            "count": "count_start_concept",
            "isLowFrequency": "isLowFrequency_start_concept",
        },
        inplace=True,
    )
    relationships.drop(
        columns=["concept", "concept_end_concept"], inplace=True
    )
    return relationships


# ── main pipeline ────────────────────────────────────────────────────────────


def main():

    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"

    aligned_unique_objects = joblib.load(
        data_dir / "aligned_unique_objects3.joblib"
    )
    aligned_unique_predicates = joblib.load(
        data_dir / "aligned_unique_predicates3.joblib"
    )
    general_objects_and_attributes = joblib.load(
        data_dir / "50_general_objects_and_attributes.joblib"
    )
    general_predicates = joblib.load(
        data_dir / "30_general_predicates.joblib"
    )
    semantic_relations_general_predicates = joblib.load(
        data_dir / "semantic_relations_general_predicates.joblib"
    )

    aligned_objects = joblib.load(data_dir / "aligned_objects.joblib")
    objects_concepts, objects_count = process_concept_section(
        aligned_objects, "most_similar_concept", "objects_count"
    )

    aligned_relationships = joblib.load(
        data_dir / "aligned_relationships2.joblib"
    )
    predicates_concepts, predicates_count = process_concept_section(
        aligned_relationships, "concept", "predicates_count"
    )

    aligned_attributes = joblib.load(data_dir / "aligned_attributes.joblib")
    attributes_concepts, attributes_count = process_concept_section(
        aligned_attributes, "most_similar_concept", "attributes_count"
    )

    concepts_count = build_concepts_count(
        objects_count, attributes_count, predicates_count
    )

    relationships_within_visual_genome = build_relationships_within_vg(
        concepts_count, predicates_concepts
    )
    joblib.dump(
        relationships_within_visual_genome,
        data_dir / "relationships_within_visual_genome.joblib",
    )

    (
        relationships_starting_from_visual_genome_objects,
        relationships_ending_in_visual_genome_objects,
    ) = find_relationships_with_synonyms_complete(objects_concepts)
    joblib.dump(
        relationships_starting_from_visual_genome_objects,
        data_dir / "relationships_starting_from_visual_genome_objects.joblib",
    )
    joblib.dump(
        relationships_ending_in_visual_genome_objects,
        data_dir / "relationships_ending_in_visual_genome_objects.joblib",
    )

    semantic_and_functional_relations_general_predicates = (
        add_related_and_capable_columns(
            semantic_relations_general_predicates
        )
    )
    semantic_and_functional_relations_general_predicates = (
        add_related_and_capable_to_synonyms_columns(
            semantic_and_functional_relations_general_predicates
        )
    )
    semantic_and_functional_relations_general_predicates = (
        add_related_and_capable_to_concept_columns(
            semantic_and_functional_relations_general_predicates
        )
    )
    semantic_and_functional_relations_general_predicates = (
        add_related_and_capable_to_antonyms_columns(
            semantic_and_functional_relations_general_predicates
        )
    )

    joblib.dump(
        semantic_and_functional_relations_general_predicates,
        data_dir / "semantic_and_functional_relations_general_predicates3.joblib",
    )


if __name__ == "__main__":
    main()
