"""
This script generates first-order logic (FOL) axioms using
semantic embeddings (ConceptNet Numberbatch) and data generated in other scripts.
More information about the axioms is contained in the master's thesis pdf file and the presentation.

Step-by-step overview of the script:

1. Import required libraries and FOL generation functions.
2. Load various precomputed semantic structures and hierarchies (joblib files).
3. Load Numberbatch embeddings to support concept similarity computations.
4. Generate equivalence axioms.
5. Generate negative axioms.
6. Generate ontological axioms from hierarchical structures.
7. Generate domain and range axioms.
8. Extend hypernym axioms by layering in domain, range, negative, and equivalence
    information for each concept.
"""

import os
import logging
from pathlib import Path

import joblib
import pandas as pd

from src.fol_axioms import (
    check_equivalence_fol_axioms_for_predicates,
    check_negative_fol_axioms_for_predicates,
    generate_equivalence_fol_axioms_for_objects_and_attributes,
    generate_equivalence_fol_axioms_for_predicates,
    generate_hypernyms_fol_axioms,
    generate_hypernyms_fol_axioms_extended,
    generate_negative_axioms_with_objects_and_attributes,
    generate_sibling_disjoint_axioms,
    generate_negative_axioms_with_predicates,
    generate_negative_axioms_with_predicates_antonyms,
    generate_negative_domain_fol_axioms,
    generate_negative_range_fol_axioms,
    generate_positive_domain_fol_axioms,
    generate_positive_range_fol_axioms,
    load_numberbatch,
)

logger = logging.getLogger(__name__)


def main():

    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"

    logger.info("Loading input data...")
    objects_and_attributes_hierarchies = joblib.load(data_dir / 'objects_and_attributes_hierarchies3.joblib')
    range_and_domain_classes_for_general_predicates = joblib.load(
        data_dir / 'range_and_domain_classes_for_general_predicates2.joblib',
    )
    positive_domain_and_range_for_predicates = joblib.load(
        data_dir / "positive_domain_and_range_for_predicates.joblib",
    )
    general_hypernyms_count = joblib.load(data_dir / 'general_hypernyms_count.joblib')
    general_hypernyms_hierarchies = joblib.load(data_dir / "general_hypernyms_hierarchies.joblib")
    semantic_and_functional_relations_general_predicates = joblib.load(
        data_dir / "semantic_and_functional_relations_general_predicates3.joblib",
    )
    semantic_and_functional_relations_general_predicates_with_hierarchies = joblib.load(
        data_dir / "semantic_and_functional_relations_general_predicates_with_hierarchies.joblib",
    )
    concepts_semantically_related_to_objects_and_attributes = joblib.load(
        data_dir / "concepts_semantically_related_to_objects_and_attributes.joblib",
    )

    from src import config
    from src.concept_embeddings import fol_thresholds
    from src.axiom_quality import (STRICT_AXIOMS, filter_equivalence_axioms,
                                   restrict_hierarchy, visual_genome_vocabulary,
                                   wordnet_antonym_disjointness)

    logger.info(f"Axiom quality filters (F2): STRICT_AXIOMS={'on' if STRICT_AXIOMS else 'off'}")
    if STRICT_AXIOMS:
        from src.hierarchies_generation import concept_synset_map

        aligned_unique_predicates = joblib.load(data_dir / 'aligned_unique_predicates3.joblib')

        noun_synsets = concept_synset_map(
            joblib.load(data_dir / 'aligned_unique_objects3.joblib'),
            joblib.load(data_dir / 'aligned_unique_attributes3.joblib'))

    embeddings_dict = load_numberbatch(config.concept_embeddings_path())
    # Thresholds on the active embedding's similarity scale (quantile-matched
    # to the original Numberbatch values when using sentence embeddings).
    thr = fol_thresholds(
        config.CONCEPT_EMBEDDING_BACKEND,
        config.THRESHOLD_CALIBRATION_JSON,
        numberbatch_path=config.NUMBERBATCH_JOBLIB,
        new_path=config.SENTENCE_EMBEDDINGS_JOBLIB,
    )
    logger.info(f"FOL similarity thresholds ({config.CONCEPT_EMBEDDING_BACKEND}): {thr}")
    def _is_clean_admissible(concept_uri):
        name = concept_uri.split('/')[-1]
        if name.isdigit():
            return False
        if name.count('_') >= 3:
            return False
        return True

    admissible_hypernyms = [
        h for h in general_hypernyms_count['Hypernyms']
        if _is_clean_admissible(h)
    ]
    # WordNet-derived hypernyms (step 6) are clean by construction and are
    # admissible even without a ConceptNet IsA edge ending in that exact URI.
    from src.hierarchies_generation import wordnet_hypernym_uris

    _wn_hypernyms = wordnet_hypernym_uris(objects_and_attributes_hierarchies)
    admissible_hypernyms += sorted(_wn_hypernyms - set(admissible_hypernyms))
    # A set: generate_hypernyms_fol_axioms tests membership once per hypernym.
    admissible_hypernyms = set(admissible_hypernyms)

    # ── Equivalence axioms (predicates) ──────────────────────────────────
    logger.info("Generating equivalence axioms for predicates...")
    equivalence_fol_axioms_for_predicates = generate_equivalence_fol_axioms_for_predicates(
        semantic_and_functional_relations_general_predicates,
        embeddings_dict,
        threshold=thr["equivalence_predicates"],
    )
    if STRICT_AXIOMS:
        # Same synonym rule for predicates (drops ahead <-> above).
        n_before = len(equivalence_fol_axioms_for_predicates)
        equivalence_fol_axioms_for_predicates = filter_equivalence_axioms(
            equivalence_fol_axioms_for_predicates, concept_synset_map(aligned_unique_predicates))
        logger.info(f"Strict predicate synonyms: kept {len(equivalence_fol_axioms_for_predicates)}"
                    f" of {n_before}")
    joblib.dump(
        equivalence_fol_axioms_for_predicates,
        data_dir / "equivalence_fol_axioms_for_predicates.joblib",
    )

    # ── Equivalence axioms (objects & attributes) ────────────────────────
    logger.info("Generating equivalence axioms for objects and attributes...")
    concepts_semantically_related_to_objects_and_attributes = pd.merge(
        concepts_semantically_related_to_objects_and_attributes,
        objects_and_attributes_hierarchies,
        on="concept",
        how="inner",
    )
    equivalence_fol_axioms_for_objects_and_attributes = (
        generate_equivalence_fol_axioms_for_objects_and_attributes(
            concepts_semantically_related_to_objects_and_attributes,
            embeddings_dict,
            threshold=thr["equivalence_objects_and_attributes"],
        )
    )
    if STRICT_AXIOMS:
        # Keep only WordNet synonyms in the aligned sense (drops dark <-> night
        # style pairs from depth-2 ConceptNet synonym chains).
        n_before = len(equivalence_fol_axioms_for_objects_and_attributes)
        equivalence_fol_axioms_for_objects_and_attributes = filter_equivalence_axioms(
            equivalence_fol_axioms_for_objects_and_attributes, noun_synsets)
        logger.info(f"Strict synonyms: kept {len(equivalence_fol_axioms_for_objects_and_attributes)}"
                    f" of {n_before} equivalence axioms")
    joblib.dump(
        equivalence_fol_axioms_for_objects_and_attributes,
        data_dir / "equivalence_fol_axioms_for_objects_and_attributes.joblib",
    )

    # ── Negative axioms (objects & attributes) ───────────────────────────
    logger.info("Generating negative axioms for objects and attributes...")
    # NEGATIVE_AXIOMS=siblings (default): disjointness between sibling Visual
    # Genome concepts (cat / dog), capped by DISJOINT_MAX_AXIOMS.
    # NEGATIVE_AXIOMS=similarity: the original method, every pair of the
    # ~47k general hypernyms whose embeddings are dissimilar (~10M mostly
    # trivial axioms such as carrots / stomach_ulcer).
    negative_mode = os.getenv("NEGATIVE_AXIOMS", "siblings").lower()
    if negative_mode == "similarity":
        negative_axioms_with_general_objects_and_attributes = (
            generate_negative_axioms_with_objects_and_attributes(
                general_hypernyms_hierarchies,
                embeddings_dict,
                similarity_threshold=thr["negative_objects_and_attributes"],
            )
        )
    else:
        negative_axioms_with_general_objects_and_attributes = generate_sibling_disjoint_axioms(
            objects_and_attributes_hierarchies,
            embeddings_dict,
            max_similarity=thr["equivalence_objects_and_attributes"],
            db_path=data_dir / "assertions.db",
            max_axioms=int(os.getenv("DISJOINT_MAX_AXIOMS", "50000")),
        )
    joblib.dump(
        negative_axioms_with_general_objects_and_attributes,
        data_dir / "negative_axioms_with_general_objects_and_attributes.joblib",
    )

    # ── Negative axioms (predicates — antonyms / similarity) ─────────────
    logger.info("Generating negative axioms for predicates (antonyms)...")
    negative_axioms_with_predicates_antonyms = generate_negative_axioms_with_predicates_antonyms(
        semantic_and_functional_relations_general_predicates,
        embeddings_dict,
    )
    joblib.dump(
        negative_axioms_with_predicates_antonyms,
        data_dir / "negative_axioms_with_predicates_antonyms.joblib",
    )

    if STRICT_AXIOMS:
        # WordNet antonyms between Visual Genome predicates (above / below)
        # instead of every pair of dissimilar predicates.
        logger.info("Generating negative axioms for predicates (WordNet antonyms)...")
        negative_axioms_with_predicates = wordnet_antonym_disjointness(aligned_unique_predicates)
    else:
        logger.info("Generating negative axioms for predicates (low similarity)...")
        negative_axioms_with_predicates = generate_negative_axioms_with_predicates(
            range_and_domain_classes_for_general_predicates,
            embeddings_dict,
            similarity_threshold=thr["negative_predicates"],
        )
    logger.info(f"Predicate disjointness axioms: {len(negative_axioms_with_predicates)}")
    joblib.dump(
        negative_axioms_with_predicates,
        data_dir / "negative_axioms_with_predicates.joblib",
    )

    # ── Hypernym (ontological) axioms ───────────────────────────────────
    logger.info("Generating hypernym FOL axioms...")
    hypernyms_fol_axioms = generate_hypernyms_fol_axioms(
        objects_and_attributes_hierarchies,
        admissible_hypernyms=admissible_hypernyms,
    )
    if STRICT_AXIOMS:
        # Class-level IsA only between Visual Genome concepts and their
        # hypernyms, not the 47k general ConceptNet hypernyms.
        vg_vocab = visual_genome_vocabulary(objects_and_attributes_hierarchies)
        general_hypernyms_hierarchies = restrict_hierarchy(general_hypernyms_hierarchies, vg_vocab)
        logger.info(f"Strict IsA: {len(general_hypernyms_hierarchies)} general-hypernym rows "
                    f"within the Visual Genome vocabulary ({len(vg_vocab)} terms)")
    hypernyms_fol_axioms2 = generate_hypernyms_fol_axioms(
        general_hypernyms_hierarchies,
        admissible_hypernyms=admissible_hypernyms,
    )
    joblib.dump(hypernyms_fol_axioms, data_dir / "hypernyms_fol_axioms.joblib")
    joblib.dump(hypernyms_fol_axioms2, data_dir / "hypernyms_fol_axioms2.joblib")

    # ── Domain & range axioms ───────────────────────────────────────────
    logger.info("Generating domain and range axioms...")
    positive_domain_fol_axioms = generate_positive_domain_fol_axioms(
        positive_domain_and_range_for_predicates,
        'positive_domain_with_filtered_hypernyms',
    )
    positive_range_fol_axioms = generate_positive_range_fol_axioms(
        positive_domain_and_range_for_predicates,
        'positive_range_with_filtered_hypernyms',
    )

    negative_domain_fol_axioms = generate_negative_domain_fol_axioms(
        range_and_domain_classes_for_general_predicates,
        'negative_domain_with_filtered_hypernyms',
    )
    negative_range_fol_axioms = generate_negative_range_fol_axioms(
        range_and_domain_classes_for_general_predicates,
        'negative_range_with_filtered_hypernyms',
    )
    if STRICT_AXIOMS:
        # Negative domain/range come from ConceptNet NotCapableOf expanded
        # with hypernyms (walk(x, y) -> ¬living_entities(x)): dropped.
        negative_domain_fol_axioms = negative_domain_fol_axioms.iloc[0:0]
        negative_range_fol_axioms = negative_range_fol_axioms.iloc[0:0]

    joblib.dump(positive_domain_fol_axioms, data_dir / "positive_domain_fol_axioms.joblib")
    joblib.dump(positive_domain_fol_axioms, data_dir / "positive_domain_fol_axioms_limited.joblib")
    joblib.dump(positive_range_fol_axioms, data_dir / "positive_range_fol_axioms.joblib")
    joblib.dump(positive_range_fol_axioms, data_dir / "positive_range_fol_axioms_limited.joblib")
    joblib.dump(negative_domain_fol_axioms, data_dir / "negative_domain_fol_axioms.joblib")
    joblib.dump(negative_domain_fol_axioms, data_dir / "negative_domain_fol_axioms_limited.joblib")
    joblib.dump(negative_range_fol_axioms, data_dir / "negative_range_fol_axioms.joblib")
    joblib.dump(negative_range_fol_axioms, data_dir / "negative_range_fol_axioms_limited.joblib")

    # ── Domain & range from ConceptNet relations ────────────────────────
    logger.info("Generating domain axioms via CapableOf / NotCapableOf...")
    positive_domain_using_capable_of_fol_axioms = generate_positive_domain_fol_axioms(
        semantic_and_functional_relations_general_predicates_with_hierarchies,
        'filtered_capable_of_hypernyms',
    )
    negative_domain_using_not_capable_of_fol_axioms = generate_negative_domain_fol_axioms(
        semantic_and_functional_relations_general_predicates_with_hierarchies,
        'filtered_not_capable_of_hypernyms',
    )
    if STRICT_AXIOMS:
        # ConceptNet CapableOf / NotCapableOf targets with their hypernyms give
        # have(x, y) -> large_vehicles(x); the Visual Genome-derived domains
        # of step 7 replace them.
        positive_domain_using_capable_of_fol_axioms =             positive_domain_using_capable_of_fol_axioms.iloc[0:0]
        negative_domain_using_not_capable_of_fol_axioms =             negative_domain_using_not_capable_of_fol_axioms.iloc[0:0]

    joblib.dump(
        positive_domain_using_capable_of_fol_axioms,
        data_dir / "positive_domain_using_capable_of_fol_axioms.joblib",
    )
    joblib.dump(
        positive_domain_using_capable_of_fol_axioms,
        data_dir / "positive_domain_using_capable_of_fol_axioms_limited.joblib",
    )
    joblib.dump(
        negative_domain_using_not_capable_of_fol_axioms,
        data_dir / "negative_domain_using_not_capable_of_fol_axioms.joblib",
    )
    joblib.dump(
        negative_domain_using_not_capable_of_fol_axioms,
        data_dir / "negative_domain_using_not_capable_of_fol_axioms_limited.joblib",
    )

    # ── Extract axiom lists (reuse in-memory DataFrames) ─────────────────
    
    
    
    
    positive_domain_fol_axioms_list = positive_domain_fol_axioms['axiom'].dropna().tolist()
    positive_range_fol_axioms_list = positive_range_fol_axioms['axiom'].dropna().tolist()
    positive_domain_using_capable_of_fol_axioms_list = (
        positive_domain_using_capable_of_fol_axioms['axiom'].dropna().tolist()
    )
    negative_domain_using_not_capable_of_fol_axioms_list = (
        negative_domain_using_not_capable_of_fol_axioms['axiom'].dropna().tolist()
    )
    negative_axioms_with_general_objects_and_attributes_list = (
        negative_axioms_with_general_objects_and_attributes['unique_axioms'].dropna().tolist()
    )

    negative_axioms_with_predicates_list = negative_axioms_with_predicates['negative_fol_axioms'].tolist()
    negative_axioms_with_predicates_antonyms_list = (
        negative_axioms_with_predicates_antonyms['negative_fol_axioms'].tolist()
    )
    negative_axioms_with_predicates_list = list(
        set(negative_axioms_with_predicates_list).union(negative_axioms_with_predicates_antonyms_list)
    )

    equivalence_fol_axioms_for_objects_and_attributes_list = list(
        equivalence_fol_axioms_for_objects_and_attributes
    )
    equivalence_fol_axioms_for_predicates_list = list(equivalence_fol_axioms_for_predicates)

    # ── Extended hypernym axioms (layering in domain/range/negative/equivalence) ──
    logger.info("Generating extended hypernym axioms...")
    hypernyms_fol_axioms_extended = generate_hypernyms_fol_axioms_extended(
        objects_and_attributes_hierarchies[['concept', 'Hypernyms']],
        positive_range_fol_axioms_list,
        axioms_with_hypernyms_column_name='positive_range_fol_axioms_with_hypernyms',
        admissible_hypernyms=admissible_hypernyms,
    )

    for axiom_list, col_name in [
        (positive_domain_fol_axioms_list, 'positive_domain_fol_axioms_with_hypernyms'),
        (positive_domain_using_capable_of_fol_axioms_list, 'positive_domain_using_capable_of_fol_axioms_list_with_hypernyms'),
        (negative_domain_using_not_capable_of_fol_axioms_list, 'negative_domain_using_not_capable_of_fol_axioms_list_with_hypernyms'),
        (negative_axioms_with_general_objects_and_attributes_list, 'negative_axioms_with_general_objects_and_attributes_list_with_hypernyms'),
        (equivalence_fol_axioms_for_objects_and_attributes_list, 'equivalence_fol_axioms_for_objects_and_attributes_list_with_hypernyms'),
    ]:
        hypernyms_fol_axioms_extended = generate_hypernyms_fol_axioms_extended(
            hypernyms_fol_axioms_extended.drop('FOL_ontological_axioms', axis=1),
            axiom_list,
            axioms_with_hypernyms_column_name=col_name,
            admissible_hypernyms=admissible_hypernyms,
        )

    # Filter equivalence axioms to only those mentioning the row's concept
    # Uses list comprehension instead of apply(axis=1) to avoid pandas returning a
    # DataFrame instead of a Series on empty DataFrames (ValueError on column assign).
    hypernyms_fol_axioms_extended['equivalence_fol_axioms_for_objects_and_attributes_list_with_hypernyms'] = [
        [a for a in row['equivalence_fol_axioms_for_objects_and_attributes_list_with_hypernyms']
         if row['concept'] in a]
        for _, row in hypernyms_fol_axioms_extended.iterrows()
    ]
    hypernyms_fol_axioms_extended['matching_equivalence_fol_axioms_for_objects_and_attributes_list_with_hypernyms_count'] = (
        hypernyms_fol_axioms_extended['equivalence_fol_axioms_for_objects_and_attributes_list_with_hypernyms']
        .apply(lambda x: len(x) if x else 0)
    )

    joblib.dump(
        hypernyms_fol_axioms_extended,
        data_dir / "hypernyms_fol_axioms_extended2.joblib",
    )

    # ── predicates_fol_axioms: merge individual axiom DataFrames ─────────
    logger.info("Building predicates_fol_axioms DataFrame...")
    predicates_fol_axioms = (
        positive_domain_fol_axioms[['concept', 'axiom']]
        .rename(columns={'axiom': 'positive_domain_axiom'})
    )
    for df, col in [
        (positive_range_fol_axioms, 'positive_range_axiom'),
        (positive_domain_using_capable_of_fol_axioms, 'positive_domain_using_capable_of_axiom'),
        (negative_domain_using_not_capable_of_fol_axioms, 'negative_domain_using_not_capable_of_axiom'),
        (negative_domain_fol_axioms, 'negative_domain_axiom'),
        (negative_range_fol_axioms, 'negative_range_axiom'),
    ]:
        predicates_fol_axioms = predicates_fol_axioms.merge(
            df[['concept', 'axiom']].rename(columns={'axiom': col}),
            on='concept',
            how='outer',
        )

    predicates_fol_axioms = predicates_fol_axioms.drop_duplicates().reset_index(drop=True)
    predicates_fol_axioms = check_negative_fol_axioms_for_predicates(
        predicates_fol_axioms,
        negative_axioms_with_predicates_list,
        axioms_with_concepts_column_name='negative_axioms_with_predicate',
    )
    predicates_fol_axioms = check_equivalence_fol_axioms_for_predicates(
        predicates_fol_axioms,
        equivalence_fol_axioms_for_predicates,
        axioms_with_concepts_column_name='equivalence_axioms_with_predicate',
    )
    joblib.dump(predicates_fol_axioms, data_dir / "predicates_fol_axioms2.joblib")

    logger.info("Done.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    main()
