"""
This script generates hierarchies (hypernym/hyponym structures) for aligned Visual Genome data.

Step-by-step overview of the script:

1. Loads required modules and libraries.
2. Load Visual Genome Data.
3. Extract Concept Columns.
4. Generate Hierarchies for Visual Genome data.
5. Generate Hierarchies for General Hypernyms.
6. Generate Hierarchies for Functional Relations (`related_to`, `capable_of`, `not_capable_of`)
"""

import src
import joblib
import time
import logging
from src.hierarchies_generation import find_hierarchical_concepts_batch, concept_synset_map
from pathlib import Path


def main():

    logger = logging.getLogger("scripts.process_hierarchies_generation")
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"

    aligned_unique_objects = joblib.load(data_dir / 'aligned_unique_objects3.joblib')
    aligned_unique_predicates = joblib.load(data_dir / 'aligned_unique_predicates3.joblib')
    aligned_unique_attributes = joblib.load(data_dir / 'aligned_unique_attributes3.joblib')
    aligned_unique_objects_and_attributes = joblib.load(data_dir / 'aligned_unique_objects_and_attributes3.joblib')
    general_hypernyms_count = joblib.load(data_dir / 'general_hypernyms_count.joblib')
    semantic_and_functional_relations_general_predicates = joblib.load(data_dir / 'semantic_and_functional_relations_general_predicates3.joblib')

    objects_concepts = aligned_unique_objects[['concept']]
    predicates_concepts = aligned_unique_predicates[['concept']]
    attributes_concepts = aligned_unique_attributes[['concept']]

    # The WordNet synset each concept was aligned from (step 2). With
    # HIERARCHY_SOURCE=wordnet (default) it fixes the sense, and the hypernyms
    # come from that synset's WordNet path. Objects win over attributes.
    noun_synsets = concept_synset_map(aligned_unique_objects, aligned_unique_attributes)
    predicate_synsets = concept_synset_map(aligned_unique_predicates)

    # Hierarchies use WordNet-checked IsA edges (src/kg_filters.py, env
    # HIERARCHY_FILTER). Objects/attributes compare noun senses only (pos='n');
    # predicates compare all senses.
    # Generate hierarchies for objects
    start = time.time()
    objects_hierarchies = find_hierarchical_concepts_batch(objects_concepts, max_depth=4, pos='n', synset_map=noun_synsets)
    end = time.time()
    total_time = end - start
    total_time_minutes = total_time / 60
    logger.info(f"Time taken for objects hierarchies generation: {total_time_minutes:.4f} minutes")
    joblib.dump(objects_hierarchies, data_dir / 'objects_hierarchies3.joblib')

    start = time.time()
    attributes_hierarchies = find_hierarchical_concepts_batch(attributes_concepts, max_depth=4, pos='n', synset_map=noun_synsets)
    end = time.time()
    total_time = end - start
    total_time_minutes = total_time / 60
    logger.info(f"Time taken for attributes hierarchies generation: {total_time_minutes:.4f} minutes")
    joblib.dump(attributes_hierarchies, data_dir / 'attributes_hierarchies.joblib')

    # Generate hierarchies for objects and attributes
    start = time.time()
    objects_and_attributes_hierarchies = find_hierarchical_concepts_batch(aligned_unique_objects_and_attributes, max_depth=4, pos='n', synset_map=noun_synsets)
    end = time.time()
    total_time = end - start
    total_time_minutes = total_time / 60
    logger.info(f"Time taken for objects and attributes hierarchies generation: {total_time_minutes:.4f} minutes")
    joblib.dump(objects_and_attributes_hierarchies, data_dir / 'objects_and_attributes_hierarchies3.joblib')

    # Generate hierarchies for predicates
    start = time.time()
    predicates_hierarchies = find_hierarchical_concepts_batch(predicates_concepts, max_depth=4, synset_map=predicate_synsets)
    end = time.time()
    total_time = end - start
    total_time_minutes = total_time / 60
    logger.info(f"Time taken for predicates hierarchies generation: {total_time_minutes:.4f} minutes")
    joblib.dump(predicates_hierarchies, data_dir / 'predicates_hierarchies.joblib')

    # Generate hierarchies for general hypernyms
    general_hypernyms_hierarchies_input = general_hypernyms_count.rename(columns={'Hypernyms': 'concept'})
    general_hypernyms_hierarchies = find_hierarchical_concepts_batch(general_hypernyms_hierarchies_input, max_depth=4, pos='n')
    joblib.dump(general_hypernyms_hierarchies, data_dir / "general_hypernyms_hierarchies.joblib")

    # Generate hierarchies for concepts in related_to, capable_of and not_capable_of columns
    # not_capable_of uses max_depth=1: negative polarity is specific to the concept, walking the
    # full IsA chain would generalize the negation to broad superclasses (e.g. ¬car → ¬physical_entity),
    # producing unsound domain/range axioms.  related_to and capable_of are limited to depth 4
    # to maintain reasonable axiom size while still capturing meaningful abstractions.
    semantic_and_functional_relations_general_predicates_with_hierarchies = find_hierarchical_concepts_batch(semantic_and_functional_relations_general_predicates, concept_column='related_to', hypernyms_column='related_to_hypernyms', hyponyms_column='related_to_hyponyms', max_depth=4)
    semantic_and_functional_relations_general_predicates_with_hierarchies = find_hierarchical_concepts_batch(semantic_and_functional_relations_general_predicates_with_hierarchies, concept_column='capable_of', hypernyms_column='capable_of_hypernyms', hyponyms_column='capable_of_hyponyms', max_depth=4)
    semantic_and_functional_relations_general_predicates_with_hierarchies = find_hierarchical_concepts_batch(semantic_and_functional_relations_general_predicates_with_hierarchies, concept_column='not_capable_of', hypernyms_column='not_capable_of_hypernyms', hyponyms_column='not_capable_of_hyponyms', max_depth=1)
    joblib.dump(semantic_and_functional_relations_general_predicates_with_hierarchies, data_dir / "semantic_and_functional_relations_general_predicates_with_hierarchies.joblib")


if __name__ == "__main__":
    main()
