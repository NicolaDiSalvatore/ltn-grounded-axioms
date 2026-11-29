"""
This script aligns WordNet-based synsets (used in the Visual Genome dataset) with ConceptNet concepts
using semantic embeddings from Numberbatch.

Step-by-step overview of the script:

1. Imports required modules and resources
2. Load Visual Genome Data
3. Loads ConceptNet Numberbatch embeddings
4. Align Synsets to ConceptNet
5. Extract and Clean Unique Alignments
6. Merge Alignments
7. Performs top-5 similarity search, intended to be used to generate statistics on the alignment,
"""

import time
import pandas as pd
from pathlib import Path
from src.alignment import *
import nltk


def extract_unique_alignment(df, column_map, concept_col='most_similar_concept', similarity_col='similarity'):
    if concept_col not in df.columns:
        df = df.copy()
        df[concept_col] = df['top_5_concepts'].apply(
            lambda x: x[0] if isinstance(x, list) and len(x) > 0 else None)
        df[similarity_col] = df['top_5_similarities'].apply(
            lambda x: x[0] if isinstance(x, list) and len(x) > 0 else 0.0)
    result = df[['synsets', concept_col, similarity_col]].copy()
    result[concept_col] = result[concept_col].apply(format_concept)
    result = result.dropna(subset=[concept_col])
    result['synsets'] = result['synsets'].apply(tuple)
    result = result.drop_duplicates()
    result['synsets'] = result['synsets'].apply(list)
    result.columns = column_map
    result = result.reset_index(drop=True)
    return result


def main():

    nltk.download('words')
    nltk.download('wordnet')

    logger = logging.getLogger("scripts.process_alignment")

    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    logger.info(f"Data directory: {data_dir}")

    # Load the core relationships data
    relationships_file = data_dir / "relationships.joblib"
    if not relationships_file.exists():
        logger.error(f"Required file not found: {relationships_file}")
        return
    relationships_data = joblib.load(relationships_file)
    logger.info(f"Loaded relationships_data with {len(relationships_data)} rows")

    # Build objects_data from unique object entries in relationships
    objects_columns = {
        'object_id': 'object_id',
        'object_name': 'names',
        'object_synsets': 'synsets',
        'object_h': 'h', 'object_w': 'w', 'object_x': 'x', 'object_y': 'y',
    }
    objects_from_rels = relationships_data[list(objects_columns.keys())].drop_duplicates(subset=['object_id'])
    objects_from_rels.columns = [objects_columns[c] for c in objects_from_rels.columns]
    objects_data = objects_from_rels.reset_index(drop=True)
    logger.info(f"Built objects_data with {len(objects_data)} rows from relationships")

    # Build attributes_data from attribute_synsets.joblib only, falling back to objects
    attr_syn_file = data_dir / "attribute_synsets.joblib"
    if attr_syn_file.exists():
        attr_syn_df = joblib.load(attr_syn_file)
        attributes_data = attr_syn_df.rename(columns={'attribute_name': 'names', 'synset': 'synsets'}).copy()
        attributes_data['synsets'] = attributes_data['synsets'].apply(lambda x: [x])
        attributes_data['names'] = attributes_data['names'].apply(lambda x: [x])
        logger.info(f"Built attributes_data with {len(attributes_data)} rows from attribute_synsets.joblib")
    else:
        raise ValueError("Attributes synsets not present in data")

    from src import config
    file_path = config.concept_embeddings_path()
    logger.info(f"Concept embeddings: {file_path.name} (CONCEPT_EMBEDDINGS={config.CONCEPT_EMBEDDING_BACKEND})")
    embeddings_dict = load_numberbatch(file_path)
    concepts = list(embeddings_dict.keys())
    vectors = np.array(list(embeddings_dict.values()), dtype=np.float32)

    # Aligning Visual Genome objects with ConceptNet
    start_time = time.time()
    aligned_objects = find_similar_concepts_in_dataframe(objects_data, embeddings_dict, vectors, concepts)
    end_time = time.time()
    time_taken = end_time - start_time
    minutes, seconds = divmod(time_taken, 60)
    logger.info(f"Time taken for the objects alignment: {minutes} minutes and {seconds:.2f} seconds")

    # Aligning Visual Genome relationships with ConceptNet
    start_time = time.time()
    aligned_relationships = find_top_5_similar_concepts_in_dataframe(relationships_data, embeddings_dict, vectors, concepts)
    end_time = time.time()
    time_taken = end_time - start_time
    minutes, seconds = divmod(time_taken, 60)
    logger.info(f"Time taken for the relationships alignment: {minutes} minutes and {seconds:.2f} seconds")

    # Aligning Visual Genome attributes with ConceptNet
    start_time = time.time()
    aligned_attributes = find_similar_concepts_in_dataframe(attributes_data, embeddings_dict, vectors, concepts)
    end_time = time.time()
    time_taken = end_time - start_time
    minutes, seconds = divmod(time_taken, 60)
    logger.info(f"Time taken for the attributes alignment: {minutes} minutes and {seconds:.2f} seconds")

    # Save the DataFrame to a .joblib file
    joblib.dump(aligned_objects, data_dir / 'aligned_objects.joblib')
    joblib.dump(aligned_relationships, data_dir / 'aligned_relationships.joblib')
    joblib.dump(aligned_attributes, data_dir / 'aligned_attributes.joblib')

    # Extract and save unique alignments for objects, predicates, and attributes
    aligned_unique_objects = extract_unique_alignment(
        aligned_objects, ['synsets', 'concept', 'similarity'])
    aligned_unique_predicates = extract_unique_alignment(
        aligned_relationships, ['synsets', 'concept', 'similarity'])
    aligned_unique_attributes = extract_unique_alignment(
        aligned_attributes, ['synsets', 'concept', 'similarity'])

    # Merge objects and attributes into a combined alignment
    aligned_unique_objects_and_attributes = pd.concat(
        [aligned_unique_objects, aligned_unique_attributes], ignore_index=True)
    aligned_unique_objects_and_attributes['synsets'] = aligned_unique_objects_and_attributes['synsets'].apply(tuple)
    aligned_unique_objects_and_attributes = aligned_unique_objects_and_attributes.drop_duplicates()
    aligned_unique_objects_and_attributes['synsets'] = aligned_unique_objects_and_attributes['synsets'].apply(list)
    aligned_unique_objects_and_attributes = aligned_unique_objects_and_attributes.reset_index(drop=True)

    # Alignment of unique objects, attributes and relationships
    start_time = time.time()
    aligned_unique_objects = find_top_5_similar_concepts_in_dataframe(aligned_unique_objects, embeddings_dict, vectors, concepts)
    joblib.dump(aligned_unique_objects, data_dir / 'aligned_unique_objects2.joblib')
    aligned_unique_attributes = find_top_5_similar_concepts_in_dataframe(aligned_unique_attributes, embeddings_dict, vectors, concepts)
    joblib.dump(aligned_unique_attributes, data_dir / 'aligned_unique_attributes2.joblib')
    aligned_unique_predicates = find_top_5_similar_concepts_in_dataframe(aligned_unique_predicates, embeddings_dict, vectors, concepts)
    joblib.dump(aligned_unique_predicates, data_dir / 'aligned_unique_predicates2.joblib')
    end_time = time.time()
    time_taken = end_time - start_time
    minutes, seconds = divmod(time_taken, 60)
    logger.info(f"Time taken for the alignment of unique objects, attributes and relationships: {minutes} minutes and {seconds:.2f} seconds")


if __name__ == "__main__":
    main()