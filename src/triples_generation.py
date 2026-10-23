import logging
import sqlite3
import pandas as pd
from pathlib import Path

logger = logging.getLogger(__name__)

REFLEXIVE_RELATIONSHIPS = {
    '/r/Synonym', '/r/Antonym', '/r/RelatedTo', '/r/SimilarTo', '/r/DistinctFrom', '/r/EtymologicallyRelatedTo', '/r/LocatedNear',
}

project_root = Path(__file__).resolve().parent.parent
data_dir = project_root / "data"


def execute_query_in_batches(cursor, base_query, concepts, batch_size=500):
    results = []

    for i in range(0, len(concepts), batch_size):
        batch = concepts[i:i + batch_size]
        placeholders = ','.join('?' for _ in batch)
        query = base_query.format(placeholders=placeholders)

        logger.info(f"Executing batch query with {len(batch)} parameters.")
        cursor.execute(query, batch + batch)
        results.extend(cursor.fetchall())

    return results


def find_synonyms(concepts, cursor, batch_size=500):
    base_query = """
        SELECT start, end
        FROM conceptnet
        WHERE relation = '/r/Synonym'
        AND (start IN ({placeholders}) OR end IN ({placeholders}))
    """

    logger.info(f"Executing find_synonyms with batch size: {batch_size}")
    return execute_query_in_batches(cursor, base_query, concepts, batch_size)


def find_relationships_with_synonyms(concept_df, db_path=data_dir / "assertions.db", batch_size=500):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    concepts = concept_df['concept'].tolist()

    synonyms = find_synonyms(concepts, cursor, batch_size)

    expanded_concepts = set(concepts)
    for start, end in synonyms:
        expanded_concepts.add(start)
        expanded_concepts.add(end)

    expanded_concepts = list(expanded_concepts)
    expanded_concepts_set = set(expanded_concepts)

    base_query = """
        SELECT relation, start, end, metadata
        FROM conceptnet
        WHERE start IN ({placeholders}) OR end IN ({placeholders})
    """

    logger.info(f"Executing find_relationships_with_synonyms with batch size: {batch_size}")
    filtered_rows = []
    seen_pairs = set()

    for i in range(0, len(expanded_concepts), batch_size):
        batch = expanded_concepts[i:i + batch_size]
        placeholders = ','.join('?' for _ in batch)
        query = base_query.format(placeholders=placeholders)

        cursor.execute(query, batch + batch)

        while True:
            chunk = cursor.fetchmany(10000)
            if not chunk:
                break
            for relation, start, end, metadata in chunk:
                if start in expanded_concepts_set and end in expanded_concepts_set:
                    if (start, end) not in seen_pairs and (end, start) not in seen_pairs:
                        if relation in REFLEXIVE_RELATIONSHIPS:
                            seen_pairs.add((start, end))
                            seen_pairs.add((end, start))
                        else:
                            seen_pairs.add((start, end))
                        filtered_rows.append((relation, start, end, metadata))

    filtered_df = pd.DataFrame(filtered_rows, columns=['relation', 'start', 'end', 'metadata'])

    conn.close()

    return filtered_df


def format_predicate(value):
    if value is None:
        return None
    elif not value.startswith('/c/en/'):
        return f'/c/en/{value}'
    else:
        return value


def _fetch_related_and_capable_for_batch(batch_concepts, cursor, delimiter=', '):
    placeholders = ', '.join(['?'] * len(batch_concepts))

    related_query = f"""
        SELECT start, end
        FROM conceptnet
        WHERE (start IN ({placeholders}) OR end IN ({placeholders}))
        AND relation = '/r/RelatedTo'
        AND start LIKE '/c/en/%' AND end LIKE '/c/en/%'
    """
    cursor.execute(related_query, batch_concepts * 2)
    related_results = cursor.fetchall()

    capable_query = f"""
        SELECT start, end
        FROM conceptnet
        WHERE end IN ({placeholders})
        AND relation = '/r/CapableOf'
        AND start LIKE '/c/en/%' AND end LIKE '/c/en/%'
    """
    cursor.execute(capable_query, batch_concepts)
    capable_results = cursor.fetchall()

    not_capable_query = f"""
        SELECT start, end
        FROM conceptnet
        WHERE end IN ({placeholders})
        AND relation = '/r/NotCapableOf'
        AND start LIKE '/c/en/%' AND end LIKE '/c/en/%'
    """
    cursor.execute(not_capable_query, batch_concepts)
    not_capable_results = cursor.fetchall()

    relatedto_dict = {concept: [] for concept in batch_concepts}
    for start, end in related_results:
        if start in relatedto_dict:
            relatedto_dict[start].append(end)
        if end in relatedto_dict:
            relatedto_dict[end].append(start)

    capableof_dict = {concept: [] for concept in batch_concepts}
    for start, end in capable_results:
        if end in capableof_dict:
            capableof_dict[end].append(start)

    notcapableof_dict = {concept: [] for concept in batch_concepts}
    for start, end in not_capable_results:
        if end in notcapableof_dict:
            notcapableof_dict[end].append(start)

    for concept in relatedto_dict:
        relatedto_dict[concept] = delimiter.join(relatedto_dict[concept])
    for concept in capableof_dict:
        capableof_dict[concept] = delimiter.join(capableof_dict[concept])
    for concept in notcapableof_dict:
        notcapableof_dict[concept] = delimiter.join(notcapableof_dict[concept])

    return relatedto_dict, capableof_dict, notcapableof_dict


def find_relationships_with_synonyms_complete(concept_df, db_path=data_dir / "assertions.db", batch_size=500):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    concepts = concept_df['concept'].tolist()

    synonyms = find_synonyms(concepts, cursor, batch_size)

    expanded_concepts = set(concepts)
    for start, end in synonyms:
        expanded_concepts.add(start)
        expanded_concepts.add(end)

    expanded_concepts = list(expanded_concepts)

    base_query = """
        SELECT relation, start, end, metadata
        FROM conceptnet
        WHERE start IN ({placeholders}) OR end IN ({placeholders})
    """

    logger.info(f"Executing find_relationships_with_synonyms_complete with batch size: {batch_size}")
    relationships = execute_query_in_batches(cursor, base_query, expanded_concepts, batch_size)

    start_node_rows = []
    end_node_rows = []
    seen_pairs = set()

    for relation, start, end, metadata in relationships:
        if start in concepts:
            if (start, end) not in seen_pairs:
                if relation in REFLEXIVE_RELATIONSHIPS:
                    seen_pairs.add((start, end))
                    seen_pairs.add((end, start))
                else:
                    seen_pairs.add((start, end))
                start_node_rows.append((relation, start, end, metadata))

        if end in concepts:
            if (end, start) not in seen_pairs:
                if relation in REFLEXIVE_RELATIONSHIPS:
                    seen_pairs.add((end, start))
                    seen_pairs.add((start, end))
                else:
                    seen_pairs.add((end, start))
                end_node_rows.append((relation, start, end, metadata))

    start_node_df = pd.DataFrame(start_node_rows, columns=['relation', 'start', 'end', 'metadata'])
    end_node_df = pd.DataFrame(end_node_rows, columns=['relation', 'start', 'end', 'metadata'])

    conn.close()

    return start_node_df, end_node_df


def add_related_and_capable_columns(concept_df, db_path=data_dir / "assertions.db", batch_size=500, delimiter=', '):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    concept_df['related_to'] = ''
    concept_df['capable_of'] = ''
    concept_df['not_capable_of'] = ''

    for index, row in concept_df.iterrows():
        batch_concepts = [row['concept']] + row['extended_synonyms']

        if batch_concepts:
            relatedto_dict, capableof_dict, notcapableof_dict = _fetch_related_and_capable_for_batch(batch_concepts, cursor, delimiter)

            first_concept = batch_concepts[0]
            concept_df.at[index, 'related_to'] = relatedto_dict.get(first_concept, '')
            concept_df.at[index, 'capable_of'] = capableof_dict.get(first_concept, '')
            concept_df.at[index, 'not_capable_of'] = notcapableof_dict.get(first_concept, '')

    conn.close()
    return concept_df


def add_related_and_capable_to_concept_columns(concept_df, db_path=data_dir / "assertions.db", batch_size=500, delimiter=', '):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    concept_df['related_to'] = ''
    concept_df['capable_of'] = ''
    concept_df['not_capable_of'] = ''

    concept_list = concept_df['concept'].tolist()
    for i in range(0, len(concept_list), batch_size):
        batch_concepts = concept_list[i:i + batch_size]

        relatedto_dict, capableof_dict, notcapableof_dict = _fetch_related_and_capable_for_batch(batch_concepts, cursor, delimiter)

        for concept in batch_concepts:
            concept_df.loc[concept_df['concept'] == concept, 'related_to'] = relatedto_dict.get(concept, '')
            concept_df.loc[concept_df['concept'] == concept, 'capable_of'] = capableof_dict.get(concept, '')
            concept_df.loc[concept_df['concept'] == concept, 'not_capable_of'] = notcapableof_dict.get(concept, '')

    conn.close()
    return concept_df


def add_related_and_capable_to_synonyms_columns(concept_df, db_path=data_dir / "assertions.db", batch_size=500, delimiter=', '):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    concept_df['related_to_with_synonyms'] = ''
    concept_df['capable_of_with_synonyms'] = ''
    concept_df['not_capable_of_with_synonyms'] = ''

    for index, row in concept_df.iterrows():
        batch_concepts = [row['concept']] + row['extended_synonyms']

        if batch_concepts:
            relatedto_dict, capableof_dict, notcapableof_dict = _fetch_related_and_capable_for_batch(batch_concepts, cursor, delimiter)

            first_concept = batch_concepts[0]
            concept_df.at[index, 'related_to_with_synonyms'] = relatedto_dict.get(first_concept, '')
            concept_df.at[index, 'capable_of_with_synonyms'] = capableof_dict.get(first_concept, '')
            concept_df.at[index, 'not_capable_of_with_synonyms'] = notcapableof_dict.get(first_concept, '')

    conn.close()
    return concept_df


def add_related_and_capable_to_antonyms_columns(concept_df, db_path=data_dir / "assertions.db", batch_size=500, delimiter=', '):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    concept_df['related_to_antonyms'] = ''
    concept_df['capable_of_antonyms'] = ''
    concept_df['not_capable_of_antonyms'] = ''

    for index, row in concept_df.iterrows():
        batch_concepts = row['extended_antonyms']

        if batch_concepts:
            relatedto_dict, capableof_dict, notcapableof_dict = _fetch_related_and_capable_for_batch(batch_concepts, cursor, delimiter)

            first_concept = batch_concepts[0]
            concept_df.at[index, 'related_to_antonyms'] = relatedto_dict.get(first_concept, '')
            concept_df.at[index, 'capable_of_antonyms'] = capableof_dict.get(first_concept, '')
            concept_df.at[index, 'not_capable_of_antonyms'] = notcapableof_dict.get(first_concept, '')

    conn.close()
    return concept_df
