import logging
import sqlite3
import pandas as pd
from pathlib import Path

logger = logging.getLogger(__name__)

project_root = Path(__file__).resolve().parent.parent
data_dir = project_root / "data"


def find_hierarchical_concepts_batch(df, concept_column='concept', hypernyms_column='Hypernyms', hyponyms_column='Hyponyms', db_path=data_dir / "assertions.db", max_depth=None):
    conn = sqlite3.connect(db_path)

    def get_hierarchies_iterative(concept, relation_type, cache):
        cache_key = (concept, max_depth)
        if cache_key in cache:
            return cache[cache_key]

        hierarchies = set()
        stack = [(concept, 0)]

        while stack:
            current_concept, depth = stack.pop()

            if max_depth is not None and depth >= max_depth:
                continue

            query = """
            SELECT end FROM conceptnet WHERE start = ? AND relation = ? AND end LIKE '/c/en/%'
            """
            results = conn.execute(query, (current_concept, relation_type)).fetchall()

            for row in results:
                end_concept = row[0]
                if end_concept not in hierarchies:
                    hierarchies.add(end_concept)
                    stack.append((end_concept, depth + 1))

        cache[cache_key] = list(hierarchies)
        return cache[cache_key]

    def get_filtered_hierarchies(concept):
        concept_name = concept.split('/')[-1]
        if concept_name.isdigit():
            return [], []

        hypernyms = get_hierarchies_iterative(concept, '/r/IsA', cache=cache)
        hyponyms = []

        query = """
        SELECT start FROM conceptnet WHERE end = ? AND relation = '/r/IsA' AND start LIKE '/c/en/%'
        """
        results = conn.execute(query, (concept,)).fetchall()
        hyponyms = [row[0] for row in results]

        return hypernyms, hyponyms

    cache = {}

    hierarchies = df[concept_column].apply(get_filtered_hierarchies)
    df[hypernyms_column] = hierarchies.apply(lambda x: x[0])
    df[hyponyms_column] = hierarchies.apply(lambda x: x[1])

    conn.close()

    return df
