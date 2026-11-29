import logging
import re

import pandas as pd
from itertools import combinations
import joblib
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from scipy.spatial.distance import cosine

logger = logging.getLogger(__name__)



def load_numberbatch(file_path):
    """
    Load the Numberbatch embeddings
    :param file_path:
    :return: dictionary containing the english Numberbatch embeddings
    """
    embeddings = joblib.load(file_path)

    sample_key = next(iter(embeddings), None)
    if sample_key is not None and not sample_key.startswith('/c/'):
        result = {}
        for key, value in embeddings.items():
            result[f'/c/en/{key}'] = value
    else:
        result = {key: value for key, value in embeddings.items() if key.startswith('/c/en/')}
    return result




def get_concept_name(concept):
    """Extracts concept name from ConceptNet URI or label."""
    return concept.split('/')[-1]


def generate_equivalence_fol_axioms_for_predicates(df, embeddings_dict, threshold=0.7):
    """
    Generate first-order logic (FOL) equivalence axioms for predicates based on cosine similarity
    between their embeddings.

    :param df (pd.DataFrame): DataFrame containing predicate concepts and their extended synonyms.
    :param embeddings_dict (dict): Dictionary mapping each concept to its embedding.
    :param threshold (float): Minimum cosine similarity to consider two predicates equivalent.
    :return: List[str]: A list of FOL equivalence statements between predicates.
    """
    equivalent_property_fol_statements = []
    generated_statements = set()

    for _, row in df.iterrows():
        subject = get_concept_name(row['concept'])

        if row['concept'] not in embeddings_dict:
            continue
        subject_embedding = embeddings_dict[row['concept']].reshape(1, -1)

        logger.debug("Processing subject: %s", subject)

        valid_synonyms = []
        for synonym in row['extended_synonyms']:
            if synonym in df['concept'].values and synonym != row['concept'] and synonym in embeddings_dict:

                synonym_embedding = embeddings_dict[synonym].reshape(1, -1)
                similarity = cosine_similarity(subject_embedding, synonym_embedding)[0, 0]
                if similarity >= threshold:
                    valid_synonyms.append(synonym)

        for equivalent_property in valid_synonyms:
            equivalent_property = get_concept_name(equivalent_property)
            
            # Create pairs in both directions to avoid duplicate statements
            statement_pairs = [
                (subject, equivalent_property),
                (equivalent_property, subject)
            ]
            
            # Only add if neither direction has been generated
            if statement_pairs[0] not in generated_statements and statement_pairs[1] not in generated_statements:
                equivalent_property_fol_statements.append(
                    f"∀x ∀y ({subject}(x, y) ↔ {equivalent_property}(x, y))"
                )
                
                # Add both directions to generated statements to prevent duplication
                generated_statements.add(statement_pairs[0])
                generated_statements.add(statement_pairs[1])

    return equivalent_property_fol_statements




def generate_equivalence_fol_axioms_for_objects_and_attributes(df, embeddings_dict, threshold=0.9):
    """
    Generate first-order logic (FOL) equivalence axioms for objects and attributes based on cosine similarity
    between their embeddings.

    :param df (pd.DataFrame): DataFrame containing predicate concepts and their extended synonyms.
    :param embeddings_dict (dict): Dictionary mapping each concept to its embedding.
    :param threshold (float): Minimum cosine similarity to consider two predicates equivalent.
    :return: List[str]: A list of FOL equivalence statements between predicates.
    """
    equivalent_property_fol_statements = []
    generated_statements = set()

    for _, row in df.iterrows():
        subject = get_concept_name(row['concept'])
        synonyms = row['extended_synonyms']
        hypernyms = row['Hypernyms']

        if row['concept'] not in embeddings_dict:
            continue
        subject_embedding = embeddings_dict[row['concept']].reshape(1, -1)

        logger.debug("Processing subject: %s", subject)

        # Filter synonyms that are present in the 'concept' column, not in hypernyms, and have high similarity
        valid_synonyms = []
        for synonym in synonyms:

            if (synonym in df['concept'].values) and (synonym != row['concept']) and (synonym not in hypernyms):
                if synonym in embeddings_dict:
                    synonym_embedding = embeddings_dict[synonym].reshape(1, -1)
                    similarity = cosine_similarity(subject_embedding, synonym_embedding)[0, 0]
                    if similarity >= threshold:
                        valid_synonyms.append(synonym)
        
        for equivalent_property in valid_synonyms:
            equivalent_property = get_concept_name(equivalent_property)
            
            # Check if the statement has already been generated (in both possible directions)
            statement_pairs = [
                (subject, equivalent_property),
                (equivalent_property, subject)
            ]
            
            if statement_pairs[0] not in generated_statements and statement_pairs[1] not in generated_statements:
                equivalent_property_fol_statements.append(
                    f"∀x ({subject}(x) ↔ {equivalent_property}(x))"
                )
                
                # Add to generated statements in both directions to prevent duplicates
                generated_statements.add(statement_pairs[0])
                generated_statements.add(statement_pairs[1])

    return equivalent_property_fol_statements




def generate_negative_axioms(df, embeddings_dict, similarity_threshold=0, batch_size=1000):
    """
    Generate mutually exclusive (negative) first-order logic axioms between pairs of concepts.

    Two concepts are considered mutually exclusive if:
    - Neither is a hypernym of the other.
    - Their embedding similarity is below the specified threshold.

    :param df (pd.DataFrame): A DataFrame with columns 'concept' and 'Hypernyms'.
    :param embeddings_dict (dict): Dictionary mapping each concept to its embedding.
    :param similarity_threshold (float): Maximum cosine similarity allowed for negative axioms.
    :param batch_size (int): Number of rows to process per batch (controls memory usage).
    :return: pd.DataFrame: A DataFrame containing unique mutually exclusive axioms as FOL statements.
    """
    logger.info("Starting negative axiom generation for %d concepts", len(df))

    # Pre-filter to only concepts with embeddings
    mask = df['concept'].isin(embeddings_dict)
    df_filtered = df[mask].reset_index(drop=True)
    n = len(df_filtered)

    logger.info("Concepts with embeddings: %d (filtered from %d total)", n, len(df))

    if n == 0:
        return pd.DataFrame({'unique_axioms': []})

    concepts = df_filtered['concept'].tolist()
    hypernym_sets = [set(h) if isinstance(h, list) else set() for h in df_filtered['Hypernyms']]

    # Build embedding matrix aligned with filtered DataFrame rows
    embedding_matrix = np.array([embeddings_dict[c] for c in concepts], dtype=np.float32)

    unique_axioms_set = set()

    for batch_start in range(0, n, batch_size):
        batch_end = min(batch_start + batch_size, n)
        logger.info("Processing batch rows [%d:%d] / %d", batch_start, batch_end, n)

        batch_embeddings = embedding_matrix[batch_start:batch_end]
        sim_batch = cosine_similarity(batch_embeddings, embedding_matrix)

        batch_actual = batch_end - batch_start
        for local_i in range(batch_actual):
            global_i = batch_start + local_i
            if global_i + 1 >= n:
                continue

            class_name1 = concepts[global_i]
            hypernyms1 = hypernym_sets[global_i]

            sim_row = sim_batch[local_i, global_i + 1:]
            candidates = np.where(sim_row < similarity_threshold)[0] + (global_i + 1)

            if len(candidates) == 0:
                continue

            for j in candidates:
                class_name2 = concepts[j]
                if class_name1 not in hypernym_sets[j] and class_name2 not in hypernyms1:
                    fol_statement = f"∀x (¬{class_name1}(x) ∨ ¬{class_name2}(x))"
                    unique_axioms_set.add(fol_statement)

        logger.info("Batch done, unique axioms so far: %d", len(unique_axioms_set))

    result_df = pd.DataFrame({'unique_axioms': list(unique_axioms_set)})
    logger.info("Generated %d unique negative axioms", len(result_df))
    return result_df



def generate_negative_axioms_with_objects_and_attributes(df, embeddings_dict, similarity_threshold=0, batch_size=1000):
    """
    Generate mutually exclusive (negative) first-order logic axioms between objects and attributes.

    Two concepts are considered mutually exclusive if:
    - Neither is a hypernym of the other.
    - Their embedding similarity is below the specified threshold.

    :param df (pd.DataFrame): A DataFrame with columns 'concept' and 'Hypernyms'.
    :param embeddings_dict (dict): Dictionary mapping each concept to its embedding.
    :param similarity_threshold (float): Maximum cosine similarity allowed for negative axioms.
    :param batch_size (int): Number of rows to process per batch (controls memory usage).
    :return: pd.DataFrame: A DataFrame containing unique mutually exclusive axioms as FOL statements.
    """
    logger.info("Starting negative axiom generation (objects & attributes) for %d concepts", len(df))

    mask = df['concept'].isin(embeddings_dict)
    df_filtered = df[mask].reset_index(drop=True)
    n = len(df_filtered)

    logger.info("Concepts with embeddings: %d (filtered from %d total)", n, len(df))

    if n == 0:
        return pd.DataFrame({'unique_axioms': []})

    concepts = df_filtered['concept'].tolist()
    hypernym_sets = [set(h) if isinstance(h, list) else set() for h in df_filtered['Hypernyms']]

    embedding_matrix = np.array([embeddings_dict[c] for c in concepts], dtype=np.float32)

    unique_axioms_set = set()

    for batch_start in range(0, n, batch_size):
        batch_end = min(batch_start + batch_size, n)
        logger.info("Processing batch rows [%d:%d] / %d", batch_start, batch_end, n)

        batch_embeddings = embedding_matrix[batch_start:batch_end]
        sim_batch = cosine_similarity(batch_embeddings, embedding_matrix)

        batch_actual = batch_end - batch_start
        for local_i in range(batch_actual):
            global_i = batch_start + local_i
            if global_i + 1 >= n:
                continue

            class_name1 = concepts[global_i]
            hypernyms1 = hypernym_sets[global_i]

            sim_row = sim_batch[local_i, global_i + 1:]
            candidates = np.where(sim_row < similarity_threshold)[0] + (global_i + 1)

            if len(candidates) == 0:
                continue

            for j in candidates:
                class_name2 = concepts[j]
                if class_name1 not in hypernym_sets[j] and class_name2 not in hypernyms1:
                    fol_statement = f"∀x (¬{class_name1}(x) ∨ ¬{class_name2}(x))"
                    unique_axioms_set.add(fol_statement)

        logger.info("Batch done, unique axioms so far: %d", len(unique_axioms_set))

    result_df = pd.DataFrame({'unique_axioms': list(unique_axioms_set)})
    logger.info("Generated %d unique negative axioms (objects & attributes)", len(result_df))
    return result_df



_LINK_RELATIONS = ('/r/Synonym', '/r/IsA', '/r/RelatedTo', '/r/SimilarTo', '/r/PartOf',
                   '/r/HasA', '/r/FormOf', '/r/DerivedFrom', '/r/MannerOf', '/r/InstanceOf')


def _linked_pairs(concepts, db_path, relations=_LINK_RELATIONS, chunk=500):
    """Unordered pairs of `concepts` joined by any ConceptNet edge in `relations`."""
    import sqlite3
    from src.kg_filters import clean_concept_uri

    concepts = sorted(set(concepts))
    cset = set(concepts)
    pairs = set()
    rel_ph = ",".join("?" * len(relations))
    conn = sqlite3.connect(db_path)
    try:
        for i in range(0, len(concepts), chunk):
            # Edges may carry a sense suffix (/c/en/dog/n), so also look up the
            # common suffixed forms; both ends are normalised in Python. Querying
            # by start and by end covers edges stored in either direction.
            part = [v for c in concepts[i:i + chunk] for v in (c, f"{c}/n", f"{c}/v", f"{c}/a")]
            ph = ",".join("?" * len(part))
            rows = []
            for col in ("start", "end"):
                rows += conn.execute(
                    f"SELECT start, end FROM conceptnet WHERE {col} IN ({ph}) AND relation IN ({rel_ph})",
                    (*part, *relations)).fetchall()
            for s, e in rows:
                s, e = clean_concept_uri(s), clean_concept_uri(e)
                if s in cset and e in cset and s != e:
                    pairs.add(frozenset((s, e)))
    finally:
        conn.close()
    return pairs


def generate_sibling_disjoint_axioms(df, embeddings_dict, max_similarity, db_path,
                                     max_axioms=50000, per_parent=300, parents_k=2, seed=42):
    """
    Disjointness axioms between SIBLING concepts: two concepts that share a
    near parent but are different kinds (cat / dog under animal, car / bicycle
    under vehicle). These carry information, unlike pairs of random unrelated
    concepts (carrots / stomach_ulcer), which any model satisfies for free.

    A pair (a, b) is kept only when
      * a and b share one of their `parents_k` nearest hypernyms;
      * neither is a hypernym of the other (ConceptNet hierarchy or WordNet)
        and they share no WordNet sense (not synonyms);
      * no ConceptNet edge links them (Synonym, IsA, RelatedTo, SimilarTo,
        PartOf, HasA, ...), so overlapping pairs like dog / pet are excluded;
      * their embedding similarity is below `max_similarity` (near-synonyms);
      * they are not both kinds of person in WordNet: roles overlap
        (a pedestrian can be a student, a master a soldier).
    At most `per_parent` pairs are drawn per parent and `max_axioms` in total,
    by a seeded shuffle, so no single broad parent dominates.

    :param df: DataFrame with 'concept' and 'Hypernyms' (nearest first).
    :return: DataFrame with one column 'unique_axioms' (same format as
             generate_negative_axioms_with_objects_and_attributes).
    """
    import random
    from src.kg_filters import clean_concept_uri, concept_term, _synsets, _hypernym_closure

    rng = random.Random(seed)
    hypers, children = {}, {}
    for concept, hyp in zip(df['concept'], df['Hypernyms']):
        c = clean_concept_uri(concept)
        if c is None or c not in embeddings_dict:
            continue
        hs = [h for h in (clean_concept_uri(x) for x in (hyp if isinstance(hyp, list) else [])) if h]
        hypers[c] = set(hs)
        for p in hs[:parents_k]:
            children.setdefault(p, set()).add(c)

    from nltk.corpus import wordnet as wn
    person = wn.synset('person.n.01')

    def wordnet_related(a, b):
        ta, tb = concept_term(a), concept_term(b)
        sa, sb = set(_synsets(ta, 'n')), set(_synsets(tb, 'n'))
        if not sa or not sb:
            return False
        ca, cb = _hypernym_closure(ta, 'n'), _hypernym_closure(tb, 'n')
        # Primary senses only: "dog" and "cat" also have rare senses meaning "a man".
        pa, pb = _synsets(ta, 'n')[0], _synsets(tb, 'n')[0]
        if person in pa.closure(lambda x: x.hypernyms()) and \
                person in pb.closure(lambda x: x.hypernyms()):
            return True  # roles overlap: a pedestrian can be a student
        return bool(sa & sb) or bool(sa & cb) or bool(sb & ca)

    candidates = set()
    for parent in sorted(children):
        kids = sorted(children[parent])
        if len(kids) < 2:
            continue
        pairs = [(a, b) for i, a in enumerate(kids) for b in kids[i + 1:]]
        rng.shuffle(pairs)
        taken = 0
        for a, b in pairs:
            if taken >= per_parent:
                break
            if a in hypers.get(b, ()) or b in hypers.get(a, ()) or wordnet_related(a, b):
                continue
            ea, eb = np.asarray(embeddings_dict[a], np.float32), np.asarray(embeddings_dict[b], np.float32)
            sim = float(ea @ eb / (np.linalg.norm(ea) * np.linalg.norm(eb) + 1e-10))
            if sim >= max_similarity:
                continue
            candidates.add((a, b))
            taken += 1
    logger.info("Sibling disjointness: %d candidate pairs from %d parents", len(candidates), len(children))

    linked = _linked_pairs({x for p in candidates for x in p}, db_path)
    kept = sorted(p for p in candidates if frozenset(p) not in linked)
    logger.info("Sibling disjointness: %d pairs left after removing ConceptNet-linked pairs",
                len(kept))
    rng.shuffle(kept)
    kept = sorted(kept[:max_axioms])
    axioms = [f"∀x (¬{a}(x) ∨ ¬{b}(x))" for a, b in kept]
    logger.info("Generated %d sibling disjointness axioms", len(axioms))
    return pd.DataFrame({'unique_axioms': axioms})


def generate_negative_axioms_with_predicates_antonyms(df, embeddings_dict, similarity_threshold=1):
    """
    Generate mutually_exclusive (negative) FOL axioms based on antonym relationships between concepts.

    Two concepts are considered mutually exclusive if:
    - They are linked by the antonym relationship in ConceptNet.
    - Their embedding similarity is below the specified threshold.

    :param df (pd.DataFrame): DataFrame containing at least the columns 'concept' and 'extended_antonyms'.
    :param embeddings_dict (dict): Dictionary mapping each concept to its embedding.
    :param similarity_threshold (float): Maximum cosine similarity allowed for negative axioms.
    :return: DataFrame with one column 'negative_fol_axioms' containing unique FOL axioms.
    """

    unique_axioms_set = set()

    df = df.reset_index(drop=True)

    for i in range(len(df)):
        class_name1 = df.loc[i, 'concept']
        antonyms1 = set(df.loc[i, 'extended_antonyms'])

        if class_name1 not in embeddings_dict:
            continue

        for j in range(i + 1, len(df)):
            class_name2 = df.loc[j, 'concept']
            antonyms2 = set(df.loc[j, 'extended_antonyms'])

            if class_name2 not in embeddings_dict:
                continue

            if class_name2 in antonyms1 or class_name1 in antonyms2:

                embedding1 = embeddings_dict[class_name1]
                embedding2 = embeddings_dict[class_name2]
                similarity = 1 - cosine(embedding1, embedding2)

                # Generate the axiom only if the similarity is below the threshold
                if similarity < similarity_threshold:
                    fol_statement = f"∀x,y (¬{class_name1}(x,y) ∨ ¬{class_name2}(x,y))"

                    # Add the FOL statement to the set to ensure uniqueness
                    unique_axioms_set.add(fol_statement)

    # Convert the unique axioms set to a DataFrame with a single column
    result_df = pd.DataFrame({'negative_fol_axioms': list(unique_axioms_set)})

    return result_df


def generate_negative_axioms_with_predicates(df, embeddings_dict, similarity_threshold=0):
    """
    Generate mutual exclusivity (negative) FOL axioms between predicates with low similarity.

    :param df: DataFrame with a column 'concept' representing predicates.
    :param embeddings_dict: Dictionary of embeddings with keys matching the 'concept' column.
    :param similarity_threshold: Cosine similarity threshold below which axioms are generated.
    :return: DataFrame containing unique negative FOL axioms.
    """

    unique_axioms_set = set()

    df = df.reset_index(drop=True)

    for i in range(len(df)):
        class_name1 = df.loc[i, 'concept']

        if class_name1 not in embeddings_dict:
            continue

        for j in range(i + 1, len(df)):
            class_name2 = df.loc[j, 'concept']

            if class_name2 not in embeddings_dict:
                continue

            embedding1 = embeddings_dict[class_name1]
            embedding2 = embeddings_dict[class_name2]
            similarity = 1 - cosine(embedding1, embedding2)

            if similarity < similarity_threshold:
                fol_statement = f"∀x,y (¬{class_name1}(x,y) ∨ ¬{class_name2}(x,y))"

                unique_axioms_set.add(fol_statement)

    result_df = pd.DataFrame({'negative_fol_axioms': list(unique_axioms_set)})

    return result_df



def generate_hypernyms_fol_axioms(df, admissible_hypernyms, left_side_axioms_column = 'concept', right_side_axioms_column = 'Hypernyms'):
    """
    Generates a DataFrame with ontological FOL axioms for each concept based on the 'concept' and 'Hypernyms' columns.

    :param df (pd.DataFrame): DataFrame with 'concept' (str) and 'Hypernyms' (list of str) columns.
    :param admissible_hypernyms (list): List of hypernyms to include in the FOL implications.
    :return: DataFrame with columns 'concept' and 'FOL_axioms_list', where each row has a concept and a list of FOL axioms.
    """

    concept_axioms = {}

    for _, row in df.iterrows():
        concept = row[left_side_axioms_column]
        hypernyms = row[right_side_axioms_column]

        axioms = []

        # Generate FOL implications for each admissible hypernym
        # if isinstance(hypernyms, list):
        for hypernym in hypernyms:
            if hypernym in admissible_hypernyms:
                axiom = f"{concept}(z) → {hypernym}(z)"
                axioms.append(axiom)

        # Assign the list of axioms to the concept in the dictionary
        concept_axioms[concept] = axioms

    result_df = pd.DataFrame(list(concept_axioms.items()), columns=[left_side_axioms_column, 'FOL_axioms_list'])

    return result_df


def _generate_domain_range_fol_axioms(df, column_name, joiner, negate, var, rhs_predicates_counts=4):
    """
    Shared helper for positive/negative domain/range FOL axiom generation.

    :param df: DataFrame with 'concept' and the specified column.
    :param column_name: Column containing hypernym lists or comma-separated strings.
    :param joiner: " ∨ " for positive, " ∧ " for negative.
    :param negate: True to prefix each hypernym with "¬ ", False otherwise.
    :param var: "x" for domain, "y" for range.
    :param rhs_predicates_counts: Max hypernyms per axiom.
    :return: DataFrame with 'concept', 'has_axiom', 'axiom'.
    """
    concepts = []
    has_axiom_flags = []
    axioms = []

    for _, row in df.iterrows():
        concept = row['concept']
        hypernyms = row[column_name]

        if isinstance(hypernyms, list):
            hypernyms_list = hypernyms[:rhs_predicates_counts]
        elif isinstance(hypernyms, str):
            hypernyms_list = hypernyms.split(", ")[:rhs_predicates_counts]
        else:
            hypernyms_list = []

        if hypernyms_list:
            parts = [f"{'¬ ' if negate else ''}{hyp}({var})" for hyp in hypernyms_list]
            axiom = f"{concept}(x, y) → " + joiner.join(parts)
            has_axiom = True
        else:
            axiom = None
            has_axiom = False

        concepts.append(concept)
        has_axiom_flags.append(has_axiom)
        axioms.append(axiom)

    return pd.DataFrame({'concept': concepts, 'has_axiom': has_axiom_flags, 'axiom': axioms})


def generate_positive_domain_fol_axioms(df, column_name, rhs_predicates_counts=4):
    """pred(x, y) → hyp₁(x) ∨ hyp₂(x) ∨ ..."""
    return _generate_domain_range_fol_axioms(df, column_name, " ∨ ", False, "x", rhs_predicates_counts)


def generate_positive_range_fol_axioms(df, column_name, rhs_predicates_counts=4):
    """pred(x, y) → hyp₁(y) ∨ hyp₂(y) ∨ ..."""
    return _generate_domain_range_fol_axioms(df, column_name, " ∨ ", False, "y", rhs_predicates_counts)


def generate_negative_domain_fol_axioms(df, column_name, rhs_predicates_counts=4):
    """pred(x, y) → ¬hyp₁(x) ∧ ¬hyp₂(x) ∧ ..."""
    return _generate_domain_range_fol_axioms(df, column_name, " ∧ ", True, "x", rhs_predicates_counts)


def generate_negative_range_fol_axioms(df, column_name, rhs_predicates_counts=4):
    """pred(x, y) → ¬hyp₁(y) ∧ ¬hyp₂(y) ∧ ..."""
    return _generate_domain_range_fol_axioms(df, column_name, " ∧ ", True, "y", rhs_predicates_counts)



def generate_hypernyms_fol_axioms_extended(df, axiom_list, axioms_with_hypernyms_column_name, admissible_hypernyms, left_side_axioms_column='concept', right_side_axioms_column='Hypernyms'):
    """
    Generates a DataFrame with ontological FOL axioms for each concept based on the given columns. Also includes
    a list of axioms from the input axiom_list that contain at least one hypernym or the concept itself,
    along with a count of the matching axioms.

    :param df (pd.DataFrame): DataFrame with columns for concepts and their hypernyms.
    :param axiom_list (list): List of FOL axioms (strings) to search for hypernyms or concepts.
    :param left_side_axioms_column (str): Column name for the concepts.
    :param right_side_axioms_column (str): Column name for lists of hypernyms.
    :param admissible_hypernyms (list): List of hypernyms to include in the FOL implications.
    :return pd.DataFrame: DataFrame with columns 'concept', 'FOL_axioms_list', 'axioms_with_hypernyms', and 'matching_axioms_count',
                      where each row has a concept, a list of FOL axioms, a list of matching axioms
                      from the input axiom_list, and the count of matching axioms.
    """
    if admissible_hypernyms is None:
        admissible_hypernyms = []

    df = df.dropna(subset=[left_side_axioms_column])

    concepts = []
    axioms_list = []
    axioms_with_hypernyms = []
    matching_axioms_count = []

    if axiom_list:
        all_relevant_names = set()
        for _, row in df.iterrows():
            all_relevant_names.add(get_concept_name(row[left_side_axioms_column]))
            hypernyms = row[right_side_axioms_column]
            if isinstance(hypernyms, list):
                for hyp in hypernyms:
                    all_relevant_names.add(get_concept_name(hyp))

        name_to_axioms = {name: [] for name in all_relevant_names}
        token_pattern = re.compile(r'\w+')
        for axiom_str in axiom_list:
            tokens = set(token_pattern.findall(axiom_str))
            found = tokens & all_relevant_names
            for name in found:
                name_to_axioms[name].append(axiom_str)

    for _, row in df.iterrows():
        concept = row[left_side_axioms_column]
        hypernyms = row[right_side_axioms_column]

        axioms = []
        matching_axioms = []

        if isinstance(hypernyms, list):
            for hypernym in hypernyms:
                if hypernym in admissible_hypernyms:
                    axiom = f"{concept}(z) → {hypernym}(z)"
                    axioms.append(axiom)

            if axiom_list:
                seen = set()
                concept_name = get_concept_name(concept)
                for ax in name_to_axioms.get(concept_name, []):
                    if ax not in seen:
                        seen.add(ax)
                        matching_axioms.append(ax)
                for hyp in hypernyms:
                    hyp_name = get_concept_name(hyp)
                    for ax in name_to_axioms.get(hyp_name, []):
                        if ax not in seen:
                            seen.add(ax)
                            matching_axioms.append(ax)

        concepts.append(concept)
        axioms_list.append(axioms)
        axioms_with_hypernyms.append(matching_axioms)
        matching_axioms_count.append(len(matching_axioms))

    result_df = pd.DataFrame({
        left_side_axioms_column: concepts,
        'FOL_ontological_axioms': axioms_list,
        axioms_with_hypernyms_column_name: axioms_with_hypernyms,
        'matching_' + axioms_with_hypernyms_column_name + '_count': matching_axioms_count
    })

    df[left_side_axioms_column] = df[left_side_axioms_column].astype(str)
    result_df[left_side_axioms_column] = result_df[left_side_axioms_column].astype(str)
    df_merged = df.merge(result_df, left_on=left_side_axioms_column, right_on=left_side_axioms_column, how='left')

    return df_merged


def check_negative_fol_axioms_for_predicates(df, axiom_list, axioms_with_concepts_column_name,left_side_axioms_column='concept'):
    """
    Generates a DataFrame where each concept is associated with matching axioms from
    the input axiom_list that contain the concept itself, along with a count of the matching axioms.

    :param df (pd.DataFrame): DataFrame with a column for concepts.
    :param axiom_list (list): List of FOL axioms (strings) to search for concepts.
    :param  left_side_axioms_column (str): Column name for the concepts.
    :return pd.DataFrame: DataFrame with columns 'concept', 'axioms_with_concepts', and 'matching_axioms_count',
                      where each row has a concept, a list of matching axioms from the input axiom_list,
                      and the count of matching axioms.
    """

    df = df.dropna(subset=[left_side_axioms_column])

    concepts = []
    axioms_with_concepts = []
    matching_axioms_count = []

    for _, row in df.iterrows():
        concept = row[left_side_axioms_column]

        matching_axioms = []

        for axiom_str in axiom_list:
            if f"{concept}(x,y)" in axiom_str:
                matching_axioms.append(axiom_str)


        concepts.append(concept)
        axioms_with_concepts.append(matching_axioms)
        matching_axioms_count.append(len(matching_axioms))


    result_df = pd.DataFrame({
        left_side_axioms_column: concepts,
        axioms_with_concepts_column_name: axioms_with_concepts,
        'matching_' + axioms_with_concepts_column_name + '_count': matching_axioms_count
    })


    df[left_side_axioms_column] = df[left_side_axioms_column].astype(str)
    result_df[left_side_axioms_column] = result_df[left_side_axioms_column].astype(str)
    df_merged = df.merge(result_df, on=left_side_axioms_column, how='left')

    return df_merged


def check_equivalence_fol_axioms_for_predicates(df, axiom_list, axioms_with_concepts_column_name, left_side_axioms_column='concept'):
    """
    Generates a DataFrame where each concept is associated with matching equivalence axioms from
    the input axiom_list that contain the concept itself, along with a count of the matching axioms.

    :param df (pd.DataFrame): DataFrame with a column for concepts.
    :param axiom_list (list): List of FOL axioms (strings) to search for equivalences.
    :param axioms_with_concepts_column_name (str): Column name for storing matching axioms.
    :param left_side_axioms_column (str): Column name for the concepts.
    :return pd.DataFrame: DataFrame with columns 'concept', 'axioms_with_concepts', and 'matching_axioms_count',
                      where each row has a concept, a list of matching equivalence axioms from the input axiom_list,
                      and the count of matching axioms.
    """

    df = df.dropna(subset=[left_side_axioms_column])

    concepts = []
    axioms_with_concepts = []
    matching_axioms_count = []

    for _, row in df.iterrows():
        concept = row[left_side_axioms_column]

        matching_axioms = []

        for axiom_str in axiom_list:
            if f"{get_concept_name(concept)}(x, y) ↔" in axiom_str or f"↔ {get_concept_name(concept)}(x, y)" in axiom_str:
                matching_axioms.append(axiom_str)

        concepts.append(concept)
        axioms_with_concepts.append(matching_axioms)
        matching_axioms_count.append(len(matching_axioms))

    result_df = pd.DataFrame({
        left_side_axioms_column: concepts,
        axioms_with_concepts_column_name: axioms_with_concepts,
        'matching_' + axioms_with_concepts_column_name + '_count': matching_axioms_count
    })

    df[left_side_axioms_column] = df[left_side_axioms_column].astype(str)
    result_df[left_side_axioms_column] = result_df[left_side_axioms_column].astype(str)
    df_merged = df.merge(result_df, on=left_side_axioms_column, how='left')

    return df_merged
