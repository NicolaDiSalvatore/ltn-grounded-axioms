import logging
import joblib
import numpy as np
from nltk.corpus import wordnet as wn
import spacy
import re
from functools import lru_cache
from nltk.corpus import words

logger = logging.getLogger(__name__)
nlp = spacy.load("en_core_web_sm")

_WORDS_SET = set(w.lower() for w in words.words())


@lru_cache(maxsize=None)
def _get_pos(lemma):
    return nlp(lemma)[0].pos_


def load_numberbatch(file_path):
    """
    Load the Numberbatch (english) embeddings (assuming the embeddings are saved as a joblib file)
    :param file_path: file_path pointing the embeddings file
    :return: dictionary with all the (english) embeddings
    """
    embeddings = joblib.load(file_path)

    # The stored key format depends on the source. If keys are plain words,
    # wrap them with /c/en/ URI prefix so downstream lookups (which use
    # /c/en/{lemma}) always find a match.
    sample_key = next(iter(embeddings), None)
    if sample_key is not None and not sample_key.startswith('/c/'):
        english_embeddings = {}
        for key, value in embeddings.items():
            english_embeddings[f'/c/en/{key}'] = value
    else:
        english_embeddings = {key: value for key, value in embeddings.items() if key.startswith('/c/en/')}
    return english_embeddings


def format_concept(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    elif not value.startswith('/c/en/'):
        return f'/c/en/{value}'
    else:
        return value


def get_synset_embedding(synsets, embeddings_dict):
    """
    Function to get the synsets embedding
    :param synsets: synsets among which I should calculate the embedding
    :param embeddings_dict: dictionary containing the embeddings
    :return: the embedding calculated considering all the synsets
    """
    vectors = []
    for synset_name in synsets:
        try:
            synset = wn.synset(synset_name)
            lemmas = synset.lemma_names()
            for lemma in lemmas:   
                lemma_key = f'/c/en/{lemma.lower()}'
                if lemma_key in embeddings_dict:
                    vectors.append(embeddings_dict[lemma_key])
        except Exception:
            pass

    if vectors:
        return np.mean(vectors, axis=0)  # Return the average vector
    else:
        return None


def find_most_similar_batch(synset_embedding, vectors, batch_size=10000):
    """
    Function to find the most similar concept using batch processing
    :param synset_embedding: the embedding of the synset
    :param vectors: list containing all the embedding vectors
    :param batch_size: size of the batches used to process the 'vectors'
    :return: the index of the most similar vector and its similarity with respect to the 'synset_embedding'
    """
    if synset_embedding is None:
        return None, 0.0

    synset_embedding = synset_embedding / np.linalg.norm(synset_embedding)

    max_similarity = -1
    best_concept_idx = None

    num_batches = (len(vectors) + batch_size - 1) // batch_size

    for i in range(num_batches):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, len(vectors))
        batch = vectors[start_idx:end_idx]
        similarities = np.dot(batch, synset_embedding)

        batch_max_idx = np.argmax(similarities)
        batch_max_similarity = similarities[batch_max_idx]

        if batch_max_similarity > max_similarity:
            max_similarity = batch_max_similarity
            best_concept_idx = start_idx + batch_max_idx

    return best_concept_idx, max_similarity


def find_most_similar_hybrid(synset_embedding, vectors, embeddings_dict, concepts, synsets, batch_size=10000):
    """
    Function to find the most similar concept in ConceptNet with respect to the 'synset_embedding'
    :param synset_embedding: the embedding of the synset
    :param vectors: list containing the embedding vectors
    :param embeddings_dict: the dictionary containing embeddings for ConceptNet concepts
    :param concepts: list of ConceptNet concept names
    :param synsets: list of synset names (without part-of-speech tags)
    :param batch_size: size of the batches
    :return: the most similar concept and its similarity with respect to the synset
    """
    if synset_embedding is None:
        return None, 0.0

    best_concept = None
    max_similarity = -1

    # Check similarity with lemmas and synset name
    synset_norm = synset_embedding / np.linalg.norm(synset_embedding)
    for synset_name in synsets:
        lemma_stem = synset_name.split(".")[0].lower()
        lemma_key = f'/c/en/{lemma_stem}'
        if lemma_key in embeddings_dict:
            lemma_embedding = embeddings_dict[lemma_key]
            lemma_norm = lemma_embedding / (np.linalg.norm(lemma_embedding) + 1e-10)
            similarity = float(np.dot(synset_norm, lemma_norm))
            if similarity > max_similarity:
                best_concept = lemma_key
                max_similarity = similarity

    # If no high similarity match, fallback to searching the full batch
    if max_similarity <= 0.9:
        best_concept_idx, max_similarity = find_most_similar_batch(synset_embedding, vectors, batch_size)
        if best_concept_idx is not None:
            best_concept = concepts[best_concept_idx]

    return best_concept, max_similarity


def find_similar_concepts_in_dataframe(df, embeddings_dict, vectors, concepts):
    """
        Function to find the most similar ConceptNet concept for a DataFrame of WordNet synsets.

        :param df: DataFrame containing a column 'synsets' with lists of WordNet synsets.
        :param embeddings_dict: Dictionary containing Numberbatch embeddings ({concept: embedding}).
        :param vectors: List of all concept embeddings used for batch similarity search.
        :param concepts: List of ConceptNet concept names corresponding to 'vectors'.
        :return: The updated DataFrame with new columns 'most_similar_concept' and 'similarity'.
    """
    df['most_similar_concept'] = None
    df['similarity'] = 0.0

    unique_keys = set()
    for synsets in df['synsets']:
        if isinstance(synsets, list) and len(synsets) > 0:
            unique_keys.add(tuple(sorted(synsets)))

    synset_cache = {}
    for synset_key in unique_keys:
        synset_list = list(synset_key)
        synset_embedding = get_synset_embedding(synset_list, embeddings_dict)
        best_concept, similarity = find_most_similar_hybrid(
            synset_embedding, vectors, embeddings_dict, concepts, synset_list
        )
        synset_cache[synset_key] = (best_concept, similarity)

    def lookup(synsets):
        if isinstance(synsets, list) and len(synsets) > 0:
            result = synset_cache.get(tuple(sorted(synsets)))
            if result is not None:
                return result
        return None, 0.0

    results = df['synsets'].apply(lookup)
    df['most_similar_concept'] = [r[0] for r in results]
    df['similarity'] = [r[1] for r in results]

    return df


def get_synset_embedding_with_pos(synsets, embeddings_dict):
    """
    Computes the average embedding vector for a given list of synsets
    and determines the part-of-speech (POS) of the first valid lemma.

    :param synsets: List of WordNet synset names (strings).
    :param embeddings_dict: Dictionary mapping lemma keys to their embedding vectors.
    :return: Tuple containing the average embedding vector and the POS tag of the first valid lemma.
    """
    vectors = []
    synsets_pos = None

    for synset_name in synsets:
        logger.debug(f"Processing synset: {synset_name}")
        try:
            synset = wn.synset(synset_name)
            lemmas = synset.lemma_names()
            for lemma in lemmas:
                lemma_key = f'/c/en/{lemma.lower()}'

                if lemma_key in embeddings_dict:
                    vectors.append(embeddings_dict[lemma_key])
                    if synsets_pos is None:
                        synsets_pos = _get_pos(lemma)
                else:
                    logger.debug(f"Missing embedding for {lemma_key}")

        except Exception as e:
            logger.debug(f"Error processing synset {synset_name}: {e}")

    if vectors:
        return np.mean(vectors, axis=0), synsets_pos
    else:
        logger.debug("No valid vectors found.")
        return None, None


@lru_cache(maxsize=None)
def is_valid_concept(concept):

    """
    Function to check if a concept is valid or not.
    :param concept: The concept to be validated, expected to be a string.
    :return: A boolean indicating whether the concept is valid.
    """
    # Check if the concept contains only alphabetic characters
    if not re.match(r'^[a-zA-Z]+$', concept):
        return False

    # Check if the concept is in the list of English words
    if concept.lower() not in _WORDS_SET:
        return False

    # Use spaCy to check if the concept is a named entity
    doc = nlp(concept)
    for token in doc:
        if token.ent_type_ != "":  # Exclude named entities
            return False

    return True

def find_top_5_similar_batch(synset_embedding, vectors, concepts, synset_pos, batch_size=10000):
    """
    Function to find the top 5 concepts similar to a given synset embedding from a batch of vectors.

    :param synset_embedding: The embedding of the synset to compare against, expected to be a numpy array.
    :param vectors: A list or array of concept embeddings to compare with the synset embedding.
    :param concepts: A list of concept identifiers corresponding to the vectors.
    :param synset_pos: The part of speech (POS) tag of the synset to filter concepts by.
    :param batch_size: The size of batches to process at a time, default is 10,000.
    :return: A tuple containing a list of the top 5 concept identifiers and their corresponding similarity scores.
    """
    if synset_embedding is None:
        return [], []

    synset_embedding = synset_embedding / np.linalg.norm(synset_embedding)

    # Rank the WHOLE vocabulary. (The old version stopped after the first
    # batch that yielded 20 valid concepts, i.e. it only ever searched the
    # first 10,000 entries of the alphabetical vocabulary.) Similarities are
    # computed batch-wise to bound temporary memory, then ranked globally.
    if len(vectors) == 0:
        return [], []
    similarities = np.empty(len(vectors), dtype=np.float32)
    for start_idx in range(0, len(vectors), batch_size):
        batch = vectors[start_idx:start_idx + batch_size]
        similarities[start_idx:start_idx + len(batch)] = np.dot(batch, synset_embedding)

    # Collect the 20 most similar valid concepts regardless of POS. Most top
    # candidates are valid, so look at the best 200 first and widen only if needed.
    top_20_concepts = []
    seen = 0
    n_candidates = min(200, len(similarities))
    while len(top_20_concepts) < 20 and seen < len(similarities):
        top_idx = np.argpartition(-similarities, n_candidates - 1)[:n_candidates]
        top_idx = top_idx[np.argsort(-similarities[top_idx], kind="stable")]
        for idx in top_idx[seen:]:
            # Apply filtering to exclude strange concepts
            if is_valid_concept(concepts[idx].split('/')[-1]):
                top_20_concepts.append((int(idx), float(similarities[idx])))
                if len(top_20_concepts) >= 20:
                    break
        seen = n_candidates
        n_candidates = min(n_candidates * 10, len(similarities))

    # Now that we have the top 20, filter them by POS
    matching_pos_concepts = [(idx, sim) for idx, sim in top_20_concepts if synset_pos is not None and _get_pos(concepts[idx].split('/')[-1]) == synset_pos]

    # If there are fewer than 5 matching POS concepts, fill with other top concepts
    if len(matching_pos_concepts) < 5:
        remaining_slots = 5 - len(matching_pos_concepts)
        # Fill the rest with the top concepts (regardless of POS), avoiding duplicates
        for idx, sim in top_20_concepts:
            if len(matching_pos_concepts) >= 5:
                break
            if (idx, sim) not in matching_pos_concepts:
                matching_pos_concepts.append((idx, sim))

    # Sort the final concepts by similarity and ensure exactly 5 concepts
    top_5_concepts = sorted(matching_pos_concepts, key=lambda x: x[1], reverse=True)[:5]

    return [concepts[idx] for idx, sim in top_5_concepts], [sim for idx, sim in top_5_concepts]


def find_top_5_similar_hybrid(synset_embedding, vectors, embeddings_dict, concepts, synsets, synsets_pos, batch_size=10000):
    """
    Finds the top 5 concepts most similar to a given synset embedding by combining direct lookup in an embeddings dictionary
    and a batch-based search through a list of vectors.

    :param synset_embedding: The embedding of the synset to compare against.
    :param vectors: A list of vectors representing concept embeddings.
    :param embeddings_dict: A dictionary mapping concept names to their embeddings.
    :param concepts: A list of concept names corresponding to the vectors.
    :param synsets: A list of synset names to check for direct similarity.
    :param synsets_pos: The part of speech for the synsets, used in batch search.
    :param batch_size: The size of batches to process at a time in the batch search.
    :return: A tuple containing a list of the top 5 concept names and their corresponding similarity scores.
    """
    if synset_embedding is None:
        return [], []

    # Direct lemma matches (the synset's own word in ConceptNet)
    lemma_matches = {}
    synset_norm = synset_embedding / np.linalg.norm(synset_embedding)
    for synset_name in synsets:
        lemma_key = f'/c/en/{synset_name.split(".")[0].lower()}'
        if lemma_key in embeddings_dict:
            lemma_embedding = embeddings_dict[lemma_key]
            lemma_norm = lemma_embedding / (np.linalg.norm(lemma_embedding) + 1e-10)
            lemma_matches[lemma_key] = float(np.dot(synset_norm, lemma_norm))
        else:
            logger.debug(f"Missing embedding for {lemma_key}")

    # Lemma matches rank first: a lexical match is the alignment, whereas a
    # near-synonym that merely embeds closer (in -> inward, make -> piss) is
    # not. Whole-vocabulary search results fill the remaining slots and are
    # the fallback when no lemma exists in ConceptNet.
    top_concepts = sorted(lemma_matches.items(), key=lambda x: x[1], reverse=True)[:5]
    if len(top_concepts) < 5:
        top_batch_concepts, top_batch_similarities = find_top_5_similar_batch(
            synset_embedding, vectors, concepts, synsets_pos, batch_size)
        for c, s in zip(top_batch_concepts, top_batch_similarities):
            if c not in lemma_matches:
                top_concepts.append((c, s))
                if len(top_concepts) >= 5:
                    break

    return [c[0] for c in top_concepts], [c[1] for c in top_concepts]

def find_top_5_similar_concepts_in_dataframe(df, embeddings_dict, vectors, concepts):
    """
    Finds the top 5 similar concepts for each row in a DataFrame based on synset embeddings and updates the DataFrame
    with these concepts and their similarity scores.

    :param df: A pandas DataFrame containing a column 'synsets' with synset information for each row.
    :param embeddings_dict: A dictionary mapping concept names to their embeddings.
    :param vectors: A list of vectors representing concept embeddings.
    :param concepts: A list of concept names corresponding to the vectors.
    :return: The updated DataFrame with two new columns: 'top_5_concepts' and 'top_5_similarities'.
    """
    df['top_5_concepts'] = None
    df['top_5_similarities'] = None

    unique_keys = set()
    for synsets in df['synsets']:
        if isinstance(synsets, list) and len(synsets) > 0:
            unique_keys.add(tuple(sorted(synsets)))

    synset_cache = {}
    for synset_key in unique_keys:
        synset_list = list(synset_key)
        synset_embedding, synsets_pos = get_synset_embedding_with_pos(synset_list, embeddings_dict)
        top_5_concepts, top_5_similarities = find_top_5_similar_hybrid(
            synset_embedding, vectors, embeddings_dict, concepts, synset_list, synsets_pos
        )
        synset_cache[synset_key] = (top_5_concepts, top_5_similarities)

    def lookup(synsets):
        if isinstance(synsets, list) and len(synsets) > 0:
            result = synset_cache.get(tuple(sorted(synsets)))
            if result is not None:
                return result
        return None, None

    results = df['synsets'].apply(lookup)
    df['top_5_concepts'] = [r[0] for r in results]
    df['top_5_similarities'] = [r[1] for r in results]

    return df



