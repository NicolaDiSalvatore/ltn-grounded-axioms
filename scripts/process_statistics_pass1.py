"""Pass 1: Generate frequency-ranked concept lists and intermediate data (Step 3).

This script computes frequency statistics for aligned VG concepts and generates:
  - aligned_unique_objects3.joblib / aligned_unique_predicates3.joblib / aligned_unique_attributes3.joblib
  - aligned_unique_objects_and_attributes3.joblib
  - 50_general_objects_and_attributes.joblib / 30_general_predicates.joblib
  - aligned_relationships2.joblib / aligned_objects2.joblib / aligned_attributes2.joblib
  - aligned_objects_and_attributes.joblib
  - general_hypernyms_count.joblib (extracted from ConceptNet assertions.db)
"""

import logging
import sqlite3
import joblib
import pandas as pd
from collections import Counter

from pathlib import Path

logger = logging.getLogger("scripts.process_statistics_pass1")


# ── helpers (extracted for testability) ──────────────────────────────────────


def merge_aligned_with_unique(aligned_df, unique_df, drop_cols):
    """Merge aligned (many-to-one) onto unique synsets.

    Converts synsets to tuple for the merge key, drops *drop_cols* from
    *aligned_df*, and left-joins on ``synsets``.
    """
    unique_df = unique_df.copy()
    aligned_df = aligned_df.copy()
    aligned_df["synsets"] = aligned_df["synsets"].apply(tuple)
    unique_df["synsets"] = unique_df["synsets"].apply(tuple)
    aligned_df = aligned_df.drop(drop_cols, axis=1)
    aligned_df = aligned_df.merge(unique_df, on="synsets", how="left")
    return aligned_df


def compute_concept_frequency(df, concept_col="concept", freq_col="Frequency"):
    """Return a frequency DataFrame for non-NaN concepts, sorted descending."""
    counts = Counter(x for x in df[concept_col] if pd.notna(x))
    freq_df = pd.DataFrame(counts.items(), columns=[concept_col, freq_col])
    freq_df = freq_df.sort_values(by=freq_col, ascending=False).reset_index(drop=True)
    return freq_df


def merge_frequency_into(
    aligned_df, unique_df, freq_df, concept_col="concept", fillna_freq=False
):
    """Merge frequency into *aligned_df* and *unique_df*.

    Restores synsets to list form after merge.  If *fillna_freq* is True the
    ``Frequency`` column is filled with 0 and cast to int (used for predicates).
    """
    aligned_df = aligned_df.copy()
    unique_df = unique_df.copy()
    aligned_df = aligned_df.merge(freq_df, on=concept_col, how="left")
    unique_df = unique_df.merge(freq_df, on=concept_col, how="left")
    unique_df["synsets"] = unique_df["synsets"].apply(list)
    aligned_df["synsets"] = aligned_df["synsets"].apply(list)
    if fillna_freq:
        unique_df["Frequency"] = unique_df["Frequency"].fillna(0).astype("int64")  # int is int32 on Windows
    return aligned_df, unique_df


def build_unique_objects_and_attributes(unique_objects, unique_attributes):
    """Merge aligned unique objects + attributes by concept.

    Drops synsets, concatenates, groups by (concept, similarity, top_5_*),
    sums frequencies, drops duplicate concepts, and sorts descending.
    """
    objects = unique_objects.drop("synsets", axis=1).drop_duplicates(subset=["concept"])
    attributes = unique_attributes.drop("synsets", axis=1).drop_duplicates(
        subset=["concept"]
    )

    merged = pd.concat([objects, attributes], ignore_index=True)
    merged["top_5_concepts"] = merged["top_5_concepts"].apply(tuple)
    merged["top_5_similarities"] = merged["top_5_similarities"].apply(tuple)
    merged = merged.groupby(
        ["concept", "similarity", "top_5_concepts", "top_5_similarities"],
        as_index=False,
    )["Frequency"].sum()
    merged = merged.drop_duplicates(subset=["concept"])
    merged = merged.sort_values(by="Frequency", ascending=False).reset_index(drop=True)
    merged["top_5_concepts"] = merged["top_5_concepts"].apply(list)
    merged["top_5_similarities"] = merged["top_5_similarities"].apply(list)
    return merged


def build_objects_and_attributes_by_image(aligned_objects, aligned_attributes):
    """Concatenate aligned objects + attributes row-wise.

    Drops auxiliary columns, converts list-typed columns to tuple for
    deduplication, drops NaN concepts, selects a fixed column set, and
    restores synsets to list.
    """
    merged = pd.concat([aligned_objects, aligned_attributes], axis=0)
    merged = merged.drop(columns=["index", "merged_object_ids"], errors="ignore")
    cols_to_tuple = ["synsets", "names", "top_5_similarities", "top_5_concepts"]
    for col in cols_to_tuple:
        if col in merged.columns:
            merged[col] = merged[col].apply(
                lambda x: tuple(x) if isinstance(x, (list, tuple, str)) else (x,)
            )
    merged = merged.dropna(subset=["concept"]).reset_index(drop=True)
    merged = merged[
        ["object_id", "synsets", "h", "w", "x", "y", "concept", "similarity"]
    ].drop_duplicates()
    merged["synsets"] = merged["synsets"].apply(
        lambda x: list(x) if isinstance(x, (list, tuple, str)) else [x]
    )
    return merged


def extract_general_hypernyms(db_path, chunk_size=100000):
    """Query ConceptNet assertions.db for English /r/IsA hypernyms.

    Returns a DataFrame with a single ``Hypernyms`` column, or None if the
    database does not exist.
    """
    if not Path(db_path).exists():
        return None

    hypernyms = set()
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute("SELECT MIN(rowid), MAX(rowid) FROM conceptnet")
    min_rid, max_rid = cur.fetchone()
    if min_rid is None or max_rid is None:
        cur.close()
        conn.close()
        return pd.DataFrame(columns=["Hypernyms"])
    lower = min_rid
    while lower <= max_rid:
        upper = lower + chunk_size
        cur.execute(
            "SELECT end, relation FROM conceptnet WHERE rowid BETWEEN ? AND ?",
            (lower, upper),
        )
        for end, relation in cur.fetchall():
            if relation == "/r/IsA" and end.startswith("/c/en/"):
                hypernyms.add(end)
        lower = upper + 1
    cur.close()
    conn.close()

    def _is_clean_hypernym(concept_uri):
        name = concept_uri.split('/')[-1]
        if name.isdigit():
            return False
        if name.count('_') >= 3:
            return False
        return True

    hypernyms = {h for h in hypernyms if _is_clean_hypernym(h)}
    return pd.DataFrame(sorted(hypernyms), columns=["Hypernyms"])


# ── main pipeline ────────────────────────────────────────────────────────────


def main():

    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"

    # ── 1. Predicates ──────────────────────────────────────────────────────────
    aligned_predicates = joblib.load(data_dir / "aligned_relationships.joblib")
    aligned_unique_predicates = joblib.load(
        data_dir / "aligned_unique_predicates2.joblib"
    )

    aligned_predicates = merge_aligned_with_unique(
        aligned_predicates,
        aligned_unique_predicates,
        drop_cols=["top_5_concepts", "top_5_similarities"],
    )
    predicates_freq_df = compute_concept_frequency(aligned_predicates)
    aligned_predicates, aligned_unique_predicates = merge_frequency_into(
        aligned_predicates,
        aligned_unique_predicates,
        predicates_freq_df,
        fillna_freq=True,
    )
    general_predicates = predicates_freq_df.head(30)

    joblib.dump(
        aligned_unique_predicates, data_dir / "aligned_unique_predicates3.joblib"
    )
    joblib.dump(aligned_predicates, data_dir / "aligned_relationships2.joblib")
    joblib.dump(general_predicates, data_dir / "30_general_predicates.joblib")
    logger.info("Predicate frequency stats saved.")

    # ── 2. Objects ─────────────────────────────────────────────────────────────
    aligned_objects = joblib.load(data_dir / "aligned_objects.joblib")
    aligned_unique_objects = joblib.load(data_dir / "aligned_unique_objects2.joblib")

    aligned_objects = merge_aligned_with_unique(
        aligned_objects,
        aligned_unique_objects,
        drop_cols=["most_similar_concept", "similarity"],
    )
    objects_freq_df = compute_concept_frequency(aligned_objects)
    aligned_objects, aligned_unique_objects = merge_frequency_into(
        aligned_objects, aligned_unique_objects, objects_freq_df
    )

    joblib.dump(aligned_unique_objects, data_dir / "aligned_unique_objects3.joblib")
    joblib.dump(aligned_objects, data_dir / "aligned_objects2.joblib")
    logger.info("Object frequency stats saved.")

    # ── 3. Attributes ──────────────────────────────────────────────────────────
    aligned_attributes = joblib.load(data_dir / "aligned_attributes.joblib")
    aligned_unique_attributes = joblib.load(
        data_dir / "aligned_unique_attributes2.joblib"
    )

    aligned_attributes = merge_aligned_with_unique(
        aligned_attributes,
        aligned_unique_attributes,
        drop_cols=["most_similar_concept", "similarity"],
    )
    attributes_freq_df = compute_concept_frequency(aligned_attributes)
    aligned_attributes, aligned_unique_attributes = merge_frequency_into(
        aligned_attributes, aligned_unique_attributes, attributes_freq_df
    )

    joblib.dump(
        aligned_unique_attributes, data_dir / "aligned_unique_attributes3.joblib"
    )
    joblib.dump(aligned_attributes, data_dir / "aligned_attributes2.joblib")
    logger.info("Attribute frequency stats saved.")

    # ── 4. Objects + Attributes (by concept) ───────────────────────────────────
    aligned_unique_objects_and_attributes = build_unique_objects_and_attributes(
        aligned_unique_objects, aligned_unique_attributes
    )

    joblib.dump(
        aligned_unique_objects_and_attributes,
        data_dir / "aligned_unique_objects_and_attributes3.joblib",
    )
    joblib.dump(
        aligned_unique_objects_and_attributes.head(50),
        data_dir / "50_general_objects_and_attributes.joblib",
    )
    logger.info("Merged objects+attributes by concept saved.")

    # ── 5. Objects + Attributes (by image) ─────────────────────────────────────
    aligned_objects = joblib.load(data_dir / "aligned_objects2.joblib")
    aligned_attributes = joblib.load(data_dir / "aligned_attributes2.joblib")

    aligned_objects_and_attributes = build_objects_and_attributes_by_image(
        aligned_objects, aligned_attributes
    )

    joblib.dump(
        aligned_objects_and_attributes,
        data_dir / "aligned_objects_and_attributes.joblib",
    )
    logger.info("Merged objects+attributes by image saved.")

    # ── 6. General hypernyms from ConceptNet ───────────────────────────────────
    db_path = data_dir / "assertions.db"
    general_hypernyms_count = extract_general_hypernyms(db_path)
    if general_hypernyms_count is not None:
        joblib.dump(
            general_hypernyms_count, data_dir / "general_hypernyms_count.joblib"
        )
        logger.info(
            f"Extracted {len(general_hypernyms_count)} unique general hypernyms."
        )
    else:
        logger.warning(
            f"assertions.db not found at {db_path}, skipping general hypernyms extraction."
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    main()
