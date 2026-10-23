"""Pass 1: Generate frequency-ranked concept lists and intermediate data (Step 3).

This script computes frequency statistics for aligned VG concepts and generates:
  - aligned_unique_objects3.joblib / aligned_unique_predicates3.joblib / aligned_unique_attributes3.joblib
  - aligned_unique_objects_and_attributes3.joblib
  - 50_general_objects_and_attributes.joblib / 30_general_predicates.joblib
  - aligned_relationships2.joblib / aligned_objects2.joblib / aligned_attributes2.joblib
  - aligned_objects_and_attributes.joblib
"""

import logging
import joblib
import pandas as pd
from collections import Counter
from src.statistics_generation import load_joblib_file
from pathlib import Path

logger = logging.getLogger("scripts.process_statistics_pass1")



def main():
    # ============================================================
    # Predicate frequency -> aligned_unique_predicates3,
    #                       aligned_relationships2,
    #                       30_general_predicates
    # ============================================================

    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"

    aligned_predicates = load_joblib_file(data_dir / "aligned_relationships.joblib")
    aligned_unique_predicates = joblib.load(data_dir / "aligned_unique_predicates2.joblib")

    aligned_unique_predicates["synsets"] = aligned_unique_predicates["synsets"].apply(tuple)
    aligned_predicates["synsets"] = aligned_predicates["synsets"].apply(tuple)
    aligned_unique_predicates["concept"] = aligned_unique_predicates["top_5_concepts"].apply(
        lambda x: x[0] if x else None
    )
    aligned_unique_predicates["similarity"] = aligned_unique_predicates["top_5_similarities"].apply(
        lambda x: x[0] if x else None
    )
    aligned_predicates = aligned_predicates.drop(["top_5_concepts", "top_5_similarities"], axis=1)
    aligned_predicates = aligned_predicates.merge(aligned_unique_predicates, on="synsets", how="left")

    concept_counts = Counter(aligned_predicates["concept"])
    concept_freq_df = pd.DataFrame(concept_counts.items(), columns=["concept", "Frequency"])
    concept_freq_df = concept_freq_df.dropna(subset=["concept"])
    predicates_freq_df = concept_freq_df.sort_values(by="Frequency", ascending=False)
    aligned_predicates = aligned_predicates.merge(predicates_freq_df, on="concept", how="left")
    aligned_unique_predicates = aligned_unique_predicates.merge(predicates_freq_df, on="concept", how="left")
    aligned_unique_predicates["synsets"] = aligned_unique_predicates["synsets"].apply(list)
    aligned_unique_predicates["Frequency"] = aligned_unique_predicates["Frequency"].fillna(0).astype(int)
    aligned_predicates["synsets"] = aligned_predicates["synsets"].apply(list)
    general_predicates = predicates_freq_df.head(30)

    joblib.dump(aligned_unique_predicates, data_dir / "aligned_unique_predicates3.joblib")
    joblib.dump(aligned_predicates, data_dir / "aligned_relationships2.joblib")
    joblib.dump(general_predicates, data_dir / "30_general_predicates.joblib")
    logger.info("Predicate frequency stats saved.")

    # ============================================================
    # Object frequency -> aligned_unique_objects3,
    #                     aligned_objects2
    # ============================================================
    aligned_objects = load_joblib_file(data_dir / "aligned_objects.joblib")
    aligned_unique_objects = joblib.load(data_dir / "aligned_unique_objects2.joblib")

    aligned_unique_objects["synsets"] = aligned_unique_objects["synsets"].apply(tuple)
    aligned_objects["synsets"] = aligned_objects["synsets"].apply(tuple)
    aligned_unique_objects["concept"] = aligned_unique_objects["top_5_concepts"].apply(
        lambda x: x[0] if x else None
    )
    aligned_unique_objects["similarity"] = aligned_unique_objects["top_5_similarities"].apply(
        lambda x: x[0] if x else None
    )
    aligned_objects = aligned_objects.drop(["most_similar_concept", "similarity"], axis=1)
    aligned_objects = aligned_objects.merge(aligned_unique_objects, on="synsets", how="left")

    concept_counts = Counter(aligned_objects["concept"])
    concept_freq_df = pd.DataFrame(concept_counts.items(), columns=["concept", "Frequency"])
    concept_freq_df = concept_freq_df.dropna(subset=["concept"])
    concept_freq_df = concept_freq_df.sort_values(by="Frequency", ascending=False).reset_index(drop=True)
    aligned_objects = aligned_objects.merge(concept_freq_df, on="concept", how="left")
    aligned_unique_objects = aligned_unique_objects.merge(concept_freq_df, on="concept", how="left")
    aligned_unique_objects["synsets"] = aligned_unique_objects["synsets"].apply(list)
    aligned_objects["synsets"] = aligned_objects["synsets"].apply(list)

    joblib.dump(aligned_unique_objects, data_dir / "aligned_unique_objects3.joblib")
    joblib.dump(aligned_objects, data_dir / "aligned_objects2.joblib")
    logger.info("Object frequency stats saved.")

    # ============================================================
    # Attribute frequency -> aligned_unique_attributes3,
    #                        aligned_attributes2
    # ============================================================
    aligned_attributes = load_joblib_file(data_dir / "aligned_attributes.joblib")
    aligned_unique_attributes = joblib.load(data_dir / "aligned_unique_attributes2.joblib")

    aligned_unique_attributes["synsets"] = aligned_unique_attributes["synsets"].apply(tuple)
    aligned_attributes["synsets"] = aligned_attributes["synsets"].apply(tuple)
    aligned_unique_attributes["concept"] = aligned_unique_attributes["top_5_concepts"].apply(
        lambda x: x[0] if x else None
    )
    aligned_unique_attributes["similarity"] = aligned_unique_attributes["top_5_similarities"].apply(
        lambda x: x[0] if x else None
    )
    aligned_attributes = aligned_attributes.drop(["most_similar_concept", "similarity"], axis=1)
    aligned_attributes = aligned_attributes.merge(aligned_unique_attributes, on="synsets", how="left")

    concept_counts = Counter(aligned_attributes["concept"])
    concept_freq_df = pd.DataFrame(concept_counts.items(), columns=["concept", "Frequency"])
    concept_freq_df = concept_freq_df.dropna(subset=["concept"])
    concept_freq_df = concept_freq_df.sort_values(by="Frequency", ascending=False).reset_index(drop=True)
    aligned_attributes = aligned_attributes.merge(concept_freq_df, on="concept", how="left")
    aligned_unique_attributes = aligned_unique_attributes.merge(concept_freq_df, on="concept", how="left")
    aligned_unique_attributes["synsets"] = aligned_unique_attributes["synsets"].apply(list)
    aligned_attributes["synsets"] = aligned_attributes["synsets"].apply(list)

    joblib.dump(aligned_unique_attributes, data_dir / "aligned_unique_attributes3.joblib")
    joblib.dump(aligned_attributes, data_dir / "aligned_attributes2.joblib")
    logger.info("Attribute frequency stats saved.")

    # ============================================================
    # Merge objects+attributes by concept
    #   -> aligned_unique_objects_and_attributes3
    #   -> 50_general_objects_and_attributes
    # ============================================================
    aligned_unique_objects = joblib.load(data_dir / "aligned_unique_objects3.joblib")
    aligned_unique_predicates = joblib.load(data_dir / "aligned_unique_predicates3.joblib")
    aligned_unique_attributes = joblib.load(data_dir / "aligned_unique_attributes3.joblib")

    aligned_unique_objects = aligned_unique_objects.drop("synsets", axis=1).drop_duplicates(subset=["concept"])
    aligned_unique_attributes = aligned_unique_attributes.drop("synsets", axis=1).drop_duplicates(
        subset=["concept"]
    )

    aligned_unique_objects_and_attributes = pd.concat(
        [aligned_unique_objects, aligned_unique_attributes], ignore_index=True
    )
    aligned_unique_objects_and_attributes["top_5_concepts"] = aligned_unique_objects_and_attributes[
        "top_5_concepts"
    ].apply(tuple)
    aligned_unique_objects_and_attributes["top_5_similarities"] = aligned_unique_objects_and_attributes[
        "top_5_similarities"
    ].apply(tuple)
    aligned_unique_objects_and_attributes = (
        aligned_unique_objects_and_attributes.groupby(
            ["concept", "similarity", "top_5_concepts", "top_5_similarities"], as_index=False
        )["Frequency"]
        .sum()
    )
    aligned_unique_objects_and_attributes = aligned_unique_objects_and_attributes.drop_duplicates(
        subset=["concept"]
    )
    aligned_unique_objects_and_attributes = aligned_unique_objects_and_attributes.sort_values(
        by="Frequency", ascending=False
    ).reset_index(drop=True)
    aligned_unique_objects_and_attributes["top_5_concepts"] = aligned_unique_objects_and_attributes[
        "top_5_concepts"
    ].apply(list)
    aligned_unique_objects_and_attributes["top_5_similarities"] = aligned_unique_objects_and_attributes[
        "top_5_similarities"
    ].apply(list)

    joblib.dump(aligned_unique_objects_and_attributes, data_dir / "aligned_unique_objects_and_attributes3.joblib")
    joblib.dump(
        aligned_unique_objects_and_attributes.head(50), data_dir / "50_general_objects_and_attributes.joblib"
    )
    logger.info("Merged objects+attributes by concept saved.")

    # ============================================================
    # Merge aligned objects+attributes by image/bbox
    #   -> aligned_objects_and_attributes
    # ============================================================
    aligned_objects = joblib.load(data_dir / "aligned_objects2.joblib")
    aligned_attributes = joblib.load(data_dir / "aligned_attributes2.joblib")

    aligned_objects_and_attributes = pd.concat([aligned_objects, aligned_attributes], axis=0)
    aligned_objects_and_attributes = aligned_objects_and_attributes.drop(
        columns=["index", "merged_object_ids"], errors="ignore"
    )
    cols_to_tuple = ["synsets", "names", "top_5_similarities", "top_5_concepts"]
    for col in cols_to_tuple:
        aligned_objects_and_attributes[col] = aligned_objects_and_attributes[col].apply(
            lambda x: tuple(x) if isinstance(x, (list, tuple, str)) else (x,)
        )

    aligned_objects_and_attributes = aligned_objects_and_attributes.dropna(
        subset=["concept"]
    ).reset_index(drop=True)
    aligned_objects_and_attributes = aligned_objects_and_attributes[
        ["image_id", "object_id", "synsets", "h", "w", "y", "x", "concept", "similarity"]
    ].drop_duplicates()
    aligned_objects_and_attributes["synsets"] = aligned_objects_and_attributes["synsets"].apply(
        lambda x: list(x) if isinstance(x, (list, tuple, str)) else [x]
    )

    joblib.dump(aligned_objects_and_attributes, data_dir / "aligned_objects_and_attributes.joblib")
    logger.info("Merged objects+attributes by image saved.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    main()
