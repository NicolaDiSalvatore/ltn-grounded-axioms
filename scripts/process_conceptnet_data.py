"""
Convert raw ConceptNet data files into the formats expected by the pipeline:

  1. assertions.csv.gz  →  data/assertions.db  (SQLite, table `conceptnet`)
  2. numberbatch.txt.gz →  data/numberbatch.joblib  (dict {uri: np.array})
  3. (CONCEPT_EMBEDDINGS=sentence, the default) every ConceptNet label encoded
     with a sentence-embedding model → data/concept_embeddings.joblib, in the
     same {label: vector} format, plus the step-8 threshold calibration
     data/concept_embeddings_thresholds.json (see src/concept_embeddings.py).
"""

import gzip
import sqlite3
import numpy as np
import joblib
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config

CHUNK = 10_000


def convert_assertions(csv_gz_path: Path, db_path: Path, logger: logging.Logger):
    if db_path.exists():
        logger.warning(f"{db_path} already exists, skipping assertions conversion.")
        return

    logger.info(f"Reading {csv_gz_path} ...")
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA synchronous = OFF")
    conn.execute("PRAGMA journal_mode = MEMORY")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS conceptnet (
            start    TEXT,
            end      TEXT,
            relation TEXT,
            metadata TEXT
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_relation ON conceptnet(relation)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_start    ON conceptnet(start)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_end      ON conceptnet(end)")

    rows = []
    total = 0
    with gzip.open(csv_gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 5:
                continue
            _uri, relation, start, end, metadata = parts
            rows.append((start, end, relation, metadata))
            total += 1

            if len(rows) >= CHUNK:
                conn.executemany(
                    "INSERT INTO conceptnet (start, end, relation, metadata) VALUES (?, ?, ?, ?)",
                    rows,
                )
                conn.commit()
                rows.clear()
                logger.info(f"  ... {total} rows inserted")

    if rows:
        conn.executemany(
            "INSERT INTO conceptnet (start, end, relation, metadata) VALUES (?, ?, ?, ?)",
            rows,
        )
        conn.commit()

    conn.close()
    logger.info(f"Done — {total} assertion rows written to {db_path}")


def convert_numberbatch(txt_gz_path: Path, joblib_path: Path, logger: logging.Logger):
    if joblib_path.exists():
        logger.warning(f"{joblib_path} already exists, skipping Numberbatch conversion.")
        return

    logger.info(f"Reading {txt_gz_path} ...")
    embeddings = {}

    with gzip.open(txt_gz_path, "rt", encoding="utf-8") as f:
        header = f.readline().strip()
        dims = header.split()
        if len(dims) == 2:
            n_expected, dim = int(dims[0]), int(dims[1])
            logger.info(f"Header says {n_expected} entries, {dim} dimensions")
        else:
            dim = 300
            f.seek(0)

        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(" ", 1)
            if len(parts) != 2:
                continue
            term = parts[0]
            nums = np.fromstring(parts[1], sep=" ", dtype=np.float16)
            if nums.shape[0] != dim:
                continue
            embeddings[term] = nums

    joblib.dump(embeddings, joblib_path, compress=3)
    logger.info(f"Done — {len(embeddings)} entries written to {joblib_path}")


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    logger = logging.getLogger("scripts.process_conceptnet_data")

    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"

    csv_gz = data_dir / "conceptnet-assertions-5.7.0.csv.gz"
    db_out = data_dir / "assertions.db"

    num_gz = data_dir / "numberbatch-en-19.08.txt.gz"
    num_out = data_dir / "numberbatch.joblib"

    if csv_gz.exists():
        convert_assertions(csv_gz, db_out, logger)
    else:
        logger.warning(f"{csv_gz} not found, skipping assertions conversion.")

    if num_gz.exists():
        convert_numberbatch(num_gz, num_out, logger)
    else:
        logger.warning(f"{num_gz} not found, skipping Numberbatch conversion.")

    if config.CONCEPT_EMBEDDING_BACKEND == "sentence":
        from src.concept_embeddings import build_and_save

        build_and_save(
            config.CONCEPT_EMBEDDING_MODEL,
            config.SENTENCE_EMBEDDINGS_JOBLIB,
            config.THRESHOLD_CALIBRATION_JSON,
            numberbatch_path=num_out,
            assertions_db=db_out,
            device=os.getenv("DEVICE", "cpu"),
        )
    else:
        logger.info("CONCEPT_EMBEDDINGS=numberbatch — skipping sentence embeddings.")

    logger.info("Done.")


if __name__ == "__main__":
    main()
