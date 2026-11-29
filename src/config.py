import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
JOBLIB_DIR = DATA_DIR
EMB_DIR = DATA_DIR / "embeddings"
AXIOM_DIR = DATA_DIR / "axioms"
CHECKPOINT_DIR = ROOT / "checkpoints"
LOG_DIR = ROOT / "logs"
EVAL_DIR = DATA_DIR / "evaluation"
NUMBERBATCH_JOBLIB = DATA_DIR / "numberbatch.joblib"

# ── Concept embeddings (steps 2, 7, 8) ──────────────────────────────────────
# "sentence": ConceptNet labels encoded with a sentence-embedding model
#             (default; built in step 0 by src/concept_embeddings.py).
# "numberbatch": the original ConceptNet Numberbatch 19.08 vectors.
CONCEPT_EMBEDDING_BACKEND = os.getenv("CONCEPT_EMBEDDINGS", "sentence").strip().lower()
CONCEPT_EMBEDDING_MODEL = os.getenv("CONCEPT_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
SENTENCE_EMBEDDINGS_JOBLIB = DATA_DIR / "concept_embeddings.joblib"
# Similarity thresholds of step 8, re-mapped to the sentence-embedding
# similarity scale by quantile matching against Numberbatch (see
# src/concept_embeddings.py::calibrate_thresholds).
THRESHOLD_CALIBRATION_JSON = DATA_DIR / "concept_embeddings_thresholds.json"

# ── KG embeddings (step 10) ─────────────────────────────────────────────────
KGE_MODEL = os.getenv("KGE_MODEL", "RotatE")  # RotatE | ComplEx | TransE

# ── Vision-language model (step 10 text embeddings, demo) ───────────────────
VLM_MODEL = os.getenv("VLM_MODEL", "google/siglip2-base-patch16-224")
VLM_FALLBACK_MODEL = os.getenv("VLM_FALLBACK_MODEL", "openai/clip-vit-base-patch32")

# ── LTN backend (steps 11-12) ───────────────────────────────────────────────
# "auto": LTNtorch if installed, else the built-in implementation (with a
# warning); "ltntorch" fails loudly when LTNtorch is missing; "native" forces
# the built-in Lukasiewicz implementation.
LTN_BACKEND = os.getenv("LTN_BACKEND", "auto").strip().lower()


def concept_embeddings_path(backend=None):
    """Path of the {label: vector} joblib used by alignment and axiom steps."""
    backend = (backend or CONCEPT_EMBEDDING_BACKEND)
    if backend == "numberbatch":
        return NUMBERBATCH_JOBLIB
    if backend == "sentence":
        return SENTENCE_EMBEDDINGS_JOBLIB
    raise ValueError(f"Unknown CONCEPT_EMBEDDINGS backend: {backend!r} "
                     "(expected 'sentence' or 'numberbatch')")
