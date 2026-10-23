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
