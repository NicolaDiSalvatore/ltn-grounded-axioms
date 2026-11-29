"""
Sentence-embedding replacement for ConceptNet Numberbatch 19.08.

Every ConceptNet label (`ice_cream` -> "ice cream") is encoded with a modern
sentence-embedding model (default: BAAI/bge-small-en-v1.5) and stored in the
SAME format as data/numberbatch.joblib — a dict {bare_label: float16 vector} —
so every existing consumer (`load_numberbatch` in steps 2, 7, 8) works
unchanged; only the file path changes (see src/config.concept_embeddings_path).

Similarity thresholds used by step 8 (0.7 / 0.9 / 0) were tuned on the
Numberbatch similarity scale. Sentence-embedding cosine similarities live on a
different, compressed scale, so the thresholds are re-mapped by QUANTILE
MATCHING: a threshold t keeps the same fraction of a shared calibration
population of concept pairs (random pairs + nearest-neighbour pairs, so the
high-similarity tail is covered) under both embeddings.
"""

import json
import logging
import os
import random
import sqlite3
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# Default thresholds of src/fol_axioms.py (Numberbatch scale).
FOL_THRESHOLDS_NUMBERBATCH = {
    "equivalence_predicates": 0.7,
    "equivalence_objects_and_attributes": 0.9,
    "negative_objects_and_attributes": 0.0,
    "negative_predicates": 0.0,
}
# Env overrides, e.g. FOL_THRESHOLD_EQUIVALENCE_PREDICATES=0.83
_ENV_PREFIX = "FOL_THRESHOLD_"


# ── Encoding ─────────────────────────────────────────────────────────────────
def label_text(label):
    """'/c/en/ice_cream/n' or 'ice_cream' -> 'ice cream'."""
    parts = [p for p in str(label).split("/") if p]
    if len(parts) >= 3 and parts[0] == "c":
        label = parts[2]
    return str(label).replace("_", " ").strip()


def pool(last_hidden_state, attention_mask, mode):
    """CLS or attention-masked mean pooling, followed by L2 normalisation."""
    import torch

    if mode == "cls":
        emb = last_hidden_state[:, 0]
    elif mode == "mean":
        mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
        emb = (last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
    else:
        raise ValueError(f"unknown pooling {mode!r}")
    return torch.nn.functional.normalize(emb, dim=-1)


def default_pooling(model_name):
    """BGE models are trained with CLS pooling; MiniLM/E5/GTE with mean pooling."""
    return "cls" if "bge" in model_name.lower() else "mean"


def default_prefix(model_name):
    """E5 models expect a 'query: ' prefix; others need none."""
    return "query: " if "e5" in model_name.lower().split("/")[-1] else ""


class TextEncoder:
    """Normalised sentence embeddings via sentence-transformers if installed,
    else plain transformers with the model's documented pooling."""

    def __init__(self, model_name, device="cpu", batch_size=256, max_length=32):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.prefix = default_prefix(model_name)
        self._st = None
        try:
            from sentence_transformers import SentenceTransformer

            self._st = SentenceTransformer(model_name, device=device)
            self.backend = "sentence-transformers"
        except ImportError:
            from transformers import AutoModel, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name).to(device).eval()
            self.pooling = default_pooling(model_name)
            self.backend = f"transformers ({self.pooling} pooling)"
        logger.info(f"Text encoder {model_name} via {self.backend}")

    def encode(self, texts):
        texts = [self.prefix + t for t in texts]
        if self._st is not None:
            return self._st.encode(texts, batch_size=self.batch_size,
                                   normalize_embeddings=True,
                                   convert_to_numpy=True).astype(np.float32)
        import torch

        out = []
        with torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                batch = self.tokenizer(texts[i:i + self.batch_size], padding=True,
                                       truncation=True, max_length=self.max_length,
                                       return_tensors="pt").to(self.device)
                h = self.model(**batch).last_hidden_state
                out.append(pool(h, batch["attention_mask"], self.pooling).cpu().numpy())
        return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 0), np.float32)


# ── Vocabulary + building ────────────────────────────────────────────────────
def vocabulary_from_numberbatch(numberbatch):
    """Bare labels of a loaded Numberbatch dict (keeps the original vocabulary)."""
    return [k[len("/c/en/"):] if k.startswith("/c/en/") else k for k in numberbatch]


def vocabulary_from_assertions(db_path):
    """Distinct English concept labels in data/assertions.db (slow, one-off)."""
    labels = set()
    conn = sqlite3.connect(str(db_path))
    try:
        for col in ("start", "end"):
            cur = conn.execute(f"SELECT DISTINCT {col} FROM conceptnet WHERE {col} LIKE '/c/en/%'")
            for (uri,) in cur:
                parts = [p for p in uri.split("/") if p]
                if len(parts) >= 3:
                    labels.add(parts[2])
    finally:
        conn.close()
    return sorted(labels)


def build_concept_embeddings(labels, encoder, chunk=4096, log_every=50):
    """Encode labels -> {label: float16 vector} (Numberbatch-compatible)."""
    labels = list(labels)
    result = {}
    for n, i in enumerate(range(0, len(labels), chunk)):
        part = labels[i:i + chunk]
        vecs = encoder.encode([label_text(l) for l in part]).astype(np.float16)
        result.update(zip(part, vecs))
        if n % log_every == 0:
            logger.info(f"  encoded {min(i + chunk, len(labels)):,}/{len(labels):,} labels")
    return result


# ── Threshold calibration ────────────────────────────────────────────────────
def _unit(m):
    m = np.asarray(m, dtype=np.float32)
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


def calibration_pairs(ref, labels, n_random=200_000, n_anchor=5_000, k_nn=10, seed=42):
    """
    Calibration population of label pairs: random pairs (body of the
    similarity distribution) plus each anchor's k nearest neighbours in the
    reference space (high-similarity tail, where equivalence thresholds sit).
    """
    rng = random.Random(seed)
    labels = list(labels)
    pairs = set()
    for _ in range(n_random):
        a, b = rng.sample(labels, 2)
        pairs.add((a, b))
    anchors = rng.sample(labels, min(n_anchor, len(labels)))
    A = _unit([ref[a] for a in anchors])
    sims = A @ A.T
    np.fill_diagonal(sims, -np.inf)
    nn = np.argsort(-sims, axis=1)[:, :k_nn]
    for i, row in enumerate(nn):
        for j in row:
            pairs.add((anchors[i], anchors[j]))
    return sorted(pairs)


def pair_similarities(emb, pairs):
    a = _unit([emb[p] for p, _ in pairs])
    b = _unit([emb[q] for _, q in pairs])
    return (a * b).sum(1)


def quantile_matched_threshold(ref_sims, new_sims, ref_threshold):
    """
    Threshold on the new scale that keeps the same fraction of pairs above it
    as `ref_threshold` keeps on the reference scale.

    If `ref_threshold` lies outside the observed reference similarities (no
    pair above / below it), the quantile is 0 or 1 and would collapse to the
    min/max of the new similarities; a z-score mapping is used instead.
    """
    ref_sims, new_sims = np.asarray(ref_sims, float), np.asarray(new_sims, float)
    q = float(np.mean(ref_sims < ref_threshold))
    if 0.0 < q < 1.0:
        return float(np.quantile(new_sims, q)), q
    z = (ref_threshold - ref_sims.mean()) / max(ref_sims.std(), 1e-9)
    return float(new_sims.mean() + z * new_sims.std()), q


def calibrate_thresholds(ref, new, thresholds=None, seed=42, **pair_kwargs):
    """
    Map Numberbatch-scale thresholds to the new embedding scale.

    `ref` / `new` are {label: vector} dicts (keys with or without /c/en/).
    """
    thresholds = thresholds or FOL_THRESHOLDS_NUMBERBATCH
    strip = (lambda k: k[len("/c/en/"):] if k.startswith("/c/en/") else k)
    ref = {strip(k): v for k, v in ref.items()}
    new = {strip(k): v for k, v in new.items()}
    # Readable single concepts only: no digits/symbols, at most 3 words.
    # sorted(): set order depends on PYTHONHASHSEED, which would make the
    # seeded pair sampling (and thus the thresholds) differ between runs.
    shared = sorted(k for k in ref.keys() & new.keys()
                    if k.replace("_", "").isalpha() and k.count("_") <= 2)
    if len(shared) < 1000:
        raise ValueError(f"only {len(shared)} shared labels — cannot calibrate")
    pairs = calibration_pairs(ref, shared, seed=seed, **pair_kwargs)
    r, s = pair_similarities(ref, pairs), pair_similarities(new, pairs)
    out = {}
    for name, t in thresholds.items():
        t_new, q = quantile_matched_threshold(r, s, t)
        out[name] = {"numberbatch": t, "sentence": round(t_new, 4),
                     "quantile": round(q, 6),
                     # q at 0/1: threshold outside the calibration population,
                     # value comes from the z-score fallback — check it.
                     "extrapolated": q in (0.0, 1.0)}
    return {"n_pairs": len(pairs), "n_shared_labels": len(shared),
            "spearman_like_corr": round(float(np.corrcoef(
                np.argsort(np.argsort(r)), np.argsort(np.argsort(s)))[0, 1]), 4),
            "thresholds": out}


def fol_thresholds(backend, calibration_path, numberbatch_path=None, new_path=None):
    """
    Thresholds for step 8. Order of precedence:
      1. env FOL_THRESHOLD_<NAME> (e.g. FOL_THRESHOLD_NEGATIVE_PREDICATES)
      2. numberbatch backend -> original values
      3. calibration JSON written in step 0
      4. on-the-fly calibration if both embedding files exist
    Never silently applies Numberbatch thresholds to sentence embeddings.
    """
    result = {}
    if backend == "numberbatch":
        result = dict(FOL_THRESHOLDS_NUMBERBATCH)
    else:
        calibration_path = Path(calibration_path)
        if not calibration_path.exists():
            if numberbatch_path and new_path and Path(numberbatch_path).exists() and Path(new_path).exists():
                import joblib

                logger.info("No threshold calibration found — calibrating against Numberbatch")
                cal = calibrate_thresholds(joblib.load(numberbatch_path), joblib.load(new_path))
                calibration_path.write_text(json.dumps(cal, indent=2))
            else:
                missing = [n for n in FOL_THRESHOLDS_NUMBERBATCH
                           if f"{_ENV_PREFIX}{n.upper()}" not in os.environ]
                if missing:
                    raise FileNotFoundError(
                        f"{calibration_path} is missing and cannot be computed (needs "
                        "numberbatch.joblib). Run step 0, or set "
                        + ", ".join(f"{_ENV_PREFIX}{n.upper()}" for n in missing))
        if calibration_path.exists():
            cal = json.loads(calibration_path.read_text())
            result = {k: v["sentence"] for k, v in cal["thresholds"].items()}
    for name in FOL_THRESHOLDS_NUMBERBATCH:
        env = os.getenv(f"{_ENV_PREFIX}{name.upper()}")
        if env is not None:
            result[name] = float(env)
    return result


# ── Step-0 entry point ───────────────────────────────────────────────────────
def build_and_save(model_name, out_path, calibration_path, numberbatch_path=None,
                   assertions_db=None, device="cpu", batch_size=256):
    """Build data/concept_embeddings.joblib (+ threshold calibration)."""
    import joblib

    out_path = Path(out_path)
    numberbatch = None
    if numberbatch_path and Path(numberbatch_path).exists():
        logger.info(f"Loading Numberbatch vocabulary from {numberbatch_path}")
        numberbatch = joblib.load(numberbatch_path)
        labels = vocabulary_from_numberbatch(numberbatch)
    elif assertions_db and Path(assertions_db).exists():
        logger.info(f"Collecting concept vocabulary from {assertions_db} (slow)")
        labels = vocabulary_from_assertions(assertions_db)
    else:
        raise FileNotFoundError("Need numberbatch.joblib or assertions.db for the vocabulary")

    if out_path.exists():
        logger.warning(f"{out_path} already exists, skipping encoding.")
        new = joblib.load(out_path)
    else:
        encoder = TextEncoder(model_name, device=device, batch_size=batch_size)
        logger.info(f"Encoding {len(labels):,} labels with {model_name} ({encoder.backend})")
        new = build_concept_embeddings(labels, encoder)
        joblib.dump(new, out_path)
        Path(str(out_path) + ".meta.json").write_text(json.dumps(
            {"model": model_name, "encoder_backend": encoder.backend,
             "n_labels": len(new), "dim": int(next(iter(new.values())).shape[0])}, indent=2))
        logger.info(f"Wrote {len(new):,} embeddings to {out_path}")

    if numberbatch is not None:
        cal = calibrate_thresholds(numberbatch, new)
        cal["model"] = model_name
        Path(calibration_path).write_text(json.dumps(cal, indent=2))
        logger.info(f"Threshold calibration -> {calibration_path}: "
                    + ", ".join(f"{k} {v['numberbatch']}→{v['sentence']}"
                                for k, v in cal["thresholds"].items()))
    else:
        logger.warning("No Numberbatch available: thresholds cannot be calibrated; "
                       f"set {_ENV_PREFIX}* env vars before step 8.")
    return new
