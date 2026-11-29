"""
Pipeline orchestrator for Grounded Axioms for Logic Tensor Networks (ltn-grounded-axioms).

Usage:
    python run_pipeline.py                          # Full pipeline
    python run_pipeline.py --steps 1-5              # Steps 1 through 5
    python run_pipeline.py --step 4                 # Single step
    python run_pipeline.py --resume                 # Skip completed steps
    python run_pipeline.py --retry 3                # Retry failures up to 3x
    python run_pipeline.py --resume --retry 2       # Resume + retry
    python run_pipeline.py --reset-state            # Reset state (force re-run)
    python run_pipeline.py --status                 # Print state summary and exit
"""
from __future__ import annotations

import argparse, datetime, json, logging, os, subprocess, sys, time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", handlers=[logging.StreamHandler()])
logger = logging.getLogger("pipeline")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import config as _cfg  # noqa: E402

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
STATE = ROOT / ".pipeline_state.json"
LOCK = ROOT / ".pipeline.lock"
# Concept embeddings used by steps 2/7/8: sentence embeddings (default) or
# Numberbatch, selected with CONCEPT_EMBEDDINGS.
CONCEPT_EMB = _cfg.concept_embeddings_path()

MAX_RETRIES = 0
RETRY_DELAY = 5

STEPS = [
    {"n": 0, "name": "Convert ConceptNet data files", "script": "process_conceptnet_data.py", "desc": "Convert assertions.csv.gz → assertions.db and numberbatch.txt.gz → numberbatch.joblib; encode ConceptNet labels with a sentence-embedding model (CONCEPT_EMBEDDINGS=sentence)."},
    {"n": 1, "name": "Flatten raw VG JSON", "script": "process_flattening.py", "desc": "Flatten relationships.json into a .joblib DataFrame."},
    {"n": 2, "name": "Align concepts to ConceptNet",  "script": "process_alignment.py", "desc": "Align VG synsets to ConceptNet via concept embeddings (sentence embeddings by default, CONCEPT_EMBEDDINGS); the synset's own word ranks first."},
    {"n": 3, "name": "Generate frequency stats & intermediate data (pass 1)", "script": "process_statistics_pass1.py", "desc": "Generate frequency-ranked concept lists and upleveled alignments needed by steps 4-8."},
    {"n": 4, "name": "Generate extended synonyms/antonyms", "script": "process_similarities_generation.py", "desc": "Query ConceptNet for Synonym/Antonym relations to configurable depth; broken labels are dropped."},
    {"n": 5, "name": "Generate ConceptNet triples", "script": "process_triples_generations.py", "desc": "Query ConceptNet for relationships between aligned concepts."},
    {"n": 6, "name": "Generate hypernym/hyponym hierarchies", "script": "process_hierarchies_generation.py", "desc": "Follow WordNet-checked /r/IsA chains in ConceptNet (HIERARCHY_FILTER) to build hierarchies, nearest parents first."},
    {"n": 7, "name": "Build domain & range lists", "script": "process_PD_PR_ND_NR_generations.py", "desc": "Build positive/negative domain & range lists with hypernym expansion."},
    {"n": 8, "name": "Generate FOL axioms", "script": "process_fol_axioms.py", "desc": "Generate equivalence, disjointness (sibling concepts, NEGATIVE_AXIOMS), ontological, domain, and range FOL axioms."},
    {"n": 9, "name": "Final statistics & visualizations (pass 2)", "script": "process_statistics_pass2.py", "desc": "Compute alignment metrics, axiom counts, aggregate stats, and produce plots."},
    {"n": 10, "name": "Generate KG, vision-language & Wikidata embeddings", "script": "embeddings.py", "desc": "Train RotatE/ComplEx KG embeddings with a small lr/dim sweep (KGE_MODEL, KGE_SWEEP), SigLIP 2 text embeddings (VLM_MODEL), Wikidata types."},
    {"n": 11, "name": "Train LTN model", "script": "train_ltn.py", "desc": "Load and split pipeline axioms, build Visual Genome relational facts, train the LTN (checkpoint chosen on the validation split)."},
    {"n": 12, "name": "Evaluate & benchmark", "script": "evaluate.py", "desc": "Held-out axiom satisfaction vs untrained/corrupted baselines, AUCs, and relational grounding on Visual Genome test triples."},
]

INPUT_FILES = {
     1: [DATA / "relationships.json"],
}

UPSTREAM = {
     2: [CONCEPT_EMB, DATA / "relationships.joblib"],
     3: [DATA / "aligned_objects.joblib", DATA / "aligned_unique_objects2.joblib", DATA / "aligned_relationships.joblib", DATA / "aligned_unique_predicates2.joblib", DATA / "aligned_attributes.joblib", DATA / "aligned_unique_attributes2.joblib", DATA / "assertions.db"],
    4: [DATA / "aligned_unique_objects3.joblib", DATA / "50_general_objects_and_attributes.joblib", DATA / "30_general_predicates.joblib"],
    5: [DATA / "aligned_unique_objects3.joblib", DATA / "aligned_unique_predicates3.joblib", DATA / "semantic_relations_general_predicates.joblib", DATA / "semantic_relations_predicates2.joblib"],
    6: [DATA / "aligned_unique_objects3.joblib", DATA / "aligned_unique_predicates3.joblib", DATA / "aligned_unique_attributes3.joblib", DATA / "aligned_unique_objects_and_attributes3.joblib", DATA / "50_general_objects_and_attributes.joblib", DATA / "30_general_predicates.joblib", DATA / "general_hypernyms_count.joblib", DATA / "semantic_and_functional_relations_general_predicates3.joblib"],
    7: [CONCEPT_EMB, DATA / "aligned_unique_objects3.joblib", DATA / "aligned_unique_predicates3.joblib", DATA / "aligned_relationships2.joblib", DATA / "objects_and_attributes_hierarchies3.joblib", DATA / "semantic_and_functional_relations_general_predicates3.joblib", DATA / "semantic_and_functional_relations_general_predicates_with_hierarchies.joblib", DATA / "general_hypernyms_count.joblib"],
    8: [CONCEPT_EMB, DATA / "objects_and_attributes_hierarchies3.joblib", DATA / "range_and_domain_classes_for_general_predicates2.joblib", DATA / "positive_domain_and_range_for_predicates.joblib", DATA / "general_hypernyms_count.joblib", DATA / "semantic_and_functional_relations_general_predicates_with_hierarchies.joblib", DATA / "semantic_and_functional_relations_general_predicates3.joblib", DATA / "concepts_semantically_related_to_objects_and_attributes.joblib", DATA / "semantic_relations_predicates2.joblib"],
     9: [DATA / "assertions.db", DATA / "aligned_unique_objects3.joblib", DATA / "aligned_unique_attributes3.joblib", DATA / "aligned_unique_objects_and_attributes3.joblib", DATA / "aligned_unique_predicates3.joblib", DATA / "predicates_hierarchies.joblib", DATA / "aligned_relationships.joblib", DATA / "aligned_objects_and_attributes.joblib", DATA / "aligned_objects2.joblib", DATA / "aligned_attributes2.joblib", DATA / "objects_and_attributes_hierarchies3.joblib", DATA / "positive_range_fol_axioms_limited.joblib", DATA / "positive_domain_fol_axioms_limited.joblib", DATA / "positive_domain_using_capable_of_fol_axioms_limited.joblib", DATA / "negative_domain_using_not_capable_of_fol_axioms_limited.joblib", DATA / "hypernyms_fol_axioms.joblib", DATA / "hypernyms_fol_axioms2.joblib", DATA / "negative_axioms_with_predicates.joblib", DATA / "negative_axioms_with_predicates_antonyms.joblib", DATA / "negative_axioms_with_general_objects_and_attributes.joblib", DATA / "equivalence_fol_axioms_for_objects_and_attributes.joblib", DATA / "equivalence_fol_axioms_for_predicates.joblib", DATA / "hypernyms_fol_axioms_extended2.joblib", DATA / "predicates_fol_axioms2.joblib"],
     10: [DATA / "relationships_within_visual_genome.joblib"],
    11: [DATA / "equivalence_fol_axioms_for_predicates.joblib",
         DATA / "embeddings" / "pykeen_entity_embeddings.npy",
         DATA / "embeddings" / "pykeen_entity_map.json"],
    12: [DATA / "axioms" / "axioms_combined.json",
         ROOT / "checkpoints" / "ltn_best.pt"],
}

OUTPUTS = {
     0: [DATA / "numberbatch.joblib", DATA / "assertions.db"] + ([CONCEPT_EMB] if CONCEPT_EMB != DATA / "numberbatch.joblib" else []),
     1: [DATA / "relationships.joblib"],
    2: [DATA / "aligned_objects.joblib", DATA / "aligned_relationships.joblib", DATA / "aligned_attributes.joblib", DATA / "aligned_unique_objects2.joblib", DATA / "aligned_unique_predicates2.joblib", DATA / "aligned_unique_attributes2.joblib"],
     3: [DATA / "aligned_unique_objects3.joblib", DATA / "aligned_unique_predicates3.joblib", DATA / "aligned_unique_attributes3.joblib", DATA / "aligned_unique_objects_and_attributes3.joblib", DATA / "50_general_objects_and_attributes.joblib", DATA / "30_general_predicates.joblib", DATA / "aligned_objects2.joblib", DATA / "aligned_attributes2.joblib", DATA / "aligned_relationships2.joblib", DATA / "aligned_objects_and_attributes.joblib", DATA / "general_hypernyms_count.joblib"],
    4: [DATA / "semantic_relations_general_predicates.joblib", DATA / "concepts_semantically_related_to_objects.joblib", DATA / "concepts_semantically_related_to_attributes.joblib", DATA / "concepts_semantically_related_to_objects_and_attributes.joblib"],
    5: [DATA / "relationships_within_visual_genome.joblib", DATA / "relationships_starting_from_visual_genome_objects.joblib", DATA / "relationships_ending_in_visual_genome_objects.joblib", DATA / "semantic_and_functional_relations_general_predicates3.joblib"],
    6: [DATA / "objects_and_attributes_hierarchies3.joblib", DATA / "objects_hierarchies3.joblib", DATA / "attributes_hierarchies.joblib", DATA / "predicates_hierarchies.joblib", DATA / "general_hypernyms_hierarchies.joblib", DATA / "semantic_and_functional_relations_general_predicates_with_hierarchies.joblib"],
    7: [DATA / "range_and_domain_classes_for_general_predicates2.joblib", DATA / "positive_domain_and_range_for_predicates.joblib"],
     8: [DATA / "equivalence_fol_axioms_for_predicates.joblib", DATA / "equivalence_fol_axioms_for_objects_and_attributes.joblib", DATA / "negative_axioms_with_general_objects_and_attributes.joblib", DATA / "negative_axioms_with_predicates.joblib", DATA / "negative_axioms_with_predicates_antonyms.joblib", DATA / "hypernyms_fol_axioms.joblib", DATA / "hypernyms_fol_axioms2.joblib", DATA / "positive_domain_fol_axioms.joblib", DATA / "positive_domain_fol_axioms_limited.joblib", DATA / "positive_range_fol_axioms.joblib", DATA / "positive_range_fol_axioms_limited.joblib", DATA / "negative_domain_fol_axioms.joblib", DATA / "negative_domain_fol_axioms_limited.joblib", DATA / "negative_range_fol_axioms.joblib", DATA / "negative_range_fol_axioms_limited.joblib", DATA / "positive_domain_using_capable_of_fol_axioms.joblib", DATA / "positive_domain_using_capable_of_fol_axioms_limited.joblib", DATA / "negative_domain_using_not_capable_of_fol_axioms.joblib", DATA / "negative_domain_using_not_capable_of_fol_axioms_limited.joblib", DATA / "hypernyms_fol_axioms_extended2.joblib", DATA / "predicates_fol_axioms2.joblib"],
     # Only what process_statistics_pass2.py actually writes. Its sections 6 and 13
     # (aligned_predicates_extended2 / ConceptNet relationship counts) are disabled in
     # the script, and aligned_predicates3 is never saved; nothing downstream reads them.
     9: [DATA / "fol_axioms_in_images2.joblib", DATA / "hypernyms_count.joblib"],
     10: [DATA / "embeddings" / "pykeen_entity_embeddings.npy",
          DATA / "embeddings" / "pykeen_entity_map.json",
          DATA / "embeddings" / "vlm_text_embeddings.npy",
          DATA / "embeddings" / "vlm_entity_map.json",
          DATA / "embeddings" / "wikidata_enrichment.json"],
    11: [DATA / "axioms" / "axioms_thesis_pipeline.json",
         DATA / "axioms" / "axioms_combined.json",
         ROOT / "checkpoints" / "ltn_best.pt",
         ROOT / "logs" / "training_history.json"],
    12: [DATA / "evaluation" / "metrics.json",
         DATA / "evaluation" / "evaluation_report.txt"],
}


# State ------------------------------------------------------------------------

def load_state():
    if STATE.exists():
        try:
            return json.loads(STATE.read_text())
        except Exception:
            logger.warning("Corrupt state file, starting fresh.")
    return {"steps": {}, "pipeline_started_at": None, "pipeline_finished_at": None}

def save_state(state):
    STATE.write_text(json.dumps(state, indent=2, default=str))

def set_step(state, n, **kw):
    s = state["steps"].setdefault(str(n), {})
    s.update(kw)
    save_state(state)


# Lock -------------------------------------------------------------------------

def acquire_lock():
    if LOCK.exists():
        logger.error(f"Lock exists at {LOCK}. Delete if no other process is active.")
        sys.exit(1)
    LOCK.write_text(str(os.getpid()))

def release_lock():
    if LOCK.exists():
        LOCK.unlink(missing_ok=True)


# Validation -------------------------------------------------------------------

def missing(files):
    return [f for f in files if not f.exists()]

def validate(step_n, label, files):
    m = missing(files)
    if m:
        for f in m:
            logger.error(f"  {f}")
        logger.error(f"Missing {label} for step {step_n}.")
        return False
    return True


# Runner -----------------------------------------------------------------------

def fmt_dur(s):
    if s < 60: return f"{s:.0f}s"
    m, sec = divmod(int(s), 60)
    if m < 60: return f"{m}m {sec}s"
    h, m = divmod(m, 60)
    return f"{h}h {m}m {sec}s"

def print_status(state):
    print(f"\nPipeline Status\n{'='*72}")
    for k in ("pipeline_started_at", "pipeline_finished_at"):
        if state.get(k): print(f"  {k.replace('_',' ').title()}: {state[k]}")
    print(f"\n{'Step':<6} {'Name':<42} {'Status':<22} {'Duration':<10}\n{'-'*72}")
    for s in STEPS:
        st = state["steps"].get(str(s["n"]), {})
        dur = fmt_dur(st["duration_seconds"]) if st.get("duration_seconds") else "-"
        print(f"{s['n']:<6} {s['name']:<42} {st.get('status','-'):<22} {dur:<10}")
    print()


def run_step(step, python, state, retries=0):
    n, name, script = step["n"], step["name"], step["script"]
    sp = ROOT / "scripts" / script
    if not sp.exists():
        logger.error(f"Script not found: {sp}")
        return False

    logger.info(f"\n{'='*72}\nStep {n}/{len(STEPS)}: {name}\n  Script: {script}\n  {step['desc']}\n{'='*72}")

    # Validate global deps + upstream
    deps = UPSTREAM.get(n, [])
    if deps and not validate(n, "input", deps):
        return False

    for attempt in range(1, retries + 2):
        label = f"attempt {attempt}/{retries+1}" if retries else "attempt 1"
        logger.info(f"Running {label}: {python} {script}")

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{ROOT}{os.pathsep}{pp}" if pp else str(ROOT)

        t0 = datetime.datetime.now()
        r = subprocess.run([python, str(sp)], cwd=str(ROOT), env=env)
        t1 = datetime.datetime.now()
        dur = (t1 - t0).total_seconds()

        set_step(state, n, status="running", last_attempt=attempt, max_attempts=retries+1,
                 exit_code=r.returncode, started_at=str(t0), finished_at=str(t1), duration_seconds=dur)

        if r.returncode == 0:
            exp = OUTPUTS.get(n, [])
            if not exp or validate(n, "output", exp):
                set_step(state, n, status="completed")
                logger.info(f"Step {n} completed in {fmt_dur(dur)}.")
                return True
            logger.error(f"  Output verification failed for step {n}.")
            set_step(state, n, status="output_verification_failed")
            return False

        logger.error(f"Step {n} FAILED (attempt {attempt}) exit code {r.returncode}")
        if attempt <= retries:
            logger.info(f"Retrying in {RETRY_DELAY}s...")
            time.sleep(RETRY_DELAY)

    set_step(state, n, status="failed", exit_code=r.returncode)
    logger.error(f"Step {n} failed after {retries+1} attempt(s).")
    return False


# CLI --------------------------------------------------------------------------

def parse_steps(val):
    nums = []
    for p in val.split(","):
        p = p.strip()
        if "-" in p:
            a, b = map(int, p.split("-", 1))
            nums.extend(range(a, b+1))
        else:
            nums.append(int(p))
    return sorted(set(nums))

def main():
    p = argparse.ArgumentParser(description="Run the pipeline.")
    p.add_argument("--steps", help="Step range (e.g. '1-5', '3', '1,3,5').")
    p.add_argument("--step", type=int, help="Run a single step.")
    p.add_argument("--check", action="store_true", help="Check required input files.")
    p.add_argument("--resume", action="store_true", help="Skip completed steps.")
    p.add_argument("--retry", type=int, default=MAX_RETRIES, help=f"Retries (default: {MAX_RETRIES}).")
    p.add_argument("--python", default=sys.executable, help="Python interpreter.")
    p.add_argument("--reset-state", action="store_true", help="Reset pipeline state.")
    p.add_argument("--status", action="store_true", help="Print state summary.")
    args = p.parse_args()

    state = load_state()

    if args.status:
        print_status(state); return
    if args.reset_state:
        if STATE.exists(): STATE.unlink(); logger.info("Pipeline state reset.")
        else: logger.info("No state file to reset.")
        return
    if args.check:
        logger.info("Checking required input files...")
        ok = validate("global", "global dependency", [DATA / "assertions.csv.gz", DATA / "numberbatch.txt.gz"])
        for sn, files in INPUT_FILES.items():
            sn_name = next(s["name"] for s in STEPS if s["n"] == sn)
            ok = validate(sn, f"input for step {sn} ({sn_name})", files) and ok
        if ok: logger.info("All required input files found.")
        return

    if args.python == sys.executable and sys.prefix == sys.base_prefix:
        logger.warning(
            f"Not running inside a virtual environment ({sys.executable}). The project "
            "dependencies (pykeen, LTNtorch, sentence-transformers) live in the venv; run "
            "<venv>\\Scripts\\python.exe run_pipeline.py ... or pass --python <venv python>."
        )

    acquire_lock()
    try:
        if args.step:
            todo = [s for s in STEPS if s["n"] == args.step]
        elif args.steps:
            nums = parse_steps(args.steps)
            todo = [s for s in STEPS if s["n"] in nums]
        else:
            todo = list(STEPS)

        if args.resume:
            before = len(todo)
            todo = [s for s in todo
                    if state["steps"].get(str(s["n"]), {}).get("status") != "completed"
                    or missing(OUTPUTS.get(s["n"], []))]
            if before - len(todo):
                logger.info(f"Skipped {before - len(todo)} completed step(s).")

        if not todo:
            logger.info("All requested steps already completed. Nothing to do.")
            return

        state["pipeline_started_at"] = str(datetime.datetime.now())
        for s in todo:
            state["steps"].setdefault(str(s["n"]), {})["status"] = "pending"
        save_state(state)

        labels = ", ".join(f'{s["n"]}.{s["name"]}' for s in todo)
        logger.info(f"Pipeline will run {len(todo)} step(s): {labels}")

        code = 0
        for s in todo:
            set_step(state, s["n"], status="running")
            if not run_step(s, args.python, state, retries=args.retry):
                logger.error(f"Pipeline aborted at step {s['n']}.")
                code = 1
                break

        state["pipeline_finished_at"] = str(datetime.datetime.now())
        save_state(state)

        print(f"\n{'='*72}")
        logger.info("Pipeline completed successfully!" if code == 0 else "Pipeline finished with errors.")
        print_status(state)
        sys.exit(code)
    finally:
        release_lock()


if __name__ == "__main__":
    main()
