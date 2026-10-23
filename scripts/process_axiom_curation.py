"""
Phase 6a: Curate raw thesis axioms into a defensible demo subset.

Reads data/axioms/axioms_combined.json (or the thesis-only variant), filters
out noise with src/axiom_cleaning.curate_demo_axioms (URI prefixes,
pseudo-synonyms, contradictory hypernyms) and writes the clean set to
data/axioms/axioms_demo.json for scripts/demo.py.

Run:  python scripts/process_axiom_curation.py
"""

import json
import sys
from pathlib import Path

from rich.console import Console

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config
from src.axiom_cleaning import curate_demo_axioms

# Rich + legacy Windows consoles crash on non-cp1252 glyphs (e.g. "→") unless
# the streams are forced to UTF-8.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

console = Console()
AXIOM_DIR = config.AXIOM_DIR


def main():
    candidates = [
        AXIOM_DIR / "axioms_combined.json",
        AXIOM_DIR / "axioms_thesis_pipeline.json",
    ]
    src_path = next((p for p in candidates if p.exists()), None)
    if src_path is None:
        console.print("[red]No axiom source found — run Phase 4 first[/red]")
        return 1

    with open(src_path, encoding="utf-8") as f:
        raw = json.load(f)

    curated = curate_demo_axioms(raw)

    out_path = AXIOM_DIR / "axioms_demo.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(curated, f, indent=2, ensure_ascii=False)

    console.print(
        f"[green]{len(raw)} raw → {len(curated)} curated axioms → {out_path.name}[/green]"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())