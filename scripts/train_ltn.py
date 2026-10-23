"""
Phase 4: Load pipeline-generated axioms + combine with LLM axioms + LTN training.

Step A — Load pre-generated FOL axiom .joblib files from pipeline step 8
          and convert them to the unified JSON format.

Step B — Combine thesis axioms + LLM-generated axioms (Phase 2)

Step C — Train the Logic Tensor Network with W&B tracking
"""

import os
import sys
import json
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

load_dotenv()

# Rich + legacy Windows consoles crash on non-cp1252 glyphs (e.g. "→") unless
# the streams are forced to UTF-8. Pipes/redirection fall back to the shell
# codepage otherwise.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

console = Console()

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config

JOBLIB_DIR = config.JOBLIB_DIR
EMB_DIR = config.EMB_DIR
AXIOM_DIR = config.AXIOM_DIR
CHECKPOINT_DIR = config.CHECKPOINT_DIR
LOG_DIR = config.LOG_DIR

for d in [AXIOM_DIR, CHECKPOINT_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

DEVICE = os.getenv("DEVICE", "cpu")
EPOCHS = int(os.getenv("LTN_EPOCHS", "50"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "32"))
LR = 1e-3
# Pipeline files can contain tens of millions of axioms; keep the run tractable
# by capping how many are loaded (override with LTN_MAX_AXIOMS). We also take a
# bounded sample per file so all relation types stay represented.
MAX_AXIOMS = int(os.getenv("LTN_MAX_AXIOMS", "1500"))
PER_FILE_AXIOMS = 300


# ── Step A: Load pipeline-generated axioms ──────────────────────────────────
def load_pipeline_axioms():
    """
    Load pre-generated FOL axiom .joblib files from pipeline step 8
    and convert them to the unified axioms JSON format.
    Replaces the old run_fol_axiom_generation() which regenerated axioms
    from scratch — now we consume pipeline step 8 outputs directly.
    """
    console.print("\n[bold]Step A: Loading pipeline-generated axioms[/bold]")
    console.print(f"  [dim]Capping at {MAX_AXIOMS} axioms (set LTN_MAX_AXIOMS to change)[/dim]")

    out_path = AXIOM_DIR / "axioms_thesis_pipeline.json"

    axiom_sources = [
        ("equivalence_fol_axioms_for_predicates.joblib",             "list"),
        ("equivalence_fol_axioms_for_objects_and_attributes.joblib", "list"),
        ("negative_axioms_with_general_objects_and_attributes.joblib","df:unique_axioms"),
        ("negative_axioms_with_predicates.joblib", "df:negative_fol_axioms"),
        ("negative_axioms_with_predicates_antonyms.joblib", "df:negative_fol_axioms"),
        ("hypernyms_fol_axioms.joblib", "df:FOL_axioms_list"),
        ("hypernyms_fol_axioms2.joblib", "df:FOL_axioms_list"),
        ("positive_domain_fol_axioms.joblib", "df:axiom"),
        ("positive_range_fol_axioms.joblib", "df:axiom"),
        ("negative_domain_fol_axioms.joblib", "df:axiom"),
        ("negative_range_fol_axioms.joblib", "df:axiom"),
        ("positive_domain_using_capable_of_fol_axioms.joblib", "df:axiom"),
        ("negative_domain_using_not_capable_of_fol_axioms.joblib", "df:axiom"),
    ]

    all_axiom_texts = []

    for fname, method in axiom_sources:
        remaining = MAX_AXIOMS - len(all_axiom_texts)
        if remaining <= 0:
            break
        take = min(remaining, PER_FILE_AXIOMS)
        p = JOBLIB_DIR / fname
        if not p.exists():
            console.print(f"  [yellow]{fname} not found — skipping[/yellow]")
            continue
        try:
            data = joblib.load(p)
            if method == "list":
                texts = data if isinstance(data, list) else list(data)
                texts = texts[:take]
            elif method.startswith("df:"):
                col = method.split(":", 1)[1]
                raw = data[col].dropna().head(take).tolist()
                texts = []
                for item in raw:
                    if isinstance(item, list):
                        texts.extend(item)
                    else:
                        texts.append(item)
                texts = texts[:take]
            else:
                texts = []
            all_axiom_texts.extend(texts)
            console.print(f"  [green]{fname}: {len(texts)} axioms[/green]")
        except Exception as e:
            console.print(f"  [yellow]{fname} failed: {e}[/yellow]")

    if not all_axiom_texts:
        console.print("  [yellow]No pipeline axiom files found — skipping[/yellow]")
        return False

    import re as _re

    def _clean(s):
        if not s:
            return "unknown"
        return s.split('/')[-1] if '/' in s else s

    def _strip_quantifier(ax_text):
        m = _re.match(r"∀\w+(?:,\s*\w+)?(?:\s+∀\w+(?:,\s*\w+)?)?\s*\((.+)\)\s*$", ax_text.strip())
        if m:
            return m.group(1)
        return ax_text

    def _parse_thesis_axiom(ax_text):
        ax_inner = _strip_quantifier(ax_text)

        m = _re.search(r"¬([^(\s]+)\(x\).+¬([^(\s]+)\(x\)", ax_inner)
        if m:
            return _clean(m.group(1)), _clean(m.group(2)), "Disjoint"

        m = _re.search(r"([^(\s]+)\(x, y\) ↔ ([^(\s]+)\(x, y\)", ax_inner)
        if m:
            return _clean(m.group(1)), _clean(m.group(2)), "Synonym"

        m = _re.search(r"([^(\s]+)\(x\) ↔ ([^(\s]+)\(x\)", ax_inner)
        if m:
            return _clean(m.group(1)), _clean(m.group(2)), "Synonym"

        m = _re.search(r"([^(\s]+)\(z\) → ([^(\s]+)\(z\)", ax_inner)
        if m:
            return _clean(m.group(1)), _clean(m.group(2)), "IsA"

        m = _re.search(r"([^(\s]+)\(x, y\) → ([^(\s]+)\(x\)", ax_inner)
        if m:
            return _clean(m.group(1)), _clean(m.group(2)), "PositiveDomain"

        m = _re.search(r"([^(\s]+)\(x, y\) → ([^(\s]+)\(y\)", ax_inner)
        if m:
            return _clean(m.group(1)), _clean(m.group(2)), "PositiveRange"

        return None, None, "Unknown"

    thesis_axioms = []
    for i, ax in enumerate(all_axiom_texts):
        subj, obj, rel = _parse_thesis_axiom(ax)
        thesis_axioms.append({
            "axiom_id": f"thesis_{i:05d}",
            "ltn_formula": ax,
            "natural_language": ax,
            "source": "thesis_pipeline",
            "validation_status": "valid",
            "confidence": 0.85,
            "relation_type": rel,
            "subject": subj or "unknown",
            "object": obj or "unknown",
        })

    with open(out_path, "w") as f:
        json.dump(thesis_axioms, f, indent=2)
    console.print(f"  [green]{len(thesis_axioms)} thesis axioms → {out_path.name}[/green]")
    return True


# ── Step B: Combine all axioms ─────────────────────────────────────────────


def combine_axioms():
    """Merge thesis pipeline axioms with LLM-generated axioms from Phase 2."""
    console.print("\n[bold]Step B: Combining thesis + LLM axioms[/bold]")

    all_axioms = []

    thesis_path = AXIOM_DIR / "axioms_thesis_pipeline.json"
    if thesis_path.exists():
        with open(thesis_path) as f:
            thesis = json.load(f)
        all_axioms.extend(thesis)
        console.print(f"  Thesis axioms:       {len(thesis):,}")
    else:
        console.print("  [yellow]No thesis axioms found — training with empty set[/yellow]")

    # if not all_axioms:
    #     console.print("  [yellow]No axioms found — using minimal demo set[/yellow]")
    #     all_axioms = _demo_axioms()

    combined_path = AXIOM_DIR / "axioms_combined.json"
    with open(combined_path, "w") as f:
        json.dump(all_axioms, f, indent=2)
    console.print(
        f"  [green]Combined: {len(all_axioms):,} → axioms_combined.json[/green]"
    )
    return all_axioms


# def _demo_axioms():
#     return [
#         {
#             "axiom_id": "demo_000",
#             "relation_type": "IsA",
#             "subject": "dog",
#             "object": "animal",
#             "confidence": 0.9,
#             "source": "demo",
#             "natural_language": "Every dog is an animal",
#             "validation_status": "valid",
#             "ltn_formula": "ltn.Forall(x, ltn.Implies(predicates['dog'](x), predicates['animal'](x)), weight=0.9)",
#         },
#         {
#             "axiom_id": "demo_001",
#             "relation_type": "CapableOf",
#             "subject": "dog",
#             "object": "run",
#             "confidence": 0.85,
#             "source": "demo",
#             "natural_language": "Dogs can run",
#             "validation_status": "valid",
#             "ltn_formula": "ltn.Forall(x, ltn.Implies(predicates['dog'](x), predicates['can_run'](x)), weight=0.85)",
#         },
#         {
#             "axiom_id": "demo_002",
#             "relation_type": "IsA",
#             "subject": "car",
#             "object": "vehicle",
#             "confidence": 0.92,
#             "source": "demo",
#             "natural_language": "Every car is a vehicle",
#             "validation_status": "valid",
#             "ltn_formula": "ltn.Forall(x, ltn.Implies(predicates['car'](x), predicates['vehicle'](x)), weight=0.92)",
#         },
#         {
#             "axiom_id": "demo_003",
#             "relation_type": "NotCapableOf",
#             "subject": "table",
#             "object": "move",
#             "confidence": 0.9,
#             "source": "demo",
#             "natural_language": "Tables cannot move",
#             "validation_status": "valid",
#             "ltn_formula": "ltn.Forall(x, ltn.Implies(predicates['table'](x), ltn.Not(predicates['move'](x))), weight=0.9)",
#         },
#     ]


# ── LTN Model ─────────────────────────────────────────────────────────────
class PredicateNet(nn.Module):
    def __init__(self, dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class RelationNet(nn.Module):
    def __init__(self, dim, hidden=128):
        super().__init__()
        # Use [x; y; x-y] as features for binary relations
        self.net = nn.Sequential(
            nn.Linear(dim * 3, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x, y):
        features = torch.cat([x, y, x - y], dim=-1)
        return self.net(features).squeeze(-1)


class KGLTNModel(nn.Module):
    # All attribute/method names exposed by a live Module/ModuleDict/ModuleList/
    # Sequential instance (dir(instance) includes instance attrs like `training`,
    # which dir(class) misses). Keys colliding with any of these would raise
    # "KeyError: attribute 'X' already exists" inside nn.ModuleDict.add_module.
    RESERVED_NAMES = frozenset(
        attr
        for _inst in (nn.Module(), nn.ModuleDict(), nn.ModuleList(), nn.Sequential())
        for attr in dir(_inst)
    )

    @staticmethod
    def _sanitize_name(name):
        safe = (
            name.replace("/", "_")
            .replace("-", "_")
            .replace(" ", "_")
            .replace(".", "_")
            .replace("'", "")
        )
        if safe in KGLTNModel.RESERVED_NAMES:
            safe = f"p_{safe}"
        return safe

    def __init__(self, embedding_dim, predicate_names, relation_names=None):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.entity_embeddings = None
        self.entity_to_id = {}
        self.predicates = nn.ModuleDict(
            {
                self._sanitize_name(n): PredicateNet(embedding_dim)
                for n in predicate_names
            }
        )
        self.relations = nn.ModuleDict(
            {
                self._sanitize_name(n): RelationNet(embedding_dim)
                for n in (relation_names or [])
            }
        )

    def load_embeddings(self, embs, entity_to_id):
        self.entity_to_id = entity_to_id
        self.entity_embeddings = nn.Embedding.from_pretrained(torch.FloatTensor(embs), freeze=False)

    def _safe_pred(self, name):
        safe = self._sanitize_name(name)
        if safe in self.predicates:
            return self.predicates[safe]
        generic = self._sanitize_name("generic_object")
        if generic in self.predicates:
            return self.predicates[generic]
        return None

    def _safe_rel(self, name):
        safe = self._sanitize_name(name)
        if safe in self.relations:
            return self.relations[safe]
        return None

    @staticmethod
    def _impl(a, b):
        """Lukasiewicz implication A → B = min(1, 1 - A + B)."""
        return torch.clamp(1.0 - a + b, min=0.0, max=1.0)

    def axiom_satisfaction(self, axiom, batch_x, batch_y=None):
        """
        Fuzzy truth value of an axiom over a batch of entity embeddings.

        Satisfaction reflects the logical operators themselves (Lukasiewicz
        implication, De Morgan for disjointness, truth-closeness for
        synonymy), NOT the axiom's prior confidence. `confidence` is used only
        as a training weight in `forward`, so an untrained model cannot score
        ~0.85 for every axiom by multiplying a constant prior into the truth
        value.
        """
        rel_type = axiom.get("relation_type", "IsA")
        subj = axiom.get("subject", "").lower().replace(" ", "_")
        obj = axiom.get("object", "").lower().replace(" ", "_")

        # Binary relation satisfaction (e.g. PartOf(x, y) where x and y are instances)
        if batch_y is not None:
            rel_p = self._safe_rel(rel_type)
            if rel_p is not None:
                return rel_p(batch_x, batch_y).mean().clamp(0.0, 1.0)

        # Unary/Property satisfaction
        subj_p = self._safe_pred(subj)
        obj_p = self._safe_pred(obj)
        if subj_p is None or obj_p is None:
            return torch.tensor(0.5)

        sv = subj_p(batch_x)
        ov = obj_p(batch_x)

        if rel_type == "Synonym":
            # Equivalence A ↔ B = min(1, 1 − |A − B|): both directions close.
            sat = torch.clamp(1.0 - torch.abs(sv - ov), min=0.0, max=1.0).mean()
        elif rel_type == "Disjoint":
            # ¬(A ∧ B) = ¬A ∨ ¬B = min(1, 2 − A − B) under Lukasiewicz logic.
            sat = torch.clamp(2.0 - sv - ov, min=0.0, max=1.0).mean()
        elif rel_type == "CapableOf":
            cap_p = self._safe_pred(f"can_{obj}") or obj_p
            sat = self._impl(sv, cap_p(batch_x)).mean()
        elif rel_type == "NotCapableOf":
            # A → ¬B
            sat = self._impl(sv, 1.0 - ov).mean()
        else:
            # IsA, PartOf, AtLocation, UsedFor, HasA, domain/range, Unknown:
            # A → B
            sat = self._impl(sv, ov).mean()

        return sat.clamp(0.0, 1.0)

    def forward(self, batch, axioms):
        sats = {}
        total = torch.tensor(0.0)
        weight_total = torch.tensor(0.0)

        # Split batch for binary relations
        batch_x = batch
        batch_y = torch.roll(batch, shifts=1, dims=0) # Simple instance pair simulation

        for ax in axioms:
            # If axiom describes a spatial/binary relation, use both batches
            is_binary = ax.get("relation_type", "").lower() in ["on", "near", "holding", "above", "behind"]
            s = self.axiom_satisfaction(ax, batch_x, batch_y if is_binary else None)
            sats[ax["axiom_id"]] = s
            # Confidence only weights how much an axiom contributes to the
            # training loss — it is never multiplied into the truth value.
            w = float(ax.get("confidence", 0.8))
            total = total + w * s
            weight_total = weight_total + w

        mean_sat = total / max(weight_total, 1e-6)
        return {"loss": 1.0 - mean_sat, "mean_satisfaction": mean_sat, "sats": sats}


# ── Step C: LTN training ───────────────────────────────────────────────────
def run_ltn_training(axioms):
    console.print(f"\n[bold]Step C: LTN training ({len(axioms)} axioms, {EPOCHS} epochs)[/bold]")

    # Load embeddings
    emb_path = EMB_DIR / "pykeen_entity_embeddings.npy"
    map_path = EMB_DIR / "pykeen_entity_map.json"
    if emb_path.exists() and map_path.exists():
        embeddings = np.load(emb_path)
        with open(map_path) as f:
            entity_to_id = json.load(f)
        embedding_dim = embeddings.shape[1]
        console.print(f"  Loaded embeddings: {embeddings.shape}")
    else:
        console.print("  [yellow]No embeddings found — using random (run Phase 3 first)[/yellow]")
        embedding_dim = 128
        n = 100
        embeddings = np.random.randn(n, embedding_dim).astype(np.float32)
        entity_to_id = {f"e{i}": i for i in range(n)}

    # Build predicate and relation lists from axioms
    pred_names = set()
    rel_names = {"on", "near", "holding", "above", "beside", "behind", "in", "wearing"}
    
    for ax in axioms:
        subj = ax.get("subject", "").lower().replace(" ", "_")
        obj = ax.get("object", "").lower().replace(" ", "_")
        rel = ax.get("relation_type", "")
        
        if subj: pred_names.add(subj)
        if obj: pred_names.add(obj)
        if rel.lower() in rel_names:
            rel_names.add(rel.lower())
        
        if rel == "CapableOf" and obj:
            pred_names.add(f"can_{obj}")

    pred_names |= {"generic_object", "physical_object", "living_thing", "artifact"}
    pred_names = [p for p in pred_names if len(p) > 1]

    model = KGLTNModel(embedding_dim, pred_names, list(rel_names)).to(DEVICE)
    model.load_embeddings(embeddings, entity_to_id)
    n_params = sum(p.numel() for p in model.parameters())
    console.print(f"  Model parameters: {n_params:,}  |  Predicates: {len(pred_names)}")

    # W&B
    wandb_run = None
    wandb_key = os.getenv("WANDB_API_KEY", "")
    if wandb_key and "your_" not in wandb_key:
        try:
            import wandb

            wandb.login(key=wandb_key)
            wandb_run = wandb.init(
                project=os.getenv("WANDB_PROJECT", "kg-ltn-2026"),
                config={
                    "epochs": EPOCHS,
                    "embedding_dim": embedding_dim,
                    "n_axioms": len(axioms),
                    "device": DEVICE,
                },
                name=f"ltn_run_{int(time.time())}",
            )
            console.print(f"  W&B run: {wandb_run.url}")
        except Exception as e:
            console.print(f"  [yellow]W&B failed: {e}[/yellow]")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    history = {"epoch": [], "loss": [], "satisfaction": []}
    best_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        n_ent = model.entity_embeddings.num_embeddings
        idx = torch.randint(0, n_ent, (min(BATCH_SIZE, n_ent),))
        batch = model.entity_embeddings(idx)

        optimizer.zero_grad()
        out = model(batch, axioms[:200])  # cap at 200 axioms per step for speed
        out["loss"].backward()
        optimizer.step()

        loss_val = out["loss"].item()
        sat_val = out["mean_satisfaction"].item()
        history["epoch"].append(epoch)
        history["loss"].append(loss_val)
        history["satisfaction"].append(sat_val)

        if wandb_run:
            wandb_run.log({"loss": loss_val, "satisfaction": sat_val, "epoch": epoch})

        if epoch % 10 == 0 or epoch == 1:
            console.print(
                f"  Epoch {epoch:3d}/{EPOCHS}  loss={loss_val:.4f}  satisfaction={sat_val:.4f}"
            )

        if loss_val < best_loss:
            best_loss = loss_val
            torch.save(
                {
                    "epoch": epoch,
                    "loss": loss_val,
                    "satisfaction": sat_val,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "pred_names": pred_names,
                    "relation_names": list(rel_names),
                    "embedding_dim": embedding_dim,
                },
                CHECKPOINT_DIR / "ltn_best.pt",
            )

    if wandb_run:
        wandb_run.finish()

    with open(LOG_DIR / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    t = Table(title="Training summary")
    t.add_column("Metric", style="bold")
    t.add_column("Value")
    t.add_row("Final loss", f"{history['loss'][-1]:.4f}")
    t.add_row("Final satisfaction", f"{history['satisfaction'][-1]:.4f}")
    t.add_row("Best satisfaction", f"{max(history['satisfaction']):.4f}")
    t.add_row("Axioms", str(len(axioms)))
    t.add_row("Checkpoint", str(CHECKPOINT_DIR / "ltn_best.pt"))
    console.print(t)
    return True


# ── Test support classes ────────────────────────────────────────────────────
class PredicateNetwork(PredicateNet):
    def __init__(self, input_dim, hidden=128):
        super().__init__(input_dim, hidden)


class LTNFormula:
    @staticmethod
    def implies(a, b):
        return torch.clamp(1.0 - a + b, 0.0, 1.0)

    @staticmethod
    def not_(a):
        return 1.0 - a

    @staticmethod
    def and_(a, b):
        return a * b


class NeurosymbolicLTN(KGLTNModel):
    def __init__(self, embedding_dim, predicate_names, relation_names=None):
        super().__init__(embedding_dim, predicate_names)
        self.relation_names = relation_names or []

    def compute_axiom_satisfaction(self, axiom, batch):
        return self.axiom_satisfaction(axiom, batch)


# ── Main ───────────────────────────────────────────────────────────────────
def main():
    console.print(
        Panel.fit(
            "[bold]KG-LTN 2026 — Phase 4: FOL Axiom Generation + LTN Training[/bold]",
            border_style="#FFBF00",
        )
    )

    load_pipeline_axioms()
    axioms = combine_axioms()
    run_ltn_training(axioms)

    console.print()
    console.print(
        Panel("[bold green]Phase 4 complete![/bold green]\n"
            "Run next: [bold]python scripts/evaluate.py[/bold]",
            border_style="green"))


if __name__ == "__main__":
    main()
