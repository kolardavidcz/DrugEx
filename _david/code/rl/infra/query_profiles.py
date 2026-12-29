"""Production query-profile registry, chemistry diagnostics, and conformer decision rules.

Provides the sacred-core persistence and selection contract shared between offline
pre-benchmark calibration (``_david.code.analysis.conformer_prebench``) and live RL training
(``python -m _david.code.rl --profile <slug>``):

1. **Content-addressed artifact bundles** in ``_david/data/cache/query_profiles/<slug>_<key8>/``
   storing full ``K x C`` alignment tensors, interactive 3D surface HTML reports, and Markdown
   summaries.
2. **Human-reviewable registry** in ``_david/data/query_profiles/registry.json`` recording
   calibrated or human-approved ``(K, C, I, equalize_stereo_confs, reference_rmsd)`` presets
   guarded by canonical-SMILES SHA-256 checksums so corrupted or mismatched records fail fast.
3. **First-principles decision rules** (``select_reference_k``, ``select_candidate_c``,
   ``diagnose_query_warnings``) grounded in held-out self-recovery elbows, PubChem3D
   ``RMSD_pred`` (Bolton et al. 2011; Kim et al. 2013), Signal-to-Decoy Margin / Mode-2
   enrichment knees (Kim et al. 2012; McNutt et al. 2023), and medicinal-chemistry safeguards.

Kept strictly inside ``_david.code.rl.infra`` (imports only stdlib + RDKit + ``_david.code.rl``)
so the acyclic package boundary remains intact.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from _david.code.rl.config import (
    CANONICALIZE_TAUTOMER,
    COLOR_FFS,
    CONFORMER_ENGINES,
    PROJECT_ROOT,
    Config,
)
from _david.code.rl.infra.provenance import atomic_write_text
from _david.code.rl.scorers.conformers import pubchem3d_rmsd_cutoff
from drugex.training.scorers.conformer_generators import _RDKIT_TAUTOMER_ENUMERATOR

QUERY_PROFILES_DIR = PROJECT_ROOT / "_david" / "data" / "query_profiles"
QUERY_PROFILE_REGISTRY = QUERY_PROFILES_DIR / "registry.json"
QUERY_PROFILE_CACHE_DIR = PROJECT_ROOT / "_david" / "data" / "cache" / "query_profiles"
PROFILE_SCHEMA_VERSION = 1

_VALID_STATUSES = frozenset({"auto_calibrated", "approved"})
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_PHENOL_SMARTS = Chem.MolFromSmarts("[OX2H]c1ccccc1")
_CARBOXYLIC_ACID_SMARTS = Chem.MolFromSmarts("[CX3](=O)[OX2H1]")
_NON_AROM_SP3_RING_SMARTS = Chem.MolFromSmarts("[R;!a;^3]")


def slugify_query_name(name: str) -> str:
    """Normalize a human medicine/query name into a filesystem-safe lowercase slug."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    slug = cleaned[:64] if cleaned else "query"
    if not slug[0].isalnum():
        slug = f"q_{slug}"[:64]
    return slug


def canonicalize_query_smiles(smiles: str) -> tuple[Chem.Mol, str, str]:
    """Parse and tautomer-standardize ``smiles`` while preserving input stereochemistry.

    Returns ``(mol, canonical_isomeric_smiles, achiral_smiles)``.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Query SMILES does not parse: {smiles!r}")
    work = Chem.Mol(mol)
    expected = Chem.MolToSmiles(mol, isomericSmiles=True)
    if CANONICALIZE_TAUTOMER:
        try:
            canon = _RDKIT_TAUTOMER_ENUMERATOR.Canonicalize(work)
            if canon is not None and Chem.MolToSmiles(canon, isomericSmiles=True) == expected:
                work = canon
        except Exception:
            pass
    return (
        work,
        Chem.MolToSmiles(work, isomericSmiles=True),
        Chem.MolToSmiles(work, isomericSmiles=False),
    )


def smiles_sha256(canonical_smiles: str) -> str:
    """SHA-256 hex digest of a canonical isomeric query SMILES."""
    return hashlib.sha256(canonical_smiles.encode("utf-8")).hexdigest()


def profile_cache_key(
    canonical_smiles: str,
    *,
    color_ff: str = "fdef",
    alignment_shape_weight: float = 0.5,
    conformer_engine: str = "ETKDGv3",
) -> str:
    """Deterministic 8-char content key for a query calibration cache directory."""
    eng_suffix = "" if conformer_engine == "ETKDGv3" else f"|{conformer_engine}"
    payload = (
        f"v{PROFILE_SCHEMA_VERSION}|{canonical_smiles}|{color_ff}"
        f"|{alignment_shape_weight:.4f}{eng_suffix}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]


@dataclass(frozen=True)
class QueryProfileRecord:
    """Immutable calibrated or human-approved 3D conformer profile for one query molecule."""

    slug: str
    name: str
    smiles: str
    smiles_sha256: str
    status: str = "auto_calibrated"
    color_ff: str = "fdef"
    alignment_shape_weight: float = 0.5
    reference_conformers: int = 4
    max_conformers: int = 20
    max_isomers: int = 4
    equalize_stereo_confs: bool = False
    reference_rmsd: float | None = None
    reference_attempts: int = 250
    conformer_engine: str = "ETKDGv3"
    evidence: dict[str, Any] = dataclasses.field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    calibrated_at: str = ""
    artifact_dir: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        if not _SLUG_RE.fullmatch(self.slug):
            raise ValueError(f"invalid profile slug {self.slug!r}")
        if self.status not in _VALID_STATUSES:
            raise ValueError(f"status must be in {sorted(_VALID_STATUSES)}, got {self.status!r}")
        if self.color_ff not in COLOR_FFS:
            raise ValueError(f"color_ff must be in {COLOR_FFS}, got {self.color_ff!r}")
        if self.conformer_engine not in CONFORMER_ENGINES:
            raise ValueError(
                f"conformer_engine must be in {CONFORMER_ENGINES}, got {self.conformer_engine!r}"
            )
        if not 0.0 <= self.alignment_shape_weight <= 1.0:
            raise ValueError("alignment_shape_weight must be in [0, 1]")
        if self.reference_conformers < 1 or self.max_conformers < 1 or self.max_isomers < 1:
            raise ValueError("reference_conformers, max_conformers, and max_isomers must be >= 1")
        if self.reference_attempts < self.reference_conformers:
            raise ValueError("reference_attempts must be >= reference_conformers")
        if self.reference_rmsd is not None and (
            not math.isfinite(self.reference_rmsd) or self.reference_rmsd <= 0.0
        ):
            raise ValueError("reference_rmsd must be None or a finite value > 0")
        mol = Chem.MolFromSmiles(self.smiles)
        if mol is None:
            raise ValueError(f"profile smiles does not parse: {self.smiles!r}")
        expected_hash = smiles_sha256(self.smiles)
        if self.smiles_sha256 != expected_hash:
            raise ValueError(
                f"profile {self.slug!r} smiles_sha256 mismatch: expected {expected_hash}, "
                f"got {self.smiles_sha256}"
            )

    def to_config_overrides(self) -> dict[str, Any]:
        """Return ``Config`` keyword overrides encoded by this query profile."""
        return {
            "reference_smiles": self.smiles,
            "conformer_engine": self.conformer_engine,
            "color_ff": self.color_ff,
            "alignment_shape_weight": self.alignment_shape_weight,
            "reference_conformers": self.reference_conformers,
            "max_conformers": self.max_conformers,
            "max_isomers": self.max_isomers,
            "equalize_stereo_confs": self.equalize_stereo_confs,
            "reference_rmsd": self.reference_rmsd,
            "reference_attempts": self.reference_attempts,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize into a JSON-compatible dictionary."""
        return {
            "schema_version": PROFILE_SCHEMA_VERSION,
            "slug": self.slug,
            "name": self.name,
            "smiles": self.smiles,
            "smiles_sha256": self.smiles_sha256,
            "status": self.status,
            "color_ff": self.color_ff,
            "alignment_shape_weight": self.alignment_shape_weight,
            "reference_conformers": self.reference_conformers,
            "max_conformers": self.max_conformers,
            "max_isomers": self.max_isomers,
            "equalize_stereo_confs": self.equalize_stereo_confs,
            "reference_rmsd": self.reference_rmsd,
            "reference_attempts": self.reference_attempts,
            "conformer_engine": self.conformer_engine,
            "evidence": dict(self.evidence),
            "warnings": list(self.warnings),
            "calibrated_at": self.calibrated_at,
            "artifact_dir": self.artifact_dir,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> QueryProfileRecord:
        """Deserialize and integrity-verify a :class:`QueryProfileRecord`."""
        return cls(
            slug=str(data["slug"]),
            name=str(data["name"]),
            smiles=str(data["smiles"]),
            smiles_sha256=str(data["smiles_sha256"]),
            status=str(data.get("status", "auto_calibrated")),
            color_ff=str(data.get("color_ff", "fdef")),
            alignment_shape_weight=float(data.get("alignment_shape_weight", 0.5)),
            reference_conformers=int(data["reference_conformers"]),
            max_conformers=int(data["max_conformers"]),
            max_isomers=int(data.get("max_isomers", 4)),
            equalize_stereo_confs=bool(data.get("equalize_stereo_confs", False)),
            reference_rmsd=(
                None if data.get("reference_rmsd") is None else float(data["reference_rmsd"])
            ),
            reference_attempts=int(data.get("reference_attempts", 250)),
            conformer_engine=str(data.get("conformer_engine") or "ETKDGv3"),
            evidence=dict(data.get("evidence", {})),
            warnings=tuple(str(w) for w in data.get("warnings", ())),
            calibrated_at=str(data.get("calibrated_at", "")),
            artifact_dir=str(data.get("artifact_dir", "")),
            notes=str(data.get("notes", "")),
        )


def diagnose_query_warnings(
    mol: Chem.Mol,
    *,
    n_butina_clusters: int | None = None,
    max_isomers: int = 4,
    stereo_truncation_gap: float | None = None,
) -> tuple[str, ...]:
    """Emit structured medicinal-chemistry and 3D-sampling warnings for a query molecule."""
    warnings: list[str] = []
    nr = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
    nara = len(mol.GetSubstructMatches(_NON_AROM_SP3_RING_SMARTS))
    er = nr + nara / 5.0
    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
    n_chiral = len(centers)
    n_unassigned = sum(1 for _, tag in centers if tag == "?")
    n_phenols = len(mol.GetSubstructMatches(_PHENOL_SMARTS))
    n_acids = len(mol.GetSubstructMatches(_CARBOXYLIC_ACID_SMARTS))

    if n_phenols >= 3:
        warnings.append(
            f"POLYPHENOL_PROTONATION: {n_phenols} phenolic -OH groups detected; keep PROTONATE=False "
            "(Dimorphite-DL over-deprotonates polyphenols at pH 7.4 and wipes H-bond donors)."
        )
    if n_acids >= 1:
        warnings.append(
            f"CARBOXYLIC_ACID_IONIZATION: {n_acids} carboxylic acid(s) detected; PROTONATE=False "
            "scores neutral -COOH during RL (ColorT=0.278 vs -COO- under BaseFeatures.fdef); "
            "verify deprotonated carboxylate pharmacophore post-hoc."
        )
    if n_unassigned > 0:
        warnings.append(
            f"UNASSIGNED_QUERY_STEREO: query SMILES has {n_unassigned} unspecified stereocenter(s); "
            "specify the bioactive enantiomer if known, otherwise reference bank spans enumerated isomers."
        )
    if 2**n_chiral > max_isomers:
        gap_note = (
            f" (measured I=all vs I={max_isomers} self-recovery gap: {stereo_truncation_gap:+.3f} ComboT)"
            if stereo_truncation_gap is not None
            else ""
        )
        warnings.append(
            f"STEREO_ENUMERATION_CAP: {n_chiral} chiral centers ({2**n_chiral} stereoisomers) "
            f"exceed max_isomers={max_isomers}{gap_note}; stereo-blind 2D SMILES candidates cannot "
            "enumerate every stereoisomer without raising max_isomers."
        )
    if nr >= 7 or er >= 8.0:
        warnings.append(
            f"HIGH_FLEXIBILITY_QUERY: N_R={nr}, N_ER={er:.1f} (exponential conformational space, "
            "Borodina 2007); requires larger K (6-8) and/or coarsened RMSD cutoff."
        )
    elif nr == 0 and (n_butina_clusters is not None and n_butina_clusters <= 2):
        warnings.append(
            f"RIGID_QUERY: N_R=0 with only {n_butina_clusters} Butina cluster(s) at "
            f"RMSD_pred={pubchem3d_rmsd_cutoff(mol):.1f} A; K=1 suffices without wasted alignments."
        )
    return tuple(warnings)


def select_reference_k(
    panel_a_butina: Sequence[Mapping[str, Any]],
    *,
    rmsd_pred: float,
    k_cap: int = 8,
    min_coverage_pct: float = 80.0,
    min_marginal_p10_per_ref: float = 0.025,
) -> tuple[int, str]:
    """Select reference bank size ``K`` from held-out self-recovery and cluster coverage.

    Decision rule (pure, deterministic, molecule-adaptive):
    1. Filter evaluated rows to ``K_effective <= k_cap`` (deduplicated by ``K_effective``).
    2. First check if any ``K`` achieves **both** ``pool_coverage_pct >= min_coverage_pct``
       (default ``80%``) **and** ``holdout_p90_rmsd <= max(1.0, 1.5 * rmsd_pred)``. If so,
       choose the smallest such ``K`` (captures rigid ``K=1`` and 4-basin ``EGCG K=4`` without
       stopping prematurely on a borderline 75% cliff).
    3. Otherwise (highly flexible queries where ``80%`` is unattainable at ``rmsd_pred`` within
       ``k_cap``), walk upward from ``K = 1`` and stop at the Pareto elbow where adding the
       next step increases worst-basin ``holdout_p10_combo`` by less than
       ``min_marginal_p10_per_ref`` per extra reference conformer (minimum ``K >= 4`` when
       available and ``holdout_p90_rmsd > 1.5``).
    """
    if not panel_a_butina:
        return 1, "fallback K=1 (no Panel A rows)"

    # Deduplicate by K_effective keeping the earliest requested K
    by_eff: dict[int, Mapping[str, Any]] = {}
    for row in sorted(panel_a_butina, key=lambda r: int(r["K_requested"])):
        k_eff = int(row["K_effective"])
        if k_eff <= k_cap and k_eff not in by_eff:
            by_eff[k_eff] = row
    rows = [by_eff[k] for k in sorted(by_eff)]
    if not rows:
        first_k = int(panel_a_butina[0]["K_effective"])
        return first_k, f"capped at available K={first_k}"

    rmsd_target = max(1.0, round(1.5 * float(rmsd_pred), 2))
    for row in rows:
        cov = float(row.get("pool_coverage_pct", -1.0))
        p90_rms = float(row.get("holdout_p90_rmsd", 99.0))
        k_eff = int(row["K_effective"])
        if cov >= min_coverage_pct and p90_rms <= rmsd_target:
            return (
                k_eff,
                f"coverage-and-RMSD criterion met at K={k_eff} "
                f"(cov={cov:.1f}% >= {min_coverage_pct:.0f}%, p90_RMSD={p90_rms:.2f} A <= {rmsd_target:.2f} A)",
            )

    # Flexible-molecule fallback: Pareto elbow on marginal p10 gain per added reference
    chosen = rows[-1]
    for idx in range(len(rows) - 1):
        cur, nxt = rows[idx], rows[idx + 1]
        k_cur, k_nxt = int(cur["K_effective"]), int(nxt["K_effective"])
        dp10 = (float(nxt["holdout_p10_combo"]) - float(cur["holdout_p10_combo"])) / max(
            1, k_nxt - k_cur
        )
        p90_rms = float(cur.get("holdout_p90_rmsd", 99.0))
        if dp10 < min_marginal_p10_per_ref and (k_cur >= 4 or p90_rms <= rmsd_target):
            chosen = cur
            break
    k_sel = int(chosen["K_effective"])
    return (
        k_sel,
        f"flexible-query Pareto elbow at K={k_sel} "
        f"(cov={float(chosen.get('pool_coverage_pct', -1.0)):.1f}%, "
        f"p10={float(chosen['holdout_p10_combo']):.3f}, "
        f"p90_RMSD={float(chosen['holdout_p90_rmsd']):.2f} A; "
        f"marginal p10 gain < {min_marginal_p10_per_ref:.3f}/ref)",
    )


def select_candidate_c(
    c_rows: Sequence[Mapping[str, Any]],
    *,
    metric_key: str = "signal_to_decoy_margin",
    c_min: int = 5,
    c_preferred_cap: int = 25,
    tolerance: float = 0.02,
    override_gain: float = 0.05,
) -> tuple[int, str]:
    """Select candidate conformer budget ``C`` from a Signal-to-Decoy Margin or Mode-2 AUC curve.

    Follows McNutt et al. (2023) ``[BENCHMARKED PARAMETER]`` (`68/102` targets peak at ``C <= 25``):
    - Finds the best score ``M_cap`` among ``C <= c_preferred_cap``.
    - Allows ``C > c_preferred_cap`` ONLY if it beats ``M_cap`` by at least ``override_gain``
      (filtering out single-seed noise blips at ``C = 50``).
    - Selects the smallest ``C >= c_min`` within ``tolerance`` of the target peak so rigid
      molecules avoid unnecessary conformer inflation and compute cost.
    """
    if not c_rows:
        return 20, "fallback C=20 (no Panel B rows)"

    ordered = sorted(c_rows, key=lambda r: int(r["C"]))
    capped = [r for r in ordered if int(r["C"]) <= c_preferred_cap] or ordered
    best_capped = max(capped, key=lambda r: float(r[metric_key]))
    best_all = max(ordered, key=lambda r: float(r[metric_key]))

    use_full = (
        float(best_all[metric_key]) - float(best_capped[metric_key]) >= override_gain
        and int(best_all["C"]) > c_preferred_cap
    )
    pool = ordered if use_full else capped
    peak_val = float((best_all if use_full else best_capped)[metric_key])

    eligible = [r for r in pool if int(r["C"]) >= c_min] or pool
    chosen = eligible[-1]
    for row in eligible:
        if float(row[metric_key]) >= peak_val - tolerance:
            chosen = row
            break
    c_sel = int(chosen["C"])
    return (
        c_sel,
        f"smallest C >= {c_min} within {tolerance:.2f} of {metric_key} peak "
        f"({float(chosen[metric_key]):.3f} vs peak {peak_val:.3f} in C <= "
        f"{int(pool[-1]['C'])})",
    )


def load_registry(path: Path = QUERY_PROFILE_REGISTRY) -> dict[str, QueryProfileRecord]:
    """Load all calibrated/approved query profiles from ``registry.json``."""
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    profiles_raw = raw.get("profiles", raw) if isinstance(raw, dict) else {}
    return {
        slug: QueryProfileRecord.from_dict(entry)
        for slug, entry in profiles_raw.items()
    }


def save_profile(
    record: QueryProfileRecord,
    *,
    registry_path: Path = QUERY_PROFILE_REGISTRY,
    preserve_approved: bool = True,
) -> Path:
    """Atomically upsert ``record`` into ``registry.json``.

    When ``preserve_approved=True`` and an existing ``approved`` record exists with the same
    slug and ``smiles_sha256``, an ``auto_calibrated`` call updates evidence/warnings/artifact_dir
    without overwriting human-approved ``(K, C, I, equalize_stereo_confs, reference_rmsd)``.
    """
    existing = load_registry(registry_path)
    prev = existing.get(record.slug)
    to_write = record
    if preserve_approved and prev is not None and prev.status == "approved":
        if prev.smiles_sha256 != record.smiles_sha256:
            raise ValueError(
                f"refusing to overwrite approved profile {record.slug!r} "
                f"(smiles_sha256={prev.smiles_sha256}) with a different molecule "
                f"(smiles_sha256={record.smiles_sha256}); pick a distinct --slug or pass preserve_approved=False"
            )
        if record.status != "approved":
            merged_evidence = dict(record.evidence)
            merged_evidence["auto_recommended_k"] = record.reference_conformers
            merged_evidence["auto_recommended_c"] = record.max_conformers
            to_write = dataclasses.replace(
                prev,
                evidence=merged_evidence,
                warnings=record.warnings,
                calibrated_at=record.calibrated_at or prev.calibrated_at,
                artifact_dir=record.artifact_dir or prev.artifact_dir,
            )

    existing[to_write.slug] = to_write
    payload = {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "profiles": {slug: existing[slug].to_dict() for slug in sorted(existing)},
    }
    atomic_write_text(registry_path, json.dumps(payload, indent=2) + "\n")
    return registry_path


def load_profile(
    name_or_path: str | Path,
    *,
    registry_path: Path = QUERY_PROFILE_REGISTRY,
) -> QueryProfileRecord:
    """Resolve a profile by registry slug or explicit JSON file path."""
    candidate = Path(name_or_path)
    if candidate.is_file():
        return QueryProfileRecord.from_dict(json.loads(candidate.read_text(encoding="utf-8")))
    slug = slugify_query_name(str(name_or_path))
    registry = load_registry(registry_path)
    if slug not in registry:
        avail = ", ".join(sorted(registry)) or "(none)"
        raise KeyError(
            f"unknown query profile {name_or_path!r} (normalized {slug!r}); "
            f"registered profiles in {registry_path}: {avail}"
        )
    return registry[slug]


def apply_profile_to_config(
    profile: QueryProfileRecord,
    cli_overrides: Sequence[str] = (),
) -> Config:
    """Build a :class:`Config` from ``profile`` with explicit ``--set`` overrides taking precedence."""
    from _david.code.rl.config import coerce_field_value

    fields = {f.name: f for f in dataclasses.fields(Config)}
    values: dict[str, Any] = dict(profile.to_config_overrides())
    for item in cli_overrides:
        name, sep, raw = item.partition("=")
        name = name.strip()
        if not sep:
            raise SystemExit(f"--set expects name=value, got {item!r}")
        if name not in fields:
            raise SystemExit(f"unknown setting {name!r}. Valid: {', '.join(sorted(fields))}")
        values[name] = coerce_field_value(fields[name], raw.strip())
    return Config(**values)
