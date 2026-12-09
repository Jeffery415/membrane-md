"""Configuration loading and validation.

A run is described by one YAML file: paths, protonation, run lengths, and the
analyses to perform. Adding a target means writing a config, not editing code.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised for a config that cannot produce a valid run."""


@dataclass
class Protonation:
    """How protonation states are decided for the protein.

    Three sources, applied in this order, each overriding the last:

    1.  whatever is already in the model PDB;
    2.  `from_reference` -- a construct PDB whose residue names are copied
        across by position, which is how a new model is made comparable to an
        existing run;
    3.  `states` -- an explicit `{resid: resname}` mapping.

    `states` is the editable layer and always wins, so one residue can be
    changed without touching the reference. Every change is checked against the
    model's own chemistry: an entry that would turn a residue into a *different
    amino acid* is an error, not a silent substitution.

    `require_explicit` refuses to run unless every non-standard state in the
    final set is listed in `states`. Use it when the states matter enough that
    they should be visible in the config rather than inherited silently.
    """

    from_reference: str | None = None
    states: dict[int, str] = field(default_factory=dict)
    require_explicit: bool = False

    @staticmethod
    def parse(d: Any, legacy: dict | None = None) -> "Protonation":
        legacy = legacy or {}
        if d is None:
            d = {}
        if not isinstance(d, dict):
            raise ConfigError("protein.protonation must be a mapping")
        states = d.get("states", d.get("overrides")) or legacy.get("overrides") or {}
        if not isinstance(states, dict):
            raise ConfigError(
                "protein.protonation.states must map residue numbers to "
                "residue names, e.g. {622: GLU, 45: HIP}")
        try:
            states = {int(k): str(v).upper() for k, v in states.items()}
        except (TypeError, ValueError) as exc:
            raise ConfigError(
                "protein.protonation.states keys must be residue numbers and "
                "values residue names, e.g. {622: GLU, 45: HIP}") from exc
        return Protonation(
            from_reference=d.get("from_reference", legacy.get("reference_pdb")),
            states=states,
            require_explicit=bool(d.get("require_explicit", False)))


@dataclass
class LigandSpec:
    """The ligand, if there is one.

    A system with no ligand omits the `ligand:` section entirely; everything
    downstream checks for that rather than assuming one exists.

    `expect_charge` is the editable counterpart to the protein's protonation
    states. A ligand's charge state lives entirely in its hydrogen count, and a
    wrong one is easy to miss: the topology still builds and the system is still
    neutral overall, because the ion count absorbs the difference. Stating the
    charge you intend turns that into a check.
    """

    resname_model: str
    resname_top: str = "UNL"
    itp: str | None = None            # defaults to <reference>/ligand.itp
    max_built_h: int = 1
    expect_charge: float | None = None
    charge_tolerance: float = 1e-4

    @staticmethod
    def parse(d: Any) -> "LigandSpec | None":
        if not d:
            return None
        if "resname_model" not in d:
            raise ConfigError("ligand.resname_model is required")
        return LigandSpec(
            resname_model=d["resname_model"],
            resname_top=d.get("resname_top", "UNL"),
            itp=d.get("itp"),
            max_built_h=int(d.get("max_built_h", 1)),
            expect_charge=(None if d.get("expect_charge") is None
                           else float(d["expect_charge"])),
            charge_tolerance=float(d.get("charge_tolerance", 1e-4)))


@dataclass
class Config:
    name: str
    workdir: str
    reference: dict[str, Any]
    models: dict[str, str]
    protein: dict[str, Any]
    protonation: Protonation
    ligand: LigandSpec | None
    build: dict[str, Any]
    md: dict[str, Any]
    analysis: dict[str, Any]
    analyses: list[dict[str, Any]]
    plugins: list[str]
    slurm: dict[str, Any]
    source_path: str = ""

    # -- convenience -----------------------------------------------------
    @property
    def replicas(self) -> int:
        return int(self.md.get("replicas", 3))

    @property
    def has_ligand(self) -> bool:
        return self.ligand is not None

    @property
    def ligand_resname(self) -> str | None:
        return self.ligand.resname_top if self.ligand else None

    @property
    def n_protein_atoms(self) -> int:
        return int(self.reference["n_protein_atoms"])

    @property
    def n_ligand_atoms(self) -> int:
        return int(self.reference.get("n_ligand_atoms", 0) or 0)

    def ligand_itp(self) -> str:
        if not self.ligand:
            raise ConfigError("no ligand configured")
        if self.ligand.itp:
            return self.ligand.itp
        return os.path.join(self.reference["dir"], "ligand.itp")

    def model_dir(self, tag: str) -> str:
        return os.path.join(self.workdir,
                            f"{self.build.get('prefix', 'sys')}_{tag}")

    def replica_dir(self, tag: str, replica: int) -> str:
        return os.path.join(self.model_dir(tag), f"replica_{replica}")

    def replica_dirs(self) -> list[tuple[str, int, str]]:
        return [(tag, r, self.replica_dir(tag, r))
                for tag in self.models for r in range(1, self.replicas + 1)]


def _expand(obj: Any) -> Any:
    """Expand `~` in every string in the tree.

    Applied everywhere rather than to a list of known path keys, so a new path
    option cannot be added without its `~` being expanded.
    """
    if isinstance(obj, str):
        return os.path.expanduser(obj) if obj.startswith("~") else obj
    if isinstance(obj, dict):
        return {k: _expand(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand(v) for v in obj]
    return obj


def load(path: str) -> Config:
    """Read and validate a config file."""
    with open(path) as fh:
        raw = _expand(yaml.safe_load(fh))
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    for key in ("name", "workdir", "reference", "models", "md"):
        if key not in raw:
            raise ConfigError(f"{path}: missing required section {key!r}")

    models = raw["models"]
    if not isinstance(models, dict) or not models:
        raise ConfigError("'models' must be a non-empty mapping of tag -> pdb")

    protein = raw.get("protein") or {}
    analyses = raw.get("analyses")
    if analyses is None:
        # a config written before analyses were pluggable: promote its
        # top-level `interactions:` list into one analysis entry
        legacy = raw.get("interactions")
        analyses = []
        if raw.get("ligand"):
            analyses.append({"type": "ligand_rmsd"})
        if legacy:
            analyses.append({"type": "interactions", "pairs": legacy})
    if not isinstance(analyses, list):
        raise ConfigError("'analyses' must be a list")
    for i, entry in enumerate(analyses):
        if not isinstance(entry, dict) or "type" not in entry:
            raise ConfigError(f"analyses[{i}] must be a mapping with a 'type'")

    cfg = Config(
        name=raw["name"],
        workdir=os.path.abspath(os.path.expanduser(raw["workdir"])),
        reference=raw["reference"],
        models=models,
        protein=protein,
        protonation=Protonation.parse(protein.get("protonation"), protein),
        ligand=LigandSpec.parse(raw.get("ligand")),
        build=raw.get("build") or {},
        md=raw["md"],
        analysis=raw.get("analysis") or {},
        analyses=analyses,
        plugins=list(raw.get("plugins") or []),
        slurm=raw.get("slurm") or {},
        source_path=os.path.abspath(path))

    ref_dir = cfg.reference.get("dir")
    if not ref_dir:
        raise ConfigError("reference.dir is required")
    if not os.path.isdir(ref_dir):
        raise ConfigError(f"reference.dir does not exist: {ref_dir}")
    if "n_protein_atoms" not in cfg.reference:
        raise ConfigError("reference.n_protein_atoms is required")
    if cfg.has_ligand and cfg.n_ligand_atoms == 0:
        raise ConfigError(
            "a ligand is configured but reference.n_ligand_atoms is 0 or unset")
    if not cfg.has_ligand and cfg.n_ligand_atoms:
        raise ConfigError(
            f"reference.n_ligand_atoms is {cfg.n_ligand_atoms} but there is no "
            f"`ligand:` section; set it to 0 for an apo system")
    for tag, pdb in cfg.models.items():
        if not os.path.isfile(pdb):
            raise ConfigError(f"model {tag!r}: no such file: {pdb}")
    if cfg.protonation.from_reference and not os.path.isfile(
            cfg.protonation.from_reference):
        raise ConfigError(
            f"protein.protonation.from_reference: no such file: "
            f"{cfg.protonation.from_reference}")
    if cfg.ligand and cfg.ligand.itp and not os.path.isfile(cfg.ligand.itp):
        raise ConfigError(f"ligand.itp: no such file: {cfg.ligand.itp}")
    return cfg
