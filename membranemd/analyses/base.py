"""The extension point for analyses.

An analysis is a small class that says what GROMACS commands it needs, parses
its own output, and formats a table. Nothing else in the pipeline knows what
any particular analysis measures, so adding one does not touch the pipeline.

To add an analysis:

    from membranemd.analyses import Analysis, Pass, register

    @register
    class Gyration(Analysis):
        type = "gyration"

        def passes(self, ctx):
            return [Pass(args=["gyrate", "-s", ctx.tpr, "-f", ctx.xtc,
                               "-n", ctx.system_ndx, "-o", "gyrate.xvg",
                               "-xvg", "none"],
                         stdin="Protein\n", outputs=["gyrate.xvg"],
                         log="gyrate.log")]

        def summarise(self, ctx):
            a = self.load(ctx, "gyrate.xvg")
            m = a[:, 0] >= ctx.equilibrate_ns
            return {"rg_nm_mean": float(a[m, 1].mean())}

        def format(self, rows):
            out = ["", "radius of gyration (nm)"]
            for tag, r in rows:
                out.append(f"  {tag:24s} {r['rg_nm_mean']:.3f}")
            return "\n".join(out)

Put it in `membranemd/analyses/` and import it in `analyses/__init__.py`, or
keep it anywhere importable and list the module under `plugins:` in the config
-- the pipeline imports those before resolving analysis types, so a plugin needs
no change to this package at all.

Conventions worth following
---------------------------
*   Keep every output file inside `ctx.outdir`; the runner creates it.
*   Return plain floats/ints/strings from `summarise`, so results are
    JSON- and CSV-serialisable without special cases.
*   Respect `ctx.equilibrate_ns` for means, but report maxima and extremes
    over the whole trajectory -- discarding the frame where something
    interesting happened is rarely what anyone wants.
*   Prefer one pass over many. A microsecond of a 110k-atom system is ~8 GB,
    so each extra read costs minutes per replica. If several measurements can
    share a `gmx distance` call, put them in one `Pass`.
*   `summarise` must tolerate a trajectory that is still being written: use
    `self.load`, which drops a truncated final line.
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Pass:
    """One GROMACS invocation.

    args
        The `gmx` subcommand and its arguments, without the `gmx` itself.
    stdin
        Text fed to the command, for tools that prompt for index groups.
        Prefer group *names* here only when they are safe; see
        docs/GOTCHAS.md on `make_ndx` name matching.
    outputs
        Files the command must produce, relative to `ctx.outdir`. The runner
        uses these to decide whether the pass can be skipped on a re-run.
    """

    args: list[str]
    outputs: list[str]
    stdin: str | None = None
    log: str | None = None


@dataclass
class Context:
    """Everything an analysis is given about one replica."""

    tpr: str
    xtc: str
    outdir: str
    system_ndx: str
    replica_dir: str
    ligand_resname: str | None
    equilibrate_ns: float = 0.0
    options: dict[str, Any] = field(default_factory=dict)

    def path(self, name: str) -> str:
        return os.path.join(self.outdir, name)


class Analysis(ABC):
    """Base class for an analysis. Subclasses set `type` and are registered."""

    #: key used in the config's `analyses:` list
    type: str = ""

    def __init__(self, spec: dict[str, Any] | None = None):
        self.spec = dict(spec or {})
        self.name = self.spec.get("name", self.type)

    # -- interface -------------------------------------------------------
    @abstractmethod
    def passes(self, ctx: Context) -> list[Pass]:
        """GROMACS commands needed, in order."""

    @abstractmethod
    def summarise(self, ctx: Context) -> dict[str, Any]:
        """Scalar results for one replica, parsed from this analysis' outputs."""

    def format(self, rows: list[tuple[str, dict]]) -> str:
        """Table for the report. Default prints every scalar."""
        if not rows:
            return ""
        keys = [k for k in rows[0][1] if isinstance(rows[0][1][k], (int, float))]
        out = ["", self.name]
        out.append("  " + f"{'replica':24s}" + "".join(f"{k:>18s}" for k in keys))
        for tag, r in rows:
            out.append("  " + f"{tag:24s}"
                       + "".join(f"{r.get(k, float('nan')):>18.3f}" for k in keys))
        return "\n".join(out)

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def load(ctx: Context, name: str) -> np.ndarray:
        """Read an `-xvg none` data file, dropping a truncated final line."""
        rows: list[list[float]] = []
        width: int | None = None
        with open(ctx.path(name)) as fh:
            for line in fh:
                line = line.strip()
                if not line or line[0] in "#@":
                    continue
                f = line.split()
                if width is None:
                    width = len(f)
                if len(f) != width:
                    continue
                try:
                    rows.append([float(x) for x in f])
                except ValueError:
                    continue
        if not rows:
            raise ValueError(f"{ctx.path(name)}: no numeric data")
        return np.asarray(rows)

    def window(self, ctx: Context, a: np.ndarray) -> np.ndarray:
        """Boolean mask selecting the frames after `equilibrate_ns`."""
        m = a[:, 0] >= ctx.equilibrate_ns
        if not m.any():
            raise ValueError(
                f"{self.name}: equilibrate_ns={ctx.equilibrate_ns} discards the "
                f"whole trajectory (last frame {a[-1, 0]:.1f} ns)")
        return m

    def selection(self, key: str, default: str | None = None) -> str:
        """A selection string from this analysis' spec.

        Accepts either a raw GROMACS selection string or a
        ``{resname: ..., atoms: [...]}`` mapping, so a config can use whichever
        is clearer.
        """
        val = self.spec.get(key, default)
        if val is None:
            raise KeyError(f"{self.type}: '{key}' is required")
        if isinstance(val, str):
            return val
        if isinstance(val, dict):
            parts = []
            if "resname" in val:
                parts.append(f"resname {val['resname']}")
            if "resid" in val:
                parts.append(f"resid {val['resid']}")
            if "atoms" in val:
                atoms = val["atoms"]
                if isinstance(atoms, str):
                    atoms = atoms.split()
                parts.append("name " + " ".join(atoms))
            if not parts:
                raise KeyError(f"{self.type}.{key}: nothing to select on")
            return " and ".join(parts)
        raise TypeError(f"{self.type}.{key}: expected a string or a mapping")
