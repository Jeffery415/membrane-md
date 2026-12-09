"""Thin wrapper around the GROMACS command line.

Everything that shells out goes through `run()`, so module loading, logging and
error reporting are handled in one place. Two GROMACS quirks are worth knowing
and are worked around here and in `index.py`:

*   A pipeline such as `gmx ... | tail` hides a non-zero exit status, which is
    how a broken `gmx select` can look like a success. `run()` therefore never
    pipes and always checks the return code.
*   Selection wildcards must be quoted inside the selection string itself
    (`name "H*"`, not `name H*`), and `NAME = expr` defines a *variable*, not a
    named selection -- a named selection is `"NAME" expr`.
"""
from __future__ import annotations

import os
import shlex
import subprocess
import textwrap

# Loading the module inside the shell makes the pipeline work the same way from
# a login node, a batch script and a subprocess, where `module` is not a
# function in a non-interactive shell.
MODULE_PRELUDE = """\
if [ -n "${MEMBRANEMD_GMX_MODULE:-}" ]; then
  if [ -f /etc/profile.d/lmod.sh ]; then . /etc/profile.d/lmod.sh; fi
  module unload GROMACS >/dev/null 2>&1 || true
  module load "$MEMBRANEMD_GMX_MODULE" >/dev/null 2>&1 || true
fi
"""


class GmxError(RuntimeError):
    def __init__(self, cmd: str, rc: int, log: str):
        self.cmd, self.rc, self.log = cmd, rc, log
        tail = "\n".join(log.splitlines()[-30:])
        super().__init__(f"command failed (rc={rc}):\n  {cmd}\n--- output tail ---\n{tail}")


class Gmx:
    """Runs `gmx` subcommands in a given directory.

    Parameters
    ----------
    module:
        Environment module to load before each call, e.g.
        ``all/GROMACS/2024.6-CUDA-12.1.1-PLUMED-2.9.4``. ``None`` uses whatever
        ``gmx`` is already on PATH.
    binary:
        Name or absolute path of the executable (default ``gmx``).
    """

    def __init__(self, module: str | None = None, binary: str = "gmx",
                 logdir: str | None = None, dry_run: bool = False):
        self.module = module
        self.binary = binary
        self.logdir = logdir
        self.dry_run = dry_run
        if logdir:
            os.makedirs(logdir, exist_ok=True)

    # -- core ------------------------------------------------------------
    def run(self, args: list[str], cwd: str, stdin: str | None = None,
            log: str | None = None, env: dict[str, str] | None = None) -> str:
        """Run one `gmx` subcommand. Returns combined stdout+stderr.

        `stdin` is fed to the command, for the tools that ask for index groups
        interactively. Group *numbers* are preferred over names there: name
        matching in `gmx make_ndx` is substring-based and silently drops groups
        whose names contain characters like `-` (see docs/GOTCHAS.md).
        """
        cmd = " ".join([self.binary] + [shlex.quote(a) for a in args])
        script = MODULE_PRELUDE + cmd
        shown = f"(cd {cwd} && {cmd})"
        if self.dry_run:
            return f"[dry-run] {shown}"

        full_env = dict(os.environ)
        if self.module:
            full_env["MEMBRANEMD_GMX_MODULE"] = self.module
        # GMXLIB makes the local amber14sb.ff / slip.ff directories visible.
        full_env.setdefault("GMXLIB", cwd)
        if env:
            full_env.update(env)

        proc = subprocess.run(
            ["bash", "-c", script], cwd=cwd, env=full_env,
            input=stdin, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out = proc.stdout or ""
        if log and self.logdir:
            with open(os.path.join(self.logdir, log), "w") as fh:
                fh.write(f"$ {shown}\n")
                if stdin:
                    fh.write(f"--- stdin ---\n{stdin}\n")
                fh.write(out)
        if proc.returncode != 0:
            raise GmxError(shown, proc.returncode, out)
        return out

    # -- convenience -----------------------------------------------------
    def version(self, cwd: str = ".") -> str:
        out = self.run(["--version"], cwd=cwd)
        for line in out.splitlines():
            if line.startswith("GROMACS version"):
                return line.split(":", 1)[1].strip()
        return "unknown"

    def pdb2gmx(self, cwd: str, pdb: str, out_gro: str, top: str, posre: str,
                forcefield: str, water: str = "none",
                disulfides: str = "decline", log: str | None = None,
                gmxlib: str | None = None) -> str:
        """Run pdb2gmx.

        `disulfides` controls the `-ss` prompt:
          'decline' -- answer no to every detected SS bond (keeps CYS reduced),
          'accept'  -- answer yes (builds CYX),
          'auto'    -- do not pass -ss, let pdb2gmx decide from distance.

        Declining matters when a model carries a disulfide that the reference
        topology does not: accepting it silently changes the construct and the
        topology stops being comparable.

        `gmxlib` is prepended to GMXLIB. A reference system usually ships its
        own copy of the force field (a stock amber14sb will not contain the
        lipid types), so pdb2gmx has to be pointed at that directory.
        """
        args = ["pdb2gmx", "-f", pdb, "-o", out_gro, "-p", top, "-i", posre,
                "-ff", forcefield, "-water", water, "-ignh"]
        stdin = None
        if disulfides in ("decline", "accept"):
            args.append("-ss")
            # one answer per prompt; pdb2gmx re-reads until it has them all
            stdin = ("n\n" if disulfides == "decline" else "y\n") * 64
        elif disulfides != "auto":
            raise ValueError(f"disulfides={disulfides!r}")
        env = {"GMXLIB": f"{cwd}:{gmxlib}"} if gmxlib else None
        return self.run(args, cwd=cwd, stdin=stdin, log=log, env=env)


def parse_total_charge(pdb2gmx_output: str) -> float | None:
    """Pull the 'Total charge' pdb2gmx reports, for cross-checking."""
    for line in reversed(pdb2gmx_output.splitlines()):
        if "Total charge" in line:
            for tok in line.split():
                try:
                    return float(tok)
                except ValueError:
                    continue
    return None


def write_xvg_note(path: str, text: str) -> None:
    """Prepend a provenance comment to an xvg-less data file."""
    with open(path) as fh:
        body = fh.read()
    with open(path, "w") as fh:
        fh.write(textwrap.indent(text.strip(), "# ") + "\n" + body)
