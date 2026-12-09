"""Command line interface: `membranemd <stage> -c config.yaml`.

Stages are separate commands because the middle of the pipeline is a multi-day
batch job. The intended sequence is

    validate -> prep -> build -> submit -> (wait) -> analyse -> report

with two helpers outside it: `protonation`, which prints the protonation states
a model would get as a config block you can edit, and `analyses`, which lists
the analysis types available, including plugins.

Each stage is idempotent, re-runnable, and checks its inputs rather than
assuming the previous stage ran.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys

import numpy as np

from . import analyses as analysis_registry
from . import index, ligand, md, protein, system
from .analyses import Context
from .config import Config, ConfigError, load
from .gmx import Gmx, GmxError, parse_total_charge

REF_FILES = ("protein.itp", "ligand.itp", "ligand.ff.itp",
             "posre_protein.itp", "posre_ligand.itp")
FF_DIRS = ("amber14sb.ff", "slip.ff")


def _gmx(cfg: Config, logdir: str, dry: bool = False) -> Gmx:
    return Gmx(module=cfg.md.get("gmx_module"), logdir=logdir, dry_run=dry)


def _say(*a):
    print(*a, flush=True)


def _ligand_rows(cfg: Config, prep: str, tag: str):
    """Ligand coordinates (nm) and names, or (None, None) for an apo system."""
    if not cfg.has_ligand:
        return None, None
    rows = system.read_pdb_coords(os.path.join(prep, f"{tag}_ligand.pdb"),
                                  resname=cfg.ligand_resname)
    return np.array([r[3] for r in rows]), [r[2] for r in rows]


def _build_analyses(cfg: Config):
    analysis_registry.load_plugins(cfg.plugins)
    analysis_registry.load_entry_points()
    return [analysis_registry.build(spec) for spec in cfg.analyses]


# -- validate ---------------------------------------------------------------

def cmd_validate(cfg: Config, args) -> int:
    ok = True
    _say(f"config   : {cfg.source_path}")
    _say(f"name     : {cfg.name}")
    _say(f"workdir  : {cfg.workdir}")
    ref = cfg.reference["dir"]
    _say(f"reference: {ref}")
    for f in ("ions.gro", "topol.top"):
        p = os.path.join(ref, f)
        _say(f"   {'ok ' if os.path.exists(p) else 'MISSING'} {f}")
        ok &= os.path.exists(p)
    if not ok:
        _say("\nFAILED")
        return 1

    n_prot, n_lig = cfg.n_protein_atoms, cfg.n_ligand_atoms
    _, ratoms, _ = system.read_gro(os.path.join(ref, "ions.gro"))
    _say(f"   reference has {len(ratoms)} atoms; protein={n_prot}, ligand={n_lig}")
    if n_lig:
        block = {a.resname for a in ratoms[n_prot:n_prot + n_lig]}
        if block != {cfg.ligand_resname}:
            _say(f"   FAIL atoms {n_prot}..{n_prot + n_lig} are {block}, expected "
                 f"{{{cfg.ligand_resname!r}}} -- check reference.n_protein_atoms")
            ok = False
        else:
            _say(f"   ok  ligand block is {cfg.ligand_resname}")
    else:
        _say("   ok  apo system (no ligand configured)")

    if cfg.has_ligand:
        itp = cfg.ligand_itp()
        if os.path.exists(itp):
            q = ligand.itp_charge(itp)
            note = ""
            if cfg.ligand.expect_charge is not None:
                good = abs(q - cfg.ligand.expect_charge) <= cfg.ligand.charge_tolerance
                note = (" (matches expect_charge)" if good
                        else f"   FAIL expected {cfg.ligand.expect_charge:+g}")
                ok &= good
            _say(f"   ligand topology charge {q:+.4f}{note}")
        else:
            _say(f"   FAIL ligand.itp not found: {itp}")
            ok = False

    chain = cfg.protein.get("chain", "A")
    for tag, pdb in cfg.models.items():
        res = protein.read_residues(pdb, chain=chain)
        breaks = protein.check_chain_breaks(pdb, chain=chain)
        extra = ""
        if cfg.has_ligand:
            n = sum(1 for l in open(pdb) if l[:6] in ("HETATM", "ATOM  ")
                    and l[17:20].strip() == cfg.ligand.resname_model)
            extra = f", {n} {cfg.ligand.resname_model} atoms"
            if n == 0:
                _say(f"model {tag}: FAIL no residue named "
                     f"{cfg.ligand.resname_model!r} in this file")
                ok = False
        _say(f"model {tag}: {len(res)} residues chain {chain}{extra}")
        if breaks:
            ok = False
            for a, b, d in breaks:
                _say(f"   FAIL chain break {a}C-{b}N = {d:.2f} A. A model "
                     f"stitched from fragments must be closed before it can "
                     f"replace the reference protein.")
        else:
            _say("   ok  backbone continuous")

    _say("")
    try:
        _say(f"analyses : {', '.join(a.name for a in _build_analyses(cfg)) or '(none)'}")
    except (KeyError, ValueError) as exc:
        _say(f"analyses : FAIL {exc}")
        ok = False

    _say("")
    _say("OK" if ok else "FAILED")
    return 0 if ok else 1


# -- helpers ----------------------------------------------------------------

def cmd_protonation(cfg: Config, args) -> int:
    """Print the states a model would get, as an editable config block."""
    chain = cfg.protein.get("chain", "A")
    tags = args.model or list(cfg.models)
    os.makedirs(cfg.workdir, exist_ok=True)
    out = os.path.join(cfg.workdir, "_protonation_preview.pdb")
    for tag in tags:
        try:
            states = protein.transfer_protonation(
                cfg.models[tag], out,
                reference_pdb=cfg.protonation.from_reference,
                overrides=cfg.protonation.states, chain=chain)
        except protein.ProtonationMismatch as exc:
            _say(f"# {tag}: {exc}")
            return 1
        _say(f"# {tag}: {len(states)} non-standard states")
        _say("# paste under protein.protonation.states and edit as needed")
        _say("protein:")
        _say("  protonation:")
        _say("    states:")
        _say(protein.as_yaml_block(states))
        for name in sorted(set(states.values())):
            if name in protein.EXPLANATION:
                _say(f"    # {name} = {protein.EXPLANATION[name]}")
        _say("")
    if os.path.exists(out):
        os.remove(out)
    return 0


def cmd_analyses(cfg: Config, args) -> int:
    analysis_registry.load_plugins(cfg.plugins)
    analysis_registry.load_entry_points()
    _say("available analysis types:")
    for name in analysis_registry.available():
        cls = analysis_registry.get(name)
        doc = (cls.__doc__ or "").strip().splitlines()
        _say(f"  {name:16s} {doc[0] if doc else ''}")
    _say("")
    _say(f"configured in {os.path.basename(cfg.source_path)}: "
         f"{', '.join(e['type'] for e in cfg.analyses) or '(none)'}")
    if cfg.plugins:
        _say(f"plugin modules loaded: {', '.join(cfg.plugins)}")
    _say("")
    _say("To add one: subclass membranemd.analyses.Analysis, decorate it with")
    _say("@register, and list its module under `plugins:` in the config.")
    _say("See docs/ANALYSES.md.")
    return 0


# -- prep -------------------------------------------------------------------

def cmd_prep(cfg: Config, args) -> int:
    prep = os.path.join(cfg.workdir, "prep")
    os.makedirs(prep, exist_ok=True)
    gmx = _gmx(cfg, os.path.join(cfg.workdir, "logs"), args.dry_run)
    ref = cfg.reference["dir"]
    chain = cfg.protein.get("chain", "A")
    report: dict = {}

    for tag, pdb in cfg.models.items():
        if args.model and tag not in args.model:
            continue
        _say(f"=== {tag} ===")
        prepped = os.path.join(prep, f"{tag}_protein_in.pdb")
        states = protein.transfer_protonation(
            pdb, prepped,
            reference_pdb=cfg.protonation.from_reference,
            overrides=cfg.protonation.states, chain=chain,
            require_explicit=cfg.protonation.require_explicit)
        explicit = sum(1 for k, v in states.items()
                       if cfg.protonation.states.get(k) == v)
        source = ("the reference construct" if cfg.protonation.from_reference
                  else "the model itself")
        _say(f"  protonation: {states}")
        _say(f"               {explicit} of {len(states)} set explicitly in the "
             f"config, the rest from {source}")

        out = gmx.pdb2gmx(
            cwd=prep, pdb=os.path.basename(prepped),
            out_gro=f"{tag}_protein.gro", top=f"{tag}_protein.top",
            posre=f"{tag}_posre_protein.itp",
            forcefield=cfg.protein.get("forcefield", "amber14sb"),
            water=cfg.protein.get("water", "none"),
            disulfides=cfg.protein.get("disulfides", "decline"),
            log=f"pdb2gmx_{tag}.log", gmxlib=ref)
        _say(f"  pdb2gmx: total charge {parse_total_charge(out)}")

        itp = protein.extract_moleculetype(
            os.path.join(prep, f"{tag}_protein.top"),
            os.path.join(prep, f"{tag}_protein.itp"), name_hint=tag)
        diffs = protein.compare_topology_atoms(os.path.join(ref, "protein.itp"), itp)
        if diffs:
            _say(f"  FAIL protein topology differs from the reference in "
                 f"{len(diffs)} atoms, e.g. {diffs[:3]}")
            _say("       The reference environment cannot be reused: the "
                 "topologies are not interchangeable.")
            return 1
        _say("  ok  protein topology atom-for-atom identical to the reference")

        entry: dict = {"protonation": states}
        if cfg.has_ligand:
            lig_itp = cfg.ligand_itp()
            q = ligand.itp_charge(lig_itp)
            if (cfg.ligand.expect_charge is not None
                    and abs(q - cfg.ligand.expect_charge) > cfg.ligand.charge_tolerance):
                _say(f"  FAIL ligand topology charge is {q:+.4f} but "
                     f"ligand.expect_charge is {cfg.ligand.expect_charge:+g}. "
                     f"A ligand's charge state lives in its hydrogen count, so "
                     f"this usually means the wrong protonation state.")
                return 1
            lm = ligand.map_ligand(lig_itp, pdb,
                                   resname=cfg.ligand.resname_model,
                                   max_built_h=cfg.ligand.max_built_h)
            lm.write_pdb(os.path.join(prep, f"{tag}_ligand.pdb"),
                         resname=cfg.ligand_resname)
            for n in lm.notes:
                _say(f"  ligand: {n}")
            _say(f"  ligand: {len(lm.names)} atoms, charge {q:+.4f}, "
                 f"built={lm.built or 'none'}, "
                 f"bonds {lm.bond_min:.2f}-{lm.bond_max:.2f} A, "
                 f"closest non-bonded {lm.min_nonbonded:.2f} A")
            if lm.bond_min < 0.95:
                _say(f"  note shortest bond is {lm.bond_min:.2f} A. Refinement "
                     f"programs place X-H at 0.82-0.97 A rather than the force "
                     f"field's equilibrium value; minimisation fixes it.")
            entry.update(ligand_built=lm.built, ligand_charge=q,
                         ligand_bond_range_A=[lm.bond_min, lm.bond_max])
        else:
            _say("  apo system: no ligand step")
        report[tag] = entry

    with open(os.path.join(prep, "prep_report.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    _say(f"\nwrote {prep}/prep_report.json")
    return 0


# -- build ------------------------------------------------------------------

def cmd_build(cfg: Config, args) -> int:
    prep = os.path.join(cfg.workdir, "prep")
    gmx = _gmx(cfg, os.path.join(cfg.workdir, "logs"), args.dry_run)
    ref = cfg.reference["dir"]
    n_prot, n_lig = cfg.n_protein_atoms, cfg.n_ligand_atoms
    report: dict = {}

    for tag in cfg.models:
        if args.model and tag not in args.model:
            continue
        _say(f"=== {tag} ===")
        pgro = os.path.join(prep, f"{tag}_protein.gro")
        needed = [pgro] + ([os.path.join(prep, f"{tag}_ligand.pdb")]
                           if cfg.has_ligand else [])
        for p in needed:
            if not os.path.exists(p):
                _say(f"  FAIL {p} is missing -- run `prep` first")
                return 1

        lig_xyz, lig_names = _ligand_rows(cfg, prep, tag)
        lig_is_h = [n.startswith("H") for n in lig_names] if lig_names else None
        asm = system.superpose(os.path.join(ref, "ions.gro"), pgro, lig_xyz,
                               n_prot, n_lig,
                               fit_atom=cfg.build.get("fit_atom", "CA"),
                               ligand_is_h=lig_is_h)
        _say(f"  superposed on {cfg.build.get('fit_atom', 'CA')}: "
             f"RMSD to reference frame {asm.ca_rmsd:.2f} A")
        for grp, c in sorted(asm.clashes.items()):
            _say(f"    {grp:6s} n={c['n']:6d}  closest {c['min_dist_A']:5.2f} A  "
                 f"#<2.0A {c['n_below_2.0A']:4d}  #<2.4A {c['n_below_2.4A']:4d}")
        _say("    contacts this tight are expected and are what the "
             "position-restrained stage exists to relax")

        _, new_atoms, _ = system.read_gro(pgro)
        model_dir = cfg.model_dir(tag)
        info = system.build_box(
            reference_dir=ref, out_dir=model_dir,
            title=f"{cfg.name} [{tag}]",
            protein_xyz=asm.protein_xyz, ligand_xyz=asm.ligand_xyz,
            protein_atoms=new_atoms, ligand_names=lig_names,
            n_protein=n_prot, n_ligand=n_lig,
            solvent_resname=cfg.build.get("solvent_resname", "TP3"),
            cut_any_nm=float(cfg.build.get("cut_any_nm", 0.20)),
            cut_heavy_nm=float(cfg.build.get("cut_heavy_nm", 0.26)),
            extra_files=REF_FILES, ff_dirs=FF_DIRS)
        _say(f"  deleted {info['n_solvent_deleted']} solvent molecules -> "
             f"{info['n_solvent']} remain; system {info['n_atoms']} atoms")

        md.write_mdps(model_dir, cfg.md, title=f"{cfg.name} {tag}")

        sizes = index.build(gmx, model_dir, "ions.gro", out="index.ndx",
                            merges=cfg.build.get("index_groups") or {},
                            partition=cfg.md.get("tc_grps"))
        _say("  index.ndx: " + ", ".join(
            f"{g}={sizes[g]}" for g in (cfg.md.get("tc_grps") or []) if g in sizes))
        _say("  ok  thermostat groups cover the system exactly once")

        chg = system.topology_charge(os.path.join(model_dir, "topol.top"))
        n_gro = system.gro_atom_count(os.path.join(model_dir, "ions.gro"))
        if chg["unresolved"]:
            _say(f"  WARN unresolved molecule types {chg['unresolved']}; the "
                 f"charge total below is incomplete")
        _say(f"  total charge {chg['total_charge']:+.3e}, "
             f"topology atoms {chg['total_atoms']}, gro atoms {n_gro}")
        tol = float(cfg.build.get("charge_tolerance", 1e-6))
        if abs(chg["total_charge"]) > tol:
            _say(f"  FAIL system is not neutral (|q| > {tol})")
            return 1
        if chg["total_atoms"] != n_gro:
            _say("  FAIL topology and coordinate atom counts disagree")
            return 1
        _say("  ok  neutral, and topology matches the coordinates")

        files = (["ions.gro", "topol.top", "index.ndx"] + list(REF_FILES)
                 + [f"{s}.mdp" for s in md.STAGES])
        dirs = md.lay_out_replicas(model_dir, cfg.replicas, files, list(FF_DIRS))
        for d in dirs:
            md.write_run_script(d, cfg.slurm, cfg.md,
                                gmx_module=cfg.md.get("gmx_module", "GROMACS"),
                                jobname=f"{cfg.name[:8]}_{tag}")
        _say(f"  {len(dirs)} replicas ready")
        report[tag] = {**info, "ca_rmsd_A": asm.ca_rmsd,
                       "total_charge": chg["total_charge"],
                       "clashes": asm.clashes}

    with open(os.path.join(cfg.workdir, "build_report.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    _say(f"\nwrote {cfg.workdir}/build_report.json")
    return 0


# -- submit / status --------------------------------------------------------

def cmd_submit(cfg: Config, args) -> int:
    ids = []
    for tag, r, d in cfg.replica_dirs():
        if args.model and tag not in args.model:
            continue
        script = os.path.join(d, "run_md.sh")
        if not os.path.exists(script):
            _say(f"FAIL {script} missing -- run `build` first")
            return 1
        if args.dry_run:
            _say(f"[dry-run] (cd {d} && sbatch run_md.sh)")
            continue
        out = subprocess.run(["sbatch", "run_md.sh"], cwd=d, text=True,
                             capture_output=True)
        if out.returncode != 0:
            _say(f"FAIL sbatch in {d}: {out.stderr.strip()}")
            return 1
        jid = out.stdout.strip().split()[-1]
        ids.append((tag, r, jid))
        _say(f"{tag} replica_{r}: job {jid}")
    if ids:
        with open(os.path.join(cfg.workdir, "jobs.json"), "w") as fh:
            json.dump([{"model": t, "replica": r, "jobid": j}
                       for t, r, j in ids], fh, indent=1)
    return 0


def _progress_ns(log_path: str, tail_bytes: int = 400_000) -> float:
    """How far a running mdrun has got, in ns, from its md.log.

    mdrun writes progress as a two-line block:

                   Step           Time
                2500000      5000.00000

    so the time is read from the line after the last such header. Only the tail
    is read -- a microsecond log is tens of megabytes.
    """
    try:
        size = os.path.getsize(log_path)
        with open(log_path, "rb") as fh:
            fh.seek(max(0, size - tail_bytes))
            lines = fh.read().decode(errors="replace").splitlines()
    except OSError:
        return 0.0
    for i in range(len(lines) - 2, -1, -1):
        if lines[i].split() == ["Step", "Time"]:
            parts = lines[i + 1].split()
            if len(parts) >= 2:
                try:
                    return float(parts[1]) / 1000.0        # ps -> ns
                except ValueError:
                    continue
    return 0.0


def cmd_status(cfg: Config, args) -> int:
    prod = cfg.md.get("production_prefix", "prod")
    centered = cfg.md.get("centered_xtc", "center_aligned.xtc")
    target = float(cfg.md.get("production_ns", 0)) or None
    _say(f"{'replica':26s} {'stage':>13s} {'ns':>10s} {'%':>6s}  centered")
    for tag, r, d in cfg.replica_dirs():
        stage, ns = "-", 0.0
        for name in ("minim_posres", "em_posres", "em", "nvt", "npt", prod):
            if os.path.exists(os.path.join(d, f"{name}.log")):
                stage = name
        log = os.path.join(d, f"{prod}.log")
        if os.path.exists(log):
            ns = _progress_ns(log)
        pct = f"{100 * ns / target:6.1f}" if target else "     -"
        has = os.path.exists(os.path.join(d, centered))
        _say(f"{tag + '/replica_' + str(r):26s} {stage:>13s} {ns:>10.1f} {pct}  "
             f"{'yes' if has else 'no'}")
    return 0


# -- analyse / report -------------------------------------------------------

def _context(cfg: Config, d: str, outdir: str) -> Context:
    prod = cfg.md.get("production_prefix", "prod")
    return Context(
        tpr=os.path.join(d, f"{prod}.tpr"),
        xtc=os.path.join(d, cfg.md.get("centered_xtc", "center_aligned.xtc")),
        outdir=outdir,
        system_ndx=os.path.join(d, "index.ndx"),
        replica_dir=d,
        ligand_resname=cfg.ligand_resname,
        equilibrate_ns=float(cfg.analysis.get("equilibrate_ns", 0.0)),
        options=dict(cfg.analysis))


def cmd_analyse(cfg: Config, args) -> int:
    try:
        built = _build_analyses(cfg)
    except (KeyError, ValueError) as exc:
        _say(f"config error: {exc}")
        return 2
    if not built:
        _say("no analyses configured; nothing to do")
        return 1
    _say(f"analyses: {', '.join(a.name for a in built)}\n")

    for tag, r, d in cfg.replica_dirs():
        if args.model and tag not in args.model:
            continue
        name = f"{tag}/replica_{r}"
        outdir = os.path.join(d, "analysis")
        ctx = _context(cfg, d, outdir)
        if not os.path.exists(ctx.tpr) or not os.path.exists(ctx.xtc):
            _say(f"{name}: skipped, no {os.path.basename(ctx.tpr)} or "
                 f"{os.path.basename(ctx.xtc)}")
            continue
        os.makedirs(outdir, exist_ok=True)
        gmx = _gmx(cfg, os.path.join(outdir, "logs"), args.dry_run)
        for a in built:
            try:
                passes = a.passes(ctx)
            except KeyError as exc:
                _say(f"{name}: {a.name}: config error: {exc}")
                return 2
            for p in passes:
                if (not args.force
                        and all(os.path.exists(ctx.path(o)) for o in p.outputs)):
                    continue
                try:
                    gmx.run(p.args, cwd=outdir, stdin=p.stdin, log=p.log)
                except GmxError as exc:
                    _say(f"{name}: {a.name}: FAILED\n{exc}")
                    return 1
        _say(f"{name}: done")
    return 0


def cmd_report(cfg: Config, args) -> int:
    try:
        built = _build_analyses(cfg)
    except (KeyError, ValueError) as exc:
        _say(f"config error: {exc}")
        return 2

    rows: dict[str, list[tuple[str, dict]]] = {a.name: [] for a in built}
    merged: dict[str, dict] = {}
    for tag, r, d in cfg.replica_dirs():
        name = f"{tag}/replica_{r}"
        outdir = os.path.join(d, "analysis")
        if not os.path.isdir(outdir):
            continue
        ctx = _context(cfg, d, outdir)
        for a in built:
            try:
                res = a.summarise(ctx)
            except (FileNotFoundError, ValueError, KeyError) as exc:
                if args.verbose:
                    _say(f"{name}: {a.name}: {exc}")
                continue
            rows[a.name].append((name, res))
            merged.setdefault(name, {}).update(
                {f"{a.name}.{k}": v for k, v in res.items()})

    if not any(rows.values()):
        _say("nothing analysed yet -- run `analyse` first "
             "(--verbose explains why each replica was skipped)")
        return 1

    eq = float(cfg.analysis.get("equilibrate_ns", 0.0))
    _say(f"{cfg.name}: {len(merged)} replicas, averages over t > {eq:g} ns")
    for a in built:
        if rows[a.name]:
            _say(a.format(rows[a.name]))

    out = os.path.join(cfg.workdir, "analysis")
    os.makedirs(out, exist_ok=True)
    keys = sorted({k for v in merged.values() for k in v})
    with open(os.path.join(out, "summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["replica"] + keys)
        for name in sorted(merged):
            w.writerow([name] + [merged[name].get(k, "") for k in keys])
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump({"per_replica": merged, "equilibrate_ns": eq,
                   "analyses": [a.name for a in built]}, fh, indent=1)
    _say(f"\nwrote {out}/summary.csv and summary.json")
    return 0


# -- entry point ------------------------------------------------------------

COMMANDS = {
    "validate": cmd_validate,
    "protonation": cmd_protonation,
    "analyses": cmd_analyses,
    "prep": cmd_prep,
    "build": cmd_build,
    "submit": cmd_submit,
    "status": cmd_status,
    "analyse": cmd_analyse,
    "report": cmd_report,
}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="membranemd",
        description="Membrane-protein MD pipeline: model in; topology, "
                    "simulation, centred trajectory and analysis out.")
    p.add_argument("stage", choices=list(COMMANDS))
    p.add_argument("-c", "--config", required=True)
    p.add_argument("--dry-run", action="store_true",
                   help="print the commands instead of running them")
    p.add_argument("--force", action="store_true",
                   help="redo work that already has output")
    p.add_argument("--model", action="append",
                   help="limit to this model tag (repeatable)")
    p.add_argument("--verbose", action="store_true",
                   help="explain skipped replicas in `report`")
    args = p.parse_args(argv)

    try:
        cfg = load(args.config)
    except (ConfigError, FileNotFoundError) as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    unknown = set(args.model or []) - set(cfg.models)
    if unknown:
        print(f"unknown model tag(s): {sorted(unknown)}; config has "
              f"{sorted(cfg.models)}", file=sys.stderr)
        return 2
    os.makedirs(cfg.workdir, exist_ok=True)
    return COMMANDS[args.stage](cfg, args)


if __name__ == "__main__":
    raise SystemExit(main())
