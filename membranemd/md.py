"""MDP rendering, replica layout, and the run script.

Replicas differ only by `gen_seed = -1` in the NVT stage: grompp draws a fresh
seed per replica, so three copies of one directory give three independent
trajectories. Nothing else needs to vary, and nothing else should -- differing
mdp settings between replicas make them non-poolable.
"""
from __future__ import annotations

import os
import shutil

TEMPLATE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            os.pardir, "templates")

STAGES = ("minim_posres", "minim", "nvt", "npt", "production")


def _render(text: str, subs: dict[str, str], path: str) -> None:
    out = text
    for key, val in subs.items():
        out = out.replace(f"@{key}@", str(val))
    leftover = [tok for tok in out.split() if tok.startswith("@") and tok.endswith("@")]
    if leftover:
        raise KeyError(f"{path}: unsubstituted tokens {leftover}")
    with open(path, "w") as fh:
        fh.write(out)


def mdp_substitutions(md: dict, title: str) -> dict[str, str]:
    """Turn the config's `md` section into template substitutions.

    Times are given in the config as physical quantities (ns, ps, K) and
    converted to steps here, so the config never contains a step count that has
    to be recomputed when dt changes.
    """
    dt = float(md.get("dt_ps", 0.002))
    nvt_dt = float(md.get("nvt_dt_ps", 0.001))
    temperature = float(md.get("temperature_K", 310))
    groups = list(md.get("tc_grps", ["System"]))

    prod_ns = float(md["production_ns"])
    npt_ns = float(md.get("npt_ns", 1.0))
    nvt_ps = float(md.get("nvt_ps", 200.0))
    out_ps = float(md.get("output_every_ps", 50.0))

    def steps(ns: float, step_ps: float) -> int:
        n = ns * 1000.0 / step_ps
        if abs(n - round(n)) > 1e-6:
            raise ValueError(f"{ns} ns is not a whole number of {step_ps} ps steps")
        return int(round(n))

    tau_t = md.get("tau_t_ps", 0.1)
    tau_t_prod = md.get("tau_t_prod_ps", 0.5)
    return {
        "TITLE": title,
        "DT": f"{dt}",
        "NVT_DT": f"{nvt_dt}",
        "TEMPERATURE": f"{temperature:g}",
        "TC_GRPS": " ".join(groups),
        "TAU_T": " ".join([f"{float(tau_t):g}"] * len(groups)),
        "TAU_T_PROD": " ".join([f"{float(tau_t_prod):g}"] * len(groups)),
        "REF_T": " ".join([f"{temperature:g}"] * len(groups)),
        "NVT_NSTEPS": steps(nvt_ps / 1000.0, nvt_dt),
        "NPT_NSTEPS": steps(npt_ns, dt),
        "PROD_NSTEPS": steps(prod_ns, dt),
        "NSTXOUT": steps(out_ps / 1000.0, dt),
    }


def write_mdps(out_dir: str, md: dict, title: str,
               template_dir: str = TEMPLATE_DIR) -> list[str]:
    subs = mdp_substitutions(md, title)
    written = []
    for stage in STAGES:
        src = os.path.join(template_dir, "mdp", f"{stage}.mdp")
        dst = os.path.join(out_dir, f"{stage}.mdp")
        _render(open(src).read(), subs, dst)
        written.append(dst)
    return written


RUN_SCRIPT = """#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-socket=1
#SBATCH --cpus-per-task=@CPUS@
#SBATCH --gres=gpu:@NGPU@
#SBATCH --gres-flags=enforce-binding
#SBATCH --time=@TIME@
#SBATCH -J @JOBNAME@
#SBATCH -p @PARTITIONS@
set -euo pipefail

# Loaded here rather than inherited, so the job does not depend on the
# submitting shell's environment.
if [ -f /etc/profile.d/lmod.sh ]; then . /etc/profile.d/lmod.sh; fi
module unload GROMACS >/dev/null 2>&1 || true
module load @GMX_MODULE@

# makes the local amber14sb.ff / slip.ff directories visible to grompp
export GMXLIB=$PWD

MDRUN="gmx mdrun -ntomp @CPUS@ -ntmpi 1"

# -- stage 0: relax the retained lipid/water shell around the new solute -----
# ions.gro is passed as -r as well: the restraint reference is the input pose.
gmx grompp -f minim_posres.mdp -c ions.gro -r ions.gro -p topol.top -n index.ndx -o em_posres.tpr
$MDRUN -deffnm em_posres

# -- stage 1: free minimisation ---------------------------------------------
gmx grompp -f minim.mdp -c em_posres.gro -p topol.top -n index.ndx -o em.tpr
$MDRUN -deffnm em

# -- stage 2: NVT -----------------------------------------------------------
gmx grompp -f nvt.mdp -c em.gro -r em.gro -p topol.top -n index.ndx -o nvt.tpr
$MDRUN -deffnm nvt

# -- stage 3: NPT -----------------------------------------------------------
# restraint reference stays em.gro so the solute is held at the minimised pose
gmx grompp -f npt.mdp -c nvt.gro -r em.gro -p topol.top -n index.ndx -o npt.tpr
$MDRUN -deffnm npt

# -- stage 4: production ----------------------------------------------------
gmx grompp -f production.mdp -c npt.gro -p topol.top -n index.ndx -o @PROD@.tpr
$MDRUN -deffnm @PROD@ -update gpu

# -- centre and align ------------------------------------------------------
# Three passes, in this order and no other:
#   pbc cluster  -- reassembles a solute split across the periodic boundary.
#                   Must precede anything that centres, or the "centre" is the
#                   midpoint of two halves on opposite sides of the box.
#   pbc mol      -- puts every other molecule back whole.
#   fit rot+trans-- removes global rotation/translation, so a later ligand RMSD
#                   measures motion relative to the protein. This is what makes
#                   `gmx rms -fit none` the right call downstream.
gmx trjconv -s @PROD@.tpr -f @PROD@.xtc -o _clust.xtc -pbc cluster -ur compact -center -n index.ndx <<EOF
@CENTER_GROUP@
@CENTER_GROUP@
@OUTPUT_GROUP@
EOF
gmx trjconv -s @PROD@.tpr -f _clust.xtc -o _mol.xtc -pbc mol -ur compact -boxcenter tric -center -n index.ndx <<EOF
@CENTER_GROUP@
@OUTPUT_GROUP@
EOF
gmx trjconv -s @PROD@.tpr -f _mol.xtc -o @CENTERED@ -fit rot+trans -n index.ndx <<EOF
@FIT_GROUP@
@OUTPUT_GROUP@
EOF
rm -f _clust.xtc _mol.xtc

echo "finished: $(date -Is)"
"""


def write_run_script(out_dir: str, slurm: dict, md: dict, gmx_module: str,
                     jobname: str, filename: str = "run_md.sh") -> str:
    subs = {
        "CPUS": slurm.get("cpus_per_task", 8),
        "NGPU": slurm.get("gpus", 1),
        "TIME": slurm.get("time", "5000:00:00"),
        "JOBNAME": jobname,
        "PARTITIONS": ",".join(slurm.get("partitions", ["gpu"])),
        "GMX_MODULE": gmx_module,
        "PROD": md.get("production_prefix", "prod"),
        "CENTERED": md.get("centered_xtc", "center_aligned.xtc"),
        "CENTER_GROUP": md.get("center_group", "System"),
        "OUTPUT_GROUP": md.get("output_group", "System"),
        "FIT_GROUP": md.get("fit_group", "Protein"),
    }
    path = os.path.join(out_dir, filename)
    _render(RUN_SCRIPT, subs, path)
    os.chmod(path, 0o755)
    return path


def lay_out_replicas(model_dir: str, n: int, files: list[str],
                     ff_dirs: list[str]) -> list[str]:
    """Copy the built system into replica_1..n."""
    made = []
    for r in range(1, n + 1):
        d = os.path.join(model_dir, f"replica_{r}")
        os.makedirs(d, exist_ok=True)
        for f in files:
            src = os.path.join(model_dir, f)
            if os.path.exists(src):
                shutil.copy(src, d)
        for sub in ff_dirs:
            src, dst = os.path.join(model_dir, sub), os.path.join(d, sub)
            if os.path.isdir(src) and not os.path.exists(dst):
                shutil.copytree(src, dst)
        made.append(d)
    return made
