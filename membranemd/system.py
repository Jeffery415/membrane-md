"""Assemble a simulation box by transplanting protein+ligand into a reference.

The approach: take an already-equilibrated membrane system, superpose the new
protein onto its protein, then swap protein and ligand out while keeping the
reference's lipids, waters and ions. This is far cheaper than rebuilding and
re-equilibrating a bilayer, and it makes a set of models directly comparable
because they share one environment.

Its cost is that the retained lipid/water shell is relaxed around the *old*
conformation, so the swap leaves hard contacts -- routinely 0.5 angstrom, well
inside any sane cutoff. Waters can be deleted, but lipids cannot without
changing the composition, so the fix is a position-restrained minimisation
before anything else runs. `membranemd/templates/mdp/minim_posres.mdp` is that stage and
skipping it is the single most likely way to make this pipeline blow up.
"""
from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class GroAtom:
    resid: int
    resname: str
    name: str
    xyz: np.ndarray


def read_gro(path: str) -> tuple[str, list[GroAtom], np.ndarray]:
    lines = open(path).read().splitlines()
    n = int(lines[1])
    atoms = [
        GroAtom(int(l[0:5]), l[5:10].strip(), l[10:15].strip(),
                np.array([float(l[20:28]), float(l[28:36]), float(l[36:44])]))
        for l in lines[2:2 + n]
    ]
    box = np.array([float(x) for x in lines[2 + n].split()])
    return lines[0], atoms, box


def write_gro(path: str, title: str, atoms: list[GroAtom], box: np.ndarray) -> None:
    with open(path, "w") as out:
        out.write(f"{title}\n{len(atoms)}\n")
        for i, a in enumerate(atoms):
            out.write("%5d%-5s%5s%5d%8.3f%8.3f%8.3f\n"
                      % (a.resid % 100000, a.resname, a.name, (i + 1) % 100000,
                         a.xyz[0], a.xyz[1], a.xyz[2]))
        out.write("  %.5f  %.5f  %.5f\n" % tuple(box[:3]))


def read_pdb_coords(path: str, resname: str | None = None,
                    chain: str | None = None,
                    het: bool = True) -> list[tuple[int, str, str, np.ndarray]]:
    """Coordinates in nm, to match .gro units."""
    out = []
    for line in open(path):
        tag = line[:6]
        if tag not in ("ATOM  ", "HETATM"):
            continue
        if tag == "HETATM" and not het:
            continue
        if resname is not None and line[17:20].strip() != resname:
            continue
        if chain is not None and line[21] != chain:
            continue
        out.append((int(line[22:26]), line[17:20].strip(), line[12:16].strip(),
                    np.array([float(line[30:38]), float(line[38:46]),
                              float(line[46:54])]) / 10.0))
    return out


def kabsch(mobile: np.ndarray, target: np.ndarray):
    """Rotation+translation taking `mobile` onto `target`."""
    mc, tc = mobile.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((mobile - mc).T @ (target - tc))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1, 1, d]) @ u.T
    return rot, mc, tc


@dataclass
class Assembly:
    protein_xyz: np.ndarray
    ligand_xyz: np.ndarray
    ca_rmsd: float
    clashes: dict[str, dict[str, float]]


def superpose(reference_gro: str, new_protein_gro: str,
              new_ligand_xyz_nm: np.ndarray | None, n_protein: int,
              n_ligand: int = 0, fit_atom: str = "CA",
              ligand_is_h: np.ndarray | None = None) -> Assembly:
    """Superpose the new protein onto the reference's and carry the ligand along.

    The reference's first `n_protein` atoms must be the protein and the next
    `n_ligand` the ligand; this is the layout pdb2gmx + a reference topology
    produce, and it is asserted.

    For an apo system pass `n_ligand=0` and `new_ligand_xyz_nm=None`.
    """
    _, ref, _ = read_gro(reference_gro)
    _, new, _ = read_gro(new_protein_gro)
    if len(new) != n_protein:
        raise ValueError(f"{new_protein_gro}: {len(new)} atoms, expected {n_protein}")
    if len(ref) < n_protein + n_ligand:
        raise ValueError(f"{reference_gro}: too short for {n_protein}+{n_ligand}")
    if n_ligand:
        if new_ligand_xyz_nm is None:
            raise ValueError(f"reference has {n_ligand} ligand atoms but no "
                             f"ligand coordinates were given")
        if len(new_ligand_xyz_nm) != n_ligand:
            raise ValueError(
                f"ligand has {len(new_ligand_xyz_nm)} atoms, expected {n_ligand}")
    elif new_ligand_xyz_nm is not None and len(new_ligand_xyz_nm):
        raise ValueError("ligand coordinates given but reference has no ligand block")

    ref_prot = ref[:n_protein]
    mismatched = [(i, a.name, b.name)
                  for i, (a, b) in enumerate(zip(ref_prot, new)) if a.name != b.name]
    if mismatched:
        raise ValueError(
            "reference and new protein atom names diverge at "
            f"{mismatched[:3]} -- the topologies are not interchangeable")

    idx = [i for i, a in enumerate(new) if a.name == fit_atom]
    if len(idx) < 3:
        raise ValueError(f"only {len(idx)} {fit_atom} atoms to fit on")
    mob = np.array([new[i].xyz for i in idx])
    tgt = np.array([ref_prot[i].xyz for i in idx])
    rot, mc, tc = kabsch(mob, tgt)
    xform = lambda x: (x - mc) @ rot.T + tc

    prot_xyz = xform(np.array([a.xyz for a in new]))
    lig_xyz = (xform(np.asarray(new_ligand_xyz_nm)) if n_ligand
               else np.zeros((0, 3)))
    rmsd = float(np.sqrt(((xform(mob) - tgt) ** 2).sum(1).mean()) * 10)

    # clash census against the environment we are about to keep
    env = ref[n_protein + n_ligand:]
    solute = np.vstack([prot_xyz, lig_xyz]) if n_ligand else prot_xyz
    lig_h = (list(ligand_is_h) if ligand_is_h is not None
             else [False] * n_ligand)
    is_h = np.array([a.name.startswith("H") for a in new] + lig_h)
    tree = cKDTree(solute[~is_h])
    env_heavy = [a for a in env if not a.name.startswith("H")]
    clashes: dict[str, dict[str, float]] = {}
    if env_heavy:
        xs = np.array([a.xyz for a in env_heavy])
        labels = np.array([a.resname for a in env_heavy])
        d, _ = tree.query(xs, k=1)
        for grp in sorted(set(labels.tolist())):
            m = labels == grp
            clashes[grp] = {
                "n": int(m.sum()),
                "min_dist_A": float(d[m].min() * 10),
                "n_below_2.0A": int((d[m] < 0.20).sum()),
                "n_below_2.4A": int((d[m] < 0.24).sum()),
            }
    return Assembly(prot_xyz, lig_xyz, rmsd, clashes)


def build_box(reference_dir: str, out_dir: str, title: str,
              protein_xyz: np.ndarray, ligand_xyz: np.ndarray | None,
              protein_atoms: list[GroAtom], ligand_names: list[str] | None,
              n_protein: int, n_ligand: int = 0,
              solvent_resname: str = "TP3",
              cut_any_nm: float = 0.20, cut_heavy_nm: float = 0.26,
              extra_files: tuple[str, ...] = (),
              ff_dirs: tuple[str, ...] = ()) -> dict:
    """Write ions.gro + topol.top and copy the reference's itp/mdp/ff files.

    Solvent molecules clashing with the new solute are deleted whole and the
    topology's solvent count updated to match. Lipids and ions are never
    deleted: removing a lipid changes the bilayer composition and removing an
    ion changes the ionic strength, so both are left for the restrained
    minimisation to resolve.
    """
    ref_gro = os.path.join(reference_dir, "ions.gro")
    _, ref, box = read_gro(ref_gro)

    ref_prot = ref[:n_protein]
    ref_lig = ref[n_protein:n_protein + n_ligand]
    if [a.name for a in ref_prot] != [a.name for a in protein_atoms]:
        raise ValueError("protein atom order differs from the reference")
    lig_names = list(ligand_names or [])
    if n_ligand and [a.name for a in ref_lig] != lig_names:
        raise ValueError(
            f"ligand atom order differs from the reference: "
            f"{[a.name for a in ref_lig][:4]} vs {lig_names[:4]}")

    env = ref[n_protein + n_ligand:]
    solute = (np.vstack([protein_xyz, ligand_xyz]) if n_ligand
              else np.asarray(protein_xyz))
    is_h = np.array([a.name.startswith("H") for a in protein_atoms]
                    + [n.startswith("H") for n in lig_names])
    t_any = cKDTree(solute)
    t_heavy = cKDTree(solute[~is_h])

    # solvent molecules are contiguous runs sharing a resid
    keep = np.ones(len(env), bool)
    groups: dict[tuple[int, int], list[int]] = {}
    prev_resid, block = None, -1
    for i, a in enumerate(env):
        if a.resname != solvent_resname:
            continue
        if a.resid != prev_resid:
            block += 1
            prev_resid = a.resid
        groups.setdefault((block, a.resid), []).append(i)

    n_deleted = 0
    for idxs in groups.values():
        xs = np.array([env[i].xyz for i in idxs])
        heavy = np.array([not env[i].name.startswith("H") for i in idxs])
        close_any = float(t_any.query(xs)[0].min()) < cut_any_nm
        close_heavy = (heavy.any()
                       and float(t_heavy.query(xs[heavy])[0].min()) < cut_heavy_nm)
        if close_any or close_heavy:
            for i in idxs:
                keep[i] = False
            n_deleted += 1

    env_kept = [a for a, k in zip(env, keep) if k]
    n_solvent = sum(1 for g in groups.values()
                    if all(keep[i] for i in g))

    os.makedirs(out_dir, exist_ok=True)
    # Labels (resid/resname/atom name) are taken from the reference, so the
    # built system keeps the reference's residue numbering and downstream
    # selections written against it keep working.
    atoms: list[GroAtom] = []
    for a, x in zip(ref_prot, protein_xyz):
        atoms.append(GroAtom(a.resid, a.resname, a.name, x))
    if n_ligand:
        for a, x in zip(ref_lig, ligand_xyz):
            atoms.append(GroAtom(a.resid, a.resname, a.name, x))
    atoms.extend(env_kept)
    write_gro(os.path.join(out_dir, "ions.gro"), title, atoms, box)

    top = open(os.path.join(reference_dir, "topol.top")).read()
    new_top, nsub = re.subn(rf"^(\s*{re.escape(solvent_resname)}\s+)\d+\s*$",
                            rf"\g<1>{n_solvent}", top, flags=re.M)
    if nsub != 1:
        raise ValueError(
            f"expected exactly one '{solvent_resname} <count>' line in "
            f"topol.top, found {nsub}; update it by hand")
    with open(os.path.join(out_dir, "topol.top"), "w") as fh:
        fh.write(new_top)

    for f in extra_files:
        src = os.path.join(reference_dir, f)
        if os.path.exists(src):
            shutil.copy(src, out_dir)
    for d in ff_dirs:
        src = os.path.join(reference_dir, d)
        dst = os.path.join(out_dir, d)
        if os.path.isdir(src) and not os.path.exists(dst):
            shutil.copytree(src, dst)

    return {"n_atoms": len(atoms), "n_solvent": n_solvent,
            "n_solvent_deleted": n_deleted, "box_nm": box[:3].tolist()}


# -- validation -------------------------------------------------------------

def topology_charge(top_path: str) -> dict:
    """Total charge and atom count implied by a .top and its includes.

    grompp not warning about a non-neutral system is weak evidence: it only
    warns past a threshold. This computes the sum directly.
    """
    base = os.path.dirname(os.path.abspath(top_path))
    text = open(top_path).read()
    src = text
    for inc in re.findall(r'#include\s+"([^"]+)"', text):
        p = inc if os.path.isabs(inc) else os.path.join(base, inc)
        if os.path.exists(p) and p.endswith(".itp"):
            src += "\n" + open(p).read()

    per: dict[str, tuple[float, int]] = {}
    for block in re.split(r"\[\s*moleculetype\s*\]", src)[1:]:
        name, q, n, sec = None, 0.0, 0, None
        for line in block.splitlines():
            s = line.split(";")[0].strip()
            if s.startswith("["):
                sec = s.strip("[] ").strip()
                continue
            if not s:
                continue
            f = s.split()
            if name is None and sec is None:
                name = f[0]
                continue
            if sec == "atoms" and len(f) >= 7 and f[0].isdigit():
                q += float(f[6])
                n += 1
        if name:
            per[name] = (q, n)

    mols = re.search(r"\[\s*molecules\s*\](.*)", text, re.S)
    if not mols:
        raise ValueError(f"{top_path}: no [ molecules ] section")
    rows, total_q, total_n = [], 0.0, 0
    unknown = []
    for m in re.finditer(r"^\s*(\S+)\s+(\d+)\s*$", mols.group(1), re.M):
        nm, count = m.group(1), int(m.group(2))
        if nm not in per:
            unknown.append(nm)
            continue
        q, n = per[nm]
        total_q += q * count
        total_n += n * count
        rows.append({"molecule": nm, "count": count, "charge_each": q,
                     "atoms": n * count})
    return {"rows": rows, "total_charge": total_q, "total_atoms": total_n,
            "unresolved": unknown}


def gro_atom_count(path: str) -> int:
    with open(path) as fh:
        fh.readline()
        return int(fh.readline())
