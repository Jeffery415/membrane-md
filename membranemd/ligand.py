"""Ligand preparation against an existing GAFF2/acpype topology.

The problem this solves: a deposited or docked ligand and the `ligand.itp` that
parameterises it describe the same molecule with *different atom names in a
different order*, and the model may be missing hydrogens that the topology
requires. Reordering by name is therefore impossible.

The solution is graph isomorphism. The topology's bond list and the model's
distance-inferred bond list are matched on element, which recovers the
correspondence without relying on names at all. Hydrogens are then assigned to
their mapped heavy atoms, and any hydrogen the topology needs but the model does
not have is built geometrically.

That last point is the one to be careful with: a carboxylic acid/ammonium
*charge state* lives entirely in the hydrogen count. If the topology says
ammonium (4-coordinate N, 3 H) and the model deposits a neutral amine (2 H), the
missing proton is not an error to paper over -- it is the protonation state the
topology already assumes, and it must be placed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

try:
    import networkx as nx
    from networkx.algorithms import isomorphism
except ImportError as exc:  # pragma: no cover - dependency is declared
    raise ImportError("ligand mapping needs networkx (see environment.yml)") from exc

#: GAFF/amber atom types start with the element letter, except that GAFF uses
#: 'n*' for nitrogen variants and the acpype 'nj'/'nz' types are nitrogen too.
_TYPE_ELEMENT = {"n": "N", "c": "C", "o": "O", "s": "S", "h": "H", "p": "P",
                 "f": "F", "i": "I", "b": "Br", "x": "Cl"}

#: upper bounds for inferring a bond from distance, in angstrom
_BOND_CUTOFF = {("H", "C"): 1.25, ("H", "N"): 1.15, ("H", "O"): 1.10,
                ("H", "S"): 1.50}
_HEAVY_CUTOFF = 1.75
_HEAVY_CUTOFF_S = 2.10


@dataclass
class LigandMap:
    """Result of mapping a model's ligand onto a topology's atom order."""

    names: list[str]          # topology atom names, in topology order
    elements: list[str]
    coords: np.ndarray        # (natoms, 3) angstrom, topology order
    built: list[str] = field(default_factory=list)   # names placed by us
    bond_min: float = 0.0
    bond_max: float = 0.0
    min_nonbonded: float = 0.0
    notes: list[str] = field(default_factory=list)

    def write_pdb(self, path: str, resname: str = "UNL", resid: int = 1,
                  chain: str = "A") -> None:
        with open(path, "w") as out:
            for i, (nm, el, xyz) in enumerate(
                    zip(self.names, self.elements, self.coords), start=1):
                out.write("HETATM%5d %-4s %3s %s%4d    "
                          "%8.3f%8.3f%8.3f  1.00  0.00          %2s\n"
                          % (i, nm, resname, chain, resid,
                             xyz[0], xyz[1], xyz[2], el))
            out.write("END\n")


def _element_from_type(atom_type: str) -> str:
    t = atom_type.lower()
    if t[:2] in ("cl", "br"):
        return t[:2].capitalize()
    el = _TYPE_ELEMENT.get(t[0])
    if el is None:
        raise ValueError(f"cannot infer element from atom type {atom_type!r}")
    return el


def topology_graph(itp_path: str) -> tuple["nx.Graph", dict[int, tuple[str, str]]]:
    """Graph of a [ moleculetype ] .itp, nodes keyed by topology atom number."""
    sec, atoms, bonds = None, {}, []
    for line in open(itp_path):
        s = line.split(";")[0].strip()
        if s.startswith("["):
            sec = s.strip("[] ").strip()
            continue
        if not s:
            continue
        f = s.split()
        if sec == "atoms" and f[0].isdigit():
            atoms[int(f[0])] = (f[1], f[4])          # type, name
        elif sec == "bonds" and f[0].isdigit():
            bonds.append((int(f[0]), int(f[1])))
    if not atoms:
        raise ValueError(f"{itp_path}: no [ atoms ]")
    if not bonds:
        raise ValueError(f"{itp_path}: no [ bonds ]; cannot map by connectivity")
    g = nx.Graph()
    for i, (atype, name) in atoms.items():
        g.add_node(i, element=_element_from_type(atype), name=name)
    g.add_edges_from(bonds)
    return g, atoms


def model_graph(pdb_path: str, resname: str) -> "nx.Graph":
    """Graph of the ligand in a PDB, with bonds inferred from distance.

    Element comes from columns 77-78 when present, else from the atom name.
    """
    recs = []
    for line in open(pdb_path):
        if line[:6] not in ("HETATM", "ATOM  "):
            continue
        if line[17:20].strip() != resname:
            continue
        name = line[12:16].strip()
        el = line[76:78].strip() or "".join(ch for ch in name if ch.isalpha())[:1]
        recs.append((name, el.capitalize(),
                     np.array([float(line[30:38]), float(line[38:46]),
                               float(line[46:54])])))
    if not recs:
        raise ValueError(f"{pdb_path}: no residue named {resname!r}")

    g = nx.Graph()
    for i, (name, el, xyz) in enumerate(recs):
        g.add_node(i, element=el, name=name, xyz=xyz)
    for i in range(len(recs)):
        for j in range(i + 1, len(recs)):
            ei, ej = recs[i][1], recs[j][1]
            if ei == ej == "H":
                continue
            if "H" in (ei, ej):
                lim = _BOND_CUTOFF.get((ei, ej)) or _BOND_CUTOFF.get((ej, ei))
                if lim is None:
                    continue
            else:
                lim = _HEAVY_CUTOFF_S if "S" in (ei, ej) else _HEAVY_CUTOFF
            if float(np.linalg.norm(recs[i][2] - recs[j][2])) < lim:
                g.add_edge(i, j)
    return g


def _heavy(g: "nx.Graph") -> "nx.Graph":
    return g.subgraph([n for n in g if g.nodes[n]["element"] != "H"])


def map_ligand(itp_path: str, pdb_path: str, resname: str,
               max_built_h: int = 1) -> LigandMap:
    """Map the ligand in `pdb_path` onto the atom order of `itp_path`.

    `max_built_h` caps how many hydrogens may be placed geometrically. Keep it
    small: one missing proton is a protonation state, a dozen is a mis-mapping.
    """
    top, meta = topology_graph(itp_path)
    mod = model_graph(pdb_path, resname)

    th, mh = _heavy(top), _heavy(mod)
    if th.number_of_nodes() != mh.number_of_nodes():
        raise ValueError(
            f"heavy-atom count differs: topology {th.number_of_nodes()}, "
            f"model {mh.number_of_nodes()} -- different molecules, or the "
            f"model's {resname!r} residue is incomplete")

    matcher = isomorphism.GraphMatcher(
        th, mh, node_match=lambda a, b: a["element"] == b["element"])
    try:
        heavy_map = next(matcher.isomorphisms_iter())
    except StopIteration:
        raise ValueError(
            "no heavy-atom isomorphism between topology and model: the "
            "connectivity differs, so this is not the same molecule") from None

    full = dict(heavy_map)
    used = set(heavy_map.values())
    for i in top:
        if top.nodes[i]["element"] != "H":
            continue
        owners = list(top[i])
        if not owners:
            raise ValueError(f"topology atom {i} is an unbonded hydrogen")
        cand = [j for j in mod[full[owners[0]]]
                if mod.nodes[j]["element"] == "H" and j not in used]
        if cand:
            full[i] = cand[0]
            used.add(cand[0])

    missing = [i for i in top if i not in full]
    if any(top.nodes[i]["element"] != "H" for i in missing):
        raise ValueError(f"unmapped heavy atoms: {missing}")
    if len(missing) > max_built_h:
        raise ValueError(
            f"{len(missing)} hydrogens are missing from the model but the "
            f"topology requires them (limit max_built_h={max_built_h}). "
            f"Topology names: {[meta[i][1] for i in missing]}")

    coords: dict[int, np.ndarray] = {}
    notes: list[str] = []
    built: list[str] = []
    for i in top:
        if i in full:
            coords[i] = mod.nodes[full[i]]["xyz"]

    for hi in missing:
        heavy_i = list(top[hi])[0]
        anchor = full[heavy_i]
        origin = mod.nodes[anchor]["xyz"]
        nbrs = [mod.nodes[j]["xyz"] for j in mod[anchor]]
        if not nbrs:
            raise ValueError(f"cannot place {meta[hi][1]}: anchor has no neighbours")
        # point away from the mean of the existing bond directions
        v = -sum((p - origin) / np.linalg.norm(p - origin) for p in nbrs)
        norm = float(np.linalg.norm(v))
        if norm < 1e-3:
            raise ValueError(
                f"cannot place {meta[hi][1]}: existing bonds around "
                f"{mod.nodes[anchor]['name']} are already symmetric, so there "
                "is no free direction. Add the hydrogen upstream instead.")
        v /= norm
        bond = 1.01 if top.nodes[hi]["element"] == "H" else 1.09
        coords[hi] = origin + bond * v
        built.append(meta[hi][1])
        notes.append(
            f"built {meta[hi][1]} on {mod.nodes[anchor]['name']} "
            f"(neighbours {[mod.nodes[j]['name'] for j in mod[anchor]]}) -- "
            f"this is the protonation state the topology assumes")

    order = sorted(top)
    xyz = np.array([coords[i] for i in order])
    bl = [float(np.linalg.norm(coords[a] - coords[b])) for a, b in top.edges()]
    nonbonded = [float(np.linalg.norm(coords[a] - coords[b]))
                 for a in order for b in order
                 if a < b and not top.has_edge(a, b)]

    return LigandMap(
        names=[meta[i][1] for i in order],
        elements=[top.nodes[i]["element"] for i in order],
        coords=xyz, built=built,
        bond_min=min(bl), bond_max=max(bl),
        min_nonbonded=min(nonbonded) if nonbonded else float("inf"),
        notes=notes)


def itp_charge(itp_path: str) -> float:
    sec, q = None, 0.0
    for line in open(itp_path):
        s = line.split(";")[0].strip()
        if s.startswith("["):
            sec = s.strip("[] ").strip()
            continue
        if sec != "atoms" or not s:
            continue
        f = s.split()
        if len(f) >= 7 and f[0].isdigit():
            q += float(f[6])
    return q
