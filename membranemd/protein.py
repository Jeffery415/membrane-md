"""Protein preparation: protonation states, then pdb2gmx.

The hard part of reusing an equilibrated reference system is that the new model
must give an *atom-for-atom identical* protein topology. amber14sb selects
protonation through residue names (GLH, ASH, HID/HIE/HIP), and pdb2gmx has no
flag for "use these states" -- so the states are applied by renaming residues
before pdb2gmx sees the file.

Two sources of states are supported:

*   ``from_reference``: read them off a reference construct PDB, matched by
    position in the residue sequence. This is what keeps a new model comparable
    to an existing run.
*   ``overrides``: an explicit ``{resid: resname}`` mapping in the config, for
    when there is no reference.

Either way the chemical identity of every renamed residue is asserted, so a
mis-registered numbering map fails loudly instead of quietly producing a
different protein.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

STANDARD = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "ILE",
            "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR",
            "VAL"}

#: protonation variants collapse onto their parent residue for identity checks
PARENT = {"GLH": "GLU", "ASH": "ASP", "HID": "HIS", "HIE": "HIS", "HIP": "HIS",
          "LYN": "LYS", "CYM": "CYS", "CYX": "CYS", "TYM": "TYR",
          "HISD": "HIS", "HISE": "HIS", "HISH": "HIS"}


def parent(resname: str) -> str:
    return PARENT.get(resname, resname)


@dataclass
class Residue:
    resid: int
    resname: str
    chain: str
    atoms: list[str]


def read_residues(pdb: str, chain: str | None = None,
                  records: tuple[str, ...] = ("ATOM",)) -> list[Residue]:
    """Residues in file order. Insertion codes are not supported (none occur in
    pdb2gmx-ready models) and would need a composite key."""
    out: list[Residue] = []
    seen: dict[tuple[str, int], Residue] = {}
    for line in open(pdb):
        if not line.startswith(records):
            continue
        ch = line[21]
        if chain is not None and ch != chain:
            continue
        resid = int(line[22:26])
        key = (ch, resid)
        if key not in seen:
            seen[key] = Residue(resid, line[17:20].strip(), ch, [])
            out.append(seen[key])
        seen[key].atoms.append(line[12:16].strip())
    return out


class ProtonationMismatch(ValueError):
    pass


def transfer_protonation(model_pdb: str, out_pdb: str,
                         reference_pdb: str | None = None,
                         overrides: dict[int, str] | None = None,
                         chain: str = "A",
                         require_explicit: bool = False) -> dict[int, str]:
    """Write `model_pdb` with protonation-bearing residue names applied.

    `reference_pdb` supplies states by position in the residue sequence;
    `overrides` is an explicit `{resid: resname}` mapping applied afterwards,
    so it always wins. Either may be omitted: with neither, the model's own
    residue names are used unchanged.

    With `require_explicit`, every non-standard state in the result must appear
    in `overrides`, so nothing is inherited silently.

    Returns the non-standard states that ended up in the file, keyed by the
    model's own residue numbering.
    """
    model = read_residues(model_pdb, chain=chain)
    rename: dict[int, str] = {}

    if reference_pdb:
        ref = read_residues(reference_pdb)
        if len(ref) != len(model):
            raise ProtonationMismatch(
                f"reference has {len(ref)} residues, model has {len(model)}; "
                "they must describe the same construct for a positional "
                "transfer. Truncate the model first, or use protein.overrides.")
        for m, r in zip(model, ref):
            if parent(r.resname) != parent(m.resname):
                raise ProtonationMismatch(
                    f"residue {m.resid} of the model is {m.resname} but the "
                    f"reference has {r.resname} at the same position -- the "
                    "sequences are not aligned")
            rename[m.resid] = r.resname
    else:
        rename = {m.resid: m.resname for m in model}

    for resid, resname in (overrides or {}).items():
        if resid not in rename:
            raise ProtonationMismatch(
                f"override for residue {resid}, which the model does not have")
        current = rename[resid]
        if parent(resname) != parent(current):
            raise ProtonationMismatch(
                f"override makes residue {resid} {resname}, but it is "
                f"{current} in the model -- that is a different amino acid")
        rename[resid] = resname

    nonstandard = {k: v for k, v in sorted(rename.items()) if v not in STANDARD}
    if require_explicit:
        unlisted = {k: v for k, v in nonstandard.items()
                    if (overrides or {}).get(k) != v}
        if unlisted:
            raise ProtonationMismatch(
                "protonation.require_explicit is set, but these states are not "
                f"listed in protonation.states: {unlisted}. Add them, or unset "
                "require_explicit. `membranemd protonation` prints a block you "
                "can paste.")

    natoms = 0
    with open(out_pdb, "w") as out:
        for line in open(model_pdb):
            if line.startswith("ATOM") and line[21] == chain:
                resid = int(line[22:26])
                out.write(line[:17] + "%-3s" % rename[resid] + line[20:])
                natoms += 1
        out.write("TER\nEND\n")

    if natoms == 0:
        raise ProtonationMismatch(
            f"no ATOM records with chain {chain!r} in {model_pdb}")
    return nonstandard


def as_yaml_block(states: dict[int, str], indent: str = "      ") -> str:
    """Render protonation states as a config snippet that can be pasted in."""
    if not states:
        return f"{indent}{{}}   # all residues at their default protonation"
    return "\n".join(f"{indent}{resid}: {name}"
                      for resid, name in sorted(states.items()))


#: what each non-standard residue name means, for the `protonation` command
EXPLANATION = {
    "GLH": "glutamic acid, neutral (protonated carboxyl)",
    "ASH": "aspartic acid, neutral (protonated carboxyl)",
    "HID": "histidine, neutral, proton on ND1",
    "HIE": "histidine, neutral, proton on NE2",
    "HIP": "histidine, positively charged, both N protonated",
    "LYN": "lysine, neutral (deprotonated amine)",
    "CYM": "cysteine, deprotonated thiolate",
    "CYX": "cysteine in a disulfide",
    "TYM": "tyrosine, deprotonated",
}


def check_chain_breaks(pdb: str, chain: str = "A",
                       cutoff: float = 2.0) -> list[tuple[int, int, float]]:
    """C(i)-N(i+1) distances longer than `cutoff` angstrom.

    A model stitched together from fragments must have its junctions closed
    before it can replace a protein in an existing topology: pdb2gmx will
    happily bond atoms that are 18 angstrom apart and the first minimisation
    step then explodes.
    """
    import math

    c: dict[int, tuple[float, float, float]] = {}
    n: dict[int, tuple[float, float, float]] = {}
    order: list[int] = []
    for line in open(pdb):
        if not line.startswith("ATOM") or line[21] != chain:
            continue
        name = line[12:16].strip()
        if name not in ("C", "N"):
            continue
        resid = int(line[22:26])
        xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        (c if name == "C" else n)[resid] = xyz
        if resid not in order:
            order.append(resid)
    bad = []
    for a, b in zip(order, order[1:]):
        if a in c and b in n:
            d = math.dist(c[a], n[b])
            if d > cutoff:
                bad.append((a, b, d))
    return bad


def compare_topology_atoms(itp_a: str, itp_b: str) -> list[tuple[int, tuple, tuple]]:
    """Differences between two topologies' [ atoms ], ignoring residue numbers.

    Used as the acceptance test for a rebuilt protein: if this is empty, the new
    model's topology is interchangeable with the reference's, and the reference
    membrane/water/ion environment can be reused without reassigning anything.
    """
    def atoms(path: str) -> list[tuple]:
        sec, out = None, []
        for line in open(path):
            s = line.split(";")[0].strip()
            if s.startswith("["):
                sec = s.strip("[] ").strip()
                continue
            if sec != "atoms" or not s:
                continue
            f = s.split()
            if len(f) >= 7:
                # type, residue name, atom name, charge -- not resnr
                out.append((f[1], f[3], f[4], float(f[6])))
        return out

    a, b = atoms(itp_a), atoms(itp_b)
    if len(a) != len(b):
        return [(-1, (f"{len(a)} atoms",), (f"{len(b)} atoms",))]
    return [(i, x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y]


def itp_total_charge(path: str) -> float:
    sec, q = None, 0.0
    for line in open(path):
        s = line.split(";")[0].strip()
        if s.startswith("["):
            sec = s.strip("[] ").strip()
            continue
        if sec != "atoms" or not s:
            continue
        f = s.split()
        if len(f) >= 7:
            q += float(f[6])
    return q


def extract_moleculetype(top_path: str, out_itp: str, name_hint: str = "") -> str:
    """Split the first [ moleculetype ] out of a pdb2gmx .top into an .itp.

    pdb2gmx writes one monolithic topology; the reference system includes the
    protein as a separate file, so the block has to be lifted out.
    """
    text = open(top_path).read()
    start = text.find("[ moleculetype ]")
    if start < 0:
        raise ValueError(f"{top_path}: no [ moleculetype ] block")
    rest = text[start + 1:]
    nxt = rest.find("[ system ]")
    end = len(text) if nxt < 0 else start + 1 + nxt
    block = text[start:end].rstrip() + "\n"
    header = (f"; protein topology extracted from {os.path.basename(top_path)}"
              f"{' for ' + name_hint if name_hint else ''}\n")
    with open(out_itp, "w") as fh:
        fh.write(header + block)
    return out_itp
