"""Unit tests that need neither GROMACS nor a trajectory.

The end-to-end check is described in the README under "Reproducibility":
`prep` + `build` reproduce hand-built systems byte for byte. These tests cover
the logic that is easy to get silently wrong.
"""
from __future__ import annotations

import math
import os
import textwrap

import numpy as np
import pytest

from membranemd import config, ligand, md, protein, system
from membranemd.analyses import Context, available, build, register
from membranemd.analyses.base import Analysis, Pass

HERE = os.path.dirname(os.path.abspath(__file__))


# -- protein ----------------------------------------------------------------

def _write_pdb(path, rows):
    with open(path, "w") as fh:
        for i, (resid, resname, name, xyz) in enumerate(rows, start=1):
            fh.write("ATOM  %5d %-4s %3s A%4d    %8.3f%8.3f%8.3f\n"
                     % (i, name, resname, resid, *xyz))
        fh.write("END\n")


def test_transfer_protonation_rejects_misaligned_sequence(tmp_path):
    model = tmp_path / "m.pdb"
    ref = tmp_path / "r.pdb"
    _write_pdb(model, [(1, "GLU", "CA", (0, 0, 0)), (2, "ARG", "CA", (3.8, 0, 0))])
    _write_pdb(ref, [(1, "GLH", "CA", (0, 0, 0)), (2, "LYS", "CA", (3.8, 0, 0))])
    with pytest.raises(protein.ProtonationMismatch, match="not aligned"):
        protein.transfer_protonation(str(model), str(tmp_path / "o.pdb"),
                                     reference_pdb=str(ref))


def test_transfer_protonation_applies_variant_names(tmp_path):
    model = tmp_path / "m.pdb"
    ref = tmp_path / "r.pdb"
    _write_pdb(model, [(1, "GLU", "CA", (0, 0, 0)), (2, "HIS", "CA", (3.8, 0, 0))])
    _write_pdb(ref, [(1, "GLH", "CA", (0, 0, 0)), (2, "HIP", "CA", (3.8, 0, 0))])
    out = tmp_path / "o.pdb"
    states = protein.transfer_protonation(str(model), str(out),
                                          reference_pdb=str(ref))
    assert states == {1: "GLH", 2: "HIP"}
    text = out.read_text()
    assert "GLH" in text and "HIP" in text


def test_override_cannot_change_amino_acid(tmp_path):
    model = tmp_path / "m.pdb"
    _write_pdb(model, [(1, "GLU", "CA", (0, 0, 0))])
    with pytest.raises(protein.ProtonationMismatch, match="different amino acid"):
        protein.transfer_protonation(str(model), str(tmp_path / "o.pdb"),
                                     overrides={1: "ASH"})


def test_check_chain_breaks_finds_open_junction(tmp_path):
    pdb = tmp_path / "m.pdb"
    _write_pdb(pdb, [
        (1, "ALA", "N", (0, 0, 0)), (1, "ALA", "C", (1.5, 0, 0)),
        (2, "ALA", "N", (2.8, 0, 0)), (2, "ALA", "C", (4.3, 0, 0)),
        (3, "ALA", "N", (22.0, 0, 0)),          # 17.7 A gap
    ])
    breaks = protein.check_chain_breaks(str(pdb))
    assert len(breaks) == 1
    a, b, d = breaks[0]
    assert (a, b) == (2, 3) and d > 17


# -- geometry ---------------------------------------------------------------

def test_kabsch_recovers_a_known_rotation():
    rng = np.random.default_rng(1)
    p = rng.normal(size=(30, 3))
    theta = 0.7
    rot_true = np.array([[math.cos(theta), -math.sin(theta), 0],
                         [math.sin(theta), math.cos(theta), 0],
                         [0, 0, 1]])
    q = p @ rot_true.T + np.array([5.0, -2.0, 1.0])
    rot, pc, qc = system.kabsch(p, q)
    moved = (p - pc) @ rot.T + qc
    assert np.allclose(moved, q, atol=1e-10)


def test_kabsch_never_reflects():
    """A reflection would fit a mirror image and silently invert chirality."""
    rng = np.random.default_rng(2)
    p = rng.normal(size=(20, 3))
    q = p * np.array([1, 1, -1])         # mirrored, not rotatable onto p
    rot, _, _ = system.kabsch(p, q)
    assert np.linalg.det(rot) > 0


# -- mdp rendering ----------------------------------------------------------

def test_mdp_substitutions_convert_times_to_steps():
    subs = md.mdp_substitutions(
        {"dt_ps": 0.002, "production_ns": 1000, "npt_ns": 1, "nvt_ps": 200,
         "nvt_dt_ps": 0.001, "output_every_ps": 50, "temperature_K": 310,
         "tc_grps": ["Protein", "MEM"]}, "t")
    assert subs["PROD_NSTEPS"] == 500_000_000
    assert subs["NPT_NSTEPS"] == 500_000
    assert subs["NVT_NSTEPS"] == 200_000
    assert subs["NSTXOUT"] == 25_000
    # one tau_t and one ref_t per coupling group, or grompp errors
    assert len(subs["TAU_T"].split()) == 2
    assert len(subs["REF_T"].split()) == 2


def test_mdp_substitutions_reject_non_integer_step_count():
    with pytest.raises(ValueError, match="whole number"):
        md.mdp_substitutions(
            {"dt_ps": 0.003, "production_ns": 1, "output_every_ps": 50}, "t")


def test_all_templates_render_without_leftover_tokens(tmp_path):
    cfg = {"dt_ps": 0.002, "production_ns": 10, "npt_ns": 1, "nvt_ps": 200,
           "nvt_dt_ps": 0.001, "output_every_ps": 50, "temperature_K": 310,
           "tc_grps": ["Protein", "TP3_Ion", "MEM", "UNL"]}
    written = md.write_mdps(str(tmp_path), cfg, title="x")
    assert len(written) == len(md.STAGES)
    for p in written:
        assert "@" not in open(p).read()


def test_run_script_renders_and_is_executable(tmp_path):
    path = md.write_run_script(
        str(tmp_path), {"partitions": ["gpu"], "cpus_per_task": 8},
        {"production_prefix": "prod"}, gmx_module="GROMACS/2024", jobname="j")
    text = open(path).read()
    assert "@" not in text
    assert os.access(path, os.X_OK)
    # the restrained stage must come before the free one
    assert text.index("minim_posres.mdp") < text.index("-f minim.mdp")
    # clustering must precede centring
    assert text.index("-pbc cluster") < text.index("-pbc mol")
    assert text.index("-pbc mol") < text.index("-fit rot+trans")


# -- topology charge --------------------------------------------------------

def test_topology_charge_sums_over_molecules(tmp_path):
    itp = tmp_path / "mol.itp"
    itp.write_text(textwrap.dedent("""\
        [ moleculetype ]
        ION 1
        [ atoms ]
        1 Na 1 NA NA 1 1.000 22.99
        """))
    top = tmp_path / "topol.top"
    top.write_text(textwrap.dedent("""\
        #include "mol.itp"
        [ moleculetype ]
        WAT 1
        [ atoms ]
        1 OW 1 SOL OW 1 -0.834 16.0
        2 HW 1 SOL HW1 1 0.417 1.008
        3 HW 1 SOL HW2 1 0.417 1.008
        [ system ]
        x
        [ molecules ]
        ION 3
        WAT 2
        """))
    res = system.topology_charge(str(top))
    assert res["total_atoms"] == 3 * 1 + 2 * 3
    assert abs(res["total_charge"] - 3.0) < 1e-9
    assert res["unresolved"] == []


def test_topology_charge_flags_unresolved_molecule(tmp_path):
    top = tmp_path / "topol.top"
    top.write_text("[ system ]\nx\n[ molecules ]\nGHOST 5\n")
    assert system.topology_charge(str(top))["unresolved"] == ["GHOST"]


# -- ligand mapping ---------------------------------------------------------

_ETHANOL_ITP = """\
[ moleculetype ]
LIG 3
[ atoms ]
1 c3 1 LIG C1 1 -0.1 12.01
2 c3 1 LIG C2 1  0.1 12.01
3 oh 1 LIG O1 1 -0.6 16.00
4 hc 1 LIG H1 1  0.05 1.008
5 hc 1 LIG H2 1  0.05 1.008
6 hc 1 LIG H3 1  0.05 1.008
7 h1 1 LIG H4 1  0.05 1.008
8 h1 1 LIG H5 1  0.05 1.008
9 ho 1 LIG HO 1  0.4 1.008
[ bonds ]
1 2
2 3
1 4
1 5
1 6
2 7
2 8
3 9
"""

# same molecule, different names, different order, hydroxyl H absent
_ETHANOL_PDB = """\
HETATM    1  OX  LIG A 801      -0.400   1.200   0.000  1.00  0.00           O
HETATM    2  CB  LIG A 801       0.000   0.000   0.000  1.00  0.00           C
HETATM    3  CA  LIG A 801       1.520  -0.050   0.000  1.00  0.00           C
HETATM    4  HB1 LIG A 801      -0.360  -0.520   0.890  1.00  0.00           H
HETATM    5  HB2 LIG A 801      -0.360  -0.520  -0.890  1.00  0.00           H
HETATM    6  HA1 LIG A 801       1.900   0.460   0.890  1.00  0.00           H
HETATM    7  HA2 LIG A 801       1.900   0.460  -0.890  1.00  0.00           H
HETATM    8  HA3 LIG A 801       1.900  -1.080   0.000  1.00  0.00           H
END
"""


def _ethanol(tmp_path):
    itp = tmp_path / "ligand.itp"
    itp.write_text(_ETHANOL_ITP)
    pdb = tmp_path / "lig.pdb"
    pdb.write_text(_ETHANOL_PDB)
    return str(itp), str(pdb)


def test_map_ligand_ignores_names_and_order(tmp_path):
    itp, pdb = _ethanol(tmp_path)
    lm = ligand.map_ligand(itp, pdb, resname="LIG", max_built_h=1)
    # output is in topology order with topology names
    assert lm.names == ["C1", "C2", "O1", "H1", "H2", "H3", "H4", "H5", "HO"]
    assert lm.built == ["HO"]
    # the built H sits at a sensible bond length from its oxygen
    o = lm.coords[lm.names.index("O1")]
    h = lm.coords[lm.names.index("HO")]
    assert 0.9 < float(np.linalg.norm(o - h)) < 1.2


def test_map_ligand_refuses_to_build_too_many_hydrogens(tmp_path):
    itp, pdb = _ethanol(tmp_path)
    with pytest.raises(ValueError, match="max_built_h"):
        ligand.map_ligand(itp, pdb, resname="LIG", max_built_h=0)


def test_map_ligand_rejects_a_different_molecule(tmp_path):
    itp, pdb = _ethanol(tmp_path)
    # drop a carbon -> heavy-atom counts no longer match
    rows = [l for l in open(pdb) if " CA " not in l]
    open(pdb, "w").writelines(rows)
    with pytest.raises(ValueError, match="heavy-atom count differs"):
        ligand.map_ligand(itp, pdb, resname="LIG")


def test_itp_charge(tmp_path):
    itp, _ = _ethanol(tmp_path)
    assert abs(ligand.itp_charge(itp) - 0.05) < 1e-9




# -- config -----------------------------------------------------------------

def _min_config(tmp_path, **extra):
    ref = tmp_path / "ref"
    ref.mkdir()
    (ref / "ions.gro").write_text("t\n0\n   1.0   1.0   1.0\n")
    (ref / "topol.top").write_text("[ molecules ]\n")
    model = tmp_path / "m.pdb"
    _write_pdb(model, [(1, "ALA", "CA", (0, 0, 0))])
    body = {
        "name": "t", "workdir": str(tmp_path / "work"),
        "reference": {"dir": str(ref), "n_protein_atoms": 10},
        "models": {"a": str(model)},
        "md": {"production_ns": 1},
    }
    body.update(extra)
    import yaml
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(body))
    return p


def test_apo_config_needs_no_ligand_section(tmp_path):
    cfg = config.load(str(_min_config(tmp_path)))
    assert cfg.has_ligand is False
    assert cfg.ligand_resname is None
    assert cfg.n_ligand_atoms == 0


def test_ligand_section_without_atom_count_is_rejected(tmp_path):
    p = _min_config(tmp_path, ligand={"resname_model": "LIG"})
    with pytest.raises(config.ConfigError, match="n_ligand_atoms"):
        config.load(str(p))


def test_ligand_atoms_without_ligand_section_is_rejected(tmp_path):
    ref_block = {"dir": None, "n_protein_atoms": 10, "n_ligand_atoms": 5}
    p = _min_config(tmp_path)
    import yaml
    body = yaml.safe_load(open(p))
    body["reference"]["n_ligand_atoms"] = 5
    open(p, "w").write(yaml.safe_dump(body))
    with pytest.raises(config.ConfigError, match="apo system"):
        config.load(str(p))


def test_protonation_states_parse_and_normalise(tmp_path):
    p = _min_config(tmp_path, protein={
        "protonation": {"states": {"45": "hip", 212: "GLH"}}})
    cfg = config.load(str(p))
    assert cfg.protonation.states == {45: "HIP", 212: "GLH"}


def test_protonation_states_must_be_a_mapping(tmp_path):
    p = _min_config(tmp_path, protein={"protonation": {"states": [45, 212]}})
    with pytest.raises(config.ConfigError, match="residue numbers"):
        config.load(str(p))


def test_tilde_is_expanded_at_any_depth(tmp_path):
    p = _min_config(tmp_path, protein={"protonation": {
        "from_reference": "~/definitely/missing.pdb"}})
    with pytest.raises(config.ConfigError, match="no such file"):
        config.load(str(p))   # the message proves it was expanded, not literal


# -- the analysis port ------------------------------------------------------

def test_shipped_analysis_is_registered():
    assert "gyration" in available()


def test_register_rejects_a_duplicate_type():
    class Dup(Analysis):
        type = "gyration"

        def passes(self, ctx):
            return []

        def summarise(self, ctx):
            return {}

    with pytest.raises(ValueError, match="already registered"):
        register(Dup)


def test_register_requires_a_type():
    class NoType(Analysis):
        def passes(self, ctx):
            return []

        def summarise(self, ctx):
            return {}

    with pytest.raises(ValueError, match="non-empty"):
        register(NoType)


def test_build_reports_available_types_for_an_unknown_one():
    with pytest.raises(KeyError, match="gyration"):
        build({"type": "no_such_analysis"})


def test_custom_analysis_round_trips(tmp_path):
    """The port: a class defined outside the package works end to end."""

    @register
    class Mean(Analysis):
        type = "_test_mean"

        def passes(self, ctx):
            return [Pass(args=["energy"], outputs=["v.xvg"])]

        def summarise(self, ctx):
            a = self.load(ctx, "v.xvg")
            m = self.window(ctx, a)
            return {"mean": float(a[m, 1].mean())}

    a = build({"type": "_test_mean", "name": "custom"})
    assert a.name == "custom"
    (tmp_path / "v.xvg").write_text("0.0 1.0\n1.0 3.0\n")
    ctx = Context(tpr="", xtc="", outdir=str(tmp_path), system_ndx="",
                  replica_dir="", ligand_resname=None, equilibrate_ns=0)
    assert a.summarise(ctx)["mean"] == 2.0
    assert a.passes(ctx)[0].outputs == ["v.xvg"]


def test_window_rejects_an_equilibration_longer_than_the_run(tmp_path):
    a = build({"type": "gyration"})
    (tmp_path / "gyrate.xvg").write_text("0.0 2.0\n1.0 2.1\n")
    ctx = Context(tpr="", xtc="", outdir=str(tmp_path), system_ndx="",
                  replica_dir="", ligand_resname=None, equilibrate_ns=500)
    with pytest.raises(ValueError, match="discards the whole trajectory"):
        a.summarise(ctx)


def test_load_tolerates_a_truncated_final_line(tmp_path):
    a = build({"type": "gyration"})
    (tmp_path / "x.xvg").write_text("0.0 1.0 2.0\n1.0 1.1 2.1\n2.0 1.2\n")
    ctx = Context(tpr="", xtc="", outdir=str(tmp_path), system_ndx="",
                  replica_dir="", ligand_resname=None, equilibrate_ns=0)
    assert a.load(ctx, "x.xvg").shape == (2, 3)


def test_selection_accepts_a_string_or_a_mapping():
    a = build({"type": "gyration", "sel": {"resname": "LIG",
                                           "atoms": ["O1", "O2"]}})
    assert a.selection("sel") == "resname LIG and name O1 O2"
    b = build({"type": "gyration", "sel": "group \"Protein\""})
    assert b.selection("sel") == 'group "Protein"'
