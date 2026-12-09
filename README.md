# membranemd

A reusable pipeline for membrane-protein MD. Give it a protein model — with or
without a ligand — and an already equilibrated membrane system, and it produces
a parameterised, charge-neutral simulation box, runs replicate MD on SLURM,
centres and aligns the trajectory, and reports whatever analyses you plug in.

```
                  model.pdb ──┐
                              ├─► prep ──► build ──► submit ──► analyse ──► report
  equilibrated reference ─────┘
  (membrane, water, ions)
```

Nothing in it is specific to a protein, a ligand, or a measurement: the target,
the protonation states, the run lengths and the analyses all come from one YAML
config.

## The idea

Building and equilibrating a bilayer is the slow, fragile part of a
membrane-protein MD setup. If you already have one equilibrated system for your
target, you can reuse it: superpose the new protein onto the old one, swap the
protein (and ligand) out, and keep the lipids, waters and ions. This is much
faster than rebuilding, and it has a real scientific advantage — a set of models
then shares one environment, so differences between them are differences
between the models rather than between two independently built bilayers.

The catch is that the retained lipid shell is packed around the *old*
conformation, so the swap leaves atoms ~0.5 Å apart. Waters that clash can be
deleted; lipids cannot, without changing the composition. So the protocol opens
with a **position-restrained minimisation** that relaxes the shell while the
solute is held at the input pose. This stage is not optional, and it is the
thing most likely to be left out by someone reimplementing this by hand.

## Install

```bash
conda env create -f environment.yml
conda activate membranemd
pip install -e .
```

GROMACS is deliberately *not* a dependency. The pipeline calls whatever `gmx`
your cluster provides, through the environment module named in the config
(`md.gmx_module`). Mixing a conda GROMACS with a cluster's GPU build wastes an
afternoon.

## Use

```bash
cp config/example.yaml config/my_run.yaml     # then edit the paths

membranemd validate    -c config/my_run.yaml  # check inputs before spending anything
membranemd protonation -c config/my_run.yaml  # print states as an editable block
membranemd prep        -c config/my_run.yaml  # protonation, pdb2gmx, ligand mapping
membranemd build       -c config/my_run.yaml  # superpose, swap, index groups, replicas
membranemd submit      -c config/my_run.yaml  # one SLURM job per replica
membranemd status      -c config/my_run.yaml  # how far each replica has got
membranemd analyse     -c config/my_run.yaml  # one trajectory pass set per replica
membranemd report      -c config/my_run.yaml  # tables + summary.csv + summary.json
```

Every stage is idempotent, re-runnable, and checks its own inputs rather than
trusting the previous stage. `--dry-run` prints the commands instead of running
them; `--model <tag>` limits a stage to one model; `--force` redoes work that
already has output.

## What each stage does

### `validate`
Confirms the reference exists, that its protein/ligand atom-count split is
right (getting this wrong silently corrupts every coordinate downstream), that
the ligand topology carries the charge you say it should, and that each model
has a continuous backbone. A model stitched from fragments with an open
junction gets bonded across the gap by `pdb2gmx` without complaint and then
explodes on the first step, so this is checked before anything else.

### `protonation`
Prints the states a model would receive as a YAML block you can paste into the
config and edit. Worth running before `prep` — it is the difference between
protonation being something you chose and something you inherited.

### `prep`
1. **Protonation.** amber14sb picks protonation through residue *names* (`GLH`,
   `ASH`, `HID`/`HIE`/`HIP`, …) and `pdb2gmx` has no flag for it, so states are
   applied by renaming residues before `pdb2gmx` sees the file. Three layers,
   each overriding the last: the model's own names, then a reference construct
   matched by position in the residue sequence, then an explicit `{resid: name}`
   map in the config. The chemical identity of every renamed residue is
   asserted — a mis-registered numbering map fails loudly instead of quietly
   producing a different protein, and an override that would turn a residue
   into a *different amino acid* is rejected.
2. **`pdb2gmx`**, with explicit control over disulfides.
3. **Acceptance test:** the resulting protein topology is compared
   atom-for-atom with the reference's. If it differs at all the stage fails,
   because the reference environment cannot be reused with a topology that is
   not interchangeable.
4. **Ligand mapping**, if there is a ligand. See below.

### `build`
Superposes on Cα, reports a clash census per residue type, deletes clashing
solvent molecules whole and corrects the topology's solvent count, writes
`ions.gro`/`topol.top`, renders the MDPs, builds the index groups, verifies
neutrality and atom counts, then lays out the replicas with a run script each.

Residue and atom *labels* are taken from the reference, so the built system
inherits the reference's residue numbering — which means selections written
against the reference keep working.

### `submit` / `status`
One job per replica. Replicas differ only through `gen_seed = -1` in the NVT
stage: `grompp` draws a fresh seed for each, so three copies of one directory
give three independent trajectories. Nothing else varies, and nothing else
should — differing MDP settings between replicas make them non-poolable.

### `analyse` / `report`
Runs each configured analysis and tabulates the results into
`summary.csv`/`summary.json`. Only a demonstration analysis ships here; the
layer is a plugin point — see [docs/ANALYSES.md](docs/ANALYSES.md).

## Apo and holo systems

A system with no ligand omits the `ligand:` section and sets
`reference.n_ligand_atoms: 0`. Everything downstream checks for that rather
than assuming a ligand exists, so no placeholder is needed.

## Ligand mapping

A deposited or docked ligand and the `.itp` that parameterises it describe the
same molecule with **different atom names in a different order**, so reordering
by name is impossible. The pipeline matches them by graph isomorphism on the
bond topology, using element only — names are never trusted. Hydrogens are then
assigned to their mapped heavy atoms.

The interesting case is a hydrogen the topology requires but the model does not
have. **A carboxylic-acid or ammonium charge state lives entirely in the
hydrogen count.** If the topology says ammonium (4-coordinate N, 3 H) and the
model deposits a neutral amine (2 H), the missing proton is not an error to
paper over — it is the protonation state the topology already assumes, and it
has to be placed. The pipeline builds it tetrahedrally, away from the mean of
the existing bond directions, and says so loudly. `ligand.max_built_h` caps how
many may be built: one missing proton is a protonation state, a dozen is a
mis-mapping, and the cap is what tells them apart.

`ligand.expect_charge` is the other half of this. A wrong ligand charge state
is easy to miss, because the topology still builds and the system is still
neutral overall — the ion count absorbs the difference. Stating the charge you
intend turns that into a check.

A related detail: refinement programs place X–H bonds at 0.82–0.97 Å, not at
the force field's equilibrium length. `prep` notes this. It is harmless —
minimisation fixes it in a few steps — but it does mean the hydrogen positions
in a refined model were placed by the refinement program, not observed. Only
the heavy atoms carry density.

## Choices that are deliberate

- **Disulfides are declined by default** (`protein.disulfides: decline`). A
  model may carry a disulfide that the reference topology does not; accepting it
  builds `CYX` and the topology stops matching. Keeping it reduced is a choice
  for comparability, not an oversight — set `accept` to build it, and then the
  reference needs it too.
- **NVT constrains h-bonds**, where the protocol this was derived from left
  bonds unconstrained at `dt = 1 fs`. Strictly more stable at the same step
  size; the one intentional deviation from the settings it was validated
  against.
- **Lipids and ions are never deleted.** Removing a lipid changes the bilayer
  composition; removing an ion changes the ionic strength. Only solvent is
  deleted, and only whole molecules.
- **Neutrality is computed, not inferred.** `grompp` not warning is weak
  evidence — it only warns past a threshold. `build` sums the charge over the
  topology and its includes directly, and fails if it is non-zero.
- **Index groups are merged by number, never by name.** `make_ndx` matches
  names by substring and silently drops ones it cannot match, and `grompp`
  accepts the resulting incomplete thermostat group. `build` additionally
  asserts that the thermostat groups cover the system exactly once.

## Reproducibility

The pipeline was checked against five systems that had been built by hand for a
production project. Running `prep` and `build` from a config reproduces all
five: `ions.gro` is byte-identical in every coordinate, label and box value,
`topol.top` and `index.ndx` are byte-identical, the same solvent molecules are
deleted, and the protein topology is atom-for-atom identical to the reference
in all five.

See [`tests/`](tests/) for the unit tests and
[docs/GOTCHAS.md](docs/GOTCHAS.md) for the GROMACS behaviours that cost time to
discover — each workaround in the code exists because of one of them.

## Limitations

- Assumes a reference system exists. It does not build a bilayer from scratch;
  use CHARMM-GUI or `insane` for that, then point this at the result.
- Assumes the new model is the *same construct* as the reference — same
  residues in the same order. Mutants and different truncations need their own
  reference.
- The ligand must already be parameterised. Generating parameters for a new
  ligand (acpype/antechamber) is out of scope; the pipeline consumes an `.itp`.
- SLURM only. The run script is a template, so another scheduler means editing
  `md.RUN_SCRIPT`.
- Residue insertion codes are not handled.

## Documentation

- [docs/CONFIG.md](docs/CONFIG.md) — every config field
- [docs/ANALYSES.md](docs/ANALYSES.md) — writing an analysis
- [docs/GOTCHAS.md](docs/GOTCHAS.md) — GROMACS behaviours to know about

## Licence

MIT. See [LICENSE](LICENSE).
