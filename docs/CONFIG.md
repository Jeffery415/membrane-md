# Config reference

One YAML file describes a whole run. `config/example.yaml` is a documented
template; this is the field-by-field reference. Any string beginning with `~` is
expanded, anywhere in the file.

## Top level

| key | required | meaning |
|---|---|---|
| `name` | yes | run name; used in titles and job names |
| `workdir` | yes | where everything is written. Keep it outside the repo. |
| `plugins` | no | module paths imported before analysis types are resolved |

## `reference`

The equilibrated system whose membrane, water and ions are reused.

| key | required | meaning |
|---|---|---|
| `dir` | yes | directory holding `ions.gro`, `topol.top`, `protein.itp`, the `.ff` directories and the posre files |
| `n_protein_atoms` | yes | number of atoms in the protein block of `ions.gro` |
| `n_ligand_atoms` | if holo | atoms in the ligand block, immediately after the protein; `0` for apo |

The atom-count split is the one number here that will silently corrupt
everything if it is wrong, so `validate` checks that the block it identifies as
the ligand really carries `ligand.resname_top`.

## `models`

A mapping of tag → model PDB. Tags name the output directories
(`<build.prefix>_<tag>`), so keep them short.

Every model must be the same construct as the reference — same residues in the
same order — because the whole method depends on the resulting protein topology
being interchangeable with the reference's. `prep` fails if it is not.

## `protein`

| key | default | meaning |
|---|---|---|
| `chain` | `A` | chain to take from the model PDB |
| `forcefield` | `amber14sb` | passed to `pdb2gmx -ff` |
| `water` | `none` | passed to `pdb2gmx -water`; solvent comes from the reference |
| `disulfides` | `decline` | `decline` answers no to every `-ss` prompt, `accept` answers yes, `auto` omits `-ss` |
| `protonation` | – | see below |

On `disulfides`: `decline` is the default because a model may carry a disulfide
the reference topology does not. Accepting it builds `CYX` and the topology
stops matching, which breaks the whole approach. Choose `accept` deliberately,
and then the reference has to have it too.

### `protein.protonation`

| key | default | meaning |
|---|---|---|
| `from_reference` | – | construct PDB to copy states from, matched by position in the residue sequence |
| `states` | `{}` | explicit `{resid: resname}`; applied last, so it always wins |
| `require_explicit` | `false` | refuse to run unless every non-standard state is listed in `states` |

Three layers, each overriding the last: the model PDB's own residue names, then
`from_reference`, then `states`. All three are optional — with none of them, the
model's names are used unchanged.

Protonation is applied by **renaming residues**, because amber14sb selects
states through residue names and `pdb2gmx` has no flag for them:

| name | meaning |
|---|---|
| `GLH` / `ASH` | neutral (protonated) Glu / Asp |
| `HID` / `HIE` | neutral His, proton on ND1 / NE2 |
| `HIP` | positively charged His |
| `LYN` | neutral Lys |
| `CYM` / `CYX` | thiolate / cysteine in a disulfide |

`states` cannot change which amino acid a residue is — only its protonation
variant. That is checked and rejected, not applied.

Run `membranemd protonation -c <config>` to print the resulting states as a
block ready to paste under `states`. `require_explicit` then makes the config
the single source of truth: anything not listed there is an error rather than a
silent inheritance.

## `ligand`

Omit this whole section for an apo system, and set `n_ligand_atoms: 0`.

| key | default | meaning |
|---|---|---|
| `resname_model` | required | residue name in the model PDB |
| `resname_top` | `UNL` | residue name in the reference topology and `.gro` |
| `itp` | `<reference>/ligand.itp` | topology to map onto |
| `max_built_h` | `1` | how many hydrogens may be placed geometrically |
| `expect_charge` | – | net charge the topology must carry |
| `charge_tolerance` | `1e-4` | tolerance for the above |

`max_built_h` is a safety limit, not a target. One missing proton is usually a
protonation state the topology assumes; many missing protons mean the mapping is
wrong, and the cap distinguishes the two. Set it to `0` to require that the
model already carries every hydrogen.

`expect_charge` catches a wrong ligand charge state, which is otherwise easy to
miss: the topology still builds and the system is still neutral overall,
because the ion count absorbs the difference.

## `build`

| key | default | meaning |
|---|---|---|
| `prefix` | `sys` | output directory prefix |
| `fit_atom` | `CA` | atom name used for the superposition |
| `solvent_resname` | `TP3` | solvent residue name; only this is ever deleted |
| `cut_any_nm` | `0.20` | delete a solvent molecule within this of *any* solute atom |
| `cut_heavy_nm` | `0.26` | …or within this of a solute *heavy* atom |
| `charge_tolerance` | `1e-6` | build fails if the total charge exceeds this |
| `index_groups` | – | merged index groups, `{name: [members]}` |

Members of `index_groups` are matched **exactly**, and the merge is done by
group number rather than by name — see [GOTCHAS.md](GOTCHAS.md) for why merging
ions by name is unsafe.

Lipids and ions are never deleted, at any cutoff. Removing a lipid changes the
bilayer composition and removing an ion changes the ionic strength; the
restrained minimisation resolves those contacts instead.

## `md`

| key | default | meaning |
|---|---|---|
| `gmx_module` | – | environment module loaded before every `gmx` call |
| `replicas` | `3` | independent runs per model |
| `temperature_K` | `310` | |
| `dt_ps` | `0.002` | timestep for NPT and production |
| `nvt_dt_ps` | `0.001` | timestep for NVT |
| `nvt_ps` | `200` | NVT length |
| `npt_ns` | `1` | NPT length |
| `production_ns` | required | production length |
| `output_every_ps` | `50` | trajectory write interval |
| `tau_t_ps` | `0.1` | thermostat coupling time, equilibration |
| `tau_t_prod_ps` | `0.5` | thermostat coupling time, production |
| `tc_grps` | `[System]` | thermostat groups; must partition the system |
| `production_prefix` | `prod` | `-deffnm` for the production run |
| `centered_xtc` | `center_aligned.xtc` | output of the centring passes |
| `center_group` | `System` | group to centre on |
| `output_group` | `System` | group to write |
| `fit_group` | `Protein` | group to fit on in the final `trjconv` pass |

Lengths are given as physical times and converted to step counts, so changing
`dt_ps` does not require recomputing anything. A length that is not a whole
number of steps is an error rather than a silent truncation.

`tc_grps` must cover every atom exactly once. `build` verifies this, because
`grompp` will not: it checks that the groups exist, not that they partition the
system, so an incomplete cover runs with part of the system uncoupled.

`fit_group` matters downstream: the final `trjconv` pass puts the trajectory in
this group's frame. That is what lets an analysis use `gmx rms -fit none` to
measure motion *relative to the receptor* rather than in the lab frame.

## `slurm`

| key | default |
|---|---|
| `partitions` | `[gpu]` |
| `cpus_per_task` | `8` |
| `gpus` | `1` |
| `time` | `5000:00:00` |

For another scheduler, edit `md.RUN_SCRIPT`.

## `analysis`

Options shared by every analysis; each one also receives this whole section as
`ctx.options`.

| key | default | meaning |
|---|---|---|
| `equilibrate_ns` | `0` | frames before this are excluded from means |
| `salt_bridge_A` | `4.0` | conventional heavy-atom contact cutoff |
| `backbone_group` | `Backbone` | index group for backbone measurements |

By convention, maxima and extremes are reported over the whole trajectory;
only means and medians respect `equilibrate_ns`.

## `analyses`

A list of entries, each with a `type` naming a registered analysis, plus
whatever options that analysis reads. Order here is the order in the report.

```yaml
analyses:
  - type: gyration
    group: Protein
```

Give an entry a `name` when the same `type` appears more than once, so the two
sets of results stay distinguishable in the report and the CSV.

`membranemd analyses -c <config>` lists what is registered. Only a
demonstration analysis ships with the pipeline; see
[ANALYSES.md](ANALYSES.md) for the interface and the three ways to register
your own.
