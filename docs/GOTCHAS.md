# GROMACS behaviours that cost time

Each of these produced a wrong or failed result during development. The
pipeline works around all of them; this file is here so the workarounds are not
removed as "unnecessary complexity".

## `gmx make_ndx` matches group names by substring, and silently

Group names are resolved case-insensitively by substring, and a name that
matches nothing produces a notice rather than an error. Two ways this bites:

* `TP3 | Na+ | Cl-` can quietly drop the ions, because the parser treats some
  characters specially. The resulting group is simply too small.
* `CL` matches both `CL` and `Cl-`.

Neither is caught downstream: `grompp` validates that the groups you *gave* it
exist, not that they cover the system. An incomplete thermostat group is
accepted and the run proceeds with part of the system uncoupled.

**Workaround** (`membranemd/index.py`): never merge by name. Parse the group table
`make_ndx` prints, resolve each member to its *number* by exact name match,
merge numerically, then assert that the merged group's size equals the sum of
its members' sizes and that the thermostat groups sum to `System`.

Symptom if you hit it: `TP3_Ion` comes out 68570 instead of 68634, and
`tc-grps` no longer sums to the system size.

## `gmx select`: two syntax traps in one line

```
-select 'LIG_HEAVY = resname LIG and not name H*'
```

is wrong twice over:

1. **Wildcards must be quoted inside the selection**: `name "H*"`. Unquoted,
   you get `syntax error  Near '*'`.
2. **`NAME = expr` defines a variable, not a named selection.** A named
   selection is a string literal followed by the expression: `"NAME" expr`.
   With `=` you get `Too few selections provided`, because you defined a
   variable and then selected nothing.

Correct:

```
-select '"LIG_HEAVY" resname LIG and not name "H*"'
```

## The bare `protein` keyword may not combine with `and`

On at least GROMACS 2024.6, these all fail with a syntax error at the
operator:

```
protein and name CA          ->  Near 'and'   syntax error
protein && name CA           ->  Near '&&'    syntax error
(protein and name CA)        ->  Near 'protein'
```

while every equivalent built from other keywords is fine:

```
group "Protein" and name CA  ->  OK
resname LIG and name N1      ->  OK
resid 100 and name OE1 OE2   ->  OK
```

So write `group "Protein"`, never the bare `protein` keyword, in any selection
that is part of a larger expression. The failure is at parse time, which at
least makes it loud -- unlike the `make_ndx` case above.

## `gmx distance -oall` only accepts `.xvg`

```
-oall interactions.dat
  File name 'interactions.dat' cannot be used for this option.
  Only the following extensions are possible: .xvg
```

`-xvg none` controls the *format*, not the extension, so a file of bare columns
still has to be called `.xvg`. The check happens before the trajectory is
opened, but if an earlier pass in the same job already read the trajectory you
have still paid for it.

## A pipeline hides a non-zero exit status

```bash
gmx select ... | tail -3     # rc is tail's, not gmx's
```

With `set -e` this still looks like success, so a failed `gmx select` leaves no
index file and the script carries on to the next command. During development
this produced eleven "DONE" messages for jobs that had silently skipped three
of their five outputs.

**Workaround** (`membranemd/gmx.py`): never pipe; capture output in Python and
check the return code.

## `gmx distance -select` needs *pairs*

Each selection must resolve to an even number of positions, interpreted as
consecutive pairs. A three-atom selection is rejected, and a two-group
selection is not a group-to-group minimum — it is a pair.

So to measure one atom against three others you write three selections, each a
two-atom group:

```
(resname LIG and name O1) or (resid 100 and name NH1)
```

Order within the pair does not matter for a distance. For a genuine
group-to-group minimum, use `gmx pairdist -type min` instead.

## A `.gro` index column wraps past 99999

The atom index in a `.gro` file has five columns, so in a system with more than
99999 atoms it wraps: atom 120785 is written as `20785`, colliding with the
real atom 20785. The residue number in columns 1-5 wraps the same way.

Both are labels for display. The true 1-based atom index is the line's ordinal
position, which is what GROMACS itself uses and what `gmx select -oi` emits.
Building a lookup keyed on the *printed* index silently mislabels every atom
past the wrap -- and silently is the problem: it does not fail, it just returns
the wrong residues. The symptom that exposed it here was a protein-only
selection reporting water molecules.

## `gmx select -oi` writes 1-based indices

Not zero-based. Worth confirming against a known atom rather than assuming,
since the two bases differ by one and an off-by-one in an atom index gives you
a neighbouring atom in the same residue, which looks plausible.

## `trjconv` ordering for centring

Three passes, in this order and no other:

1. `-pbc cluster` — reassembles a solute split across the periodic boundary.
   **Must come first.** Centring before clustering centres on the midpoint of
   two halves sitting on opposite sides of the box.
2. `-pbc mol` — puts every other molecule back whole.
3. `-fit rot+trans` — removes global rotation and translation.

After step 3 the box vectors no longer correspond to the coordinates, so do not
apply minimum-image conventions to the output. Everything is contiguous, so
plain distances are correct.

Step 3 is also what makes `gmx rms -fit none` the right call for ligand RMSD
later: the trajectory is already in the protein's frame, so a further fit would
measure something different.

## `pdb2gmx` will bond across a gap

A model stitched from fragments with an 18 Å gap between `C(i)` and `N(i+1)`
gets a bond there, without complaint. The first minimisation step then produces
forces that are effectively infinite. Check junction distances before
`pdb2gmx`, not after (`protein.check_chain_breaks`).

## `pdb2gmx` has no flag for protonation states

amber14sb selects them through residue *names* — `GLH`, `ASH`, `HID`/`HIE`/
`HIP`, resolved via `aminoacids.r2b` and `aminoacids.rtp`. The only way to
specify them non-interactively is to rename the residues in the input PDB.

`-ss` prompts once per detected disulfide and reads one answer per prompt from
stdin; the pipeline feeds a repeated answer so the count does not have to be
known in advance.

## `grompp` not warning does not mean the system is neutral

It warns past a threshold, so a system off by a fraction of a charge passes
quietly. Sum the charges over the topology and its includes
(`system.topology_charge`).

## A reference system usually ships its own force field

A stock `amber14sb` will not contain the lipid atom types. `pdb2gmx` must be
pointed at the reference's copy via `GMXLIB`, or it fails with "Could not find
force field 'amber14sb' in current directory, install tree or GMXLIB path"
— confusingly, even though amber14sb *is* a standard force field name.

## `module` is not available in a non-interactive shell

`module load` is a shell function defined by an init script. In a
non-interactive `bash -c`, it does not exist. Source `/etc/profile.d/lmod.sh`
first — the pipeline does this in `gmx.MODULE_PRELUDE` and in the run script,
so neither depends on the submitting shell's environment.

## Filesystem contention, not GROMACS, sets analysis wall time

An analysis pass that takes 2 minutes on an idle node took 52 minutes on a node
sharing a filesystem with three other jobs — ~3 MB/s instead of ~65 MB/s. If
one task in an array is dramatically slower than its siblings, it is almost
certainly starved rather than hung; restarting it elsewhere is cheaper than
waiting.
