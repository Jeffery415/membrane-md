# Writing an analysis

The pipeline's analysis layer is a plugin point. Nothing in the pipeline knows
what any particular analysis measures, so adding one does not involve changing
this package.

Only one analysis ships here — `gyration`, in
[`membranemd/analyses/example.py`](../membranemd/analyses/example.py) — and it
exists to be read and copied rather than because anyone needs it.

## The interface

An analysis is a class with three methods, two of them required.

```python
from membranemd.analyses import Analysis, Pass, register


@register
class Gyration(Analysis):
    """Radius of gyration of a chosen index group."""

    type = "gyration"              # the key used in a config's `analyses:`

    def passes(self, ctx):
        """GROMACS commands this analysis needs, in order."""
        group = self.spec.get("group", "Protein")
        return [Pass(args=["gyrate", "-s", ctx.tpr, "-f", ctx.xtc,
                           "-n", ctx.system_ndx,
                           "-o", "gyrate.xvg", "-xvg", "none"],
                     stdin=f"{group}\n",
                     outputs=["gyrate.xvg"],
                     log="gyrate.log")]

    def summarise(self, ctx):
        """Scalars for one replica, parsed from this analysis' own outputs."""
        a = self.load(ctx, "gyrate.xvg")
        m = self.window(ctx, a)
        return {"rg_nm_mean": float(a[m, 1].mean())}

    def format(self, rows):          # optional; a generic table is the default
        out = ["", "radius of gyration (nm)"]
        for tag, r in rows:
            out.append(f"  {tag:26s} {r['rg_nm_mean']:.3f}")
        return "\n".join(out)
```

Use it with:

```yaml
analyses:
  - type: gyration
    group: Protein
```

## What you are given

`self.spec` is the config entry verbatim, so anything you put under the
analysis in YAML arrives here. `self.name` is `spec["name"]` if set, otherwise
the type — set `name` when the same type appears more than once, so the two
sets of results stay distinguishable.

`ctx` (a `Context`) carries everything about one replica:

| field | meaning |
|---|---|
| `ctx.tpr` | the production run input, for `-s` |
| `ctx.xtc` | the centred, protein-fitted trajectory |
| `ctx.outdir` | where outputs go; already created |
| `ctx.system_ndx` | the system's `index.ndx`, with the merged groups |
| `ctx.replica_dir` | the replica directory, if you need `ions.gro` |
| `ctx.ligand_resname` | the ligand's topology residue name, or `None` |
| `ctx.equilibrate_ns` | frames before this are excluded from means |
| `ctx.options` | the whole `analysis:` config section |

`ctx.path(name)` resolves a name inside `outdir`.

Two helpers on `Analysis`:

- `self.load(ctx, name)` reads an `-xvg none` file into an array and **drops a
  truncated final line**, so summarising a trajectory that is still being
  written does not crash.
- `self.window(ctx, a)` returns the boolean mask for frames after
  `equilibrate_ns`, and raises a clear error if that discards everything.
- `self.selection(key)` accepts either a raw GROMACS selection string or a
  `{resname: ..., atoms: [...]}` mapping, so a config can use whichever is
  clearer.

## Registering it

Three options, in increasing order of formality.

**1. A module listed in the config.** The pipeline imports everything under
`plugins:` before resolving analysis types, so a module anywhere importable
works with no packaging at all:

```yaml
plugins:
  - mylab_analyses          # or mylab.md.analyses
analyses:
  - type: my_thing
```

**2. An entry point**, for an installed package:

```toml
[project.entry-points."membranemd.analyses"]
mylab = "mylab_analyses"
```

A plugin that fails to import is reported as a warning and does not stop the
run, so one broken plugin cannot block the others.

**3. In this package**, by adding a module to `membranemd/analyses/` and
importing it in `analyses/__init__.py`. Only worth it for something genuinely
general.

Check what is registered with:

```bash
membranemd analyses -c config/my_run.yaml
```

## Conventions worth following

**Keep outputs inside `ctx.outdir`.** The runner creates it and uses the
`outputs` list to decide whether a pass can be skipped on a re-run, so a pass
that writes somewhere else will be re-run every time.

**Return plain numbers from `summarise`.** They go straight into
`summary.csv` and `summary.json` with no special-casing. A string is fine for
something like a ranked list, but it will not aggregate.

**Respect `equilibrate_ns` for means, but not for extremes.** Report maxima and
closest approaches over the whole trajectory. Discarding the frame where
something interesting happened is rarely what anyone wants.

**Prefer one pass over many.** This is the constraint that shapes the whole
layer. A microsecond of a 110k-atom system is roughly 8 GB per replica, so each
read of the trajectory costs minutes, and a dozen replicas is ~100 GB. If
several measurements can share a single `gmx distance` or `gmx select` call, put
them in one `Pass` and split the columns in `summarise`.

A worked example of that: to apply a real hydrogen-bond criterion you need the
D–H···A *angle*, which looks like it needs coordinates. It does not — collect
`d(D,H)`, `d(H,A)` and `d(D,A)` as distances in the same pass and recover the
angle from the three sides by the cosine rule:

```python
cos = (d_dh**2 + d_ha**2 - d_da**2) / (2 * d_dh * d_ha)
angle = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
```

so no trajectory is ever decompressed in Python.

**Read [GOTCHAS.md](GOTCHAS.md) before writing selections.** Several GROMACS
behaviours will otherwise cost you an afternoon: `make_ndx` matches group names
by substring and drops unmatched ones silently, `gmx select` needs wildcards
quoted *inside* the selection and uses `"NAME" expr` rather than `NAME = expr`,
the bare `protein` keyword may not combine with `and`, `gmx distance -select`
needs each selection to resolve to a *pair* of positions, and
`gmx distance -oall` insists on a `.xvg` extension even with `-xvg none`.

## Testing one

`passes()` and `summarise()` are separable, which is the point: you can test
the parsing without GROMACS or a trajectory by writing a small `.xvg` by hand.

```python
def test_gyration(tmp_path):
    (tmp_path / "gyrate.xvg").write_text("0.0 2.0\n1.0 2.2\n")
    ctx = Context(tpr="", xtc="", outdir=str(tmp_path), system_ndx="",
                  replica_dir="", ligand_resname=None, equilibrate_ns=0)
    assert Gyration({}).summarise(ctx)["rg_nm_mean"] == 2.1
```
