"""Index-group construction.

`gmx make_ndx` resolves a group *name* by case-insensitive substring match, and
when a name matches nothing it prints a notice and carries on. Two consequences
bite in practice:

*   Names containing characters the parser treats specially -- `Na+`, `Cl-` --
    can fail to match, so a command like ``TP3 | Na+ | Cl-`` silently produces
    a group missing those ions. Nothing fails; the thermostat group is simply
    wrong, and `grompp` accepts it because the groups it was given are valid.
*   A substring can match more groups than intended (`CL` matches `CL` and
    `Cl-`).

So this module never merges by name. It parses the group table make_ndx prints,
resolves each member to its *number* by exact name match, and merges
numerically. It then verifies that the groups meant to partition the system
actually sum to it -- the check that would have caught the above.
"""
from __future__ import annotations

import os
import re

from .gmx import Gmx

_ROW = re.compile(r"^\s*(\d+)\s+(.+?)\s*:\s*(\d+)\s+atoms", re.M)


def list_groups(gmx: Gmx, cwd: str, gro: str) -> dict[str, tuple[int, int]]:
    """{group name: (number, atom count)} for the default groups of a structure."""
    out = gmx.run(["make_ndx", "-f", gro, "-o", "_probe.ndx"],
                  cwd=cwd, stdin="q\n", log="make_ndx_probe.log")
    try:
        os.remove(os.path.join(cwd, "_probe.ndx"))
    except OSError:
        pass
    groups: dict[str, tuple[int, int]] = {}
    for num, name, natoms in _ROW.findall(out):
        groups.setdefault(name.strip(), (int(num), int(natoms)))
    if not groups:
        raise RuntimeError("could not parse any group from make_ndx output")
    return groups


def parse_ndx(path: str) -> dict[str, list[int]]:
    text = open(path).read()
    parts = re.split(r"\[\s*(.*?)\s*\]", text)[1:]
    return {parts[i]: [int(x) for x in parts[i + 1].split()]
            for i in range(0, len(parts), 2)}


def build(gmx: Gmx, cwd: str, gro: str, out: str = "index.ndx",
          merges: dict[str, list[str]] | None = None,
          partition: list[str] | None = None) -> dict[str, int]:
    """Write an index file with the default groups plus `merges`.

    merges
        ``{"MEM": ["POPG", "POPE"]}`` -- new group names mapped to the existing
        groups to union. Members are matched exactly, so ``Cl-`` means ``Cl-``
        and not ``CL``.
    partition
        Group names that must together cover every atom exactly once, typically
        the thermostat groups. Checked after writing; a mismatch raises.
    """
    merges = merges or {}
    groups = list_groups(gmx, cwd, gro)

    lines: list[str] = []
    next_num = max(n for n, _ in groups.values()) + 1
    created: dict[str, int] = {}
    for label, members in merges.items():
        nums = []
        for m in members:
            if m not in groups:
                raise KeyError(
                    f"group {m!r} is not in the structure's default groups "
                    f"({sorted(groups)}). A missing ion type usually means the "
                    f"topology and the .gro disagree.")
            nums.append(groups[m][0])
        lines.append(" | ".join(str(n) for n in nums))
        lines.append(f"name {next_num} {label}")
        created[label] = next_num
        next_num += 1
    lines.append("q")

    gmx.run(["make_ndx", "-f", gro, "-o", out], cwd=cwd,
            stdin="\n".join(lines) + "\n", log="make_ndx.log")

    written = parse_ndx(os.path.join(cwd, out))
    sizes = {k: len(v) for k, v in written.items()}

    for label, members in merges.items():
        if label not in sizes:
            raise RuntimeError(f"group {label!r} was not written to {out}")
        expect = sum(groups[m][1] for m in members)
        if sizes[label] != expect:
            raise RuntimeError(
                f"group {label!r} has {sizes[label]} atoms but its members sum "
                f"to {expect}; make_ndx dropped a member")

    if partition:
        total = sizes.get("System")
        if total is None:
            raise RuntimeError(f"{out} has no 'System' group")
        missing = [g for g in partition if g not in sizes]
        if missing:
            raise RuntimeError(f"{out} is missing partition groups {missing}")
        s = sum(sizes[g] for g in partition)
        if s != total:
            raise RuntimeError(
                f"partition groups {partition} sum to {s} atoms but System has "
                f"{total}. They must cover the system exactly once -- as "
                f"thermostat groups they are passed to tc-grps and grompp will "
                f"not catch an incomplete cover.")
    return sizes
