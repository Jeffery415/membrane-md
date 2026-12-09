"""A minimal working analysis, kept as a demonstration of the extension point.

Radius of gyration is about the simplest thing worth measuring, so this module
is short enough to read in one go and copy. It is a real analysis -- `analyses`
lists it and a config can use it -- but the point of it is the shape, not the
measurement.

    analyses:
      - type: gyration
        group: Protein

See docs/ANALYSES.md for the full interface.
"""
from __future__ import annotations

from .base import Analysis, Context, Pass
from . import register


@register
class Gyration(Analysis):
    """Radius of gyration of a chosen index group."""

    type = "gyration"

    def passes(self, ctx: Context) -> list[Pass]:
        group = self.spec.get("group", "Protein")
        return [Pass(
            args=["gyrate", "-s", ctx.tpr, "-f", ctx.xtc, "-n", ctx.system_ndx,
                  "-o", "gyrate.xvg", "-xvg", "none"],
            stdin=f"{group}\n",
            outputs=["gyrate.xvg"],
            log="gyrate.log")]

    def summarise(self, ctx: Context) -> dict:
        a = self.load(ctx, "gyrate.xvg")
        m = self.window(ctx, a)
        return {
            "rg_nm_mean": float(a[m, 1].mean()),
            "rg_nm_sd": float(a[m, 1].std()),
            # extremes over the whole run, not just the averaging window
            "rg_nm_min": float(a[:, 1].min()),
            "rg_nm_max": float(a[:, 1].max()),
        }

    def format(self, rows) -> str:
        out = ["", "radius of gyration (nm)",
               "  " + f"{'replica':26s}" + "".join(
                   f"{h:>10s}" for h in ["mean", "sd", "min", "max"])]
        for tag, r in rows:
            out.append("  " + f"{tag:26s}" + "".join(
                f"{r[k]:>10.3f}" for k in
                ("rg_nm_mean", "rg_nm_sd", "rg_nm_min", "rg_nm_max")))
        return "\n".join(out)
