"""Per-session GBP figures from the common CSV results (docs/gbp_visualization_strategy.md, figures 2-4).

- errors_over_time: anchored position error per rover vs time, one line per method, event ticks
- consistency: NEES of GBP and reference per pose vs time with the chi-square bounds, plus overconfidence
- convergence: GBP's gap to the reference vs inner rounds, one point per Gauss-Newton step

All read only gbp.results / poses.csv / convergence.csv, so every method is drawn the same way. Per-rover
panels use the rover colour with the method's line style (``style.json``: GBP dotted, SLAM dashed, odometry
grey dashed); plots without a rover dimension use the method's own colour.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from cslam_bridge.run_data import STAMP_OFFSET_S  # noqa: E402
from gbp.evaluation import CHI2_6_95  # noqa: E402
from gbp.results import Results, anchored_errors  # noqa: E402

from . import style as S  # noqa: E402

TEXT, MUTED, GRID = "#1f2328", "#57606a", "#d0d7de"
EVENT_STYLE = {"sighting": dict(color=MUTED, alpha=0.35), "loop_closure": dict(color=S.HIGHLIGHT, alpha=0.8)}


def _style_axes(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def _time(stamps) -> np.ndarray:
    return np.asarray(stamps, dtype=float) - STAMP_OFFSET_S


def _grid(n: int, width: float = 4.0, height: float = 2.6):
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(width * cols, height * rows), squeeze=False, sharex=True)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, list(axes.flat)[:n]


def _rover_title(ax, rover: int) -> None:
    """Panel title "o rover_<i>": a hollow dot in the rover colour, the reference for every figure."""
    ax.plot([0.012], [1.07], transform=ax.transAxes, clip_on=False, ls="", marker="o", ms=6, mfc="none",
            mec=S.rover_color(rover), mew=1.4)
    ax.text(0.04, 1.07, f"rover_{rover}", transform=ax.transAxes, fontsize=9, color=TEXT, va="center")


def errors_over_time(results: Results, path: str | Path, methods: list[str] | None = None,
                     fps: float = 12.5, title: str = "") -> Path:
    """One panel per rover: anchored position error [m] vs simulation time per method, with ticks for the
    events that touched that rover (sightings grey, loop closures near-black). Rovers a method never placed in its
    shared map are drawn thin (their 'estimate' is odometry)."""
    methods = [m for m in (methods or results.methods()) if results.of(m)]
    rovers = sorted({t.rover for t in results.tracks})
    fig, axes = _grid(len(rovers))
    for ax, rover in zip(axes, rovers):
        _style_axes(ax)
        for method in methods:
            style = S.method_style(method)
            color = style["color"] if style.get("grey") else S.rover_color(rover)
            for t in results.of(method):
                if t.rover == rover:
                    ax.plot(_time(t.stamps), anchored_errors(t), color=color, linestyle=style["linestyle"],
                            linewidth=1.4 if t.in_shared_map or method == "odometry" else 0.7)
        ymax = ax.get_ylim()[1]
        for e in results.events:
            if rover in (e["rover_a"], e["rover_b"]):
                te = float(_time([e["stamp"]])[0])
                ax.plot([te, te], [0, 0.04 * ymax], linewidth=0.8, **EVENT_STYLE.get(e["type"], {}))
        ax.set_ylim(0, ymax)
        _rover_title(ax, rover)
    for ax in axes[-min(len(rovers), 3):]:
        ax.set_xlabel("time [s]", fontsize=8, color=MUTED)
    axes[0].set_ylabel("anchored position error [m]", fontsize=8, color=MUTED)
    handles = []
    for method in methods:
        style = S.method_style(method)
        color = style["color"] if style.get("grey") else TEXT
        handles.append(Line2D([], [], color=color, linestyle=style["linestyle"], linewidth=1.4,
                              label=style["label"] + ("" if style.get("grey") else " (rover colour)")))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.suptitle(title, y=0.995, fontsize=11, color=TEXT)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=len(handles),
               frameon=False, fontsize=9)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return Path(path)


def read_rows(path: str | Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def consistency(poses_csv: str | Path, path: str | Path, fps: float = 12.5, title: str = "") -> Path:
    """Top: NEES per pose vs time for GBP and reference (log scale), with E[NEES] = 6 and the chi-square 95 %
    bound; points above the bound claim more certainty than they have. Bottom: overconfidence
    trace(cov_ref) / trace(cov_gbp) per pose (> 1: GBP more certain than the exact marginal)."""
    rows = [r for r in read_rows(poses_csv) if r["nees_gbp"] not in ("nan", "")]
    t = np.array([int(r["frame"]) for r in rows]) / fps
    fig, (ax_n, ax_o) = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True, height_ratios=(2, 1))
    for ax in (ax_n, ax_o):
        _style_axes(ax)
    for key, method, marker in (("nees_ref", "reference_c1", "+"), ("nees_gbp", "gbp_c1", "o")):
        values = np.array([float(r[key]) for r in rows])
        inside = float(np.mean(values < CHI2_6_95))
        ax_n.scatter(t, values, s=10 if marker == "o" else 22, marker=marker, color=S.method_style(method)["color"],
                     linewidths=0.8, alpha=0.7,
                     label=f"{S.method_label(method)}: mean {values.mean():.1f}, {100 * inside:.0f} % below bound")
    ax_n.axhline(6.0, color=TEXT, linewidth=1.0, label="consistent mean (6)")
    ax_n.axhline(CHI2_6_95, color=TEXT, linewidth=1.0, linestyle=(0, (4, 2)), label="χ²₆ 95 % bound (12.6)")
    ax_n.set_yscale("log")
    ax_n.set_ylabel("NEES per pose", fontsize=8, color=MUTED)
    ax_n.legend(frameon=False, fontsize=8, loc="upper left")
    over = np.array([float(r["overconfidence"]) for r in rows])
    ax_o.scatter(t, over, s=8, color=S.method_style("gbp_c1")["color"], alpha=0.6)
    ax_o.axhline(1.0, color=TEXT, linewidth=1.0)
    ax_o.set_ylabel("overconfidence", fontsize=8, color=MUTED)
    ax_o.set_xlabel("time [s]", fontsize=8, color=MUTED)
    fig.suptitle(title, fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return Path(path)


def convergence(convergence_csv: str | Path, path: str | Path, title: str = "") -> Path:
    """Largest position and rotation gap between GBP and the centralized reference after every
    Gauss-Newton step, against the cumulative inner rounds (log scale)."""
    rows = read_rows(convergence_csv)
    rounds = np.cumsum([int(r["inner"]) for r in rows])
    fig, (ax_t, ax_r) = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, key, label in ((ax_t, "gap_trans_max_m", "max position gap to reference [m]"),
                           (ax_r, "gap_rot_max_deg", "max rotation gap to reference [deg]")):
        _style_axes(ax)
        values = np.maximum([float(r[key]) for r in rows], 1e-12)
        ax.plot(rounds, values, color=S.method_style("gbp_c1")["color"], linewidth=1.6, marker="o", markersize=5)
        for x, y, r in zip(rounds, values, rows):
            ax.annotate(r["gn_step"], (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7, color=MUTED)
        ax.set_yscale("log")
        ax.set_xlabel(f"cumulative inner {rows[0].get('schedule', 'steps')} steps", fontsize=8, color=MUTED)
        ax.set_ylabel(label, fontsize=8, color=MUTED)
    fig.suptitle(title, fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return Path(path)
