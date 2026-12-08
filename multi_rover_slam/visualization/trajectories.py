"""Trajectory figures of one evaluated session: per rover (``trajectories_indiv.png``), all rovers in one plot
(``trajectories.png``), and image pairs of inter-robot loop closures (``loop_closures.png``).

They draw a :class:`cslam_bridge.evaluate.Evaluation`: ground truth, odometry and one estimate per rover.
``method`` says whose estimate it is (``cslam`` = Swarm-SLAM, ``gbp_c1`` = GBP, see ``style.json``): it sets
the estimate's line style and every label, so the same function draws SLAM and GBP sessions. Loop closures
belong to SLAM and are only drawn for it.

ATE numbers: per rover, odometry and estimate are both anchored at the rover's first ground-truth pose, so
they compare directly; "joint" is the estimate after one alignment for all rovers (as drawn), which also
counts errors between the rovers' frames.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import numpy as np

from cslam_bridge.evaluate import Evaluation, decode_key
from cslam_bridge.run_data import CameraStream

from . import style as S

SLAM = "cslam"

# Start / end of the ground truth and loop closures; shared by plots and legends so both always match.
_START = dict(ls="", marker="o", ms=3.6, mfc="white", mew=0.8)
_END = dict(ls="", marker="o", ms=3.6, mew=0.0)
_LC = dict(ls="", marker="o", ms=7.0, mfc="none", mew=0.8)
_INK = "0.2"


# ====================================================================== shared pieces

def _short(method: str) -> str:
    """Short name of the estimate in labels: ``SLAM`` or ``GBP``."""
    return "SLAM" if method == SLAM else "GBP" if method.startswith("gbp") else S.method_label(method)


def _lines(method: str) -> dict[str, dict]:
    """Line style per data type (``gt``, ``odometry``, ``optimized``); ``optimized`` gets the rover colour."""
    gt, odo = S.line("ground_truth"), S.line("odometry")
    est = S.method_style(method)
    return {
        "gt": dict(color=gt["color"], ls=gt["linestyle"], lw=gt["linewidth"]),
        "odometry": dict(color=odo["color"], ls=odo["linestyle"], lw=odo["linewidth"]),
        "optimized": dict(ls=est["linestyle"], lw=S.line("estimate")["linewidth"]),
    }


def _labels(method: str, odometry_source: str | None = None) -> dict[str, str]:
    odometry = f"Odometry ({odometry_source})" if odometry_source else "Odometry (anchored at first pose)"
    est = "Swarm-SLAM optimized" if method == SLAM else S.method_label(method)
    return {"gt": "Ground truth", "odometry": odometry, "optimized": f"{est} (rover colour)"}


def _legend_handles(method: str, lines: dict, labels: dict, n_lc: int) -> list:
    from matplotlib.lines import Line2D

    gt_c = lines["gt"]["color"]
    handles = [Line2D([], [], **{**lines[k], "color": lines[k].get("color", _INK)}, label=labels[k])
               for k in ("gt", "odometry", "optimized")]
    handles += [Line2D([], [], mec=gt_c, label="Initial pose (GT)", **_START),
                Line2D([], [], mfc=gt_c, mec=gt_c, label="Final pose (GT)", **_END)]
    if n_lc:
        handles.append(Line2D([], [], mec=S.HIGHLIGHT, label="Inter-robot loop closure", **_LC))
    return handles


def _loop_closure_points(result: Evaluation, method: str, keys=None) -> np.ndarray:
    """(N, 2) optimized positions of keyframes in an inter-robot loop closure (SLAM only); ``keys`` limits
    them to one rover's keyframes."""
    if method != SLAM:
        return np.zeros((0, 2))
    positions = {k: p for t in result.tracks for k, p in zip(t.keys, t.optimized)}
    own = set(keys) if keys is not None else set(positions)
    pts = [positions[k] for a, b in result.loop_closures for k in (a, b) if k in own and k in positions]
    return np.asarray(pts, dtype=float).reshape(-1, 3)[:, :2]


def _fmt_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h} h {m:02d} min" if h else f"{m} min {s:02d} s"


def _setup_lines(result: Evaluation, scene: dict | None, method: str = SLAM) -> list[tuple[str, str]]:
    """``(key, value)`` rows describing the run; ``scene`` is the run's ``scene.yaml``."""
    rows: list[tuple[str, str]] = []
    if scene:
        run, terrain, motion = scene.get("run", {}), scene.get("terrain", {}), scene.get("motion", {})
        cams, layout = scene.get("cameras", {}), scene.get("layout", {})
        types = sorted({r.get("type", "?") for r in scene.get("rovers", [])})
        rows += [
            ("Terrain", f"{terrain.get('kind', '?')}, {terrain.get('size_m', '?')} m"),
            ("Rovers", f"{len(scene.get('rovers', []))} × {', '.join(types)}"),
            ("Layout", f"{layout.get('kind', '?')}, {layout.get('spacing_m', '?')} m spacing"),
            ("Motion", f"{motion.get('kind', '?')}, {motion.get('speed_mps', '?')} m/s"),
        ]
        if "steps_run" in run and "step_dt_s" in run:
            rows.append(("Duration", f"{run['steps_run'] * run['step_dt_s']:.0f} s ({run.get('frames', '?')} frames)"))
        if cams:
            w, h = cams.get("resolution", ("?", "?"))
            rows.append(("Camera", f"RGB-D {w}×{h}, {cams.get('hfov_deg', '?'):g}° HFOV"))
    n_points = sum(len(t.keys) for t in result.tracks)
    rows.append(("Keyframes", f"{n_points}") if method == SLAM else ("Eval. points", f"{n_points} (SLAM keyframes)"))
    if method == SLAM:
        rows.insert(len(rows) - 1, ("Merged rovers", f"{sum(t.merged for t in result.tracks)} / {len(result.tracks)}"))
        rows.append(("Inter-robot LC", f"{len(result.loop_closures)}"))
    return rows


def _run_info(result: Evaluation, run_dir: Path | None, session_dir: Path | None = None) -> dict[str, str]:
    """Odometry source (from the SLAM session) and wall-clock compute times, where the folders record them."""
    from cslam_bridge import session as sessions

    info: dict[str, str] = {}
    if session_dir is not None:
        mode = sessions.odom_mode(session_dir)
        if mode is not None:
            info["odometry"] = sessions.ODOM_LABEL.get(mode, mode)
    if run_dir is not None:
        log = run_dir / "run.log"
        if log.is_file():
            stamp = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
            lines = log.read_text().splitlines()
            first = next((stamp.match(l) for l in lines if stamp.match(l)), None)
            done = next((stamp.match(l) for l in reversed(lines) if "Finished" in l and stamp.match(l)), None)
            if first and done:
                t0, t1 = (datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S") for m in (first, done))
                info["sim_time"] = _fmt_duration((t1 - t0).total_seconds())
    if result.log_dir is not None:
        # <slam>/<dd-mm-YYYY_HH-MM-SS>_experiment_robot_<id>/<dd-mm-YYYY_HH-MM-SS>: cslam start -> newest graph
        fmt = "%d-%m-%Y_%H-%M-%S"
        try:
            t0 = datetime.strptime(result.log_dir.parent.name.split("_experiment")[0], fmt)
            t1 = datetime.strptime(result.log_dir.name, fmt)
            info["slam_time"] = _fmt_duration((t1 - t0).total_seconds())
        except ValueError:
            pass
    return info


def _mean_m(values) -> str:
    values = [v for v in values if np.isfinite(v)]
    return _m(float(np.mean(values))) if values else "–"


def _m(value: float, unit: str = " m") -> str:
    """Metres, with a third decimal below 0.1 m so centimetre-level errors stay distinguishable."""
    return "–" if not np.isfinite(value) else f"{value:.{3 if abs(value) < 0.1 else 2}f}{unit}"


# ====================================================================== figures

def plot_trajectories_indiv(result: Evaluation, path: str | Path, scene: dict | None = None,
                            run_dir: str | Path | None = None, session_dir: str | Path | None = None,
                            max_cols: int = 5, method: str = SLAM,
                            extra_rows: list[tuple[str, str]] | None = None) -> None:
    """One top-down panel per rover (GT / odometry / estimate), up to ``max_cols`` per row, on shared axes.

    A header holds the title, the setup (``scene`` = the run's ``scene.yaml``; ``run_dir`` adds the simulation
    time, ``session_dir`` the odometry source and SLAM time, ``extra_rows`` any further ``(key, value)`` rows)
    and the legend. Each panel is titled with a hollow
    dot in the rover's colour, the reference for every other figure. For SLAM, black circles mark the rover's
    keyframes that take part in an inter-robot loop closure.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    run_dir = Path(run_dir) if run_dir is not None else None
    session_dir = Path(session_dir) if session_dir is not None else None
    tracks = result.tracks
    n = max(len(tracks), 1)
    ncols = min(max_cols, n)
    nrows = -(-n // ncols)
    info = _run_info(result, run_dir, session_dir)
    lines, labels = _lines(method), _labels(method, info.get("odometry"))
    short = _short(method)
    n_lc = len(_loop_closure_points(result, method))

    # Shared, square data window over everything that is plotted.
    pts = [getattr(t, a)[:, :2] for t in tracks for a in lines if len(getattr(t, a))]
    allp = np.concatenate(pts) if pts else np.zeros((1, 2))
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    center, half = (lo + hi) / 2, max(float((hi - lo).max()) / 2 * 1.06, 1.0)

    # Absolute layout in inches.
    fig_w, left, right, gap_x = 13.0, 0.75, 0.25, 0.22
    cell = min((fig_w - left - right - (ncols - 1) * gap_x) / ncols, 3.4)
    rows = _setup_lines(result, scene, method)
    if "odometry" in info:
        rows.insert(5, ("Odometry", info["odometry"]))
    if "sim_time" in info:
        rows.append(("Simulation time", info["sim_time"]))
    if "slam_time" in info and method == SLAM:
        rows.append(("SLAM time", info["slam_time"]))
    rows += list(extra_rows or [])
    per_col, row_h = -(-len(rows) // 3), 0.19
    title_h, sub_h, tick_h, bottom = 0.85, 0.40, 0.32, 0.45
    header_h = max(1.25, 0.2 + 0.27 + per_col * row_h)     # setup table grows with its rows
    pitch = sub_h + cell + tick_h
    fig_h = title_h + header_h + nrows * pitch + bottom
    fx = lambda inch: inch / fig_w  # noqa: E731
    fy = lambda inch: 1.0 - inch / fig_h  # noqa: E731  (inches from the top)

    with plt.rc_context(S.rc()):
        fig = plt.figure(figsize=(fig_w, fig_h))

        # Title and summary line.
        fig.text(fx(left), fy(0.28), "Per Rover Trajectory Evaluation", fontsize=15, weight="bold", va="top")
        terrain = (scene or {}).get("terrain", {}).get("kind", "")
        sub = [terrain.replace("_", " ")] if terrain else []
        if method == SLAM:
            sub += [f"{len(tracks)} rovers ({sum(t.merged for t in tracks)} merged)",
                    f"{len(result.loop_closures)} inter-robot loop closures"]
        else:
            sub.append(f"{len(tracks)} rovers")
        placed = [t for t in tracks if t.merged]
        if tracks:
            # Anchored: odometry and estimate both start at each rover's first GT pose (comparable per rover).
            # Joint: one alignment for all rovers in the estimate's shared map (as drawn), so a wrong merge shows.
            sub.append(f"mean ATE anchored: odometry {_mean_m([t.ate_odometry for t in placed])}, "
                       f"{short} {_mean_m([t.ate_optimized_anchored for t in placed])}  ·  "
                       f"joint: {short} {_mean_m([t.ate_optimized for t in placed])}")
        fig.text(fx(left), fy(0.62), "  ·  ".join(sub), fontsize=10, color="0.35", va="top")
        fig.add_artist(Line2D([fx(left), 1 - fx(right)], [fy(title_h - 0.05)] * 2, color="0.75", lw=0.6))

        # Setup, in three columns of key/value rows.
        top = title_h + 0.2
        fig.text(fx(left), fy(top), "Setup", fontsize=10, weight="bold", va="top")
        setup_w = fig_w - left - right - 4.5
        col_w = setup_w / 3
        for i, (key, value) in enumerate(rows):
            c, r = divmod(i, per_col)
            x, y = left + c * col_w, top + 0.27 + r * row_h
            fig.text(fx(x), fy(y), key, fontsize=8.5, color="0.4", va="top")
            fig.text(fx(x + 0.95), fy(y), value, fontsize=8.5, va="top")

        # Legend: data types and markers.
        fig.text(1 - fx(right + 4.35), fy(top), "Legend", fontsize=10, weight="bold", va="top")
        fig.legend(handles=_legend_handles(method, lines, labels, n_lc), loc="upper left",
                   bbox_to_anchor=(1 - fx(right + 4.4), fy(top + 0.2)), ncol=2, fontsize=8.5, handlelength=2.4,
                   columnspacing=1.0, labelspacing=0.55, borderaxespad=0.0)

        # Rover panels.
        gt_c = lines["gt"]["color"]
        grid_top = title_h + header_h
        for i, track in enumerate(tracks):
            r, c = divmod(i, ncols)
            x0, y_top = left + c * (cell + gap_x), grid_top + r * pitch + sub_h
            ax = fig.add_axes((fx(x0), fy(y_top + cell), fx(cell), cell / fig_h))
            color = S.rover_color(track.robot_id)
            for attr, z in (("gt", 2), ("odometry", 3), ("optimized", 4)):
                xy = getattr(track, attr)[:, :2]
                if len(xy):
                    ax.plot(xy[:, 0], xy[:, 1], zorder=z, **({**lines[attr], "color": color}
                                                              if attr == "optimized" else lines[attr]))
            if len(track.gt):
                ax.plot(*track.gt[0, :2], mec=gt_c, zorder=6, **_START)
                ax.plot(*track.gt[-1, :2], mfc=gt_c, mec=gt_c, zorder=6, **_END)
            lc = _loop_closure_points(result, method, track.keys)
            if len(lc):
                ax.plot(*lc.T, mec=S.HIGHLIGHT, zorder=7, **_LC)

            ax.set_xlim(center[0] - half, center[0] + half)
            ax.set_ylim(center[1] - half, center[1] + half)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(color="0.9", lw=0.5)
            ax.set_axisbelow(True)
            ax.tick_params(labelsize=7.5, length=2.5)
            ax.tick_params(labelbottom=i + ncols >= len(tracks), labelleft=c == 0)

            # "o rover_<i>": the hollow dot in the rover colour is the reference for every other figure.
            y_name = 1.0 + 0.21 / cell
            ax.plot([0.035], [y_name + 0.045 / cell * 2], transform=ax.transAxes, clip_on=False, ls="",
                    marker="o", ms=7, mfc="none", mec=color, mew=1.6)
            ax.text(0.075, y_name, f"rover_{track.robot_id}", transform=ax.transAxes, fontsize=10,
                    weight="bold", va="bottom")
            # ATE line (anchored odometry and estimate, then the estimate's joint ATE); numbers in their
            # trajectory's colour, pieces placed one after another.
            odo = _m(track.ate_odometry)
            pieces = [("ATE  odometry ", "0.35"), (odo, lines["odometry"]["color"] if odo != "–" else "0.35")]
            if track.merged:
                pieces += [(f"  ·  {short} ", "0.35"), (_m(track.ate_optimized_anchored), color),
                           ("  ·  joint ", "0.35"), (_m(track.ate_optimized), color)]
            else:
                pieces.append((f"  ·  {short} " + ("not merged" if method == SLAM else "–"), "0.35"))
            renderer, size = fig.canvas.get_renderer(), 8.0
            for _ in range(2):          # second pass: shrunk to the panel width if the first one overflowed
                x, artists = 0.0, []
                for text, tc in pieces:
                    t = ax.text(x, 1.0 + 0.05 / cell, text, transform=ax.transAxes, fontsize=size, color=tc,
                                va="bottom", weight="normal" if tc == "0.35" else "bold")
                    artists.append(t)
                    x += t.get_window_extent(renderer).width / ax.get_window_extent(renderer).width
                if x <= 1.0:
                    break
                for t in artists:
                    t.remove()
                size *= 0.98 / x

        # Shared axis labels.
        grid_bottom = grid_top + nrows * pitch - tick_h
        grid_w = ncols * cell + (ncols - 1) * gap_x
        fig.text(fx(left + grid_w / 2), fy(grid_bottom + 0.30), r"$x$ [m]", ha="center", va="top", fontsize=10)
        fig.text(fx(left - 0.5), fy((grid_top + grid_bottom) / 2), r"$y$ [m]", ha="center", va="center",
                 rotation=90, fontsize=10)

        fig.savefig(path, dpi=S.dpi())
        plt.close(fig)


def plot_trajectories(result: Evaluation, path: str | Path, scene: dict | None = None, method: str = SLAM,
                      extra_rows: list[tuple[str, str]] | None = None) -> None:
    """All rovers in one top-down plot (GT, odometry, estimate), with a side panel of rovers, legend and setup.

    Rovers are told apart by the estimate's colour and the hollow dot next to their id; ground truth and
    odometry are the same grey for everyone. For SLAM, black circles mark inter-robot loop closures; rovers
    that were never merged show GT and odometry only.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lines, labels = _lines(method), _labels(method)
    short = _short(method)
    setup = _setup_lines(result, scene, method) + list(extra_rows or [])
    # Side panel height in 13 pt rows (rover table, legend, setup); the figure grows so that it fits.
    n_rows = 5.3 + len(result.tracks) + 2.2 + 9.9 + 1.4 + len(setup) + 1.0
    fig_h = max(6.5, n_rows * 13.0 / 72.0 / 0.86)
    with plt.rc_context(S.rc()):
        fig = plt.figure(figsize=(10.5, fig_h))
        gs = fig.add_gridspec(1, 2, width_ratios=(1.0, 0.42), wspace=0.04, left=0.07, right=0.985, top=0.95,
                              bottom=0.09)
        ax, side = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
        side.axis("off")

        gt_c = lines["gt"]["color"]
        for track in result.tracks:
            color = S.rover_color(track.robot_id)
            for attr, z in (("gt", 2), ("odometry", 3), ("optimized", 4)):
                xy = getattr(track, attr)[:, :2]
                if len(xy):
                    ax.plot(xy[:, 0], xy[:, 1], zorder=z, **({**lines[attr], "color": color}
                                                              if attr == "optimized" else lines[attr]))
            if len(track.gt):
                ax.plot(*track.gt[0, :2], mec=color, zorder=5, **_START)
                ax.plot(*track.gt[-1, :2], mfc=color, zorder=5, **_END)
        lc = _loop_closure_points(result, method)
        if len(lc):
            ax.plot(*lc.T, mec=S.HIGHLIGHT, zorder=7, **_LC)

        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel(r"$x$ [m]")
        ax.set_ylabel(r"$y$ [m]")
        ax.grid(color="0.88", lw=0.5, zorder=0)
        ax.set_axisbelow(True)

        # Side panel, laid out top-down in rows of fixed height.
        bbox = side.get_position()
        row = 13.0 / (bbox.height * fig.get_figheight() * 72.0)  # 13 pt per row, in axes fraction
        x0, cols = 0.04, (0.04, 0.42, 0.63, 0.82)
        y = 1.0
        txt = dict(fontsize=8.5, va="top", transform=side.transAxes)
        rule = dict(color="0.6", lw=0.5, transform=side.transAxes, clip_on=False)

        def heading(text: str) -> None:
            nonlocal y
            side.text(x0, y, text, fontsize=9.5, weight="bold", va="top", transform=side.transAxes)
            y -= 1.4 * row

        # Section 1: rovers (hollow dot in the rover colour), with each rover's ATE.
        heading("Rovers  ·  ATE (RMSE [m], anchored | joint)")
        for x, head in zip(cols, ("Rover", "Odometry", short, "joint")):
            side.text(x + (0.08 if x == x0 else 0.0), y, head, color="0.35", **txt)
        y -= 1.1 * row
        side.plot([x0, 0.98], [y, y], **rule)
        y -= 0.3 * row
        ate = [(t.robot_id, t.ate_odometry, t.ate_optimized_anchored, t.ate_optimized) for t in result.tracks]
        for track, (rid, odo, anch, opt) in zip(result.tracks, ate):
            side.plot([x0 + 0.025], [y - 0.42 * row], ls="", marker="o", ms=6, mfc="none",
                      mec=S.rover_color(rid), mew=1.4, transform=side.transAxes, clip_on=False)
            side.text(cols[0] + 0.08, y, f"rover_{rid}", **txt)
            side.text(cols[1], y, "–" if np.isnan(odo) else f"{odo:.3f}", **txt)
            if track.merged:
                side.text(cols[2], y, "–" if np.isnan(anch) else f"{anch:.3f}", **txt)
                side.text(cols[3], y, f"{opt:.3f}", **txt)
            else:
                side.text(cols[2], y, "not merged" if method == SLAM else "–", color="0.45", style="italic", **txt)
            y -= row
        side.plot([x0, 0.98], [y, y], **rule)
        y -= 0.3 * row
        finite = [[a[i] for a in ate if np.isfinite(a[i])] for i in (1, 2, 3)]
        means = ("Mean", *(f"{np.mean(v):.3f}" if v else "–" for v in finite))
        for x, val in zip(cols, means):
            side.text(x + (0.08 if x == x0 else 0.0), y, val, weight="bold", **txt)
        y -= 2.2 * row

        # Section 2: line styles and markers.
        heading("Trajectory")
        leg = side.legend(handles=_legend_handles(method, lines, labels, len(lc)), loc="upper left",
                          bbox_to_anchor=(x0 - 0.035, y + 0.3 * row), fontsize=8.5, handlelength=2.6,
                          borderaxespad=0.0, labelspacing=0.45)
        fig.canvas.draw()
        y = leg.get_window_extent().transformed(side.transAxes.inverted()).y0 - 2.0 * row

        # Section 3: setup.
        heading("Setup")
        for key, value in setup:
            side.text(x0, y, key, color="0.35", **txt)
            side.text(x0 + 0.34, y, value, **txt)
            y -= row

        fig.savefig(path, dpi=S.dpi())
        plt.close(fig)


def plot_loop_closures(result: Evaluation, streams: list[CameraStream], path: str | Path, max_pairs: int = 6) -> bool:
    """Side-by-side RGB of the keyframe pairs of up to ``max_pairs`` inter-robot loop closures."""
    pairs = [(a, b) for a, b in result.loop_closures if a in result.stamps and b in result.stamps][:max_pairs]
    if not pairs:
        return False
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    by_robot = {s.robot_id: s for s in streams}
    fig, axes = plt.subplots(len(pairs), 2, figsize=(8, 3 * len(pairs)), squeeze=False)
    for row, pair in zip(axes, pairs):
        for ax, key in zip(row, pair):
            robot_id, keyframe_id = decode_key(key)
            stream = by_robot[robot_id]
            k = stream.nearest(result.stamps[key])
            ax.imshow(Image.open(stream.rgb[k]))
            ax.set_title(f"r{robot_id} kf {keyframe_id}  t={stream.stamps[k]:.1f}s", fontsize=9,
                         color=S.rover_color(robot_id))
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return True
