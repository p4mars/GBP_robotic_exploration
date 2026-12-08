"""Drawing layers of the overseer view.

A layer creates its matplotlib artists once in :meth:`Layer.setup` and only changes their data in
:meth:`Layer.update`, so rendering thousands of frames stays cheap. Everything is built in world
coordinates and projected with the overseer pose of the frame being drawn.

Classes follow the drawing order: backgrounds (photo, terrain wireframe), the scene (camera FOVs,
ground truth), the estimates (odometry, SLAM, GBP, beliefs, extra CSV results, error vectors), sightings
and rovers on top, then the HUDs. Colours and line styles come from ``visualization/style.json``: rovers by
colour, methods by line style (GBP dotted, SLAM dashed, odometry grey dashed, ground truth fine dark grey).

Estimates are batch solutions: they are revealed over time, not what a rover knew at that time.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .. import style as S
from .data import RunData, time_of_stamp
from .geometry import (
    convex_hull_2d,
    fov_bands,
    grid_lines,
    ground_circle,
    ground_ellipse,
    height_grid,
    offset_segments,
    project,
    shorten_segments,
)

###############
## Constants ##
###############

ALIGN_MODES = ("umeyama", "anchor")
"""World placement of every estimate: fitted as the joint ATE (``umeyama``) or exact (``anchor``)."""

GBP_METHODS = ("gbp_c1", "reference_c1")
GRAPH_MODES = ("all", "flash", "none")
"""GbpLayer factors: accumulated graph plus flashes, flashes only, or neither."""
"""Methods a GBP session may hold, newest first; :class:`GbpLayer` draws the first one present."""


@dataclass(frozen=True)
class Style:
    """Overseer colours that depend on the background; rover colours and line styles come from style.json."""
    background: str
    grid: str
    grid_alpha: float
    rock: str
    text: str
    ground_truth: str
    highlight: str


STYLES = {
    "light": Style(background="#ffffff", grid="#7d8590", grid_alpha=0.6, rock="#3d434b", text="#1f2328",
                   ground_truth=S.line("ground_truth")["color"], highlight=S.HIGHLIGHT),
    "dark": Style(background="#0d1117", grid="#6e7781", grid_alpha=0.55, rock="#adb5bd", text="#e6edf3",
                  ground_truth="#c9d1d9", highlight="#e6edf3"),
}


@dataclass
class ViewContext:
    data: RunData
    style: Style
    colors: list[tuple[float, float, float, float]]

    def project(self, frame: int, points_w: np.ndarray) -> np.ndarray:
        return project(self.data.overseer.K, self.data.overseer_pose(frame), points_w)


#############
## Helpers ##
#############


def _with_alpha(color, alpha) -> tuple[float, float, float, float]:
    return (*to_rgba(color)[:3], float(alpha))


def _nan_joined(polylines: list[np.ndarray], dim: int) -> np.ndarray:
    """Concatenate polylines with NaN rows in between (one artist, many disconnected lines)."""
    if not polylines:
        return np.zeros((0, dim))
    gap = np.full((1, dim), np.nan)
    return np.concatenate([part for line in polylines for part in (line, gap)], axis=0)


def _rover_index(data: RunData) -> dict[int, int]:
    """cslam robot id -> rover index of the overseer data (colours, ground truth)."""
    return {cam.robot_id: data.rovers.index(cam.label.split("__", 1)[0]) for cam in data.cameras}


def _load_results(result_dir: str | Path):
    from gbp import results as R

    result_dir = Path(result_dir)
    if not R.has_results(result_dir):
        raise FileNotFoundError(f"{result_dir} has no {R.TRAJECTORIES}; create it with "
                                "`python3 -c \"from gbp.export import export_session; export_session('<dir>')\"`")
    return R.read(result_dir)


def _evaluate_session(data: RunData, session: Path):
    from cslam_bridge import session as sessions
    from cslam_bridge.evaluate import evaluate

    return evaluate(data.cameras, sessions.logs_dir(session), sessions.bags_dir(session))


def _upto(times: np.ndarray, now: float) -> int:
    """Number of entries of a sorted time (or frame) array up to and including ``now``."""
    return int(np.searchsorted(times, now, side="right"))


def gbp_method(results) -> str | None:
    """The GBP method a session holds (:data:`GBP_METHODS` order), or None."""
    return next((m for m in GBP_METHODS if results.of(m)), None)


def gn_steps(session_dir: str | Path) -> int | None:
    """Gauss-Newton steps of a GBP session from its ``summary.yaml`` (``gbp.gn_steps``), if recorded."""
    path = Path(session_dir) / "summary.yaml"
    if not path.is_file():
        return None
    summary = yaml.safe_load(path.read_text()) or {}
    steps = (summary.get("gbp") or {}).get("gn_steps")
    return int(steps) if steps is not None else None


################
## Base layer ##
################


class Layer:
    zorder = 1.0

    def setup(self, ax, ctx: ViewContext) -> None:
        self.ax, self.ctx = ax, ctx

    def update(self, frame: int) -> None:
        pass

    def legend(self) -> list:
        return []


#################
## Backgrounds ##
#################


class PhotoLayer(Layer):
    """The rendered overseer image of the frame."""

    zorder = 0.0

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def setup(self, ax, ctx):
        super().setup(ax, ctx)
        width, height = ctx.data.overseer.resolution
        self.image = ax.imshow(np.zeros((height, width, 3), np.uint8), extent=(0, width, height, 0),
                               alpha=self.alpha, zorder=self.zorder, interpolation="antialiased")

    def update(self, frame):
        from PIL import Image

        with Image.open(self.ctx.data.overseer_rgb(frame)) as img:
            self.image.set_data(np.asarray(img.convert("RGB")))


class WireframeLayer(Layer):
    """Terrain as a projected height grid; meshes smaller than ``rock_max_m`` (rocks) as outlines."""

    zorder = 1.0

    def __init__(self, grid_m: float = 0.5, rock_max_m: float = 4.0):
        self.grid_m, self.rock_max_m = grid_m, rock_max_m

    def setup(self, ax, ctx):
        super().setup(ax, ctx)
        meshes = ctx.data.require_terrain()
        extent = [float(np.ptp(points[:, :2], axis=0).max()) for _, points in meshes]
        ground = [p for (_, p), e in zip(meshes, extent) if e > self.rock_max_m] or [p for _, p in meshes]
        rocks = [p for (_, p), e in zip(meshes, extent) if e <= self.rock_max_m and len(ground) < len(meshes)]
        self.nodes = height_grid(np.concatenate(ground, axis=0), self.grid_m)
        outlines = []
        for points in rocks:  # seen from above, a rock's outline is the hull of its xy footprint at its top
            hull = convex_hull_2d(points[:, :2])
            if len(hull) >= 3:
                outlines.append(np.column_stack((hull, np.full(len(hull), points[:, 2].max()))))
        self.rocks = _nan_joined(outlines, 3)
        style = ctx.style
        kw = dict(color=style.grid, alpha=style.grid_alpha, linewidth=0.55, zorder=self.zorder)
        (self.lines_x,) = ax.plot([], [], **kw)
        (self.lines_y,) = ax.plot([], [], **kw)
        (self.rock_lines,) = ax.plot([], [], color=style.rock, linewidth=1.0, zorder=self.zorder + 0.1)

    def update(self, frame):
        along_x, along_y = grid_lines(self.ctx.project(frame, self.nodes))
        self.lines_x.set_data(along_x[:, 0], along_x[:, 1])
        self.lines_y.set_data(along_y[:, 0], along_y[:, 1])
        if len(self.rocks):
            uv = self.ctx.project(frame, self.rocks)
            self.rock_lines.set_data(uv[:, 0], uv[:, 1])


###########
## Scene ##
###########


class FovLayer(Layer):
    """Horizontal field of view of every rover's front camera, fading out linearly to nothing at ``range_m``."""

    zorder = 2.0

    def __init__(self, range_m: float = 4.0, alpha: float = 0.22, n_bands: int = 12):
        self.range_m, self.alpha, self.n_bands = range_m, alpha, n_bands

    def setup(self, ax, ctx):
        super().setup(ax, ctx)
        self.patches = PolyCollection([], linewidths=0.0, zorder=self.zorder)
        ax.add_collection(self.patches)

    def update(self, frame):
        data, verts, faces = self.ctx.data, [], []
        for i, color in enumerate(self.ctx.colors):
            pose = data.cam_pose[frame, i]
            if not np.isfinite(pose).all():
                continue
            sectors, depth = fov_bands(pose, data.cam_hfov_rad[i], self.range_m, self.n_bands)
            for sector, d in zip(sectors, depth):
                uv = self.ctx.project(frame, sector)
                if np.isfinite(uv).all():
                    verts.append(uv)
                    faces.append(_with_alpha(color, self.alpha * (1.0 - d)))
        self.patches.set_verts(verts)
        self.patches.set_facecolor(faces)

    def legend(self):
        hfov = np.degrees(np.nanmax(self.ctx.data.cam_hfov_rad))
        return [Patch(facecolor=_with_alpha(self.ctx.style.text, 0.12), edgecolor="none",
                      label=f"camera FOV ({hfov:.0f}°)")]


class GroundTruthLayer(Layer):
    """Ground-truth camera path of every rover up to now (the last ``trail_s`` seconds if given), as a fine
    dark-grey line for all rovers: rover identity is carried by the estimates and the rover outlines."""

    zorder = 3.0

    def __init__(self, trail_s: float | None = None):
        self.trail_s = trail_s

    def setup(self, ax, ctx):
        super().setup(ax, ctx)
        gt = S.line("ground_truth")
        self.window = None if self.trail_s is None else max(int(round(self.trail_s * ctx.data.fps)), 1)
        (self.lines,) = ax.plot([], [], color=ctx.style.ground_truth, linestyle=gt["linestyle"],
                                linewidth=gt["linewidth"], zorder=self.zorder)

    def update(self, frame):
        data = self.ctx.data
        lo = 0 if self.window is None else max(frame - self.window, 0)
        paths = data.cam_pose[lo:frame + 1, :, :3, 3]          # (k, R, 3) camera positions
        uv = self.ctx.project(frame, paths)                     # (k, R, 2)
        joined = _nan_joined([uv[:, i] for i in range(uv.shape[1])], 2)
        self.lines.set_data(joined[:, 0], joined[:, 1])

    def legend(self):
        gt = S.line("ground_truth")
        suffix = "" if self.trail_s is None else f", last {self.trail_s:g} s"
        return [Line2D([], [], color=self.ctx.style.ground_truth, linestyle=gt["linestyle"],
                       linewidth=gt["linewidth"] + 0.4, label=f"ground truth{suffix}")]


###############
## Estimates ##
###############


class OdometryLayer(Layer):
    """Non-optimized odometry per rover, anchored at the ground-truth camera pose of its first point, grey dashed.

    Source: the ``odometry`` method of a GBP session's CSV results (``gbp``), else the odometry of a cslam
    session (``session``, anchored the same way by :func:`cslam_bridge.evaluate.anchor_to_first`).
    """

    zorder = 3.5

    def __init__(self, *, gbp: str | Path | None = None, session: str | Path | None = None):
        if gbp is None and session is None:
            raise ValueError("The `odometry` overlay needs a GBP session or a SLAM session")
        self.gbp = Path(gbp) if gbp is not None else None
        self.session = Path(session) if session is not None else None

    def setup(self, ax, ctx):
        super().setup(ax, ctx)
        data = ctx.data
        self.tracks = []  # (frames (K,), world positions (K, 3))
        if self.gbp is not None:
            res = _load_results(self.gbp)
            self.tracks = [(t.frames, res.world_poses(t)[:, :3, 3]) for t in res.of("odometry")]
        if not self.tracks and self.session is not None:
            result = _evaluate_session(data, self.session)
            frame_of = {stream.robot_id: stream for stream in data.cameras}
            for track in result.tracks:
                if track.merged and len(track.odometry):
                    stream = frame_of[track.robot_id]
                    frames = np.array([int(stream.rgb[stream.nearest(result.stamps[k])].stem) for k in track.keys])
                    order = np.argsort(frames, kind="stable")
                    self.tracks.append((frames[order], track.odometry[order]))
        odo = S.line("odometry")
        (self.lines,) = ax.plot([], [], color=odo["color"], linestyle=odo["linestyle"], linewidth=odo["linewidth"],
                                zorder=self.zorder)

    def update(self, frame):
        parts = [self.ctx.project(frame, positions[:_upto(frames, frame)]) for frames, positions in self.tracks]
        joined = _nan_joined(parts, 2)
        self.lines.set_data(joined[:, 0], joined[:, 1])

    def legend(self):
        if not self.tracks:
            return []
        odo = S.line("odometry")
        return [Line2D([], [], color=odo["color"], linestyle=odo["linestyle"], linewidth=odo["linewidth"] + 0.4,
                       label="odometry (not optimized)")]


class SlamLayer(Layer):
    """Keyframe positions of a cslam session, dashed in the rover colour, plus inter-robot loop closures.

    Uses the final optimized graph, aligned to ground truth with one transform for all rovers
    (:func:`cslam_bridge.evaluate.evaluate`). Loop closures only pass at a few cm baseline, so each is a
    hollow circle at the midpoint of its two keyframe estimates, from the time both exist.
    """

    zorder = 4.0

    def __init__(self, session: str | Path):
        self.session = Path(session)

    def setup(self, ax, ctx):
        super().setup(ax, ctx)
        data = ctx.data
        result = _evaluate_session(data, self.session)
        rover_of = _rover_index(data)
        self.tracks = []  # (rover index, times (K,), positions (K, 3))
        position_of: dict[int, tuple[float, np.ndarray]] = {}
        for track in result.tracks:
            if not track.merged or not len(track.optimized):
                continue
            times = np.array([time_of_stamp(result.stamps[k]) for k in track.keys])
            order = np.argsort(times, kind="stable")
            self.tracks.append((rover_of[track.robot_id], times[order], track.optimized[order]))
            position_of.update({k: (t, p) for k, t, p in zip(track.keys, times, track.optimized)})
        closures = sorted(((max(position_of[a][0], position_of[b][0]), 0.5 * (position_of[a][1] + position_of[b][1]))
                           for a, b in result.loop_closures if a in position_of and b in position_of),
                          key=lambda c: c[0])
        self.lc_times = np.array([c[0] for c in closures])
        self.lc_points = np.array([c[1] for c in closures]).reshape(-1, 3)

        style = S.method_style("cslam")
        self.lines, self.heads = [], []
        for rover, _, _ in self.tracks:
            color = ctx.colors[rover]
            (line,) = ax.plot([], [], color=color, linewidth=1.1, linestyle=style["linestyle"], zorder=self.zorder)
            (head,) = ax.plot([], [], marker="o", markersize=5, markerfacecolor="none", markeredgecolor=color,
                              markeredgewidth=1.3, linestyle="none", zorder=self.zorder + 0.1)
            self.lines.append(line)
            self.heads.append(head)
        (self.closures,) = ax.plot([], [], **self._lc_marker(), zorder=self.zorder + 0.2)

    def update(self, frame):
        t = self.ctx.data.time_s[frame]
        for (_, times, positions), line, head in zip(self.tracks, self.lines, self.heads):
            uv = self.ctx.project(frame, positions[:_upto(times, t)])
            line.set_data(uv[:, 0], uv[:, 1])
            head.set_data(uv[-1:, 0], uv[-1:, 1])
        uv = self.ctx.project(frame, self.lc_points[:_upto(self.lc_times, t)])
        self.closures.set_data(uv[:, 0], uv[:, 1])

    def legend(self):
        style = S.method_style("cslam")
        handles = [Line2D([], [], color=self.ctx.style.text, linewidth=1.1, linestyle=style["linestyle"],
                          marker="o", markerfacecolor="none", markevery=[-1], label=f"{style['label']} keyframes")]
        if len(self.lc_times):
            handles.append(Line2D([], [], **self._lc_marker(),
                                  label=f"inter-robot loop closure ({len(self.lc_times)})"))
        return handles

    def _lc_marker(self) -> dict:
        return dict(marker="o", markersize=9, markerfacecolor="none", markeredgecolor=self.ctx.style.highlight,
                    markeredgewidth=1.6, linestyle="none")


class GbpLayer(Layer):
    """The GBP estimate of a GBP session's CSV results, dotted in the rover colour, and its factor graph.

    Draws the newest GBP method in the session (:data:`GBP_METHODS`). The factor graph is every sighting factor
    so far as a faint dash-dot edge between the two keyframe estimates it connects; each new factor flashes in
    the observer's (sender's) colour for ``flash_s``. ``graph``: ``"all"`` (graph and flashes), ``"flash"``
    (flashes only) or ``"none"``.
    """

    zorder = 4.5

    def __init__(self, session: str | Path, *, align: str = "umeyama", graph: str = "all", flash_s: float = 0.4):
        if align not in ALIGN_MODES:
            raise ValueError(f"align must be one of {ALIGN_MODES}, got {align!r}")
        if graph not in GRAPH_MODES:
            raise ValueError(f"graph must be one of {GRAPH_MODES}, got {graph!r}")
        self.session, self.align, self.graph, self.flash_s = Path(session), align, graph, flash_s

    def setup(self, ax, ctx):
        super().setup(ax, ctx)
        res = _load_results(self.session)
        self.method = gbp_method(res)
        if self.method is None:
            raise ValueError(f"{self.session} holds no GBP estimate ({', '.join(GBP_METHODS)})")
        rover_of = _rover_index(ctx.data)
        self.tracks = [(rover_of[t.rover], t.frames, res.world_poses(t, self.align)[:, :3, 3])
                       for t in res.of(self.method)]
        self._setup_graph(res, rover_of)

        style = S.method_style(self.method)
        self.lines, self.heads = [], []
        for rover, _, _ in self.tracks:
            color = ctx.colors[rover]
            (line,) = ax.plot([], [], color=color, linewidth=1.3, linestyle=style["linestyle"], zorder=self.zorder)
            (head,) = ax.plot([], [], marker="s", markersize=4.5, markerfacecolor="none", markeredgecolor=color,
                              markeredgewidth=1.3, linestyle="none", zorder=self.zorder + 0.1)
            self.lines.append(line)
            self.heads.append(head)
        fg = S.factor_graph()
        self.graph_lines = LineCollection([], colors=[_with_alpha(ctx.style.text, fg["alpha"])],
                                          linewidths=fg["linewidth"], linestyles=fg["linestyle"],
                                          zorder=self.zorder - 0.2)
        self.flash_lines = LineCollection([], linewidths=fg["flash_linewidth"], capstyle="round",
                                          zorder=self.zorder + 0.2)
        self.flash_alpha = fg["flash_alpha"]
        ax.add_collection(self.graph_lines)
        ax.add_collection(self.flash_lines)

    def update(self, frame):
        for (_, frames, positions), line, head in zip(self.tracks, self.lines, self.heads):
            uv = self.ctx.project(frame, positions[:_upto(frames, frame)])
            line.set_data(uv[:, 0], uv[:, 1])
            head.set_data(uv[-1:, 0], uv[-1:, 1])
        if self.graph == "none" or not len(self.edge_frames):
            return
        if self.graph == "all":
            segs, keep = self._project_segments(frame, self.edge_points[:_upto(self.edge_frames, frame)])
            self.graph_lines.set_segments(segs[keep])
        lo, hi = np.searchsorted(self.edge_frames, (frame - self.flash_n, frame), side="right")
        segs, keep = self._project_segments(frame, self.edge_points[lo:hi])
        alpha = self.flash_alpha * (1.0 - (frame - self.edge_frames[lo:hi]) / self.flash_n)
        colors = [_with_alpha(self.ctx.colors[s], a) for s, a in zip(self.edge_senders[lo:hi], alpha)]
        self.flash_lines.set_segments(segs[keep])
        self.flash_lines.set_color([c for c, k in zip(colors, keep) if k])

    def legend(self):
        style, c = S.method_style(self.method), self.ctx.style.text
        handles = [Line2D([], [], color=c, linewidth=1.3, linestyle=style["linestyle"], marker="s",
                          markerfacecolor="none", markevery=[-1], label=style["label"])]
        if self.graph != "none" and len(self.edge_frames):
            fg = S.factor_graph()
            if self.graph == "all":
                handles.append(Line2D([], [], color=c, linewidth=fg["linewidth"] + 0.3, linestyle=fg["linestyle"],
                                      alpha=min(1.0, 2 * fg["alpha"]), label=f"{style['label']} factor graph"))
            handles.append(Line2D([], [], color=c, linewidth=fg["flash_linewidth"], alpha=fg["flash_alpha"],
                                  label="new factor (sender colour)"))
        return handles

    def _setup_graph(self, res, rover_of: dict[int, int]) -> None:
        """Sighting factors as (frame, sender rover index, (2, 3) keyframe estimates), in time order."""
        keyframes = {}   # robot id -> (keyframe frames, world positions), from the beliefs if present
        A = res.alignments.get((self.method, -1, self.align))
        for (method, rover), (frames, _, est) in res.covariances.items():
            if method == self.method and A is not None:
                keyframes[rover] = (np.asarray(frames, dtype=int), (A @ est)[:, :3, 3])
        if not keyframes:
            keyframes = {t.rover: (t.frames, res.world_poses(t, self.align)[:, :3, 3]) for t in res.of(self.method)}

        def at(rover: int, frame: int):
            frames, positions = keyframes.get(rover, (np.zeros(0, dtype=int), None))
            k = _upto(frames, frame) - 1
            return positions[k] if k >= 0 else None

        edges = []
        for e in sorted((e for e in res.events if e["type"] == "sighting"), key=lambda e: e["frame"]):
            a, b = at(e["rover_a"], int(e["frame"])), at(e["rover_b"], int(e["frame"]))
            if a is not None and b is not None and e["rover_a"] in rover_of:
                edges.append((int(e["frame"]), rover_of[e["rover_a"]], np.array([a, b])))
        self.edge_frames = np.array([f for f, _, _ in edges], dtype=int)
        self.edge_senders = np.array([s for _, s, _ in edges], dtype=int)
        self.edge_points = np.array([p for _, _, p in edges]).reshape(-1, 2, 3)
        self.flash_n = max(int(round(self.flash_s * self.ctx.data.fps)), 1)

    def _project_segments(self, frame: int, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Projected ``(N, 2, 2)`` segments and which of them lie fully in front of the camera."""
        segs = self.ctx.project(frame, points).reshape(-1, 2, 2)
        return segs, np.isfinite(segs).all(axis=(1, 2))


class BeliefLayer(Layer):
    """2σ ground ellipse of each rover's latest GBP keyframe belief (position block rotated into the world),
    highlighted when the true position lies outside it (consistency at a glance: about 86 % of 2σ ellipses
    should contain the truth)."""

    zorder = 4.6

    def __init__(self, session: str | Path, *, align: str = "umeyama", n_sigma: float = 2.0, consistency: bool = True):
        self.session, self.align, self.n_sigma, self.consistency = Path(session), align, n_sigma, consistency

    def setup(self, ax, ctx):
        super().setup(ax, ctx)
        res = _load_results(self.session)
        method = gbp_method(res)
        rover_of = _rover_index(ctx.data)
        A = res.alignments.get((method, -1, self.align))
        self.beliefs = []   # (rover index, keyframe frames (K,), world positions (K, 3), world position covs (K, 3, 3))
        for (m, rover), (frames, cov, est) in res.covariances.items():
            if m != method or A is None:
                continue
            world = A @ est
            R_ = world[:, :3, :3]
            pos_cov = R_ @ cov[:, 3:, 3:] @ R_.transpose(0, 2, 1)     # right perturbation: translation in the pose frame
            self.beliefs.append((rover_of[rover], np.asarray(frames, dtype=int), world[:, :3, 3], pos_cov))
        self.ellipses = [ax.plot([], [], color=ctx.colors[r], linewidth=1.0, zorder=self.zorder)[0]
                         for r, *_ in self.beliefs]

    def update(self, frame):
        data = self.ctx.data
        for (rover, frames, positions, covs), ell in zip(self.beliefs, self.ellipses):
            k = _upto(frames, frame) - 1
            if k < 0:
                ell.set_data([], [])
                continue
            pos, cov2 = positions[k], covs[k][:2, :2]
            ring = self.ctx.project(frame, ground_ellipse(pos, cov2, self.n_sigma))
            ell.set_data(ring[:, 0], ring[:, 1])
            color = self.ctx.colors[rover]
            if self.consistency:
                d = data.cam_pose[int(frames[k]), rover][:2, 3] - pos[:2]
                if np.isfinite(d).all() and d @ np.linalg.solve(cov2, d) > self.n_sigma ** 2:
                    color = self.ctx.style.highlight
            ell.set_color(color)

    def legend(self):
        if not self.beliefs:
            return []
        handles = [Line2D([], [], color=self.ctx.style.text, linewidth=1.0,
                          label=f"GBP {self.n_sigma:g}σ position belief (latest keyframe)")]
        if self.consistency:
            handles.append(Line2D([], [], color=self.ctx.style.highlight, linewidth=1.0,
                                  label="truth outside the ellipse"))
        return handles


class MethodLayer(Layer):
    """Estimated camera tracks of any methods of a session's CSV results (``--results``), each in the rover
    colour with its method's line style; rovers a method never placed in its shared map are drawn thin with ×."""

    zorder = 4.2

    def __init__(self, result_dir: str | Path, *, methods: list[str] | None = None, align: str = "umeyama",
                 with_odometry: bool = False):
        if align not in ALIGN_MODES:
            raise ValueError(f"align must be one of {ALIGN_MODES}, got {align!r}")
        self.result_dir, self.align = Path(result_dir), align
        self.methods, self.with_odometry = methods, with_odometry

    def setup(self, ax, ctx):
        super().setup(ax, ctx)
        res = _load_results(self.result_dir)
        rover_of = _rover_index(ctx.data)
        wanted = self.methods or [m for m in res.methods()
                                  if (m != "odometry" or self.with_odometry) and m != "phase_a"]
        self.shown = [m for m in wanted if res.of(m)]
        self.tracks = []    # (method, rover index, frames, world positions, in map)
        for method in self.shown:
            for t in res.of(method):
                self.tracks.append((method, rover_of[t.rover], t.frames, res.world_poses(t, self.align)[:, :3, 3],
                                    t.in_shared_map))
        self.lines, self.heads = [], []
        for method, rover, _, _, in_map in self.tracks:
            style = S.method_style(method)
            color = style["color"] if style.get("grey") else ctx.colors[rover]
            (line,) = ax.plot([], [], color=color, linestyle=style["linestyle"],
                              linewidth=1.3 if in_map else 0.8, alpha=0.95 if in_map else 0.5, zorder=self.zorder)
            (head,) = ax.plot([], [], marker=style.get("marker", "o") if in_map else "x", markersize=5,
                              markerfacecolor="none", markeredgecolor=color, markeredgewidth=1.3, linestyle="none",
                              zorder=self.zorder + 0.1)
            self.lines.append(line)
            self.heads.append(head)
        self.any_outside = any(not in_map for *_, in_map in self.tracks)

    def update(self, frame):
        for (_, _, frames, positions, _), line, head in zip(self.tracks, self.lines, self.heads):
            uv = self.ctx.project(frame, positions[:_upto(frames, frame)])
            line.set_data(uv[:, 0], uv[:, 1])
            head.set_data(uv[-1:, 0], uv[-1:, 1])

    def legend(self):
        c = self.ctx.style.text
        handles = []
        for m in self.shown:
            style = S.method_style(m)
            handles.append(Line2D([], [], color=c, linewidth=1.3, linestyle=style["linestyle"],
                                  marker=style.get("marker", "o"), markerfacecolor="none", markevery=[-1],
                                  label=f"{style['label']} [{self.result_dir.name}]"))
        if self.any_outside:
            handles.append(Line2D([], [], color=c, linewidth=0.8, alpha=0.5, marker="x", markevery=[-1],
                                  label="not in the method's shared map (odometry)"))
        return handles


class ErrorLayer(Layer):
    """Error vectors: a thin segment from each method's current estimate to the true camera position at the
    same evaluation point, so the methods' errors can be compared frame by frame."""

    zorder = 4.4

    def __init__(self, result_dir: str | Path, *, methods: list[str] | None = None, align: str = "umeyama"):
        self.result_dir, self.methods, self.align = Path(result_dir), methods, align

    def setup(self, ax, ctx):
        super().setup(ax, ctx)
        res = _load_results(self.result_dir)
        rover_of = _rover_index(ctx.data)
        wanted = self.methods or [m for m in res.methods() if m not in ("odometry", "phase_a")]
        self.items = []     # (frames, est positions, gt positions)
        colors, styles = [], []
        for method in wanted:
            for t in res.of(method):
                self.items.append((t.frames, res.world_poses(t, self.align)[:, :3, 3], t.gt[:, :3, 3]))
                colors.append(ctx.colors[rover_of[t.rover]])
                styles.append(S.method_style(method)["linestyle"])
        self.lines = LineCollection([], colors=colors, linestyles=styles, linewidths=1.0, zorder=self.zorder)
        ax.add_collection(self.lines)

    def update(self, frame):
        segs = []
        for frames, est, gt in self.items:
            k = _upto(frames, frame) - 1
            segs.append(self.ctx.project(frame, np.array([est[k], gt[k]])) if k >= 0 else np.full((2, 2), np.nan))
        self.lines.set_segments(segs)

    def legend(self):
        return [Line2D([], [], color=self.ctx.style.text, linewidth=1.0, label="error: estimate → truth")]


############################
## Sightings and rovers ##
############################


class ObservationLayer(Layer):
    """Rover-to-rover sightings from ``observations.csv``, in the observer's colour.

    Solid: the target is in the camera's FOV and not hidden by terrain; dashed: in the FOV but occluded.
    ``i → j`` and ``j → i`` are drawn as two parallel lanes.
    """

    zorder = 5.0

    def __init__(self, lane_m: float = 0.07):
        self.lane_m = lane_m

    def setup(self, ax, ctx):
        super().setup(ax, ctx)
        ob = S.observation()
        self.alphas = ob["alpha"], ob["occluded_alpha"]
        self.visible = LineCollection([], linewidths=ob["linewidth"], zorder=self.zorder)
        self.occluded = LineCollection([], linewidths=ob["occluded_linewidth"], linestyles=(0, (3, 3)),
                                       zorder=self.zorder)
        ax.add_collection(self.visible)
        ax.add_collection(self.occluded)

    def update(self, frame):
        data, obs = self.ctx.data, self.ctx.data.observations
        rows = obs.at(frame)
        observer, target = obs.observer[rows], obs.target[rows]
        in_fov, visible = obs.in_fov[rows], obs.visible[rows]
        for artist, mask, alpha in ((self.visible, in_fov & visible, self.alphas[0]),
                                    (self.occluded, in_fov & ~visible, self.alphas[1])):
            o, t = observer[mask], target[mask]
            a, b = data.rover_pos[frame, o], data.rover_pos[frame, t]
            a, b = shorten_segments(a, b, data.radius_m[o], data.radius_m[t])
            a, b = offset_segments(a, b, self.lane_m)
            segs = np.stack((self.ctx.project(frame, a), self.ctx.project(frame, b)), axis=1)
            keep = np.isfinite(segs).all(axis=(1, 2))
            artist.set_segments(segs[keep])
            artist.set_color([_with_alpha(self.ctx.colors[i], alpha) for i in o[keep]])

    def legend(self):
        c = self.ctx.style.text
        ob = S.observation()
        return [Line2D([], [], color=c, linewidth=ob["linewidth"], alpha=ob["alpha"], label="sees rover (observer colour)"),
                Line2D([], [], color=c, linewidth=ob["occluded_linewidth"], linestyle=(0, (3, 3)),
                       alpha=ob["occluded_alpha"], label="in FOV, occluded")]


class RoverLayer(Layer):
    """Footprint circle, heading tick and label of every rover at its ground-truth pose."""

    zorder = 6.0

    def setup(self, ax, ctx):
        super().setup(ax, ctx)
        self.outlines, self.ticks, self.labels = [], [], []
        for i, color in enumerate(ctx.colors):
            (outline,) = ax.plot([], [], color=color, linewidth=1.8, zorder=self.zorder)
            (tick,) = ax.plot([], [], color=color, linewidth=1.8, solid_capstyle="round", zorder=self.zorder)
            label = ax.text(0, 0, f"r{i}", color=color, fontsize=9, fontweight="bold", ha="center", va="bottom",
                            zorder=self.zorder, clip_on=True)
            self.outlines.append(outline)
            self.ticks.append(tick)
            self.labels.append(label)

    def update(self, frame):
        data = self.ctx.data
        positions, headings = data.rover_pos[frame], data.heading(frame)
        for i, (outline, tick, label) in enumerate(zip(self.outlines, self.ticks, self.labels)):
            p, r = positions[i], data.radius_m[i]
            if not np.isfinite(p).all():
                outline.set_data([], [])
                tick.set_data([], [])
                label.set_visible(False)
                continue
            circle = self.ctx.project(frame, ground_circle(p, r))
            nose = self.ctx.project(frame, np.array([p, p + np.array([*(1.6 * r * headings[i]), 0.0])]))
            outline.set_data(circle[:, 0], circle[:, 1])
            tick.set_data(nose[:, 0], nose[:, 1])
            if np.isfinite(circle).all():
                label.set_position((float(circle[:, 0].mean()), float(circle[:, 1].min()) - 3.0))
            label.set_visible(bool(np.isfinite(circle).all()))


##########
## HUDs ##
##########


class HudLayer(Layer):
    """Simulation time and frame number in the top-left corner, plus the GBP session's Gauss-Newton steps."""

    zorder = 10.0

    def __init__(self, gbp: str | Path | None = None):
        self.gbp = Path(gbp) if gbp is not None else None

    def setup(self, ax, ctx):
        super().setup(ax, ctx)
        steps = gn_steps(self.gbp) if self.gbp is not None else None
        self.suffix = f"   GBP: {steps} GN steps" if steps is not None else ""
        self.text = ax.text(12, 12, "", color=ctx.style.text, fontsize=10, family="monospace", ha="left", va="top",
                            zorder=self.zorder,
                            bbox=dict(boxstyle="round,pad=0.3", facecolor=ctx.style.background, alpha=0.75,
                                      edgecolor="none"))

    def update(self, frame):
        self.text.set_text(f"t = {self.ctx.data.time_s[frame]:6.1f} s   frame {frame}{self.suffix}")


class ResultsHudLayer(Layer):
    """Below the time stamp: per method of the given sessions, the running mean anchored ATE over the rovers
    so far (the same metric as the tables), the alignment mode and the batch-solution note."""

    zorder = 10.0

    def __init__(self, result_dirs: list[str | Path], *, methods: list[str] | None = None, align: str = "umeyama"):
        self.result_dirs, self.methods, self.align = [Path(d) for d in result_dirs], methods, align

    def setup(self, ax, ctx):
        super().setup(ax, ctx)
        from gbp.results import anchored_errors

        self.rows = []      # (label, [(frames, squared errors)])
        for d in self.result_dirs:
            res = _load_results(d)
            for method in self.methods or [m for m in res.methods() if m != "phase_a"]:
                tracks = res.of(method)
                if tracks and not (method == "odometry" and any(lab.startswith("odometry") for lab, _ in self.rows)):
                    self.rows.append((f"{S.method_label(method)} [{d.name}]",
                                      [(t.frames, anchored_errors(t) ** 2) for t in tracks]))
        self.text = ax.text(12, 34, "", color=ctx.style.text, fontsize=8, family="monospace", ha="left", va="top",
                            zorder=self.zorder,
                            bbox=dict(boxstyle="round,pad=0.3", facecolor=ctx.style.background, alpha=0.75,
                                      edgecolor="none"))

    def update(self, frame):
        lines = [f"final estimates (batch, smoothed), aligned: {self.align}; anchored ATE so far:"]
        for label, tracks in self.rows:
            per_rover = [np.sqrt(sq[:_upto(fr, frame)].mean()) for fr, sq in tracks if _upto(fr, frame) > 0]
            value = f"{np.mean(per_rover):.3f} m" if per_rover else "–"
            lines.append(f"  {value:>9}  {label}")
        self.text.set_text("\n".join(lines))
