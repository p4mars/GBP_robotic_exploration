"""Drawing layers of the overseer view.

A layer creates its matplotlib artists once in :meth:`Layer.setup` and only changes their
data in :meth:`Layer.update`, so rendering thousands of frames stays cheap. Everything is
built in world coordinates and projected with the overseer pose of the frame being drawn.

:class:`GbpLayer` draws a GBP Phase A result (beliefs as :func:`.geometry.ground_ellipse`,
sightings used as factors as lines between rovers) with the same pattern.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .data import RunData, time_of_stamp
from .geometry import (
    convex_hull_2d,
    fov_wedge,
    grid_lines,
    ground_circle,
    ground_ellipse,
    height_grid,
    offset_segments,
    project,
    shorten_segments,
)

###########
## Style ##
###########


@dataclass(frozen=True)
class Style:
    background: str
    grid: str
    grid_alpha: float
    rock: str
    text: str
    loop_closure: str


STYLES = {
    "light": Style(background="#ffffff", grid="#7d8590", grid_alpha=0.6, rock="#3d434b", text="#1f2328",
                   loop_closure="#d62728"),
    "dark": Style(background="#0d1117", grid="#6e7781", grid_alpha=0.55, rock="#adb5bd", text="#e6edf3",
                  loop_closure="#ff6b6b"),
}


def rover_colors(n: int) -> list[tuple[float, float, float, float]]:
    """One colour per rover; tab10 without its red, which marks loop closures."""
    from matplotlib import colormaps

    tab10 = [c for i, c in enumerate(colormaps["tab10"].colors) if i != 3]
    palette = tab10 if n <= len(tab10) else list(colormaps["tab20"].colors)
    return [to_rgba(palette[i % len(palette)]) for i in range(n)]


@dataclass
class ViewContext:
    data: RunData
    style: Style
    colors: list[tuple[float, float, float, float]]

    def project(self, frame: int, points_w: np.ndarray) -> np.ndarray:
        return project(self.data.overseer.K, self.data.overseer_pose(frame), points_w)


def _with_alpha(color, alpha) -> tuple[float, float, float, float]:
    return (*color[:3], float(alpha))


def _nan_joined(polylines: list[np.ndarray], dim: int) -> np.ndarray:
    """Concatenate polylines with NaN rows in between (one artist, many disconnected lines)."""
    if not polylines:
        return np.zeros((0, dim))
    gap = np.full((1, dim), np.nan)
    return np.concatenate([part for line in polylines for part in (line, gap)], axis=0)


class Layer:
    zorder = 1.0

    def setup(self, ax, ctx: ViewContext) -> None:
        self.ax, self.ctx = ax, ctx

    def update(self, frame: int) -> None:
        pass

    def legend(self) -> list:
        return []


##################
## Backgrounds ##
##################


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


##############
## Overlays ##
##############


class FovLayer(Layer):
    """Horizontal field of view of every rover's front camera, out to ``range_m``."""

    zorder = 2.0

    def __init__(self, range_m: float = 4.0):
        self.range_m = range_m

    def setup(self, ax, ctx):
        super().setup(ax, ctx)
        self.patches = PolyCollection([], linewidths=0.6, zorder=self.zorder)
        ax.add_collection(self.patches)

    def update(self, frame):
        data, verts, faces, edges = self.ctx.data, [], [], []
        for i, color in enumerate(self.ctx.colors):
            pose = data.cam_pose[frame, i]
            if not np.isfinite(pose).all():
                continue
            uv = self.ctx.project(frame, fov_wedge(pose, data.cam_hfov_rad[i], self.range_m))
            if np.isfinite(uv).all():
                verts.append(uv)
                faces.append(_with_alpha(color, 0.12))
                edges.append(_with_alpha(color, 0.5))
        self.patches.set_verts(verts)
        self.patches.set_facecolor(faces)
        self.patches.set_edgecolor(edges)

    def legend(self):
        hfov = np.degrees(np.nanmax(self.ctx.data.cam_hfov_rad))
        return [Patch(facecolor=_with_alpha(to_rgba(self.ctx.style.text), 0.08),
                      edgecolor=_with_alpha(to_rgba(self.ctx.style.text), 0.4),
                      label=f"camera FOV ({hfov:.0f}°, {self.range_m:g} m)")]


class TrailLayer(Layer):
    """Ground-truth path of the last ``trail_s`` seconds, fading with age."""

    zorder = 3.0

    def __init__(self, trail_s: float = 20.0, max_segments: int = 200):
        self.trail_s, self.max_segments = trail_s, max_segments

    def setup(self, ax, ctx):
        super().setup(ax, ctx)
        self.n = max(int(round(self.trail_s * ctx.data.fps)), 1)
        self.step = max(1, self.n // self.max_segments)
        self.lines = LineCollection([], linewidths=1.4, capstyle="round", zorder=self.zorder)
        ax.add_collection(self.lines)

    def update(self, frame):
        idx = np.arange(max(frame - self.n, 0), frame + 1, self.step)
        if idx[-1] != frame:
            idx = np.append(idx, frame)
        if len(idx) < 2:
            self.lines.set_segments([])
            return
        uv = self.ctx.project(frame, self.ctx.data.rover_pos[idx])  # (k, R, 2)
        segs = np.stack((uv[:-1], uv[1:]), axis=2).transpose(1, 0, 2, 3)  # (R, k-1, 2, 2)
        alpha = 0.85 * (1.0 - (frame - idx[1:]) / self.n)
        colors = np.array([[_with_alpha(c, a) for a in alpha] for c in self.ctx.colors])  # (R, k-1, 4)
        segs, colors = segs.reshape(-1, 2, 2), colors.reshape(-1, 4)
        keep = np.isfinite(segs).all(axis=(1, 2))
        self.lines.set_segments(segs[keep])
        self.lines.set_color(colors[keep])

    def legend(self):
        return [Line2D([], [], color=self.ctx.style.text, linewidth=1.4, alpha=0.7,
                       label=f"ground truth, last {self.trail_s:g} s")]


class ObservationLayer(Layer):
    """Rover-to-rover sightings from ``observations.csv``, in the observer's colour.

    Solid: the target is in the camera's FOV and not hidden by terrain; dashed: in the FOV
    but occluded. ``i → j`` and ``j → i`` are drawn as two parallel lanes.
    """

    zorder = 5.0

    def __init__(self, lane_m: float = 0.07):
        self.lane_m = lane_m

    def setup(self, ax, ctx):
        super().setup(ax, ctx)
        self.visible = LineCollection([], linewidths=1.3, zorder=self.zorder)
        self.occluded = LineCollection([], linewidths=0.9, linestyles=(0, (3, 3)), zorder=self.zorder)
        ax.add_collection(self.visible)
        ax.add_collection(self.occluded)

    def update(self, frame):
        data, obs = self.ctx.data, self.ctx.data.observations
        rows = obs.at(frame)
        observer, target = obs.observer[rows], obs.target[rows]
        in_fov, visible = obs.in_fov[rows], obs.visible[rows]
        for artist, mask, alpha in ((self.visible, in_fov & visible, 0.9), (self.occluded, in_fov & ~visible, 0.45)):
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
        return [Line2D([], [], color=c, linewidth=1.3, label="sees rover (observer colour)"),
                Line2D([], [], color=c, linewidth=0.9, linestyle=(0, (3, 3)), alpha=0.6, label="in FOV, occluded")]


class OdometryLayer(Layer):
    """Non-optimized odometry per rover, anchored at the ground-truth camera pose of its first frame.

    Source: ``odom_r<j>`` of a GBP result if ``gbp`` is given, else ``RobotTrack.odometry`` of a cslam
    session (anchored the same way by :func:`cslam_bridge.evaluate.anchor_to_first`). Shows where dead
    reckoning alone would put each camera, next to the SLAM/GBP estimates.
    """

    zorder = 3.5

    def __init__(self, *, gbp: str | Path | None = None, session: str | Path | None = None):
        if gbp is None and session is None:
            raise ValueError("The `odometry` overlay needs a GBP result or a SLAM session")
        self.gbp = Path(gbp) if gbp is not None else None
        self.session = Path(session) if session is not None else None

    def setup(self, ax, ctx):
        super().setup(ax, ctx)
        data = ctx.data
        self.tracks = []  # (rover index, times (K,), positions (K, 3))
        if self.gbp is not None:
            npz = np.load(self.gbp / "estimate.npz")
            n = int(npz["cov_gbp"].shape[0])
            labels = [str(s) for s in npz["labels"]] if "labels" in npz else [None] * n
            for j, lab in enumerate(labels):
                rover = data.rovers.index(lab.split("__", 1)[0]) if lab else j
                frames, odom = np.asarray(npz[f"frames_r{j}"], dtype=int), npz[f"odom_r{j}"]
                if not len(frames) or not np.isfinite(data.cam_pose[frames[0], rover]).all():
                    continue
                anchored = data.cam_pose[frames[0], rover] @ np.linalg.inv(odom[0]) @ odom
                self.tracks.append((rover, data.time_s[frames], anchored[:, :3, 3]))
        else:
            from cslam_bridge import session as sessions
            from cslam_bridge.evaluate import evaluate

            result = evaluate(data.cameras, sessions.logs_dir(self.session), sessions.bags_dir(self.session))
            rover_of = {i: data.rovers.index(cam.label.split("__", 1)[0]) for i, cam in enumerate(data.cameras)}
            for track in result.tracks:
                if track.merged and len(track.odometry):
                    times = np.array([time_of_stamp(result.stamps[k]) for k in track.keys])
                    order = np.argsort(times, kind="stable")
                    self.tracks.append((rover_of[track.robot_id], times[order], track.odometry[order]))
        self.lines = [ax.plot([], [], color=ctx.colors[rover], linewidth=0.9, alpha=0.45, zorder=self.zorder)[0]
                      for rover, _, _ in self.tracks]

    def update(self, frame):
        t = self.ctx.data.time_s[frame]
        for (_, times, positions), line in zip(self.tracks, self.lines):
            uv = self.ctx.project(frame, positions[: int(np.searchsorted(times, t, side="right"))])
            line.set_data(uv[:, 0], uv[:, 1])

    def legend(self):
        if not self.tracks:
            return []
        return [Line2D([], [], color=self.ctx.style.text, linewidth=0.9, alpha=0.45,
                       label="odometry only (not optimized)")]


class SlamLayer(Layer):
    """Keyframe positions of a cslam session, each shown from its stamp on, plus inter-robot loop closures.

    Uses the final optimized graph, aligned to ground truth with one transform for all rovers
    (:func:`cslam_bridge.evaluate.evaluate`); it is revealed over time, not re-estimated per frame.
    Positions are camera positions, so they sit slightly ahead of the rover centre.
    """

    zorder = 4.0

    def __init__(self, session: str | Path):
        self.session = Path(session)

    def setup(self, ax, ctx):
        super().setup(ax, ctx)
        from cslam_bridge import session as sessions
        from cslam_bridge.evaluate import evaluate

        data = ctx.data
        result = evaluate(data.cameras, sessions.logs_dir(self.session), sessions.bags_dir(self.session))
        rover_of = {i: data.rovers.index(cam.label.split("__", 1)[0]) for i, cam in enumerate(data.cameras)}
        self.tracks = []  # (rover index, times (K,), positions (K, 3))
        position_of: dict[int, tuple[float, np.ndarray]] = {}
        for track in result.tracks:
            if not track.merged or not len(track.optimized):
                continue
            times = np.array([time_of_stamp(result.stamps[k]) for k in track.keys])
            order = np.argsort(times, kind="stable")
            self.tracks.append((rover_of[track.robot_id], times[order], track.optimized[order]))
            position_of.update({k: (t, p) for k, t, p in zip(track.keys, times, track.optimized)})
        closures = [(max(position_of[a][0], position_of[b][0]), position_of[a][1], position_of[b][1])
                    for a, b in result.loop_closures if a in position_of and b in position_of]
        closures.sort(key=lambda c: c[0])
        self.lc_times = np.array([c[0] for c in closures])
        # Loop closures only pass at a few cm baseline, so a segment between the keyframes is invisible:
        # mark each at the midpoint of its two keyframe estimates instead.
        self.lc_points = np.array([0.5 * (c[1] + c[2]) for c in closures]).reshape(-1, 3)

        self.lines, self.heads = [], []
        for rover, _, _ in self.tracks:
            color = ctx.colors[rover]
            (line,) = ax.plot([], [], color=color, linewidth=1.1, linestyle=(0, (4, 2)), alpha=0.95, zorder=self.zorder)
            (head,) = ax.plot([], [], marker="o", markersize=5, markerfacecolor="none", markeredgecolor=color,
                              markeredgewidth=1.3, linestyle="none", zorder=self.zorder + 0.1)
            self.lines.append(line)
            self.heads.append(head)
        (self.closures,) = ax.plot([], [], **self._lc_marker(), zorder=self.zorder + 0.2)

    def _lc_marker(self) -> dict:
        return dict(marker="o", markersize=9, markerfacecolor="none", markeredgecolor=self.ctx.style.loop_closure,
                    markeredgewidth=1.6, linestyle="none")

    def update(self, frame):
        t = self.ctx.data.time_s[frame]
        for (_, times, positions), line, head in zip(self.tracks, self.lines, self.heads):
            uv = self.ctx.project(frame, positions[: int(np.searchsorted(times, t, side="right"))])
            line.set_data(uv[:, 0], uv[:, 1])
            head.set_data(uv[-1:, 0], uv[-1:, 1])
        n = int(np.searchsorted(self.lc_times, t, side="right"))
        uv = self.ctx.project(frame, self.lc_points[:n])
        self.closures.set_data(uv[:, 0], uv[:, 1])

    def legend(self):
        c = self.ctx.style.text
        handles = [Line2D([], [], color=c, linewidth=1.1, linestyle=(0, (4, 2)), marker="o", markerfacecolor="none",
                          markevery=[-1], label=f"SLAM keyframes ({self.session.name})")]
        if len(self.lc_times):
            handles.append(Line2D([], [], **self._lc_marker(),
                                  label=f"inter-robot loop closure ({len(self.lc_times)})"))
        return handles


def _skew(x: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -x[2], x[1]], [x[2], 0.0, -x[0]], [-x[1], x[0], 0.0]])


class GbpLayer(Layer):
    """Result of GBP Phase A (``tools/gbp_phase_a.py single``): one frame per rover from sightings.

    Reads ``<result>/estimate.npz``. Per rover ``j`` (camera stream order, ``labels``):
    ``frames_r<j>`` frame numbers, ``odom_r<j>`` odometry poses, ``est_r<j>`` / ``init_r<j>`` =
    final / initial frame times odometry (shared frame = rover 0's odometry frame), plus
    ``world_from_shared`` (rover 0's true first camera pose: exact, not fitted), ``cov_gbp`` (n, 6, 6)
    beliefs over the right-perturbation tangent of each frame, ``gn_steps`` and
    ``factor_frames`` / ``factor_pairs``.

    Draws each rover's final estimated track up to the current time (dotted, filled square head), the
    2σ position ellipse at the head, and the factor graph: a thin edge between the current estimated
    positions of every rover pair that has a factor so far, flashing in the sender's (observer's) colour
    for ``flash_s`` whenever an observation of that pair becomes a factor. Factors appear only as often
    as ``gbp_phase_a.py --every-s`` sampled them. The number of Gauss-Newton steps is shown by
    :class:`HudLayer`.
    """

    zorder = 4.5

    def __init__(self, result_dir: str | Path, *, show_init: bool = False, ellipses: bool = True,
                 factors: bool = True, n_sigma: float = 2.0, flash_s: float = 0.4):
        self.result_dir = Path(result_dir)
        self.show_init, self.ellipses, self.show_factors = show_init, ellipses, factors
        self.n_sigma, self.flash_s = n_sigma, flash_s

    def setup(self, ax, ctx):
        super().setup(ax, ctx)
        npz = np.load(self.result_dir / "estimate.npz")
        data = ctx.data
        self.n = int(npz["cov_gbp"].shape[0])
        labels = [str(s) for s in npz["labels"]] if "labels" in npz else [None] * self.n
        self.rover = [data.rovers.index(lab.split("__", 1)[0]) if lab else j for j, lab in enumerate(labels)]
        self.world = npz["world_from_shared"]
        self.cov = npz["cov_gbp"]
        self.F = np.array([npz[f"est_r{j}"][0] @ np.linalg.inv(npz[f"odom_r{j}"][0]) for j in range(self.n)])
        self.frames = [npz[f"frames_r{j}"] for j in range(self.n)]
        self.odom = [npz[f"odom_r{j}"] for j in range(self.n)]
        self.poses = [self.world @ npz[f"est_r{j}"] for j in range(self.n)]
        self.init_pos = [(self.world @ npz[f"init_r{j}"])[:, :3, 3] for j in range(self.n)]
        order = np.argsort(npz["factor_frames"], kind="stable")
        self.factor_frames = np.asarray(npz["factor_frames"], dtype=int)[order]
        self.factor_pairs = np.asarray(npz["factor_pairs"], dtype=int).reshape(-1, 2)[order]
        self.flash_n = max(int(round(self.flash_s * data.fps)), 1)
        # Graph edges: one per unordered rover pair, from its first factor on.
        first: dict[tuple[int, int], int] = {}
        for f, (i, j) in zip(self.factor_frames, self.factor_pairs):
            first.setdefault((min(i, j), max(i, j)), int(f))
        edges = sorted(first.items(), key=lambda e: e[1])
        self.edge_frames = np.array([f for _, f in edges], dtype=int)
        self.edge_pairs = np.array([p for p, _ in edges], dtype=int).reshape(-1, 2)

        self.lines, self.heads, self.init_lines, self.ellipse_lines = [], [], [], []
        for j in range(self.n):
            color = ctx.colors[self.rover[j]]
            (line,) = ax.plot([], [], color=color, linewidth=1.3, linestyle=(0, (1, 1.5)), zorder=self.zorder)
            (head,) = ax.plot([], [], marker="s", markersize=4.5, color=color, linestyle="none",
                              zorder=self.zorder + 0.1)
            (init,) = ax.plot([], [], color=color, linewidth=0.9, alpha=0.35, zorder=self.zorder - 0.1)
            (ell,) = ax.plot([], [], color=color, linewidth=1.0, alpha=0.9, zorder=self.zorder)
            self.lines.append(line)
            self.heads.append(head)
            self.init_lines.append(init)
            self.ellipse_lines.append(ell)
        self.graph_lines = LineCollection([], colors=[_with_alpha(to_rgba(ctx.style.text), 0.2)], linewidths=0.8,
                                          linestyles=(0, (4, 3)),
                                          zorder=self.zorder + 0.15)
        self.flash_lines = LineCollection([], linewidths=2.2, capstyle="round", zorder=self.zorder + 0.2)
        ax.add_collection(self.graph_lines)
        ax.add_collection(self.flash_lines)
    def position_cov(self, j: int, k: int) -> np.ndarray:
        """3×3 world covariance of rover ``j``'s camera position at its ``k``-th frame, from its frame belief."""
        x = self.odom[j][k, :3, 3]
        R_F = self.F[j][:3, :3]
        J = R_F @ np.hstack((-_skew(x), np.eye(3)))  # d(F exp(δ) x)/dδ, δ = (rot, trans)
        R_w = self.world[:3, :3]
        return R_w @ J @ self.cov[j] @ J.T @ R_w.T

    def _upto(self, j: int, frame: int) -> int:
        return int(np.searchsorted(self.frames[j], frame, side="right"))

    def update(self, frame):
        for j in range(self.n):
            k = self._upto(j, frame)
            pos = self.poses[j][:k, :3, 3]
            uv = self.ctx.project(frame, pos)
            self.lines[j].set_data(uv[:, 0], uv[:, 1])
            self.heads[j].set_data(uv[-1:, 0], uv[-1:, 1])
            if self.show_init:
                uv0 = self.ctx.project(frame, self.init_pos[j][:k])
                self.init_lines[j].set_data(uv0[:, 0], uv0[:, 1])
            if self.ellipses and j and k:  # rover 0 is the gauge: no ellipse
                cov = self.position_cov(j, k - 1)
                ring = self.ctx.project(frame, ground_ellipse(pos[-1], cov[:2, :2], self.n_sigma))
                self.ellipse_lines[j].set_data(ring[:, 0], ring[:, 1])
            else:
                self.ellipse_lines[j].set_data([], [])
        if not self.show_factors:
            return
        # Each variable is a whole rover frame, so a factor joins the rovers' *current* estimated positions.
        heads_uv = {}
        for j in range(self.n):
            k = self._upto(j, frame)
            if k:
                heads_uv[j] = self.ctx.project(frame, self.poses[j][k - 1, :3, 3])

        def segments(pairs):
            segs, keep = [], []
            for i, j in pairs:
                ok = i in heads_uv and j in heads_uv
                segs.append(np.array([heads_uv[i], heads_uv[j]]) if ok else np.full((2, 2), np.nan))
                keep.append(ok)
            segs = np.array(segs).reshape(-1, 2, 2)
            return segs, np.asarray(keep, dtype=bool) & np.isfinite(segs).all(axis=(1, 2))

        n_edges = int(np.searchsorted(self.edge_frames, frame, side="right"))
        segs, keep = segments(self.edge_pairs[:n_edges])
        self.graph_lines.set_segments(segs[keep])

        lo, hi = np.searchsorted(self.factor_frames, (frame - self.flash_n, frame), side="right")
        segs, keep = segments(self.factor_pairs[lo:hi])
        senders = self.factor_pairs[lo:hi, 0]  # the observer: its sighting created the factor
        alpha = 1.0 - (frame - self.factor_frames[lo:hi]) / self.flash_n
        colors = [_with_alpha(self.ctx.colors[self.rover[s]], a) for s, a in zip(senders, alpha)]
        self.flash_lines.set_segments(segs[keep])
        self.flash_lines.set_color([c for c, k in zip(colors, keep) if k])

    def legend(self):
        c = self.ctx.style.text
        handles = [Line2D([], [], color=c, linewidth=1.3, linestyle=(0, (1, 1.5)), marker="s", markersize=4.5,
                          markevery=[-1], label=f"GBP Phase A ({self.result_dir.name})")]
        if self.ellipses:
            handles.append(Line2D([], [], color=c, linewidth=1.0, label=f"GBP {self.n_sigma:g}σ position"))
        if self.show_factors and len(self.factor_frames):
            handles.append(Line2D([], [], color=c, linewidth=0.8, alpha=0.3, linestyle=(0, (4, 3)), label="GBP factor graph"))
            handles.append(Line2D([], [], color=c, linewidth=2.2, label="factor update (sender colour)"))
        if self.show_init:
            handles.append(Line2D([], [], color=c, linewidth=0.9, alpha=0.35, label="GBP initialization"))
        return handles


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


def gn_steps(result_dir: str | Path) -> int:
    """Gauss-Newton steps of a GBP result (``estimate.npz``; older results stored the per-step ``history``)."""
    npz = np.load(Path(result_dir) / "estimate.npz")
    return int(npz["gn_steps"]) if "gn_steps" in npz else len(npz["history"])


class HudLayer(Layer):
    """Simulation time and frame number in the top-left corner, plus the GBP Gauss-Newton steps if ``gbp`` is given."""

    zorder = 10.0

    def __init__(self, gbp: str | Path | None = None):
        self.gbp = gbp

    def setup(self, ax, ctx):
        super().setup(ax, ctx)
        self.suffix = f"   GN step {gn_steps(self.gbp)}" if self.gbp is not None else ""
        self.text = ax.text(12, 12, "", color=ctx.style.text, fontsize=10, family="monospace", ha="left", va="top",
                            zorder=self.zorder,
                            bbox=dict(boxstyle="round,pad=0.3", facecolor=ctx.style.background, alpha=0.75,
                                      edgecolor="none"))

    def update(self, frame):
        self.text.set_text(f"t = {self.ctx.data.time_s[frame]:6.1f} s   frame {frame}{self.suffix}")


##########################################################
## Common CSV results (gbp.results): any method, fairly ##
##########################################################
#
# These layers read only the session CSVs (trajectories / covariances / events / alignment.csv), so the
# same code draws odometry, Phase A, GBP C1, the reference and Swarm-SLAM (docs/gbp_visualization_strategy.md,
# section 3b). Every estimate is placed in the world with the same rule for all methods (``align``):
# ``umeyama`` (as the joint-ATE metric) or ``anchor`` (exact, no fit); rovers a method never placed in its
# shared map are drawn thin at their own first-point anchor (their estimate is odometry). Rover identity is
# the rover colour, the method is told apart by linestyle and head marker (gbp.results.METHOD_STYLE).
# All results are batch solutions: they are revealed over time, not what a rover knew at that time.

ALIGN_MODES = ("umeyama", "anchor")


def _rover_index(data: RunData) -> dict[int, int]:
    """cslam robot id -> rover index of the overseer data (colours, ground truth)."""
    return {cam.robot_id: data.rovers.index(cam.label.split("__", 1)[0]) for cam in data.cameras}


def _load_results(result_dir: str | Path):
    from gbp import results as R

    result_dir = Path(result_dir)
    if not R.has_results(result_dir):
        raise FileNotFoundError(f"{result_dir} has no {R.TRAJECTORIES}; create it with "
                                "`python3 -c \"from gbp.export import export_session; export_session('<dir>')\"` "
                                "or tools/compare_sessions.py <run>")
    return R.read(result_dir)


class MethodLayer(Layer):
    """Estimated camera tracks of one or more methods of a session, revealed over time."""

    zorder = 4.2

    def __init__(self, result_dir: str | Path, *, methods: list[str] | None = None, align: str = "umeyama",
                 with_odometry: bool = False):
        if align not in ALIGN_MODES:
            raise ValueError(f"align must be one of {ALIGN_MODES}, got {align!r}")
        self.result_dir, self.align = Path(result_dir), align
        self.methods, self.with_odometry = methods, with_odometry

    def setup(self, ax, ctx):
        super().setup(ax, ctx)
        from gbp.results import METHOD_STYLE

        res = _load_results(self.result_dir)
        rover_of = _rover_index(ctx.data)
        wanted = self.methods or [m for m in res.methods() if m != "odometry" or self.with_odometry]
        self.shown = [m for m in wanted if res.of(m)]
        self.tracks = []    # (method, rover index, frames, world positions, in map)
        for method in self.shown:
            for t in res.of(method):
                self.tracks.append((method, rover_of[t.rover], t.frames, res.world_poses(t, self.align)[:, :3, 3],
                                    t.in_shared_map))
        self.lines, self.heads = [], []
        for method, rover, _, _, in_map in self.tracks:
            style, color = METHOD_STYLE.get(method, {}), ctx.colors[rover]
            (line,) = ax.plot([], [], color=color, linestyle=style.get("linestyle", "-"),
                              linewidth=1.3 if in_map else 0.8, alpha=0.95 if in_map else 0.5, zorder=self.zorder)
            (head,) = ax.plot([], [], marker=style.get("marker", "o") if in_map else "x", markersize=5,
                              markerfacecolor="none", markeredgecolor=color, markeredgewidth=1.3, linestyle="none",
                              zorder=self.zorder + 0.1)
            self.lines.append(line)
            self.heads.append(head)
        self.any_outside = any(not in_map for *_, in_map in self.tracks)

    def update(self, frame):
        for (_, _, frames, positions, _), line, head in zip(self.tracks, self.lines, self.heads):
            uv = self.ctx.project(frame, positions[: int(np.searchsorted(frames, frame, side="right"))])
            line.set_data(uv[:, 0], uv[:, 1])
            head.set_data(uv[-1:, 0], uv[-1:, 1])

    def legend(self):
        from gbp.results import METHOD_LABELS, METHOD_STYLE

        c = self.ctx.style.text
        handles = [Line2D([], [], color=c, linewidth=1.3, linestyle=METHOD_STYLE.get(m, {}).get("linestyle", "-"),
                          marker=METHOD_STYLE.get(m, {}).get("marker", "o"), markerfacecolor="none", markevery=[-1],
                          label=f"{METHOD_LABELS.get(m, m)} ({self.result_dir.name})") for m in self.shown]
        if self.any_outside:
            handles.append(Line2D([], [], color=c, linewidth=0.8, alpha=0.5, marker="x", markevery=[-1],
                                  label="not in the method's shared map (odometry)"))
        return handles


class BeliefLayer(Layer):
    """Per-pose beliefs of a GBP method: the 2σ ground ellipse of each rover's latest keyframe (pose covariance,
    position block rotated into the world), red when the true position lies outside it (consistency at a
    glance: about 86 % of 2σ ellipses should contain the truth), and the sighting factors as edges between the
    two estimated poses of their keyframe, flashing in the observer's colour."""

    zorder = 4.6

    def __init__(self, result_dir: str | Path, *, method: str = "gbp_c1", align: str = "umeyama",
                 n_sigma: float = 2.0, consistency: bool = True, edges: bool = True, flash_s: float = 0.4):
        self.result_dir, self.method, self.align = Path(result_dir), method, align
        self.n_sigma, self.consistency, self.edges, self.flash_s = n_sigma, consistency, edges, flash_s

    def setup(self, ax, ctx):
        super().setup(ax, ctx)
        from gbp.results import ALL_ROVERS

        res = _load_results(self.result_dir)
        data = ctx.data
        rover_of = _rover_index(data)
        A = res.alignments.get((self.method, ALL_ROVERS, self.align))
        self.beliefs = []   # (rover index, keyframe frames (K,), world positions (K,3), world position covs (K,3,3))
        self.position_at: dict[tuple[int, int], np.ndarray] = {}
        for (method, rover), (frames, cov, est) in res.covariances.items():
            if method != self.method or A is None:   # sessions without beliefs of this method draw nothing
                continue
            world = A @ est
            R_ = world[:, :3, :3]
            pos_cov = R_ @ cov[:, 3:, 3:] @ R_.transpose(0, 2, 1)     # right perturbation: translation in the pose frame
            self.beliefs.append((rover_of[rover], np.asarray(frames), world[:, :3, 3], pos_cov))
            self.position_at.update({(rover, int(f)): p for f, p in zip(frames, world[:, :3, 3])})
        sightings = [e for e in res.events if e["type"] == "sighting"]
        sightings.sort(key=lambda e: e["frame"])
        self.ev_frames = np.array([e["frame"] for e in sightings], dtype=int)
        self.ev_pairs = [(e["rover_a"], e["rover_b"]) for e in sightings]
        self.flash_n = max(int(round(self.flash_s * data.fps)), 1)
        self.robot_color = {rid: ctx.colors[idx] for rid, idx in rover_of.items()}
        self.ellipses = [ax.plot([], [], color=ctx.colors[r], linewidth=1.0, zorder=self.zorder)[0]
                         for r, *_ in self.beliefs]
        self.flash_lines = LineCollection([], linewidths=1.2, capstyle="round", zorder=self.zorder + 0.1)
        ax.add_collection(self.flash_lines)

    def update(self, frame):
        data = self.ctx.data
        for (rover, frames, positions, covs), ell in zip(self.beliefs, self.ellipses):
            k = int(np.searchsorted(frames, frame, side="right")) - 1
            if k < 0:
                ell.set_data([], [])
                continue
            pos, cov2 = positions[k], covs[k][:2, :2]
            ring = self.ctx.project(frame, ground_ellipse(pos, cov2, self.n_sigma))
            ell.set_data(ring[:, 0], ring[:, 1])
            color = self.ctx.colors[rover]
            if self.consistency:
                gt = data.cam_pose[int(frames[k]), rover][:2, 3]
                d = gt - pos[:2]
                if np.isfinite(d).all() and d @ np.linalg.solve(cov2, d) > self.n_sigma ** 2:
                    color = self.ctx.style.loop_closure
            ell.set_color(color)
        if not self.edges:
            return
        lo, hi = np.searchsorted(self.ev_frames, (frame - self.flash_n, frame), side="right")
        segs, colors = [], []
        for f, (a, b) in zip(self.ev_frames[lo:hi], self.ev_pairs[lo:hi]):
            pa, pb = self.position_at.get((a, int(f))), self.position_at.get((b, int(f)))
            if pa is None or pb is None:
                continue
            uv = self.ctx.project(frame, np.array([pa, pb]))
            if np.isfinite(uv).all():
                segs.append(uv)
                colors.append(_with_alpha(self.robot_color[a], 1.0 - (frame - f) / self.flash_n))
        self.flash_lines.set_segments(segs)
        self.flash_lines.set_color(colors)

    def legend(self):
        if not self.beliefs:
            return []
        c = self.ctx.style.text
        handles = [Line2D([], [], color=c, linewidth=1.0, label=f"{self.n_sigma:g}σ position belief (latest keyframe)")]
        if self.consistency:
            handles.append(Line2D([], [], color=self.ctx.style.loop_closure, linewidth=1.0,
                                  label="truth outside the ellipse"))
        if self.edges and len(self.ev_frames):
            handles.append(Line2D([], [], color=c, linewidth=1.8, label="sighting factor (observer colour)"))
        return handles


class ErrorLayer(Layer):
    """Error vectors: a thin segment from each method's current estimate to the true camera position at the
    same evaluation point, so the methods' errors can be compared frame by frame."""

    zorder = 4.4

    def __init__(self, result_dir: str | Path, *, methods: list[str] | None = None, align: str = "umeyama"):
        self.result_dir, self.methods, self.align = Path(result_dir), methods, align

    def setup(self, ax, ctx):
        super().setup(ax, ctx)
        from gbp.results import METHOD_STYLE

        res = _load_results(self.result_dir)
        rover_of = _rover_index(ctx.data)
        wanted = self.methods or [m for m in res.methods() if m != "odometry"]
        self.items = []     # (frames, est positions, gt positions)
        colors, styles = [], []
        for method in wanted:
            for t in res.of(method):
                self.items.append((t.frames, res.world_poses(t, self.align)[:, :3, 3], t.gt[:, :3, 3]))
                colors.append(ctx.colors[rover_of[t.rover]])
                styles.append(METHOD_STYLE.get(method, {}).get("linestyle", "-"))
        self.lines = LineCollection([], colors=colors, linestyles=styles, linewidths=1.0, zorder=self.zorder)
        ax.add_collection(self.lines)

    def update(self, frame):
        segs = []
        for frames, est, gt in self.items:
            k = int(np.searchsorted(frames, frame, side="right")) - 1
            segs.append(self.ctx.project(frame, np.array([est[k], gt[k]])) if k >= 0 else np.full((2, 2), np.nan))
        self.lines.set_segments(segs)

    def legend(self):
        return [Line2D([], [], color=self.ctx.style.text, linewidth=1.0, label="error: estimate → truth")]


class ResultsHudLayer(Layer):
    """Below the time stamp: per method of the given sessions, the running mean anchored ATE over the rovers
    so far (the same metric as the tables), the alignment mode and the batch-solution note (V-F3)."""

    zorder = 10.0

    def __init__(self, result_dirs: list[str | Path], *, methods: list[str] | None = None, align: str = "umeyama"):
        self.result_dirs, self.methods, self.align = [Path(d) for d in result_dirs], methods, align

    def setup(self, ax, ctx):
        super().setup(ax, ctx)
        from gbp.results import METHOD_LABELS, anchored_errors

        self.rows = []      # (label, [(frames, squared errors)])
        for d in self.result_dirs:
            res = _load_results(d)
            for method in self.methods or res.methods():
                tracks = res.of(method)
                if tracks and not (method == "odometry" and any("odometry" in lab for lab, _ in self.rows)):
                    self.rows.append((f"{METHOD_LABELS.get(method, method)} [{d.name}]",
                                      [(t.frames, anchored_errors(t) ** 2) for t in tracks]))
        self.text = ax.text(12, 34, "", color=ctx.style.text, fontsize=8, family="monospace", ha="left", va="top",
                            zorder=self.zorder,
                            bbox=dict(boxstyle="round,pad=0.3", facecolor=ctx.style.background, alpha=0.75,
                                      edgecolor="none"))

    def update(self, frame):
        lines = [f"final estimates (batch, smoothed), aligned: {self.align}; anchored ATE so far:"]
        for label, tracks in self.rows:
            per_rover = [np.sqrt(sq[: int(np.searchsorted(fr, frame, side="right"))].mean())
                         for fr, sq in tracks if np.searchsorted(fr, frame, side="right") > 0]
            value = f"{np.mean(per_rover):.3f} m" if per_rover else "–"
            lines.append(f"  {value:>9}  {label}")
        self.text.set_text("\n".join(lines))
