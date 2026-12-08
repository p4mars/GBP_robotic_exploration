"""Figure at the overseer resolution, layer assembly, and video/still output."""

from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np

from .. import style as S
from .data import RunData
from .layers import (
    GBP_METHODS,
    STYLES,
    BeliefLayer,
    ErrorLayer,
    FovLayer,
    GbpLayer,
    GroundTruthLayer,
    HudLayer,
    Layer,
    MethodLayer,
    ObservationLayer,
    OdometryLayer,
    PhotoLayer,
    ResultsHudLayer,
    RoverLayer,
    SlamLayer,
    Style,
    ViewContext,
    WireframeLayer,
)

BACKGROUNDS = ("wireframe", "photo", "both")
OVERLAYS = ("fov", "ground_truth", "odometry", "slam", "gbp", "beliefs", "estimates", "errors", "observations",
            "rovers")
"""Overlay names in drawing order."""

_SESSION_DATE = re.compile(r"^\d{2}-\d{2}-\d{2}_\d{2}-\d{2}_")


def latest_gbp_session(run_dir: str | Path) -> Path | None:
    """Newest folder in ``<run>/gbp/`` whose CSV results hold a GBP estimate (:data:`GBP_METHODS`), or None.

    Folders are dated ``yy-mm-dd_HH-MM_...``, so the name order is the time order. Sessions still being
    written (no ``trajectories.csv`` yet) and reference-only sessions without a GBP method are skipped
    unless nothing else exists; then the newest one with any results is returned.
    """
    from gbp import results as R

    root = Path(run_dir) / "gbp"
    if not root.is_dir():
        return None
    candidates = sorted((p for p in root.iterdir() if p.is_dir() and not p.is_symlink() and R.has_results(p)),
                        key=lambda p: p.name, reverse=True)
    for session in candidates:
        with open(session / R.TRAJECTORIES) as f:
            methods = {line.split(",", 1)[0] for line in f}
        if GBP_METHODS[0] in methods:
            return session
    return next((s for s in candidates if (s / R.TRAJECTORIES).stat().st_size), None)


def output_stem(*sessions: Path | None) -> str:
    """``overseer[_<session>...]`` with each session name stripped of its ``yy-mm-dd_HH-MM_`` prefix (the run
    folder already dates the output)."""
    names = [_SESSION_DATE.sub("", s.name) for s in sessions if s is not None]
    return "_".join(["overseer", *names])


def make_layers(
    background: str = "wireframe",
    overlays: tuple[str, ...] | list[str] = ("fov", "ground_truth", "observations", "rovers"),
    *,
    session: str | Path | None = None,
    gbp: str | Path | None = None,
    results: list[str | Path] | None = None,
    methods: list[str] | None = None,
    align: str = "umeyama",
    with_odometry: bool = False,
    grid_m: float = 0.5,
    trail_s: float | None = None,
    fov_range_m: float = 4.0,
    photo_alpha: float = 0.75,
    factor_graph: str = "all",
) -> list[Layer]:
    """Layers in drawing order: background, then overlays, then the HUDs.

    ``session`` is a cslam session (``slam``, and ``odometry`` without a GBP session), ``gbp`` a GBP session
    with CSV results (``gbp``, ``beliefs``, ``odometry``), ``results`` any sessions with CSV results for
    ``estimates`` / ``errors``.
    """
    if background not in BACKGROUNDS:
        raise ValueError(f"background must be one of {BACKGROUNDS}, got {background!r}")
    unknown = set(overlays) - set(OVERLAYS)
    if unknown:
        raise ValueError(f"Unknown overlays {sorted(unknown)}; choose from {OVERLAYS}")
    results = [Path(r) for r in (results or [])]
    needs = {"slam": (session, "a SLAM session (--session)"), "gbp": (gbp, "a GBP session (--gbp)"),
             "beliefs": (gbp, "a GBP session (--gbp)"), "odometry": (gbp or session, "a GBP or SLAM session"),
             "estimates": (results or None, "--results"), "errors": (results or None, "--results")}
    for name, (source, what) in needs.items():
        if name in overlays and source is None:
            raise ValueError(f"The `{name}` overlay needs {what}")

    layers: list[Layer] = []
    if background in ("photo", "both"):
        layers.append(PhotoLayer(alpha=1.0 if background == "photo" else photo_alpha))
    if background in ("wireframe", "both"):
        layers.append(WireframeLayer(grid_m=grid_m))
    factories = {
        "fov": lambda: [FovLayer(range_m=fov_range_m)],
        "ground_truth": lambda: [GroundTruthLayer(trail_s=trail_s)],
        "odometry": lambda: [OdometryLayer(gbp=gbp, session=session)],
        "slam": lambda: [SlamLayer(session)],
        "gbp": lambda: [GbpLayer(gbp, align=align, graph=factor_graph)],
        "beliefs": lambda: [BeliefLayer(gbp, align=align)],
        "estimates": lambda: [MethodLayer(r, methods=methods, align=align, with_odometry=with_odometry)
                              for r in results],
        "errors": lambda: [ErrorLayer(r, methods=methods, align=align) for r in results],
        "observations": lambda: [ObservationLayer()],
        "rovers": lambda: [RoverLayer()],
    }
    for name in OVERLAYS:
        if name in overlays:
            layers += factories[name]()
    layers.append(HudLayer(gbp if "gbp" in overlays else None))
    if results and any(n in overlays for n in ("estimates", "errors")):
        layers.append(ResultsHudLayer(results, methods=methods, align=align))
    return layers


class OverseerFigure:
    """One matplotlib figure, pixel-aligned with the overseer image, redrawn per frame."""

    def __init__(self, data: RunData, layers: list[Layer], style: str | Style = "light", *, legend: bool = True,
                 dpi: int = 100, scale: float = 1.0):
        """``scale`` multiplies the output resolution (overseer image size) at an unchanged layout."""
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        self.data, self.layers = data, layers
        self.style = STYLES[style] if isinstance(style, str) else style
        width, height = data.overseer.resolution
        self.size = (round(width * scale), round(height * scale))
        self.fig = Figure(figsize=(width / dpi, height / dpi), dpi=dpi * scale, facecolor=self.style.background)
        self.canvas = FigureCanvasAgg(self.fig)
        ax = self.fig.add_axes((0.0, 0.0, 1.0, 1.0))
        ax.set_xlim(0, width)
        ax.set_ylim(height, 0)
        ax.set_axis_off()
        ctx = ViewContext(data, self.style, S.rover_colors(len(data.rovers)))
        for layer in layers:
            layer.setup(ax, ctx)
        handles = list({h.get_label(): h for layer in layers for h in layer.legend()}.values())  # one per label
        if legend:
            from matplotlib.lines import Line2D

            box = dict(fontsize=8, framealpha=0.8, facecolor=self.style.background, edgecolor=self.style.grid,
                       labelcolor=self.style.text)
            if handles:
                leg = ax.legend(handles=handles, loc="lower left", **box)
                leg.set_zorder(20)
                ax.add_artist(leg)  # a second ax.legend() would replace it otherwise
            rovers = [Line2D([], [], linestyle="none", marker="o", markersize=7, markerfacecolor="none",
                             markeredgecolor=c, markeredgewidth=1.6, label=f"rover_{i}")
                      for i, c in enumerate(ctx.colors)]
            leg = ax.legend(handles=rovers, loc="lower right", ncol=1 if len(rovers) <= 9 else 2,
                            handlelength=1.5, **box)
            leg.set_zorder(20)
        self.ax = ax

    def update(self, frame: int) -> None:
        for layer in self.layers:
            layer.update(frame)

    def draw(self, frame: int) -> np.ndarray:
        """``(H, W, 3)`` uint8 RGB image of ``frame``."""
        self.update(frame)
        self.canvas.draw()
        return np.asarray(self.canvas.buffer_rgba())[..., :3]

    def save(self, frame: int, stem: str | Path) -> Path:
        """Still of ``frame`` as ``<stem>.png``."""
        self.update(frame)
        path = Path(stem).with_name(f"{Path(stem).name}.png")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(path, facecolor=self.fig.get_facecolor())
        return path


class VideoOut:
    """H.264 MP4 writer: ``imageio`` + libx264 (SRB container) or OpenCV ``avc1`` (Swarm-SLAM container).

    Never falls back to MPEG-4 Part 2 (``mp4v``): browsers and VS Code cannot play it, and OpenCV writes
    it at a low bitrate that smears thin lines. Without an H.264 encoder it stops with an error.
    """

    def __init__(self, path: str | Path, fps: float, size: tuple[int, int]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._imageio = self._cv2 = None
        tried = []
        try:
            import imageio.v2 as imageio
            import imageio_ffmpeg  # noqa: F401  (bundles ffmpeg with libx264)

            # quality 8 → crf ≈ 10 (near lossless), like the recorder; yuv420p + faststart for wide playback
            self._imageio = imageio.get_writer(self.path, fps=float(fps), codec="libx264", quality=8,
                                               macro_block_size=1, pixelformat="yuv420p",
                                               output_params=["-movflags", "+faststart"])
            self.codec = "libx264 (imageio)"
            return
        except ImportError:
            tried.append("imageio-ffmpeg not installed")
        try:
            import cv2

            writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"avc1"), float(fps), size)
            if writer.isOpened():
                self._cv2, self.codec = writer, "avc1 (OpenCV)"
                return
            writer.release()
            tried.append("OpenCV has no H.264 encoder")
        except ImportError:
            tried.append("OpenCV not installed")
        raise RuntimeError(f"No H.264 encoder ({'; '.join(tried)}). Run in the Swarm-SLAM container "
                           "(multi_rover_slam/cslam_bridge/docker/run.bash) or the SRB container, "
                           "or render --stills only")

    def write(self, rgb: np.ndarray) -> None:
        if self._imageio is not None:
            self._imageio.append_data(np.ascontiguousarray(rgb))
        else:
            self._cv2.write(np.ascontiguousarray(rgb[..., ::-1]))  # OpenCV wants BGR

    def close(self) -> None:
        if self._imageio is not None:
            self._imageio.close()
        else:
            self._cv2.release()

    def __enter__(self) -> VideoOut:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def render_video(figure: OverseerFigure, frames, path: str | Path, fps: float, *, progress_every: int = 100) -> Path:
    frames = list(frames)
    start = time.monotonic()
    with VideoOut(path, fps, figure.size) as out:
        for i, frame in enumerate(frames, 1):
            out.write(figure.draw(frame))
            if progress_every and (i % progress_every == 0 or i == len(frames)):
                rate = i / max(time.monotonic() - start, 1e-9)
                print(f"  {i}/{len(frames)} frames, {rate:.1f} frames/s, ~{(len(frames) - i) / rate:.0f} s left",
                      flush=True)
        codec = out.codec
    print(f"wrote {path} ({len(frames)} frames at {fps:g} fps, {codec}, {time.monotonic() - start:.0f} s)")
    return Path(path)
