#!/usr/bin/env python3
"""Render the overseer top view: terrain wireframe with rovers, ground truth, odometry, SLAM and GBP estimates.

Needs <run>/terrain.npz (recorded since the terrain export; for older runs see the error message). By default
the newest GBP session of the run (<run>/gbp/, the newest one with a GBP estimate in its CSV results) is drawn.
Video needs an H.264 encoder (Swarm-SLAM or SRB container); stills (--stills without --frames) work anywhere.

Usage (from the repo root):
    python3 multi_rover_slam/tools/overseer_view.py <run>                                  # newest GBP, all frames
    python3 multi_rover_slam/tools/overseer_view.py <run> --session <run>/slam/<s>         # + SLAM keyframes, loop closures
    python3 multi_rover_slam/tools/overseer_view.py <run> --gbp <run>/gbp/<s> --stills 300 600
    python3 multi_rover_slam/tools/overseer_view.py <run> --no-gbp --frames 100:300:2 --style dark
    python3 multi_rover_slam/tools/overseer_view.py <run> --stills 0 200 --background both # alignment check
    python3 multi_rover_slam/tools/overseer_view.py <run> --results <run>/gbp/<s> --results <run>/slam/<s> \
        --layers fov,estimates,errors,rovers --stills 500                              # any methods of CSV results

Outputs: <run>/viz/overseer[_<session>][_<gbp>].mp4 and ..._frame_<n>.png, session names without their date.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # multi_rover_slam/

from cslam_bridge import session as sessions  # noqa: E402
from visualization.overseer import (  # noqa: E402
    BACKGROUNDS,
    OVERLAYS,
    OverseerFigure,
    RunData,
    latest_gbp_session,
    make_layers,
    output_stem,
    render_video,
)
from visualization.overseer.layers import STYLES  # noqa: E402


def parse_frames(text: str, available) -> list[int]:
    """``a:b[:step]`` over recorded frame numbers (end inclusive; either end may be empty)."""
    parts = text.split(":")
    if not 1 <= len(parts) <= 3:
        raise argparse.ArgumentTypeError(f"--frames expects a:b[:step], got {text!r}")
    if len(parts) == 1:
        parts += [parts[0]]
    lo = int(parts[0]) if parts[0] else min(available)
    hi = int(parts[1]) if parts[1] else max(available)
    step = int(parts[2]) if len(parts) == 3 and parts[2] else 1
    have = set(int(f) for f in available)
    return [f for f in range(lo, hi + 1, step) if f in have]


def default_overlays(session, gbp, results) -> list[str]:
    """Every overlay whose source is given; ``estimates`` only with --results, ``errors`` only on request."""
    available = {"slam": session is not None, "gbp": gbp is not None, "beliefs": gbp is not None,
                 "odometry": gbp is not None or session is not None, "estimates": bool(results), "errors": False}
    return [o for o in OVERLAYS if available.get(o, True)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("run", type=Path, help="multi_rover_setup run folder")
    parser.add_argument("--session", type=Path, help="cslam session folder (or a run folder: its newest session)")
    parser.add_argument("--gbp", type=Path, help="GBP session with CSV results (default: the newest one of the run)")
    parser.add_argument("--no-gbp", action="store_true", help="draw no GBP estimate")
    parser.add_argument("--results", type=Path, action="append", default=[],
                        help="session folder with CSV results for the `estimates`/`errors` overlays; repeatable")
    parser.add_argument("--methods", help="comma-separated methods to draw from --results "
                                          "(gbp_c1, reference_c1, cslam, odometry; default: all but odometry)")
    parser.add_argument("--align", choices=("umeyama", "anchor"), default="umeyama",
                        help="world placement of every estimate: fitted as the joint ATE (default) or exact anchor")
    parser.add_argument("--with-odometry", action="store_true", help="also draw the odometry method of --results")
    parser.add_argument("--frames", help="a:b[:step] frame range for the video (default: all)")
    parser.add_argument("--stills", type=int, nargs="+", default=[], help="frames to save as PNG")
    parser.add_argument("--layers", default=None,
                        help=f"comma-separated overlays from {','.join(OVERLAYS)} (default: every overlay whose "
                             "source is given; errors only on request)")
    parser.add_argument("--background", choices=BACKGROUNDS, default="wireframe",
                        help="both = wireframe over the faded rendered image (alignment check)")
    parser.add_argument("--grid-m", type=float, default=0.5, help="wireframe cell size [m]")
    parser.add_argument("--trail-s", type=float, default=None, help="ground truth of the last N seconds only")
    parser.add_argument("--fov-range-m", type=float, default=4.0, help="distance at which the camera FOV fades out [m]")
    parser.add_argument("--photo-alpha", type=float, default=0.75,
                        help="opacity of the rendered image under the grid with --background both")
    parser.add_argument("--factor-graph", choices=("all", "flash", "none"), default="all",
                        help="GBP factors: accumulated graph plus flashes of new factors, flashes only, or neither")
    parser.add_argument("--scale", type=float, default=1.0,
                        help="output resolution relative to the overseer image (2 = 2560x1440 for 1280x720)")
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed relative to simulation time")
    parser.add_argument("--style", choices=sorted(STYLES), default="light")
    parser.add_argument("--no-legend", action="store_true")
    parser.add_argument("--out", type=Path, help="video path (default: <run>/viz/<output name>.mp4)")
    args = parser.parse_args()

    session = sessions.resolve_session(args.session) if args.session else None
    gbp = None if args.no_gbp else (args.gbp.resolve() if args.gbp else latest_gbp_session(args.run))
    results = [r.resolve() for r in args.results]
    if args.layers is None:
        overlays = default_overlays(session, gbp, results)
    else:
        overlays = [o.strip() for o in args.layers.split(",") if o.strip()]
    if gbp is not None and "gbp" in overlays:
        print(f"GBP session: {gbp.name}")

    print(f"loading {args.run} ...", flush=True)
    data = RunData.load(args.run)
    layers = make_layers(args.background, overlays, session=session, gbp=gbp, results=results,
                         methods=args.methods.split(",") if args.methods else None, align=args.align,
                         with_odometry=args.with_odometry, grid_m=args.grid_m, trail_s=args.trail_s,
                         fov_range_m=args.fov_range_m, photo_alpha=args.photo_alpha,
                         factor_graph=args.factor_graph)
    figure = OverseerFigure(data, layers, args.style, legend=not args.no_legend, scale=args.scale)

    shown_gbp = gbp if any(o in overlays for o in ("gbp", "beliefs")) else None
    video = args.out or data.run_dir / "viz" / f"{output_stem(session, shown_gbp, *results)}.mp4"
    for frame in args.stills:
        print(f"wrote {figure.save(frame, video.with_name(f'{video.stem}_frame_{frame:06d}'))}")

    if args.frames is None and args.stills:
        return
    frames = parse_frames(args.frames or ":", data.overseer_frames)
    if not frames:
        raise SystemExit(f"No recorded overseer frames in {args.frames!r}")
    step = frames[1] - frames[0] if len(frames) > 1 else 1
    render_video(figure, frames, video, fps=data.fps * args.speed / step)


if __name__ == "__main__":
    main()
