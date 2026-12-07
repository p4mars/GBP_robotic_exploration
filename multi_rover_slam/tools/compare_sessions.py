#!/usr/bin/env python3
"""Compare SLAM and GBP sessions of a run side by side.

1. The summary.yaml of cslam sessions (written by eval_slam.py), as before.
2. A fair comparison of every method (odometry, Swarm-SLAM, GBP Phase A, GBP C1, C1 reference) computed
   from the common CSV results (gbp.results) with the same metric code, on two rover sets: all rovers, and
   the rovers cslam merged (rules F1-F8 of docs/gbp_visualization_strategy.md). Sessions without CSV
   results are exported first (gbp.export, a few seconds each). Writes <run>/comparison/comparison.csv
   and comparison.png.

Usage:
    python3 multi_rover_slam/tools/compare_sessions.py <run_dir> [<run_dir> ...]   # all sessions of each run
    python3 multi_rover_slam/tools/compare_sessions.py <session> <session> ...      # cslam summary table only
    python3 multi_rover_slam/tools/compare_sessions.py <run_dir> --all              # include excluded sessions
"""

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # multi_rover_slam/

from cslam_bridge import session as sessions  # noqa: E402

COLUMNS = [
    ("merged", "merged"), ("inter_robot_lc", "LC"), ("verified", "verif ok"), ("verifications", "verif"),
    ("lc_baseline_median_m", "LC base med"), ("lc_baseline_max_m", "LC base max"), ("lc_error_max_m", "LC err max"),
    ("ate_odometry_m", "ATE odom"), ("ate_slam_joint_m", "ATE SLAM"), ("ate_slam_anchored_m", "ATE anch"),
    ("rpe1m_odometry_m", "RPE1 odom"), ("rpe1m_slam_m", "RPE1 SLAM"), ("rpe5m_odometry_m", "RPE5 odom"), ("rpe5m_slam_m", "RPE5 SLAM"),
]

GBP_DIR = "gbp"
COMPARISON_DIR = "comparison"
MIN_GRAPH_S = 30.0          # F7: shorter cut graphs are not compared
MAX_GAP_M = 1e-3            # F6: GBP counts as converged below this gap to the reference


def cslam_table(found: list[Path]) -> None:
    rows = [(p.name, yaml.safe_load((p / "summary.yaml").read_text())) for p in found if (p / "summary.yaml").is_file()]
    if not rows:
        print("no cslam summary.yaml found (run eval_slam.py on the sessions)")
        return
    width = max(len(name) for name, _ in rows)
    print(f"{'session':<{width}} " + " ".join(f"{label:>11}" for _, label in COLUMNS))
    for name, summary in rows:
        cells = []
        for key, _ in COLUMNS:
            v = summary.get(key)
            cells.append(f"{'–' if v is None else (f'{v:.3f}' if isinstance(v, float) else v):>11}")
        print(f"{name:<{width}} " + " ".join(cells))


def gbp_sessions(run_dir: Path) -> list[Path]:
    root = run_dir / GBP_DIR
    return sorted(p for p in root.iterdir() if p.is_dir() and not p.is_symlink()) if root.is_dir() else []


def exclusion(session: Path) -> str | None:
    """Why a GBP session is not compared (F1, F6, F7), or None."""
    summary_path = session / "summary.yaml"
    summary = yaml.safe_load(summary_path.read_text()) if summary_path.is_file() else {}
    manifest = sessions.read_manifest(session) if (session / "session.yaml").is_file() else {}
    if summary.get("comparable_to_cslam") is False or (manifest.get("drift") and not any(manifest["drift"].values())):
        return "odometry differs from the cslam session (--no-bias / --no-drift)"
    if "poses" not in summary and manifest.get("backend") == "gbp_frames" and "_nodrift" in session.name:
        return "drift-free sanity run"
    max_s = (manifest.get("c1") or {}).get("max_s")
    if max_s is not None and max_s < MIN_GRAPH_S:
        return f"graph cut at {max_s:g} s (< {MIN_GRAPH_S:g} s)"
    gbp = summary.get("gbp") or {}
    gap = (summary.get("poses") or {}).get("trans_gap_max_m")
    if "poses" in summary and (gbp.get("gn_converged") is False or gap is None or gap > MAX_GAP_M):
        return f"GBP not converged (gap {gap} m)"
    return None


def fair_comparison(run_dir: Path, include_all: bool) -> list[dict]:
    """One row per (session, method) with ATE on all rovers and on cslam's merged rovers."""
    from gbp import results as R
    from gbp.export import export_session

    cslam_dirs = sorted(p for p in (run_dir / sessions.SLAM_DIR).iterdir()
                        if sessions.is_session(p) and not p.is_symlink()) if (run_dir / sessions.SLAM_DIR).is_dir() else []
    gbp_dirs = gbp_sessions(run_dir)
    for d in cslam_dirs + gbp_dirs:
        if not R.has_results(d):
            try:
                export_session(d)
                print(f"exported CSV results of {d.name}")
            except Exception as e:  # noqa: BLE001  (sessions without logs, foreign layouts)
                print(f"skipped {d.name}: {e}")

    merged_of: dict[str, set[int]] = {}
    rows = []
    for d in cslam_dirs:
        if not R.has_results(d):
            continue
        res = R.read(d)
        merged = {t.rover for t in res.of("cslam") if t.in_shared_map}
        merged_of[d.name] = merged
        odom = sessions.read_manifest(d).get("odom")
        for method in ("odometry", "cslam"):
            rows.append(_row(run_dir, d, method, res, merged, "", odom))
    for d in gbp_dirs:
        if not R.has_results(d):
            continue
        reason = exclusion(d)
        if reason and not include_all:
            print(f"excluded {d.name}: {reason}")
            continue
        manifest = sessions.read_manifest(d)
        merged = merged_of.get(manifest.get("cslam_session"), set())
        res = R.read(d)
        for method in res.methods():
            if method == "odometry" and manifest.get("cslam_session") in merged_of:
                continue                      # odometry is shown once, from the cslam session (F1: identical)
            rows.append(_row(run_dir, d, method, res, merged, reason or "", manifest.get("odom", "gt_drift")))
    return rows


def _row(run_dir: Path, session: Path, method: str, res, merged: set[int], note: str, odom: str) -> dict:
    from gbp import results as R

    a, m = R.ate(res, method), R.ate(res, method, merged) if merged else {}
    return dict(run=run_dir.name, odom=odom, session=session.name, method=method, label=R.METHOD_LABELS.get(method, method),
                n_rovers=a["n_rovers"], anchored_all_m=a["anchored_m"], joint_all_m=a["joint_m"],
                coverage_all=a["coverage"], cslam_merged=" ".join(map(str, sorted(merged))),
                anchored_merged_m=m.get("anchored_m"), joint_merged_m=m.get("joint_m"), note=note)


def print_rows(rows: list[dict]) -> None:
    cols = [("session", 28), ("method", 13), ("n_rovers", 6), ("anchored_all_m", 9), ("joint_all_m", 9), ("coverage_all", 8),
            ("anchored_merged_m", 9), ("joint_merged_m", 9)]
    heads = ["session", "method", "rovers", "anch all", "joint all", "cover", "anch mrg", "joint mrg"]
    print(" ".join(f"{h:>{w}}" if i > 1 else f"{h:<{w}}" for i, ((_, w), h) in enumerate(zip(cols, heads))))
    for r in rows:
        cells = []
        for i, (key, w) in enumerate(cols):
            v = r[key]
            text = "–" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
            cells.append(f"{text[:w]:<{w}}" if i <= 1 else f"{text:>{w}}")
        print(" ".join(cells) + (f"   {r['note']}" if r["note"] and "session" not in r["note"] else ""))


def write_outputs(run_dir: Path, rows: list[dict], plotted: list[dict]) -> Path:
    """comparison.csv with every row; comparison.png with the gt_drift block only (same odometry, F1)."""
    import csv

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from gbp.plots import MUTED, TEXT, _style_axes
    from gbp.results import METHOD_STYLE

    out = run_dir / COMPARISON_DIR
    out.mkdir(exist_ok=True)
    with open(out / "comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    rows = plotted
    merged = rows[0]["cslam_merged"] if rows else ""
    panels = [("anchored_all_m", "anchored ATE, all rovers"), ("joint_all_m", "joint ATE, rovers in the shared map"),
              ("anchored_merged_m", f"anchored ATE, cslam-merged rovers [{merged}]"),
              ("joint_merged_m", f"joint ATE, cslam-merged rovers [{merged}]")]
    labels = [f"{r['label']}\n{r['session']}" for r in rows]
    fig, axes = plt.subplots(2, 2, figsize=(12, 0.45 * len(rows) * 2 + 2), sharey=True)
    y = np.arange(len(rows))
    for ax, (key, title) in zip(axes.flat, panels):
        _style_axes(ax)
        values = [r[key] for r in rows]
        for yi, v, r in zip(y, values, rows):
            if v is None:
                ax.text(0, yi, " n/a", va="center", fontsize=7, color=MUTED)
                continue
            ax.barh(yi, v, height=0.6, color=METHOD_STYLE.get(r["method"], {}).get("color", MUTED))
            n_map = round(r["coverage_all"] * r["n_rovers"])
            partial = key == "joint_all_m" and n_map < r["n_rovers"]
            ax.text(v, yi, f" {v:.3f}" + (f"  (only {n_map}/{r['n_rovers']} rovers in map)" if partial else ""),
                    va="center", fontsize=7, color=TEXT)
        ax.set_title(title, fontsize=9, color=TEXT, loc="left")
        ax.set_xlabel("m", fontsize=8, color=MUTED)
        ax.set_yticks(y, labels, fontsize=7)
        ax.invert_yaxis()
    fig.suptitle(f"{run_dir.name} ({rows[0]['odom']} odometry): same odometry, evaluation points and metric code",
                 fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--all", action="store_true", help="also compare excluded GBP sessions (marked)")
    args = parser.parse_args()
    for path in args.paths:
        slam = path / sessions.SLAM_DIR
        is_run = slam.is_dir() or (path / GBP_DIR).is_dir()
        found = sorted(p for p in slam.iterdir() if sessions.is_session(p) and not p.is_symlink()) if slam.is_dir() else [path]
        print(f"\n== {path.name}: cslam sessions")
        cslam_table(found)
        if not is_run:
            continue
        print(f"\n== {path.name}: fair comparison (same odometry, evaluation points and metrics)")
        rows = fair_comparison(path.resolve(), args.all)
        if not rows:
            print("nothing to compare")
            continue
        # F1: only sessions with the same odometry are compared; one block per odometry source
        for odom in sorted({r["odom"] for r in rows}, key=lambda o: (o != "gt_drift", str(o))):
            group = [r for r in rows if r["odom"] == odom]
            print(f"\n-- odometry: {odom}" + ("" if odom == "gt_drift" else
                  "  (not comparable with the gt_drift block; rovers without VO odometry are left out)"))
            print_rows(group)
        main_group = [r for r in rows if r["odom"] == "gt_drift"] or rows
        print(f"wrote {write_outputs(path.resolve(), rows, main_group)}")


if __name__ == "__main__":
    main()
