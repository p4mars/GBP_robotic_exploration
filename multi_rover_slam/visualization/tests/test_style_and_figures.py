"""Shared style and static figures: python3 -m pytest multi_rover_slam/visualization/tests -q"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # multi_rover_slam/

from visualization import style as S  # noqa: E402

PALETTE = ["ed3c33", "c28781", "bda918", "668c22", "0f6f2c", "316f76", "5b79cc", "57498f", "ab226e", "5b225e"]


def test_style_palette_and_method_lines():
    assert [S.rover_color(i).lstrip("#") for i in range(10)] == PALETTE
    assert S.rover_color(10) == S.rover_color(0)                                # cycled
    assert len(S.rover_colors(3)) == 3 and len(S.rover_colors(3)[0]) == 4
    gbp, slam, odo = S.method_style("gbp_c1"), S.method_style("cslam"), S.method_style("odometry")
    assert gbp["label"] == "GBP" and slam["label"] == "SLAM"
    assert gbp["linestyle"][1][0] < slam["linestyle"][1][0]                     # GBP dotted, SLAM dashed
    assert odo.get("grey") and S.line("odometry")["color"] == odo["color"]
    assert S.factor_graph()["linestyle"] == "-." and S.HIGHLIGHT == "#1f2328"
    assert S.dpi() == 720 and S.line("estimate")["linewidth"] < 1.0
    assert S.method_style("unknown")["label"] == "unknown"


def _evaluation(loop_closures=True):
    from cslam_bridge.evaluate import Evaluation, PoseGraph, RobotTrack, encode_key

    tracks = []
    t = np.linspace(0.0, 2.0 * np.pi, 30)
    for rid in range(2):
        gt = np.column_stack((np.cos(t) + 3 * rid, np.sin(t), np.zeros_like(t)))
        keys = [encode_key(rid, k) for k in range(len(t))]
        tracks.append(RobotTrack(rid, keys, gt, gt + 0.05 * t[:, None], gt + 0.01))
    lcs = [(tracks[0].keys[5], tracks[1].keys[5])] if loop_closures else []
    stamps = {k: float(i) for tr in tracks for i, k in enumerate(tr.keys)}
    return Evaluation(None, tracks, lcs, stamps, PoseGraph(), np.eye(4))


@pytest.mark.parametrize("method", ["cslam", "gbp_c1"])
def test_trajectory_figures_for_slam_and_gbp(tmp_path, method):
    pytest.importorskip("matplotlib")
    from visualization import trajectories as T

    result = _evaluation()
    T.plot_trajectories_indiv(result, tmp_path / "indiv.png", method=method)
    T.plot_trajectories(result, tmp_path / "combined.png", method=method)
    assert (tmp_path / "indiv.png").stat().st_size > 0 and (tmp_path / "combined.png").stat().st_size > 0

    lines, labels = T._lines(method), T._labels(method)
    assert lines["optimized"]["ls"] == S.method_style(method)["linestyle"]     # GBP dotted, SLAM dashed
    assert lines["odometry"]["color"] == S.line("odometry")["color"]            # odometry grey for every rover
    assert lines["gt"]["lw"] < 1.0
    if method == "cslam":
        assert T._short(method) == "SLAM" and "Swarm-SLAM" in labels["optimized"]
        assert len(T._loop_closure_points(result, method)) == 2
    else:
        assert T._short(method) == "GBP" and "SLAM" not in labels["optimized"]
        assert len(T._loop_closure_points(result, method)) == 0                 # loop closures belong to SLAM
        rows = dict(T._setup_lines(result, None, method))
        assert rows.pop("Eval. points").endswith("(SLAM keyframes)")             # scored where SLAM is (F2)
        assert not any("SLAM" in v or "LC" in k for k, v in rows.items())


def test_gbp_figures_write_from_csv_inputs(tmp_path):
    """errors_over_time, consistency and convergence write their figures from the CSV inputs alone."""
    pytest.importorskip("matplotlib")
    from gbp import results as R

    from visualization import gbp_plots

    res = R.Results()
    frames = np.arange(10)
    for rover in range(2):
        gt = np.stack([np.eye(4)] * 10)
        gt[:, 0, 3] = 0.1 * frames
        est = gt.copy()
        est[:, 1, 3] = 0.01 * frames
        for method in ("gbp_c1", "odometry"):
            res.tracks.append(R.Track(method, rover, frames, frames, 1.0 + 0.08 * frames, est, gt,
                                      in_shared_map=method != "odometry"))
    res.events = [dict(stamp=1.4, frame=5, type="sighting", rover_a=0, rover_b=1)]
    assert gbp_plots.errors_over_time(res, tmp_path / "e.png", title="t").is_file()
    poses = tmp_path / "poses.csv"
    rows = ["rover,k,frame,nees_gbp,nees_ref,overconfidence", "0,0,0,nan,nan,nan"]
    rows += [f"1,{k},{12 * k},{6 + k % 3},{5 + k % 2},{1.5}" for k in range(20)]
    poses.write_text("\n".join(rows) + "\n")
    assert gbp_plots.consistency(poses, tmp_path / "c.png").is_file()
    conv = tmp_path / "convergence.csv"
    conv.write_text("gn_step,inner,schedule,gap_trans_max_m,gap_rot_max_deg\n1,400,sweep,1e-2,0.5\n2,410,sweep,1e-6,1e-4\n")
    assert gbp_plots.convergence(conv, tmp_path / "v.png").is_file()
