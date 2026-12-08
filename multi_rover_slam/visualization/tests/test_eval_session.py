"""tools/eval_session.py: python3 -m pytest multi_rover_slam/visualization/tests/test_eval_session.py -q

The GBP test re-plots a recorded C1 session (skipped if the run is absent) and checks that its ATE equals what
tools/gbp_phase_c.py stored at the end of the run (same evaluation points and metric code, fairness F2).
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]                      # multi_rover_slam/
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "tools"))     # last, or tools/multi_rover_setup.py would shadow the package

RUN = ROOT / "out" / "multi_rover_setup" / "26-11-17_12-24__9R__orbit__60s"
C1_SESSION = RUN / "gbp" / "26-12-07_18-16_gt_gbpC1_body-biasvar"
needs_c1 = pytest.mark.skipif(not (C1_SESSION / "estimate.npz").is_file() or not (RUN / "slam").is_dir(),
                              reason=f"GBP session {C1_SESSION.name} not found")


def _evaluation():
    from cslam_bridge.evaluate import Evaluation, PoseGraph, RobotTrack, encode_key

    t = np.linspace(0.0, 2.0 * np.pi, 30)
    tracks = []
    for rid in range(2):
        gt = np.column_stack((np.cos(t) + 3 * rid, np.sin(t), np.zeros_like(t)))
        poses = np.stack([np.eye(4)] * len(t))
        poses[:, :3, 3] = gt
        keys = [encode_key(rid, k) for k in range(len(t))]
        tracks.append(RobotTrack(rid, keys, gt, gt + 0.05 * t[:, None], gt + 0.01, True, poses, poses, poses))
    return Evaluation(None, tracks, [(tracks[0].keys[5], tracks[1].keys[5])],
                      {k: float(i) for tr in tracks for i, k in enumerate(tr.keys)}, PoseGraph(), np.eye(4))


def test_plot_session_for_slam_and_gbp_with_setup_rows(tmp_path):
    pytest.importorskip("matplotlib")
    import eval_session as E

    session = tmp_path / "gbp" / "s"
    session.mkdir(parents=True)
    (session / "session.yaml").write_text(yaml.safe_dump(
        {"cslam_session": "x", "drift": {"yaw_bias_deg_per_m": 0.5, "yaw_sigma_deg_per_m": 0.5},
         "observations": {"every_s": 1.0}, "gbp": {"schedule": "local"}}))
    (session / "summary.yaml").write_text(yaml.safe_dump({"gbp": {"gn_steps": 5, "runtime_s": 5312.4}}))
    np.savez(session / "estimate.npz", keyframes=np.arange(3), factor_pairs=np.zeros((7, 2), dtype=int))
    rows = dict(E.gbp_setup_rows(session))
    assert rows == {"Odometry drift": "yaw 0.5 ± 0.5 °/m", "Sightings": "7, every 1 s",
                    "GN steps": "5, local schedule", "GBP time": "1 h 28 min"}
    assert E.is_gbp_session(session) and not E.is_gbp_session(tmp_path)

    result = _evaluation()
    for method, plot in (("cslam", "indiv"), ("gbp_c1", "indiv"), ("gbp_c1", "combined")):
        out = E.plot_gbp_session(result, session, tmp_path, method, plot, tmp_path / f"{method}_{plot}.png") \
            if method != "cslam" else E.plot_session(result, session, tmp_path, method, plot, tmp_path / "slam.png")
        assert out.is_file() and out.stat().st_size > 0
    assert not (session / "trajectories_indiv.png").exists()       # --out leaves the session untouched


@needs_c1
def test_gbp_session_replot_matches_the_stored_ate(tmp_path):
    pytest.importorskip("matplotlib")
    import eval_session as E

    result, method, _ = E.evaluate_gbp_session(C1_SESSION)
    assert method == "gbp_c1" and len(result.tracks) == 9
    stored = yaml.safe_load((C1_SESSION / "summary.yaml").read_text())["ate_mean"]["gbp_c1"]
    for attr, key in (("ate_odometry", "odometry_oracle_frames_m"), ("ate_optimized", "optimized_joint_aligned_m"),
                      ("ate_optimized_anchored", "optimized_anchored_m")):
        assert np.mean([getattr(t, attr) for t in result.tracks]) == pytest.approx(stored[key], rel=1e-9)
    out = E.plot_gbp_session(result, C1_SESSION, RUN, method, out=tmp_path / "indiv.png")
    assert out.stat().st_size > 0
