"""Tests for the common CSV results (gbp.results, gbp.export), the figures (gbp.plots), the comparison filters
(tools/compare_sessions.py) and the CSV-based overseer layers.

    cd multi_rover_slam && python3 -m pytest gbp/tests/test_gbp_results.py -q

Sections: results (contract, metrics), plots, compare, overseer. The recorded-run tests need the 9R wander
run, its gt session and the C1 sweep session with CSV results; they are skipped otherwise.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "tools"))

from gbp import results as R  # noqa: E402
from gbp.lie import exp  # noqa: E402

RUN = ROOT / "out" / "multi_rover_setup" / "26-11-17_13-49__9R__wander__60s"
SESSION = RUN / "slam" / "26-11-17_14-09_gt"
C1 = RUN / "gbp" / "26-12-07_12-14_gt_gbpC1_sweep"
needs_session = pytest.mark.skipif(not (SESSION / "logs").is_dir(), reason="wander gt session not found")
needs_c1 = pytest.mark.skipif(not R.has_results(C1) or not (RUN / "terrain.npz").is_file(),
                              reason="C1 sweep session with CSV results not found")


def random_pose(rng, scale=1.0):
    return exp(np.r_[rng.normal(0, 0.3, 3), rng.normal(0, 3.0 * scale, 3)])


def synthetic_results(seed=0, n=40):
    """Two rovers; method 'gbp_c1' = truth seen through one rigid shared->world transform (zero error),
    method 'odometry' = per-rover rigid offsets (outside the shared map), plus covariances and events."""
    rng = np.random.default_rng(seed)
    world_from_shared = random_pose(rng)
    res = R.Results()
    for rover in (0, 1):
        gt = np.array([random_pose(rng) for _ in range(n)])
        est = np.linalg.inv(world_from_shared) @ gt
        frames = np.arange(n) * 3 + rover
        stamps = frames / 12.5 + 1.0
        res.tracks.append(R.Track("gbp_c1", rover, frames, frames, stamps, est, gt, True))
        offset = random_pose(rng)
        res.tracks.append(R.Track("odometry", rover, frames, frames, stamps, offset @ gt, gt, False))
        A = rng.normal(size=(n, 6, 6))
        res.covariances[("gbp_c1", rover)] = (frames, A @ A.transpose(0, 2, 1) + np.eye(6), est)
    res.events = [dict(stamp=2.0, frame=12, type="sighting", rover_a=0, rover_b=1)]
    R.fit_alignments(res, {"gbp_c1": world_from_shared})
    return res, world_from_shared


# ====================================================================== results

def test_results_roundtrip(tmp_path):
    """write -> read gives back every track, covariance (symmetric), event and alignment."""
    res, _ = synthetic_results()
    R.write(res, tmp_path)
    back = R.read(tmp_path)
    assert back.methods() == res.methods()
    for a, b in zip(res.tracks, back.tracks):
        assert (a.method, a.rover, a.in_shared_map) == (b.method, b.rover, b.in_shared_map)
        np.testing.assert_array_equal(a.frames, b.frames)
        np.testing.assert_allclose(b.est, a.est, atol=1e-7)
        np.testing.assert_allclose(b.gt, a.gt, atol=1e-7)
    for key, (frames, cov, est) in res.covariances.items():
        f2, c2, e2 = back.covariances[key]
        np.testing.assert_array_equal(f2, frames)
        np.testing.assert_allclose(c2, cov, rtol=1e-8)
        np.testing.assert_allclose(e2, est, atol=1e-7)
    assert back.events == res.events
    for key, T in res.alignments.items():
        np.testing.assert_allclose(back.alignments[key], T, atol=1e-8)


def test_results_alignment_and_ate_rules():
    """Exact anchor and fitted Umeyama both recover the true shared->world transform for an error-free method;
    tracks outside the map get their own rover anchor, count for anchored ATE and coverage, not for joint ATE."""
    res, world_from_shared = synthetic_results()
    np.testing.assert_allclose(res.alignments[("gbp_c1", R.ALL_ROVERS, "anchor")], world_from_shared, atol=1e-12)
    np.testing.assert_allclose(res.alignments[("gbp_c1", R.ALL_ROVERS, "umeyama")], world_from_shared, atol=1e-9)
    t = res.of("gbp_c1")[1]
    np.testing.assert_allclose(res.world_poses(t)[:, :3, 3], t.gt[:, :3, 3], atol=1e-9)

    a = R.ate(res, "gbp_c1")
    assert a["anchored_m"] < 1e-9 and a["joint_m"] < 1e-9 and a["coverage"] == 1.0 and a["n_rovers"] == 2
    o = R.ate(res, "odometry")
    assert o["anchored_m"] < 1e-9 and o["joint_m"] is None and o["coverage"] == 0.0
    sub = R.ate(res, "gbp_c1", {1})
    assert sub["n_rovers"] == 1 and sub["joint_m"] < 1e-9
    assert R.ate(res, "gbp_c1", {7})["n_rovers"] == 0


@needs_session
def test_results_match_cslam_evaluation():
    """cslam_results reproduces cslam's own numbers (same metric code): anchored and joint ATE on the merged
    rovers; unmerged rovers are counted with their odometry, outside the shared map (rule F3)."""
    from cslam_bridge import session as sessions
    from cslam_bridge.evaluate import evaluate
    from gbp.export import _gt_drift_odometry, cslam_results
    from gbp_phase_a import mean_ate

    from cslam_bridge.run_data import load_run
    streams = load_run(RUN)
    cslam = evaluate(streams, sessions.logs_dir(SESSION), sessions.bags_dir(SESSION))
    res = cslam_results(streams, cslam, _gt_drift_odometry(SESSION, streams))
    merged = {t.robot_id for t in cslam.tracks if t.merged}
    ours, theirs = R.ate(res, "cslam", merged), mean_ate(cslam)
    assert ours["joint_m"] == pytest.approx(theirs["optimized_joint_aligned_m"], rel=1e-9)
    assert ours["anchored_m"] == pytest.approx(theirs["optimized_anchored_m"], rel=1e-9)
    everyone = R.ate(res, "cslam")
    assert everyone["n_rovers"] == len(streams) and everyone["coverage"] == pytest.approx(len(merged) / len(streams))


# ====================================================================== plots

def test_plots_write_figures(tmp_path):
    """The three per-session figures are written from the CSV inputs alone."""
    from gbp import plots

    res, _ = synthetic_results()
    assert plots.errors_over_time(res, tmp_path / "e.png", title="t").is_file()
    poses = tmp_path / "poses.csv"
    rows = ["rover,k,frame,nees_gbp,nees_ref,overconfidence", "0,0,0,nan,nan,nan"]
    rows += [f"1,{k},{12 * k},{6 + k % 3},{5 + k % 2},{1.5}" for k in range(20)]
    poses.write_text("\n".join(rows) + "\n")
    assert plots.consistency(poses, tmp_path / "c.png").is_file()
    conv = tmp_path / "convergence.csv"
    conv.write_text("gn_step,inner,schedule,gap_trans_max_m,gap_rot_max_deg\n1,400,sweep,1e-2,0.5\n2,410,sweep,1e-6,1e-4\n")
    assert plots.convergence(conv, tmp_path / "v.png").is_file()


# ====================================================================== compare

def _session(tmp_path, name, summary=None, manifest=None):
    d = tmp_path / name
    d.mkdir()
    (d / "summary.yaml").write_text(yaml.safe_dump(summary or {}))
    (d / "session.yaml").write_text(yaml.safe_dump(manifest or {}))
    return d


def test_compare_exclusion_rules(tmp_path):
    """F1 (different odometry), F7 (graph shorter than 30 s) and F6 (GBP not converged) exclude a session."""
    from compare_sessions import exclusion

    drift = {"trans_sigma": 0.0, "yaw_bias_deg_per_m": 0.5, "yaw_sigma_deg_per_m": 0.5}
    good = dict(poses={"trans_gap_max_m": 1e-7}, gbp={"gn_converged": True}, comparable_to_cslam=True)
    assert exclusion(_session(tmp_path, "ok", good, {"drift": drift, "c1": {"max_s": None}})) is None
    assert "odometry" in exclusion(_session(tmp_path, "nobias", {**good, "comparable_to_cslam": False}, {"drift": drift}))
    assert "odometry" in exclusion(_session(tmp_path, "nodrift", {}, {"drift": {k: 0.0 for k in drift}}))
    assert "cut" in exclusion(_session(tmp_path, "short", good, {"drift": drift, "c1": {"max_s": 10.0}}))
    capped = dict(good, gbp={"gn_converged": False})
    assert "converged" in exclusion(_session(tmp_path, "capped", capped, {"drift": drift}))
    far = dict(good, poses={"trans_gap_max_m": 0.05})
    assert "converged" in exclusion(_session(tmp_path, "far", far, {"drift": drift}))


# ====================================================================== overseer

@needs_c1
def test_overseer_layers_from_csv(tmp_path):
    """MethodLayer, BeliefLayer, ErrorLayer and the results HUD draw a C1 session and a cslam session in one
    still; the C1 method tracks equal the CSV contents, beliefs exist for the C1 session only."""
    from overseer_viz import OverseerFigure, RunData, make_layers
    from overseer_viz.layers import BeliefLayer, MethodLayer

    data = RunData.load(RUN)
    layers = make_layers("wireframe", ["estimates", "errors", "beliefs", "rovers"], results=[C1, SESSION])
    figure = OverseerFigure(data, layers, "light")
    path = figure.save(600, tmp_path / "still")
    assert Path(path).is_file()
    methods = [layer for layer in layers if isinstance(layer, MethodLayer)]
    assert {m for layer in methods for m in layer.shown} == {"phase_a", "gbp_c1", "reference_c1", "cslam"}
    beliefs = [layer for layer in layers if isinstance(layer, BeliefLayer)]
    assert sum(bool(layer.beliefs) for layer in beliefs) == 1
    assert len(beliefs[0].beliefs) == len(data.cameras)
