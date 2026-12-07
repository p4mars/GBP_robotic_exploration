"""Tests for the common CSV results (gbp.results, gbp.export) and the CSV-based overseer layers
(visualization.overseer; the GBP figures are tested in visualization/tests).

    cd multi_rover_slam && python3 -m pytest gbp/tests/test_gbp_results.py -q

Sections: results (contract, metrics), overseer. The recorded-run tests need the 9R wander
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


# ====================================================================== overseer

@needs_c1
def test_overseer_layers_from_csv(tmp_path):
    """MethodLayer, ErrorLayer and the results HUD draw a C1 session and a cslam session in one still, and the
    GBP and belief layers draw the C1 session: the C1 method tracks equal the CSV contents, beliefs per rover."""
    from visualization.overseer import OverseerFigure, RunData, make_layers
    from visualization.overseer.layers import BeliefLayer, GbpLayer, MethodLayer

    data = RunData.load(RUN)
    layers = make_layers("wireframe", ["gbp", "beliefs", "estimates", "errors", "rovers"], gbp=C1,
                         results=[C1, SESSION])
    figure = OverseerFigure(data, layers, "light")
    path = figure.save(600, tmp_path / "still")
    assert Path(path).is_file()
    methods = [layer for layer in layers if isinstance(layer, MethodLayer)]
    assert {m for layer in methods for m in layer.shown} == {"gbp_c1", "reference_c1", "cslam"}  # no Phase A
    assert next(layer for layer in layers if isinstance(layer, GbpLayer)).method == "gbp_c1"
    beliefs = next(layer for layer in layers if isinstance(layer, BeliefLayer))
    assert len(beliefs.beliefs) == len(data.cameras)
