"""Tests for C1 Step 7: gbp.evaluation (metrics, trajectories) and the driver tools/gbp_phase_c.py.

Implement in the order of docs/coding_guide_c1_step7_driver.md; each test runs on its own:

    cd multi_rover_slam && python3 -m pytest gbp/tests/test_gbp_evaluation.py -q -k <name>

Sections: metrics (7.1, 7.2), trajectory_reconstruct (7.3), driver (7.4 – 7.6; about a minute in total).

The modules under test are imported inside the tests, so a test runs as soon as its functions exist,
even while gbp/evaluation.py or tools/gbp_phase_c.py are still missing or half written.
The driver tests need the 9R wander run and its cslam gt_drift session; they are skipped otherwise.
"""

import csv
import importlib
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]                      # multi_rover_slam/
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "tools"))     # gbp_phase_a, gbp_phase_c; last, or tools/multi_rover_setup.py
                                          # would shadow the multi_rover_setup package
sys.path.insert(0, str(Path(__file__).resolve().parent))        # tests/ (shared synthetic scene)

from gbp import poses as P  # noqa: E402
from gbp.lie import exp, inv  # noqa: E402
from test_gbp_poses import STEP, build, shared_frame_scene  # noqa: E402

RUN = ROOT / "out" / "multi_rover_setup" / "26-11-17_13-49__9R__wander__60s"
SESSION = RUN / "slam" / "26-11-17_14-09_gt"
MAX_S = 10.0
FPS = 12.5

needs_session = pytest.mark.skipif(
    not (RUN / "observations.csv").is_file() or not (SESSION / "logs").is_dir(),
    reason=f"run {RUN.name} or its gt session {SESSION.name} not found",
)

ROW_KEYS = ["rover", "k", "frame", "rot_init_deg", "trans_init_m", "rot_gbp_deg", "trans_gbp_m",
            "rot_ref_deg", "trans_ref_m", "rot_gap_deg", "trans_gap_m", "nees_gbp", "nees_ref",
            "overconfidence"]


def evaluation():
    return importlib.import_module("gbp.evaluation")


def phase_a():
    return importlib.import_module("gbp_phase_a")


def phase_c():
    return importlib.import_module("gbp_phase_c")


def random_pose(rng):
    return exp(np.r_[rng.normal(0, 0.5, 3), rng.normal(0, 3.0, 3)])


def random_spd(rng, scales=(1e-4, 1e-4, 1e-4, 1e-2, 1e-2, 1e-2)):
    """A covariance with rotation and translation of realistic, very different sizes, plus correlations."""
    A = rng.normal(size=(6, 6))
    C = A @ A.T + 6 * np.eye(6)
    s = np.sqrt(np.asarray(scales) / np.diag(C))
    return C * np.outer(s, s)


# ====================================================================== metrics (7.1, 7.2)
#   python3 -m pytest gbp/tests/test_gbp_evaluation.py -q -k metrics

def test_metrics_tangent_error_and_nees():
    """e = log(inv(X_true) @ X_est) is the right perturbation; NEES is e^T cov^-1 e."""
    E = evaluation()
    rng = np.random.default_rng(0)
    X = random_pose(rng)
    delta = np.array([0.01, -0.02, 0.03, 0.1, -0.2, 0.3])

    rot_deg, trans_m, e = E.tangent_error(X, X @ exp(delta))
    np.testing.assert_allclose(e, delta, atol=1e-10)               # [rot, trans], right perturbation
    assert rot_deg == pytest.approx(np.degrees(np.linalg.norm(delta[:3])), rel=1e-9)
    assert trans_m == pytest.approx(np.linalg.norm(delta[3:]), rel=1e-9)

    zero = E.tangent_error(X, X.copy())
    assert zero[0] == pytest.approx(0, abs=1e-9) and zero[1] == pytest.approx(0, abs=1e-12)

    sigma = np.array([0.01, 0.01, 0.02, 0.1, 0.1, 0.2])
    assert E.nees(delta, np.diag(sigma**2)) == pytest.approx(np.sum((delta / sigma) ** 2), rel=1e-9)
    cov = random_spd(rng)
    assert E.nees(delta, cov) == pytest.approx(delta @ np.linalg.inv(cov) @ delta, rel=1e-6)
    assert E.CHI2_6_95 == pytest.approx(12.5916, abs=1e-3)


@pytest.fixture(scope="module")
def truth_graph():
    """Synthetic scene built at the true frames: graph means are the true poses (shared frame)."""
    gt, odom, F, observations = shared_frame_scene()
    return gt, odom, build(odom, observations, F)


def test_metrics_rows_and_summary(truth_graph):
    """Variable <-> truth mapping, row layout, gauge handling, and the NEES statistics of the summary."""
    E = evaluation()
    gt, _, graph = truth_graph
    rng = np.random.default_rng(1)
    V = len(graph.variables)

    # pose_ground_truth: world poses -> shared frame, one per variable
    W = random_pose(rng)                                            # world_from_shared
    gt_world = [np.einsum("ij,njk->nik", W, g) for g in gt]
    X_true = E.pose_ground_truth(graph, gt_world, W)
    assert X_true.shape == (V, 4, 4)
    for v_id, v in enumerate(graph.variables):
        np.testing.assert_allclose(X_true[v_id], gt[v.rover][v.frame], atol=1e-9)
    np.testing.assert_allclose(X_true[graph.index[0, 0]], np.eye(4), atol=1e-9)

    # rows at the truth: all errors 0, gauge NaN
    cov = np.array([random_spd(rng) for _ in range(V)])
    rows = E.pose_metrics(graph, X_true, X_true, X_true, cov, X_true, cov)
    assert len(rows) == V
    assert list(rows[0]) == ROW_KEYS
    gauge = graph.index[0, 0]
    for v_id, (row, v) in enumerate(zip(rows, graph.variables)):
        assert (row["rover"], row["k"], row["frame"]) == (v.rover, v.k, v.frame)
        for key in ROW_KEYS[3:11]:
            assert row[key] == pytest.approx(0, abs=1e-7), key
        if v_id == gauge:
            assert np.isnan(row["nees_gbp"]) and np.isnan(row["nees_ref"]) and np.isnan(row["overconfidence"])
        else:
            assert row["nees_gbp"] == pytest.approx(0, abs=1e-9)
            assert row["overconfidence"] == pytest.approx(1.0)

    # a known GBP error on one pose shows up in the gbp and gap columns (reference at the truth)
    v_id = graph.index[1, 2]
    delta = np.array([0.002, 0.0, -0.001, 0.03, -0.04, 0.0])
    X_gbp = X_true.copy()
    X_gbp[v_id] = X_true[v_id] @ exp(delta)
    row = E.pose_metrics(graph, X_true, X_true, X_gbp, cov, X_true, cov)[v_id]
    assert row["trans_gbp_m"] == pytest.approx(0.05, rel=1e-6)
    assert row["trans_gap_m"] == pytest.approx(0.05, rel=1e-6)
    assert row["rot_gbp_deg"] == pytest.approx(np.degrees(np.linalg.norm(delta[:3])), rel=1e-6)
    assert row["nees_gbp"] == pytest.approx(E.nees(delta, cov[v_id]), rel=1e-6)
    assert row["trans_ref_m"] == pytest.approx(0, abs=1e-9)

    # summary over many poses whose errors really follow their covariance: NEES ~ chi2_6
    C = random_spd(rng)
    n = 4000
    gauge_row = dict.fromkeys(ROW_KEYS, 999.0) | {"rover": 0, "k": 0, "frame": 0, "nees_gbp": np.nan,
                                                   "nees_ref": np.nan, "overconfidence": np.nan}
    samples = []
    for d in rng.multivariate_normal(np.zeros(6), C, size=n):
        x = E.nees(d, C)
        samples.append(dict.fromkeys(ROW_KEYS, 1.0) | {"rover": 1, "k": 1, "frame": 12, "nees_gbp": x,
                                                        "nees_ref": x, "overconfidence": 1.5})
    summary = E.summarize_poses([gauge_row] + samples)
    assert summary["nees_gbp_mean"] == pytest.approx(6.0, abs=0.3)
    assert summary["nees_ref_mean"] == pytest.approx(6.0, abs=0.3)
    assert summary["nees_gbp_inside95"] == pytest.approx(0.95, abs=0.02)
    assert summary["trans_gbp_m"] == pytest.approx(1.0)               # gauge row (999) excluded
    assert summary["trans_gap_max_m"] == pytest.approx(1.0)
    assert summary["overconfidence_median"] == pytest.approx(1.5)
    assert summary["n_poses"] == n
    assert all(type(value) in (float, int) for value in summary.values()), "plain types for yaml"


# ====================================================================== trajectory_reconstruct (7.3)
#   python3 -m pytest gbp/tests/test_gbp_evaluation.py -q -k trajectory_reconstruct

def test_trajectory_reconstruct(truth_graph):
    """est[f] = x_k @ inv(odom[f_k]) @ odom[f] with k = last keyframe <= f; exact at keyframes."""
    E = evaluation()
    gt, odom, graph = truth_graph
    n_frames = len(odom[1])
    keyframes = P.keyframe_grid(n_frames, STEP)

    # true keyframe poses + drift-free odometry -> the truth at every frame
    est = E.reconstruct_trajectory(gt[1][keyframes], odom[1], keyframes)
    assert est.shape == (n_frames, 4, 4)
    np.testing.assert_allclose(est, gt[1], atol=1e-9)

    # drifting odometry: exact at keyframes, odometry-relative in between, extrapolated after the last one
    rng = np.random.default_rng(2)
    odom_d = np.array([o @ exp(np.r_[rng.normal(0, 0.01, 3), rng.normal(0, 0.05, 3)]) for o in odom[1]])
    cut = keyframes[:3]
    x_key = np.array([random_pose(rng) for _ in cut])
    est = E.reconstruct_trajectory(x_key, odom_d, cut)
    for k, f in enumerate(cut):
        np.testing.assert_allclose(est[f], x_key[k], atol=1e-9)
    f = cut[1] + STEP // 2                                          # between keyframes 1 and 2
    np.testing.assert_allclose(est[f], x_key[1] @ inv(odom_d[cut[1]]) @ odom_d[f], atol=1e-9)
    for f in (cut[-1] + 1, n_frames - 1):                           # after the last keyframe
        np.testing.assert_allclose(est[f], x_key[-1] @ inv(odom_d[cut[-1]]) @ odom_d[f], atol=1e-9)

    # all rovers of a graph whose means are the truth
    trajectories = E.rover_trajectories(graph, [v.mean for v in graph.variables], odom)
    assert len(trajectories) == len(odom)
    for i, traj in enumerate(trajectories):
        np.testing.assert_allclose(traj, gt[i], atol=1e-9)


# ====================================================================== driver (7.4 – 7.6)
#   python3 -m pytest gbp/tests/test_gbp_evaluation.py -q -k driver

@needs_session
def test_driver_trajectory_eval_at_truth():
    """True poses through cslam's evaluation give ATE 0, while odometry ATE stays positive."""
    from cslam_bridge import session as sessions
    from cslam_bridge.evaluate import evaluate
    from gbp.data import load

    A = phase_a()
    data = load(RUN, **A.drift_of(SESSION))
    cslam = evaluate(data.streams, sessions.logs_dir(SESSION), sessions.bags_dir(SESSION))
    to_shared = inv(data.gt_frames[0])
    est = [np.einsum("ij,njk->nik", to_shared, s.poses) for s in data.streams]

    ate = A.mean_ate(A.trajectory_eval_poses(data, est, cslam))
    assert ate["optimized_joint_aligned_m"] < 1e-6
    assert ate["optimized_anchored_m"] < 1e-6
    assert ate["odometry_oracle_frames_m"] > 0.01


# Flooding needs thousands of iterations per Gauss-Newton step on recorded data (~40 ms each even on
# 10 s of run), so the driver tests cap GBP and check plumbing and conventions only. That GBP converges
# to the reference is tested on synthetic graphs (test_gbp_poses -k loop, test_gbp_reference); on a
# recorded run, poses.csv / summary.yaml report the gap. MAX_S = 10 s: the shortest cut on which the
# reference still converges (at 5 s, rover 7's camera roll is too weakly observed and Gauss-Newton
# oscillates).
CAPPED_GBP = dict(outer=2, inner=50, tol=1e-8, damping=0.0, step_tol=1e-8, drop_prob=0.0, schedule="sweep")


@pytest.fixture(scope="module")
def run_once_result():
    import warnings

    A, C = phase_a(), phase_c()
    obs_kwargs = dict(sigma_px=2.0, range_rel=0.02, range_abs=0.05, every_s=1.0, seed=0)
    c1_kwargs = dict(bias_mode="ignore", odom_floor_rad=1e-4, odom_floor_m=1e-3, max_s=MAX_S)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = C.run_once(RUN, A.drift_of(SESSION), obs_kwargs, CAPPED_GBP, c1_kwargs)
    return result, [str(w.message) for w in caught]


@needs_session
def test_driver_run_once(run_once_result):
    """Short recorded run: graph size, the cut, ground-truth convention, shapes, converged reference."""
    E = evaluation()
    r, warned = run_once_result
    graph, keyframes = r["graph"], r["keyframes"]
    n_rovers = len(r["data"].streams)

    assert keyframes[0] == 0 and keyframes[-1] < round(MAX_S * FPS)
    np.testing.assert_array_equal(keyframes, P.keyframe_grid(len(r["data"].odom[0]), STEP)[: len(keyframes)])
    V = n_rovers * len(keyframes)
    assert len(graph.variables) == V
    for key in ("X_init", "X_gbp", "X_ref", "X_true"):
        assert np.asarray(r[key]).shape == (V, 4, 4), key
    for key in ("cov_gbp", "cov_ref"):
        assert np.asarray(r[key]).shape == (V, 6, 6), key
    assert len(r["F_A"]) == len(r["F_init"]) == n_rovers
    assert all(o.frame <= keyframes[-1] for o in r["observations"])
    assert len(r["observations"]) < len(r["data"].observations)    # the cut applies to the graph only
    np.testing.assert_allclose(r["X_true"][graph.index[0, 0]], np.eye(4), atol=1e-9)

    # the initialization is Phase A's frame times odometry at each keyframe
    for v_id, v in enumerate(graph.variables):
        np.testing.assert_allclose(r["X_init"][v_id], r["F_A"][v.rover] @ r["data"].odom[v.rover][v.frame],
                                   atol=1e-9)
    # the reference started from the same graph and converged; GBP ran with the cap
    assert not any("gauss_newton_reference" in w for w in warned), warned
    assert len(r["iterations"]) == len(r["history"]) == CAPPED_GBP["outer"]
    assert r["t_gbp_s"] > 0 and r["t_ref_s"] > 0

    rows = E.pose_metrics(graph, r["X_true"], r["X_init"], r["X_gbp"], r["cov_gbp"], r["X_ref"], r["cov_ref"])
    others = [row for v_id, row in enumerate(rows) if v_id != graph.index[0, 0]]
    assert all(np.isfinite(row["nees_gbp"]) and np.isfinite(row["nees_ref"]) for row in others)


@needs_session
def test_driver_writes_session(tmp_path):
    """main() writes the full result session; estimate.npz keeps overseer_viz's contract."""
    from cslam_bridge import session as sessions

    C = phase_c()
    C.main([str(RUN), "--cslam-session", str(SESSION), "--max-s", str(MAX_S), "--label", "test",
            "--out-root", str(tmp_path), "--outer", str(CAPPED_GBP["outer"]), "--inner", str(CAPPED_GBP["inner"])])

    out = (tmp_path / "latest").resolve()
    assert out.name.endswith("_gt_gbpC1_test")
    for name in ("session.yaml", "poses.csv", "ate.csv", "summary.yaml", "trajectories_indiv.png", "estimate.npz",
                 "trajectories.csv", "covariances.csv", "events.csv", "alignment.csv", "convergence.csv",
                 "errors_over_time.png", "consistency.png", "convergence.png"):
        assert (out / name).is_file(), name

    with open(out / "poses.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    n_keyframes = len(range(0, round(MAX_S * FPS), STEP))
    n_rovers = 9
    assert len(rows) == n_rovers * n_keyframes
    assert list(rows[0]) == ROW_KEYS

    summary = yaml.safe_load((out / "summary.yaml").read_text())
    assert {"poses", "ate_mean", "comparable_to_cslam", "graph", "gbp", "reference"} <= set(summary)
    assert {"gbp_c1", "gbp_phase_a", "cslam"} <= set(summary["ate_mean"])
    assert {"gbp_c1", "gbp_phase_a", "cslam"} <= set(summary["ate_mean_on_cslam_merged"])
    assert summary["cslam_merged_rovers"] == [0]        # this gt session merged only rover 0
    on_merged = summary["ate_mean_on_cslam_merged"]   # same rover set -> same odometry baseline
    assert on_merged["gbp_c1"]["odometry_oracle_frames_m"] == pytest.approx(on_merged["cslam"]["odometry_oracle_frames_m"], rel=1e-4)
    assert summary["comparable_to_cslam"] is True
    assert summary["graph"]["n_variables"] == n_rovers * n_keyframes

    manifest = sessions.read_manifest(out)
    assert manifest["backend"] == "gbp_poses"
    assert manifest["c1"]["max_s"] == MAX_S

    from gbp import results as R

    res = R.read(out)
    assert res.methods() == ["odometry", "phase_a", "gbp_c1", "reference_c1"]
    assert {m for m, _ in res.covariances} == {"gbp_c1", "reference_c1"}
    assert len(res.events) == summary["graph"]["n_sightings"]
    on_merged = summary["ate_mean_on_cslam_merged"]["gbp_c1"]
    assert R.ate(res, "gbp_c1", {0})["anchored_m"] == pytest.approx(on_merged["optimized_anchored_m"], rel=1e-6)

    npz = np.load(out / "estimate.npz")
    n = npz["cov_gbp"].shape[0]
    assert n == n_rovers and npz["cov_gbp"].shape == (n, 6, 6)
    assert npz["world_from_shared"].shape == (4, 4)
    assert len(npz["labels"]) == n
    assert int(npz["gn_steps"]) >= 1
    assert npz["factor_pairs"].reshape(-1, 2).shape[0] == len(npz["factor_frames"]) > 0
    assert len(npz["keyframes"]) == n_keyframes
    for j in range(n):
        N = len(npz[f"frames_r{j}"])
        for key in ("odom", "est", "init"):
            assert npz[f"{key}_r{j}"].shape == (N, 4, 4), f"{key}_r{j}"
        assert npz[f"x_gbp_r{j}"].shape == (n_keyframes, 4, 4)
        assert npz[f"x_ref_r{j}"].shape == (n_keyframes, 4, 4)
        assert npz[f"cov_poses_r{j}"].shape == (n_keyframes, 6, 6)
