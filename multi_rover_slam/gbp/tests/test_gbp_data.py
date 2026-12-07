"""Checks for gbp/data.py on a recorded run.

Run all tests:      cd multi_rover_slam && python3 -m pytest gbp/tests -q
Or as a script:     cd multi_rover_slam && python3 gbp/tests/test_gbp_data.py   (prints a short summary)
"""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # multi_rover_slam/

from cslam_bridge.run_data import load_run  # noqa: E402
from cslam_bridge.odometry import drifted_odometry  # noqa: E402
from multi_rover_setup.cameras import matrix_to_quat_xyzw, project_points  # noqa: E402
from gbp import data as D  # noqa: E402  (module import: tests of not-yet-written functions fail alone)
from gbp.data import TARGET_OFFSET_M, read_base_poses, read_observations, target_offset  # noqa: E402


RUN_DIR = Path(__file__).resolve().parents[2] / "out" / "multi_rover_setup"
RUN_FOLDER = "26-11-17_13-49__9R__wander__60s"
RUN = RUN_DIR / RUN_FOLDER
N_ROVERS = int(RUN_FOLDER.split("__")[1].rstrip("R"))   # '9R' -> 9 (also works for 12R)
STEP = round(1.0 * 12.5)                                 # read_observations defaults: every_s * fps

pytestmark = pytest.mark.skipif(not (RUN / "observations.csv").is_file(), reason=f"run {RUN_FOLDER} not found")


# ---------------------------------------------------------------- helpers

def rover_index(name: str) -> int:
    """'rover_3__front' or 'rover_3' -> 3"""
    return int(name.split("__", 1)[0].rsplit("_", 1)[1])


def true_observations() -> dict[tuple[int, int, int], np.ndarray]:
    """(frame, observer, target) -> noise-free (u, v, range) straight from observations.csv."""
    out = {}
    with open(RUN / "observations.csv", newline="") as f:
        for row in csv.DictReader(f):
            key = (int(row["frame"]), rover_index(row["observer"]), rover_index(row["target"]))
            out[key] = np.array([float(row["u"]), float(row["v"]), float(row["range_m"])])
    return out


def project(K: np.ndarray, cam_pose: np.ndarray, point_w: np.ndarray) -> np.ndarray:
    """World point -> (u, v, range) as seen by a camera (ROS optical frame: z forward, x right, y down).

    This is the measurement function h(x_i, x_j) your observation factor will need.
    """
    R, t = cam_pose[:3, :3], cam_pose[:3, 3]
    p_cam = R.T @ (point_w - t)                   # world -> camera frame
    u = K[0, 0] * p_cam[0] / p_cam[2] + K[0, 2]   # pinhole projection
    v = K[1, 1] * p_cam[1] / p_cam[2] + K[1, 2]
    return np.array([u, v, np.linalg.norm(p_cam)])


# ---------------------------------------------------------------- fixtures (loaded once per test session)

@pytest.fixture(scope="module")
def base_poses():
    return read_base_poses(RUN, N_ROVERS)


@pytest.fixture(scope="module")
def streams():
    return load_run(RUN)


@pytest.fixture(scope="module")
def observations():
    return read_observations(RUN)


@pytest.fixture(scope="module")
def truth():
    return true_observations()


# ---------------------------------------------------------------- read_base_poses


def test_base_poses_are_valid_transforms(base_poses):
    for poses in base_poses:
        R = poses[:, :3, :3]
        # rotation matrices: R^T R = I and det(R) = +1
        np.testing.assert_allclose(np.einsum("nji,njk->nik", R, R), np.broadcast_to(np.eye(3), R.shape), atol=1e-6)
        np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-6)
        # bottom row is always 0 0 0 1
        np.testing.assert_array_equal(poses[:, 3, :], np.broadcast_to([0, 0, 0, 1], (len(poses), 4)))


def test_base_poses_match_csv(base_poses):
    """First rover_0 row of trajectories.csv ends up at base_poses[0][0]."""
    with open(RUN / "trajectories.csv", newline="") as f:
        first = next(r for r in csv.DictReader(f) if r["rover"] == "rover_0" and r["frame"] == "0")
    np.testing.assert_allclose(base_poses[0][0, :3, 3], [float(first[k]) for k in ("x", "y", "z")], atol=1e-6)


def test_base_and_camera_frames_line_up(base_poses, streams):
    """Same frame index = same moment: the camera sits close to its own rover's base in every frame."""
    for i, stream in enumerate(streams):
        n = min(len(stream), len(base_poses[i]))
        dist = np.linalg.norm(stream.poses[:n, :3, 3] - base_poses[i][:n, :3, 3], axis=1)
        assert dist.max() < 1.0, f"rover {i}: camera {dist.max():.2f} m from base -> frames misaligned?"
        assert dist.std() < 0.05, f"rover {i}: camera-base distance varies by {dist.std():.3f} m"


# ---------------------------------------------------------------- read_observations

def test_observations_not_empty(observations):
    assert len(observations) > 0


def test_observation_fields(observations):
    for obs in observations:
        assert isinstance(obs.frame, int), "frame should be an int, not the CSV string"
        assert 0 <= obs.observer < N_ROVERS and 0 <= obs.target < N_ROVERS
        assert obs.observer != obs.target
        assert obs.frame % STEP == 0
        assert obs.z.shape == (3,) and obs.z.dtype == float
        assert obs.sigma.shape == (3,) and (obs.sigma > 0).all()


def test_only_visible_rows_are_kept(observations, truth):
    visible = set()
    with open(RUN / "observations.csv", newline="") as f:
        for row in csv.DictReader(f):
            if row["visible"] == "1":
                visible.add((int(row["frame"]), rover_index(row["observer"]), rover_index(row["target"])))
    for obs in observations:
        assert (obs.frame, obs.observer, obs.target) in visible


def test_noise_matches_sigma(observations, truth):
    """Noise divided by its sigma should look like N(0, 1): mean ~0, std ~1, per column (u, v, range)."""
    normalized = np.array([(o.z - truth[(o.frame, o.observer, o.target)]) / o.sigma for o in observations])
    assert np.abs(normalized.mean(axis=0)).max() < 0.2, f"noise is biased: mean {normalized.mean(axis=0)}"
    assert np.all((normalized.std(axis=0) > 0.8) & (normalized.std(axis=0) < 1.2)), f"std {normalized.std(axis=0)}"


def test_noise_differs_between_observations(observations, truth):
    """Catches a random generator re-created inside the loop: then every observation gets the same noise."""
    noise = np.array([o.z - truth[(o.frame, o.observer, o.target)] for o in observations])
    assert len(np.unique(noise[:, 0].round(6))) > 0.9 * len(noise)


def test_seed_is_reproducible():
    a, b, c = read_observations(RUN, seed=0), read_observations(RUN, seed=0), read_observations(RUN, seed=1)
    np.testing.assert_array_equal(np.array([o.z for o in a]), np.array([o.z for o in b]))
    assert not np.array_equal(np.array([o.z for o in a]), np.array([o.z for o in c]))


# ---------------------------------------------------------------- keyframe_step (C1 Step 1)
#   python3 -m pytest gbp/tests/test_gbp_data.py -q -k keyframes

def test_keyframes_step_matches_observation_filter():
    """One definition of the step for the observation filter and the keyframe grid.

    Python rounds halves to even: 12.5 -> 12, not 13. read_observations used round(every_s * fps) inline,
    keyframe_step must give exactly the same number.
    """
    assert D.keyframe_step(1.0, 12.5) == 12 == STEP
    assert D.keyframe_step(2.0, 12.5) == 25
    assert D.keyframe_step(0.5, 12.5) == round(0.5 * 12.5)
    with pytest.raises(ValueError):
        D.keyframe_step(0.01, 12.5)          # less than one frame period -> step 0


# ---------------------------------------------------------------- measurement model (what the GBP factor will use)

def test_projection_reproduces_csv(base_poses, streams, truth, observations):
    """Projecting rover j's target point (base + 0.2 m up) into rover i's camera gives the CSV's (u, v, range)."""
    errors = []
    for o in observations:
        point_w = base_poses[o.target][o.frame, :3, 3] + np.array([0.0, 0.0, TARGET_OFFSET_M])
        predicted = project(streams[o.observer].K, streams[o.observer].poses[o.frame], point_w)
        errors.append(predicted - truth[(o.frame, o.observer, o.target)])
    errors = np.abs(np.array(errors))
    assert np.median(errors[:, :2]) < 0.1, "pixel mismatch: check frames, camera convention or the offset"
    assert np.median(errors[:, 2]) < 0.002, "range mismatch"


def test_target_offset_from_camera_pose(base_poses, streams, truth, observations):
    """With camera poses as the only variables, the target point is cam_j @ offset_j. Check that is close enough."""
    offsets = [target_offset(s.poses[: len(b)], b[: len(s.poses)]) for s, b in zip(streams, base_poses)]
    px_errors = []
    for o in observations:
        point_w = (streams[o.target].poses[o.frame] @ np.append(offsets[o.target], 1.0))[:3]
        predicted = project(streams[o.observer].K, streams[o.observer].poses[o.frame], point_w)
        px_errors.append(np.abs(predicted[:2] - truth[(o.frame, o.observer, o.target)][:2]))
    median_px = float(np.median(px_errors))
    print(f"target_offset model: median pixel error {median_px:.2f} px")
    assert median_px < 2.0, f"offset model error {median_px:.2f} px is as large as the simulated noise"


def test_project_points_reproduces_csv_pixels(base_poses, streams):
    """Pick 20 random visible observations and re-project them with the simulator's own projection function.

    sigma_px=0 switches off the artificial pixel noise, so obs.z[:2] is exactly the (u, v) from observations.csv.
    """
    observations = read_observations(RUN, sigma_px=0.0)
    picks = np.random.default_rng(0).choice(len(observations), size=min(20, len(observations)), replace=False)

    for idx in picks:
        o = observations[idx]
        cam = streams[o.observer].poses[o.frame]                                                # observer camera (4,4)
        point_w = base_poses[o.target][o.frame, :3, 3] + np.array([0.0, 0.0, TARGET_OFFSET_M])  # target point
        uv, depth = project_points(streams[o.observer].K, cam[:3, 3], matrix_to_quat_xyzw(cam[:3, :3]), point_w)

        assert depth[0] > 0, f"target behind the camera: frame {o.frame}, rover {o.observer} -> {o.target}"
        err = np.abs(uv[0] - o.z[:2])
        assert err.max() < 0.1, (
            f"frame {o.frame}, rover {o.observer} -> {o.target}: "
            f"projected {uv[0].round(2)}, csv {o.z[:2].round(2)}, error {err.round(3)} px"
        )


def test_odometry_has_one_pose_per_camera_frame(streams):
    """Odometry must have exactly one pose per camera frame, so frame k means the same moment in both."""
    for i, stream in enumerate(streams):
        odom = drifted_odometry(stream.poses, trans_sigma=0.05, seed=i)
        assert len(stream.poses) == len(odom), f"rover {i}: {len(stream.poses)} camera poses vs {len(odom)} odom poses"
        np.testing.assert_allclose(odom[0], np.eye(4), atol=1e-12)  # odometry starts at the origin of its own frame

# ---------------------------------------------------------------- run as a script

if __name__ == "__main__":
    poses = read_base_poses(RUN, N_ROVERS)
    obs = read_observations(RUN)
    print(f"run: {RUN_FOLDER}")
    print(f"base poses: {len(poses)} rovers x {poses[0].shape}")
    print(f"observations: {len(obs)}, first: {obs[0]}")
    sys.exit(pytest.main([__file__, "-q"]))

if __name__ == "__main__":

    run_folder = "26-11-17_13-49__9R__wander__60s"

    read_observations(
        run_dir = RUN_DIR / run_folder,
        # n_rovers = int(run_folder.split("__")[1][0])
    )

# ---------------------------------------------------------------- marker (consistency track N3)

def test_marker_body_offset_is_constant_in_camera(base_poses, streams):
    """A body-fixed marker stays put in the rover's own camera frame (camera rigid on the root);
    the recorder's world-z target does not (it moves with pitch and roll)."""
    for s, b in zip(streams, base_poses):
        body = D.target_points_in_camera(s.poses, b, "body")
        world = D.target_points_in_camera(s.poses, b, "world")
        assert np.abs(body - np.median(body, axis=0)).max() < 1e-4             # < 0.1 mm
        assert np.abs(world - np.median(world, axis=0)).max() > 5e-3            # several cm on this terrain
        np.testing.assert_allclose(D.target_offset(s.poses, b, "world"), target_offset(s.poses, b), atol=1e-12)


def test_marker_world_reproduces_csv_targets(base_poses, streams, truth):
    """target_points(world) + project_target give back the recorder's exact (u, v, range)."""
    pts = [D.target_points(b, "world") for b in base_poses]
    errors = []
    for (frame, i, j), z in list(truth.items())[::50]:
        if not np.all(np.isfinite(z)):
            continue
        pred = D.project_target(streams[i].poses[frame], streams[i].K, pts[j][frame])
        if pred is not None and z[2] > 0.5:
            errors.append(np.abs(pred - z))
    errors = np.array(errors)
    assert len(errors) > 20
    assert np.median(errors[:, :2]) < 0.1 and np.median(errors[:, 2]) < 2e-3    # csv rounding: 0.1 px, 1 mm


def test_marker_body_load_is_exact_and_keeps_noise():
    """load(marker="body"): with zero noise, sightings equal the projection of the body marker and the
    constant offset o_j explains them to within numerical precision; with noise, the same standard-normal
    draws as marker="world" (row for row), so only the exact part and the range-dependent sigma change."""
    kw = dict(every_s=1.0, seed=0)
    exact = D.load(RUN, marker="body", sigma_px=0.0, range_rel=0.0, range_abs=0.0, **kw)
    for o in exact.observations[::25]:
        X_i, X_j = exact.streams[o.observer].poses[o.frame], exact.streams[o.target].poses[o.frame]
        point_w = (X_j @ np.append(exact.offsets[o.target], 1.0))[:3]
        np.testing.assert_allclose(D.project_target(X_i, exact.streams[o.observer].K, point_w), o.z, atol=1e-3)

    body, world = D.load(RUN, marker="body", **kw), D.load(RUN, marker="world", **kw)
    exact_world = D.load(RUN, marker="world", sigma_px=0.0, range_rel=0.0, range_abs=0.0, **kw)
    assert len(body.observations) == len(exact.observations)
    if len(body.observations) == len(world.observations):      # no row dropped as behind the camera
        for b, e, w, ew in list(zip(body.observations, exact.observations, world.observations,
                                    exact_world.observations))[::25]:
            # the same standard-normal draws, scaled by each row's sigma (the range sigma depends on the range)
            np.testing.assert_allclose((b.z - e.z) / b.sigma, (w.z - ew.z) / w.sigma, atol=1e-6)


def test_marker_rejects_unknown():
    with pytest.raises(ValueError):
        D.target_points(np.eye(4)[None], "nose")
