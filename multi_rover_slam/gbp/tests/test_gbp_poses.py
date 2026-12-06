"""Tests for gbp.poses: GBP over one pose variable per keyframe (Phase C1).

Implement gbp/poses.py step by step (docs/coding_guide_c1_*.md); each step's tests run on their own:

    cd multi_rover_slam && python3 -m pytest gbp/tests/test_gbp_poses.py -q -k <section>

Sections so far: keyframes (Step 1).

``gbp.poses`` is imported as a module (``P``) so that a section's tests run as soon as its functions
exist, even while later ones are still missing.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # multi_rover_slam/

from gbp import poses as P  # noqa: E402
from gbp.data import keyframe_step, read_base_poses, read_observations  # noqa: E402

RUN_DIR = Path(__file__).resolve().parents[2] / "out" / "multi_rover_setup"
RUN_FOLDER = "26-11-17_13-49__9R__wander__60s"
RUN = RUN_DIR / RUN_FOLDER
N_ROVERS = int(RUN_FOLDER.split("__")[1].rstrip("R"))   # '9R' -> 9

needs_run = pytest.mark.skipif(not (RUN / "observations.csv").is_file(), reason=f"run {RUN_FOLDER} not found")


# ====================================================================== keyframes (Step 1)
#   python3 -m pytest gbp/tests/test_gbp_poses.py -q -k keyframes

def test_keyframes_grid_shape():
    """Starts at 0, constant spacing, nothing past the end; include_last adds the last frame exactly once."""
    frames = P.keyframe_grid(100, 12)
    np.testing.assert_array_equal(frames, np.arange(0, 100, 12))   # 0, 12, ..., 96
    assert frames.dtype.kind == "i"
    assert len(frames) == int(np.ceil(100 / 12))

    with_last = P.keyframe_grid(100, 12, include_last=True)
    np.testing.assert_array_equal(with_last, np.append(np.arange(0, 100, 12), 99))

    already_on_grid = P.keyframe_grid(97, 12, include_last=True)   # 96 = 97 - 1 is on the grid
    np.testing.assert_array_equal(already_on_grid, np.arange(0, 97, 12))

    with pytest.raises(ValueError):
        P.keyframe_grid(100, 0)
    with pytest.raises(ValueError):
        P.keyframe_grid(0, 12)


def test_keyframes_index_roundtrip_and_off_grid():
    """frame -> k is exact on the grid and refuses everything else (no silent rounding)."""
    frames = P.keyframe_grid(100, 12)
    for k, f in enumerate(frames):
        assert P.keyframe_index(frames, int(f)) == k
        assert isinstance(P.keyframe_index(frames, int(f)), int)
    for off_grid in (5, 13, 97, 120):                # between keyframes, and past the last one
        with pytest.raises(ValueError):
            P.keyframe_index(frames, off_grid)


def test_keyframes_last_index():
    """Every frame maps to the keyframe at or before it; frames on a keyframe map to that keyframe."""
    frames = P.keyframe_grid(50, 12)                 # 0, 12, 24, 36, 48
    query = np.arange(50)
    np.testing.assert_array_equal(P.last_keyframe_index(frames, query), query // 12)

    frames = P.keyframe_grid(50, 12, include_last=True)   # 0, 12, 24, 36, 48, 49
    k = P.last_keyframe_index(frames, np.array([47, 48, 49]))
    np.testing.assert_array_equal(k, [3, 4, 5])


@needs_run
def test_keyframes_every_sighting_on_grid():
    """The property C1 rests on: every kept sighting is at a keyframe, so it links two existing poses."""
    base = read_base_poses(RUN, N_ROVERS)
    n_frames = {len(b) for b in base}
    assert len(n_frames) == 1, f"rovers have different frame counts: {n_frames}"

    frames = P.keyframe_grid(n_frames.pop(), keyframe_step(1.0, 12.5))
    observations = read_observations(RUN, every_s=1.0, fps=12.5)
    assert observations, "no sightings kept"
    for o in observations:
        P.keyframe_index(frames, o.frame)            # raises if the sighting is off the grid
