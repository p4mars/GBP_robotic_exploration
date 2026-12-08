"""Tests for gbp.n5 (covariance pass) and tools/gbp_n5.py.

    cd multi_rover_slam && python3 -m pytest gbp/tests/test_gbp_n5.py -q
"""

import copy
import importlib
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gbp import n5  # noqa: E402
from gbp.consistency import covariance_ratio, summarize_covariance_ratio  # noqa: E402
from gbp.poses import run_gbp  # noqa: E402
from gbp.reference import gauss_newton_reference  # noqa: E402
from test_gbp_poses import biased_scene  # noqa: E402

RUN6 = ROOT / "out" / "multi_rover_setup" / "26-11-17_11-41__6R__wander__30s"
SESSION6 = RUN6 / "slam" / "26-11-17_11-49_gt"


@pytest.fixture(scope="module")
def converged():
    """biased_scene solved by GBP (schedule local) and by the reference."""
    _, graph, _ = biased_scene()
    ref_graph = copy.deepcopy(graph)
    X = np.array(run_gbp(graph, schedule="local", tol=1e-12))
    X_ref, cov_ref = gauss_newton_reference(ref_graph)
    cov_gbp = np.array([v.belief.cov() for v in graph.variables])
    return graph, X, np.array(X_ref), np.asarray(cov_ref), cov_gbp


def test_pass_none_reproduces_converged(converged):
    graph, _, _, _, cov_gbp = converged
    cp = n5.covariance_pass(graph, "none", tol=1e-12)
    np.testing.assert_allclose(cp["cov"], cov_gbp, rtol=1e-8, atol=1e-14)
    assert cp["shift_trans_m"].max() < 1e-9 and cp["converged"]


def test_pass_does_not_touch_graph(converged):
    graph, _, _, _, cov_gbp = converged
    n5.covariance_pass(graph, "alpha", 0.3, tol=1e-12)
    np.testing.assert_allclose([v.belief.cov() for v in graph.variables], cov_gbp)
    assert graph.cross_weight is None


def test_gbp_is_overconfident_and_ci_is_not(converged):
    """The loopy scene makes plain GBP overconfident against the exact marginals; CI is not."""
    graph, _, _, cov_ref, cov_gbp = converged
    gauge = {graph.index[0, 0]}
    plain = summarize_covariance_ratio(covariance_ratio(cov_gbp, cov_ref, gauge))
    ci = summarize_covariance_ratio(covariance_ratio(n5.covariance_pass(graph, "ci", tol=1e-12)["cov"], cov_ref, gauge))
    assert plain["ratio_min_median"] < 1.0, plain
    assert ci["frac_min_ge_1"] >= 0.95, ci
    assert ci["ratio_mean_median"] > plain["ratio_mean_median"]


def test_state_round_trip(tmp_path, converged):
    graph, X, X_ref, cov_ref, cov_gbp = converged
    n5.save_state(tmp_path / "state.pkl", graph=graph, X_gbp=X, cov_gbp=cov_gbp, X_ref=X_ref, cov_ref=cov_ref,
                  X_true=X_ref)
    s = n5.load_state(tmp_path / "state.pkl")
    np.testing.assert_array_equal(s["cov_gbp"], cov_gbp)
    cp = n5.covariance_pass(s["graph"], "none", tol=1e-12)
    np.testing.assert_allclose(cp["cov"], cov_gbp, rtol=1e-8, atol=1e-14)


def test_sweep_tool(tmp_path, converged):
    graph, X, X_ref, cov_ref, cov_gbp = converged
    n5.save_state(tmp_path / "state.pkl", graph=graph, X_gbp=X, cov_gbp=cov_gbp, X_ref=X_ref, cov_ref=cov_ref,
                  X_true=X_ref, inner=2000, tol=1e-12)
    importlib.import_module("gbp_n5").main([str(tmp_path / "state.pkl"), "--alpha-grid", "1,0.5"])
    rows = yaml.safe_load((tmp_path / "n5_summary.yaml").read_text())
    assert [r["setting"] for r in rows] == ["ref", "gbp", "alpha=1", "alpha=0.5", "degree", "ci"]
    assert (tmp_path / "n5_sweep.csv").is_file() and (tmp_path / "n5_sweep.png").is_file()


@pytest.mark.skipif(not (SESSION6 / "logs").is_dir(), reason="6R wander run or its gt session missing")
def test_driver_save_state_and_cov_pass(tmp_path):
    phase_c = importlib.import_module("gbp_phase_c")
    phase_c.main([str(RUN6), "--cslam-session", str(SESSION6), "--bias-mode", "variable", "--max-s", "10",
                  "--save-state", "--cov-method", "alpha", "--cov-alpha", "0.5", "--diagnose",
                  "--out-root", str(tmp_path), "--label", "n5"])
    (out,) = [p for p in tmp_path.iterdir() if p.is_dir() and not p.is_symlink()]
    assert (out / "state.pkl").is_file()
    summary = yaml.safe_load((out / "summary.yaml").read_text())
    assert summary["cov_pass"]["method"] == "alpha"
    assert {"gbp", "gbp_cov"} <= set(summary["consistency"]["cov_ratio"])
    assert summary["consistency"]["cov_ratio"]["gbp_cov"]["ratio_mean_median"] > \
        summary["consistency"]["cov_ratio"]["gbp"]["ratio_mean_median"]
