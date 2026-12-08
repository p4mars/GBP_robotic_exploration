#!/usr/bin/env python3
"""N5: sweep covariance-pass methods over a saved converged GBP state (no Gauss-Newton rerun).

Usage (from multi_rover_slam/):
    python3 tools/gbp_phase_c.py <run> --cslam-session ... --bias-mode variable --save-state --label n5-base
    python3 tools/gbp_n5.py <run>/gbp/<session>/state.pkl                      # alpha grid + degree + ci
    python3 tools/gbp_n5.py <state.pkl> --alpha-grid 0.5,0.4 --no-degree --no-ci

For every setting: pose NEES at the ground truth (GBP means, pass covariances), the covariance ratio
against the reference (gbp.consistency.covariance_ratio) and the shift of the pass's belief means.
Rows "gbp" (no pass) and "ref" are the baselines.

Outputs next to the state: n5_sweep.csv, n5_summary.yaml, n5_sweep.png.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # multi_rover_slam/

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from gbp.consistency import (  # noqa: E402
    CHI2_95, covariance_ratio, pose_consistency, summarize_consistency, summarize_covariance_ratio,
)
from gbp.n5 import covariance_pass, load_state  # noqa: E402
from gbp_phase_a import write_rows  # noqa: E402   tools/ is on sys.path when run as a script

DEFAULT_GRID = "1.0,0.7,0.5,0.4,0.3,0.2,0.1"


def score(state: dict, name: str, cov: np.ndarray, extra: dict | None = None) -> dict:
    """One row of n5_sweep.csv: NEES (GBP means with cov) and covariance ratio against the reference."""
    graph = state["graph"]
    rows = pose_consistency(graph, state["X_true"], {"m": (state["X_gbp"], cov)})
    s = summarize_consistency([], [], rows, ["m"])["poses"]["m"]
    r = summarize_covariance_ratio(covariance_ratio(cov, state["cov_ref"], {graph.index[0, 0]}))
    return {"setting": name, **(extra or {}), **{k: float(v) for k, v in s.items()},
            **{k: float(v) for k, v in r.items()}}


def run(state_path: Path, alphas: list[float], degree: bool, ci: bool, inner: int | None, tol: float | None) -> list[dict]:
    state = load_state(state_path)
    inner = inner or state.get("inner", 2000)
    tol = tol or state.get("tol", 1e-8)
    rows = [score(state, "ref", state["cov_ref"], {"method": "ref"}),
            score(state, "gbp", state["cov_gbp"], {"method": "gbp"})]
    settings = [("alpha", a) for a in alphas] + ([("degree", 1.0)] if degree else []) + ([("ci", 1.0)] if ci else [])
    for method, a in settings:
        t0 = time.perf_counter()
        cp = covariance_pass(state["graph"], method, a, inner=inner, tol=tol)
        name = f"alpha={a:g}" if method == "alpha" else method
        row = score(state, name, cp["cov"], {
            "method": method, "alpha": a if method == "alpha" else float("nan"),
            "rounds": cp["rounds"], "converged": cp["converged"], "runtime_s": time.perf_counter() - t0,
            "shift_trans_m_max": float(cp["shift_trans_m"].max()),
            "shift_trans_m_mean": float(cp["shift_trans_m"].mean()),
            "shift_rot_deg_max": float(cp["shift_rot_deg"].max()),
            "weight_min": float(min(cp["weights"])), "weight_max": float(max(cp["weights"])),
        })
        print(f"{name:>10}: NEES {row['nees_mean']:.2f} (inside {row['nees_inside95']:.2f}), "
              f"ratio mean/min med {row['ratio_mean_median']:.2f}/{row['ratio_min_median']:.2f}, "
              f"min≥1 {row['frac_min_ge_1']:.2f}, shift {row['shift_trans_m_max']:.2e} m, "
              f"{cp['rounds']} rounds, {row['runtime_s']:.1f} s", flush=True)
        rows.append(row)
    return rows


def plot(rows: list[dict], path: Path, title: str) -> None:
    """NEES and covariance ratio over α, with degree / ci / gbp / ref as horizontal lines."""
    alpha_rows = sorted([r for r in rows if r["method"] == "alpha"], key=lambda r: r["alpha"])
    others = {r["setting"]: r for r in rows if r["method"] != "alpha"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    a = [r["alpha"] for r in alpha_rows]
    ax1.plot(a, [r["nees_mean"] for r in alpha_rows], "o-", label="alpha: mean NEES")
    ax1.axhspan(6 - 1.96 * np.sqrt(12 / max(1, alpha_rows[0]["n"] if alpha_rows else 1)),
                6 + 1.96 * np.sqrt(12 / max(1, alpha_rows[0]["n"] if alpha_rows else 1)),
                color="0.85", label="χ²₆ mean, 95 % band")
    ax1.axhline(CHI2_95[6], color="0.6", ls=":", lw=1)
    ax2.plot(a, [r["ratio_mean_median"] for r in alpha_rows], "o-", label="alpha: median ratio_mean")
    ax2.plot(a, [r["ratio_min_median"] for r in alpha_rows], "s--", label="alpha: median ratio_min")
    ax2.plot(a, [r["frac_min_ge_1"] for r in alpha_rows], "^:", label="alpha: frac ratio_min ≥ 1")
    styles = {"ref": "k", "gbp": "tab:red", "degree": "tab:green", "ci": "tab:purple"}
    for name, r in others.items():
        ax1.axhline(r["nees_mean"], color=styles.get(name, "0.5"), ls="--", lw=1, label=f"{name}: {r['nees_mean']:.1f}")
        if name != "ref":
            ax2.axhline(r["ratio_mean_median"], color=styles.get(name, "0.5"), ls="--", lw=1,
                        label=f"{name}: median ratio_mean {r['ratio_mean_median']:.2f}")
    ax2.axhline(1.0, color="k", lw=0.8)
    ax1.set_xlabel("α"); ax1.set_ylabel("mean pose NEES"); ax1.set_yscale("log"); ax1.legend(fontsize=7)
    ax2.set_xlabel("α"); ax2.set_ylabel("Σ_ref⁻¹ Σ_gbp eigenvalues"); ax2.set_yscale("log"); ax2.legend(fontsize=7)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("state", type=Path, help="state.pkl from gbp_phase_c.py --save-state")
    parser.add_argument("--alpha-grid", default=DEFAULT_GRID, help="comma-separated α values ('' = none)")
    parser.add_argument("--no-degree", action="store_true")
    parser.add_argument("--no-ci", action="store_true")
    parser.add_argument("--inner", type=int, default=None, help="max rounds per pass (default: the run's)")
    parser.add_argument("--tol", type=float, default=None, help="pass tolerance (default: the run's)")
    parser.add_argument("--tag", default="", help="suffix for the output files")
    args = parser.parse_args(argv)

    alphas = [float(a) for a in args.alpha_grid.split(",") if a.strip()]
    rows = run(args.state, alphas, not args.no_degree, not args.no_ci, args.inner, args.tol)
    out = args.state.parent
    tag = f"_{args.tag}" if args.tag else ""
    keys = list(dict.fromkeys(k for r in rows for k in r))
    write_rows([{k: r.get(k, "") for k in keys} for r in rows], out / f"n5_sweep{tag}.csv")
    (out / f"n5_summary{tag}.yaml").write_text(yaml.safe_dump(rows, sort_keys=False))
    plot(rows, out / f"n5_sweep{tag}.png", f"{out.parent.parent.name} / {out.name}")
    print(f"wrote {out}/n5_sweep{tag}.csv, .yaml, .png")


if __name__ == "__main__":
    sys.path.append(str(Path(__file__).resolve().parent))
    main()
