"""The shared look of every figure and video, read from ``style.json`` next to this file.

Rovers are told apart by colour (:func:`rover_color`), methods by line style (:func:`method_style`):
GBP dotted, SLAM dashed, the GBP reference solid, all in the rover colour; odometry grey dashed and
ground truth a fine dark-grey line (:func:`line`). Plots without a rover dimension (NEES, convergence)
use the method's own ``color``. :data:`HIGHLIGHT` marks loop closures and inconsistent beliefs.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

STYLE_FILE = Path(__file__).with_name("style.json")


@lru_cache(maxsize=1)
def _style() -> dict:
    return json.loads(STYLE_FILE.read_text())


def _linestyle(value):
    """JSON linestyle → matplotlib: names stay, ``[offset, [on, off, ...]]`` becomes a dash tuple."""
    if isinstance(value, list):
        offset, dashes = value
        return (offset, tuple(dashes))
    return value


def rover_color(index: int) -> str:
    """Colour of rover ``index`` (cycled beyond the palette)."""
    palette = _style()["rovers"]
    return palette[index % len(palette)]


def rover_colors(n: int) -> list[tuple[float, float, float, float]]:
    """RGBA colours of rovers ``0 .. n-1``."""
    from matplotlib.colors import to_rgba

    return [to_rgba(rover_color(i)) for i in range(n)]


def method_style(method: str) -> dict:
    """``label``, ``linestyle``, ``color``, ``marker`` (and ``grey``) of a method id such as ``gbp_c1``."""
    style = dict(_style()["methods"].get(method, {"label": method, "linestyle": "-", "color": "#57606a",
                                                    "marker": "o"}))
    style["linestyle"] = _linestyle(style["linestyle"])
    return style


def method_label(method: str) -> str:
    return method_style(method)["label"]


def line(kind: str) -> dict:
    """Style of a fixed line kind: ``ground_truth``, ``odometry`` or ``estimate`` (width only)."""
    style = dict(_style()["lines"][kind])
    if "linestyle" in style:
        style["linestyle"] = _linestyle(style["linestyle"])
    return style


def factor_graph() -> dict:
    style = dict(_style()["factor_graph"])
    style["linestyle"] = _linestyle(style["linestyle"])
    return style


def observation() -> dict:
    """Widths and opacities of the overseer's per-frame "sees rover" lines."""
    return dict(_style()["observation"])


def rc() -> dict:
    """matplotlib rcParams of the static figures."""
    return dict(_style()["figure"]["rc"])


def dpi() -> int:
    return int(_style()["figure"]["dpi"])


HIGHLIGHT: str = _style()["highlight"]
