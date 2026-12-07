"""Top view through the overseer camera: terrain wireframe plus data overlays drawn with matplotlib.

Isaac-free and ROS-free. Reads a ``multi_rover_setup`` run folder (overseer poses, trajectories,
observations, ``terrain.npz``), a cslam session and the CSV results of a GBP session; see
``tools/overseer_view.py``.
"""

from .data import RunData
from .render import BACKGROUNDS, OVERLAYS, OverseerFigure, latest_gbp_session, make_layers, output_stem, render_video

__all__ = ("BACKGROUNDS", "OVERLAYS", "OverseerFigure", "RunData", "latest_gbp_session", "make_layers", "output_stem",
           "render_video")
