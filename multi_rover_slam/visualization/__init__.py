"""All figures and videos of the multi-rover SLAM experiments, with one shared look (``style.json``).

- :mod:`.style`         colours per rover, line styles per method, figure settings
- :mod:`.overseer`      top view through the overseer camera (video and stills), ``tools/overseer_view.py``
- :mod:`.trajectories`  per-rover and combined trajectory figures, loop-closure image pairs
- :mod:`.gbp_plots`     per-session GBP figures: errors over time, consistency, convergence

Metrics live with the data: ``cslam_bridge.evaluate`` (ATE, RPE) and ``gbp.results`` (common CSV results).
"""
