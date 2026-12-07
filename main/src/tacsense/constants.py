"""V4 fixed temporal contract constants."""
V4_SAMPLE_RATE_HZ = 30.0
V4_FRAME_PERIOD_S = 1.0 / V4_SAMPLE_RATE_HZ
V4_WINDOW_FRAMES = 25
V4_HISTORY_SECONDS = V4_WINDOW_FRAMES / V4_SAMPLE_RATE_HZ
V4_SOURCE_TYPES = ("rigid", "multi_box", "multi_sphere", "mujoco_flex_fem_like")
