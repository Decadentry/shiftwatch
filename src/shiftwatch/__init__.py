"""shiftwatch: distribution-shift detection for monitoring medical AI after deployment.

Research and education use only; not a medical device.
"""

from .detectors import METHODS, ShiftResult, c2st_test, mmd_test, muks_test, run_test
from .monitor import Monitor
from .power import detection_rate, min_detectable_n, power_curve, wilson_interval
from .simulate import IMAGE_SHIFTS, degrade_images, flip_binary, subgroup_sample
from .subgroups import subgroup_table

__version__ = "1.0.0"

__all__ = ["IMAGE_SHIFTS", "METHODS", "Monitor", "ShiftResult", "__version__", "c2st_test",
           "degrade_images", "detection_rate", "flip_binary", "min_detectable_n", "mmd_test",
           "muks_test", "power_curve", "run_test", "subgroup_sample", "subgroup_table",
           "wilson_interval"]
