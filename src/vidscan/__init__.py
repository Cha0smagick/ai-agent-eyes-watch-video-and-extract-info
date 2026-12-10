"""vidscan — local, zero-token video perception for AI agents.

Made by and for Globalcorp Company.
"""

from .core import (
    ACTIVITY_CONF,
    COCO,
    CUT_CORR,
    CUT_HIST,
    DET_CONF,
    DOWNLOAD_CACHE,
    HOME_DIR,
    MODEL_PATH,
    OUT_ROOT,
    Tracker,
    VidscanError,
    __version__,
    activity,
    cut_signals,
    dense_windows,
    detect,
    ensure,
    ensure_model,
    harvest,
    hhmmss,
    load_model,
    ocr_text,
    parse_range,
    perceive,
    probe,
    resolve,
    run,
    sample,
    selftest,
    summarize,
)

__all__ = [
    "__version__", "ACTIVITY_CONF", "COCO", "CUT_CORR", "CUT_HIST", "DET_CONF",
    "DOWNLOAD_CACHE", "HOME_DIR", "MODEL_PATH", "OUT_ROOT", "Tracker", "VidscanError",
    "activity", "cut_signals", "dense_windows", "detect", "ensure", "ensure_model",
    "harvest", "hhmmss", "load_model", "ocr_text", "parse_range", "perceive", "probe",
    "resolve", "run", "sample", "selftest", "summarize",
]
