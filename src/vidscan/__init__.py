"""vidscan — ojos locales para agentes: objetos, trayectorias, movimiento y texto en video."""

from .core import (
    COCO,
    CACHE,
    HOME_DIR,
    MODEL_PATH,
    OUT_ROOT,
    Tracker,
    detect,
    ensure,
    ensure_model,
    harvest,
    hhmmss,
    load_model,
    parse_range,
    probe,
    resolve,
    run,
    sample,
    selftest,
)

__version__ = "0.1.0"
__all__ = [
    "__version__", "COCO", "CACHE", "HOME_DIR", "MODEL_PATH", "OUT_ROOT", "Tracker",
    "detect", "ensure", "ensure_model", "harvest", "hhmmss", "load_model", "parse_range",
    "probe", "resolve", "run", "sample", "selftest",
]
