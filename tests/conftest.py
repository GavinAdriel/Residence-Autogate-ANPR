"""Shared pytest configuration for the ANPR Autogate System test suite.

Registers a Hypothesis settings profile that runs a minimum of 100 examples,
per the design's property-based testing strategy (each of the 33 correctness
properties runs at least 100 generated iterations). The profile is loaded
automatically when Hypothesis is installed; the import is guarded so the test
session still collects before dependencies are installed.
"""

from __future__ import annotations

# Windows DLL load order (mirrors anpr.main.main): onnxruntime must initialise
# its native DLLs before Qt (loaded by pytest-qt) or it fails with "DLL
# initialization routine failed". Guarded so collection works pre-install.
try:
    import onnxruntime  # noqa: F401
except ImportError:  # pragma: no cover - before deps are installed
    pass

try:
    from hypothesis import HealthCheck, settings

    # Minimum 100 examples for every property-based test (design requirement).
    settings.register_profile(
        "anpr",
        max_examples=100,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    settings.load_profile("anpr")
except ModuleNotFoundError:  # pragma: no cover - before deps are installed
    pass
