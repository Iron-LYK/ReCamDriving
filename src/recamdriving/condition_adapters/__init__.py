"""Adapters that normalize renderer outputs into ReCamDriving conditions."""

from __future__ import annotations

from typing import Any

__all__ = [
    "AmbiguousFrameError",
    "GaussianStormAdapterError",
    "GaussianStormMetadataError",
    "ManifestError",
    "MissingFrameError",
    "build_condition_video",
    "validate_condition_metadata_offset",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from . import gaussianstorm

        return getattr(gaussianstorm, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
