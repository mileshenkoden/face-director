"""Training pipeline: capture ingest, SPZ codec, bundle export, avatar training."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "CameraIntrinsics": (".capture_ingest", "CameraIntrinsics"),
    "CameraView": (".capture_ingest", "CameraView"),
    "CapturedFrame": (".capture_ingest", "CapturedFrame"),
    "CaptureDatasetMetadata": (".capture_ingest", "CaptureDatasetMetadata"),
    "extract_capture_dataset": (".capture_ingest", "extract_capture_dataset"),
    "generate_synthetic_capture_dataset": (".capture_ingest", "generate_synthetic_capture_dataset"),
    "load_capture_dataset": (".capture_ingest", "load_capture_dataset"),
    "look_at_viewmat": (".capture_ingest", "look_at_viewmat"),
    "mediapipe_matrix_to_world_pose": (".capture_ingest", "mediapipe_matrix_to_world_pose"),
    "export_avatar_bundle": (".export_bundle", "export_avatar_bundle"),
    "read_rig_bin": (".export_bundle", "read_rig_bin"),
    "SpzCloud": (".spz_codec", "SpzCloud"),
    "read_spz_v3": (".spz_codec", "read_spz_v3"),
    "write_spz_v3": (".spz_codec", "write_spz_v3"),
    "TrainConfig": (".train_avatar", "TrainConfig"),
    "TrainResult": (".train_avatar", "TrainResult"),
    "render_cpu_soft": (".train_avatar", "render_cpu_soft"),
    "render_gsplat": (".train_avatar", "render_gsplat"),
    "ssim_loss": (".train_avatar", "ssim_loss"),
    "train_avatar": (".train_avatar", "train_avatar"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, _ = target
    mod = importlib.import_module(mod_name, __name__)
    # Populate all exports from this module so submodule names (e.g. train_avatar)
    # don't stay shadowed by the module object after import_module.
    for export_name, (m_name, attr_name) in _EXPORTS.items():
        if m_name == mod_name:
            globals()[export_name] = getattr(mod, attr_name)
    return globals()[name]


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
