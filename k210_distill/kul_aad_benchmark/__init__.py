"""Benchmark đánh giá thống kê đa đối tượng KU Leuven (S1..S16) bằng lõi C99 sep_aad_step."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "Aad": ("c_aad_bridge", "Aad"),
    "SOS_C99": ("c_aad_bridge", "SOS_C99"),
    "compile_and_load_sep_core": ("c_aad_bridge", "compile_and_load_sep_core"),
    "compute_mesd_markov": ("c_aad_bridge", "compute_mesd_markov"),
    "evaluate_sliding_windows": ("c_aad_bridge", "evaluate_sliding_windows"),
    "extract_envelopes_from_masks": ("c_aad_bridge", "extract_envelopes_from_masks"),
    "extract_envelopes_from_wav": ("c_aad_bridge", "extract_envelopes_from_wav"),
    "run_sep_aad_step_trial": ("c_aad_bridge", "run_sep_aad_step_trial"),
    "train_backward_ridge_c99": ("c_aad_bridge", "train_backward_ridge_c99"),
    "EAR_EEG_CHANNELS": ("data_kul", "EAR_EEG_CHANNELS"),
    "STORY_KEYS": ("data_kul", "STORY_KEYS"),
    "SUBJECT_IDS": ("data_kul", "SUBJECT_IDS"),
    "build_or_load_story_mixtures": ("data_kul", "build_or_load_story_mixtures"),
    "download_kul_dataset": ("data_kul", "download_kul_dataset"),
    "load_subject_trials": ("data_kul", "load_subject_trials"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = _EXPORTS[name]
    mod = import_module(f".{mod_name}", __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
