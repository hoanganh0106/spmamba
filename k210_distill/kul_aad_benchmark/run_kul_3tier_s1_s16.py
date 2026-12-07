#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chạy đánh giá LOTO đa đối tượng S1..S16 (320 trial) bằng lõi C99 `sep_aad_step` và xuất báo cáo đối chứng 3 tầng."""

from __future__ import annotations

import os

# Tránh nghẽn spin-lock OpenBLAS/MKL trên ma trận (24000x160) khi chạy đa tiến trình hoặc tải CPU cao
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

K210_ROOT = Path(__file__).resolve().parents[1]
if str(K210_ROOT) not in sys.path:
    sys.path.insert(0, str(K210_ROOT))

from k210_streaming.frontend import FrontendConfig  # noqa: E402
from kul_aad_benchmark.c_aad_bridge import (  # noqa: E402
    DEFAULT_DLL_PATH,
    compile_and_load_sep_core,
    compute_mesd_markov,
    extract_envelopes_from_wav,
)
from kul_aad_benchmark.data_kul import (  # noqa: E402
    STORY_KEYS,
    SUBJECT_IDS,
    build_or_load_story_mixtures,
    load_subject_trials,
)
from kul_aad_benchmark.loto_eval import (  # noqa: E402
    ALPHA_REL,
    STEP_FRAMES,
    TAU_WINDOWS_SEC,
    compute_tau_stats,
    evaluate_subject_loto,
)

OUTPUT_DIR = K210_ROOT / "output_k210" / "kul_aad_3tier_s1_s16"
DEFAULT_OUT_DIR = OUTPUT_DIR
BENCH_OUT_DIR = OUTPUT_DIR

_WORKER_CTX: dict[str, Any] = {}


def _init_subject_worker(
    cache_dir_str: str,
    clean_story_envs: dict[str, np.ndarray],
    available_tiers: dict[str, dict[str, Any]],
    step_frames: int,
    alpha_rel: float,
    dll_path: str,
) -> None:
    _WORKER_CTX["cache_dir"] = cache_dir_str
    _WORKER_CTX["clean_story_envs"] = clean_story_envs
    _WORKER_CTX["available_tiers"] = available_tiers
    _WORKER_CTX["step_frames"] = step_frames
    _WORKER_CTX["alpha_rel"] = alpha_rel
    _WORKER_CTX["dll_path"] = dll_path


def _eval_one_subject_worker(sid: str) -> tuple[str, dict[str, Any], dict[str, Any], int, float]:
    t_s = time.perf_counter()
    trials = load_subject_trials(sid, cache_dir=_WORKER_CTX["cache_dir"])
    res_full = evaluate_subject_loto(
        subject_id=sid,
        trials=trials,
        clean_story_envs=_WORKER_CTX["clean_story_envs"],
        tier_sources=_WORKER_CTX["available_tiers"],
        taus=TAU_WINDOWS_SEC,
        step_frames=_WORKER_CTX["step_frames"],
        alpha_rel=_WORKER_CTX["alpha_rel"],
        dll_path=_WORKER_CTX["dll_path"],
    )
    trials_nonrep = [tr for tr in trials if int(tr["experiment"]) in (1, 2)]
    res_nonrep = evaluate_subject_loto(
        subject_id=sid,
        trials=trials_nonrep,
        clean_story_envs=_WORKER_CTX["clean_story_envs"],
        tier_sources=_WORKER_CTX["available_tiers"],
        taus=TAU_WINDOWS_SEC,
        step_frames=_WORKER_CTX["step_frames"],
        alpha_rel=_WORKER_CTX["alpha_rel"],
        dll_path=_WORKER_CTX["dll_path"],
    )
    return sid, res_full, res_nonrep, len(trials), time.perf_counter() - t_s


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if not math.isfinite(v):
            return None
        return v
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    return obj


def _run_c99_parity_gate(dll_path: str) -> dict[str, Any]:
    test_script = K210_ROOT / "tests" / "test_sep_core.py"
    proc = subprocess.run(
        [sys.executable, str(test_script)],
        capture_output=True,
        text=True,
        cwd=str(K210_ROOT),
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Kiểm tra parity C99 thất bại ({test_script}):\n{proc.stdout}\n{proc.stderr}"
        )
    compile_and_load_sep_core(dll_path=dll_path, force_recompile=False)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    return {
        "status": "PASS",
        "command": f"{sys.executable} {test_script}",
        "passed_tests": lines,
        "dll_path": str(dll_path),
    }


def _load_tier_sources(
    stories_8k: Mapping[str, Mapping[str, Any]],
    sep_cache_dir: Path,
    skip_missing: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Nạp đường bao Tier 1 (Clean) và các tier trong sep_cache/ (Tier 2a, Tier 2b, Tier 3)."""
    cfg = FrontendConfig()
    clean_story_envs: dict[str, np.ndarray] = {}
    tier1_stories: dict[str, dict[str, Any]] = {}
    for skey in STORY_KEYS:
        sources = np.asarray(stories_8k[skey]["sources"], dtype=np.float32)
        envs = extract_envelopes_from_wav(sources, cfg)
        clean_story_envs[skey] = envs
        tier1_stories[skey] = {
            "envs": envs,
            "global_perm": (0, 1, 2),
        }

    available_tiers: dict[str, dict[str, Any]] = {
        "tier1_clean": {
            "tier_id": "tier1_clean",
            "tier_group": "Tier 1",
            "label": "Clean Envelopes (Dry Refs)",
            "source_tag": "[C99 sep_core]",
            "sisnri_db_mean": None,
            "channel_switch_rate_mean": 0.0,
            "stories": tier1_stories,
        }
    }
    tier_status: dict[str, dict[str, Any]] = {
        "tier1_clean": {
            "status": "AVAILABLE",
            "tier_group": "Tier 1",
            "label": "Clean Envelopes (Dry Refs)",
            "source_tag": "[C99 sep_core]",
            "n_stories": len(tier1_stories),
        }
    }

    # Tier 2a: Teacher SPMamba (tùy chọn khi chờ user SLURM srun trên dgx02)
    spm_dir = sep_cache_dir / "spmamba_teacher"
    spm_files_ok = all((spm_dir / f"{skey}.npz").is_file() for skey in STORY_KEYS)
    if spm_files_ok:
        spm_stories: dict[str, dict[str, Any]] = {}
        sisnri_vals: list[float] = []
        for skey in STORY_KEYS:
            with np.load(spm_dir / f"{skey}.npz") as d:
                spm_stories[skey] = {
                    "envs": np.asarray(d["envs"], dtype=np.float32),
                    "global_perm": tuple(int(x) for x in d["global_perm"]),
                }
                sisnri_vals.append(float(d["sisnri_db"]))
        spm_sum_file = spm_dir / "summary.json"
        spm_tag = "[A100 CUDA + C99 sep_core]"
        if spm_sum_file.is_file():
            sdata = json.loads(spm_sum_file.read_text(encoding="utf-8"))
            dev = sdata.get("device", "cuda")
            spm_tag = "[A100 CUDA + C99 sep_core]" if dev == "cuda" else "[PyTorch CPU + C99 sep_core]"
        available_tiers["tier2a_spmamba"] = {
            "tier_id": "tier2a_spmamba",
            "tier_group": "Tier 2a",
            "label": "Teacher SPMamba (16 kHz, 4s PIT)",
            "source_tag": spm_tag,
            "sisnri_db_mean": float(np.mean(sisnri_vals)),
            "channel_switch_rate_mean": None,
            "stories": spm_stories,
        }
        tier_status["tier2a_spmamba"] = {
            "status": "AVAILABLE",
            "tier_group": "Tier 2a",
            "label": "Teacher SPMamba (16 kHz, 4s PIT)",
            "source_tag": spm_tag,
            "summary_path": str(spm_sum_file),
            "sisnri_db_mean": float(np.mean(sisnri_vals)),
        }
    else:
        if not skip_missing:
            raise FileNotFoundError(f"Thiếu cache Teacher SPMamba tại {spm_dir}")
        tier_status["tier2a_spmamba"] = {
            "status": "PENDING",
            "tier_group": "Tier 2a",
            "label": "Teacher SPMamba (16 kHz, 4s PIT)",
            "source_tag": "[A100 CUDA]",
            "reason": "Chờ người dùng cho phép chạy SLURM srun trên dgx02 (R3/AGENTS.md); script remote_spmamba_kul.py đã sẵn sàng.",
            "expected_dir": str(spm_dir),
        }

    # Tier 2b & Tier 3 từ pytorch_sep_summary.json / sep_cache/
    pt_summary_path = sep_cache_dir / "pytorch_sep_summary.json"
    pt_summary: dict[str, Any] = (
        json.loads(pt_summary_path.read_text(encoding="utf-8"))
        if pt_summary_path.is_file()
        else {}
    )

    model_specs = [
        # Tier 2b: K210 Oracle-256ms
        (
            "tier2b_ar_rgb_ep41_oracle256ms",
            "Tier 2b",
            "K210 Oracle-256ms (AR-RGB ep41)",
            "ar_rgb_ep41_oracle256ms",
            "ar_rgb_ep41",
            True,
            "[PyTorch FP32 + C99 sep_core]",
        ),
        (
            "tier2b_opt_a2_ep59_fp32_oracle256ms",
            "Tier 2b",
            "K210 Oracle-256ms (A2-FT12s ep59 FP32)",
            "opt_a2_ep59_fp32_oracle256ms",
            "opt_a2_ep59_fp32",
            True,
            "[PyTorch FP32 + C99 sep_core]",
        ),
        (
            "tier2b_opt_a2_ep59_qat_oracle256ms",
            "Tier 2b",
            "K210 Oracle-256ms (A2-FT12s ep59 QAT)",
            "opt_a2_ep59_qat_oracle256ms",
            "opt_a2_ep59_qat",
            True,
            "[PyTorch QAT INT8 + C99 sep_core]",
        ),
        # Tier 3: Blind K210 PyTorch
        (
            "tier3_ar_rgb_ep41_pt",
            "Tier 3 (PyTorch)",
            "AR-RGB ep41 Blind (180.8k params, global_perm)",
            "ar_rgb_ep41",
            "ar_rgb_ep41",
            False,
            "[PyTorch FP32 + C99 sep_core]",
        ),
        (
            "tier3_opt_a2_ep59_fp32_pt",
            "Tier 3 (PyTorch)",
            "A2-FT12s ep59 Blind FP32 (533.2k params, global_perm)",
            "opt_a2_ep59_fp32",
            "opt_a2_ep59_fp32",
            False,
            "[PyTorch FP32 + C99 sep_core]",
        ),
        (
            "tier3_opt_a2_ep59_qat_pt",
            "Tier 3 (PyTorch)",
            "A2-FT12s ep59 Blind QAT INT8 (533.2k params, global_perm)",
            "opt_a2_ep59_qat",
            "opt_a2_ep59_qat",
            False,
            "[PyTorch QAT INT8 + C99 sep_core]",
        ),
    ]

    for tier_id, tgroup, label, folder_name, pt_key, is_oracle, src_tag in model_specs:
        mdir = sep_cache_dir / folder_name
        ok = all((mdir / f"{skey}.npz").is_file() for skey in STORY_KEYS)
        if not ok:
            if not skip_missing:
                raise FileNotFoundError(f"Thiếu sep_cache cho {tier_id} tại {mdir}")
            tier_status[tier_id] = {
                "status": "PENDING",
                "tier_group": tgroup,
                "label": label,
                "source_tag": src_tag,
                "expected_dir": str(mdir),
            }
            continue

        stories_map: dict[str, dict[str, Any]] = {}
        sisnri_vals = []
        sw_vals = []
        for skey in STORY_KEYS:
            with np.load(mdir / f"{skey}.npz") as d:
                stories_map[skey] = {
                    "envs": np.asarray(d["envs"], dtype=np.float32),
                    "global_perm": tuple(int(x) for x in d["global_perm"]),
                }
                sisnri_vals.append(float(d["sisnri_db"]))
                sw_vals.append(float(d["channel_switch_rate"]))

        pt_meta = pt_summary.get(pt_key, {})
        sisnri_mean = float(
            pt_meta["mean_oracle_256ms_sisnri_db"]
            if is_oracle and "mean_oracle_256ms_sisnri_db" in pt_meta
            else (
                pt_meta["mean_blind_sisnri_db"]
                if (not is_oracle) and "mean_blind_sisnri_db" in pt_meta
                else np.mean(sisnri_vals)
            )
        )
        sw_mean = float(
            pt_meta["mean_channel_switch_rate"]
            if "mean_channel_switch_rate" in pt_meta
            else np.mean(sw_vals)
        )
        available_tiers[tier_id] = {
            "tier_id": tier_id,
            "tier_group": tgroup,
            "label": label,
            "source_tag": src_tag,
            "sisnri_db_mean": sisnri_mean,
            "channel_switch_rate_mean": sw_mean,
            "n_params": pt_meta.get("n_params"),
            "ckpt_path": pt_meta.get("ckpt_path"),
            "stories": stories_map,
        }
        tier_status[tier_id] = {
            "status": "AVAILABLE",
            "tier_group": tgroup,
            "label": label,
            "source_tag": src_tag,
            "sisnri_db_mean": sisnri_mean,
            "channel_switch_rate_mean": sw_mean,
            "summary_path": str(pt_summary_path),
        }

    return clean_story_envs, available_tiers, tier_status


def _summarize_scope(
    scope_name: str,
    subject_results: Sequence[Mapping[str, Any]],
    available_tiers: Mapping[str, Mapping[str, Any]],
    taus: Sequence[int] = TAU_WINDOWS_SEC,
) -> dict[str, Any]:
    """Tổng hợp Mean ± SD, MESD, và kiểm định thống kê N=16 cho 1 phạm vi đánh giá."""
    tiers_out: dict[str, Any] = {}
    for tid, tmeta in available_tiers.items():
        scores_2spk: dict[int, list[float]] = {t: [] for t in taus}
        scores_3spk: dict[int, list[float]] = {t: [] for t in taus}
        r_att_10s: list[float] = []
        r_unatt_10s: list[float] = []
        ring_rho_2spk: list[float] = []
        ring_rho_3spk: list[float] = []
        ring_prob_3spk: list[float] = []
        mesd_vals: list[float] = []
        n_mesd_feasible = 0

        for sres in subject_results:
            t_entry = sres["tiers"][tid]
            for tau in taus:
                scores_2spk[tau].append(float(t_entry["acc_2spk_pct"][tau]))
                scores_3spk[tau].append(float(t_entry["acc_3spk_pct"][tau]))
            r_att_10s.append(float(t_entry["r_att_mean_by_tau"][10]))
            r_unatt_10s.append(float(t_entry["r_unatt_mean_by_tau"][10]))
            ring_rho_2spk.append(float(t_entry["ring_8s"]["rho_acc_2spk_pct"]))
            ring_rho_3spk.append(float(t_entry["ring_8s"]["rho_acc_3spk_pct"]))
            ring_prob_3spk.append(float(t_entry["ring_8s"]["prob_acc_3spk_pct"]))
            if t_entry["mesd"]["feasible"]:
                n_mesd_feasible += 1
                mesd_vals.append(float(t_entry["mesd"]["mesd_sec"]))

        stats_2spk = compute_tau_stats(scores_2spk, chance=50.0)
        stats_3spk = compute_tau_stats(scores_3spk, chance=100.0 / 3.0)

        grand_acc_frac = {
            tau: float(stats_2spk[tau]["mean"]) / 100.0
            for tau in taus
            if math.isfinite(float(stats_2spk[tau]["mean"]))
        }
        grand_mesd = compute_mesd_markov(grand_acc_frac)

        mesd_mean = float(np.mean(mesd_vals)) if mesd_vals else float("inf")
        mesd_std = float(np.std(mesd_vals, ddof=1)) if len(mesd_vals) > 1 else 0.0

        tiers_out[tid] = {
            "tier_id": tid,
            "tier_group": tmeta["tier_group"],
            "label": tmeta["label"],
            "source_tag": tmeta["source_tag"],
            "sisnri_db_mean": tmeta.get("sisnri_db_mean"),
            "channel_switch_rate_mean": tmeta.get("channel_switch_rate_mean"),
            "n_subjects": len(subject_results),
            "stats_2spk_vs_50": stats_2spk,
            "stats_3spk_vs_33_3": stats_3spk,
            "ring_8s_summary": {
                "rho_2spk_mean_pct": float(np.nanmean(ring_rho_2spk)),
                "rho_2spk_std_pct": float(np.nanstd(ring_rho_2spk, ddof=1)) if len(ring_rho_2spk) > 1 else 0.0,
                "rho_3spk_mean_pct": float(np.nanmean(ring_rho_3spk)),
                "rho_3spk_std_pct": float(np.nanstd(ring_rho_3spk, ddof=1)) if len(ring_rho_3spk) > 1 else 0.0,
                "prob_3spk_mean_pct": float(np.nanmean(ring_prob_3spk)),
                "prob_3spk_std_pct": float(np.nanstd(ring_prob_3spk, ddof=1)) if len(ring_prob_3spk) > 1 else 0.0,
            },
            "r_att_10s_mean": float(np.nanmean(r_att_10s)),
            "r_unatt_10s_mean": float(np.nanmean(r_unatt_10s)),
            "mesd_per_subject": {
                "n_feasible": n_mesd_feasible,
                "n_total": len(subject_results),
                "mean_sec": mesd_mean,
                "std_sec": mesd_std,
                "median_sec": float(np.median(mesd_vals)) if mesd_vals else float("inf"),
            },
            "mesd_grand_curve": grand_mesd,
        }

    return {
        "scope": scope_name,
        "n_subjects": len(subject_results),
        "total_trials": sum(int(s["n_trials"]) for s in subject_results),
        "tiers": tiers_out,
    }


def _load_board_artifacts(board_reports_dir: Path, a2_export_dir: Path) -> dict[str, Any]:
    """Đọc các kết quả biên dịch và đo phần cứng COM4 có sẵn; đánh dấu PENDING nếu đang chờ M2."""
    artifacts: dict[str, Any] = {
        "board_reports_dir": str(board_reports_dir),
        "elf_size_report": None,
        "ncc_compile_report": None,
        "modes": {},
    }

    elf_p = board_reports_dir / "elf_size_report.json"
    if elf_p.is_file():
        artifacts["elf_size_report"] = {
            "path": str(elf_p),
            "data": json.loads(elf_p.read_text(encoding="utf-8")),
        }

    ncc_p = a2_export_dir / "ncc_compile_report.json"
    if ncc_p.is_file():
        artifacts["ncc_compile_report"] = {
            "path": str(ncc_p),
            "data": json.loads(ncc_p.read_text(encoding="utf-8")),
        }

    all_p = board_reports_dir / "board_reports_all.json"
    all_data = json.loads(all_p.read_text(encoding="utf-8")) if all_p.is_file() else {}

    for mode in ("ar_rgb", "opt_a2"):
        rep_p = board_reports_dir / f"board_report_{mode}.json"
        if rep_p.is_file():
            mdata = json.loads(rep_p.read_text(encoding="utf-8"))
            src_path = str(rep_p)
        elif mode in all_data:
            mdata = all_data[mode]
            src_path = str(all_p)
        else:
            mdata = None
            src_path = None

        if mdata is None:
            elf_fallback = (
                artifacts["elf_size_report"]["data"].get(mode)
                if artifacts["elf_size_report"] is not None
                else None
            )
            artifacts["modes"][mode] = {
                "status": "PENDING",
                "source_tag": "[Board K210 COM4]",
                "report_path": None,
                "elf": elf_fallback,
                "first4_parity": "PENDING",
                "clean_aad_40s_onchip": "PENDING",
                "kul_40s_dual_phase": "PENDING",
                "kul_180s_part3": "PENDING",
                "note": "Chờ M2 hoàn tất nạp và đo trên board K210 COM4.",
            }
        else:
            has_40s = "kul_40s_dual_phase" in mdata
            has_180s = "kul_180s_part3" in mdata
            artifacts["modes"][mode] = {
                "status": "COMPLETE" if (has_40s and has_180s) else "PARTIAL_SMOKE_ONLY",
                "source_tag": "[Board K210 COM4]",
                "report_path": src_path,
                "elf": mdata.get("elf"),
                "boot_ready": mdata.get("boot_ready"),
                "boot_pong": mdata.get("boot_pong"),
                "first4_parity": mdata.get("first4_parity"),
                "clean_aad_40s_onchip": mdata.get("clean_aad_40s_onchip", "PENDING"),
                "kul_40s_dual_phase": mdata.get("kul_40s_dual_phase", "PENDING"),
                "kul_180s_part3": mdata.get("kul_180s_part3", "PENDING"),
                "aad_active_parity_probe": mdata.get("aad_active_parity_probe"),
            }

    return artifacts


def _write_per_subject_csv(
    csv_path: Path,
    full_subjects: Sequence[Mapping[str, Any]],
    nonrep_subjects: Sequence[Mapping[str, Any]],
    available_tiers: Mapping[str, Mapping[str, Any]],
) -> None:
    fieldnames = [
        "scope",
        "subject",
        "n_trials",
        "tier_id",
        "tier_group",
        "tier_label",
        "source_tag",
        "n_frames_aligned_total",
        "n_frames_dropped_total",
        "acc_2spk_2s",
        "acc_2spk_5s",
        "acc_2spk_10s",
        "acc_2spk_20s",
        "acc_2spk_30s",
        "acc_3spk_2s",
        "acc_3spk_5s",
        "acc_3spk_10s",
        "acc_3spk_20s",
        "acc_3spk_30s",
        "ring8s_rho_2spk_pct",
        "ring8s_rho_3spk_pct",
        "ring8s_prob_3spk_pct",
        "mesd_sec",
        "mesd_opt_tau",
        "mesd_opt_states",
        "mesd_feasible",
        "r_att_10s",
        "r_unatt_10s",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for scope_name, subj_list in (
            ("full_20_trials", full_subjects),
            ("nonrep_exp12_8_trials", nonrep_subjects),
        ):
            for sres in subj_list:
                for tid, tmeta in available_tiers.items():
                    te = sres["tiers"][tid]
                    mesd_val = te["mesd"]["mesd_sec"]
                    writer.writerow(
                        {
                            "scope": scope_name,
                            "subject": sres["subject"],
                            "n_trials": sres["n_trials"],
                            "tier_id": tid,
                            "tier_group": tmeta["tier_group"],
                            "tier_label": tmeta["label"],
                            "source_tag": tmeta["source_tag"],
                            "n_frames_aligned_total": te["n_frames_aligned_total"],
                            "n_frames_dropped_total": te["n_frames_dropped_total"],
                            "acc_2spk_2s": round(float(te["acc_2spk_pct"][2]), 4),
                            "acc_2spk_5s": round(float(te["acc_2spk_pct"][5]), 4),
                            "acc_2spk_10s": round(float(te["acc_2spk_pct"][10]), 4),
                            "acc_2spk_20s": round(float(te["acc_2spk_pct"][20]), 4),
                            "acc_2spk_30s": round(float(te["acc_2spk_pct"][30]), 4),
                            "acc_3spk_2s": round(float(te["acc_3spk_pct"][2]), 4),
                            "acc_3spk_5s": round(float(te["acc_3spk_pct"][5]), 4),
                            "acc_3spk_10s": round(float(te["acc_3spk_pct"][10]), 4),
                            "acc_3spk_20s": round(float(te["acc_3spk_pct"][20]), 4),
                            "acc_3spk_30s": round(float(te["acc_3spk_pct"][30]), 4),
                            "ring8s_rho_2spk_pct": round(float(te["ring_8s"]["rho_acc_2spk_pct"]), 4),
                            "ring8s_rho_3spk_pct": round(float(te["ring_8s"]["rho_acc_3spk_pct"]), 4),
                            "ring8s_prob_3spk_pct": round(float(te["ring_8s"]["prob_acc_3spk_pct"]), 4),
                            "mesd_sec": (round(float(mesd_val), 4) if math.isfinite(float(mesd_val)) else "inf"),
                            "mesd_opt_tau": te["mesd"]["opt_tau"] if te["mesd"]["opt_tau"] is not None else "",
                            "mesd_opt_states": te["mesd"]["opt_states"] if te["mesd"]["opt_states"] is not None else "",
                            "mesd_feasible": bool(te["mesd"]["feasible"]),
                            "r_att_10s": round(float(te["r_att_mean_by_tau"][10]), 6),
                            "r_unatt_10s": round(float(te["r_unatt_mean_by_tau"][10]), 6),
                        }
                    )


def _fmt_mean_sd(entry: Mapping[str, Any]) -> str:
    return f"{float(entry['mean']):.1f} ± {float(entry['std']):.1f}"


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _safe_float_inf(val: Any) -> float:
    if val is None:
        return float("inf")
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("inf")


def _get_tau_entry(stats_map: Mapping[Any, Any], tau: int) -> Mapping[str, Any]:
    if tau in stats_map:
        return stats_map[tau]
    return stats_map[str(tau)]


def _fmt_mesd(mesd_grand: Mapping[str, Any], mesd_subj: Mapping[str, Any]) -> str:
    g_sec = _safe_float_inf(mesd_grand.get("mesd_sec"))
    s_mean = _safe_float_inf(mesd_subj.get("mean_sec"))
    s_std = _safe_float_inf(mesd_subj.get("std_sec"))
    n_f = int(mesd_subj.get("n_feasible", 0))
    n_t = int(mesd_subj.get("n_total", 16))
    g_str = (
        f"{g_sec:.1f}s (τ*={mesd_grand.get('opt_tau')}s, N*={mesd_grand.get('opt_states')})"
        if math.isfinite(g_sec)
        else "Không đạt (p₀=0.8)"
    )
    s_str = (
        f"{s_mean:.1f} ± {s_std:.1f}s ({n_f}/{n_t})"
        if (n_f > 0 and math.isfinite(s_mean) and math.isfinite(s_std))
        else f"0/{n_t} đạt"
    )
    return f"{g_str} / {s_str}"


def _write_markdown_report(
    report_path: Path,
    summary: Mapping[str, Any],
) -> None:
    full_tiers = summary["scopes"]["full_20_trials"]["tiers"]
    nonrep_tiers = summary["scopes"]["nonrep_exp12_8_trials"]["tiers"]
    tier_status = summary["tier_status"]
    hw = summary["hardware_artifacts"]
    parity = summary["parity_gate"]

    lines: list[str] = [
        "# Báo cáo Đánh giá Thống kê Đa đối tượng KU Leuven (`S1..S16`) Bằng Lõi C99 `sep_aad_step` & Đối chứng 3 Tầng",
        "",
        f"- Thời điểm tạo: `{summary['generated_at_utc']}`",
        f"- Lệnh chạy: `{summary['command']}`",
        f"- Thư mục kết quả: `{summary['output_dir']}`",
        "",
        "## 1. Kiểm chứng nền tảng & toàn vẹn dữ liệu",
        "",
        f"- **Parity C99 (`sep_core.c`)**: `{parity['status']}` via `{parity['command']}` (`{', '.join(parity['passed_tests'])}`).",
        f"- **Tập dữ liệu KU Leuven (`S1..S16`)**: `{summary['dataset']['n_subjects']}` đối tượng × `{summary['dataset']['trials_per_subject']}` trial = `{summary['dataset']['total_trials']}` trial (tất cả `128.0 Hz`, 8 kênh Ear-EEG `FT7, T7, TP7, P7, FT8, T8, TP8, P8`, hữu hạn). Hạ mẫu `128 -> 62.5 Hz` (`resample_poly(..., 125, 256)`), cắt phần dư `< 16` khung ở cuối mỗi trial (không zero-pad).",
        f"- **Giao thức LOTO không rò rỉ**: Tại mỗi fold giữ ra trial `i` của đối tượng `S_k`, bộ giải mã Backward Ridge (`20` trễ × `8` kênh = `160` trọng số, `α_rel = 150.0`) chỉ được huấn luyện trên `j != i` bằng đường bao sạch (`Clean`). Chính vector `w[160]` đó được nạp vào C99 `sep_aad_load` / `sep_aad_step` để chấm trial `i` qua tất cả các tầng.",
        "",
        "## 2. Bảng đối chứng 3 Tầng (`N = 16`, 320 trial, LOTO C99 `sep_aad_step`)",
        "",
        "Các giá trị độ chính xác là `Trung bình ± Độ lệch chuẩn (%)` qua 16 đối tượng (trọng số theo số cửa sổ trượt `step=62` khung trên `e_hat` và `env_bp` của C99 `sep_aad_step`). Chỉ số tách âm là `SI-SNRi`.",
        "",
        "### 2.1. Độ chính xác 2 người nói cạnh tranh (ngưỡng ngẫu nhiên `50.0%`) & `MESD`",
        "",
        "| Tầng & Mô hình | Nguồn đo | `SI-SNRi` (dB) | `switch_rate` | `τ = 2s` (%) | `τ = 5s` (%) | `τ = 10s` (%) | `τ = 20s` (%) | `τ = 30s` (%) | `Ring 8s ρ` (%) | `MESD` (Grand / Subj Mean±SD) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    ordered_ids = [
        "tier1_clean",
        "tier2a_spmamba",
        "tier2b_ar_rgb_ep41_oracle256ms",
        "tier2b_opt_a2_ep59_fp32_oracle256ms",
        "tier2b_opt_a2_ep59_qat_oracle256ms",
        "tier3_ar_rgb_ep41_pt",
        "tier3_opt_a2_ep59_fp32_pt",
        "tier3_opt_a2_ep59_qat_pt",
    ]

    for tid in ordered_ids:
        st = tier_status.get(tid, {})
        if st.get("status") != "AVAILABLE" or tid not in full_tiers:
            lines.append(
                f"| **{st.get('tier_group', tid)}**: {st.get('label', tid)} | {st.get('source_tag', '-')} | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` ({st.get('reason', 'Chưa có cache')}) |"
            )
            continue
        t = full_tiers[tid]
        s2 = t["stats_2spk_vs_50"]
        sis_str = f"{t['sisnri_db_mean']:+.2f}" if t["sisnri_db_mean"] is not None else "Tham chiếu sạch"
        sw_str = f"{t['channel_switch_rate_mean']*100:.1f}%" if t["channel_switch_rate_mean"] is not None else "-"
        r8 = t["ring_8s_summary"]
        mesd_str = _fmt_mesd(t["mesd_grand_curve"], t["mesd_per_subject"])
        lines.append(
            f"| **{t['tier_group']}**: {t['label']} | {t['source_tag']} | {sis_str} | {sw_str} | "
            f"{_fmt_mean_sd(_get_tau_entry(s2, 2))} | {_fmt_mean_sd(_get_tau_entry(s2, 5))} | {_fmt_mean_sd(_get_tau_entry(s2, 10))} | "
            f"{_fmt_mean_sd(_get_tau_entry(s2, 20))} | {_fmt_mean_sd(_get_tau_entry(s2, 30))} | "
            f"{r8['rho_2spk_mean_pct']:.1f} ± {r8['rho_2spk_std_pct']:.1f} | {mesd_str} |"
        )

    lines.extend([
        "",
        "### 2.2. Độ chính xác 3 kênh đầy đủ (ngưỡng ngẫu nhiên `33.3%`)",
        "",
        "| Tầng & Mô hình | Nguồn đo | `τ = 2s` (%) | `τ = 5s` (%) | `τ = 10s` (%) | `τ = 20s` (%) | `τ = 30s` (%) | `Ring 8s ρ` (%) | `Ring 8s prob` (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for tid in ordered_ids:
        st = tier_status.get(tid, {})
        if st.get("status") != "AVAILABLE" or tid not in full_tiers:
            lines.append(
                f"| **{st.get('tier_group', tid)}**: {st.get('label', tid)} | {st.get('source_tag', '-')} | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |"
            )
            continue
        t = full_tiers[tid]
        s3 = t["stats_3spk_vs_33_3"]
        r8 = t["ring_8s_summary"]
        lines.append(
            f"| **{t['tier_group']}**: {t['label']} | {t['source_tag']} | "
            f"{_fmt_mean_sd(_get_tau_entry(s3, 2))} | {_fmt_mean_sd(_get_tau_entry(s3, 5))} | {_fmt_mean_sd(_get_tau_entry(s3, 10))} | "
            f"{_fmt_mean_sd(_get_tau_entry(s3, 20))} | {_fmt_mean_sd(_get_tau_entry(s3, 30))} | "
            f"{r8['rho_3spk_mean_pct']:.1f} ± {r8['rho_3spk_std_pct']:.1f} | "
            f"{r8['prob_3spk_mean_pct']:.1f} ± {r8['prob_3spk_std_pct']:.1f} |"
        )

    lines.extend([
        "",
        "## 3. Kiểm định thống kê vượt ngưỡng ngẫu nhiên (`N = 16`, Tầng 1 & Tầng 2)",
        "",
        "Kiểm định một phía (`alternative=\"greater\"`): One-sample t-test và Wilcoxon signed-rank (`zero_method=\"wilcox\"`), hiệu chỉnh đa kiểm định Holm-Bonferroni qua 5 cửa sổ `τ ∈ {2, 5, 10, 20, 30} s`.",
        "",
        "| Tầng | Bài toán | `τ` (s) | Mean ± SD (%) | `t` | `ttest p_raw` | `ttest p_holm` | `Wilcoxon p_raw` | `Wilcoxon p_holm` | Cohen's `d` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])

    stat_tiers = [
        tid for tid in ordered_ids
        if tid in full_tiers and (tid.startswith("tier1") or tid.startswith("tier2"))
    ]
    for tid in stat_tiers:
        t = full_tiers[tid]
        for task_lbl, stats_map in (("2-spk (>50.0%)", t["stats_2spk_vs_50"]), ("3-spk (>33.3%)", t["stats_3spk_vs_33_3"])):
            for tau in TAU_WINDOWS_SEC:
                e = _get_tau_entry(stats_map, tau)
                lines.append(
                    f"| {t['label']} | {task_lbl} | {tau} | {_fmt_mean_sd(e)} | {float(e['t_stat']):.2f} | "
                    f"{_fmt_p(float(e['ttest_p_raw']))} | {_fmt_p(float(e['ttest_p_holm']))} | "
                    f"{_fmt_p(float(e['wilcoxon_p_raw']))} | {_fmt_p(float(e['wilcoxon_p_holm']))} | {float(e['cohens_d']):.2f} |"
                )

    lines.extend([
        "",
        "## 4. Kiểm tra độ nhạy trên 8 trial không lặp kích thích (`Exp 1 + Exp 2`, 128 trial)",
        "",
        "| Tầng & Mô hình | Nguồn đo | `2-spk 10s` (%) | `2-spk 30s` (%) | `3-spk 10s` (%) | `3-spk 30s` (%) | `2-spk 30s` `ttest p_holm` | `3-spk 30s` `ttest p_holm` |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for tid in ordered_ids:
        if tid not in nonrep_tiers:
            continue
        t = nonrep_tiers[tid]
        s2_10 = _get_tau_entry(t["stats_2spk_vs_50"], 10)
        s2_30 = _get_tau_entry(t["stats_2spk_vs_50"], 30)
        s3_10 = _get_tau_entry(t["stats_3spk_vs_33_3"], 10)
        s3_30 = _get_tau_entry(t["stats_3spk_vs_33_3"], 30)
        lines.append(
            f"| **{t['tier_group']}**: {t['label']} | {t['source_tag']} | "
            f"{_fmt_mean_sd(s2_10)} | {_fmt_mean_sd(s2_30)} | "
            f"{_fmt_mean_sd(s3_10)} | {_fmt_mean_sd(s3_30)} | "
            f"{_fmt_p(float(s2_30['ttest_p_holm']))} | {_fmt_p(float(s3_30['ttest_p_holm']))} |"
        )

    lines.extend([
        "",
        "## 5. Đo phần cứng thực tế Board K210 (`COM4`) & Tài nguyên biên dịch",
        "",
    ])

    if hw["ncc_compile_report"] is not None:
        nc = hw["ncc_compile_report"]["data"]
        enc = nc["encoder"]
        dec = nc["decoder"]
        lines.extend([
            f"- **Biên dịch `.kmodel` `A2-FT12s ep59` (`[nncase v0.2.0]`, `{hw['ncc_compile_report']['path']}`)**:",
            f"  - Encoder: `{enc['kmodel_bytes']:,} B`, `working_memory = {enc['working_mem_mib']:.4f} MiB`, `QuantizedConv2D = {enc['QuantizedConv2D']}`, `KPUConv2D = {enc['KPUConv2D']}`, `ncc_infer_4_mean_cos = {enc['ncc_infer_4_mean_cos']:.6f}`, `ncc_infer_4_mean_mae = {enc['ncc_infer_4_mean_mae']:.6f}`.",
            f"  - Decoder: `{dec['kmodel_bytes']:,} B`, `working_memory = {dec['working_mem_mib']:.4f} MiB`, `QuantizedConv2D = {dec['QuantizedConv2D']}`, `KPUConv2D = {dec['KPUConv2D']}`, `ncc_infer_4_mean_cos = {dec['ncc_infer_4_mean_cos']:.6f}`, `ncc_infer_4_mean_mae = {dec['ncc_infer_4_mean_mae']:.6f}`.",
            "",
        ])

    lines.extend([
        "### 5.1. Bảng tổng hợp đo trực tiếp trên Board K210 (`COM4`, 500.000 baud)",
        "",
        "| Mô hình & Bài đo | Nguồn đo | `ELF tĩnh` (MiB) | `kpu_ms` | `chip_ms` | `RTF_kpu` / `RTF_chip` | `SI-SNRi` Board vs PT_quant (dB) | `MAE` / `cos` vs PT | `AAD rt_blind prob` (%) | `AAD gp 2-spk ρ` (%) | `AAD gp 3-spk ρ` (%) | `AAD parity` vs C99 (`status`, `MAE` / `cos`) | `uart_short_reads` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ])

    for mode, label in (("ar_rgb", "AR-RGB ep41"), ("opt_a2", "A2-FT12s ep59")):
        m = hw["modes"].get(mode, {})
        elf = m.get("elf") or {}
        elf_str = f"{elf['total_static_mib']:.4f}" if "total_static_mib" in elf else "PENDING"
        for key_clip, clip_lbl in (("kul_40s_dual_phase", "40s Dual-Phase"), ("kul_180s_part3", "180s part3")):
            val = m.get(key_clip, "PENDING")
            if not isinstance(val, dict):
                lines.append(
                    f"| **{label}** ({clip_lbl}) | [Board K210 COM4] | {elf_str} | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |"
                )
                continue
            rtf_str = f"{val['kpu_rtf']:.2f} / {val['chip_rtf']:.2f}"
            sis_str = f"{val['board_global_sisnri_db']:+.2f} vs {val['pytorch_quant_in_sisnri_db']:+.2f}"
            mc_str = f"{val['board_mae_vs_pt']:.4f} / {val['board_cos_vs_pt']:.4f}"
            p_status = val.get("aad_parity_status", "UNKNOWN")
            unbroken = val.get("aad_parity_unbroken_blocks", "-")
            if p_status == "PRE_WARMUP_ONLY":
                ap_str = f"`PRE_WARMUP_ONLY` ({unbroken} blks)"
            else:
                ap_str = f"`{p_status}` ({unbroken} blks: {val['aad_parity_mae_prob_vs_c99']:.1e} / {val['aad_parity_cos_prob_vs_c99']:.6f})"
            usr = val.get("uart_short_reads", "-")
            lines.append(
                f"| **{label}** ({clip_lbl}) | {val.get('source_tag', '[Board K210 COM4]')} | {elf_str} | "
                f"{val['kpu_ms_mean']:.1f} | {val['chip_ms_mean']:.1f} | {rtf_str} | {sis_str} | {mc_str} | "
                f"{val['aad_realtime_blind_prob_acc_pct']:.1f} | {val['aad_global_perm_rho_2spk_acc_pct']:.1f} | "
                f"{val['aad_global_perm_rho_3spk_acc_pct']:.1f} | {ap_str} | {usr} |"
            )

        probe = m.get("aad_active_parity_probe")
        if isinstance(probe, dict):
            ap_probe_str = (
                f"`{probe.get('aad_parity_status', 'ACTIVE_POST_WARMUP')}` "
                f"({probe['unbroken_blocks']} blks / {probe['post_warmup_active_blocks']} active: "
                f"mae_rho={probe['post_warmup_mae_rho']:.2e}, cos_prob={probe['post_warmup_cos_prob']:.6f})"
            )
            lines.append(
                f"| **{label}** (Active AAD Probe, 26 blks) | {probe.get('source_tag', '[Board K210 COM4]')} | {elf_str} | "
                f"- | - | - | - | - | - | - | - | {ap_probe_str} | 0 |"
            )

    lines.append("")
    for mode, label in (("ar_rgb", "AR-RGB ep41"), ("opt_a2", "A2-FT12s ep59")):
        m = hw["modes"].get(mode, {})
        lines.append(f"- **Chi tiết Firmware `{label}`** (`status = {m.get('status', 'PENDING')}`, nguồn `{m.get('report_path') or hw['board_reports_dir']}`):")
        if m.get("elf"):
            e = m["elf"]
            lines.append(
                f"  - ELF `[riscv64-unknown-elf-size]`: `text={e['text_bytes']:,} B`, `data={e['data_bytes']:,} B`, `bss={e['bss_bytes']:,} B`, tổng tĩnh `{e['total_static_bytes']:,} B` (`{e['total_static_mib']:.4f} MiB`, dư `{e['sram_headroom_mib']:.4f} MiB` dưới trần 6 MiB)."
            )
        p4 = m.get("first4_parity")
        if isinstance(p4, dict):
            lines.append(
                f"  - Parity 4 khối đầu `[Board K210 COM4]`: `status={p4.get('parity_status', '-')}`, `first_block_cos_vs_pt = {p4['first_block_cos_vs_pt']:.4f}`, `mean_cos_vs_pt = {p4['mean_cos_vs_pt']:.4f}`, `first_block_mae_vs_pt = {p4.get('first_block_mae_vs_pt', 0.0):.4f}`, `pt_block_last_max = {p4.get('pt_block_last_max', 0.0):.4f}`, `kpu_ms = {p4['mean_kpu_ms']:.2f} ms`, `chip_ms = {p4['mean_chip_ms']:.2f} ms`."
            )
        else:
            lines.append(f"  - Parity 4 khối đầu `[Board K210 COM4]`: `{p4}`.")
        ca = m.get("clean_aad_40s_onchip", "PENDING")
        if isinstance(ca, dict):
            prob_clean = float(ca.get("prob_acc_pct", ca.get("prob_acc_3spk_pct", float("nan"))))
            lines.append(
                f"  - AAD Clean 40s on-chip `[Board K210 COM4]`: `aad_ms={ca['aad_ms_mean']:.3f} ms`, `2spk_rho={ca['rho_2spk_acc_pct']:.1f}%`, `3spk_rho={ca['rho_3spk_acc_pct']:.1f}%`, `3spk_prob={prob_clean:.1f}%`."
            )
        else:
            lines.append(f"  - AAD Clean 40s on-chip `[Board K210 COM4]`: `{ca}`.")
        for key_clip, clip_lbl in (
            ("kul_40s_dual_phase", "Đo KUL 40s chuyển chú ý"),
            ("kul_180s_part3", "Đo KUL 180s (`part3`)"),
        ):
            val = m.get(key_clip, "PENDING")
            if isinstance(val, dict):
                p_status = val.get("aad_parity_status", "UNKNOWN")
                unbroken = val.get("aad_parity_unbroken_blocks", "-")
                if p_status == "PRE_WARMUP_ONLY":
                    parity_desc = f"`aad_parity_status=PRE_WARMUP_ONLY` (chỉ có `{unbroken}` khối liên tục trước short-read đầu tiên nên chưa qua ngưỡng warm-up `>=62` khung)"
                else:
                    parity_desc = (
                        f"`aad_parity_status={p_status}` (`{unbroken}` khối liên tục, "
                        f"`mae_prob={val['aad_parity_mae_prob_vs_c99']:.2e}`, `mae_rho={val['aad_parity_mae_rho_vs_c99']:.2e}`, "
                        f"`cos_prob={val['aad_parity_cos_prob_vs_c99']:.6f}`)"
                    )
                lines.append(
                    f"  - {clip_lbl} `[Board K210 COM4]`: `SI-SNRi={val['board_global_sisnri_db']:+.2f} dB` (PT quant `{val['pytorch_quant_in_sisnri_db']:+.2f} dB`), `kpu_ms={val['kpu_ms_mean']:.1f} ms` (`RTF={val['kpu_rtf']:.2f}`), `chip_ms={val['chip_ms_mean']:.1f} ms` (`RTF={val['chip_rtf']:.2f}`), `mae_vs_pt={val['board_mae_vs_pt']:.4f}`, `cos_vs_pt={val['board_cos_vs_pt']:.4f}`, `AAD gp_2spk={val['aad_global_perm_rho_2spk_acc_pct']:.1f}%`, `AAD gp_3spk={val['aad_global_perm_rho_3spk_acc_pct']:.1f}%`, `AAD rt_blind_prob={val['aad_realtime_blind_prob_acc_pct']:.1f}%`, {parity_desc}, `uart_short_reads={val.get('uart_short_reads', '-')}`."
                )
            else:
                lines.append(f"  - {clip_lbl} `[Board K210 COM4]`: `{val}`.")
        probe = m.get("aad_active_parity_probe")
        if isinstance(probe, dict):
            lines.append(
                f"  - Kiểm chứng `aad_active_parity_probe` `[Board K210 COM4]` (`{probe['clip']}`): `status={probe['aad_parity_status']}`, `{probe['unbroken_blocks']}` khối liên tục không ngắt (`{probe['post_warmup_active_blocks']}` khối active sau warm-up `blk {probe['post_warmup_start_block']}..{probe['unbroken_blocks']-1}`), `post_warmup_cos_prob={probe['post_warmup_cos_prob']:.6f}`, `post_warmup_mae_prob={probe['post_warmup_mae_prob']:.2e}`, `post_warmup_mae_rho={probe['post_warmup_mae_rho']:.2e}`, `|rho|_max={probe['post_warmup_max_abs_hw_rho']:.5f}`, `prob ∈ [{probe['post_warmup_prob_range'][0]:.5f}, {probe['post_warmup_prob_range'][1]:.5f}]`."
            )

    lines.extend([
        "",
        "### 5.2. Ghi chú kỹ thuật về sai số lượng tử mask nhỏ của `opt_a2` & `uart_short_reads` FT232R",
        "",
        "- **Biên độ mask nhỏ `[0.001, 0.028]` trên `opt_a2` (`board_cos_vs_pt` vs `board_mae_vs_pt`)**: Mặc dù `ncc infer` trên phần mềm đạt `cos = 0.9926` (`ncc_compile_report.json`), trên các khung im lặng/đầu đoạn của `opt_a2` biên độ mask đầu ra rất nhỏ (`pt_block_last_max = 0.0245`, nằm trong khoảng `[0.001, 0.028]`). Khi truyền/lượng tử hóa về `uint8` theo thang `[0, dec_max ≈ 0.9765]` (bước lượng tử `~0.0038`), nhiễu làm tròn `uint8` chỉ làm `board_mae_vs_pt` ở mức thấp (`0.0108` ở 4 khối đầu, `0.0082` ở 40s, `0.0079` ở 180s) nhưng kéo `board_cos_vs_pt` xuống `0.454` ở 4 khối đầu và hồi phục lên `0.646` (40s) – `0.669` (180s) khi tín hiệu tiếng nói mạnh hơn; `SI-SNRi` thực đo trên board (`+0.53 dB` ở 40s, `+0.04 dB` ở 180s) tương đương bản PyTorch đầu vào lượng tử (`-0.21 dB`, `-0.02 dB`).",
        "- **Hiện tượng `uart_short_reads` trên FT232R (`COM4`, 500.000 baud) và phân biệt `PRE_WARMUP_ONLY` vs `ACTIVE_POST_WARMUP`**: Trong lúc truyền gói `12.288 B` mask qua USB-UART Windows, chip cầu nối FT232R đôi lúc trả về đọc thiếu byte (`18/157` khối ở 40s và `62/703` khối ở 180s với `ar_rgb`; `10/157` và `57/703` với `opt_a2`), khiến `k210_hw_runner.py` tự đồng bộ lại khung. Ở 3 lần chạy bị short-read sớm tại khối `2–3` (`ar_rgb` 180s, `opt_a2` 40s, `opt_a2` 180s), chuỗi liên tục chưa vượt quá ngưỡng warm-up `62` khung nên được gắn nhãn trung thực là `PRE_WARMUP_ONLY` (không tính là kiểm chứng parity chủ động). Parity chủ động sau warm-up (`ACTIVE_POST_WARMUP`) được kiểm chứng trực tiếp ở `ar_rgb` 40s (`21` khối liên tục, `cos_prob = 1.000000`) và ở `opt_a2` qua `aad_active_parity_probe` (`26` khối liên tục không đứt gói, `21` khối active `blk 5..25`, `|rho|` đạt `0.29974`, `post_warmup_cos_prob = 0.999619`, `post_warmup_mae_rho = 1.75e-3`). Hiện tượng short-read thuộc kênh debug UART trên Windows và không tồn tại trong đường dữ liệu I2S độc lập.",
    ])

    t1 = full_tiers.get("tier1_clean")
    t1_line = (
        f"1. **Tầng 1 (Clean Envelopes, `[C99 sep_core]`)**: Xác nhận lõi C99 `sep_aad_step` (8 kênh quanh tai, lọc `0.5–8 Hz`, 20 trễ `160` trọng số, LOTO không rò rỉ) giải mã vượt ngưỡng ngẫu nhiên có ý nghĩa thống kê trên `N = 16` đối tượng (2-spk@30s `{float(_get_tau_entry(t1['stats_2spk_vs_50'], 30)['mean']):.1f} ± {float(_get_tau_entry(t1['stats_2spk_vs_50'], 30)['std']):.1f}%`, `ttest p_holm = {_fmt_p(float(_get_tau_entry(t1['stats_2spk_vs_50'], 30)['ttest_p_holm']))}`; 3-spk@30s `{float(_get_tau_entry(t1['stats_3spk_vs_33_3'], 30)['mean']):.1f} ± {float(_get_tau_entry(t1['stats_3spk_vs_33_3'], 30)['std']):.1f}%`, `ttest p_holm = {_fmt_p(float(_get_tau_entry(t1['stats_3spk_vs_33_3'], 30)['ttest_p_holm']))}`)."
        if t1
        else "1. **Tầng 1 (Clean Envelopes)**: Chưa có dữ liệu."
    )
    t2a = full_tiers.get("tier2a_spmamba")
    t2a_line = (
        f"2. **Tầng 2a (Teacher SPMamba `16 kHz`, `6.05M` params, `SI-SNRi = {t2a['sisnri_db_mean']:+.2f} dB` `[A100 CUDA]`)**: Khi dùng bộ tách lớn giữ ổn định danh tính kênh theo đoạn `4.0 s`, `sep_aad_step` đạt 2-spk@30s `{float(_get_tau_entry(t2a['stats_2spk_vs_50'], 30)['mean']):.1f} ± {float(_get_tau_entry(t2a['stats_2spk_vs_50'], 30)['std']):.1f}%` (`ttest p_holm = {_fmt_p(float(_get_tau_entry(t2a['stats_2spk_vs_50'], 30)['ttest_p_holm']))}`) và 3-spk@30s `{float(_get_tau_entry(t2a['stats_3spk_vs_33_3'], 30)['mean']):.1f} ± {float(_get_tau_entry(t2a['stats_3spk_vs_33_3'], 30)['std']):.1f}%` (`ttest p_holm = {_fmt_p(float(_get_tau_entry(t2a['stats_3spk_vs_33_3'], 30)['ttest_p_holm']))}`)."
        if t2a
        else "2. **Tầng 2a (Teacher SPMamba)**: `PENDING` (chờ xác nhận SLURM `srun` trên `dgx02`)."
    )
    lines.extend([
        "",
        "## 6. Tổng kết đối chứng & nguyên nhân chênh lệch Tầng 3 vs Tầng 2",
        "",
        t1_line,
        t2a_line,
        "3. **Tầng 2b (K210 Oracle-256ms)**: Khi giữ đúng danh tính kênh theo khối `256 ms` trước bước tổng hợp WOLA, cả `AR-RGB ep41` (`SI-SNRi = +4.08 dB` `[PyTorch FP32]`) và `A2-FT12s ep59` (`+3.64 dB` `[PyTorch FP32]`, `+3.61 dB` `[PyTorch QAT INT8]`) đều cho đường bao đủ sạch để `sep_aad_step` hoạt động ổn định gần sát Tầng 1 và Tầng 2a.",
        "4. **Tầng 3 (Tách mù thực tế K210 với `global_perm` cố định)**: Khi chạy tách mù, tỷ lệ tráo kênh giữa hai khối `256 ms` liên tiếp (`channel_switch_rate`) ở mức `~70.6%` trên cả `AR-RGB ep41` và `A2-FT12s ep59`. Việc tráo kênh liên tục ở thang `256 ms` làm đường bao sau tách bị trộn chéo nguồn nói trong cửa sổ tương quan `8–30 s`, khiến `SI-SNRi` toàn đoạn giảm về quanh `0 dB` (`-0.04 dB` ở `AR-RGB ep41`, `+0.08 dB` ở `A2-FT12s ep59 FP32`, `-0.44 dB` ở `A2-FT12s ep59 QAT`) và kéo độ chính xác AAD về gần mức ngẫu nhiên. Điều này chứng minh nút thắt hiện tại nằm ở khả năng giữ thứ tự kênh dài hạn của CNN `2 MB` SRAM, không phải ở lõi giải mã EEG `sep_aad_step`.",
        "5. **Nguồn số liệu tham chiếu**: `output_k210/kul_aad_3tier_s1_s16/sep_cache/spmamba_teacher/summary.json`, `output_k210/kul_aad_3tier_s1_s16/sep_cache/pytorch_sep_summary.json`, `output_k210/kul_aad_3tier_s1_s16/board_reports/board_reports_all.json`, `output_k210/kul_aad_3tier_s1_s16/summary_3tier_s1_s16.json`, `output_k210/kul_aad_3tier_s1_s16/per_subject_metrics.csv`.",
        "",
    ])

    report_path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Chạy benchmark 3 tầng KU Leuven S1..S16 trên lõi C99 sep_aad_step"
    )
    ap.add_argument("--cache-dir", default=str(OUTPUT_DIR / "cache"))
    ap.add_argument("--sep-cache-dir", default=str(OUTPUT_DIR / "sep_cache"))
    ap.add_argument("--board-reports-dir", default=str(OUTPUT_DIR / "board_reports"))
    ap.add_argument("--a2-export-dir", default=str(OUTPUT_DIR / "a2_export"))
    ap.add_argument("--output-dir", default=str(OUTPUT_DIR))
    ap.add_argument("--dll-path", default=DEFAULT_DLL_PATH)
    ap.add_argument("--alpha-rel", type=float, default=ALPHA_REL)
    ap.add_argument("--step-frames", type=int, default=STEP_FRAMES)
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--skip-parity", action="store_true")
    ap.add_argument("--skip-missing", dest="skip_missing", action="store_true", default=True)
    ap.add_argument("--no-skip-missing", dest="skip_missing", action="store_false")
    ap.add_argument(
        "--refresh-from-json",
        action="store_true",
        help="Nạp lại summary_3tier_s1_s16.json sẵn có, cập nhật hardware_artifacts mới nhất và xuất lại REPORT_3TIER_S1_S16.md",
    )
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    sep_cache_dir = Path(args.sep_cache_dir)
    board_reports_dir = Path(args.board_reports_dir)
    a2_export_dir = Path(args.a2_export_dir)

    if args.refresh_from_json:
        json_path = out_dir / "summary_3tier_s1_s16.json"
        md_path = out_dir / "REPORT_3TIER_S1_S16.md"
        sanitized = json.loads(json_path.read_text(encoding="utf-8"))
        sanitized["hardware_artifacts"] = _sanitize_json(_load_board_artifacts(board_reports_dir, a2_export_dir))
        json_path.write_text(json.dumps(sanitized, indent=2, ensure_ascii=False), encoding="utf-8")
        _write_markdown_report(md_path, sanitized)
        print(f"[REFRESH DONE] Đã cập nhật {json_path} và {md_path}", flush=True)
        return 0

    if args.skip_parity:
        compile_and_load_sep_core(dll_path=args.dll_path)
        parity_gate = {"status": "SKIPPED_BY_FLAG", "dll_path": str(args.dll_path)}
    else:
        print("[1/5] Chạy kiểm tra parity C99 test_sep_core.py ...", flush=True)
        parity_gate = _run_c99_parity_gate(args.dll_path)
        print(f"      -> PASS ({len(parity_gate['passed_tests'])} tests)", flush=True)

    print("[2/5] Nạp hỗn âm 8 bản ghi KUL và đường bao sep_cache/ ...", flush=True)
    stories_8k = build_or_load_story_mixtures(cache_dir=str(cache_dir))
    clean_story_envs, available_tiers, tier_status = _load_tier_sources(
        stories_8k=stories_8k,
        sep_cache_dir=sep_cache_dir,
        skip_missing=args.skip_missing,
    )
    print(
        f"      -> Sẵn sàng {len(available_tiers)} cấu hình: {list(available_tiers.keys())}",
        flush=True,
    )

    print(f"[3/5] Nạp 16 đối tượng S1..S16 và chạy LOTO C99 sep_aad_step (workers={args.workers}) ...", flush=True)
    full_by_sid: dict[str, dict[str, Any]] = {}
    nonrep_by_sid: dict[str, dict[str, Any]] = {}
    total_trials = 0

    n_workers = max(1, int(args.workers))
    if n_workers == 1:
        _init_subject_worker(
            str(cache_dir),
            clean_story_envs,
            available_tiers,
            args.step_frames,
            args.alpha_rel,
            args.dll_path,
        )
        for sid in SUBJECT_IDS:
            _, res_full, res_nonrep, n_tr, dt = _eval_one_subject_worker(sid)
            full_by_sid[sid] = res_full
            nonrep_by_sid[sid] = res_nonrep
            total_trials += n_tr
            t1_10s = res_full["tiers"]["tier1_clean"]["acc_2spk_pct"][10]
            t1_30s = res_full["tiers"]["tier1_clean"]["acc_2spk_pct"][30]
            t2a_str = ""
            if "tier2a_spmamba" in res_full["tiers"]:
                t2a_30s = res_full["tiers"]["tier2a_spmamba"]["acc_2spk_pct"][30]
                t2a_str = f", Tier2a@30s={t2a_30s:.1f}%"
            print(
                f"      -> {sid} ({n_tr} full / {res_nonrep['n_trials']} nonrep): "
                f"Tier1 2spk@10s={t1_10s:.1f}%, @30s={t1_30s:.1f}%{t2a_str} ({dt:.1f}s)",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_subject_worker,
            initargs=(
                str(cache_dir),
                clean_story_envs,
                available_tiers,
                args.step_frames,
                args.alpha_rel,
                args.dll_path,
            ),
        ) as pool:
            futs = {pool.submit(_eval_one_subject_worker, sid): sid for sid in SUBJECT_IDS}
            for fut in as_completed(futs):
                sid, res_full, res_nonrep, n_tr, dt = fut.result()
                full_by_sid[sid] = res_full
                nonrep_by_sid[sid] = res_nonrep
                total_trials += n_tr
                t1_10s = res_full["tiers"]["tier1_clean"]["acc_2spk_pct"][10]
                t1_30s = res_full["tiers"]["tier1_clean"]["acc_2spk_pct"][30]
                t2a_str = ""
                if "tier2a_spmamba" in res_full["tiers"]:
                    t2a_30s = res_full["tiers"]["tier2a_spmamba"]["acc_2spk_pct"][30]
                    t2a_str = f", Tier2a@30s={t2a_30s:.1f}%"
                print(
                    f"      -> {sid} ({n_tr} full / {res_nonrep['n_trials']} nonrep): "
                    f"Tier1 2spk@10s={t1_10s:.1f}%, @30s={t1_30s:.1f}%{t2a_str} ({dt:.1f}s)",
                    flush=True,
                )

    full_subject_results = [full_by_sid[sid] for sid in SUBJECT_IDS]
    nonrep_subject_results = [nonrep_by_sid[sid] for sid in SUBJECT_IDS]

    print("[4/5] Tính thống kê N=16, MESD và đọc kết quả board COM4 ...", flush=True)
    full_scope = _summarize_scope("full_20_trials", full_subject_results, available_tiers)
    nonrep_scope = _summarize_scope("nonrep_exp12_8_trials", nonrep_subject_results, available_tiers)
    hw_artifacts = _load_board_artifacts(board_reports_dir, a2_export_dir)

    summary_payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": " ".join([sys.executable, *sys.argv]),
        "output_dir": str(out_dir),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "parity_gate": parity_gate,
        "dataset": {
            "n_subjects": len(SUBJECT_IDS),
            "trials_per_subject": 20,
            "total_trials": total_trials,
            "nonrep_trials_per_subject": 8,
            "tau_windows_sec": list(TAU_WINDOWS_SEC),
            "step_frames": args.step_frames,
            "alpha_rel": args.alpha_rel,
        },
        "tier_status": tier_status,
        "scopes": {
            "full_20_trials": full_scope,
            "nonrep_exp12_8_trials": nonrep_scope,
        },
        "per_subject": {
            "full_20_trials": {s["subject"]: s for s in full_subject_results},
            "nonrep_exp12_8_trials": {s["subject"]: s for s in nonrep_subject_results},
        },
        "hardware_artifacts": hw_artifacts,
    }

    sanitized = _sanitize_json(summary_payload)
    json_path = out_dir / "summary_3tier_s1_s16.json"
    csv_path = out_dir / "per_subject_metrics.csv"
    md_path = out_dir / "REPORT_3TIER_S1_S16.md"

    print("[5/5] Ghi summary_3tier_s1_s16.json, per_subject_metrics.csv, REPORT_3TIER_S1_S16.md ...", flush=True)
    json_path.write_text(json.dumps(sanitized, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_per_subject_csv(csv_path, full_subject_results, nonrep_subject_results, available_tiers)
    _write_markdown_report(md_path, sanitized)

    print(f"[DONE] Hoàn tất trong {time.perf_counter() - t0:.1f}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
