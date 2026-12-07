"""Đánh giá Leave-One-Trial-Out (LOTO) không rò rỉ dữ liệu trên lõi C99 `sep_aad_step` và kiểm định thống kê N=16."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats

from kul_aad_benchmark.c_aad_bridge import (
    AAD_LAGS,
    AAD_MIN_CORR_FRAMES,
    DEFAULT_DLL_PATH,
    SEP_STEP,
    compile_and_load_sep_core,
    compute_mesd_markov,
    evaluate_sliding_windows,
    run_sep_aad_step_trial,
    train_backward_ridge_c99,
)

TAU_WINDOWS_SEC: tuple[int, ...] = (2, 5, 10, 20, 30)
STEP_FRAMES: int = 62
ALPHA_REL: float = 150.0
FS_ENV: float = 62.5


def _extract_trial_eeg(trial: Mapping[str, Any]) -> np.ndarray:
    if "eeg_62_5" in trial:
        return np.asarray(trial["eeg_62_5"], dtype=np.float32)
    if "eeg" in trial:
        return np.asarray(trial["eeg"], dtype=np.float32)
    raise KeyError("Trial dict thiếu khóa 'eeg_62_5' hoặc 'eeg'.")


def _extract_trial_clean_env_att(
    trial: Mapping[str, Any],
    clean_story_envs: Mapping[str, np.ndarray] | None = None,
) -> np.ndarray:
    if "clean_env_att" in trial:
        return np.asarray(trial["clean_env_att"], dtype=np.float32)
    if "env_att" in trial:
        return np.asarray(trial["env_att"], dtype=np.float32)
    if clean_story_envs is not None and "story_key" in trial and "att_idx" in trial:
        return np.asarray(
            clean_story_envs[trial["story_key"]][int(trial["att_idx"])],
            dtype=np.float32,
        )
    raise KeyError("Không tìm thấy đường bao sạch attended ('clean_env_att'/'env_att' hoặc clean_story_envs).")


def _align_trunc_16(eeg: np.ndarray, env: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n_avail = min(int(eeg.shape[0]), int(env.shape[-1]))
    n_aligned = (n_avail // SEP_STEP) * SEP_STEP
    if n_aligned < AAD_LAGS:
        raise ValueError(f"Trial quá ngắn sau cắt phần dư <16 khung: {n_aligned}")
    if env.ndim == 1:
        return eeg[:n_aligned], env[:n_aligned]
    return eeg[:n_aligned], env[:, :n_aligned]


def _compute_ring8s_accuracy(
    aad_res: Mapping[str, Any],
    att_ch: int,
    unatt_ch: int,
) -> dict[str, float | int]:
    """Tính độ chính xác từ bộ đệm vòng 8.0 s tích hợp trong C99 `sep_aad_step` (sau warm-up >= 62 khung)."""
    n_blocks = int(aad_res["n_blocks"])
    rho_hist = np.asarray(aad_res["rho_hist"], dtype=np.float64)
    prob_hist = np.asarray(aad_res["prob_hist"], dtype=np.float64)
    gain_hist = np.asarray(aad_res["gain_hist"], dtype=np.float64)

    # Trong sep_core.c: ring_count = min(seen - 19, 500); AAD_MIN_CORR_FRAMES = 62 -> blk >= 5
    valid_blocks = [
        b for b in range(n_blocks) if ((b + 1) * SEP_STEP - (AAD_LAGS - 1)) >= AAD_MIN_CORR_FRAMES
    ]
    if not valid_blocks:
        return {
            "n_blocks_valid": 0,
            "rho_correct_2spk": 0,
            "rho_correct_3spk": 0,
            "prob_correct_2spk": 0,
            "prob_correct_3spk": 0,
            "gain_correct_3spk": 0,
            "rho_acc_2spk_pct": float("nan"),
            "rho_acc_3spk_pct": float("nan"),
            "prob_acc_2spk_pct": float("nan"),
            "prob_acc_3spk_pct": float("nan"),
            "gain_acc_3spk_pct": float("nan"),
        }

    idx = np.asarray(valid_blocks, dtype=np.int64)
    rho_v = rho_hist[idx]
    prob_v = prob_hist[idx]
    gain_v = gain_hist[idx]

    rho_c2 = int(np.sum(rho_v[:, att_ch] > rho_v[:, unatt_ch]))
    rho_c3 = int(np.sum(np.argmax(rho_v, axis=1) == att_ch))
    prob_c2 = int(np.sum(prob_v[:, att_ch] > prob_v[:, unatt_ch]))
    prob_c3 = int(np.sum(np.argmax(prob_v, axis=1) == att_ch))
    gain_c3 = int(np.sum(np.argmax(gain_v, axis=1) == att_ch))
    n_v = len(valid_blocks)

    return {
        "n_blocks_valid": n_v,
        "rho_correct_2spk": rho_c2,
        "rho_correct_3spk": rho_c3,
        "prob_correct_2spk": prob_c2,
        "prob_correct_3spk": prob_c3,
        "gain_correct_3spk": gain_c3,
        "rho_acc_2spk_pct": 100.0 * rho_c2 / n_v,
        "rho_acc_3spk_pct": 100.0 * rho_c3 / n_v,
        "prob_acc_2spk_pct": 100.0 * prob_c2 / n_v,
        "prob_acc_3spk_pct": 100.0 * prob_c3 / n_v,
        "gain_acc_3spk_pct": 100.0 * gain_c3 / n_v,
    }


def run_loto_fold(
    trials: Sequence[Mapping[str, Any]],
    held_out_idx: int,
    clean_story_envs: Mapping[str, np.ndarray] | None = None,
    tier_sources: Mapping[str, Mapping[str, Any]] | None = None,
    alpha_rel: float = ALPHA_REL,
    taus: Sequence[int | float] = TAU_WINDOWS_SEC,
    step_frames: int = STEP_FRAMES,
    dll_path: str = DEFAULT_DLL_PATH,
) -> dict[str, Any]:
    """Chạy 1 fold LOTO không rò rỉ: train w[160] chỉ trên j != held_out_idx dùng Clean attended env."""
    if not (0 <= held_out_idx < len(trials)):
        raise IndexError(f"held_out_idx={held_out_idx} ngoài phạm vi [0, {len(trials)})")
    if len(trials) < 2:
        raise ValueError("Cần ít nhất 2 trial để chạy LOTO.")

    train_eegs: list[np.ndarray] = []
    train_envs: list[np.ndarray] = []
    for idx, tr in enumerate(trials):
        if idx == held_out_idx:
            continue
        eeg_j = _extract_trial_eeg(tr)
        env_j = _extract_trial_clean_env_att(tr, clean_story_envs=clean_story_envs)
        eeg_al, env_al = _align_trunc_16(eeg_j, env_j)
        train_eegs.append(eeg_al)
        train_envs.append(env_al)

    w = train_backward_ridge_c99(train_eegs, train_envs, alpha_rel=alpha_rel)
    out: dict[str, Any] = {
        "held_out_idx": int(held_out_idx),
        "n_train_trials": len(train_eegs),
        "w": w,
        "tier_results": {},
    }

    if tier_sources is None:
        return out

    test_tr = trials[held_out_idx]
    test_eeg = _extract_trial_eeg(test_tr)
    story_key = test_tr["story_key"]
    att_idx = int(test_tr["att_idx"])
    unatt_idx = int(test_tr["unatt_idx"])

    for tier_id, t_cfg in tier_sources.items():
        story_map = t_cfg["stories"]
        if story_key not in story_map:
            continue
        s_entry = story_map[story_key]
        envs_3ch = np.asarray(s_entry["envs"], dtype=np.float32)
        global_perm = s_entry.get("global_perm", (0, 1, 2))
        att_ch = int(global_perm[att_idx])
        unatt_ch = int(global_perm[unatt_idx])

        aad_res = run_sep_aad_step_trial(w, test_eeg, envs_3ch, dll_path=dll_path)
        win_res = evaluate_sliding_windows(
            aad_res["e_hat"],
            aad_res["env_bp"],
            att_ch=att_ch,
            unatt_ch=unatt_ch,
            taus=taus,
            fs=FS_ENV,
            step_frames=step_frames,
        )
        ring_res = _compute_ring8s_accuracy(aad_res, att_ch=att_ch, unatt_ch=unatt_ch)
        out["tier_results"][tier_id] = {
            "story_key": story_key,
            "att_ch": att_ch,
            "unatt_ch": unatt_ch,
            "n_blocks": int(aad_res["n_blocks"]),
            "n_frames_aligned": int(aad_res["n_frames_aligned"]),
            "n_frames_dropped": int(aad_res["n_frames_dropped"]),
            "windows": win_res,
            "ring_8s": ring_res,
        }

    return out


def evaluate_subject_loto(
    subject_id: str,
    trials: Sequence[Mapping[str, Any]],
    clean_story_envs: Mapping[str, np.ndarray],
    tier_sources: Mapping[str, Mapping[str, Any]],
    taus: Sequence[int | float] = TAU_WINDOWS_SEC,
    step_frames: int = STEP_FRAMES,
    alpha_rel: float = ALPHA_REL,
    dll_path: str = DEFAULT_DLL_PATH,
) -> dict[str, Any]:
    """Đánh giá trọn bộ LOTO trên 1 đối tượng qua tất cả các tầng có sẵn, dùng chung w[160] ở mỗi fold."""
    compile_and_load_sep_core(dll_path=dll_path)

    tier_ids = list(tier_sources.keys())
    agg: dict[str, dict[str, Any]] = {}
    for tid in tier_ids:
        agg[tid] = {
            "windows": {
                tau: {
                    "n_windows": 0,
                    "correct_2spk": 0,
                    "correct_3spk": 0,
                    "r_att_weighted_sum": 0.0,
                    "r_unatt_weighted_sum": 0.0,
                }
                for tau in taus
            },
            "ring_8s": {
                "n_blocks_valid": 0,
                "rho_correct_2spk": 0,
                "rho_correct_3spk": 0,
                "prob_correct_2spk": 0,
                "prob_correct_3spk": 0,
                "gain_correct_3spk": 0,
            },
            "n_trials_eval": 0,
            "n_frames_aligned_total": 0,
            "n_frames_dropped_total": 0,
            "trial_details": [],
        }

    for fold_idx in range(len(trials)):
        fold_out = run_loto_fold(
            trials=trials,
            held_out_idx=fold_idx,
            clean_story_envs=clean_story_envs,
            tier_sources=tier_sources,
            alpha_rel=alpha_rel,
            taus=taus,
            step_frames=step_frames,
            dll_path=dll_path,
        )
        tr_meta = trials[fold_idx]
        for tid, tres in fold_out["tier_results"].items():
            a = agg[tid]
            a["n_trials_eval"] += 1
            a["n_frames_aligned_total"] += int(tres["n_frames_aligned"])
            a["n_frames_dropped_total"] += int(tres["n_frames_dropped"])

            for tau in taus:
                wres = tres["windows"][tau]
                nw = int(wres["n_windows"])
                if nw > 0:
                    a["windows"][tau]["n_windows"] += nw
                    a["windows"][tau]["correct_2spk"] += int(wres["correct_2spk"])
                    a["windows"][tau]["correct_3spk"] += int(wres["correct_3spk"])
                    a["windows"][tau]["r_att_weighted_sum"] += float(wres["r_att_mean"]) * nw
                    a["windows"][tau]["r_unatt_weighted_sum"] += float(wres["r_unatt_mean"]) * nw

            rres = tres["ring_8s"]
            a["ring_8s"]["n_blocks_valid"] += int(rres["n_blocks_valid"])
            a["ring_8s"]["rho_correct_2spk"] += int(rres["rho_correct_2spk"])
            a["ring_8s"]["rho_correct_3spk"] += int(rres["rho_correct_3spk"])
            a["ring_8s"]["prob_correct_2spk"] += int(rres["prob_correct_2spk"])
            a["ring_8s"]["prob_correct_3spk"] += int(rres["prob_correct_3spk"])
            a["ring_8s"]["gain_correct_3spk"] += int(rres["gain_correct_3spk"])

            a["trial_details"].append(
                {
                    "trial_idx": fold_idx,
                    "trial_id": int(tr_meta.get("trial_id", fold_idx + 1)),
                    "experiment": int(tr_meta.get("experiment", 0)),
                    "story_key": tr_meta["story_key"],
                    "condition": tr_meta.get("condition", ""),
                    "n_frames_aligned": int(tres["n_frames_aligned"]),
                    "n_frames_dropped": int(tres["n_frames_dropped"]),
                    "ring_8s_rho_2spk_pct": float(rres["rho_acc_2spk_pct"]),
                    "ring_8s_rho_3spk_pct": float(rres["rho_acc_3spk_pct"]),
                    "ring_8s_prob_3spk_pct": float(rres["prob_acc_3spk_pct"]),
                    "tau_10s_2spk_pct": (
                        100.0 * float(tres["windows"][10]["acc_2spk"])
                        if 10 in tres["windows"] and np.isfinite(tres["windows"][10]["acc_2spk"])
                        else float("nan")
                    ),
                }
            )

    subject_summary: dict[str, Any] = {
        "subject": subject_id,
        "n_trials": len(trials),
        "tiers": {},
    }

    for tid in tier_ids:
        a = agg[tid]
        acc_2spk_pct: dict[int | float, float] = {}
        acc_3spk_pct: dict[int | float, float] = {}
        acc_2spk_frac: dict[int | float, float] = {}
        r_att_mean_by_tau: dict[int | float, float] = {}
        r_unatt_mean_by_tau: dict[int | float, float] = {}
        n_windows_by_tau: dict[int | float, int] = {}

        for tau in taus:
            wt = a["windows"][tau]
            nw = int(wt["n_windows"])
            n_windows_by_tau[tau] = nw
            if nw > 0:
                f2 = float(wt["correct_2spk"] / nw)
                f3 = float(wt["correct_3spk"] / nw)
                acc_2spk_frac[tau] = f2
                acc_2spk_pct[tau] = 100.0 * f2
                acc_3spk_pct[tau] = 100.0 * f3
                r_att_mean_by_tau[tau] = float(wt["r_att_weighted_sum"] / nw)
                r_unatt_mean_by_tau[tau] = float(wt["r_unatt_weighted_sum"] / nw)
            else:
                acc_2spk_frac[tau] = float("nan")
                acc_2spk_pct[tau] = float("nan")
                acc_3spk_pct[tau] = float("nan")
                r_att_mean_by_tau[tau] = float("nan")
                r_unatt_mean_by_tau[tau] = float("nan")

        mesd_info = compute_mesd_markov(acc_2spk_frac)
        nv_blk = int(a["ring_8s"]["n_blocks_valid"])
        ring_summary = {
            "n_blocks_valid": nv_blk,
            "rho_acc_2spk_pct": 100.0 * a["ring_8s"]["rho_correct_2spk"] / nv_blk if nv_blk > 0 else float("nan"),
            "rho_acc_3spk_pct": 100.0 * a["ring_8s"]["rho_correct_3spk"] / nv_blk if nv_blk > 0 else float("nan"),
            "prob_acc_2spk_pct": 100.0 * a["ring_8s"]["prob_correct_2spk"] / nv_blk if nv_blk > 0 else float("nan"),
            "prob_acc_3spk_pct": 100.0 * a["ring_8s"]["prob_correct_3spk"] / nv_blk if nv_blk > 0 else float("nan"),
            "gain_acc_3spk_pct": 100.0 * a["ring_8s"]["gain_correct_3spk"] / nv_blk if nv_blk > 0 else float("nan"),
        }

        subject_summary["tiers"][tid] = {
            "n_trials_eval": a["n_trials_eval"],
            "n_frames_aligned_total": a["n_frames_aligned_total"],
            "n_frames_dropped_total": a["n_frames_dropped_total"],
            "n_windows_by_tau": n_windows_by_tau,
            "acc_2spk_pct": acc_2spk_pct,
            "acc_3spk_pct": acc_3spk_pct,
            "r_att_mean_by_tau": r_att_mean_by_tau,
            "r_unatt_mean_by_tau": r_unatt_mean_by_tau,
            "mesd": mesd_info,
            "ring_8s": ring_summary,
            "trial_details": a["trial_details"],
        }

    return subject_summary


def holm_bonferroni(p_values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Hiệu chỉnh đa kiểm định step-down Holm-Bonferroni."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.empty(0, dtype=np.float64)
    p_clean = np.where(np.isfinite(p), np.clip(p, 0.0, 1.0), 1.0)
    order = np.argsort(p_clean, kind="mergesort")
    adj_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for k, idx in enumerate(order):
        val = min(1.0, float(m - k) * float(p_clean[idx]))
        running_max = max(running_max, val)
        adj_sorted[k] = running_max
    out = np.empty(m, dtype=np.float64)
    out[order] = adj_sorted
    return out


def compute_tau_stats(
    scores_by_tau: Mapping[int | float, Sequence[float] | np.ndarray],
    chance: float = 50.0,
) -> dict[int | float, dict[str, float | int]]:
    """Kiểm định 1 phía vượt ngưỡng ngẫu nhiên: t-test + Wilcoxon (`zero_method='wilcox'`) + Holm-Bonferroni + Cohen's d."""
    taus = list(scores_by_tau.keys())
    raw_entries: list[dict[str, float | int]] = []

    for tau in taus:
        arr = np.asarray(scores_by_tau[tau], dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        n = int(arr.size)
        if n == 0:
            raw_entries.append(
                {
                    "n": 0,
                    "chance": float(chance),
                    "mean": float("nan"),
                    "std": float("nan"),
                    "cohens_d": 0.0,
                    "t_stat": 0.0,
                    "ttest_p_raw": 1.0,
                    "w_stat": 0.0,
                    "wilcoxon_p_raw": 1.0,
                }
            )
            continue

        mean_val = float(np.mean(arr))
        std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
        diffs = arr - float(chance)
        cohens_d = float((mean_val - float(chance)) / std_val) if std_val > 1e-12 else 0.0

        # One-sample t-test (alternative="greater"), có bảo vệ hiệu số 0
        if n < 2 or np.allclose(diffs, 0.0, atol=1e-12):
            t_stat = 0.0
            t_p = 1.0
        elif std_val <= 1e-12:
            if mean_val > float(chance) + 1e-12:
                t_stat = float("inf")
                t_p = 0.0
            else:
                t_stat = float("-inf")
                t_p = 1.0
        else:
            t_res = stats.ttest_1samp(arr, popmean=float(chance), alternative="greater")
            t_stat = float(t_res.statistic) if np.isfinite(t_res.statistic) else 0.0
            t_p = float(t_res.pvalue) if np.isfinite(t_res.pvalue) else 1.0

        # Wilcoxon signed-rank (zero_method="wilcox", alternative="greater"), có bảo vệ hiệu số 0
        nonzero_diffs = diffs[np.abs(diffs) > 1e-12]
        if nonzero_diffs.size == 0:
            w_stat = 0.0
            w_p = 1.0
        else:
            w_res = stats.wilcoxon(diffs, zero_method="wilcox", alternative="greater")
            w_stat = float(w_res.statistic) if np.isfinite(w_res.statistic) else 0.0
            w_p = float(w_res.pvalue) if np.isfinite(w_res.pvalue) else 1.0

        raw_entries.append(
            {
                "n": n,
                "chance": float(chance),
                "mean": mean_val,
                "std": std_val,
                "cohens_d": cohens_d,
                "t_stat": t_stat,
                "ttest_p_raw": t_p,
                "w_stat": w_stat,
                "wilcoxon_p_raw": w_p,
            }
        )

    t_holm = holm_bonferroni([float(e["ttest_p_raw"]) for e in raw_entries])
    w_holm = holm_bonferroni([float(e["wilcoxon_p_raw"]) for e in raw_entries])

    out: dict[int | float, dict[str, float | int]] = {}
    for idx, tau in enumerate(taus):
        entry = dict(raw_entries[idx])
        entry["ttest_p_holm"] = float(t_holm[idx])
        entry["wilcoxon_p_holm"] = float(w_holm[idx])
        out[tau] = entry
    return out
