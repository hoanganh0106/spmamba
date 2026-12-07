"""Cầu nối ctypes tới lõi C99 sep_core.c cho pipeline Ear-EEG AAD (LOTO + MESD)."""

from __future__ import annotations

import ctypes
import math
import os
import shutil
import subprocess
from typing import Iterable, Mapping, Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal
import torch

from k210_streaming.frontend import FrontendConfig, analyze

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEP_CORE_C = os.path.join(ROOT, "k210_firmware", "c", "sep_core.c")
SEP_CORE_H = os.path.join(ROOT, "k210_firmware", "c", "sep_core.h")
DEFAULT_DLL_PATH = os.path.join(
    ROOT, "output_k210", "kul_aad_3tier_s1_s16", "cache", "sep_core.dll"
)

SEP_STEP = 16
AAD_CH = 8
AAD_LAGS = 20
AAD_HIST = AAD_LAGS - 1 + SEP_STEP  # 35
AAD_RING = 500
AAD_MIN_CORR_FRAMES = 62
ENV_BINS = np.arange(5, 128, 2)

# Butterworth 0.5-8.0 Hz bậc 4 tại fs = 62.5 Hz (khớp nguyên văn sep_core.c:147-150)
SOS_C99 = np.array(
    [
        [
            0.09131490043583199,
            0.18262980087166397,
            0.09131490043583199,
            1.0,
            -0.9895961683731845,
            0.37285773432108604,
        ],
        [
            1.0,
            -2.0,
            1.0,
            1.0,
            -1.9297133221441947,
            0.9324344457672739,
        ],
    ],
    dtype=np.float64,
)


class Aad(ctypes.Structure):
    """Phản chiếu chính xác struct sep_aad_t trong k210_firmware/c/sep_core.h."""

    _fields_ = [
        ("w", ctypes.c_float * (AAD_LAGS * AAD_CH)),
        ("eeg_bq", ctypes.c_double * (AAD_CH * 4)),
        ("env_bq", ctypes.c_double * (3 * 4)),
        ("eeg_hist", ctypes.c_double * (AAD_HIST * AAD_CH)),
        ("env_delay", ctypes.c_double * (3 * AAD_HIST)),
        ("env_ring", ctypes.c_double * (3 * AAD_RING)),
        ("hat_ring", ctypes.c_double * AAD_RING),
        ("seen", ctypes.c_int),
        ("ring_pos", ctypes.c_int),
        ("ring_count", ctypes.c_int),
        ("prob", ctypes.c_double * 3),
        ("gain", ctypes.c_double * 3),
        ("rho", ctypes.c_double * 3),
    ]


_LIB_CACHE: dict[str, ctypes.CDLL] = {}


def compile_and_load_sep_core(
    dll_path: str = DEFAULT_DLL_PATH, force_recompile: bool = False
) -> ctypes.CDLL:
    """Biên dịch sep_core.c thành DLL C99 chuẩn và nạp qua ctypes."""
    abs_dll = os.path.abspath(dll_path)
    if not force_recompile and abs_dll in _LIB_CACHE:
        return _LIB_CACHE[abs_dll]

    os.makedirs(os.path.dirname(abs_dll), exist_ok=True)
    src_mtime = max(os.path.getmtime(SEP_CORE_C), os.path.getmtime(SEP_CORE_H))
    need_compile = (
        force_recompile
        or not os.path.isfile(abs_dll)
        or os.path.getmtime(abs_dll) < src_mtime
    )
    if need_compile:
        gcc = shutil.which("gcc")
        if gcc is None:
            raise RuntimeError("Không tìm thấy trình biên dịch gcc trong PATH.")
        tmp_dll = f"{abs_dll}.tmp.{os.getpid()}.dll"
        cmd = [
            gcc,
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-o",
            tmp_dll,
            SEP_CORE_C,
        ]
        subprocess.run(cmd, check=True)
        os.replace(tmp_dll, abs_dll)

    lib = ctypes.CDLL(abs_dll)
    lib.sep_aad_reset.argtypes = [ctypes.POINTER(Aad)]
    lib.sep_aad_reset.restype = None
    lib.sep_aad_load.argtypes = [ctypes.POINTER(Aad), ctypes.POINTER(ctypes.c_float)]
    lib.sep_aad_load.restype = None
    lib.sep_aad_step.argtypes = [
        ctypes.POINTER(Aad),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.sep_aad_step.restype = None
    _LIB_CACHE[abs_dll] = lib
    return lib


def extract_envelopes_from_wav(
    wav_3ch: np.ndarray | torch.Tensor, cfg: FrontendConfig = FrontendConfig()
) -> np.ndarray:
    """Trích đường bao 62.5 Hz theo luật mũ 0.6 trên 62 bin lẻ [5..127 step 2]."""
    wav_t = torch.as_tensor(wav_3ch, dtype=torch.float32)
    squeeze_1d = wav_t.ndim == 1
    if squeeze_1d:
        wav_t = wav_t.unsqueeze(0)
    with torch.no_grad():
        spec = analyze(wav_t, cfg)
        mag = spec[..., ENV_BINS, :].abs().cpu().numpy().astype(np.float64)
        env = np.power(np.clip(mag, 0.0, None), 0.6).sum(axis=-2).astype(np.float32)
    return env[0] if squeeze_1d else env


def extract_envelopes_from_masks(
    mix_mag: np.ndarray | torch.Tensor, masks: np.ndarray | torch.Tensor
) -> np.ndarray:
    """Tính đường bao 62.5 Hz khớp sep_extract_envelopes từ biên độ STFT và mặt nạ."""
    mag_np = np.asarray(mix_mag, dtype=np.float64)
    masks_np = np.asarray(masks, dtype=np.float64)
    if mag_np.ndim != 2 or masks_np.ndim != 3:
        raise ValueError(
            f"Kỳ vọng mix_mag (F, T) và masks (3, F, T), nhận {mag_np.shape} và {masks_np.shape}"
        )
    mag_bins = np.clip(mag_np[ENV_BINS, :], 0.0, None)
    mask_bins = np.clip(masks_np[:, ENV_BINS, :], 0.0, None)
    env = (np.power(mask_bins, 0.6) * np.power(mag_bins, 0.6)[None, :, :]).sum(axis=1)
    return env.astype(np.float32)


def train_backward_ridge_c99(
    train_trials_eeg_62_5: Sequence[np.ndarray],
    train_trials_clean_att_env: Sequence[np.ndarray],
    alpha_rel: float = 150.0,
) -> np.ndarray:
    """Huấn luyện Backward Ridge 20 trễ x 8 kênh khớp 100% lọc nhân quả C99."""
    if len(train_trials_eeg_62_5) != len(train_trials_clean_att_env):
        raise ValueError("Số trial EEG và số trial đường bao train không khớp.")
    if len(train_trials_eeg_62_5) == 0:
        raise ValueError("Tập train LOTO rỗng.")

    n_feat = AAD_LAGS * AAD_CH
    rtr = np.zeros((n_feat, n_feat), dtype=np.float64)
    rty = np.zeros(n_feat, dtype=np.float64)
    total_rows = 0

    for eeg_raw, env_raw in zip(train_trials_eeg_62_5, train_trials_clean_att_env):
        eeg_arr = np.asarray(eeg_raw, dtype=np.float64)
        env_arr = np.asarray(env_raw, dtype=np.float64)
        if eeg_arr.ndim != 2 or eeg_arr.shape[1] != AAD_CH:
            raise ValueError(f"Kỳ vọng EEG (T, 8), nhận {eeg_arr.shape}")
        if env_arr.ndim != 1:
            raise ValueError(f"Kỳ vọng đường bao 1D (T,), nhận {env_arr.shape}")

        n = min(eeg_arr.shape[0], env_arr.shape[0])
        if n < AAD_LAGS:
            continue

        car = eeg_arr[:n] - eeg_arr[:n].mean(axis=1, keepdims=True)
        eeg_bp = signal.sosfilt(SOS_C99, car, axis=0)
        env_bp = signal.sosfilt(SOS_C99, env_arr[:n], axis=0)

        eeg_bp = eeg_bp / (np.std(eeg_bp) + 1e-12)
        env_bp = env_bp / (np.std(env_bp) + 1e-12)

        # sliding_window_view(eeg_bp, 20, axis=0) -> (n - 19, 8, 20)
        # Chuyển trục sang (n - 19, 20, 8) để khớp chỉ số w[lag * 8 + ch].
        win = sliding_window_view(eeg_bp, AAD_LAGS, axis=0).transpose(0, 2, 1)
        x_mat = np.ascontiguousarray(win.reshape(-1, n_feat))
        y_vec = env_bp[: n - (AAD_LAGS - 1)]

        rtr += x_mat.T @ x_mat
        rty += x_mat.T @ y_vec
        total_rows += x_mat.shape[0]

    if total_rows == 0:
        raise ValueError("Không có khung hợp lệ (>= 20) để huấn luyện Ridge.")

    lam = float(alpha_rel) * (np.trace(rtr) / float(n_feat))
    reg_mat = rtr + lam * np.eye(n_feat, dtype=np.float64)
    w = np.linalg.solve(reg_mat, rty)
    return w.astype(np.float32)


def run_sep_aad_step_trial(
    w: np.ndarray,
    eeg_62_5: np.ndarray,
    envs_3ch: np.ndarray,
    dll_path: str = DEFAULT_DLL_PATH,
) -> dict[str, np.ndarray | int]:
    """Chạy C99 sep_aad_step từng khối 16 khung (cắt phần dư <16 khung, không zero-pad)."""
    w_f32 = np.ascontiguousarray(w, dtype=np.float32).reshape(-1)
    if w_f32.shape[0] != AAD_LAGS * AAD_CH:
        raise ValueError(f"Kỳ vọng w có 160 trọng số, nhận {w_f32.shape[0]}")

    eeg_f32 = np.asarray(eeg_62_5, dtype=np.float32)
    envs_f32 = np.asarray(envs_3ch, dtype=np.float32)
    if eeg_f32.ndim != 2 or eeg_f32.shape[1] != AAD_CH:
        raise ValueError(f"Kỳ vọng EEG (T, 8), nhận {eeg_f32.shape}")
    if envs_f32.ndim != 2 or envs_f32.shape[0] != 3:
        raise ValueError(f"Kỳ vọng envs (3, T), nhận {envs_f32.shape}")

    n_avail = min(eeg_f32.shape[0], envs_f32.shape[1])
    n_blocks = n_avail // SEP_STEP
    n_frames_aligned = n_blocks * SEP_STEP
    n_frames_dropped = n_avail - n_frames_aligned

    if n_blocks == 0 or n_frames_aligned < AAD_LAGS:
        raise ValueError(f"Trial quá ngắn sau căn chỉnh 16 khung: {n_frames_aligned}")

    lib = compile_and_load_sep_core(dll_path=dll_path)
    aad = Aad()
    lib.sep_aad_load(ctypes.byref(aad), w_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))

    n_valid = n_frames_aligned - (AAD_LAGS - 1)
    e_hat_out = np.empty(n_valid, dtype=np.float64)
    env_bp_out = np.empty((3, n_valid), dtype=np.float64)
    rho_hist = np.empty((n_blocks, 3), dtype=np.float64)
    prob_hist = np.empty((n_blocks, 3), dtype=np.float64)
    gain_hist = np.empty((n_blocks, 3), dtype=np.float64)

    write_idx = 0
    for block in range(n_blocks):
        t0 = block * SEP_STEP
        t1 = t0 + SEP_STEP
        eeg_blk = np.ascontiguousarray(eeg_f32[t0:t1], dtype=np.float32)
        env_blk = np.ascontiguousarray(envs_f32[:, t0:t1], dtype=np.float32)

        prev_seen = int(aad.seen)
        prev_pos = int(aad.ring_pos)
        lib.sep_aad_step(
            ctypes.byref(aad),
            eeg_blk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            env_blk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )

        cur_seen = int(aad.seen)
        new_count = cur_seen - max(prev_seen, AAD_LAGS - 1)
        if new_count > 0:
            for j in range(new_count):
                ridx = (prev_pos + j) % AAD_RING
                e_hat_out[write_idx] = aad.hat_ring[ridx]
                env_bp_out[0, write_idx] = aad.env_ring[0 * AAD_RING + ridx]
                env_bp_out[1, write_idx] = aad.env_ring[1 * AAD_RING + ridx]
                env_bp_out[2, write_idx] = aad.env_ring[2 * AAD_RING + ridx]
                write_idx += 1

        rho_hist[block] = aad.rho[:]
        prob_hist[block] = aad.prob[:]
        gain_hist[block] = aad.gain[:]

    if write_idx != n_valid:
        raise RuntimeError(
            f"Sai lệch số mẫu trích từ ring buffer C99: {write_idx} != {n_valid}"
        )

    return {
        "e_hat": e_hat_out,
        "env_bp": env_bp_out,
        "rho_hist": rho_hist,
        "prob_hist": prob_hist,
        "gain_hist": gain_hist,
        "n_blocks": n_blocks,
        "n_frames_aligned": n_frames_aligned,
        "n_frames_dropped": n_frames_dropped,
    }


def _pearson_vec(a: np.ndarray, b: np.ndarray) -> float:
    da = a - a.mean()
    db = b - b.mean()
    denom = math.sqrt(float((da * da).sum()) * float((db * db).sum()))
    if denom < 1e-12:
        return 0.0
    return float((da * db).sum() / denom)


def evaluate_sliding_windows(
    e_hat: np.ndarray,
    env_bp: np.ndarray,
    att_ch: int,
    unatt_ch: int,
    taus: Iterable[float | int] = (2, 5, 10, 20, 30),
    fs: float = 62.5,
    step_frames: int = 62,
) -> dict[float | int, dict[str, float | int]]:
    """Đánh giá tương quan 2-speaker (50%) và 3-channel (33.3%) trên cửa sổ trượt."""
    e_hat_arr = np.asarray(e_hat, dtype=np.float64)
    env_arr = np.asarray(env_bp, dtype=np.float64)
    if e_hat_arr.ndim != 1 or env_arr.ndim != 2 or env_arr.shape[0] != 3:
        raise ValueError("Kích thước e_hat/env_bp không hợp lệ.")
    if att_ch not in (0, 1, 2) or unatt_ch not in (0, 1, 2) or att_ch == unatt_ch:
        raise ValueError(f"Chỉ số kênh att_ch={att_ch}, unatt_ch={unatt_ch} không hợp lệ.")

    n_valid = min(e_hat_arr.shape[0], env_arr.shape[1])
    results: dict[float | int, dict[str, float | int]] = {}

    for tau in taus:
        win_len = int(round(float(tau) * fs))
        if win_len <= 1 or n_valid < win_len:
            results[tau] = {
                "win_len": win_len,
                "n_windows": 0,
                "correct_2spk": 0,
                "correct_3spk": 0,
                "acc_2spk": float("nan"),
                "acc_3spk": float("nan"),
                "r_att_mean": float("nan"),
                "r_unatt_mean": float("nan"),
            }
            continue

        c2 = 0
        c3 = 0
        n_win = 0
        r_att_sum = 0.0
        r_unatt_sum = 0.0

        for s in range(0, n_valid - win_len + 1, step_frames):
            e_win = e_hat_arr[s : s + win_len]
            r0 = _pearson_vec(e_win, env_arr[0, s : s + win_len])
            r1 = _pearson_vec(e_win, env_arr[1, s : s + win_len])
            r2 = _pearson_vec(e_win, env_arr[2, s : s + win_len])
            rs = (r0, r1, r2)

            r_att = rs[att_ch]
            r_unatt = rs[unatt_ch]
            if r_att > r_unatt:
                c2 += 1
            if int(np.argmax(rs)) == att_ch:
                c3 += 1
            r_att_sum += r_att
            r_unatt_sum += r_unatt
            n_win += 1

        results[tau] = {
            "win_len": win_len,
            "n_windows": n_win,
            "correct_2spk": c2,
            "correct_3spk": c3,
            "acc_2spk": float(c2 / n_win) if n_win > 0 else float("nan"),
            "acc_3spk": float(c3 / n_win) if n_win > 0 else float("nan"),
            "r_att_mean": float(r_att_sum / n_win) if n_win > 0 else float("nan"),
            "r_unatt_mean": float(r_unatt_sum / n_win) if n_win > 0 else float("nan"),
        }

    return results


def compute_mesd_markov(
    acc_by_tau: Mapping[float | int, float],
    p0_threshold: float = 0.8,
    target_gain_ratio: float = 0.65,
    max_states: int = 30,
) -> dict[str, float | int | bool | None]:
    """Tính MESD theo công thức xích Markov Geirnaert et al. (IEEE TNSRE 2020)."""
    best_esd = float("inf")
    best_tau: float | int | None = None
    best_n: int | None = None
    best_p_high: float | None = None

    for tau, acc in acc_by_tau.items():
        if not np.isfinite(acc):
            continue
        p = float(np.clip(acc, 0.0, 0.9999))
        if p <= 0.505:
            continue
        q = 1.0 - p

        for n_states in range(2, max_states + 1):
            p_mat = np.zeros((n_states, n_states), dtype=np.float64)
            p_mat[0, 0] = q
            p_mat[0, 1] = p
            for i in range(1, n_states - 1):
                p_mat[i, i - 1] = q
                p_mat[i, i + 1] = p
            p_mat[n_states - 1, n_states - 2] = q
            p_mat[n_states - 1, n_states - 1] = p

            # Giải phân bố dừng (P^T - I) pi = 0, sum(pi) = 1
            a_stat = p_mat.T - np.eye(n_states, dtype=np.float64)
            a_stat[-1, :] = 1.0
            b_stat = np.zeros(n_states, dtype=np.float64)
            b_stat[-1] = 1.0
            pi = np.linalg.solve(a_stat, b_stat)

            s_min = int(math.ceil(target_gain_ratio * float(n_states - 1)))
            p_high = float(pi[s_min:].sum())
            if p_high < p0_threshold:
                continue

            q_trans = p_mat[: n_states - 1, : n_states - 1]
            t_hit = np.linalg.solve(
                np.eye(n_states - 1, dtype=np.float64) - q_trans,
                np.ones(n_states - 1, dtype=np.float64),
            ) * float(tau)
            esd = float(t_hit[0])
            if esd < best_esd:
                best_esd = esd
                best_tau = tau
                best_n = n_states
                best_p_high = p_high

    return {
        "mesd_sec": best_esd,
        "opt_tau": best_tau,
        "opt_states": best_n,
        "opt_p_high": best_p_high,
        "feasible": best_esd < float("inf"),
    }
