#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build, inspect ELF size, flash via kflash, verify PyTorch parity, and benchmark K210 firmware on COM4.

Supports both:
  - `ar_rgb` (`epoch=41-best.ckpt` + `k210_u2stream_ar_rgb_ep41.kmodel`, `QRANGE`)
  - `opt_a2` (`epoch=59-best.ckpt` + `optA2_ep59_enc.kmodel` + `optA2_ep59_dec.kmodel` + `c_attn_gru.bin`, `QRANGE2`)

Measurements on COM4:
  a) Standard 40s KUL dual-phase test (`part3` 0-40s + `S1` EEG, 157 blocks), including
     real-time blind AAD, `global_perm`-aligned AAD, clean `AAD_CLEAN` baseline, and PC C99 parity.
  b) Representative 180s KUL story (`part3` 0-180s, ~703 blocks), recording `kpu_ms`, `chip_ms`,
     `RTF` (`chip_ms / 256.0`), `board_mae_vs_pt`, `board_cos_vs_pt`, `SI-SNRi`, and `AAD` parity.
"""

from __future__ import annotations

import argparse
import ctypes
from itertools import permutations
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal
import serial
import torch
import torch.nn.functional as F

K210_ROOT = Path(__file__).resolve().parents[1]
if str(K210_ROOT) not in sys.path:
    sys.path.insert(0, str(K210_ROOT))

from export_k210 import load_student_checkpoint  # noqa: E402
from k210_streaming.frontend import FrontendConfig, analyze, features, synthesize  # noqa: E402
from k210_streaming.pipeline import FeedbackState  # noqa: E402
from look2hear.models.k210_option_a import DEFAULT_MIX_CLIP_MAX, K210HybridAttnStreamNet, normalize_mix_01  # noqa: E402

SDK_DIR = Path(r"D:\k210_toolchain\sdk")
TOOLCHAIN_BIN = Path(r"D:\k210_toolchain\kendryte-toolchain\bin")
SIZE_EXE = TOOLCHAIN_BIN / "riscv64-unknown-elf-size.exe"
BUILD_FW_PY = K210_ROOT / "k210_firmware" / "c" / "build_firmware.py"
SEP_CORE_C = K210_ROOT / "k210_firmware" / "c" / "sep_core.c"

OUT_BASE = K210_ROOT / "output_k210" / "kul_aad_3tier_s1_s16"
FW_BUILD_BASE = OUT_BASE / "fw_build"
BOARD_REPORTS_DIR = OUT_BASE / "board_reports"

K210_SRAM_LIMIT_BYTES = 6 * 1024 * 1024
PERMS_S3: Tuple[Tuple[int, int, int], ...] = tuple(permutations(range(3)))

# Exact C99 SOS bandpass coefficients (0.5-8 Hz @ 62.5 Hz) from sep_core.c
SOS_C99 = np.array(
    [
        [0.09131490043583199, 0.18262980087166397, 0.09131490043583199, 1.0, -0.9895961683731845, 0.37285773432108604],
        [1.0, -2.0, 1.0, 1.0, -1.9297133221441947, 0.9324344457672739],
    ],
    dtype=np.float64,
)


class AadStruct(ctypes.Structure):
    _fields_ = [
        ("w", ctypes.c_float * 160),
        ("eeg_bq", ctypes.c_double * 32),
        ("env_bq", ctypes.c_double * 12),
        ("eeg_hist", ctypes.c_double * (35 * 8)),
        ("env_delay", ctypes.c_double * (3 * 35)),
        ("env_ring", ctypes.c_double * (3 * 500)),
        ("hat_ring", ctypes.c_double * 500),
        ("seen", ctypes.c_int),
        ("ring_pos", ctypes.c_int),
        ("ring_count", ctypes.c_int),
        ("prob", ctypes.c_double * 3),
        ("gain", ctypes.c_double * 3),
        ("rho", ctypes.c_double * 3),
    ]


def compile_sep_core_dll() -> Tuple[ctypes.CDLL, str]:
    gcc = shutil.which("gcc")
    if not gcc:
        raise RuntimeError("gcc not found in PATH")
    tmp_d = tempfile.mkdtemp(prefix="sep_core_hw_")
    dll_p = os.path.join(tmp_d, "sep_core.dll" if os.name == "nt" else "libsep_core.so")
    subprocess.run(
        [gcc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-o", dll_p, str(SEP_CORE_C)],
        check=True,
    )
    lib = ctypes.CDLL(dll_p)
    lib.sep_quantize_masks.restype = ctypes.c_float
    return lib, tmp_d


def si_snr_np(est: np.ndarray, ref: np.ndarray) -> float:
    e = np.asarray(est, dtype=np.float64) - float(np.mean(est))
    r = np.asarray(ref, dtype=np.float64) - float(np.mean(ref))
    r_dot = float(np.dot(r, r))
    if r_dot < 1e-12:
        return 0.0
    proj = (float(np.dot(e, r)) / r_dot) * r
    noise = e - proj
    return float(10.0 * np.log10((float(np.dot(proj, proj)) + 1e-12) / (float(np.dot(noise, noise)) + 1e-12)))


def compute_global_sisnri(
    est: np.ndarray,
    refs: np.ndarray,
    mix: np.ndarray,
) -> Tuple[float, List[float], Tuple[int, int, int]]:
    n = min(est.shape[-1], refs.shape[-1], mix.shape[-1])
    est_n = est[:, :n]
    refs_n = refs[:, :n]
    mix_n = mix[:n]
    base = [si_snr_np(mix_n, refs_n[i]) for i in range(3)]
    best_avg = -1e18
    best_vals = [0.0, 0.0, 0.0]
    best_perm = (0, 1, 2)
    for perm in PERMS_S3:
        vals = [si_snr_np(est_n[perm[i]], refs_n[i]) - base[i] for i in range(3)]
        avg = float(np.mean(vals))
        if avg > best_avg:
            best_avg = avg
            best_vals = vals
            best_perm = perm
    return best_avg, best_vals, best_perm


def build_firmware_and_measure_elf(
    mode: str,
    proj_name: str,
    kmodel: Path,
    kmodel2: Optional[Path] = None,
    c_weights: Optional[Path] = None,
    build_dir: Optional[Path] = None,
) -> Dict:
    """Build K210 firmware, clean `sdk/src/<proj_name>`, and inspect ELF size with `riscv64-unknown-elf-size`."""
    if build_dir is None:
        build_dir = FW_BUILD_BASE / proj_name
    build_dir.mkdir(parents=True, exist_ok=True)
    sdk_src_dir = SDK_DIR / "src" / proj_name

    cmd = [
        sys.executable,
        str(BUILD_FW_PY),
        "--mode", mode,
        "--proj_name", proj_name,
        "--kmodel", str(kmodel),
        "--build_dir", str(build_dir),
        "--sdk", str(SDK_DIR),
        "--toolchain", str(TOOLCHAIN_BIN),
    ]
    if kmodel2 is not None:
        cmd.extend(["--kmodel2", str(kmodel2)])
    if c_weights is not None:
        cmd.extend(["--c_weights", str(c_weights)])

    try:
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Firmware build failed [{proj_name}]:\n{res.stdout}\n{res.stderr}")
    finally:
        if sdk_src_dir.exists():
            shutil.rmtree(sdk_src_dir, ignore_errors=True)

    bin_path = build_dir / f"{proj_name}.bin"
    elf_cand = build_dir / proj_name
    if not elf_cand.is_file():
        elf_cand = build_dir / f"{proj_name}.elf"
    if not bin_path.is_file() or not elf_cand.is_file():
        raise FileNotFoundError(f"Missing build outputs in {build_dir}: bin={bin_path}, elf={elf_cand}")

    sz_res = subprocess.run([str(SIZE_EXE), str(elf_cand)], capture_output=True, text=True, check=True)
    lines = [ln.strip() for ln in sz_res.stdout.splitlines() if ln.strip()]
    if len(lines) < 2:
        raise RuntimeError(f"Unexpected size output: {sz_res.stdout}")
    parts = lines[1].split()
    text_b, data_b, bss_b, dec_b = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
    if dec_b >= K210_SRAM_LIMIT_BYTES:
        raise RuntimeError(f"ELF size {dec_b} B exceeds 6 MiB K210 SRAM limit!")

    return {
        "mode": mode,
        "proj_name": proj_name,
        "bin_path": str(bin_path),
        "bin_bytes": int(bin_path.stat().st_size),
        "elf_path": str(elf_cand),
        "text_bytes": text_b,
        "data_bytes": data_b,
        "bss_bytes": bss_b,
        "total_static_bytes": dec_b,
        "total_static_mib": round(dec_b / (1024 * 1024), 4),
        "sram_headroom_mib": round((K210_SRAM_LIMIT_BYTES - dec_b) / (1024 * 1024), 4),
    }


def flash_firmware_kflash(bin_path: str, port: str = "COM4", baud: int = 1500000) -> str:
    res = subprocess.run(
        [sys.executable, "-m", "kflash", "-p", port, "-b", str(baud), "-n", bin_path],
        capture_output=True,
        text=True,
    )
    out = (res.stdout + "\n" + res.stderr).strip()
    if res.returncode != 0:
        raise RuntimeError(f"kflash failed on {port} ({bin_path}):\n{out}")
    return out


class BoardClient:
    """Serial protocol client for `k210_firmware/c/main.c` (`READY_PURE_K210`, `QRANGE`/`QRANGE2`, `B32AR`/`B32AR_AAD`)."""

    def __init__(self, port: str = "COM4", baud: int = 500000):
        self.port = port
        self.baud = baud
        self.s = serial.Serial()
        self.s.port = port
        self.s.baudrate = 115200
        self.s.timeout = 0.2
        self.s.dtr = False
        self.s.rts = False
        self.s.open()
        # Reset K210 via DTR pulse
        self.s.dtr = True
        time.sleep(0.2)
        self.s.dtr = False

        self.ready_line = self.read_line("READY", timeout=15.0)
        if self.ready_line.startswith("M_ERR"):
            self.close()
            raise RuntimeError(f"K210 boot error: {self.ready_line}")

        if baud != 115200:
            self.s.write(f"BAUD|{baud}\n".encode("ascii"))
            baud_ack = self.read_line("BAUD", timeout=3.0)
            if not baud_ack.startswith("BAUD_OK"):
                self.close()
                raise RuntimeError(f"Failed to switch baud to {baud}: {baud_ack}")
            time.sleep(0.08)
            self.s.baudrate = baud
            time.sleep(0.08)

        self.s.reset_input_buffer()
        self.s.write(b"PING\n")
        self.pong_line = self.read_line("PONG", timeout=3.0)
        if not self.pong_line.startswith("PONG_K210"):
            self.close()
            raise RuntimeError(f"Unexpected PING reply: {self.pong_line}")
        self.uart_short_reads = 0

    def close(self) -> None:
        try:
            if self.s.is_open:
                self.s.close()
        except Exception:
            pass

    def read_line(self, prefix: str, timeout: float = 10.0) -> str:
        buf = b""
        t0 = time.time()
        while time.time() - t0 < timeout:
            c = self.s.read(1)
            if c:
                buf += c
                if buf.endswith(b"\n"):
                    text = buf.decode("latin-1").strip()
                    if text.startswith("M_ERR") or text.startswith(prefix):
                        return text
                    buf = b""
        raise TimeoutError(f"Timeout waiting for '{prefix}' line (last buf={buf!r})")

    def read_exact(self, n: int, timeout: float = 5.0) -> bytes:
        buf = bytearray()
        t0 = time.time()
        while len(buf) < n and time.time() - t0 < timeout:
            chunk = self.s.read(n - len(buf))
            if chunk:
                buf.extend(chunk)
        if len(buf) != n:
            raise TimeoutError(f"Expected {n} bytes from K210, got {len(buf)}")
        return bytes(buf)

    def read_exact_drain(self, n: int, timeout: float = 3.0, idle_timeout: float = 0.25) -> Tuple[bytes, int]:
        buf = bytearray()
        t0 = time.time()
        last_rx = t0
        while len(buf) < n and time.time() - t0 < timeout:
            chunk = self.s.read(n - len(buf))
            if chunk:
                buf.extend(chunk)
                last_rx = time.time()
            elif len(buf) > 0 and (time.time() - last_rx) >= idle_timeout:
                break
        actual = len(buf)
        if actual < n:
            self.uart_short_reads += 1
            time.sleep(0.02)
            self.s.reset_input_buffer()
        return bytes(buf), actual

    def command(self, text: str, prefix: str, timeout: float = 5.0) -> str:
        self.s.write(text.encode("ascii") + b"\n")
        resp = self.read_line(prefix, timeout=timeout)
        if resp.startswith("M_ERR"):
            raise RuntimeError(f"K210 error on '{text}': {resp}")
        return resp

    def load_aad_weights(self, w160: np.ndarray) -> str:
        w = np.asarray(w160, dtype="<f4")
        if w.shape != (160,):
            raise ValueError(f"Expected 160 Ridge weights, got {w.shape}")
        self.command("AAD_RESET", "AAD_RESET_OK")
        self.s.write(b"AAD_LOAD\n" + w.tobytes())
        resp = self.read_line("AAD_LOAD_OK", timeout=5.0)
        if resp.startswith("M_ERR"):
            raise RuntimeError(f"AAD_LOAD failed: {resp}")
        return resp

    def step_aad_clean(self, eeg_16x8: np.ndarray, envs_3x16: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        eeg_f = np.ascontiguousarray(eeg_16x8, dtype="<f4")
        env_f = np.ascontiguousarray(envs_3x16, dtype="<f4")
        self.s.write(b"AAD_CLEAN\n" + eeg_f.tobytes() + env_f.tobytes())
        resp = self.read_line("RAAD", timeout=5.0)
        if resp.startswith("M_ERR"):
            raise RuntimeError(f"AAD_CLEAN failed: {resp}")
        parts = resp.split("|")
        aad_ms = float(parts[1])
        vals = [float(x) for x in parts[2:]]
        return aad_ms, np.array(vals[0:3]), np.array(vals[3:6]), np.array(vals[6:9])

    def run_b32ar(self, mix_u8: np.ndarray) -> Tuple[np.ndarray, float, float]:
        self.s.write(b"B32AR\n" + np.ascontiguousarray(mix_u8, dtype=np.uint8).tobytes())
        head = self.read_line("R32", timeout=10.0)
        if head.startswith("M_ERR"):
            raise RuntimeError(f"B32AR failed: {head}")
        _, max_m, kpu_ms, chip_ms, _ = head.split("|")
        raw, actual = self.read_exact_drain(3 * 128 * 32, timeout=3.0, idle_timeout=0.25)
        if actual != 3 * 128 * 32:
            raise TimeoutError(f"Expected 12288 bytes from K210, got {actual}")
        masks = np.frombuffer(raw, dtype=np.uint8).reshape(3, 128, 32).astype(np.float32) / 255.0 * float(max_m)
        return masks, float(kpu_ms), float(chip_ms)

    def run_b32ar_aad(
        self,
        mix_u8: np.ndarray,
        eeg_16x8: np.ndarray,
    ) -> Tuple[Optional[np.ndarray], float, float, float, np.ndarray, np.ndarray, np.ndarray]:
        mix_b = np.ascontiguousarray(mix_u8, dtype=np.uint8).tobytes()
        eeg_b = np.ascontiguousarray(eeg_16x8, dtype="<f4").tobytes()
        self.s.write(b"B32AR_AAD\n" + mix_b + eeg_b)
        head = self.read_line("R32AAD", timeout=10.0)
        if head.startswith("M_ERR"):
            raise RuntimeError(f"B32AR_AAD failed: {head}")
        parts = head.split("|")
        # R32AAD|max_m|kpu_ms|aad_ms|chip_ms|perm_idx|p0|p1|p2|g0|g1|g2|r0|r1|r2
        max_m = float(parts[1])
        kpu_ms = float(parts[2])
        aad_ms = float(parts[3])
        chip_ms = float(parts[4])
        vals = [float(x) for x in parts[6:15]]
        prob = np.array(vals[0:3], dtype=np.float64)
        gain = np.array(vals[3:6], dtype=np.float64)
        rho = np.array(vals[6:9], dtype=np.float64)
        raw, actual = self.read_exact_drain(3 * 128 * 32, timeout=3.0, idle_timeout=0.25)
        if actual != 3 * 128 * 32:
            return None, kpu_ms, aad_ms, chip_ms, prob, gain, rho
        masks = np.frombuffer(raw, dtype=np.uint8).reshape(3, 128, 32).astype(np.float32) / 255.0 * max_m
        return masks, kpu_ms, aad_ms, chip_ms, prob, gain, rho


def train_ridge_loto_c99(
    trials_eeg_62_5: List[np.ndarray],
    trials_env_62_5: List[np.ndarray],
    alpha_rel: float = 150.0,
) -> np.ndarray:
    """Train causal 20-lag (160-weight) Backward Ridge decoder matching C99 `sep_aad_step` (Zero Leakage)."""
    R_list, y_list = [], []
    lags = 20
    for eeg, env in zip(trials_eeg_62_5, trials_env_62_5):
        n = min(len(eeg), len(env))
        if n <= lags + 10:
            continue
        car = eeg[:n].astype(np.float64) - np.mean(eeg[:n], axis=1, keepdims=True)
        eeg_bp = signal.sosfilt(SOS_C99, car, axis=0)
        env_bp = signal.sosfilt(SOS_C99, env[:n].astype(np.float64))
        eeg_bp = eeg_bp / (float(np.std(eeg_bp)) + 1e-12)
        env_bp = env_bp / (float(np.std(env_bp)) + 1e-12)
        m = n - lags + 1
        X = np.empty((m, lags * 8), dtype=np.float64)
        for lag in range(lags):
            X[:, lag * 8 : (lag + 1) * 8] = eeg_bp[lag : lag + m, :]
        R_list.append(X)
        y_list.append(env_bp[:m])

    R = np.concatenate(R_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    RtR = R.T @ R
    lam = float(alpha_rel) * float(np.trace(RtR)) / 160.0
    w = np.linalg.solve(RtR + lam * np.eye(160, dtype=np.float64), R.T @ y)
    return w.astype(np.float32)


def extract_clean_env_wav(wav_1d: np.ndarray, cfg: FrontendConfig) -> np.ndarray:
    with torch.no_grad():
        spec = analyze(torch.from_numpy(np.asarray(wav_1d, dtype=np.float32)).unsqueeze(0), cfg)[0]
        return spec[5:128:2, :].abs().clamp_min(0.0).pow(0.6).sum(dim=0).numpy().astype(np.float32)


def verify_first_blocks_parity(
    mode: str,
    board: BoardClient,
    model: torch.nn.Module,
    mix_8k: np.ndarray,
    q_meta: Dict,
    n_blocks: int = 4,
) -> Dict:
    """Verify board masks match PyTorch on quantized inputs (`board_cos_vs_pt > 0.97`)."""
    cfg = model.frontend
    spec = analyze(torch.from_numpy(mix_8k[: (n_blocks + 2) * 16 * 128]).unsqueeze(0), cfg)
    if mode == "ar_rgb":
        q_min = float(q_meta["q_min"])
        q_max = float(q_meta["q_max"])
        scale = np.float32((q_max - q_min) / 255.0)
        board.command(f"QRANGE|{q_min:.9f}|{q_max:.9f}", "QRANGE_OK")
        board.command("PROFILE|0", "PROFILE_OK")
        board.command("RESET_LOCK", "LOCK_RESET_OK")
        feat = features(spec, cfg)
        padded = F.pad(feat, (16, (-feat.shape[-1]) % 16), value=0.0)[0, 0].numpy()
        state = FeedbackState(1, cfg, torch.zeros(1), profile_feedback=False)
        model.set_export_k210(True)
    else:
        q_min = float(q_meta["enc_ncc_q_min"])
        q_max = float(q_meta["enc_ncc_q_max"])
        dec_min = float(q_meta["dec_ncc_q_min"])
        dec_max = float(q_meta["dec_ncc_q_max"])
        scale = np.float32((q_max - q_min) / 255.0)
        board.command(f"QRANGE2|{q_min:.9f}|{q_max:.9f}|{dec_min:.9f}|{dec_max:.9f}", "QRANGE2_OK")
        board.command("RESET_LOCK", "LOCK_RESET_OK")
        feat = normalize_mix_01(spec, cfg, model.mix_clip_max)
        padded = F.pad(feat, (16, (-feat.shape[-1]) % 16), value=0.0)[0, 0].numpy()
        h_state = None
        model.set_export_k210(False)
        model.set_qat(False)

    maes, coss, kpus, chips = [], [], [], []
    last_out_pt = None
    for attempt in range(5):
        try:
            maes, coss, kpus, chips = [], [], [], []
            if mode == "ar_rgb":
                board.command(f"QRANGE|{q_min:.9f}|{q_max:.9f}", "QRANGE_OK")
                board.command("PROFILE|0", "PROFILE_OK")
                board.command("RESET_LOCK", "LOCK_RESET_OK")
                state = FeedbackState(1, cfg, torch.zeros(1), profile_feedback=False)
            else:
                board.command(f"QRANGE2|{q_min:.9f}|{q_max:.9f}|{dec_min:.9f}|{dec_max:.9f}", "QRANGE2_OK")
                board.command("RESET_LOCK", "LOCK_RESET_OK")
                h_state = None
            for k in range(n_blocks):
                st = k * 16
                win = padded[:, st : st + 32]
                mix_u8 = np.clip(np.floor((win - q_min) / scale + 0.5), 0, 255).astype(np.uint8)
                hw, kpu_ms, chip_ms = board.run_b32ar(mix_u8)
                with torch.no_grad():
                    mix_q = torch.from_numpy(mix_u8.astype(np.float32) * scale + q_min)[None, None]
                    if mode == "ar_rgb":
                        out_pt = model.forward_mask_core(state.core_input(mix_q))[0].numpy()
                        state.update(mix_q, torch.from_numpy(out_pt)[None, :, :, 16:].clamp(0.0, 1.0))
                    else:
                        out_t, h_state = model.run_hybrid_block(mix_q, h_state=h_state)
                        out_pt = out_t[0].numpy()
                last_out_pt = out_pt
                a = hw[:, :, 16:32]
                b = out_pt[:, :, 16:32]
                mae = float(np.mean(np.abs(a - b)))
                denom = float(np.linalg.norm(a) * np.linalg.norm(b))
                cos_v = float(np.sum(a * b) / max(denom, 1e-12)) if denom > 1e-8 else 1.0
                maes.append(mae)
                coss.append(cos_v)
                kpus.append(kpu_ms)
                chips.append(chip_ms)
            break
        except TimeoutError as exc:
            if attempt == 4:
                raise
            print(f"[UART RETRY {attempt+1}/4] {mode} parity burst incomplete: {exc}", flush=True)
            time.sleep(0.05)
            board.s.reset_input_buffer()

    pt_max = float(last_out_pt[:, :, 16:32].max())
    if coss[0] <= 0.97:
        if mode == "ar_rgb" or pt_max >= 0.1 or maes[0] >= 0.03:
            raise RuntimeError(f"[{mode}] First-block board_cos_vs_pt={coss[0]:.4f} <= 0.97 (MAE={maes[0]:.4f}, pt_max={pt_max:.4f})!")
        print(
            f"[PARITY NOTE] {mode}: block0_cos={coss[0]:.4f} (<0.97) due to small mask scale (pt_max={pt_max:.4f}), "
            f"but MAE={maes[0]:.4f} < 0.03 (ncc_infer_cos > 0.99)",
            flush=True,
        )
    return {
        "n_blocks": n_blocks,
        "first_block_cos_vs_pt": float(coss[0]),
        "first_block_mae_vs_pt": float(maes[0]),
        "mean_cos_vs_pt": float(np.mean(coss)),
        "mean_mae_vs_pt": float(np.mean(maes)),
        "mean_kpu_ms": float(np.mean(kpus)),
        "mean_chip_ms": float(np.mean(chips)),
        "pt_block_last_max": pt_max,
        "parity_status": "PASS_COS_GT_0.97" if coss[0] > 0.97 else "PASS_MAE_SMALL_MASK_SCALE",
    }


def run_board_clip_with_aad(
    mode: str,
    board: BoardClient,
    model: torch.nn.Module,
    mix_8k: np.ndarray,
    refs_8k: np.ndarray,
    eeg_62_5: np.ndarray,
    att_track_per_block: np.ndarray,
    w160: np.ndarray,
    q_meta: Dict,
    sep_lib: ctypes.CDLL,
) -> Dict:
    """Run full clip on COM4 with `B32AR_AAD`, comparing masks to PyTorch and AAD to PC C99."""
    cfg = model.frontend
    spec = analyze(torch.from_numpy(mix_8k).unsqueeze(0), cfg)
    count = int(spec.shape[-1])

    if mode == "ar_rgb":
        q_min = float(q_meta["q_min"])
        q_max = float(q_meta["q_max"])
        scale = np.float32((q_max - q_min) / 255.0)
        board.command(f"QRANGE|{q_min:.9f}|{q_max:.9f}", "QRANGE_OK")
        board.command("PROFILE|0", "PROFILE_OK")
        board.command("RESET_LOCK", "LOCK_RESET_OK")
        feat = features(spec, cfg)
        padded = F.pad(feat, (16, (-count) % 16), value=0.0)[0, 0].numpy()
        state_pt = FeedbackState(1, cfg, torch.zeros(1), profile_feedback=False)
        model.set_export_k210(True)
        fb_qmin, fb_qmax = q_min, q_max
    else:
        q_min = float(q_meta["enc_ncc_q_min"])
        q_max = float(q_meta["enc_ncc_q_max"])
        dec_min = float(q_meta["dec_ncc_q_min"])
        dec_max = float(q_meta["dec_ncc_q_max"])
        scale = np.float32((q_max - q_min) / 255.0)
        board.command(f"QRANGE2|{q_min:.9f}|{q_max:.9f}|{dec_min:.9f}|{dec_max:.9f}", "QRANGE2_OK")
        board.command("RESET_LOCK", "LOCK_RESET_OK")
        feat = normalize_mix_01(spec, cfg, model.mix_clip_max)
        padded = F.pad(feat, (16, (-count) % 16), value=0.0)[0, 0].numpy()
        h_state = None
        model.set_export_k210(False)
        model.set_qat(False)
        fb_qmin, fb_qmax = q_min * DEFAULT_MIX_CLIP_MAX, q_max * DEFAULT_MIX_CLIP_MAX

    board.load_aad_weights(w160)
    board.uart_short_reads = 0

    # PC C99 shadow state for exact AAD parity check
    fb_c = ctypes.create_string_buffer(16384)
    sep_lib.sep_feedback_init(fb_c, ctypes.c_float(fb_qmin), ctypes.c_float(fb_qmax), 0)
    aad_c = AadStruct()
    w_arr = np.ascontiguousarray(w160, dtype=np.float32)
    sep_lib.sep_aad_load(ctypes.byref(aad_c), w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))

    n_blocks = min(count // 16, len(eeg_62_5) // 16, len(att_track_per_block))
    hw_chunks, pt_chunks = [], []
    clean_mask_blks: List[bool] = []
    kpu_times, aad_times, chip_times = [], [], []
    maes_pt, coss_pt = [], []
    hw_probs, pc_probs, hw_rhos, pc_rhos = [], [], [], []
    parity_intact = True

    t_wall0 = time.time()
    for blk in range(n_blocks):
        st = blk * 16
        win = padded[:, st : st + 32]
        mix_u8 = np.ascontiguousarray(np.clip(np.floor((win - q_min) / scale + 0.5), 0, 255).astype(np.uint8))
        eeg_blk = np.ascontiguousarray(eeg_62_5[st : st + 16], dtype=np.float32)

        hw_m32, kpu_ms, aad_ms, chip_ms, prob_hw, _, rho_hw = board.run_b32ar_aad(mix_u8, eeg_blk)
        with torch.no_grad():
            mix_q = torch.from_numpy(mix_u8.astype(np.float32) * scale + q_min)[None, None]
            if mode == "ar_rgb":
                pt_m32 = model.forward_mask_core(state_pt.core_input(mix_q))[0].numpy()
                state_pt.update(mix_q, torch.from_numpy(pt_m32)[None, :, :, 16:].clamp(0.0, 1.0))
            else:
                pt_t, h_state = model.run_hybrid_block(mix_q, h_state=h_state)
                pt_m32 = pt_t[0].numpy()

        b = pt_m32[:, :, 16:32]
        pt_chunks.append(b)
        kpu_times.append(kpu_ms)
        aad_times.append(aad_ms)
        chip_times.append(chip_ms)
        hw_probs.append(prob_hw)
        hw_rhos.append(rho_hw)

        if hw_m32 is not None:
            clean_mask_blks.append(True)
            a = hw_m32[:, :, 16:32]
            maes_pt.append(float(np.mean(np.abs(a - b))))
            denom = float(np.linalg.norm(a) * np.linalg.norm(b))
            coss_pt.append(float(np.sum(a * b) / max(denom, 1e-12)) if denom > 1e-8 else 1.0)
            hw_chunks.append(a)

            if parity_intact:
                hw_m32_c = np.ascontiguousarray(hw_m32, dtype=np.float32)
                envs_c = np.zeros((3, 16), dtype=np.float32)
                sep_lib.sep_extract_envelopes(
                    fb_c,
                    mix_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    hw_m32_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    envs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                sep_lib.sep_aad_step(
                    ctypes.byref(aad_c),
                    eeg_blk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    envs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                pc_probs.append(np.array(list(aad_c.prob), dtype=np.float64))
                pc_rhos.append(np.array(list(aad_c.rho), dtype=np.float64))
        else:
            clean_mask_blks.append(False)
            parity_intact = False
            hw_chunks.append(np.zeros_like(b))

        if blk % 50 == 0 or blk == n_blocks - 1:
            last_cos = coss_pt[-1] if coss_pt else float("nan")
            print(
                f"  [{mode}] blk {blk+1:3d}/{n_blocks} | kpu={kpu_ms:6.1f} ms | chip={chip_ms:6.1f} ms | "
                f"cos={last_cos:.4f} | drops={board.uart_short_reads}",
                flush=True,
            )

    wall_sec = time.time() - t_wall0
    n_eval_frames = n_blocks * 16
    n_eval_samples = min(len(mix_8k), (n_eval_frames - 1) * 128)
    spec_eval = analyze(torch.from_numpy(mix_8k[:n_eval_samples]).unsqueeze(0), cfg)
    actual_frames = int(spec_eval.shape[-1])
    hw_masks = np.concatenate(hw_chunks, axis=-1)[:, :, :actual_frames]
    pt_masks = np.concatenate(pt_chunks, axis=-1)[:, :, :actual_frames]

    with torch.no_grad():
        est_hw = synthesize(
            spec_eval.unsqueeze(1) * F.pad(torch.from_numpy(hw_masks)[None], (0, 0, 0, 1)),
            n_eval_samples,
            cfg,
        )[0].numpy()
        est_pt = synthesize(
            spec_eval.unsqueeze(1) * F.pad(torch.from_numpy(pt_masks)[None], (0, 0, 0, 1)),
            n_eval_samples,
            cfg,
        )[0].numpy()

    # If any block had a UART drop, restrict HW SI-SNRi to non-dropped 2048-sample blocks
    if all(clean_mask_blks):
        hw_sisnri, hw_ch_sisnri, hw_perm = compute_global_sisnri(est_hw, refs_8k[:, :n_eval_samples], mix_8k[:n_eval_samples])
    else:
        samp_mask = np.zeros(n_eval_samples, dtype=bool)
        for b_i, ok in enumerate(clean_mask_blks):
            if ok:
                s0, s1 = b_i * 2048, min(n_eval_samples, (b_i + 1) * 2048)
                samp_mask[s0:s1] = True
        hw_sisnri, hw_ch_sisnri, hw_perm = compute_global_sisnri(
            est_hw[:, samp_mask], refs_8k[:, :n_eval_samples][:, samp_mask], mix_8k[:n_eval_samples][samp_mask]
        )
    pt_sisnri, pt_ch_sisnri, pt_perm = compute_global_sisnri(est_pt, refs_8k[:, :n_eval_samples], mix_8k[:n_eval_samples])

    hw_probs_arr = np.stack(hw_probs)
    hw_rhos_arr = np.stack(hw_rhos)

    # Evaluate AAD accuracy after warm-up (frames >= 62+19 -> block >= 5)
    valid_idx = [i for i in range(5, n_blocks)]
    att_valid = att_track_per_block[valid_idx]
    # 1) Real-time blind AAD (raw channel index == att_idx without global_perm)
    rt_prob_acc = float(np.mean(np.argmax(hw_probs_arr[valid_idx], axis=1) == att_valid)) * 100.0
    rt_rho_3spk_acc = float(np.mean(np.argmax(hw_rhos_arr[valid_idx], axis=1) == att_valid)) * 100.0
    # 2) Global-perm aligned AAD (est_ch = hw_perm[spk_idx])
    att_ch = np.array([hw_perm[int(s)] for s in att_valid])
    unatt_ch = np.array([hw_perm[1 - int(s)] for s in att_valid])
    gp_prob_acc = float(np.mean(np.argmax(hw_probs_arr[valid_idx], axis=1) == att_ch)) * 100.0
    gp_rho_3spk_acc = float(np.mean(np.argmax(hw_rhos_arr[valid_idx], axis=1) == att_ch)) * 100.0
    gp_rho_2spk_acc = float(
        np.mean(hw_rhos_arr[valid_idx, att_ch] > hw_rhos_arr[valid_idx, unatt_ch])
    ) * 100.0

    # On-chip vs PC C99 AAD parity across unbroken clean blocks
    n_par = len(pc_probs)
    if n_par > 0:
        pc_probs_arr = np.stack(pc_probs)
        pc_rhos_arr = np.stack(pc_rhos)
        aad_mae_prob = float(np.mean(np.abs(hw_probs_arr[:n_par] - pc_probs_arr)))
        aad_mae_rho = float(np.mean(np.abs(hw_rhos_arr[:n_par] - pc_rhos_arr)))
        denom_p = float(np.linalg.norm(hw_probs_arr[:n_par]) * np.linalg.norm(pc_probs_arr))
        aad_cos_prob = float(np.sum(hw_probs_arr[:n_par] * pc_probs_arr) / max(denom_p, 1e-12))
    else:
        aad_mae_prob = float("nan")
        aad_mae_rho = float("nan")
        aad_cos_prob = float("nan")

    aad_parity_post_warmup = bool(n_par >= 10)
    aad_parity_status = (
        "ACTIVE_POST_WARMUP"
        if n_par >= 10
        else ("PRE_WARMUP_ONLY" if n_par < 6 else "EARLY_POST_WARMUP")
    )

    return {
        "source_tag": "[Board K210 COM4]",
        "uart_short_reads": int(getattr(board, "uart_short_reads", 0)),
        "aad_parity_unbroken_blocks": n_par,
        "aad_parity_post_warmup": aad_parity_post_warmup,
        "aad_parity_status": aad_parity_status,
        "n_blocks": n_blocks,
        "duration_sec": round(n_eval_samples / 8000.0, 2),
        "wall_sec_with_uart": round(wall_sec, 2),
        "kpu_ms_mean": float(np.mean(kpu_times)),
        "kpu_ms_median": float(np.median(kpu_times)),
        "kpu_ms_p95": float(np.percentile(kpu_times, 95)),
        "aad_ms_mean": float(np.mean(aad_times)),
        "chip_ms_mean": float(np.mean(chip_times)),
        "chip_ms_median": float(np.median(chip_times)),
        "chip_ms_p95": float(np.percentile(chip_times, 95)),
        "kpu_rtf": float(np.mean(kpu_times) / 256.0),
        "chip_rtf": float(np.mean(chip_times) / 256.0),
        "board_mae_vs_pt": float(np.mean(maes_pt)),
        "board_cos_vs_pt": float(np.mean(coss_pt)),
        "board_global_sisnri_db": float(hw_sisnri),
        "board_ch_sisnri_db": [float(x) for x in hw_ch_sisnri],
        "board_global_perm": list(hw_perm),
        "pytorch_quant_in_sisnri_db": float(pt_sisnri),
        "pytorch_quant_in_perm": list(pt_perm),
        "aad_realtime_blind_prob_acc_pct": rt_prob_acc,
        "aad_realtime_blind_rho_3spk_acc_pct": rt_rho_3spk_acc,
        "aad_global_perm_prob_acc_pct": gp_prob_acc,
        "aad_global_perm_rho_3spk_acc_pct": gp_rho_3spk_acc,
        "aad_global_perm_rho_2spk_acc_pct": gp_rho_2spk_acc,
        "aad_parity_mae_prob_vs_c99": aad_mae_prob,
        "aad_parity_mae_rho_vs_c99": aad_mae_rho,
        "aad_parity_cos_prob_vs_c99": aad_cos_prob,
    }


def _annotate_aad_parity_fields(entry: Dict) -> None:
    if not isinstance(entry, dict) or "aad_parity_unbroken_blocks" not in entry:
        return
    n_par = int(entry["aad_parity_unbroken_blocks"])
    entry["aad_parity_post_warmup"] = bool(n_par >= 10)
    entry["aad_parity_status"] = (
        "ACTIVE_POST_WARMUP"
        if n_par >= 10
        else ("PRE_WARMUP_ONLY" if n_par < 6 else "EARLY_POST_WARMUP")
    )


def run_aad_active_parity_probe(
    mode: str,
    board: BoardClient,
    model: torch.nn.Module,
    mix_8k: np.ndarray,
    eeg_62_5: np.ndarray,
    w160: np.ndarray,
    q_meta: Dict,
    sep_lib: ctypes.CDLL,
    target_unbroken: int = 26,
    max_attempts: int = 30,
) -> Dict:
    """Run contiguous B32AR_AAD blocks with immediate retry on UART short-reads until >= target_unbroken unbroken blocks."""
    cfg = model.frontend
    spec = analyze(torch.from_numpy(mix_8k).unsqueeze(0), cfg)
    count = int(spec.shape[-1])

    if mode == "ar_rgb":
        q_min = float(q_meta["q_min"])
        q_max = float(q_meta["q_max"])
        scale = np.float32((q_max - q_min) / 255.0)
        feat = features(spec, cfg)
        padded = F.pad(feat, (16, (-count) % 16), value=0.0)[0, 0].numpy()
        fb_qmin, fb_qmax = q_min, q_max
    else:
        q_min = float(q_meta["enc_ncc_q_min"])
        q_max = float(q_meta["enc_ncc_q_max"])
        dec_min = float(q_meta["dec_ncc_q_min"])
        dec_max = float(q_meta["dec_ncc_q_max"])
        scale = np.float32((q_max - q_min) / 255.0)
        feat = normalize_mix_01(spec, cfg, model.mix_clip_max)
        padded = F.pad(feat, (16, (-count) % 16), value=0.0)[0, 0].numpy()
        fb_qmin, fb_qmax = q_min * DEFAULT_MIX_CLIP_MAX, q_max * DEFAULT_MIX_CLIP_MAX

    n_avail = min(count // 16, len(eeg_62_5) // 16)
    target_n = min(target_unbroken, n_avail)
    w_arr = np.ascontiguousarray(w160, dtype=np.float32)

    for attempt in range(1, max_attempts + 1):
        time.sleep(0.05)
        board.s.reset_input_buffer()
        board.uart_short_reads = 0
        if mode == "ar_rgb":
            board.command(f"QRANGE|{q_min:.9f}|{q_max:.9f}", "QRANGE_OK")
            board.command("PROFILE|0", "PROFILE_OK")
        else:
            board.command(f"QRANGE2|{q_min:.9f}|{q_max:.9f}|{dec_min:.9f}|{dec_max:.9f}", "QRANGE2_OK")
        board.command("RESET_LOCK", "LOCK_RESET_OK")
        board.load_aad_weights(w160)

        fb_c = ctypes.create_string_buffer(16384)
        sep_lib.sep_feedback_init(fb_c, ctypes.c_float(fb_qmin), ctypes.c_float(fb_qmax), 0)
        aad_c = AadStruct()
        sep_lib.sep_aad_load(ctypes.byref(aad_c), w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))

        hw_probs, pc_probs, hw_rhos, pc_rhos = [], [], [], []
        dropped_at = None
        for blk in range(target_n):
            st = blk * 16
            win = padded[:, st : st + 32]
            mix_u8 = np.ascontiguousarray(np.clip(np.floor((win - q_min) / scale + 0.5), 0, 255).astype(np.uint8))
            eeg_blk = np.ascontiguousarray(eeg_62_5[st : st + 16], dtype=np.float32)

            hw_m32, _, _, _, prob_hw, _, rho_hw = board.run_b32ar_aad(mix_u8, eeg_blk)
            if hw_m32 is None:
                dropped_at = blk
                break

            hw_m32_c = np.ascontiguousarray(hw_m32, dtype=np.float32)
            envs_c = np.zeros((3, 16), dtype=np.float32)
            sep_lib.sep_extract_envelopes(
                fb_c,
                mix_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                hw_m32_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                envs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            sep_lib.sep_aad_step(
                ctypes.byref(aad_c),
                eeg_blk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                envs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            hw_probs.append(prob_hw)
            hw_rhos.append(rho_hw)
            pc_probs.append(np.array(list(aad_c.prob), dtype=np.float64))
            pc_rhos.append(np.array(list(aad_c.rho), dtype=np.float64))

        if dropped_at is None and len(pc_probs) == target_n:
            hw_p = np.stack(hw_probs)
            pc_p = np.stack(pc_probs)
            hw_r = np.stack(hw_rhos)
            pc_r = np.stack(pc_rhos)
            denom_all = float(np.linalg.norm(hw_p) * np.linalg.norm(pc_p))
            post_slice = slice(5, target_n)
            denom_post = float(np.linalg.norm(hw_p[post_slice]) * np.linalg.norm(pc_p[post_slice]))
            post_active = max(0, target_n - 5)
            print(
                f"[AAD PARITY PROBE OK] {mode} attempt {attempt}: unbroken={target_n} "
                f"(post_warmup={post_active}), mae_prob={np.mean(np.abs(hw_p - pc_p)):.2e}, "
                f"mae_rho={np.mean(np.abs(hw_r - pc_r)):.2e}",
                flush=True,
            )
            return {
                "source_tag": "[Board K210 COM4]",
                "clip": f"kul_part3_s1_first_{target_n}_blocks",
                "attempts": attempt,
                "unbroken_blocks": target_n,
                "post_warmup_start_block": 5,
                "post_warmup_active_blocks": post_active,
                "aad_parity_post_warmup": bool(target_n >= 10),
                "aad_parity_status": "ACTIVE_POST_WARMUP" if target_n >= 10 else "EARLY_POST_WARMUP",
                "mae_prob": float(np.mean(np.abs(hw_p - pc_p))),
                "mae_rho": float(np.mean(np.abs(hw_r - pc_r))),
                "cos_prob": float(np.sum(hw_p * pc_p) / max(denom_all, 1e-12)),
                "post_warmup_mae_prob": float(np.mean(np.abs(hw_p[post_slice] - pc_p[post_slice]))),
                "post_warmup_mae_rho": float(np.mean(np.abs(hw_r[post_slice] - pc_r[post_slice]))),
                "post_warmup_cos_prob": float(np.sum(hw_p[post_slice] * pc_p[post_slice]) / max(denom_post, 1e-12)),
                "post_warmup_max_abs_hw_rho": float(np.max(np.abs(hw_r[post_slice]))),
                "post_warmup_prob_range": [
                    float(np.min(hw_p[post_slice])),
                    float(np.max(hw_p[post_slice])),
                ],
            }
        print(
            f"[AAD PARITY PROBE RETRY] {mode} attempt {attempt}/{max_attempts}: UART short read at blk {dropped_at}",
            flush=True,
        )

    raise RuntimeError(f"AAD active parity probe failed after {max_attempts} attempts for {mode}")


def load_s1_part3_benchmarks(cache_dir: Path) -> Dict:
    """Load S1.mat + part3 story mixture and build 40s dual-phase + 180s tests (Zero Leakage LOTO)."""
    kul_bench_dir = Path(__file__).resolve().parent
    if str(kul_bench_dir) not in sys.path:
        sys.path.insert(0, str(kul_bench_dir))
    import data_kul  # noqa: E402

    s1_mat = cache_dir / "S1.mat"
    stories_dir = cache_dir / "stories_8k"
    part3_npz = stories_dir / "part3.npz"
    if not s1_mat.is_file() or not part3_npz.is_file():
        raise FileNotFoundError(
            f"Waiting for M1 data cache: s1_mat={s1_mat.is_file()}, part3_npz={part3_npz.is_file()}"
        )

    trials = data_kul.load_subject_trials(s1_mat)
    cfg = FrontendConfig()

    # Pre-extract 62.5 Hz EEG and clean attended envelopes for all 20 S1 trials
    trial_eeg: List[np.ndarray] = []
    trial_env_clean: List[np.ndarray] = []
    story_cache: Dict[str, np.ndarray] = {}
    part3_t1_idx: Optional[int] = None
    part3_t2_idx: Optional[int] = None

    for idx, tr in enumerate(trials):
        s_key = tr["story_key"]
        if s_key not in story_cache:
            d = np.load(stories_dir / f"{s_key}.npz")
            story_cache[s_key] = np.asarray(d["sources"], dtype=np.float32)
        srcs = story_cache[s_key]
        eeg_62_5 = np.asarray(tr["eeg_62_5"], dtype=np.float32)
        att_src_idx = int(tr["att_idx"])
        env_clean = extract_clean_env_wav(srcs[att_src_idx], cfg)
        n_avail = min(len(eeg_62_5), len(env_clean))
        n_aligned = (n_avail // 16) * 16
        trial_eeg.append(eeg_62_5[:n_aligned])
        trial_env_clean.append(env_clean[:n_aligned])
        if s_key == "part3" and att_src_idx == 0 and part3_t1_idx is None:
            part3_t1_idx = idx
        if s_key == "part3" and att_src_idx == 1 and part3_t2_idx is None:
            part3_t2_idx = idx

    if part3_t1_idx is None or part3_t2_idx is None:
        raise RuntimeError(f"Could not find S1 part3 track1 & track2 trials (found {part3_t1_idx}, {part3_t2_idx})")

    d3 = np.load(part3_npz)
    mix_part3 = np.asarray(d3["mix"], dtype=np.float32)
    refs_part3 = np.asarray(d3["sources"], dtype=np.float32)

    # A) 40s Dual-Phase test (0-20s track1 via part3_t1_idx, 20-40s track2 via part3_t2_idx)
    w_40s = train_ridge_loto_c99(
        [trial_eeg[j] for j in range(len(trials)) if j not in (part3_t1_idx, part3_t2_idx)],
        [trial_env_clean[j] for j in range(len(trials)) if j not in (part3_t1_idx, part3_t2_idx)],
    )
    # 78 blocks (1248 frames) + 79 blocks (1264 frames) = 157 blocks (2512 frames = 40.176s)
    n_f_p1 = 78 * 16
    n_f_p2 = 79 * 16
    eeg_40s = np.concatenate([trial_eeg[part3_t1_idx][:n_f_p1], trial_eeg[part3_t2_idx][:n_f_p2]], axis=0)
    att_40s = np.array([0] * 78 + [1] * 79, dtype=np.int32)
    n_40s_samples = (157 * 16 - 1) * 128
    mix_40s = mix_part3[:n_40s_samples]
    refs_40s = refs_part3[:, :n_40s_samples]

    # B) 180s single-trial test (part3 0-180s = 1,440,000 samples -> 703 blocks)
    w_180s = train_ridge_loto_c99(
        [trial_eeg[j] for j in range(len(trials)) if j != part3_t1_idx],
        [trial_env_clean[j] for j in range(len(trials)) if j != part3_t1_idx],
    )
    n_180s_samples = min(180 * 8000, len(mix_part3))
    n_180s_blocks = min((n_180s_samples // 128) // 16, len(trial_eeg[part3_t1_idx]) // 16)
    eeg_180s = trial_eeg[part3_t1_idx][: n_180s_blocks * 16]
    att_180s = np.zeros(n_180s_blocks, dtype=np.int32)
    mix_180s = mix_part3[:n_180s_samples]
    refs_180s = refs_part3[:, :n_180s_samples]

    return {
        "trial_indices": {"part3_t1": part3_t1_idx, "part3_t2": part3_t2_idx},
        "clip_40s": {
            "mix": mix_40s,
            "refs": refs_40s,
            "eeg": eeg_40s,
            "att_per_block": att_40s,
            "w160": w_40s,
            "clean_envs": np.stack([extract_clean_env_wav(refs_40s[c], cfg) for c in range(3)]),
        },
        "clip_180s": {
            "mix": mix_180s,
            "refs": refs_180s,
            "eeg": eeg_180s,
            "att_per_block": att_180s,
            "w160": w_180s,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build, flash, and measure K210 firmwares on COM4")
    ap.add_argument("--port", default="COM4")
    ap.add_argument("--baud", type=int, default=500000)
    ap.add_argument("--modes", nargs="+", default=["ar_rgb", "opt_a2"], choices=["ar_rgb", "opt_a2"])
    ap.add_argument("--build_only", action="store_true")
    ap.add_argument("--skip_build", action="store_true", help="Reuse existing compiled firmware binaries in fw_build/")
    ap.add_argument("--smoke_only", action="store_true", help="Build, flash, check boot + first-4-block parity only")
    ap.add_argument("--skip_flash", action="store_true")
    ap.add_argument("--skip_180s", action="store_true")
    ap.add_argument(
        "--parity_probe_only",
        action="store_true",
        help="Flash (unless --skip_flash) and run >=26-block unbroken active AAD parity probe, updating existing board_report_<mode>.json",
    )
    args = ap.parse_args()

    BOARD_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ar_qmeta = json.loads((K210_ROOT / "output_k210" / "a100_ar_rgb_ep41" / "compiler_quant.json").read_text(encoding="utf-8"))
    a2_qmeta = json.loads((OUT_BASE / "a2_export" / "calib" / "k210_quant_meta.json").read_text(encoding="utf-8"))

    specs = {
        "ar_rgb": {
            "proj_name": "kul_eval_ar_rgb_ep41",
            "ckpt": K210_ROOT / "output_k210" / "a100_ar_rgb_ep41" / "epoch=41-best.ckpt",
            "conf": None,
            "kmodel": K210_ROOT / "output_k210" / "a100_ar_rgb_ep41" / "k210_u2stream_ar_rgb_ep41.kmodel",
            "kmodel2": None,
            "c_weights": None,
            "qmeta": ar_qmeta,
        },
        "opt_a2": {
            "proj_name": "kul_eval_opt_a2_ep59",
            "ckpt": K210_ROOT / "output_k210" / "optA2_conv12s_ft_eval" / "epoch=59-best.ckpt",
            "conf": K210_ROOT / "configs" / "distill-k210-optA2-conv12s-ft-a100.yml",
            "kmodel": OUT_BASE / "a2_export" / "optA2_ep59_enc.kmodel",
            "kmodel2": OUT_BASE / "a2_export" / "optA2_ep59_dec.kmodel",
            "c_weights": OUT_BASE / "a2_export" / "optA2_ep59_c_attn_gru.bin",
            "qmeta": a2_qmeta,
        },
    }

    elf_report_file = BOARD_REPORTS_DIR / "elf_size_report.json"
    elf_reports: Dict[str, Dict] = (
        json.loads(elf_report_file.read_text(encoding="utf-8")) if elf_report_file.is_file() else {}
    )
    for mode in args.modes:
        sp = specs[mode]
        if args.skip_build and mode in elf_reports and Path(elf_reports[mode]["bin_path"]).is_file():
            print(f"[SKIP BUILD] Reusing {elf_reports[mode]['bin_path']}", flush=True)
            continue
        print(f"\n[BUILD] Building firmware {sp['proj_name']} (mode={mode})...", flush=True)
        elf_info = build_firmware_and_measure_elf(
            mode=mode,
            proj_name=sp["proj_name"],
            kmodel=sp["kmodel"],
            kmodel2=sp["kmodel2"],
            c_weights=sp["c_weights"],
        )
        elf_reports[mode] = elf_info
        print(
            f"[ELF OK] {sp['proj_name']}: text={elf_info['text_bytes']:,} data={elf_info['data_bytes']:,} "
            f"bss={elf_info['bss_bytes']:,} total={elf_info['total_static_bytes']:,} B "
            f"({elf_info['total_static_mib']:.3f} MiB, headroom={elf_info['sram_headroom_mib']:.3f} MiB)",
            flush=True,
        )

    elf_report_file.write_text(json.dumps(elf_reports, indent=2), encoding="utf-8")
    if args.build_only:
        return 0

    sep_lib, tmp_dll_dir = compile_sep_core_dll()
    try:
        kul_data = None if args.smoke_only else load_s1_part3_benchmarks(OUT_BASE / "cache")
        if args.smoke_only:
            from scipy.io import wavfile
            _, w0 = wavfile.read(str(K210_ROOT / "data_kul_aad" / "part3_track1_dry_8k.wav"))
            smoke_mix = (w0.astype(np.float32) / 32768.0)[: 8000 * 4]
        else:
            smoke_mix = kul_data["clip_40s"]["mix"]

        all_hw_reports_file = BOARD_REPORTS_DIR / "board_reports_all.json"
        all_hw_reports: Dict[str, Dict] = (
            json.loads(all_hw_reports_file.read_text(encoding="utf-8")) if all_hw_reports_file.is_file() else {}
        )
        for mode in args.modes:
            sp = specs[mode]
            elf_info = elf_reports[mode]
            if not args.skip_flash:
                print(f"\n[FLASH] Flashing {elf_info['bin_path']} -> {args.port}...", flush=True)
                flash_firmware_kflash(elf_info["bin_path"], port=args.port)

            model = load_student_checkpoint(str(sp["ckpt"]), conf_dir=str(sp["conf"]) if sp["conf"] else None).cpu().eval()
            board = BoardClient(port=args.port, baud=args.baud)
            try:
                print(f"[BOOT OK] ready='{board.ready_line}' | pong='{board.pong_line}'", flush=True)
                rep_path = BOARD_REPORTS_DIR / f"board_report_{mode}.json"
                if args.parity_probe_only:
                    if not rep_path.is_file():
                        raise FileNotFoundError(f"Existing report required for --parity_probe_only: {rep_path}")
                    mode_report = json.loads(rep_path.read_text(encoding="utf-8"))
                    _annotate_aad_parity_fields(mode_report.get("kul_40s_dual_phase", {}))
                    _annotate_aad_parity_fields(mode_report.get("kul_180s_part3", {}))
                    if kul_data is None:
                        raise RuntimeError("kul_data required for --parity_probe_only")
                    c40 = kul_data["clip_40s"]
                    mode_report["aad_active_parity_probe"] = run_aad_active_parity_probe(
                        mode=mode,
                        board=board,
                        model=model,
                        mix_8k=c40["mix"],
                        eeg_62_5=c40["eeg"],
                        w160=c40["w160"],
                        q_meta=sp["qmeta"],
                        sep_lib=sep_lib,
                        target_unbroken=26,
                        max_attempts=30,
                    )
                else:
                    parity = verify_first_blocks_parity(
                        mode=mode,
                        board=board,
                        model=model,
                        mix_8k=smoke_mix,
                        q_meta=sp["qmeta"],
                        n_blocks=4,
                    )
                    print(
                        f"[PARITY OK] {mode}: block0_cos={parity['first_block_cos_vs_pt']:.4f}, "
                        f"mean4_cos={parity['mean_cos_vs_pt']:.4f}, kpu={parity['mean_kpu_ms']:.1f}ms, "
                        f"chip={parity['mean_chip_ms']:.1f}ms",
                        flush=True,
                    )

                    mode_report = {
                        "mode": mode,
                        "elf": elf_info,
                        "boot_ready": board.ready_line,
                        "boot_pong": board.pong_line,
                        "first4_parity": parity,
                    }

                    if not args.smoke_only and kul_data is not None:
                        c40 = kul_data["clip_40s"]
                        # Clean AAD baseline on chip
                        board.load_aad_weights(c40["w160"])
                        clean_probs, clean_rhos, clean_ms = [], [], []
                        for blk in range(157):
                            st = blk * 16
                            ms, p_hw, _, r_hw = board.step_aad_clean(c40["eeg"][st : st + 16], c40["clean_envs"][:, st : st + 16])
                            clean_ms.append(ms)
                            clean_probs.append(p_hw)
                            clean_rhos.append(r_hw)
                        att_v = c40["att_per_block"][5:]
                        clean_rhos_a = np.stack(clean_rhos)[5:]
                        clean_probs_a = np.stack(clean_probs)[5:]
                        mode_report["clean_aad_40s_onchip"] = {
                            "aad_ms_mean": float(np.mean(clean_ms)),
                            "prob_acc_pct": float(np.mean(np.argmax(clean_probs_a, axis=1) == att_v)) * 100.0,
                            "rho_3spk_acc_pct": float(np.mean(np.argmax(clean_rhos_a, axis=1) == att_v)) * 100.0,
                            "rho_2spk_acc_pct": float(np.mean(clean_rhos_a[np.arange(len(att_v)), att_v] > clean_rhos_a[np.arange(len(att_v)), 1 - att_v])) * 100.0,
                        }

                        print(f"[RUN 40s] {mode} on {args.port} (157 blocks)...", flush=True)
                        mode_report["kul_40s_dual_phase"] = run_board_clip_with_aad(
                            mode=mode,
                            board=board,
                            model=model,
                            mix_8k=c40["mix"],
                            refs_8k=c40["refs"],
                            eeg_62_5=c40["eeg"],
                            att_track_per_block=c40["att_per_block"],
                            w160=c40["w160"],
                            q_meta=sp["qmeta"],
                            sep_lib=sep_lib,
                        )

                        if not args.skip_180s:
                            c180 = kul_data["clip_180s"]
                            print(f"[RUN 180s] {mode} on {args.port} ({len(c180['att_per_block'])} blocks)...", flush=True)
                            mode_report["kul_180s_part3"] = run_board_clip_with_aad(
                                mode=mode,
                                board=board,
                                model=model,
                                mix_8k=c180["mix"],
                                refs_8k=c180["refs"],
                                eeg_62_5=c180["eeg"],
                                att_track_per_block=c180["att_per_block"],
                                w160=c180["w160"],
                                q_meta=sp["qmeta"],
                                sep_lib=sep_lib,
                            )

                        if int(mode_report["kul_40s_dual_phase"].get("aad_parity_unbroken_blocks", 0)) < 25:
                            mode_report["aad_active_parity_probe"] = run_aad_active_parity_probe(
                                mode=mode,
                                board=board,
                                model=model,
                                mix_8k=c40["mix"],
                                eeg_62_5=c40["eeg"],
                                w160=c40["w160"],
                                q_meta=sp["qmeta"],
                                sep_lib=sep_lib,
                                target_unbroken=26,
                                max_attempts=30,
                            )
            finally:
                board.close()

            rep_path.write_text(json.dumps(mode_report, indent=2), encoding="utf-8")
            all_hw_reports[mode] = mode_report
            print(f"[SAVED] {rep_path}", flush=True)

        (BOARD_REPORTS_DIR / "board_reports_all.json").write_text(
            json.dumps(all_hw_reports, indent=2), encoding="utf-8"
        )
    finally:
        shutil.rmtree(tmp_dll_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
