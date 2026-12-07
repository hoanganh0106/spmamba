"""Biên dịch k210_firmware/c/sep_core.c trên PC và so với tham chiếu Python.

- Ảnh vào KPU và trạng thái phản hồi: so với FeedbackState trong k210_streaming/pipeline.py.
- AAD: so với một bản tính độc lập bằng NumPy/SciPy (sosfilt + tương quan Pearson).
Cần gcc trong PATH; không có thì bỏ qua.
"""
import ctypes
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from k210_streaming.frontend import FrontendConfig  # noqa: E402
from k210_streaming.pipeline import FeedbackState  # noqa: E402

SRC = os.path.join(ROOT, "k210_firmware", "c", "sep_core.c")
Q_MIN, Q_MAX = 0.0, 2.534438133239746
SCALE = np.float32((Q_MAX - Q_MIN) / 255.0)


class Aad(ctypes.Structure):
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


def _load():
    gcc = shutil.which("gcc")
    if gcc is None:
        return None
    out = os.path.join(tempfile.mkdtemp(prefix="sep_core_"), "sep_core.dll")
    subprocess.run([gcc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-o", out, SRC],
                   check=True)
    return ctypes.CDLL(out)


LIB = _load()


def _u8(arr):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


def _f32(arr):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _quantize(x):
    return np.clip(np.floor(x / SCALE + np.float32(0.5)), 0, 255).astype(np.uint8)


def _fake_outputs(rng, block):
    out = rng.uniform(-0.2, 1.3, size=(3, 128, 32)).astype(np.float32)
    if block in (2, 3):
        out[1] *= 0.02  # kênh 1 im lặng: hồ sơ của nó phải đứng yên
    return out


def _run_feedback(profile):
    rng = np.random.default_rng(0)
    state_c = ctypes.create_string_buffer(16384)
    LIB.sep_feedback_init(state_c, ctypes.c_float(Q_MIN), ctypes.c_float(Q_MAX), int(profile))
    state_py = FeedbackState(1, FrontendConfig(), torch.zeros(1), profile_feedback=profile)
    worst, mismatched, total = 0, 0, 0
    for block in range(8):
        mix_u8 = rng.integers(0, 256, size=(128, 32), dtype=np.uint8)
        mix = torch.from_numpy(mix_u8.astype(np.float32) * SCALE)[None, None]
        kpu_in = np.zeros((3, 128, 32), dtype=np.uint8)
        LIB.sep_pack_input(state_c, _u8(mix_u8), _u8(kpu_in))
        expected = _quantize(state_py.core_input(mix)[0].numpy())
        diff = np.abs(kpu_in.astype(np.int16) - expected.astype(np.int16))
        worst = max(worst, int(diff.max()))
        mismatched += int((diff > 0).sum())
        total += diff.size
        out = _fake_outputs(rng, block)
        LIB.sep_feedback_update(state_c, _u8(mix_u8), _f32(out))
        state_py.update(mix, torch.from_numpy(out)[None, :, :, 16:].clamp(0.0, 1.0))
    return worst, mismatched / total, state_py


def test_kpu_input_matches_feedback_state():
    for profile in (False, True):
        worst, mismatch_rate, state_py = _run_feedback(profile)
        # Lệch tối đa 1 mức lượng tử do làm tròn float32 ở hai phía.
        assert worst <= 1, (profile, worst)
        assert mismatch_rate < 1e-3, (profile, mismatch_rate)
        if profile:
            assert bool(state_py.ready.all())
            assert float(state_py.profile.abs().max()) > 0.0


def test_mask_quantization_and_envelopes():
    rng = np.random.default_rng(1)
    state_c = ctypes.create_string_buffer(16384)
    LIB.sep_feedback_init(state_c, ctypes.c_float(Q_MIN), ctypes.c_float(Q_MAX), 0)
    mix_u8 = rng.integers(0, 256, size=(128, 32), dtype=np.uint8)
    out = rng.uniform(-0.1, 1.4, size=(3, 128, 32)).astype(np.float32)

    mask_u8 = np.zeros((3, 128, 32), dtype=np.uint8)
    LIB.sep_quantize_masks.restype = ctypes.c_float
    max_m = LIB.sep_quantize_masks(_f32(out), _u8(mask_u8))
    assert abs(max_m - float(out.max())) < 1e-6
    ref = np.clip(np.floor(out * (255.0 / max_m) + 0.5), 0, 255)
    assert np.abs(mask_u8.astype(np.int16) - ref.astype(np.int16)).max() <= 1

    envs = np.zeros((3, 16), dtype=np.float32)
    LIB.sep_extract_envelopes(state_c, _u8(mix_u8), _f32(out), _f32(envs))
    mag = np.expm1(mix_u8.astype(np.float64) * float(SCALE))
    bins = np.arange(5, 128, 2)
    ref_env = (np.clip(out[:, bins, 16:], 0, None).astype(np.float64) ** 0.6
               * (mag[bins, 16:] ** 0.6)[None]).sum(axis=1)
    assert np.allclose(envs, ref_env, rtol=2e-4)


def _aad_reference(eeg, envs, w):
    from scipy import signal

    sos = np.array([
        [0.09131490043583199, 0.18262980087166397, 0.09131490043583199, 1.0, -0.9895961683731845, 0.37285773432108604],
        [1.0, -2.0, 1.0, 1.0, -1.9297133221441947, 0.9324344457672739],
    ])
    car = eeg.astype(np.float64) - eeg.astype(np.float64).mean(axis=1, keepdims=True)
    eeg_bp = signal.sosfilt(sos, car, axis=0)
    env_bp = signal.sosfilt(sos, envs.astype(np.float64), axis=1)
    weights = w.astype(np.float64).reshape(20, 8)
    n_total = eeg.shape[0]
    hat = np.array([(eeg_bp[k:k + 20] * weights).sum() for k in range(n_total - 19)])
    prob = np.full(3, 1.0 / 3.0)
    min_gain, keep = 0.17782794, 0.44012667
    history = []
    for block in range(n_total // 16):
        count = (block + 1) * 16 - 19
        rho = np.zeros(3)
        if count >= 62:
            lo = max(0, count - 500)
            rho = np.array([np.corrcoef(hat[lo:count], env_bp[c, lo:count])[0, 1] for c in range(3)])
            soft = np.exp(18.0 * (rho - rho.max()))
            prob = keep * prob + (1.0 - keep) * soft / soft.sum()
        history.append((rho.copy(), prob.copy(), min_gain + (1.0 - min_gain) * prob))
    return history


def test_aad_matches_numpy_reference():
    rng = np.random.default_rng(2)
    n_blocks = 45  # 720 khung: vòng đệm 500 khung quay vòng ít nhất một lần
    n = n_blocks * 16
    envs = np.abs(rng.normal(size=(3, n))).astype(np.float32).cumsum(axis=1)
    envs = (envs - np.linspace(0, 1, n)[None] * envs[:, -1:]).astype(np.float32)
    eeg = (rng.normal(size=(n, 8)) + 0.5 * envs[0][:, None] + 3.0 * rng.normal(size=(n, 1))).astype(np.float32)
    w = (0.05 * rng.normal(size=160)).astype(np.float32)

    aad = Aad()
    LIB.sep_aad_load(ctypes.byref(aad), _f32(w))
    reference = _aad_reference(eeg, envs, w)
    for block in range(n_blocks):
        eeg_blk = np.ascontiguousarray(eeg[block * 16:(block + 1) * 16])
        env_blk = np.ascontiguousarray(envs[:, block * 16:(block + 1) * 16])
        LIB.sep_aad_step(ctypes.byref(aad), _f32(eeg_blk), _f32(env_blk))
        rho, prob, gain = reference[block]
        assert np.allclose(list(aad.rho), rho, atol=1e-7), block
        assert np.allclose(list(aad.prob), prob, atol=1e-7), block
        assert np.allclose(list(aad.gain), gain, atol=1e-7), block
    assert aad.ring_count == 500
    assert max(abs(r) for r in aad.rho) > 0.01


if __name__ == "__main__":
    if LIB is None:
        print("SKIP: khong tim thay gcc")
        sys.exit(0)
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
