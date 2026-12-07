"""Black-box acceptance & integrity tests for KU Leuven (S1..S16) C99 sep_aad_step & 3-tier benchmark.

Covers SPEC.md & ORIGINAL_REQUEST.md invariants:
1. C99 sep_aad_step bridge parity vs independent SciPy sosfilt + CAR + 20-lag weights (>500 frames ring wrap)
   and strict truncation of trailing <16 frames (never zero-padded).
2. 3-speaker mixture normalization (RMS == 0.012 per source) & Spk3 cyclic wrap without truncating Spk1/Spk2.
3. Zero data leakage in Leave-One-Trial-Out (LOTO) Backward Ridge decoding.
4. Analytical & boundary verification of Geirnaert et al. (2020) MESD Markov formula.
5. Statistical test guards: Holm-Bonferroni step-down adjustment across 5 tau windows and zero-difference Wilcoxon safety.
6. Output isolation in output_k210/kul_aad_3tier_s1_s16/ and non-modification of existing output_k210/ artifacts.
7. Real KU Leuven S1..S16 (.mat) + stimuli validation (320 trials, 128 Hz, 8 ear-EEG channels, finite EEG).

By default, missing M1/M2/M3 modules or missing S1..S16.mat files FAIL (Gate 1 strict mode).
Set KUL_STAGE2_PARTIAL=1 during early Stage 2 development to skip tests awaiting M1/M2/M3 delivery.
"""

from __future__ import annotations

import csv
import ctypes
import importlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
from scipy import signal, stats
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SRC_C = ROOT / "k210_firmware" / "c" / "sep_core.c"
OUTPUT_K210 = ROOT / "output_k210"
BENCH_OUT_DIR = OUTPUT_K210 / "kul_aad_3tier_s1_s16"
CACHE_DIR = BENCH_OUT_DIR / "cache"

EAR_EEG_CHANNELS = ("FT7", "T7", "TP7", "P7", "FT8", "T8", "TP8", "P8")
TAU_WINDOWS_SEC = (2, 5, 10, 20, 30)

# Exact SOS coefficients from k210_firmware/c/sep_core.c (0.5-8 Hz @ 62.5 Hz)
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

ALLOW_PARTIAL = os.environ.get("KUL_STAGE2_PARTIAL", "0") == "1"


def _import_or_gate(module_name: str, testcase: unittest.TestCase):
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        if ALLOW_PARTIAL:
            testcase.skipTest(f"Awaiting {module_name}: {exc}")
        testcase.fail(f"Required module {module_name} is missing: {exc}")


def _resolve_attr(mod, names: tuple[str, ...], testcase: unittest.TestCase, desc: str):
    for name in names:
        if hasattr(mod, name):
            return getattr(mod, name)
    if ALLOW_PARTIAL:
        testcase.skipTest(f"Awaiting {desc} ({names}) on {mod.__name__}")
    testcase.fail(f"Missing expected symbol {names} ({desc}) in {mod.__name__}")


def _compile_sep_core_oracle():
    gcc = shutil.which("gcc")
    if gcc is None:
        raise RuntimeError("gcc not found in PATH")
    tmp = tempfile.mkdtemp(prefix="sep_core_oracle_")
    dll = os.path.join(tmp, "sep_core.dll")
    subprocess.run(
        [gcc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-o", dll, str(SRC_C)],
        check=True,
    )
    return ctypes.CDLL(dll)


def _reference_c99_aad_trace(eeg_62_5: np.ndarray, envs_62_5: np.ndarray, w160: np.ndarray):
    """Independent NumPy/SciPy reference matching sep_aad_step block-by-block."""
    n_blocks = min(eeg_62_5.shape[0], envs_62_5.shape[1]) // 16
    n_aligned = n_blocks * 16
    eeg_use = eeg_62_5[:n_aligned].astype(np.float64)
    env_use = envs_62_5[:, :n_aligned].astype(np.float64)

    car = eeg_use - eeg_use.mean(axis=1, keepdims=True)
    eeg_bp = signal.sosfilt(SOS_C99, car, axis=0)
    env_bp = signal.sosfilt(SOS_C99, env_use, axis=1)

    weights = w160.astype(np.float64).reshape(20, 8)
    n_valid = n_aligned - 19
    hat = np.array([(eeg_bp[k : k + 20] * weights).sum() for k in range(n_valid)], dtype=np.float64)
    env_aligned = env_bp[:, :n_valid]

    prob = np.full(3, 1.0 / 3.0, dtype=np.float64)
    min_gain = 0.17782794
    keep = 0.44012667
    rho_hist, prob_hist, gain_hist = [], [], []
    for blk in range(n_blocks):
        count = (blk + 1) * 16 - 19
        rho = np.zeros(3, dtype=np.float64)
        if count >= 62:
            lo = max(0, count - 500)
            rho = np.array(
                [np.corrcoef(hat[lo:count], env_aligned[c, lo:count])[0, 1] for c in range(3)],
                dtype=np.float64,
            )
            soft = np.exp(18.0 * (rho - rho.max()))
            prob = keep * prob + (1.0 - keep) * soft / soft.sum()
        gain = min_gain + (1.0 - min_gain) * prob
        rho_hist.append(rho)
        prob_hist.append(prob.copy())
        gain_hist.append(gain)

    return {
        "n_blocks": n_blocks,
        "n_aligned": n_aligned,
        "hat": hat,
        "env_bp": env_aligned,
        "rho_hist": np.asarray(rho_hist),
        "prob_hist": np.asarray(prob_hist),
        "gain_hist": np.asarray(gain_hist),
    }


def _reference_mesd_markov(acc_by_tau: dict[float, float], n_max: int = 30, r_gain: float = 0.65, p0: float = 0.8):
    """Independent Geirnaert et al. (IEEE TNSRE 2020) MESD solver per SPEC.md 4.2."""
    best_mesd = math.inf
    best_tau = None
    best_n = None
    for tau, acc in acc_by_tau.items():
        p = float(np.clip(acc, 0.0, 0.9999))
        if p <= 0.505:
            continue
        q = 1.0 - p
        for n in range(2, n_max + 1):
            P = np.zeros((n, n), dtype=np.float64)
            P[0, 0], P[0, 1] = q, p
            for i in range(1, n - 1):
                P[i, i - 1], P[i, i + 1] = q, p
            P[n - 1, n - 2], P[n - 1, n - 1] = q, p

            # Stationary distribution (P^T - I) pi = 0, sum(pi) = 1
            A = P.T - np.eye(n, dtype=np.float64)
            A[-1, :] = 1.0
            b = np.zeros(n, dtype=np.float64)
            b[-1] = 1.0
            pi = np.linalg.solve(A, b)

            s_min = int(math.ceil(r_gain * (n - 1)))
            if float(pi[s_min:].sum()) < p0:
                continue

            Q_trans = P[:-1, :-1]
            t_hit = np.linalg.solve(np.eye(n - 1, dtype=np.float64) - Q_trans, np.ones(n - 1, dtype=np.float64)) * float(tau)
            esd = float(t_hit[0])
            if esd < best_mesd:
                best_mesd = esd
                best_tau = tau
                best_n = n
    return best_mesd, best_tau, best_n


def _reference_holm_bonferroni(p_values: list[float] | np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    adj_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for k, idx in enumerate(order):
        val = min(1.0, (m - k) * p[idx])
        running_max = max(running_max, val)
        adj_sorted[k] = running_max
    out = np.empty(m, dtype=np.float64)
    out[order] = adj_sorted
    return out


class TestC99BridgeParity(unittest.TestCase):
    def test_00_c99_sep_aad_step_compiled_oracle_over_500_frames(self):
        lib = _compile_sep_core_oracle()

        class _Aad(ctypes.Structure):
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

        rng = np.random.default_rng(2026)
        n_blocks = 45
        n = n_blocks * 16
        envs = np.abs(rng.normal(size=(3, n))).astype(np.float32)
        eeg = (rng.normal(size=(n, 8)) + 0.6 * envs[0][:, None] + 2.5 * rng.normal(size=(n, 1))).astype(np.float32)
        w = (0.04 * rng.normal(size=160)).astype(np.float32)
        ref = _reference_c99_aad_trace(eeg, envs, w)

        aad = _Aad()
        lib.sep_aad_load(ctypes.byref(aad), w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        for blk in range(n_blocks):
            eeg_blk = np.ascontiguousarray(eeg[blk * 16 : (blk + 1) * 16])
            env_blk = np.ascontiguousarray(envs[:, blk * 16 : (blk + 1) * 16])
            lib.sep_aad_step(
                ctypes.byref(aad),
                eeg_blk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                env_blk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            self.assertTrue(np.allclose(list(aad.rho), ref["rho_hist"][blk], atol=1e-7))
            self.assertTrue(np.allclose(list(aad.prob), ref["prob_hist"][blk], atol=1e-7))
            self.assertTrue(np.allclose(list(aad.gain), ref["gain_hist"][blk], atol=1e-7))
        self.assertEqual(aad.ring_count, 500)
        self.assertEqual(aad.seen, n)

    def test_01_oracle_and_bridge_parity_over_500_frames_and_truncation(self):
        rng = np.random.default_rng(2026)
        n_blocks = 45
        trailing = 11  # < 16 frames: MUST be truncated, NEVER zero-padded
        n_raw = n_blocks * 16 + trailing  # 731 frames (> 500 ring size)

        envs = np.abs(rng.normal(size=(3, n_raw))).astype(np.float32)
        eeg = (rng.normal(size=(n_raw, 8)) + 0.6 * envs[0][:, None] + 2.5 * rng.normal(size=(n_raw, 1))).astype(np.float32)
        w = (0.04 * rng.normal(size=160)).astype(np.float32)

        ref = _reference_c99_aad_trace(eeg, envs, w)
        self.assertEqual(ref["n_blocks"], n_blocks)
        self.assertEqual(ref["n_aligned"], n_blocks * 16)
        self.assertEqual(len(ref["hat"]), n_blocks * 16 - 19)

        # Verify bridge implementation
        bridge = _import_or_gate("kul_aad_benchmark.c_aad_bridge", self)
        run_fn = _resolve_attr(
            bridge,
            ("run_sep_aad_step_trial",),
            self,
            "C99 sep_aad_step sequence runner",
        )

        res_full = run_fn(w, eeg, envs)
        res_trunc = run_fn(w, eeg[: n_blocks * 16], envs[:, : n_blocks * 16])

        hat_full = np.asarray(res_full["e_hat"], dtype=np.float64)
        hat_trunc = np.asarray(res_trunc["e_hat"], dtype=np.float64)
        env_bp_full = np.asarray(res_full["env_bp"], dtype=np.float64)

        # Trailing <16 frames MUST be truncated, not zero-padded
        self.assertEqual(int(res_full["n_blocks"]), n_blocks)
        self.assertEqual(int(res_full["n_frames_aligned"]), n_blocks * 16)
        self.assertEqual(int(res_full["n_frames_dropped"]), trailing)
        self.assertEqual(len(hat_full), len(ref["hat"]))
        self.assertTrue(np.array_equal(hat_full, hat_trunc), "Trailing <16 frames altered output (zero-padded instead of truncated)")

        # Exact parity with SciPy sosfilt + CAR + 20-lag weights (ring wrap > 500 frames)
        self.assertTrue(np.allclose(hat_full, ref["hat"], atol=1e-5, rtol=1e-5))
        self.assertTrue(np.allclose(env_bp_full, ref["env_bp"], atol=1e-5, rtol=1e-5))
        self.assertTrue(np.allclose(res_full["rho_hist"], ref["rho_hist"], atol=1e-6))
        self.assertTrue(np.allclose(res_full["prob_hist"], ref["prob_hist"], atol=1e-6))
        self.assertTrue(np.allclose(res_full["gain_hist"], ref["gain_hist"], atol=1e-6))

    def test_02_eeg_128hz_to_62_5hz_downsampling_ratio(self):
        data_kul = _import_or_gate("kul_aad_benchmark.data_kul", self)
        load_subj = _resolve_attr(
            data_kul,
            ("load_subject_trials",),
            self,
            "KU Leuven subject loader",
        )

        n_samples_128 = 128 * 10  # 10s @ 128 Hz
        t = np.arange(n_samples_128, dtype=np.float64) / 128.0
        # Shuffled 64-channel layout to verify dynamic channel-name mapping
        all_labels = [f"CH{i:02d}" for i in range(64)]
        shuffled_cols = [50, 3, 27, 14, 61, 8, 39, 19]
        for ch_name, col_idx in zip(EAR_EEG_CHANNELS, shuffled_cols):
            all_labels[col_idx] = ch_name

        rng = np.random.default_rng(128)
        eeg_64 = rng.normal(scale=5.0, size=(n_samples_128, 64)).astype(np.float64)
        ear_sig = np.stack(
            [np.sin(2.0 * np.pi * (1.5 + 0.3 * ch) * t) for ch in range(8)],
            axis=1,
        )
        for ch_idx, col_idx in enumerate(shuffled_cols):
            eeg_64[:, col_idx] = ear_sig[:, ch_idx]

        expected_62_5 = signal.resample_poly(ear_sig, 125, 256, axis=0).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            mat_path = Path(tmpdir) / "S99.mat"
            with h5py.File(mat_path, "w") as f:
                refs = []
                tr_grp_root = f.create_group("trial_objs")
                for idx in range(20):
                    g = tr_grp_root.create_group(f"t_{idx:02d}")
                    fh = g.create_group("FileHeader")
                    fh.create_dataset("SampleRate", data=np.array([[128.0]], dtype=np.float64))
                    ch_grp = fh.create_group("Channels")
                    lbl_refs = []
                    lbl_store = g.create_group("_lbls")
                    for li, lbl in enumerate(all_labels):
                        ds = lbl_store.create_dataset(
                            f"l_{li:02d}",
                            data=np.array([[ord(c)] for c in lbl], dtype=np.uint16),
                        )
                        lbl_refs.append(ds.ref)
                    ch_grp.create_dataset("Label", data=np.array(lbl_refs, dtype=object).reshape(1, -1))

                    rd = g.create_group("RawData")
                    rd.create_dataset("Channels", data=np.arange(1, 65, dtype=np.float64).reshape(1, -1))
                    rd.create_dataset("EegData", data=eeg_64.T)  # (64, T) orientation

                    g.create_dataset("TrialID", data=np.array([[idx + 1]], dtype=np.float64))
                    g.create_dataset("attended_ear", data=np.array([[ord("L")]], dtype=np.uint16))
                    g.create_dataset("attended_track", data=np.array([[1.0]], dtype=np.float64))
                    g.create_dataset("condition", data=np.array([[ord(c)] for c in "dry"], dtype=np.uint16))
                    g.create_dataset("experiment", data=np.array([[1.0]], dtype=np.float64))
                    g.create_dataset("part", data=np.array([[1.0]], dtype=np.float64))
                    g.create_dataset("repetition", data=np.array([[0.0]], dtype=np.float64))

                    st_store = g.create_group("_stims")
                    s1 = st_store.create_dataset("s1", data=np.array([[ord(c)] for c in "part1_track1_dry.wav"], dtype=np.uint16))
                    s2 = st_store.create_dataset("s2", data=np.array([[ord(c)] for c in "part1_track2_dry.wav"], dtype=np.uint16))
                    g.create_dataset("stimuli", data=np.array([s1.ref, s2.ref], dtype=object).reshape(2, 1))
                    refs.append(g.ref)

                f.create_dataset("trials", data=np.array(refs, dtype=object).reshape(20, 1))

            trials = load_subj(str(mat_path))
            self.assertEqual(len(trials), 20)
            tr0 = trials[0]
            self.assertEqual(int(tr0["n_samples_128hz"]), n_samples_128)
            self.assertEqual(tuple(tr0["ear_channel_indices"]), tuple(shuffled_cols))
            self.assertEqual(tr0["eeg_62_5"].shape, expected_62_5.shape)
            self.assertTrue(np.allclose(tr0["eeg_62_5"], expected_62_5, atol=1e-5))


class TestThreeSpeakerMixtureAndWrap(unittest.TestCase):
    def test_01_rms_0_012_and_spk3_cyclic_wrap_preserves_spk1_spk2_length(self):
        data_kul = _import_or_gate("kul_aad_benchmark.data_kul", self)
        mix_fn = _resolve_attr(
            data_kul,
            ("build_or_load_story_mixtures",),
            self,
            "3-speaker story mixture builder",
        )
        sr = 8000
        n1 = sr * 120  # 120s
        n2 = sr * 110  # 110s -> n_2spk = 110s
        n3 = sr * 40   # 40s (shorter than min(n1, n2))

        with tempfile.TemporaryDirectory() as tmpdir:
            stim_dir = Path(tmpdir) / "stimuli"
            stim_dir.mkdir(parents=True, exist_ok=True)

            # Write all 8 story dry pairs; part1 uses (120s, 110s) and Spk3=part2_track1 (40s)
            for key in data_kul.STORY_KEYS:
                if key == "part1":
                    len1, len2 = n1, n2
                elif key == "part2":
                    len1, len2 = n3, sr * 50
                else:
                    len1, len2 = sr * 8, sr * 8
                t_a = np.arange(len1, dtype=np.float32) / sr
                t_b = np.arange(len2, dtype=np.float32) / sr
                wav1 = (0.3 * np.sin(2.0 * np.pi * 180.0 * t_a)).astype(np.float32)
                wav2 = (0.5 * np.sin(2.0 * np.pi * 260.0 * t_b)).astype(np.float32)
                sf.write(str(stim_dir / f"{key}_track1_dry.wav"), wav1, sr)
                sf.write(str(stim_dir / f"{key}_track2_dry.wav"), wav2, sr)

            stories = mix_fn(
                cache_dir=tmpdir,
                stimuli_dir=str(stim_dir),
                target_rms=0.012,
                sr=sr,
                force_rebuild=True,
            )
            self.assertEqual(set(stories.keys()), set(data_kul.STORY_KEYS))

            p1 = stories["part1"]
            mix = np.asarray(p1["mix"])
            sources = np.asarray(p1["sources"])

            expected_len = min(n1, n2)
            self.assertEqual(len(mix), expected_len, "Spk1/Spk2 must NOT be truncated to len(Spk3)")
            self.assertEqual(sources.shape, (3, expected_len))
            self.assertEqual(mix.dtype, np.float32)

            for idx in range(3):
                rms = float(np.sqrt(np.mean(sources[idx].astype(np.float64) ** 2)))
                self.assertAlmostEqual(rms, 0.012, delta=1e-4, msg=f"Source {idx} RMS != 0.012")

            # Verify Spk3 was cyclically wrapped across the full n_2spk length (non-zero energy past 40s)
            self.assertGreater(float(np.sqrt(np.mean(sources[2, n3:] ** 2))), 0.005)
            self.assertTrue(np.allclose(mix, sources.sum(axis=0), atol=1e-6))

        # Also validate real cached 8 stories under CACHE_DIR/stories_8k
        stories_dir = CACHE_DIR / "stories_8k"
        for key in data_kul.STORY_KEYS:
            npz_path = stories_dir / f"{key}.npz"
            self.assertTrue(npz_path.is_file(), f"Missing real cached story mixture: {npz_path}")
            with np.load(npz_path) as d:
                sources = np.asarray(d["sources"], dtype=np.float64)
                mix = np.asarray(d["mix"], dtype=np.float64)
                self.assertEqual(sources.shape, (3, mix.shape[0]))
                for idx in range(3):
                    rms = float(np.sqrt(np.mean(sources[idx] ** 2)))
                    self.assertAlmostEqual(rms, 0.012, delta=1e-4)


class TestZeroDataLeakageLOTO(unittest.TestCase):
    def test_01_corrupting_held_out_trial_does_not_change_decoder_weights(self):
        mod = None
        for mod_name in ("kul_aad_benchmark.c_aad_bridge", "kul_aad_benchmark.loto_eval"):
            try:
                mod = importlib.import_module(mod_name)
                if hasattr(mod, "train_backward_ridge_c99"):
                    break
            except ImportError:
                continue
        if mod is None or not hasattr(mod, "train_backward_ridge_c99"):
            if ALLOW_PARTIAL:
                self.skipTest("Awaiting train_backward_ridge_c99 in c_aad_bridge or loto_eval")
            self.fail("Missing train_backward_ridge_c99 in kul_aad_benchmark.c_aad_bridge / loto_eval")

        train_fn = getattr(mod, "train_backward_ridge_c99")
        rng = np.random.default_rng(77)
        n_trials = 6
        n_frames = 320  # 20 blocks @ 62.5 Hz
        trials = []
        for idx in range(n_trials):
            env = np.abs(rng.normal(size=n_frames)).astype(np.float32)
            eeg = (rng.normal(size=(n_frames, 8)) + 0.4 * env[:, None]).astype(np.float32)
            trials.append({"eeg": eeg, "env_att": env, "trial_id": idx})

        # Evaluate fold i = 2 cleanly vs with massively corrupted test trial 2
        held_out = 2
        corrupted = [dict(t) for t in trials]
        corrupted[held_out]["eeg"] = -999.0 * trials[held_out]["eeg"] + 5000.0
        corrupted[held_out]["env_att"] = np.zeros_like(trials[held_out]["env_att"])

        train_clean = [t for k, t in enumerate(trials) if k != held_out]
        train_from_corrupted = [t for k, t in enumerate(corrupted) if k != held_out]
        w_clean = np.asarray(
            train_fn([t["eeg"] for t in train_clean], [t["env_att"] for t in train_clean]),
            dtype=np.float64,
        )
        w_from_corrupted = np.asarray(
            train_fn([t["eeg"] for t in train_from_corrupted], [t["env_att"] for t in train_from_corrupted]),
            dtype=np.float64,
        )
        self.assertEqual(w_clean.shape, (160,))
        self.assertTrue(np.isfinite(w_clean).all())
        self.assertTrue(np.array_equal(w_clean, w_from_corrupted))

        # Independent Ridge oracle parity check (alpha_rel=150.0)
        rtr = np.zeros((160, 160), dtype=np.float64)
        rty = np.zeros(160, dtype=np.float64)
        for t in train_clean:
            eeg_arr = t["eeg"].astype(np.float64)
            env_arr = t["env_att"].astype(np.float64)
            car = eeg_arr - eeg_arr.mean(axis=1, keepdims=True)
            eeg_bp = signal.sosfilt(SOS_C99, car, axis=0)
            env_bp = signal.sosfilt(SOS_C99, env_arr, axis=0)
            eeg_bp /= np.std(eeg_bp) + 1e-12
            env_bp /= np.std(env_bp) + 1e-12
            x_mat = np.array(
                [eeg_bp[k : k + 20].reshape(-1) for k in range(len(eeg_arr) - 19)],
                dtype=np.float64,
            )
            y_vec = env_bp[: len(env_arr) - 19]
            rtr += x_mat.T @ x_mat
            rty += x_mat.T @ y_vec
        lam = 150.0 * np.trace(rtr) / 160.0
        w_ref = np.linalg.solve(rtr + lam * np.eye(160), rty).astype(np.float32)
        self.assertTrue(np.allclose(w_clean, w_ref, atol=1e-6))

        # If a LOTO fold helper exists (M3 loto_eval), verify passing ALL trials with trial 2 corrupted
        try:
            loto_mod = importlib.import_module("kul_aad_benchmark.loto_eval")
        except ImportError:
            loto_mod = None
        if loto_mod is not None and hasattr(loto_mod, "run_loto_fold"):
            fold_clean = loto_mod.run_loto_fold(trials, held_out_idx=held_out)
            fold_corr = loto_mod.run_loto_fold(corrupted, held_out_idx=held_out)
            w_fold_clean = np.asarray(fold_clean["w"], dtype=np.float64)
            w_fold_corr = np.asarray(fold_corr["w"], dtype=np.float64)
            self.assertTrue(
                np.allclose(w_fold_clean, w_fold_corr, atol=1e-7),
                "Test trial corruption leaked into LOTO decoder weights w[160]!",
            )

        # Non-vacuity check: changing a training trial MUST change w
        w_mod = np.asarray(
            train_fn(
                [train_clean[0]["eeg"] * 0.1 + rng.normal(size=(n_frames, 8)).astype(np.float32)]
                + [t["eeg"] for t in train_clean[1:]],
                [t["env_att"] for t in train_clean],
            ),
            dtype=np.float64,
        )
        self.assertFalse(np.allclose(w_clean, w_mod, atol=1e-6), "Weights did not depend on training data")


class TestMESDMarkovFormula(unittest.TestCase):
    def test_00_reference_markov_analytical_and_chance_inf(self):
        chance_map = {2: 0.50, 5: 0.50, 10: 0.50, 20: 0.50, 30: 0.50}
        mesd_inf, tau_inf, n_inf = _reference_mesd_markov(chance_map)
        self.assertTrue(math.isinf(mesd_inf))
        self.assertIsNone(tau_inf)
        self.assertIsNone(n_inf)

        # Single valid window tau=10 with p=0.85 -> N=2 has pi_1 = 0.85 >= 0.8, ESD = 10 / 0.85
        single_map = {2: 0.50, 5: 0.50, 10: 0.85, 20: 0.50, 30: 0.50}
        mesd_10, tau_10, n_10 = _reference_mesd_markov(single_map)
        self.assertAlmostEqual(mesd_10, 10.0 / 0.85, places=9)
        self.assertEqual(tau_10, 10)
        self.assertEqual(n_10, 2)

    def test_01_implementation_mesd_markov_matches_analytical(self):
        chance_map = {2: 0.50, 5: 0.50, 10: 0.50, 20: 0.50, 30: 0.50}
        single_map = {2: 0.50, 5: 0.50, 10: 0.85, 20: 0.50, 30: 0.50}

        # Verify implementation compute_mesd_markov
        mod = None
        for mod_name in ("kul_aad_benchmark.c_aad_bridge", "kul_aad_benchmark.loto_eval"):
            try:
                mod = importlib.import_module(mod_name)
                if hasattr(mod, "compute_mesd_markov"):
                    break
            except ImportError:
                continue
        if mod is None or not hasattr(mod, "compute_mesd_markov"):
            if ALLOW_PARTIAL:
                self.skipTest("Awaiting compute_mesd_markov")
            self.fail("Missing compute_mesd_markov in kul_aad_benchmark")

        mesd_fn = getattr(mod, "compute_mesd_markov")

        def _extract_mesd(res):
            if isinstance(res, dict):
                return float(res["mesd_sec"] if "mesd_sec" in res else res["mesd"])
            if isinstance(res, tuple):
                return float(res[0])
            return float(res)

        self.assertTrue(math.isinf(_extract_mesd(mesd_fn(chance_map))))
        self.assertAlmostEqual(_extract_mesd(mesd_fn(single_map)), 10.0 / 0.85, places=6)

        # Monotonicity: higher accuracy -> lower MESD
        low_curve = {2: 0.62, 5: 0.68, 10: 0.74, 20: 0.79, 30: 0.82}
        high_curve = {2: 0.70, 5: 0.78, 10: 0.86, 20: 0.91, 30: 0.94}
        mesd_low = _extract_mesd(mesd_fn(low_curve))
        mesd_high = _extract_mesd(mesd_fn(high_curve))
        ref_low, _, _ = _reference_mesd_markov(low_curve)
        ref_high, _, _ = _reference_mesd_markov(high_curve)
        self.assertAlmostEqual(mesd_low, ref_low, places=6)
        self.assertAlmostEqual(mesd_high, ref_high, places=6)
        self.assertLess(mesd_high, mesd_low)


class TestStatisticalGuards(unittest.TestCase):
    def test_00_reference_holm_bonferroni_step_down(self):
        raw = [0.001, 0.04, 0.015, 0.2, 0.02]
        expected_holm = np.array([0.005, 0.08, 0.06, 0.2, 0.06])
        self.assertTrue(np.allclose(_reference_holm_bonferroni(raw), expected_holm, atol=1e-12))

    def test_01_holm_bonferroni_and_zero_diff_wilcoxon(self):

        mod = _import_or_gate("kul_aad_benchmark.loto_eval", self)
        stat_fn = _resolve_attr(
            mod,
            ("compute_tau_stats", "run_subject_stats", "test_above_chance"),
            self,
            "statistical test suite (t-test + Wilcoxon + Holm-Bonferroni)",
        )

        # Zero-difference guard: all 16 subjects exactly at chance (50.0%)
        chance_scores = {tau: np.full(16, 50.0, dtype=np.float64) for tau in TAU_WINDOWS_SEC}
        res_zero = stat_fn(chance_scores, chance=50.0)
        for tau in TAU_WINDOWS_SEC:
            entry = res_zero[tau] if tau in res_zero else res_zero[str(tau)]
            self.assertAlmostEqual(float(entry["wilcoxon_p_raw"]), 1.0, places=6)
            self.assertAlmostEqual(float(entry["wilcoxon_p_holm"]), 1.0, places=6)
            self.assertAlmostEqual(float(entry["ttest_p_raw"]), 1.0, places=6)
            self.assertAlmostEqual(float(entry["ttest_p_holm"]), 1.0, places=6)

        # Positive signal above chance: verify Holm >= raw and monotonicity
        rng = np.random.default_rng(99)
        pos_scores = {
            2: 55.0 + rng.normal(0.0, 4.0, size=16),
            5: 61.0 + rng.normal(0.0, 4.0, size=16),
            10: 68.0 + rng.normal(0.0, 4.0, size=16),
            20: 74.0 + rng.normal(0.0, 4.0, size=16),
            30: 78.0 + rng.normal(0.0, 4.0, size=16),
        }
        res_pos = stat_fn(pos_scores, chance=50.0)
        t_raw = [float((res_pos[t] if t in res_pos else res_pos[str(t)])["ttest_p_raw"]) for t in TAU_WINDOWS_SEC]
        t_holm = [float((res_pos[t] if t in res_pos else res_pos[str(t)])["ttest_p_holm"]) for t in TAU_WINDOWS_SEC]
        w_raw = [float((res_pos[t] if t in res_pos else res_pos[str(t)])["wilcoxon_p_raw"]) for t in TAU_WINDOWS_SEC]
        w_holm = [float((res_pos[t] if t in res_pos else res_pos[str(t)])["wilcoxon_p_holm"]) for t in TAU_WINDOWS_SEC]

        self.assertTrue(np.allclose(t_holm, _reference_holm_bonferroni(t_raw), atol=1e-10))
        self.assertTrue(np.allclose(w_holm, _reference_holm_bonferroni(w_raw), atol=1e-10))
        for p_r, p_h in zip(t_raw, t_holm):
            self.assertGreaterEqual(p_h + 1e-12, p_r)
            self.assertLessEqual(p_h, 1.0)


class TestOutputIsolationAndSchema(unittest.TestCase):
    def test_00_existing_output_k210_artifacts_untouched(self):
        legacy_hw = OUTPUT_K210 / "a100_ar_rgb_deploy" / "kul_board_test" / "k210_hw_kul_40s_report.json"
        legacy_ckpt_ar = OUTPUT_K210 / "a100_ar_rgb_ep41" / "epoch=41-best.ckpt"
        legacy_ckpt_a2 = OUTPUT_K210 / "optA2_conv12s_ft_eval" / "epoch=59-best.ckpt"
        for p in (legacy_ckpt_ar, legacy_ckpt_a2, legacy_hw):
            self.assertTrue(p.is_file(), f"Missing legacy artifact: {p}")

    def test_01_benchmark_outputs_isolated_and_schema_valid(self):
        # Verify output target directory config points strictly under kul_aad_3tier_s1_s16
        runner = _import_or_gate("kul_aad_benchmark.run_kul_3tier_s1_s16", self)
        out_dir = Path(_resolve_attr(runner, ("OUTPUT_DIR", "DEFAULT_OUT_DIR", "BENCH_OUT_DIR"), self, "output dir"))
        self.assertEqual(out_dir.resolve(), BENCH_OUT_DIR.resolve())

        summary_json = BENCH_OUT_DIR / "summary_3tier_s1_s16.json"
        per_subj_csv = BENCH_OUT_DIR / "per_subject_metrics.csv"
        report_md = BENCH_OUT_DIR / "REPORT_3TIER_S1_S16.md"
        if not summary_json.is_file():
            if ALLOW_PARTIAL:
                self.skipTest("Awaiting M3 final benchmark outputs in kul_aad_3tier_s1_s16/")
            self.fail(f"Missing final summary JSON: {summary_json}")

        self.assertTrue(per_subj_csv.is_file(), f"Missing CSV: {per_subj_csv}")
        self.assertTrue(report_md.is_file(), f"Missing Markdown report: {report_md}")

        with open(summary_json, encoding="utf-8") as f:
            summary = json.load(f)
        self.assertEqual(summary["dataset"]["n_subjects"], 16)
        self.assertEqual(summary["dataset"]["total_trials"], 320)
        self.assertEqual(summary["dataset"]["tau_windows_sec"], list(TAU_WINDOWS_SEC))
        self.assertEqual(summary["parity_gate"]["status"], "PASS")
        for req_tier in (
            "tier1_clean",
            "tier2b_ar_rgb_ep41_oracle256ms",
            "tier2b_opt_a2_ep59_fp32_oracle256ms",
            "tier2b_opt_a2_ep59_qat_oracle256ms",
            "tier3_ar_rgb_ep41_pt",
            "tier3_opt_a2_ep59_fp32_pt",
            "tier3_opt_a2_ep59_qat_pt",
        ):
            self.assertEqual(summary["tier_status"][req_tier]["status"], "AVAILABLE")
            self.assertIn(req_tier, summary["scopes"]["full_20_trials"]["tiers"])

        with open(per_subj_csv, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        full_subjs = {r["subject"] for r in rows if r["scope"] == "full_20_trials"}
        nonrep_subjs = {r["subject"] for r in rows if r["scope"] == "nonrep_exp12_8_trials"}
        self.assertEqual(len(full_subjs), 16)
        self.assertEqual(len(nonrep_subjs), 16)

        # Ensure primary separation metric is SI-SNRi and no SDRi conclusions
        raw_text = report_md.read_text(encoding="utf-8")
        self.assertIn("SI-SNRi", raw_text)
        self.assertIn("MESD", raw_text)
        self.assertNotIn("SDRi", raw_text)
        self.assertIsInstance(summary, dict)


class TestTier2Tier3SeparationAndBoardContracts(unittest.TestCase):
    def test_01_m2_modules_and_board_reports_contract(self):
        sep_runners = _import_or_gate("kul_aad_benchmark.sep_runners", self)
        _import_or_gate("kul_aad_benchmark.k210_hw_runner", self)
        _import_or_gate("kul_aad_benchmark.remote_spmamba_kul", self)
        self.assertTrue(hasattr(sep_runners, "__name__"))

        sep_cache = BENCH_OUT_DIR / "sep_cache"
        if not sep_cache.is_dir():
            if ALLOW_PARTIAL:
                self.skipTest("Awaiting M2 sep_cache outputs")
            self.fail(f"Missing M2 sep_cache directory: {sep_cache}")

        ncc_rep = BENCH_OUT_DIR / "a2_export" / "ncc_compile_report.json"
        self.assertTrue(ncc_rep.is_file(), f"Missing A2 ncc compile report: {ncc_rep}")
        nc_data = json.loads(ncc_rep.read_text(encoding="utf-8"))
        for part in ("encoder", "decoder"):
            self.assertEqual(int(nc_data[part]["QuantizedConv2D"]), 0, f"{part} fell back to QuantizedConv2D")
            self.assertLessEqual(float(nc_data[part]["working_mem_mib"]), 2.0, f"{part} SRAM > 2 MiB")

        board_dir = BENCH_OUT_DIR / "board_reports"
        for mode in ("ar_rgb", "opt_a2"):
            rep_path = board_dir / f"board_report_{mode}.json"
            self.assertTrue(rep_path.is_file(), f"Missing COM4 board report: {rep_path}")
            bdata = json.loads(rep_path.read_text(encoding="utf-8"))
            self.assertNotIn("M_ERR|", json.dumps(bdata), f"Board error marker found in {rep_path}")
            self.assertLess(float(bdata["elf"]["total_static_mib"]), 6.0)
            for clip_key in ("kul_40s_dual_phase", "kul_180s_part3"):
                clip = bdata[clip_key]
                self.assertEqual(clip["source_tag"], "[Board K210 COM4]")
                self.assertTrue(math.isfinite(float(clip["board_global_sisnri_db"])))
                self.assertGreater(float(clip["aad_parity_cos_prob_vs_c99"]), 0.999)


class TestRealKULeuvenDatasetIntegrity(unittest.TestCase):
    def test_01_s1_to_s16_mat_320_trials_128hz_8_ear_channels_finite(self):
        mat_files = [CACHE_DIR / f"S{i}.mat" for i in range(1, 17)]
        missing = [str(p) for p in mat_files if not p.is_file()]
        if missing:
            if ALLOW_PARTIAL:
                self.skipTest(f"Awaiting S1..S16.mat download ({len(missing)} missing)")
            self.fail(f"Missing KU Leuven .mat files: {missing[:4]} (total {len(missing)})")

        data_kul = _import_or_gate("kul_aad_benchmark.data_kul", self)
        load_subj = _resolve_attr(
            data_kul,
            ("load_subject_trials",),
            self,
            "KU Leuven subject loader",
        )

        total_trials = 0
        for idx in range(1, 17):
            sid = f"S{idx}"
            mat_path = CACHE_DIR / f"{sid}.mat"
            trials = load_subj(sid, cache_dir=str(CACHE_DIR))
            self.assertEqual(len(trials), 20, f"{sid}.mat expected 20 trials, got {len(trials)}")
            total_trials += len(trials)

            # Direct independent HDF5 check on Sx.mat for SampleRate, 8 Ear-EEG channels, and finiteness
            with h5py.File(mat_path, "r") as f:
                refs = [ref for ref in f["trials"][()].flat]
                self.assertEqual(len(refs), 20)
                for t_idx, (tr, ref) in enumerate(zip(trials, refs)):
                    g = f[ref]
                    sr_mat = float(np.asarray(g["FileHeader"]["SampleRate"]).flat[0])
                    self.assertEqual(sr_mat, 128.0, f"{sid} trial {t_idx} SampleRate={sr_mat} != 128.0")
                    raw_eeg = np.asarray(g["RawData"]["EegData"], dtype=np.float64)
                    self.assertTrue(np.isfinite(raw_eeg).all(), f"{sid} trial {t_idx} raw EEG has NaN/Inf")

                    eeg_62_5 = np.asarray(tr["eeg_62_5"])
                    self.assertEqual(eeg_62_5.ndim, 2)
                    self.assertEqual(eeg_62_5.shape[1], 8)
                    self.assertTrue(np.isfinite(eeg_62_5).all())
                    n_128 = int(tr["n_samples_128hz"])
                    self.assertGreater(n_128, 0)
                    self.assertEqual(eeg_62_5.shape[0], math.ceil(n_128 * 125 / 256))
                    self.assertEqual(len(set(tr["ear_channel_indices"])), 8)
                    self.assertIn(tr["story_key"], data_kul.STORY_KEYS)
                    self.assertIn(tr["att_idx"], (0, 1))
                    self.assertEqual(tr["unatt_idx"], 1 - tr["att_idx"])

        self.assertEqual(total_trials, 320)


if __name__ == "__main__":
    unittest.main()
