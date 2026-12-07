"""Tải, kiểm tra toàn vẹn và nạp dữ liệu KU Leuven AAD (S1..S16, Zenodo 21415059)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import math
import os
import re
import shutil
import subprocess
import sys
from typing import Any
import zipfile

import h5py
import numpy as np
from scipy import signal
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CACHE_DIR = os.path.join(
    ROOT, "output_k210", "kul_aad_3tier_s1_s16", "cache"
)

ZENODO_RECORD_ID = "21415059"
ZENODO_BASE_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}/files"

STORY_KEYS = (
    "part1",
    "part2",
    "part3",
    "part4",
    "rep_part1",
    "rep_part2",
    "rep_part3",
    "rep_part4",
)
SUBJECT_IDS = tuple(f"S{i}" for i in range(1, 17))
EAR_EEG_CHANNELS = ("FT7", "T7", "TP7", "P7", "FT8", "T8", "TP8", "P8")

SPK3_PAIRING = {
    "part1": ("part2_track1_dry.wav", 45.0),
    "part2": ("part1_track1_dry.wav", 45.0),
    "part3": ("part4_track1_dry.wav", 45.0),
    "part4": ("part3_track1_dry.wav", 45.0),
    "rep_part1": ("rep_part2_track1_dry.wav", 30.0),
    "rep_part2": ("rep_part1_track1_dry.wav", 30.0),
    "rep_part3": ("rep_part4_track1_dry.wav", 30.0),
    "rep_part4": ("rep_part3_track1_dry.wav", 30.0),
}

_STIM_RE = re.compile(r"^((?:rep_)?part[1-4])_track([12])_(?:dry|hrtf)\.wav$")


def _find_curl() -> str:
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if curl is None:
        raise RuntimeError("Không tìm thấy curl.exe / curl trong PATH.")
    return curl


def _curl_download(url: str, dest: str, resume: bool = True) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    curl = _find_curl()
    cmd = [curl, "-f", "-sL", "--retry", "3", "--retry-delay", "2"]
    if resume:
        cmd.extend(["-C", "-"])
    cmd.extend(["-o", dest, url])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 and resume:
        # Nếu file cục bộ vượt kích thước hoặc lệch range, tải lại từ đầu
        if os.path.exists(dest):
            os.remove(dest)
        cmd_fresh = [
            curl,
            "-f",
            "-sL",
            "--retry",
            "3",
            "--retry-delay",
            "2",
            "-o",
            dest,
            url,
        ]
        subprocess.run(cmd_fresh, check=True)
    elif proc.returncode != 0:
        raise RuntimeError(f"Tải thất bại ({proc.returncode}): {url}\n{proc.stderr}")


def _verify_stimuli_zip(zip_path: str) -> bool:
    if not os.path.isfile(zip_path) or os.path.getsize(zip_path) < 100_000_000:
        return False
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            if zf.testzip() is not None:
                return False
            names = {os.path.basename(n) for n in zf.namelist()}
            for key in STORY_KEYS:
                if f"{key}_track1_dry.wav" not in names or f"{key}_track2_dry.wav" not in names:
                    return False
        return True
    except (zipfile.BadZipFile, OSError):
        return False


def _verify_mat_hdf5(mat_path: str) -> bool:
    if not os.path.isfile(mat_path) or os.path.getsize(mat_path) < 10_000_000:
        return False
    try:
        with h5py.File(mat_path, "r") as f:
            if "trials" not in f:
                return False
            trials = f["trials"]
            return trials.size == 20
    except OSError:
        return False


def _extract_stimuli_zip(zip_path: str, cache_dir: str) -> str:
    stimuli_dir = os.path.join(cache_dir, "stimuli")
    expected = [
        f"{key}_track{t}_dry.wav" for key in STORY_KEYS for t in (1, 2)
    ]
    if all(os.path.isfile(os.path.join(stimuli_dir, f)) for f in expected):
        return stimuli_dir

    with zipfile.ZipFile(zip_path, "r") as zf:
        has_prefix = any(n.startswith("stimuli/") for n in zf.namelist())
        if has_prefix:
            zf.extractall(cache_dir)
        else:
            os.makedirs(stimuli_dir, exist_ok=True)
            zf.extractall(stimuli_dir)

    missing = [f for f in expected if not os.path.isfile(os.path.join(stimuli_dir, f))]
    if missing:
        raise FileNotFoundError(
            f"Giải nén stimuli.zip thiếu các file dry wav: {missing}"
        )
    return stimuli_dir


def download_kul_dataset(
    cache_dir: str = DEFAULT_CACHE_DIR,
    subjects: tuple[str, ...] = SUBJECT_IDS,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Tải stimuli.zip trước, giải nén, rồi tải S1..S16.mat bằng curl.exe."""
    os.makedirs(cache_dir, exist_ok=True)

    zip_path = os.path.join(cache_dir, "stimuli.zip")
    if not _verify_stimuli_zip(zip_path):
        url = f"{ZENODO_BASE_URL}/stimuli.zip/content"
        print(f"[download] Đang tải stimuli.zip từ {url} ...", flush=True)
        _curl_download(url, zip_path, resume=True)
        if not _verify_stimuli_zip(zip_path):
            os.remove(zip_path)
            _curl_download(url, zip_path, resume=False)
            if not _verify_stimuli_zip(zip_path):
                raise RuntimeError("stimuli.zip bị hỏng sau khi tải lại.")
    stimuli_dir = _extract_stimuli_zip(zip_path, cache_dir)
    print(f"[download] stimuli.zip OK -> {stimuli_dir}", flush=True)

    def _fetch_subject(sid: str) -> tuple[str, str, int]:
        mat_path = os.path.join(cache_dir, f"{sid}.mat")
        if _verify_mat_hdf5(mat_path):
            return sid, mat_path, os.path.getsize(mat_path)
        url = f"{ZENODO_BASE_URL}/{sid}.mat/content"
        _curl_download(url, mat_path, resume=True)
        if not _verify_mat_hdf5(mat_path):
            if os.path.exists(mat_path):
                os.remove(mat_path)
            _curl_download(url, mat_path, resume=False)
            if not _verify_mat_hdf5(mat_path):
                raise RuntimeError(f"{sid}.mat không hợp lệ (HDF5).")
        return sid, mat_path, os.path.getsize(mat_path)

    mat_paths: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_fetch_subject, sid): sid for sid in subjects}
        for fut in as_completed(futs):
            sid, mpath, sz = fut.result()
            mat_paths[sid] = mpath
            print(f"[download] {sid}.mat OK ({sz / (1024 * 1024):.1f} MiB)", flush=True)

    return {
        "cache_dir": cache_dir,
        "stimuli_dir": stimuli_dir,
        "mat_paths": {k: mat_paths[k] for k in subjects},
    }


def _resolve_wav_path(stimuli_dir: str, filename: str) -> str:
    cand1 = os.path.join(stimuli_dir, filename)
    if os.path.isfile(cand1):
        return cand1
    cand2 = os.path.join(stimuli_dir, "stimuli", filename)
    if os.path.isfile(cand2):
        return cand2
    raise FileNotFoundError(f"Không tìm thấy {filename} trong {stimuli_dir}")


def _read_wav_8k(path: str, target_sr: int = 8000) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float64", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if int(sr) != target_sr:
        g = math.gcd(target_sr, int(sr))
        wav = signal.resample_poly(wav, target_sr // g, int(sr) // g)
    return wav.astype(np.float32)


def _norm_rms(x: np.ndarray, target_rms: float) -> np.ndarray:
    rms = math.sqrt(float(np.mean(x.astype(np.float64) ** 2)))
    if rms < 1e-12:
        raise ValueError("Tín hiệu nguồn có RMS ~ 0.")
    return (x * (target_rms / rms)).astype(np.float32)


def build_or_load_story_mixtures(
    cache_dir: str = DEFAULT_CACHE_DIR,
    stimuli_dir: str | None = None,
    target_rms: float = 0.012,
    sr: int = 8000,
    force_rebuild: bool = False,
) -> dict[str, dict[str, Any]]:
    """Dựng hoặc nạp 8 hỗn âm 3 người nói 8 kHz (RMS=0.012, Spk3 lặp vòng nếu ngắn)."""
    if stimuli_dir is None:
        stimuli_dir = os.path.join(cache_dir, "stimuli")
    out_dir = os.path.join(cache_dir, "stories_8k")
    os.makedirs(out_dir, exist_ok=True)

    stories: dict[str, dict[str, Any]] = {}
    for key in STORY_KEYS:
        npz_path = os.path.join(out_dir, f"{key}.npz")
        if os.path.isfile(npz_path) and not force_rebuild:
            with np.load(npz_path) as data:
                mix = data["mix"].astype(np.float32)
                sources = data["sources"].astype(np.float32)
                file_sr = int(data["sr"])
            if file_sr == sr and sources.shape == (3, mix.shape[0]):
                stories[key] = {
                    "mix": mix,
                    "sources": sources,
                    "sr": file_sr,
                    "path": npz_path,
                }
                continue

        spk1_raw = _read_wav_8k(_resolve_wav_path(stimuli_dir, f"{key}_track1_dry.wav"), sr)
        spk2_raw = _read_wav_8k(_resolve_wav_path(stimuli_dir, f"{key}_track2_dry.wav"), sr)
        n_2spk = min(len(spk1_raw), len(spk2_raw))

        spk3_name, shift_sec = SPK3_PAIRING[key]
        spk3_raw = _read_wav_8k(_resolve_wav_path(stimuli_dir, spk3_name), sr)
        shift_samples = int(round(shift_sec * sr))
        spk3_shifted = np.roll(spk3_raw, shift_samples)
        if len(spk3_shifted) < n_2spk:
            spk3 = np.resize(spk3_shifted, n_2spk)
        else:
            spk3 = spk3_shifted[:n_2spk]

        spk1 = _norm_rms(spk1_raw[:n_2spk], target_rms)
        spk2 = _norm_rms(spk2_raw[:n_2spk], target_rms)
        spk3 = _norm_rms(spk3, target_rms)

        sources = np.stack([spk1, spk2, spk3], axis=0).astype(np.float32)
        mix = sources.sum(axis=0).astype(np.float32)
        np.savez(npz_path, mix=mix, sources=sources, sr=np.int32(sr))
        stories[key] = {
            "mix": mix,
            "sources": sources,
            "sr": sr,
            "path": npz_path,
        }

    return stories


def _h5_decode_str(f: h5py.File, obj: Any) -> str:
    if isinstance(obj, h5py.Reference):
        obj = f[obj]
    arr = np.asarray(obj)
    if arr.dtype == object:
        parts = [_h5_decode_str(f, x) for x in arr.flat]
        return "".join(parts)
    if np.issubdtype(arr.dtype, np.integer):
        return "".join(chr(int(c)) for c in arr.flat if int(c) != 0)
    if arr.dtype.kind in ("S", "U"):
        return str(arr.flat[0])
    raise TypeError(f"Không giải mã được chuỗi từ dtype={arr.dtype}")


def _h5_decode_cell_strs(f: h5py.File, ds: h5py.Dataset) -> list[str]:
    arr = np.asarray(ds)
    out: list[str] = []
    for item in arr.flat:
        out.append(_h5_decode_str(f, item).strip())
    return out


def _map_ear_eeg_columns(f: h5py.File, trial_grp: h5py.Group) -> list[int]:
    """Ánh xạ động 8 kênh Ear-EEG từ FileHeader/Channels/Label & RawData/Channels."""
    raw_ch_ds = trial_grp["RawData"]["Channels"]
    raw_ch_arr = np.asarray(raw_ch_ds)

    if raw_ch_arr.dtype == object or raw_ch_arr.dtype.kind in ("S", "U", "u", "i"):
        # Trường hợp RawData/Channels lưu trực tiếp tên kênh
        if raw_ch_arr.dtype == object:
            col_labels = [_h5_decode_str(f, x).strip().upper() for x in raw_ch_arr.flat]
        else:
            col_labels = [_h5_decode_str(f, raw_ch_ds).strip().upper()]
    elif np.issubdtype(raw_ch_arr.dtype, np.floating) or np.issubdtype(raw_ch_arr.dtype, np.integer):
        # Trường hợp chuẩn KU Leuven: RawData/Channels = [1..64], tên kênh nằm ở FileHeader/Channels/Label
        lbl_ds = trial_grp["FileHeader"]["Channels"]["Label"]
        header_labels = [s.upper() for s in _h5_decode_cell_strs(f, lbl_ds)]
        col_labels = []
        for idx_val in raw_ch_arr.flat:
            idx_1based = int(round(float(idx_val)))
            if idx_1based < 1 or idx_1based > len(header_labels):
                raise ValueError(f"Chỉ số kênh ngoài biên: {idx_val}")
            col_labels.append(header_labels[idx_1based - 1])
    else:
        raise ValueError(f"Định dạng RawData/Channels không hỗ trợ: {raw_ch_arr.dtype}")

    label_to_col: dict[str, int] = {}
    for col_idx, lbl in enumerate(col_labels):
        if lbl and lbl not in label_to_col:
            label_to_col[lbl] = col_idx

    missing = [ch for ch in EAR_EEG_CHANNELS if ch.upper() not in label_to_col]
    if missing:
        raise ValueError(
            f"Thiếu kênh Ear-EEG bắt buộc {missing}; tìm thấy {col_labels[:16]}..."
        )
    return [label_to_col[ch.upper()] for ch in EAR_EEG_CHANNELS]


def load_subject_trials(
    subject_id: str | int,
    cache_dir: str = DEFAULT_CACHE_DIR,
) -> list[dict[str, Any]]:
    """Nạp toàn bộ 20 trial của đối tượng Sx và hạ mẫu EEG 128 Hz -> 62.5 Hz."""
    raw_id = str(subject_id).strip()
    if raw_id.lower().endswith(".mat") or os.path.isfile(raw_id):
        mat_path = raw_id
        sid = os.path.splitext(os.path.basename(mat_path))[0]
    else:
        sid = f"S{subject_id}" if isinstance(subject_id, int) else raw_id
        if not sid.startswith("S"):
            sid = f"S{sid}"
        mat_path = os.path.join(cache_dir, f"{sid}.mat")
    if not os.path.isfile(mat_path):
        raise FileNotFoundError(f"Chưa có file {mat_path}")

    loaded: list[dict[str, Any]] = []
    with h5py.File(mat_path, "r") as f:
        trials_ds = f["trials"]
        refs = [ref for ref in trials_ds[()].flat]
        if len(refs) != 20:
            raise ValueError(f"{sid}.mat có {len(refs)} trial (kỳ vọng 20).")

        for t_idx, ref in enumerate(refs):
            g = f[ref]
            sr = float(np.asarray(g["FileHeader"]["SampleRate"]).flat[0])
            if abs(sr - 128.0) > 1e-6:
                raise ValueError(f"{sid} trial {t_idx}: SampleRate={sr} != 128.0")

            ear_cols = _map_ear_eeg_columns(f, g)
            eeg_raw = np.asarray(g["RawData"]["EegData"], dtype=np.float64)
            if eeg_raw.ndim != 2:
                raise ValueError(f"{sid} trial {t_idx}: EegData ndim={eeg_raw.ndim}")
            if eeg_raw.shape[0] == 64 and eeg_raw.shape[1] != 64:
                eeg_64 = eeg_raw.T
            elif eeg_raw.shape[1] == 64 and eeg_raw.shape[0] != 64:
                eeg_64 = eeg_raw
            elif eeg_raw.shape == (64, 64):
                eeg_64 = eeg_raw.T
            else:
                raise ValueError(
                    f"{sid} trial {t_idx}: Không tìm thấy trục 64 kênh trong EegData {eeg_raw.shape}"
                )

            if not np.isfinite(eeg_64).all():
                raise ValueError(f"{sid} trial {t_idx}: EegData chứa NaN/Inf.")

            eeg_ear_128 = np.ascontiguousarray(eeg_64[:, ear_cols], dtype=np.float64)
            eeg_62_5 = signal.resample_poly(eeg_ear_128, 125, 256, axis=0).astype(
                np.float32
            )
            if not np.isfinite(eeg_62_5).all():
                raise ValueError(f"{sid} trial {t_idx}: EEG sau resample chứa NaN/Inf.")

            trial_id = int(round(float(np.asarray(g["TrialID"]).flat[0])))
            att_ear = _h5_decode_str(f, g["attended_ear"]).strip().upper()
            att_track = int(round(float(np.asarray(g["attended_track"]).flat[0])))
            condition = _h5_decode_str(f, g["condition"]).strip().lower()
            experiment = int(round(float(np.asarray(g["experiment"]).flat[0])))
            part = int(round(float(np.asarray(g["part"]).flat[0])))
            rep_val = bool(int(np.asarray(g["repetition"]).flat[0]))
            stimuli = _h5_decode_cell_strs(f, g["stimuli"])
            if len(stimuli) != 2:
                raise ValueError(f"{sid} trial {t_idx}: stimuli={stimuli}")

            if att_ear == "L":
                att_stim, unatt_stim = stimuli[0], stimuli[1]
            elif att_ear == "R":
                att_stim, unatt_stim = stimuli[1], stimuli[0]
            else:
                raise ValueError(f"{sid} trial {t_idx}: attended_ear={att_ear}")

            m_att = _STIM_RE.match(os.path.basename(att_stim))
            m_unatt = _STIM_RE.match(os.path.basename(unatt_stim))
            if m_att is None or m_unatt is None:
                raise ValueError(
                    f"{sid} trial {t_idx}: Không khớp tên stimuli {stimuli}"
                )
            story_key, att_track_str = m_att.group(1), int(m_att.group(2))
            unatt_story, unatt_track_str = m_unatt.group(1), int(m_unatt.group(2))
            if att_track_str != att_track:
                raise ValueError(
                    f"{sid} trial {t_idx}: att_stim track={att_track_str} != attended_track={att_track}"
                )
            if unatt_story != story_key or unatt_track_str != (3 - att_track):
                raise ValueError(
                    f"{sid} trial {t_idx}: cặp stimuli không đồng bộ {stimuli}"
                )
            if story_key not in STORY_KEYS:
                raise ValueError(f"{sid} trial {t_idx}: story_key={story_key}")

            att_idx = att_track - 1
            unatt_idx = 1 - att_idx

            loaded.append(
                {
                    "subject": sid,
                    "trial_idx": t_idx,
                    "trial_id": trial_id,
                    "experiment": experiment,
                    "part": part,
                    "repetition": rep_val,
                    "condition": condition,
                    "attended_ear": att_ear,
                    "attended_track": att_track,
                    "stimuli": tuple(stimuli),
                    "story_key": story_key,
                    "att_idx": att_idx,
                    "unatt_idx": unatt_idx,
                    "ear_channel_indices": tuple(ear_cols),
                    "n_samples_128hz": int(eeg_ear_128.shape[0]),
                    "eeg_62_5": eeg_62_5,
                }
            )

    return loaded


def verify_all_downloaded(cache_dir: str = DEFAULT_CACHE_DIR) -> dict[str, Any]:
    """Dựng 8 hỗn âm và xác thực toàn bộ 16 đối tượng x 20 trial = 320 trial."""
    stories = build_or_load_story_mixtures(cache_dir=cache_dir)
    total_trials = 0
    per_subject: dict[str, dict[str, Any]] = {}
    for sid in SUBJECT_IDS:
        trials = load_subject_trials(sid, cache_dir=cache_dir)
        total_trials += len(trials)
        n_non_rep = sum(1 for t in trials if t["experiment"] in (1, 2))
        n_rep = sum(1 for t in trials if t["experiment"] == 3)
        per_subject[sid] = {
            "n_trials": len(trials),
            "n_exp12": n_non_rep,
            "n_exp3": n_rep,
            "ear_cols": trials[0]["ear_channel_indices"],
            "min_frames_62_5": min(t["eeg_62_5"].shape[0] for t in trials),
            "max_frames_62_5": max(t["eeg_62_5"].shape[0] for t in trials),
        }
        print(
            f"[verify] {sid}: {len(trials)} trials (Exp1+2={n_non_rep}, Exp3={n_rep}), "
            f"ear_cols={trials[0]['ear_channel_indices']}, "
            f"frames=[{per_subject[sid]['min_frames_62_5']}..{per_subject[sid]['max_frames_62_5']}]",
            flush=True,
        )

    for key, info in stories.items():
        rms_vals = [
            math.sqrt(float(np.mean(info["sources"][c].astype(np.float64) ** 2)))
            for c in range(3)
        ]
        print(
            f"[story] {key}: samples={info['mix'].shape[0]} ({info['mix'].shape[0]/8000.0:.2f}s), "
            f"rms={[round(r, 6) for r in rms_vals]}",
            flush=True,
        )

    return {
        "n_stories": len(stories),
        "n_subjects": len(per_subject),
        "total_trials": total_trials,
        "stories": stories,
        "per_subject": per_subject,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Tải và xác thực dữ liệu KUL S1..S16")
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    ap.add_argument("--download-and-verify", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)

    if args.download_and_verify:
        download_kul_dataset(cache_dir=args.cache_dir, max_workers=args.workers)
        res = verify_all_downloaded(cache_dir=args.cache_dir)
        print(
            f"[summary] stories={res['n_stories']}, subjects={res['n_subjects']}, "
            f"total_trials={res['total_trials']}",
            flush=True,
        )
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
