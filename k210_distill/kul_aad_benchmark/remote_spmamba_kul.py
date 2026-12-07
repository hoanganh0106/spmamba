#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Teacher SPMamba (16 kHz, 6.04M params) separation runner for KU Leuven 8 kHz mixtures.

Designed to run on DGX A100 (`dgx02` GPU node AFTER explicit user permission per R3).
NEVER invokes srun/sbatch or touches SLURM jobs.

Pipeline per story (`stories_8k/<story_key>.npz`):
  1. Upsample `mix_8k` and `sources_8k` (`8 kHz -> 16 kHz` via `scipy.signal.resample_poly(..., 2, 1)`).
  2. Run SPMamba in `4.0 s` (`64,000` samples) chunks to avoid 80 GB OOM on long 400s+ stories.
  3. PIT-align each 4.0s chunk's 3 output channels against clean 16 kHz `sources_16k` (maximizing chunk SI-SNR).
  4. Downsample aligned 16 kHz separated waveforms back to `8 kHz` (`resample_poly(..., 1, 2)`).
  5. Compute full-story `SI-SNRi` (`[A100 CUDA]`) and 62.5 Hz power-law (`|X|^0.6`, odd bins 5..127)
     envelopes matching `sep_core.c` `sep_extract_envelopes`.
"""

from __future__ import annotations

import argparse
from itertools import permutations
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import resample_poly
import torch


STORY_KEYS: Tuple[str, ...] = (
    "part1",
    "part2",
    "part3",
    "part4",
    "rep_part1",
    "rep_part2",
    "rep_part3",
    "rep_part4",
)


def si_snr_np(est: np.ndarray, ref: np.ndarray) -> float:
    e = np.asarray(est, dtype=np.float64) - float(np.mean(est))
    r = np.asarray(ref, dtype=np.float64) - float(np.mean(ref))
    r_dot = float(np.dot(r, r))
    if r_dot < 1e-12:
        return 0.0
    proj = (float(np.dot(e, r)) / r_dot) * r
    noise = e - proj
    return float(10.0 * np.log10((float(np.dot(proj, proj)) + 1e-12) / (float(np.dot(noise, noise)) + 1e-12)))


def compute_global_sisnri(est: np.ndarray, refs: np.ndarray, mix: np.ndarray) -> Tuple[float, List[float], Tuple[int, int, int]]:
    n = min(est.shape[-1], refs.shape[-1], mix.shape[-1])
    est_n = est[:, :n]
    refs_n = refs[:, :n]
    mix_n = mix[:n]
    base = [si_snr_np(mix_n, refs_n[i]) for i in range(3)]
    best_avg = -1e18
    best_vals = [0.0, 0.0, 0.0]
    best_perm = (0, 1, 2)
    for perm in permutations(range(3)):
        vals = [si_snr_np(est_n[perm[i]], refs_n[i]) - base[i] for i in range(3)]
        avg = float(np.mean(vals))
        if avg > best_avg:
            best_avg = avg
            best_vals = vals
            best_perm = perm
    return best_avg, best_vals, best_perm


def extract_envelopes_from_wav(wav_3ch: np.ndarray) -> np.ndarray:
    """Compute 62.5 Hz envelopes matching `FrontendConfig(8000, 256, 128, 128, 16, 16)` & `sep_core.c`."""
    x = torch.from_numpy(np.asarray(wav_3ch, dtype=np.float32))
    hop = 128
    n_fft = 256
    n_samples = int(x.shape[-1])
    pad_tail = (-n_samples) % hop + hop
    padded = torch.nn.functional.pad(x, (hop, pad_tail))
    frames = padded.unfold(-1, n_fft, hop)
    win = torch.hann_window(n_fft, dtype=torch.float32)
    spec = torch.fft.rfft(frames * win, dim=-1).transpose(-1, -2)  # [3, 129, T]
    odd_mag = spec[:, 5:128:2, :].abs().clamp_min(0.0)
    envs = odd_mag.pow(0.6).sum(dim=1)  # [3, T]
    return envs.numpy().astype(np.float32)


def load_spmamba_teacher(
    ckpt_path: str,
    config_yml: Optional[str] = None,
    repo_root: Optional[str] = None,
    device: str = "cuda",
) -> torch.nn.Module:
    """Load SPMamba 16 kHz teacher from checkpoint + optional config.yml."""
    if repo_root:
        sys.path.insert(0, repo_root)
    else:
        for cand in (
            "/home/user05/my_project",
            "/home/user05/my_project/spmamba",
            str(Path(__file__).resolve().parents[2] / "spmamba"),
            str(Path(__file__).resolve().parents[1]),
        ):
            if os.path.isdir(cand) and cand not in sys.path:
                sys.path.insert(0, cand)

    import look2hear.models

    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location="cpu")

    cfg = ckpt.get("training_config") or ckpt.get("hyper_parameters")
    if cfg and not isinstance(cfg.get("audionet"), dict):
        reconstructed: Dict = {}
        for k, v in cfg.items():
            if isinstance(v, torch.Tensor):
                v = v.tolist()
            if k == "audionet_audionet_name":
                reconstructed.setdefault("audionet", {})["audionet_name"] = v
            elif k.startswith("audionet_audionet_config_"):
                sub_key = k[len("audionet_audionet_config_") :]
                reconstructed.setdefault("audionet", {}).setdefault("audionet_config", {})[sub_key] = v
            elif k.startswith("datamodule_data_config_"):
                sub_key = k[len("datamodule_data_config_") :]
                reconstructed.setdefault("datamodule", {}).setdefault("data_config", {})[sub_key] = v
        cfg = reconstructed

    if (not cfg or "audionet" not in cfg) and config_yml and os.path.isfile(config_yml):
        import yaml

        with open(config_yml, encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}

    if cfg and "audionet" in cfg:
        audionet_name = cfg["audionet"].get("audionet_name", "SPMamba")
        audionet_cfg = dict(cfg["audionet"].get("audionet_config", {}))
        sample_rate = int(cfg.get("datamodule", {}).get("data_config", {}).get("sample_rate", 16000))
    else:
        audionet_name = "SPMamba"
        sample_rate = 16000
        audionet_cfg = {
            "input_dim": 257,
            "n_srcs": 3,
            "n_fft": 512,
            "stride": 128,
            "window": "hann",
            "n_imics": 1,
            "n_layers": 6,
            "lstm_hidden_units": 128,
            "attn_n_head": 4,
            "attn_approx_qk_dim": 512,
            "emb_dim": 16,
            "emb_ks": 4,
            "emb_hs": 1,
            "activation": "prelu",
            "eps": 1.0e-5,
            "use_builtin_complex": True,
        }

    model_cls = getattr(look2hear.models, audionet_name)
    model = model_cls(sample_rate=sample_rate, **audionet_cfg)
    sd = ckpt.get("state_dict", ckpt)
    clean_sd = {}
    for k, v in sd.items():
        if k.startswith("audio_model."):
            clean_sd[k[len("audio_model.") :]] = v
        elif k.startswith("model."):
            clean_sd[k[len("model.") :]] = v
        else:
            clean_sd[k] = v
    missing, _ = model.load_state_dict(clean_sd, strict=False)
    if missing:
        raise RuntimeError(f"Missing SPMamba parameters: {missing[:5]}")
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def separate_story_spmamba(
    model: torch.nn.Module,
    mix_8k: np.ndarray,
    sources_8k: np.ndarray,
    device: str = "cuda",
    chunk_sec: float = 4.0,
) -> Dict:
    """Upsample 8k -> 16k, run chunked 4.0s PIT-aligned SPMamba, downsample 16k -> 8k."""
    t0 = time.perf_counter()
    n_8k = int(mix_8k.shape[-1])
    mix_16k = resample_poly(mix_8k.astype(np.float64), 2, 1).astype(np.float32)
    src_16k = resample_poly(sources_8k.astype(np.float64), 2, 1, axis=-1).astype(np.float32)
    n_16k = min(mix_16k.shape[-1], src_16k.shape[-1])
    mix_16k = mix_16k[:n_16k]
    src_16k = src_16k[:, :n_16k]

    chunk_samples = int(round(chunk_sec * 16000))
    est_chunks: List[np.ndarray] = []
    chunk_perms: List[List[int]] = []

    for start in range(0, n_16k, chunk_samples):
        end = min(n_16k, start + chunk_samples)
        seg = mix_16k[start:end]
        ref_seg = src_16k[:, start:end]
        orig_len = len(seg)
        # Pad tiny tail to >= 1024 samples so STFT n_fft=512 never fails
        min_len = 1024
        seg_in = np.pad(seg, (0, max(0, min_len - orig_len))) if orig_len < min_len else seg

        inp = torch.from_numpy(seg_in).unsqueeze(0).to(device)
        out = model(inp)[0, :, :orig_len].detach().cpu().numpy().astype(np.float32)

        # Per-4.0s-chunk PIT alignment to clean 16 kHz sources
        best_score = -1e18
        best_p = (0, 1, 2)
        for p in permutations(range(3)):
            score = sum(si_snr_np(out[p[i]], ref_seg[i]) for i in range(3)) / 3.0
            if score > best_score:
                best_score = score
                best_p = p
        chunk_perms.append(list(best_p))
        est_chunks.append(out[list(best_p)])

    est_16k = np.concatenate(est_chunks, axis=-1)[:, :n_16k]
    est_8k = resample_poly(est_16k.astype(np.float64), 1, 2, axis=-1).astype(np.float32)
    if est_8k.shape[-1] < n_8k:
        est_8k = np.pad(est_8k, ((0, 0), (0, n_8k - est_8k.shape[-1])))
    else:
        est_8k = est_8k[:, :n_8k]

    sisnri_db, ch_sisnri_db, global_perm = compute_global_sisnri(est_8k, sources_8k, mix_8k)
    envs = extract_envelopes_from_wav(est_8k)
    elapsed_sec = time.perf_counter() - t0
    return {
        "est_8k": est_8k,
        "envs": envs,
        "sisnri_db": float(sisnri_db),
        "ch_sisnri_db": [float(x) for x in ch_sisnri_db],
        "global_perm": list(global_perm),
        "chunk_perms": chunk_perms,
        "n_chunks": len(chunk_perms),
        "elapsed_sec": float(elapsed_sec),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Teacher SPMamba (16 kHz) on cached 8 kHz KUL stories")
    ap.add_argument("--stories_dir", required=True, help="Directory with <story_key>.npz (mix, sources, sr=8000)")
    ap.add_argument("--out_dir", required=True, help="Output directory for spmamba_teacher/<story_key>.npz & summary.json")
    ap.add_argument("--ckpt", default="/home/user05/my_project/output/epoch=91-best.ckpt")
    ap.add_argument("--config_yml", default="/home/user05/my_project/output/config.yml")
    ap.add_argument("--repo_root", default="/home/user05/my_project")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunk_sec", type=float, default=4.0)
    ap.add_argument("--stories", nargs="*", default=list(STORY_KEYS))
    args = ap.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for SPMamba teacher, but torch.cuda.is_available() is False")

    stories_dir = Path(args.stories_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = load_spmamba_teacher(
        ckpt_path=args.ckpt,
        config_yml=args.config_yml,
        repo_root=args.repo_root,
        device=args.device,
    )

    summary: Dict[str, Dict] = {}
    for key in args.stories:
        npz_path = stories_dir / f"{key}.npz"
        if not npz_path.is_file():
            raise FileNotFoundError(f"Missing story mixture cache: {npz_path}")
        d = np.load(npz_path)
        sr = int(d["sr"])
        if sr != 8000:
            raise ValueError(f"{npz_path}: expected sr=8000, got {sr}")
        mix_8k = np.asarray(d["mix"], dtype=np.float32)
        sources_8k = np.asarray(d["sources"], dtype=np.float32)

        res = separate_story_spmamba(
            model=model,
            mix_8k=mix_8k,
            sources_8k=sources_8k,
            device=args.device,
            chunk_sec=args.chunk_sec,
        )
        out_npz = out_dir / f"{key}.npz"
        np.savez_compressed(
            out_npz,
            envs=res["envs"],
            sisnri_db=np.float32(res["sisnri_db"]),
            ch_sisnri_db=np.asarray(res["ch_sisnri_db"], dtype=np.float32),
            global_perm=np.asarray(res["global_perm"], dtype=np.int32),
            chunk_perms=np.asarray(res["chunk_perms"], dtype=np.int32),
            est_8k=res["est_8k"],
        )
        summary[key] = {
            "source_tag": "[A100 CUDA]" if args.device == "cuda" else "[PyTorch CPU]",
            "sisnri_db": res["sisnri_db"],
            "ch_sisnri_db": res["ch_sisnri_db"],
            "global_perm": res["global_perm"],
            "n_chunks": res["n_chunks"],
            "n_frames_env": int(res["envs"].shape[-1]),
            "elapsed_sec": res["elapsed_sec"],
            "npz_path": str(out_npz),
        }
        print(
            f"[SPMamba] {key}: SI-SNRi={res['sisnri_db']:+.2f} dB "
            f"(chunks={res['n_chunks']}, env_frames={res['envs'].shape[-1]}, {res['elapsed_sec']:.2f}s)",
            flush=True,
        )

    mean_sisnri = float(np.mean([v["sisnri_db"] for v in summary.values()])) if summary else 0.0
    report = {
        "model": "Teacher SPMamba (16 kHz, 6,045,348 params)",
        "ckpt": args.ckpt,
        "device": args.device,
        "chunk_sec": args.chunk_sec,
        "mean_sisnri_db": mean_sisnri,
        "stories": summary,
    }
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[SPMamba DONE] Mean SI-SNRi = {mean_sisnri:+.2f} dB -> {out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
