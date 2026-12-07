#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PyTorch separation runners for Tier 2b (K210 Oracle-256ms) and Tier 3 (Blind K210 models) on KUL 8kHz stories.

Implements:
  - Tier 2b (`K210 Oracle-256ms`) for BOTH `AR-RGB ep41` and `A2-FT12s ep59`:
      Per-block (16 STFT frames = 256 ms) mask permutation alignment against clean references
      BEFORE continuous WOLA `synthesize()` (zero 3.9 Hz boundary-click artifact).
  - Tier 3 (`AR-RGB ep41` PyTorch FP32, `A2-FT12s ep59` PyTorch FP32 & QAT):
      Blind streaming inference on all 8 KUL stories (`data_kul.STORY_KEYS`), computing one fixed
      `global_perm` per story maximizing full-story `SI-SNRi`, block-oracle `SI-SNRi`,
      `channel_switch_rate`, and caching 62.5 Hz power-law envelopes (`|X|^0.6`, odd bins 5..127)
      matching `sep_core.c` `sep_extract_envelopes`.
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
import torch
import torch.nn.functional as F

K210_ROOT = Path(__file__).resolve().parents[1]
if str(K210_ROOT) not in sys.path:
    sys.path.insert(0, str(K210_ROOT))

from export_k210 import load_student_checkpoint  # noqa: E402
from k210_streaming.frontend import FrontendConfig, analyze, features, synthesize  # noqa: E402
from k210_streaming.pipeline import FeedbackState  # noqa: E402
from look2hear.models.k210_option_a import K210HybridAttnStreamNet, normalize_mix_01  # noqa: E402
from look2hear.models.k210_u2net_stream import K210U2StreamNet  # noqa: E402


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
PERMS_S3: Tuple[Tuple[int, int, int], ...] = tuple(permutations(range(3)))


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
    """Find ONE fixed permutation `perm` (`est[perm[spk]]` matches `refs[spk]`) maximizing SI-SNRi."""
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


def invert_perm(perm: Tuple[int, int, int] | List[int]) -> List[int]:
    inv = [0, 0, 0]
    for spk_idx, est_ch in enumerate(perm):
        inv[int(est_ch)] = int(spk_idx)
    return inv


def extract_envelopes_from_wav(wav_3ch: np.ndarray, cfg: Optional[FrontendConfig] = None) -> np.ndarray:
    """Compute 62.5 Hz power-law (`|X|^0.6`) envelopes across odd bins `5..127` matching `sep_core.c`."""
    if cfg is None:
        cfg = FrontendConfig()
    with torch.no_grad():
        spec = analyze(torch.from_numpy(np.asarray(wav_3ch, dtype=np.float32)), cfg)  # [3, 129, T]
        odd_mag = spec[:, 5:128:2, :].abs().clamp_min(0.0)
        envs = odd_mag.pow(0.6).sum(dim=1)  # [3, T]
    return envs.cpu().numpy().astype(np.float32)


def extract_envelopes_from_masks(
    spec_mix: torch.Tensor,
    masks_3ch: torch.Tensor,
) -> np.ndarray:
    """Compute 62.5 Hz envelopes directly from `[3, 128, T]` masks and `[129, T]` mixture STFT."""
    mag_odd = spec_mix[5:128:2, :].abs().clamp_min(0.0).pow(0.6).unsqueeze(0)  # [1, 62, T]
    m_odd = masks_3ch[:, 5:128:2, :].clamp_min(0.0).pow(0.6)  # [3, 62, T]
    return (m_odd * mag_odd).sum(dim=1).cpu().numpy().astype(np.float32)


@torch.no_grad()
def run_blind_masks_pytorch(
    model: torch.nn.Module,
    mix_8k: np.ndarray,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run causal block-by-block streaming inference returning `(spec_mix [1, 129, T], masks_3ch [3, 128, T])`."""
    cfg = model.frontend
    wav_t = torch.from_numpy(np.asarray(mix_8k, dtype=np.float32)).unsqueeze(0)
    spec = analyze(wav_t, cfg)  # [1, 129, T]
    hist = int(cfg.history_frames)
    step = int(cfg.new_frames)

    if isinstance(model, K210U2StreamNet):
        feat = features(spec, cfg)
        count = int(feat.shape[-1])
        silence = -cfg.feature_mean / cfg.feature_std
        padded = F.pad(feat, (hist, (-count) % step), value=silence)
        state = FeedbackState(1, cfg, feat, model.profile_feedback)
        chunks: List[torch.Tensor] = []
        for start in range(0, count, step):
            valid = min(step, count - start)
            mix_win = padded[..., start : start + 32]
            out_32 = model.forward_mask_core(state.core_input(mix_win))
            new_16 = out_32[..., hist : hist + step]
            state.update(mix_win, new_16.detach().clamp(0.0, 1.0))
            chunks.append(new_16[0, :, :, :valid])
        masks = torch.cat(chunks, dim=-1)  # [3, 128, T]
        return spec, masks

    if isinstance(model, K210HybridAttnStreamNet):
        feat = normalize_mix_01(spec, cfg, model.mix_clip_max)
        count = int(feat.shape[-1])
        padded = F.pad(feat, (hist, (-count) % step), value=0.0)
        h_state = None
        chunks = []
        for start in range(0, count, step):
            valid = min(step, count - start)
            mix_win = padded[..., start : start + 32]
            out_32, h_state = model.run_hybrid_block(mix_win, h_state=h_state)
            chunks.append(out_32[0, :, :, hist : hist + valid])
        masks = torch.cat(chunks, dim=-1)  # [3, 128, T]
        return spec, masks

    raise TypeError(f"Unsupported model class for streaming runner: {type(model).__name__}")


@torch.no_grad()
def align_masks_oracle_256ms(
    masks_blind: torch.Tensor,
    spec_mix: torch.Tensor,
    sources_8k: np.ndarray,
    cfg: FrontendConfig,
) -> Tuple[torch.Tensor, List[Tuple[int, int, int]], float]:
    """Align each 16-frame STFT mask block `[3, 128, 16]` to clean refs BEFORE WOLA `synthesize()`.

    Returns:
        masks_oracle: `[3, 128, T]` aligned to `[Spk1, Spk2, Spk3]`
        block_perms: list of `perm` tuples per 16-frame block (`masks_blk[perm[spk]] -> ref[spk]`)
        channel_switch_rate: fraction of consecutive blocks where `block_perms[k] != block_perms[k-1]`
    """
    spec_src = analyze(torch.from_numpy(np.asarray(sources_8k, dtype=np.float32)), cfg)[:, :128, :]  # [3, 128, T]
    mix_complex = spec_mix[0, :128, :]  # [128, T]
    n_frames = int(masks_blind.shape[-1])
    step = int(cfg.new_frames)

    aligned_chunks: List[torch.Tensor] = []
    block_perms: List[Tuple[int, int, int]] = []
    for start in range(0, n_frames, step):
        end = min(n_frames, start + step)
        m_blk = masks_blind[:, :, start:end]  # [3, 128, L]
        est_spec_blk = m_blk * mix_complex[:, start:end].unsqueeze(0)  # [3, 128, L] complex
        ref_spec_blk = spec_src[:, :, start:end]  # [3, 128, L] complex

        # Pairwise complex STFT L2 error [est_c, ref_s] -> minimizes block waveform MSE cleanly
        pw_err = torch.zeros((3, 3), dtype=torch.float64)
        for c in range(3):
            for s in range(3):
                diff = est_spec_blk[c] - ref_spec_blk[s]
                pw_err[c, s] = float((diff.real.square() + diff.imag.square()).sum().item())

        best_p = min(PERMS_S3, key=lambda p: pw_err[p[0], 0] + pw_err[p[1], 1] + pw_err[p[2], 2])
        block_perms.append(best_p)
        aligned_chunks.append(m_blk[list(best_p)])

    masks_oracle = torch.cat(aligned_chunks, dim=-1)
    n_switches = sum(1 for k in range(1, len(block_perms)) if block_perms[k] != block_perms[k - 1])
    switch_rate = float(n_switches / max(1, len(block_perms) - 1))
    return masks_oracle, block_perms, switch_rate


def evaluate_story_with_model(
    model: torch.nn.Module,
    mix_8k: np.ndarray,
    sources_8k: np.ndarray,
    source_tag: str,
) -> Dict:
    """Run blind Tier-3 streaming AND Tier-2b Oracle-256ms on one 8 kHz KUL story."""
    t0 = time.perf_counter()
    cfg = model.frontend
    spec_mix, masks_blind = run_blind_masks_pytorch(model, mix_8k)

    # Tier 3: Blind streaming synthesis (single WOLA)
    full_blind = F.pad(masks_blind, (0, 0, 0, 1)).unsqueeze(0)
    est_blind = synthesize(spec_mix.unsqueeze(1) * full_blind, len(mix_8k), cfg)[0].cpu().numpy().astype(np.float32)
    blind_sisnri, blind_ch_sisnri, global_perm = compute_global_sisnri(est_blind, sources_8k, mix_8k)
    envs_blind_wav = extract_envelopes_from_wav(est_blind, cfg)
    envs_blind_mask = extract_envelopes_from_masks(spec_mix[0], masks_blind)

    # Tier 2b: K210 Oracle-256ms (mask alignment per 16 frames BEFORE WOLA synthesize)
    masks_ora, block_perms, switch_rate = align_masks_oracle_256ms(masks_blind, spec_mix, sources_8k, cfg)
    full_ora = F.pad(masks_ora, (0, 0, 0, 1)).unsqueeze(0)
    est_ora = synthesize(spec_mix.unsqueeze(1) * full_ora, len(mix_8k), cfg)[0].cpu().numpy().astype(np.float32)
    base_sisnr = [si_snr_np(mix_8k, sources_8k[i]) for i in range(3)]
    ora_ch_sisnri = [si_snr_np(est_ora[i], sources_8k[i]) - base_sisnr[i] for i in range(3)]
    ora_sisnri = float(np.mean(ora_ch_sisnri))
    envs_ora_wav = extract_envelopes_from_wav(est_ora, cfg)
    envs_ora_mask = extract_envelopes_from_masks(spec_mix[0], masks_ora)

    elapsed = time.perf_counter() - t0
    return {
        "source_tag": source_tag,
        "blind": {
            "est_8k": est_blind,
            "envs": envs_blind_wav,
            "envs_mask": envs_blind_mask,
            "sisnri_db": float(blind_sisnri),
            "ch_sisnri_db": [float(x) for x in blind_ch_sisnri],
            # global_perm[spk_idx] = est_ch_idx (est_blind[global_perm[spk]] matches sources_8k[spk])
            "global_perm": list(global_perm),
            "global_perm_est_to_ref": invert_perm(global_perm),
            "channel_switch_rate": float(switch_rate),
            "n_blocks": len(block_perms),
        },
        "oracle_256ms": {
            "est_8k": est_ora,
            "envs": envs_ora_wav,
            "envs_mask": envs_ora_mask,
            "sisnri_db": float(ora_sisnri),
            "ch_sisnri_db": [float(x) for x in ora_ch_sisnri],
            "block_perms": block_perms,
            "channel_switch_rate": float(switch_rate),
            "n_blocks": len(block_perms),
        },
        "elapsed_sec": float(elapsed),
    }


def load_story_npz(stories_dir: Path, story_key: str) -> Tuple[np.ndarray, np.ndarray]:
    npz_p = stories_dir / f"{story_key}.npz"
    if not npz_p.is_file():
        raise FileNotFoundError(f"Missing story mixture cache: {npz_p}")
    d = np.load(npz_p)
    sr = int(d["sr"])
    if sr != 8000:
        raise ValueError(f"{npz_p}: expected sr=8000, got {sr}")
    return np.asarray(d["mix"], dtype=np.float32), np.asarray(d["sources"], dtype=np.float32)


def run_model_suite(
    model_id: str,
    ckpt_path: str,
    conf_dir: Optional[str],
    qat_eval: bool,
    stories_dir: Path,
    sep_cache_dir: Path,
    stories: Tuple[str, ...] = STORY_KEYS,
    save_wavs: bool = False,
) -> Dict:
    model = load_student_checkpoint(ckpt_path, conf_dir=conf_dir).cpu().eval()
    if hasattr(model, "set_export_k210"):
        model.set_export_k210(False)
    else:
        model.export_k210 = False
    if hasattr(model, "set_qat"):
        model.set_qat(bool(qat_eval))

    source_tag = "[PyTorch QAT INT8]" if qat_eval else "[PyTorch FP32]"
    blind_dir = sep_cache_dir / model_id
    ora_dir = sep_cache_dir / f"{model_id}_oracle256ms"
    blind_dir.mkdir(parents=True, exist_ok=True)
    ora_dir.mkdir(parents=True, exist_ok=True)

    summary_stories: Dict[str, Dict] = {}
    for key in stories:
        mix_8k, sources_8k = load_story_npz(stories_dir, key)
        res = evaluate_story_with_model(model, mix_8k, sources_8k, source_tag=source_tag)

        b = res["blind"]
        o = res["oracle_256ms"]

        b_npz = blind_dir / f"{key}.npz"
        b_save = {
            "envs": b["envs"],
            "envs_mask": b["envs_mask"],
            "sisnri_db": np.float32(b["sisnri_db"]),
            "ch_sisnri_db": np.asarray(b["ch_sisnri_db"], dtype=np.float32),
            "global_perm": np.asarray(b["global_perm"], dtype=np.int32),
            "global_perm_est_to_ref": np.asarray(b["global_perm_est_to_ref"], dtype=np.int32),
            "channel_switch_rate": np.float32(b["channel_switch_rate"]),
        }
        if save_wavs:
            b_save["est_8k"] = b["est_8k"]
        np.savez_compressed(b_npz, **b_save)

        o_npz = ora_dir / f"{key}.npz"
        o_save = {
            "envs": o["envs"],
            "envs_mask": o["envs_mask"],
            "sisnri_db": np.float32(o["sisnri_db"]),
            "ch_sisnri_db": np.asarray(o["ch_sisnri_db"], dtype=np.float32),
            "global_perm": np.asarray([0, 1, 2], dtype=np.int32),
            "global_perm_est_to_ref": np.asarray([0, 1, 2], dtype=np.int32),
            "channel_switch_rate": np.float32(o["channel_switch_rate"]),
            "block_perms": np.asarray(o["block_perms"], dtype=np.int32),
        }
        if save_wavs:
            o_save["est_8k"] = o["est_8k"]
        np.savez_compressed(o_npz, **o_save)

        summary_stories[key] = {
            "n_samples_8k": int(len(mix_8k)),
            "duration_sec": round(len(mix_8k) / 8000.0, 3),
            "n_env_frames": int(b["envs"].shape[-1]),
            "n_blocks_256ms": int(b["n_blocks"]),
            "blind_sisnri_db": b["sisnri_db"],
            "blind_ch_sisnri_db": b["ch_sisnri_db"],
            "global_perm": b["global_perm"],
            "global_perm_est_to_ref": b["global_perm_est_to_ref"],
            "oracle_256ms_sisnri_db": o["sisnri_db"],
            "oracle_256ms_ch_sisnri_db": o["ch_sisnri_db"],
            "channel_switch_rate": b["channel_switch_rate"],
            "perm_loss_gap_db": float(o["sisnri_db"] - b["sisnri_db"]),
            "elapsed_sec": res["elapsed_sec"],
            "blind_npz": str(b_npz),
            "oracle_npz": str(o_npz),
        }
        print(
            f"[{model_id}] {key:<10s} | blind SI-SNRi={b['sisnri_db']:+6.2f} dB | "
            f"oracle256={o['sisnri_db']:+6.2f} dB | switch_rate={b['channel_switch_rate']*100:5.1f}% | "
            f"perm={b['global_perm']} ({res['elapsed_sec']:.1f}s)",
            flush=True,
        )

    summary = {
        "model_id": model_id,
        "ckpt_path": str(ckpt_path),
        "conf_dir": str(conf_dir) if conf_dir else None,
        "qat_eval": bool(qat_eval),
        "source_tag": source_tag,
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "mean_blind_sisnri_db": float(np.mean([v["blind_sisnri_db"] for v in summary_stories.values()])),
        "mean_oracle_256ms_sisnri_db": float(np.mean([v["oracle_256ms_sisnri_db"] for v in summary_stories.values()])),
        "mean_channel_switch_rate": float(np.mean([v["channel_switch_rate"] for v in summary_stories.values()])),
        "stories": summary_stories,
    }
    (blind_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Tier 2b Oracle-256ms and Tier 3 PyTorch separation on 8 KUL stories")
    ap.add_argument(
        "--stories_dir",
        default=str(K210_ROOT / "output_k210" / "kul_aad_3tier_s1_s16" / "cache" / "stories_8k"),
    )
    ap.add_argument(
        "--sep_cache_dir",
        default=str(K210_ROOT / "output_k210" / "kul_aad_3tier_s1_s16" / "sep_cache"),
    )
    ap.add_argument(
        "--models",
        nargs="+",
        default=["ar_rgb_ep41", "opt_a2_ep59_fp32", "opt_a2_ep59_qat"],
        choices=["ar_rgb_ep41", "opt_a2_ep59_fp32", "opt_a2_ep59_qat"],
    )
    ap.add_argument("--stories", nargs="*", default=list(STORY_KEYS))
    ap.add_argument("--save_wavs", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(min(8, os.cpu_count() or 4))
    stories_dir = Path(args.stories_dir)
    sep_cache_dir = Path(args.sep_cache_dir)
    sep_cache_dir.mkdir(parents=True, exist_ok=True)

    specs = {
        "ar_rgb_ep41": (
            str(K210_ROOT / "output_k210" / "a100_ar_rgb_ep41" / "epoch=41-best.ckpt"),
            None,
            False,
        ),
        "opt_a2_ep59_fp32": (
            str(K210_ROOT / "output_k210" / "optA2_conv12s_ft_eval" / "epoch=59-best.ckpt"),
            str(K210_ROOT / "configs" / "distill-k210-optA2-conv12s-ft-a100.yml"),
            False,
        ),
        "opt_a2_ep59_qat": (
            str(K210_ROOT / "output_k210" / "optA2_conv12s_ft_eval" / "epoch=59-best.ckpt"),
            str(K210_ROOT / "configs" / "distill-k210-optA2-conv12s-ft-a100.yml"),
            True,
        ),
    }

    all_summaries: Dict[str, Dict] = {}
    for mid in args.models:
        ckpt, conf, qat = specs[mid]
        all_summaries[mid] = run_model_suite(
            model_id=mid,
            ckpt_path=ckpt,
            conf_dir=conf,
            qat_eval=qat,
            stories_dir=stories_dir,
            sep_cache_dir=sep_cache_dir,
            stories=tuple(args.stories),
            save_wavs=args.save_wavs,
        )

    master_path = sep_cache_dir / "pytorch_sep_summary.json"
    master_path.write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
    print(f"[DONE] Saved PyTorch separation summary -> {master_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
