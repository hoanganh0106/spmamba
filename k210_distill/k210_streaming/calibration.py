"""Calibration uses real PCM and exactly the deployed feature windows."""
import json
from pathlib import Path

import numpy as np
import torch

from .frontend import analyze
from .pipeline import FeedbackState, mask_windows


def export_sequence_calibration(model, waveforms, folder, count):
    if count < 1:
        raise ValueError('Calibration count must be positive')
    root = Path(folder)
    raw, npy = root / 'bin', root / 'npy'
    raw.mkdir(parents=True, exist_ok=True)
    npy.mkdir(parents=True, exist_ok=True)
    if any(raw.glob('*.bin')) or any(npy.glob('*.npy')):
        raise ValueError('Calibration directory must be empty; do not mix contracts')
    ar_rgb = bool(getattr(model, 'autoregressive_rgb', False))
    in_ch = int(getattr(model, 'in_channels', 3 if ar_rgb else 1))
    stateless_rgb = (not ar_rgb and in_ch == 3)
    profile_feedback = bool(getattr(model, 'profile_feedback', False))
    hist = int(model.frontend.history_frames)
    step = int(model.frontend.new_frames)
    from look2hear.models.k210_option_a import (
        K210CSSWideNet,
        K210HybridAttnStreamNet,
        K210RSANStreamNet,
        RSANState,
        normalize_mix_01,
    )
    import torch.nn.functional as F

    if isinstance(model, K210RSANStreamNet):
        minimum, maximum, saved = float('inf'), -float('inf'), 0
        with torch.no_grad():
            for wav in waveforms:
                spec = analyze(wav.float(), model.frontend)
                feat = normalize_mix_01(spec, model.frontend, model.mix_clip_max)
                cnt = feat.shape[-1]
                padded = F.pad(feat, (hist, (-cnt) % step), value=0.0)
                state = RSANState(feat.shape[0], model.frontend, feat, profile_feedback=model.profile_feedback)
                for start in range(0, cnt, step):
                    mix_win = padded[..., start : start + 32]
                    residual = torch.ones_like(mix_win)
                    preds = []
                    for spk_idx in range(3):
                        inp = state.iter_input(mix_win, residual, spk_idx)
                        m_i = model.forward_mask_core(inp)
                        preds.append(m_i)
                        if spk_idx < 2:
                            residual = (residual - m_i).clamp(0.0, 1.0)
                        for sample in inp:
                            arr = sample.cpu().numpy().astype(np.float32)
                            arr.tofile(raw / f'calib_{saved:04d}.bin')
                            np.save(npy / f'calib_{saved:04d}.npy', arr)
                            minimum, maximum = min(minimum, float(arr.min())), max(maximum, float(arr.max()))
                            saved += 1
                            if saved >= count:
                                break
                        if saved >= count:
                            break
                    if saved >= count:
                        break
                    out_32 = torch.cat(preds, dim=1)
                    state.update(mix_win, out_32[..., hist : hist + step])
                if saved >= count:
                    break
        if not saved:
            raise ValueError('Real PCM required; synthetic feature fallback is disabled')
        (root / 'k210_quant_meta.json').write_text(json.dumps({
            'schema': 'k210-optA1-rsan',
            'in_channels': 3,
            'out_channels': 1,
            'frontend': model.frontend.to_dict(),
            'n_samples': saved,
            'time_frames': 32,
            'freq_bins': 128,
            'observed_feature_min': minimum,
            'observed_feature_max': maximum,
            'ncc_input_q_min': min(0.0, minimum),
            'ncc_input_q_max': max(0.0, maximum),
        }, indent=2), encoding='utf-8')
        return saved, str(raw), min(0.0, minimum), max(0.0, maximum)

    if isinstance(model, K210HybridAttnStreamNet):
        dec_raw, dec_npy = root / 'bin_decoder', root / 'npy_decoder'
        dec_raw.mkdir(parents=True, exist_ok=True)
        dec_npy.mkdir(parents=True, exist_ok=True)
        enc_min, enc_max = float('inf'), -float('inf')
        dec_min, dec_max = float('inf'), -float('inf')
        saved = 0
        with torch.no_grad():
            for wav in waveforms:
                spec = analyze(wav.float(), model.frontend)
                feat = normalize_mix_01(spec, model.frontend, model.mix_clip_max)
                cnt = feat.shape[-1]
                padded = F.pad(feat, (hist, (-cnt) % step), value=0.0)
                h_state = None
                for start in range(0, cnt, step):
                    mix_win = padded[..., start : start + 32]
                    z_enc = model.encoder(mix_win)
                    guidance, h_state = model.seq_bottleneck(z_enc, h_state=h_state, save_step_idx=1)
                    dec_in = model.pack_decoder_input(mix_win, guidance)
                    for s_enc, s_dec in zip(mix_win, dec_in, strict=True):
                        arr_e = s_enc.cpu().numpy().astype(np.float32)
                        arr_d = s_dec.cpu().numpy().astype(np.float32)
                        arr_e.tofile(raw / f'calib_{saved:04d}.bin')
                        np.save(npy / f'calib_{saved:04d}.npy', arr_e)
                        arr_d.tofile(dec_raw / f'calib_{saved:04d}.bin')
                        np.save(dec_npy / f'calib_{saved:04d}.npy', arr_d)
                        enc_min = min(enc_min, float(arr_e.min()))
                        enc_max = max(enc_max, float(arr_e.max()))
                        dec_min = min(dec_min, float(arr_d.min()))
                        dec_max = max(dec_max, float(arr_d.max()))
                        saved += 1
                        if saved >= count:
                            break
                    if saved >= count:
                        break
                if saved >= count:
                    break
        if not saved:
            raise ValueError('Real PCM required; synthetic feature fallback is disabled')
        minimum = min(enc_min, dec_min)
        maximum = max(enc_max, dec_max)
        (root / 'k210_quant_meta.json').write_text(json.dumps({
            'schema': 'k210-optA2-hybrid-gru',
            'enc_in_channels': 1,
            'dec_in_channels': int(getattr(model, 'dec_in_channels', 4)),
            'frontend': model.frontend.to_dict(),
            'n_samples': saved,
            'time_frames': 32,
            'freq_bins': 128,
            'observed_enc_min': enc_min,
            'observed_enc_max': enc_max,
            'observed_dec_min': dec_min,
            'observed_dec_max': dec_max,
            'enc_ncc_q_min': min(0.0, enc_min),
            'enc_ncc_q_max': max(0.0, enc_max),
            'dec_ncc_q_min': min(0.0, dec_min),
            'dec_ncc_q_max': max(0.0, dec_max),
        }, indent=2), encoding='utf-8')
        return saved, str(raw), min(0.0, enc_min), max(0.0, enc_max)

    if isinstance(model, K210CSSWideNet):
        win_t = model.window_frames
        minimum, maximum, saved = float('inf'), -float('inf'), 0
        with torch.no_grad():
            for wav in waveforms:
                spec = analyze(wav.float(), model.frontend)
                feat1 = normalize_mix_01(spec, model.frontend, model.mix_clip_max)
                cnt = feat1.shape[-1]
                padded = F.pad(feat1, (hist, (-cnt) % step), value=0.0)
                for start in range(0, cnt, step):
                    inp_3ch = model._pack_multiscale_mix(padded[..., start : start + win_t])
                    for sample in inp_3ch:
                        arr = sample.cpu().numpy().astype(np.float32)
                        arr.tofile(raw / f'calib_{saved:04d}.bin')
                        np.save(npy / f'calib_{saved:04d}.npy', arr)
                        minimum, maximum = min(minimum, float(arr.min())), max(maximum, float(arr.max()))
                        saved += 1
                        if saved >= count:
                            break
                    if saved >= count:
                        break
                if saved >= count:
                    break
        if not saved:
            raise ValueError('Real PCM required; synthetic feature fallback is disabled')
        (root / 'k210_quant_meta.json').write_text(json.dumps({
            'schema': 'k210-optA3-css-wide',
            'in_channels': 3,
            'frontend': model.frontend.to_dict(),
            'n_samples': saved,
            'time_frames': win_t,
            'freq_bins': 128,
            'observed_feature_min': minimum,
            'observed_feature_max': maximum,
            'ncc_input_q_min': min(0.0, minimum),
            'ncc_input_q_max': max(0.0, maximum),
        }, indent=2), encoding='utf-8')
        return saved, str(raw), min(0.0, minimum), max(0.0, maximum)

    minimum, maximum, saved = float('inf'), -float('inf'), 0
    with torch.no_grad():
        for wav in waveforms:
            spec = analyze(wav.float(), model.frontend)
            feedback = None
            for window, _ in mask_windows(spec, model.frontend):
                if ar_rgb:
                    if feedback is None:
                        feedback = FeedbackState(window.shape[0], model.frontend, window, profile_feedback)
                    rgb_win = feedback.core_input(window)
                    out_32 = model.forward_mask_core(rgb_win)
                    feedback.update(window, out_32[..., hist : hist + step].clamp(0.0, 1.0))
                    sample_batch = rgb_win
                elif stateless_rgb:
                    sample_batch = window.expand(-1, 3, -1, -1)
                else:
                    sample_batch = window
                for sample in sample_batch:
                    arr = sample.cpu().numpy().astype(np.float32)
                    arr.tofile(raw / f'calib_{saved:04d}.bin')
                    np.save(npy / f'calib_{saved:04d}.npy', arr)
                    minimum, maximum = min(minimum, float(arr.min())), max(maximum, float(arr.max()))
                    saved += 1
                    if saved >= count:
                        break
                if saved >= count:
                    break
            if saved >= count:
                break
    if not saved:
        raise ValueError('Real PCM required; synthetic feature fallback is disabled')
    (root / 'k210_quant_meta.json').write_text(json.dumps({
        'schema': 'k210-block-v2-ar-rgb' if ar_rgb else ('k210-block-v1-rgb' if stateless_rgb else 'k210-block-v1'),
        'autoregressive_rgb': ar_rgb,
        'stateless_rgb': stateless_rgb,
        'profile_feedback': profile_feedback,
        'in_channels': in_ch,
        'frontend': model.frontend.to_dict(), 'n_samples': saved,
        'time_frames': 32, 'freq_bins': 128, 'observed_feature_min': minimum,
        'observed_feature_max': maximum,
        'warning': 'Observed range is NOT the compiler input quantizer. Read compiler metadata.'
    }, indent=2), encoding='utf-8')
    return saved, str(raw), minimum, maximum


def h5_waveforms(path, source_rate, seed=42, val_ratio=0.1, test_ratio=0.05):
    """Chỉ trả về hỗn hợp thuộc tập train; calibration không được chạm vào val/test.

    Nếu file không có `/split`, tái tạo đúng phép chia ngẫu nhiên của H5DataModule.setup
    (seed, val_ratio, test_ratio phải trùng với config dùng khi train).
    """
    import h5py
    from look2hear.models.k210_unet import Resampler16kTo8k
    resample = Resampler16kTo8k() if source_rate == 16000 else None
    if source_rate not in (8000, 16000):
        raise ValueError('Expected 8 or 16 kHz H5 audio')
    with h5py.File(path, 'r') as f:
        if int(f.attrs['sample_rate']) != source_rate:
            raise ValueError('H5 sample rate mismatch')
        ids = list(f['mixture_ids'][:]) if 'mixture_ids' in f else list(f['mixtures'].keys())
        if 'split' in f:
            labels = [s.decode() if isinstance(s, bytes) else s for s in f['split'][:]]
            train_idx = [i for i, s in enumerate(labels) if s == 'train']
        else:
            total = int(f.attrs['n_samples'])
            indices = np.random.RandomState(seed).permutation(total)
            n_train = total - int(total * val_ratio) - int(total * test_ratio)
            train_idx = sorted(indices[:n_train].tolist())
        for i in train_idx:
            mid = ids[i]
            mid = mid.decode() if isinstance(mid, bytes) else mid
            wav = torch.from_numpy(f[f'mixtures/{mid}/mix'][:].astype(np.float32)).unsqueeze(0)
            yield resample(wav) if resample is not None else wav
