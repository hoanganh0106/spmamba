"""Phép thử: mạng AR-RGB có thực sự dùng phản hồi ở kênh G/B không?

Với mỗi khối k >= 1 của lượt chạy bình thường, lấy đúng ảnh đầu vào đã dùng rồi:
  - hoán đổi G và B  -> nếu mạng dựa vào phản hồi, kênh đầu ra 0 và 1 phải đổi chỗ theo;
  - xóa G và B về 0  -> đo đầu ra thay đổi bao nhiêu.
Đây là phép thử một bước (không lan truyền qua các khối sau).

Đồng thời đo SI-SNRi (hoán vị tốt nhất cho cả đoạn) của lượt chạy bình thường.

Dùng: python gb_feedback_probe.py <ckpt> [<ckpt> ...]
Dữ liệu: mixdata/eval_3spk_noise_test (mix, s1, s2, s3).
"""
import glob
import itertools
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.io import wavfile
from scipy.signal import resample_poly

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from k210_streaming.frontend import analyze, features, synthesize  # noqa: E402
from k210_streaming.pipeline import FeedbackState  # noqa: E402
from look2hear.models.k210_u2net_stream import K210U2StreamNet  # noqa: E402

DATA = os.path.join(os.path.dirname(ROOT), "mixdata", "eval_3spk_noise_test")


def load_model(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(ckpt["training_config"]["audionet"]["audionet_config"])
    cfg.pop("sample_rate", None)
    model = K210U2StreamNet(sample_rate=8000, **cfg)
    state = {k[len("audio_model."):]: v for k, v in ckpt["state_dict"].items() if k.startswith("audio_model.")}
    model.load_state_dict(state, strict=True)
    return model.eval()


def read_8k(path):
    sr, x = wavfile.read(path)
    x = x.astype(np.float32)
    if np.issubdtype(np.asarray(wavfile.read(path)[1]).dtype, np.integer):
        x /= 32768.0
    if x.ndim > 1:
        x = x[:, 0]
    if sr != 8000:
        x = resample_poly(x, 8000, sr).astype(np.float32)
    return x


def si_snr(est, ref):
    est = est - est.mean()
    ref = ref - ref.mean()
    proj = (est @ ref) / (ref @ ref + 1e-12) * ref
    return 10 * np.log10((proj @ proj) / ((est - proj) @ (est - proj) + 1e-12) + 1e-12)


def cos(a, b):
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


@torch.no_grad()
def probe(model, mix):
    cfg = model.frontend
    spec = analyze(torch.from_numpy(mix)[None], cfg)
    feat = features(spec, cfg)
    count = feat.shape[-1]
    silence = -cfg.feature_mean / cfg.feature_std
    padded = F.pad(feat, (cfg.history_frames, (-count) % cfg.new_frames), value=silence)
    state = FeedbackState(1, cfg, feat, model.profile_feedback)
    core = model.forward_mask_core
    chunks, followed, zero_change, swap_change = [], [], [], []
    mag = spec.abs()[0, :128]
    for k, start in enumerate(range(0, count, cfg.new_frames)):
        mix_win = padded[..., start:start + 32]
        rgb = state.core_input(mix_win)
        out = core(rgb)[..., 16:32]
        if k >= 1:
            swapped = rgb[:, [0, 2, 1]]
            zeroed = rgb.clone()
            zeroed[:, 1:] = 0
            out_s = core(swapped)[..., 16:32]
            out_z = core(zeroed)[..., 16:32]
            valid = min(16, count - start)
            w = mag[:, start:start + valid]
            o, s_, z = (x[0, :, :, :valid] * w for x in (out, out_s, out_z))
            stay = cos(s_[0], o[0]) + cos(s_[1], o[1])
            flip = cos(s_[0], o[1]) + cos(s_[1], o[0])
            if o[0].norm() > 1e-3 and o[1].norm() > 1e-3:
                followed.append(flip > stay)
            zero_change.append(float((z - o).norm() / (o.norm() + 1e-12)))
            swap_change.append(float((s_ - o).norm() / (o.norm() + 1e-12)))
        state.update(mix_win, out.clamp(0.0, 1.0))
        chunks.append(out[..., :min(16, count - start)])
    masks = torch.cat(chunks, dim=-1)
    est = synthesize(spec.unsqueeze(1) * F.pad(masks, (0, 0, 0, 1)), mix.shape[-1], cfg)[0].numpy()
    return est, np.mean(followed) if followed else float("nan"), np.mean(zero_change), np.mean(swap_change)


KUL = os.path.join(ROOT, "data_kul_aad")


def eval_clips():
    clips = []
    for f in sorted(glob.glob(os.path.join(DATA, "mix", "*.wav"))):
        name = os.path.basename(f)
        refs = [read_8k(os.path.join(DATA, f"s{i}", name)) for i in (1, 2, 3)]
        mix = read_8k(f)
        n = min(len(mix), *(len(r) for r in refs))
        clips.append((mix[:n], np.stack([r[:n] for r in refs])))
    return clips


def kul_clips(seconds=20, n_clips=4, source_rms=0.012):
    """Ba giọng KUL khô, mỗi giọng chuẩn RMS bằng nhau (giống test_k210_board_kul.py), không có ồn."""
    tracks = [read_8k(os.path.join(KUL, f)) for f in
              ("part3_track1_dry_8k.wav", "part3_track2_dry_8k.wav", "part4_track1_dry_8k.wav")]
    n = seconds * 8000
    clips = []
    for c in range(n_clips):
        seg = np.stack([t[c * n:(c + 1) * n] for t in tracks])
        seg = seg / (np.sqrt((seg ** 2).mean(axis=1, keepdims=True)) + 1e-9) * source_rms
        clips.append((seg.sum(axis=0).astype(np.float32), seg.astype(np.float32)))
    return clips


def main():
    sets = {"eval_3spk_noise_test (3 x 4 s, co on)": eval_clips(),
            "KUL (4 x 20 s, khong on)": kul_clips()}
    for path in sys.argv[1:]:
        model = load_model(path)
        print(f"\n{os.path.relpath(path, ROOT)}  profile={model.profile_feedback}")
        for set_name, clips in sets.items():
            run_set(model, set_name, clips)


def run_set(model, set_name, clips):
    res = []
    for mix, refs in clips:
        est, fol, zc, sc = probe(model, mix)
        base = np.mean([si_snr(mix, r) for r in refs])
        best = max(np.mean([si_snr(est[p[i]], refs[i]) for i in range(3)])
                   for p in itertools.permutations(range(3)))
        res.append((best - base, fol, zc, sc))
    r = np.array(res, dtype=float)
    print(f"  [{set_name}] SI-SNRi {np.nanmean(r[:, 0]):+.2f} dB | "
          f"hoan doi G/B -> kenh 0/1 doi theo {100 * np.nanmean(r[:, 1]):.0f}% so khoi | "
          f"dau ra thay doi khi hoan doi {100 * np.mean(r[:, 3]):.1f}%, khi xoa G/B {100 * np.mean(r[:, 2]):.1f}%")


if __name__ == "__main__":
    main()
