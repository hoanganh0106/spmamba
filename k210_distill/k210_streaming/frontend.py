"""Continuous STFT/WOLA. No recording-wide statistics or reflect padding.

Frame j covers samples [j*128-128, j*128+128). Startup history is zero.
The final zero-padded frame completes overlap-add; flush is not a runtime hop.
"""
from dataclasses import asdict, dataclass
import math

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class FrontendConfig:
    sample_rate: int = 8000
    n_fft: int = 256
    hop: int = 128
    freq_bins: int = 128
    history_frames: int = 16
    new_frames: int = 16
    pcm_gain: float = 1.0
    feature_mean: float = 0.0
    feature_std: float = 1.0

    def __post_init__(self):
        if (self.sample_rate, self.n_fft, self.hop, self.freq_bins,
                self.history_frames, self.new_frames) != (8000, 256, 128, 128, 16, 16):
            raise ValueError('This contract requires 8 kHz, FFT256/hop128, F128, history16/new16')
        if not all(math.isfinite(v) for v in (self.pcm_gain, self.feature_mean, self.feature_std)):
            raise ValueError('Frontend statistics must be finite')
        if self.feature_std <= 0 or self.pcm_gain <= 0:
            raise ValueError('feature_std and pcm_gain must be positive')

    def to_dict(self):
        return asdict(self)


def features(spec, config):
    return ((torch.log1p(spec[..., :config.freq_bins, :].abs())
             - config.feature_mean) / config.feature_std).unsqueeze(-3)


def _window(x, config):
    return torch.hann_window(config.n_fft, device=x.device, dtype=x.real.dtype)


class StreamingSTFT:
    def __init__(self, config):
        self.config = config
        self.pending = None
        self.samples = 0
        self.closed = False

    def push(self, pcm):
        if self.closed:
            raise RuntimeError('STFT already flushed')
        if pcm.ndim < 2 or not pcm.is_floating_point() or not torch.isfinite(pcm).all():
            raise ValueError('PCM must be finite floating point [..., samples] with a batch axis')
        if self.pending is None:
            self.pending = pcm.new_zeros(*pcm.shape[:-1], self.config.hop)
        self.samples += pcm.shape[-1]
        self.pending = torch.cat([self.pending, pcm * self.config.pcm_gain], dim=-1)
        return self._extract()

    def _extract(self):
        cfg = self.config
        count = max(0, (self.pending.shape[-1] - cfg.n_fft) // cfg.hop + 1)
        if not count:
            return torch.complex(self.pending[..., :0], self.pending[..., :0]).unsqueeze(-2).expand(
                *self.pending.shape[:-1], cfg.n_fft // 2 + 1, 0)
        frames = self.pending.unfold(-1, cfg.n_fft, cfg.hop)[..., :count, :]
        spec = torch.fft.rfft(frames * _window(frames, cfg), dim=-1).transpose(-1, -2)
        self.pending = self.pending[..., count * cfg.hop:]
        return spec

    def flush(self):
        if self.closed or self.pending is None or self.samples == 0:
            raise RuntimeError('STFT requires nonempty input and exactly one flush')
        self.closed = True
        pad = (-self.samples) % self.config.hop + self.config.hop
        self.pending = F.pad(self.pending, (0, pad))
        return self._extract()


class StreamingISTFT:
    def __init__(self, config):
        self.config = config
        self.tail = self.norm_tail = self.ready = None
        self.skip = config.hop
        self.emitted = 0
        self.closed = False

    def push(self, spec):
        if self.closed:
            raise RuntimeError('ISTFT already flushed')
        cfg = self.config
        if not spec.shape[-1]:
            return spec.real.new_empty(*spec.shape[:-2], 0)
        window = _window(spec, cfg)
        frames = torch.fft.irfft(spec.transpose(-1, -2), n=cfg.n_fft, dim=-1) * window
        leading, count = frames.shape[:-2], frames.shape[-2]
        total = (count - 1) * cfg.hop + cfg.n_fft
        cols = frames.reshape(-1, count, cfg.n_fft).transpose(1, 2)
        wav = F.fold(cols, (1, total), (1, cfg.n_fft), stride=(1, cfg.hop)).reshape(*leading, total)
        norm = F.fold(window.square().view(1, -1, 1).expand(1, -1, count),
                      (1, total), (1, cfg.n_fft), stride=(1, cfg.hop)).reshape(total)
        if self.tail is not None:
            wav = torch.cat([wav[..., :cfg.hop] + self.tail, wav[..., cfg.hop:]], dim=-1)
            norm = torch.cat([norm[:cfg.hop] + self.norm_tail, norm[cfg.hop:]])
        self.tail, self.norm_tail = wav[..., -cfg.hop:], norm[-cfg.hop:]
        complete = wav[..., :-cfg.hop] / norm[:-cfg.hop].clamp_min(1e-8)
        complete = complete[..., self.skip:] / cfg.pcm_gain
        self.skip = 0
        self.ready = complete if self.ready is None else torch.cat([self.ready, complete], dim=-1)
        # Retain a hop so final partial-hop padding is never emitted to the caller.
        n = max(0, self.ready.shape[-1] - cfg.hop)
        out, self.ready = self.ready[..., :n], self.ready[..., n:]
        self.emitted += n
        return out

    def flush(self, length):
        if self.closed or self.ready is None:
            raise RuntimeError('ISTFT requires frames and exactly one flush')
        n = length - self.emitted
        if n < 0 or n > self.ready.shape[-1]:
            raise ValueError('Requested length disagrees with analyzed sample count; flush STFT first')
        self.closed = True
        return self.ready[..., :n]


def analyze(wav, config):
    stream = StreamingSTFT(config)
    return torch.cat([stream.push(wav), stream.flush()], dim=-1)


def synthesize(spec, length, config):
    stream = StreamingISTFT(config)
    return torch.cat([stream.push(spec), stream.flush(length)], dim=-1)
