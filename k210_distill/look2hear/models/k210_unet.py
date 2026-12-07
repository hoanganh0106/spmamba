# -*- coding: utf-8 -*-
"""Bộ lọc hạ mẫu chống răng cưa Resampler16kTo8k (16 kHz -> 8 kHz) cho đường huấn luyện và đánh giá K210."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Resampler16kTo8k(nn.Module):
    """Bộ lọc hạ mẫu 16 kHz -> 8 kHz có chống răng cưa (Anti-aliasing FIR Low-pass Filter).

    Sử dụng bộ lọc thông thấp sinc nhân cửa sổ Blackman bậc 63 (cutoff = 3600 Hz < 4000 Hz Nyquist)
    và lấy mẫu xuống hệ số 2 (``stride=2``) bằng ``F.conv1d`` trực tiếp trên GPU.
    """

    def __init__(self, num_taps: int = 63, cutoff_hz: float = 3600.0, sr_in: int = 16000):
        super().__init__()
        if num_taps % 2 == 0:
            num_taps += 1
        self.num_taps = num_taps
        self.pad = num_taps // 2

        fc = cutoff_hz / float(sr_in)
        n = torch.arange(num_taps, dtype=torch.float64)
        mid = (num_taps - 1) / 2.0
        x = n - mid

        h = torch.where(
            x == 0,
            torch.tensor(2.0 * fc, dtype=torch.float64),
            torch.sin(2.0 * math.pi * fc * x) / (math.pi * x),
        )
        window = (
            0.42
            - 0.5 * torch.cos(2.0 * math.pi * n / (num_taps - 1))
            + 0.08 * torch.cos(4.0 * math.pi * n / (num_taps - 1))
        )
        kernel = h * window
        kernel = (kernel / kernel.sum()).to(dtype=torch.float32)
        self.register_buffer("kernel", kernel.view(1, 1, num_taps), persistent=False)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        orig_shape = wav.shape
        orig_dtype = wav.dtype
        t_in = orig_shape[-1]

        with torch.autocast(device_type=wav.device.type, enabled=False):
            flat = wav.float().reshape(-1, 1, t_in)
            padded = F.pad(flat, (self.pad, self.pad), mode="reflect")
            out = F.conv1d(padded, self.kernel.to(flat.device), stride=2)

        return out.reshape(*orig_shape[:-1], out.shape[-1]).to(dtype=orig_dtype)
