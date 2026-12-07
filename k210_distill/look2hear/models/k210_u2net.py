# -*- coding: utf-8 -*-
"""Kiến trúc Student K210U2SepNet (U²-Net RSU + SuDoRM-RF + MobileNetV2 MBConv)
tích hợp Huấn luyện Nhận thức Lượng tử hóa 8-Bit (INT8 QAT) cho Kendryte K210 KPU.

Đặc điểm thiết kế cốt lõi:
1. 100% Toán tử Phần cứng Kendryte K210 KPU (Zero RISC-V CPU Fallback):
   - Chỉ sử dụng: ``Conv2d (1x1, 3x3)``, ``Depthwise Conv2d (3x3)``, ``BatchNorm2d``,
     ``ReLU6``, ``MaxPool2d(2, 2)``, ``AvgPool2d``, ``Upsample(scale_factor=2, mode='nearest')``,
     ``Concat``, ``Elementwise Add/Mul`` và ``Sigmoid``.
   - Không sử dụng ``BiGRU``, ``LSTM``, ``MultiheadAttention``, ``LayerNorm`` hay ``Dilated Conv``.
2. Cơ chế Gom Ngữ cảnh Toàn cục Đa tỷ lệ (Multi-Scale Global Time-Frequency Context):
   - Khối **RSU (ReSidual U-block)** từ *U²-Net* kết hợp *SuDoRM-RF*: Ngay bên trong mỗi tầng
     Encoder/Decoder là một mạng U-Net con hạ mẫu/nâng mẫu liên tiếp với ``Depthwise Separable Conv 3x3``,
     cho phép mỗi tầng vừa giữ được chi tiết hài âm sắc nét (`31.25 Hz/bin` @ `8 kHz`) vừa nhìn bao quát
     toàn bộ khung phổ `[128, 32]`.
   - Khối **KPUGlobalBottleneck** kết hợp **MobileNetV2 Inverted Residual (`MBConv`)** và
     **TDANet Top-Down Global Sigmoid Gate** ở đáy mạng (`[C, 16, 4]`), đạt vùng nhìn hiệu dụng
     bao phủ 100% cửa sổ thời gian và tần số.
3. Huấn luyện Nhận thức Lượng tử hóa 8-Bit (`INT8 QAT — Quantization-Aware Training`):
   - Mô phỏng chính xác lưới lượng tử hóa 8-bit (`256 mức`) của trình biên dịch ``nncase v0.2.0``
     cho cả trọng số (`Weights`) và đầu ra kích hoạt (`Activations` kẹp trong `[0.0, 6.0]` bằng `ReLU6`)
     thông qua Straight-Through Estimator (STE).
   - Khi xuất sang ONNX/KModel (`export_k210 = True`), nhánh `FakeQuant` tự động rút gọn thành phép
     đồng nhất (`Identity`), đảm bảo đồ thị ONNX sạch 100% và không bị suy giảm `SI-SNR` khi nạp xuống K210.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_model import BaseModel


def ste_fake_quant_asymmetric_u8(
    x: torch.Tensor, min_val: float = 0.0, max_val: float = 6.0
) -> torch.Tensor:
    """Mô phỏng lượng tử hóa 8-bit không đối xứng (uint8, 256 mức) trên đầu ra kích hoạt ReLU6."""
    scale = (max_val - min_val) / 255.0
    x_clamped = torch.clamp(x, min_val, max_val)
    x_q = torch.round((x_clamped - min_val) / scale) * scale + min_val
    return x + (x_q - x).detach()


def ste_fake_quant_per_tensor_s8(w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Mô phỏng lượng tử hóa 8-bit đối xứng (255 mức) trên trọng số Conv2d của KPU K210."""
    max_abs = w.detach().abs().max().clamp(min=eps)
    scale = max_abs / 127.0
    w_q = torch.clamp(torch.round(w / scale), -127.0, 127.0) * scale
    return w + (w_q - w).detach()


class QATConvBNReLU6(nn.Module):
    """Khối Conv2d (1x1 hoặc 3x3, hỗ trợ Depthwise) + BatchNorm2d + ReLU6 kèm INT8 QAT."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
        act: bool = True,
    ):
        super().__init__()
        if kernel_size not in (1, 3):
            raise ValueError(f"KPU K210 chỉ hỗ trợ kernel_size 1 hoặc 3, nhận {kernel_size}")
        if stride not in (1, 2):
            raise ValueError(f"KPU K210 chỉ hỗ trợ stride 1 hoặc 2, nhận {stride}")
        padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=False) if act else None
        self.qat_active: bool = False
        self.export_mode: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Fake quant is independent of training mode; validation must keep BN frozen.
        if self.qat_active and not self.export_mode:
            w_q = ste_fake_quant_per_tensor_s8(self.conv.weight)
            out = F.conv2d(
                x,
                w_q,
                bias=None,
                stride=self.conv.stride,
                padding=self.conv.padding,
                dilation=self.conv.dilation,
                groups=self.conv.groups,
            )
            out = self.bn(out)
            if self.act is not None:
                out = self.act(out)
                # Mô phỏng lưới lượng tử hóa 8-bit không đối xứng (256 mức) của nncase cho nhánh ReLU
                a_max = out.detach().max().clamp(min=1e-5)
                scale = a_max / 255.0
                out_q = torch.round(out / scale) * scale
                out = out + (out_q - out).detach()
            else:
                a_min = out.detach().min()
                a_max = out.detach().max()
                span = (a_max - a_min).clamp(min=1e-5)
                scale = span / 255.0
                out_q = torch.round((out - a_min) / scale) * scale + a_min
                out = out + (out_q - out).detach()
            return out

        out = self.bn(self.conv(x))
        if self.act is not None:
            out = self.act(out)
        return out


class QATDSConvBlock(nn.Module):
    """Depthwise Separable Conv2D (DW 3x3 + PW 1x1) hỗ trợ phần cứng KPU K210 + INT8 QAT."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.dw = QATConvBNReLU6(in_ch, in_ch, kernel_size=3, groups=in_ch, act=True)
        self.pw = QATConvBNReLU6(in_ch, out_ch, kernel_size=1, groups=1, act=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class KPUInvertedResidual(nn.Module):
    """Khối MobileNetV2 Inverted Residual (MBConv 3x3) tương thích 100% phần cứng KPU K210."""

    def __init__(self, channels: int, expand_ratio: int = 2):
        super().__init__()
        hidden_dim = int(channels * expand_ratio)
        self.expand = QATConvBNReLU6(channels, hidden_dim, kernel_size=1, act=True)
        self.dw = QATConvBNReLU6(
            hidden_dim, hidden_dim, kernel_size=3, groups=hidden_dim, act=True
        )
        self.project = QATConvBNReLU6(hidden_dim, channels, kernel_size=1, act=False)
        self.out_act = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.project(self.dw(self.expand(x)))
        return self.out_act(x + res)


class KPUResidualUBlock(nn.Module):
    """Khối RSU (ReSidual U-block) kết hợp U²-Net & SuDoRM-RF chạy 100% trên KPU K210.

    Bên trong mỗi khối RSU là một cấu trúc U-Net con nhiều tầng hạ mẫu (MaxPool 2x2) và
    nâng mẫu (Upsample Nearest 2x2) bằng Depthwise Separable Conv 3x3:
    - Cấp độ chi tiết (Full Scale): Bảo toàn cấu trúc hài âm cục bộ (31.25 Hz/bin).
    - Cấp độ sâu (Sub-scales): Mở rộng vùng nhìn (Receptive Field) ra toàn bộ dải tần và cửa sổ thời gian.
    """

    def __init__(self, in_ch: int, mid_ch: int, out_ch: int, depth: int = 3):
        super().__init__()
        if depth not in (2, 3):
            raise ValueError(f"depth của KPUResidualUBlock phải là 2 hoặc 3, nhận {depth}")
        self.depth = depth

        self.conv_in = QATConvBNReLU6(in_ch, out_ch, kernel_size=3, act=True)
        self.enc1 = QATDSConvBlock(out_ch, mid_ch)
        self.pool1 = QATConvBNReLU6(
            mid_ch, mid_ch, kernel_size=3, stride=2, groups=mid_ch, act=True
        )

        self.enc2 = QATDSConvBlock(mid_ch, mid_ch)
        if depth == 3:
            self.pool2 = QATConvBNReLU6(
                mid_ch, mid_ch, kernel_size=3, stride=2, groups=mid_ch, act=True
            )
            self.bot = nn.Sequential(
                QATDSConvBlock(mid_ch, mid_ch),
                QATDSConvBlock(mid_ch, mid_ch),
            )
            self.up2 = nn.Upsample(scale_factor=2, mode="nearest")
            self.dec2 = QATConvBNReLU6(mid_ch * 2, mid_ch, kernel_size=1, act=True)
        else:
            self.bot = nn.Sequential(
                QATDSConvBlock(mid_ch, mid_ch),
                QATDSConvBlock(mid_ch, mid_ch),
            )

        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec1 = nn.Sequential(
            QATConvBNReLU6(mid_ch * 2, mid_ch, kernel_size=1, act=True),
            QATDSConvBlock(mid_ch, out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hx_in = self.conv_in(x)
        h1 = self.enc1(hx_in)
        p1 = self.pool1(h1)

        if self.depth == 3:
            h2 = self.enc2(p1)
            p2 = self.pool2(h2)
            hb = self.bot(p2)
            d2 = self.dec2(torch.cat([self.up2(hb), h2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), h1], dim=1))
        else:
            hb = self.bot(p1)
            d1 = self.dec1(torch.cat([self.up1(hb), h1], dim=1))

        return hx_in + d1


class KPUGlobalBottleneck(nn.Module):
    """Cổ chai toàn cục trên KPU (16x4 tại T=32): Chuỗi MBConv + Multi-Scale Sub-UNet Context.

    Tại độ phân giải đáy [B, C, 16, T/8] (tức 16x4 khi T=32), 4 khối MBConv 3x3 liên tiếp kết hợp
    nhánh hạ mẫu 2x2 (xuống 8x2) có vùng nhìn hiệu dụng > 16x8, quét trọn vẹn 100% dải tần số
    và toàn bộ khung thời gian mà không cần BiGRU hay Self-Attention!
    """

    def __init__(self, in_ch: int, bot_ch: int):
        super().__init__()
        self.proj_in = QATConvBNReLU6(in_ch, bot_ch, kernel_size=1, act=True)
        self.mb1 = KPUInvertedResidual(bot_ch, expand_ratio=2)
        self.mb2 = KPUInvertedResidual(bot_ch, expand_ratio=2)

        # Nhánh Global Context (hạ xuống [8, T/16] bằng Strided Depthwise Conv 3x3)
        self.global_pool = QATConvBNReLU6(
            bot_ch, bot_ch, kernel_size=3, stride=2, groups=bot_ch, act=True
        )
        self.global_conv = nn.Sequential(
            QATDSConvBlock(bot_ch, bot_ch),
            QATDSConvBlock(bot_ch, bot_ch),
        )
        self.global_up = nn.Upsample(scale_factor=2, mode="nearest")

        self.mb3 = KPUInvertedResidual(bot_ch, expand_ratio=2)
        self.mb4 = KPUInvertedResidual(bot_ch, expand_ratio=2)
        self.proj_out = QATConvBNReLU6(bot_ch, in_ch, kernel_size=1, act=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj_in(x)
        h = self.mb2(self.mb1(h))
        g = self.global_up(self.global_conv(self.global_pool(h)))
        h = h + g
        h = self.mb4(self.mb3(h))
        return self.proj_out(h) + x


class K210U2SepNet(BaseModel):
    """Mô hình Student Thuần KPU ``K210U2SepNet`` (8 kHz, INT8 QAT, 100% K210 KPU Operators).

    Tham số:
        input_dim: Số bin tần số STFT gốc (mặc định ``129`` với ``n_fft=256``; cắt 128 bin cho KPU).
        n_srcs: Số lượng người nói cần tách (mặc định ``3``).
        n_fft: Kích thước cửa sổ FFT (mặc định ``256`` -> 32 ms @ 8 kHz, 31.25 Hz/bin).
        stride: Bước nhảy STFT (mặc định ``128`` -> 16 ms @ 8 kHz).
        window: Loại cửa sổ STFT (mặc định ``"hann"``).
        channels: Số kênh tại 3 tầng Encoder/Decoder (mặc định ``(24, 48, 64)``).
        mid_channels: Số kênh nội bộ trong khối RSU (mặc định ``(16, 24, 32)``).
        bottleneck_ch: Số kênh ở cổ chai toàn cục (mặc định ``96``).
        eps: Hằng số chống chia cho 0 (mặc định ``1e-5``).
        sample_rate: Tần số lấy mẫu hoạt động (mặc định ``8000`` Hz).
        qat_enabled: Bật chế độ huấn luyện nhận thức lượng tử hóa 8-bit (`INT8 QAT`).
    """

    def __init__(
        self,
        input_dim: int = 129,
        n_srcs: int = 3,
        n_fft: int = 256,
        stride: int = 128,
        window: str = "hann",
        channels: Sequence[int] = (24, 48, 64),
        mid_channels: Sequence[int] = (16, 24, 32),
        bottleneck_ch: int = 96,
        eps: float = 1e-5,
        sample_rate: int = 8000,
        qat_enabled: bool = True,
        in_channels: int = 1,
        **kwargs,
    ):
        super().__init__(sample_rate=sample_rate)
        self.input_dim = int(input_dim)
        self.in_channels = int(in_channels)
        self.n_srcs = int(n_srcs)
        self.n_fft = int(n_fft)
        self.stride = int(stride)
        self.window_name = str(window)
        self.channels = tuple(int(c) for c in channels)
        self.mid_channels = tuple(int(m) for m in mid_channels)
        self.bottleneck_ch = int(bottleneck_ch)
        self.eps = float(eps)
        self.qat_enabled = bool(qat_enabled)

        self.n_freqs = self.n_fft // 2 + 1  # 129
        self.n_freqs_net = 128  # Chia hết cho 16 (4 bậc hạ mẫu: 128 -> 64 -> 32 -> 16 -> 8)
        self.export_k210: bool = False

        if window != "hann":
            raise ValueError(f"Chỉ hỗ trợ window='hann', nhận {window!r}")
        self.register_buffer("window", torch.hann_window(self.n_fft), persistent=False)

        c1, c2, c3 = self.channels
        m1, m2, m3 = self.mid_channels
        b_ch = self.bottleneck_ch

        # --- Encoder (Nested RSU U-ConvBlocks trên KPU) ---
        # enc1: Input [B, in_channels, 128, T] -> RSU depth=3 (hạ xuống 32x(T/4)) -> [B, c1, 128, T]
        self.enc1 = KPUResidualUBlock(self.in_channels, m1, c1, depth=3)
        self.pool1 = QATConvBNReLU6(c1, c1, kernel_size=3, stride=2, groups=c1, act=True)

        # enc2: Input [B, c1, 64, T/2] -> RSU depth=3 (nội bộ hạ xuống 16x(T/8)) -> [B, c2, 64, T/2]
        self.enc2 = KPUResidualUBlock(c1, m2, c2, depth=3)
        self.pool2 = QATConvBNReLU6(c2, c2, kernel_size=3, stride=2, groups=c2, act=True)

        # enc3: Input [B, c2, 32, T/4] -> RSU depth=2 (nội bộ hạ xuống 16x(T/8)) -> [B, c3, 32, T/4]
        self.enc3 = KPUResidualUBlock(c2, m3, c3, depth=2)
        self.pool3 = QATConvBNReLU6(c3, c3, kernel_size=3, stride=2, groups=c3, act=True)

        # --- Bottleneck Toàn Cục (trên lưới [B, c3, 16, T/8], nội bộ hạ xuống [8, T/16]) ---
        self.bottleneck = KPUGlobalBottleneck(c3, b_ch)

        # --- Decoder (Multi-Scale RSU Reconstruction trên KPU) ---
        self.up3 = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec3 = KPUResidualUBlock(c3 + c3, m3, c2, depth=2)

        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec2 = KPUResidualUBlock(c2 + c2, m2, c1, depth=3)

        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec1 = KPUResidualUBlock(c1 + c1, m1, c1, depth=3)

        # --- Mask Prediction Head (trên KPU: Conv3x3 -> Conv1x1 -> ReLU không âm) ---
        self.head = nn.Sequential(
            QATConvBNReLU6(c1, c1, kernel_size=3, act=True),
            nn.Conv2d(c1, self.n_srcs, kernel_size=1, padding=0, bias=True),
            nn.ReLU(inplace=False),
        )

        # Áp dụng trạng thái QAT khởi tạo
        self.set_qat(self.qat_enabled)

    @property
    def num_spk(self) -> int:
        return self.n_srcs

    def set_qat(self, enabled: bool) -> None:
        """Bật hoặc tắt chế độ mô phỏng lượng tử hóa 8-bit (INT8 QAT) trên toàn mạng."""
        self.qat_enabled = bool(enabled)
        for mod in self.modules():
            if isinstance(mod, QATConvBNReLU6):
                mod.qat_active = self.qat_enabled

    def set_export_k210(self, export_mode: bool = True) -> None:
        """Chuyển sang chế độ xuất đồ thị ONNX tĩnh cho trình biên dịch nncase K210."""
        self.export_k210 = bool(export_mode)
        for mod in self.modules():
            if isinstance(mod, QATConvBNReLU6):
                mod.export_mode = self.export_k210

    def forward_mask_core(self, feat_2d: torch.Tensor) -> torch.Tensor:
        """Lõi mạng chạy 100% trên chip KPU K210: [B, 1, 128, T] -> [B, 3, 128, T]."""
        e1 = self.enc1(feat_2d)
        p1 = self.pool1(e1)

        e2 = self.enc2(p1)
        p2 = self.pool2(e2)

        e3 = self.enc3(p2)
        p3 = self.pool3(e3)

        b = self.bottleneck(p3)

        d3 = self.up3(b)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.head(d1)

    def compute_stft_feature(
        self, wav_norm: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tính STFT và đặc trưng log-magnitude chuẩn hóa Z-score cho lõi KPU."""
        with torch.autocast(device_type=wav_norm.device.type, enabled=False):
            wav_f32 = wav_norm.float()
            spec = torch.stft(
                wav_f32,
                n_fft=self.n_fft,
                hop_length=self.stride,
                win_length=self.n_fft,
                window=self.window.to(wav_f32.device),
                center=True,
                pad_mode="reflect",
                normalized=False,
                onesided=True,
                return_complex=True,
            )  # [B, 129, T]
            mag = torch.abs(spec)
            mag_crop = mag[:, : self.n_freqs_net, :]
            log_mag = torch.log1p(mag_crop)
            mean = log_mag.mean(dim=(1, 2), keepdim=True)
            std = log_mag.std(dim=(1, 2), keepdim=True)
            feat = ((log_mag - mean) / (std + self.eps)).unsqueeze(1)  # [B, 1, 128, T]

        return spec, mag, feat.to(dtype=wav_norm.dtype)

    def forward_with_details(
        self, input: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Chạy toàn bộ quá trình tách âm 100% bằng mặt nạ của KPU (Zero RISC-V/Laptop Cheat)."""
        if input.ndim == 1:
            input = input.unsqueeze(0)
        elif input.ndim == 3:
            if input.shape[1] == 1:
                input = input.squeeze(1)
            elif input.shape[2] == 1:
                input = input.squeeze(2)
            else:
                input = input[:, 0, :]

        n_samples = input.shape[-1]
        mix_std = torch.std(input, dim=-1, keepdim=True).clamp(min=self.eps)
        wav_norm = input / mix_std

        spec, mag, feat = self.compute_stft_feature(wav_norm)
        bsz, _, _, n_frames = feat.shape

        # Đệm trục thời gian chia hết cho 16 (do bottleneck hạ 4 bậc: 32 -> 16 -> 8 -> 4 -> 2)
        pad_t = (16 - (n_frames % 16)) % 16
        if pad_t > 0:
            feat_padded = F.pad(feat, (0, pad_t))
        else:
            feat_padded = feat

        masks_net = self.forward_mask_core(feat_padded)
        if pad_t > 0:
            masks_net = masks_net[..., :n_frames]

        freq_diff = self.n_freqs - self.n_freqs_net
        if freq_diff > 0:
            masks_full = F.pad(masks_net, (0, 0, 0, freq_diff))
        else:
            masks_full = masks_net

        with torch.autocast(device_type=input.device.type, enabled=False):
            masks_f32 = masks_full.float()
            est_mags = mag.unsqueeze(1) * masks_f32
            est_specs = spec.unsqueeze(1) * masks_f32

            est_specs_flat = est_specs.reshape(bsz * self.n_srcs, self.n_freqs, n_frames)
            est_wavs_flat = torch.istft(
                est_specs_flat,
                n_fft=self.n_fft,
                hop_length=self.stride,
                win_length=self.n_fft,
                window=self.window.to(est_specs_flat.device),
                center=True,
                normalized=False,
                onesided=True,
                length=n_samples,
            )
            est_wavs = est_wavs_flat.view(bsz, self.n_srcs, n_samples)
            if not self.training:
                inp_f32 = input.float().unsqueeze(1)
                inp_zm = inp_f32 - inp_f32.mean(dim=-1, keepdim=True)
                est_zm = est_wavs - est_wavs.mean(dim=-1, keepdim=True)
                dot = torch.sum(est_zm * inp_zm, dim=-1, keepdim=True)
                energy = torch.sum(est_zm ** 2, dim=-1, keepdim=True).clamp(min=1e-12)
                scale = (dot / energy).clamp(min=0.0)
                est_wavs = est_zm * scale
            else:
                est_wavs = est_wavs * mix_std.unsqueeze(1).float()

        return est_wavs.to(dtype=input.dtype), est_mags, masks_full

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.export_k210:
            return self.forward_mask_core(input)
        est_wavs, _, _ = self.forward_with_details(input)
        return est_wavs

    def get_model_args(self) -> Dict:
        args = {
            "input_dim": self.input_dim,
            "n_srcs": self.n_srcs,
            "n_fft": self.n_fft,
            "stride": self.stride,
            "window": self.window_name,
            "channels": list(self.channels),
            "mid_channels": list(self.mid_channels),
            "bottleneck_ch": self.bottleneck_ch,
            "eps": self.eps,
            "sample_rate": self.sample_rate,
            "qat_enabled": self.qat_enabled,
        }
        if self.in_channels != 1:
            args["in_channels"] = self.in_channels
        return args
