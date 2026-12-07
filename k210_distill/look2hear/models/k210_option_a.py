# -*- coding: utf-8 -*-
"""Ba biến thể kiến trúc Phương án A (ưu tiên độ chính xác tách mù 3 người nói & khóa kênh
theo đúng cơ chế bài báo gốc trên phần cứng Kendryte K210, chấp nhận RTF > 1.0):

- A1 (`K210RSANStreamNet`):
    Tách tuần tự 3 lượt kiểu RSAN (Yixuan Zhang et al., ICASSP 2022, arXiv:2110.14838)
    trên đúng 1 tệp `.kmodel` đầu vào `[1, 3, 128, 32] -> [1, 1, 128, 32]`:
    mỗi lượt `i in {0, 1, 2}` nhận `[Mix_norm, Residual_Mask_i, Prev_Spk_i | Profile_i]`,
    cập nhật phần dư `R_{b,i} = clamp(R_{b,i-1} - M_{b,i-1}, 0, 1)` giữ nguyên gradient nội khối,
    kết hợp BPTT cắt ngắn liên khối (`bptt_blocks=4`), loại bỏ nhánh `8x2` CPU fallback
    (`QuantizedConv2D == 0`) và kẹp mặt nạ `[0, 1]` bằng `KPUClamp01` thuần `Conv1x1 + ReLU`.

- A2 (`K210HybridAttnStreamNet`):
    Kiến trúc lai 2 `.kmodel` + tầng tuần tự nhân quả tại cổ chai `16x4` chạy trên C FPU:
    1) `KPUHybridEncoder` (`[1, 1, 128, 32] -> [1, 48, 16, 4]`, 100% `KPUConv2D`),
    2) `CausalBottleneckAttnGRU` tại `16x4` (4-head Intra-Frame Subband Self-Attention +
       Continuous-State Causal GRU đồng bộ thời gian tại biên `t'=1`, giữ trạng thái 3 người nói
       liên tục qua khoảng nghỉ dài),
    3) `KPUHybridDecoder` (`[1, 4, 128, 32] -> [1, 3, 128, 32]`, ghép tách biệt kênh 0 = `Mix_norm`
       128 bin hài âm với 3 kênh định hướng người nói `[Guide_0, Guide_1, Guide_2]` nội suy `8x8`
       từ cổ chai qua `kpu_upload` đa kênh của C firmware, 100% `KPUConv2D`).

- A3 (`K210CSSWideNet`):
    Mở rộng cửa sổ Continuous Speech Separation (Yoshioka et al., ICASSP 2019) lên `T = 64`
    (hoặc `96`) khung (`1.024s` cửa sổ, `768ms` chồng lấp `history=48` + `256ms` bước `new=16`),
    thuần CNN 1 `.kmodel` (`QuantizedConv2D == 0`), thu hẹp skip tầng nông (`enc1 -> dec1` còn 4 kênh)
    để ép đồng thuận hoán vị qua cổ chai toàn cục `16x8`, ghép nối bằng Viterbi + Dominance-Gated
    VAD-Lock (`bins 5..127`, `E_dom / E_second >= 2.0`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import permutations
import math
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_model import BaseModel
from .k210_u2net import KPUInvertedResidual, KPUResidualUBlock, QATConvBNReLU6
from k210_streaming.frontend import FrontendConfig, analyze, synthesize


DEFAULT_MIX_CLIP_MAX = 2.6


@dataclass(frozen=True)
class WideFrontendConfig:
    """Cấu hình STFT/WOLA nhân quả tổng quát cho cửa sổ mở rộng T=64 / T=96 (Phương án A3)."""

    sample_rate: int = 8000
    n_fft: int = 256
    hop: int = 128
    freq_bins: int = 128
    history_frames: int = 48
    new_frames: int = 16
    pcm_gain: float = 1.0
    feature_mean: float = 0.0
    feature_std: float = 1.0

    def __post_init__(self):
        if (self.sample_rate, self.n_fft, self.hop, self.freq_bins) != (8000, 256, 128, 128):
            raise ValueError("WideFrontendConfig requires 8 kHz, FFT256/hop128, freq_bins=128")
        if self.history_frames < 16 or self.new_frames < 16:
            raise ValueError("history_frames and new_frames must each be >= 16")
        if (self.history_frames + self.new_frames) % 16 != 0 or self.new_frames % 16 != 0:
            raise ValueError("(history_frames + new_frames) and new_frames must be multiples of 16")
        if not all(math.isfinite(v) for v in (self.pcm_gain, self.feature_mean, self.feature_std)):
            raise ValueError("Frontend statistics must be finite")
        if self.feature_std <= 0 or self.pcm_gain <= 0:
            raise ValueError("feature_std and pcm_gain must be positive")

    @property
    def window_frames(self) -> int:
        return self.history_frames + self.new_frames

    def to_dict(self) -> Dict:
        return asdict(self)


def normalize_mix_01(
    spec: torch.Tensor,
    config,
    mix_clip_max: float = DEFAULT_MIX_CLIP_MAX,
) -> torch.Tensor:
    """Chuẩn hóa phổ `log1p(|STFT|)` về dải cố định `[0.0, 1.0]` đồng nhất với mặt nạ phản hồi."""
    log_mag = torch.log1p(spec[..., : config.freq_bins, :].abs())
    shifted = (log_mag - config.feature_mean) / (config.feature_std * float(mix_clip_max))
    return shifted.clamp(0.0, 1.0).unsqueeze(-3)


class KPUClamp01(nn.Module):
    """Đầu ra mặt nạ chặn trong `[0.0, 1.0]` tương thích 100% `nncase v0.2.0` + `sep_core.c`.

    - `nncase v0.2.0` không hỗ trợ toán tử ONNX `Sigmoid` hay `Clip` (`nn.ReLU6`), nhưng gộp
      trực tiếp `nn.ReLU` vào phần cứng `KPUConv2D` (chặn dưới `>= 0.0` với 0 chi phí chu kỳ).
    - Khi huấn luyện và suy luận PyTorch (`export_mode=False`), khối này kẹp chính xác `[0.0, 1.0]`
      kèm lưới lượng tử 8-bit (`qat_active=True`) và gradient rò `0.02` ngoài `[0, 1]` để mạng hội tụ
      tự nhiên trong `[0, 1]`.
    - Khi xuất sang `.kmodel` (`export_mode=True`), đồ thị ONNX kết thúc bằng `nn.ReLU` thuần `KPUConv2D`
      (tiết kiệm 2 lớp tích chập `128xT` và tránh suy biến thang hiệu chuẩn hẹp), còn chặn trên `1.0`
      được thực thi bằng 1 lệnh `clamp01()` trên firmware C (`sep_core.c`).
    """

    def __init__(self, channels: int, leaky_slope: float = 0.02):
        super().__init__()
        self.channels = int(channels)
        self.leaky_slope = float(leaky_slope)
        self.relu = nn.ReLU(inplace=False)
        self.qat_active: bool = False
        self.export_mode: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.export_mode:
            return self.relu(x)
        y_hard = self.relu(x).clamp(max=1.0)
        if self.qat_active:
            y_hard = torch.round(y_hard * 255.0) / 255.0
        if not self.training:
            return y_hard
        in_band = (x >= 0.0) & (x <= 1.0)
        surrogate = torch.where(
            in_band,
            x,
            torch.where(x < 0.0, self.leaky_slope * x, 1.0 + self.leaky_slope * (x - 1.0)),
        )
        return surrogate + (y_hard - surrogate).detach()


class KPUNoFallbackBottleneck(nn.Module):
    """Cổ chai toàn cục giữ nguyên kích thước `[16, T/8]` (`>= 4x4`), triệt tiêu 100% `QuantizedConv2D` CPU.

    Thay thế nhánh `global_pool` hạ xuống `8x2` (`W=2 < 4`) của `KPUGlobalBottleneck` bằng chuỗi
    `n_blocks` khối `KPUInvertedResidual` (`kernel_size=3, stride=1, dilation=1`). Với `n_blocks=6`,
    vùng nhìn tại cổ chai đạt `13 x 13`, bao phủ trọn vẹn cửa sổ `T=32` (`W=4`), `T=64` (`W=8`)
    và `T=96` (`W=12`) hoàn toàn trên phần cứng `KPUConv2D`.
    """

    def __init__(self, in_ch: int, bot_ch: int, n_blocks: int = 6):
        super().__init__()
        self.proj_in = QATConvBNReLU6(in_ch, bot_ch, kernel_size=1, act=True)
        self.blocks = nn.Sequential(
            *[KPUInvertedResidual(bot_ch, expand_ratio=2) for _ in range(int(n_blocks))]
        )
        self.proj_out = QATConvBNReLU6(bot_ch, in_ch, kernel_size=1, act=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj_out(self.blocks(self.proj_in(x))) + x


class KPUCleanUNetCore(nn.Module):
    """Lõi U²-Net thuần KPU (`QuantizedConv2D == 0`, đầu ra chặn `[0, 1]` bằng `KPUClamp01`)."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        channels: Sequence[int] = (16, 32, 48),
        mid_channels: Sequence[int] = (12, 16, 24),
        bottleneck_ch: int = 64,
        bottleneck_blocks: int = 6,
        skip1_ch: Optional[int] = None,
        skip2_ch: Optional[int] = None,
        init_head_bias: float = 0.10,
    ):
        super().__init__()
        c1, c2, c3 = (int(c) for c in channels)
        m1, m2, m3 = (int(m) for m in mid_channels)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.channels = (c1, c2, c3)
        self.mid_channels = (m1, m2, m3)
        self.bottleneck_ch = int(bottleneck_ch)
        self.bottleneck_blocks = int(bottleneck_blocks)
        self.skip1_ch = c1 if skip1_ch is None else int(skip1_ch)
        self.skip2_ch = c2 if skip2_ch is None else int(skip2_ch)

        self.enc1 = KPUResidualUBlock(self.in_channels, m1, c1, depth=3)
        self.pool1 = QATConvBNReLU6(c1, c1, kernel_size=3, stride=2, groups=c1, act=True)

        self.enc2 = KPUResidualUBlock(c1, m2, c2, depth=3)
        self.pool2 = QATConvBNReLU6(c2, c2, kernel_size=3, stride=2, groups=c2, act=True)

        self.enc3 = KPUResidualUBlock(c2, m3, c3, depth=2)
        self.pool3 = QATConvBNReLU6(c3, c3, kernel_size=3, stride=2, groups=c3, act=True)

        self.bottleneck = KPUNoFallbackBottleneck(c3, self.bottleneck_ch, n_blocks=self.bottleneck_blocks)

        self.skip2_proj = (
            QATConvBNReLU6(c2, self.skip2_ch, kernel_size=1, act=True)
            if self.skip2_ch != c2
            else None
        )
        self.skip1_proj = (
            QATConvBNReLU6(c1, self.skip1_ch, kernel_size=1, act=True)
            if self.skip1_ch != c1
            else None
        )

        self.up3 = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec3 = KPUResidualUBlock(c3 + c3, m3, c2, depth=2)

        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec2 = KPUResidualUBlock(c2 + self.skip2_ch, m2, c1, depth=3)

        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec1 = KPUResidualUBlock(c1 + self.skip1_ch, m1, c1, depth=3)

        out_conv = nn.Conv2d(c1, self.out_channels, kernel_size=1, padding=0, bias=True)
        with torch.no_grad():
            # Giữ `|bias| <= max(|weight|)` để thanh ghi BN 24-bit của phần cứng K210 KPU không tràn dịch bit
            nn.init.kaiming_uniform_(out_conv.weight, a=1.0)
            out_conv.bias.fill_(float(init_head_bias))
        self.head = nn.Sequential(
            QATConvBNReLU6(c1, c1, kernel_size=3, act=True),
            out_conv,
            KPUClamp01(self.out_channels),
        )

    def set_qat(self, enabled: bool) -> None:
        flag = bool(enabled)
        for mod in self.modules():
            if isinstance(mod, (QATConvBNReLU6, KPUClamp01)):
                mod.qat_active = flag

    def set_export_k210(self, export_mode: bool = True) -> None:
        flag = bool(export_mode)
        for mod in self.modules():
            if isinstance(mod, (QATConvBNReLU6, KPUClamp01)):
                mod.export_mode = flag

    def forward(self, feat_2d: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(feat_2d)
        p1 = self.pool1(e1)

        e2 = self.enc2(p1)
        p2 = self.pool2(e2)

        e3 = self.enc3(p2)
        p3 = self.pool3(e3)

        b = self.bottleneck(p3)

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        s2 = self.skip2_proj(e2) if self.skip2_proj is not None else e2
        d2 = self.dec2(torch.cat([self.up2(d3), s2], dim=1))
        s1 = self.skip1_proj(e1) if self.skip1_proj is not None else e1
        d1 = self.dec1(torch.cat([self.up1(d2), s1], dim=1))
        return self.head(d1)


# ==============================================================================
# PHƯƠNG ÁN A1: RSAN Tuần tự 3 lượt trên đúng `[3, 128, 32]` (1 `.kmodel`)
# ==============================================================================
RSAN_PROFILE_EMA = 0.125
RSAN_PROFILE_RATIO = 0.25
RSAN_PROFILE_FLOOR = 0.002


class RSANState:
    """Trạng thái phản hồi cho cả 3 người nói của `K210RSANStreamNet` (khớp C99 `sep_rsan_t`).

    Khác với `FeedbackState` cũ (chỉ lưu 2 người nói vào G/B và bỏ quên người thứ 3),
    RSAN chạy tuần tự từng người `i in {0, 1, 2}`, nên mỗi người nói `i` đều sở hữu trọn vẹn:
    - `prev_mask[:, i]` (`[B, 128, 16]`): mặt nạ 16 khung lịch sử của chính người nói `i`.
    - `profile[:, i]` (`[B, 128]`): hồ sơ phổ EMA có cổng VAD của chính người nói `i` ở `[16:32]`.
    """

    def __init__(self, bsz: int, config: FrontendConfig, like: torch.Tensor, profile_feedback: bool = True):
        self.hist = config.history_frames
        self.step = config.new_frames
        self.freq_bins = config.freq_bins
        self.profile_feedback = bool(profile_feedback)
        self.prev_mask = like.new_zeros(bsz, 3, self.freq_bins, self.hist)
        self.profile = like.new_zeros(bsz, 3, self.freq_bins)
        self.ready = torch.zeros(bsz, 3, dtype=torch.bool, device=like.device)

    def detach_(self) -> None:
        self.prev_mask = self.prev_mask.detach()
        self.profile = self.profile.detach()

    def reorder_(self, gather_idx: torch.Tensor) -> None:
        """Hoán vị thứ tự 3 khe người nói theo `gather_idx` `[B, 3]` (dùng cho self-conditioning shuffle)."""
        idx_mask = gather_idx[:, :, None, None].expand_as(self.prev_mask)
        idx_prof = gather_idx[:, :, None].expand_as(self.profile)
        self.prev_mask = self.prev_mask.gather(1, idx_mask)
        self.profile = self.profile.gather(1, idx_prof)
        self.ready = self.ready.gather(1, gather_idx)

    def iter_input(self, mix_win: torch.Tensor, residual_mask: torch.Tensor, spk_idx: int) -> torch.Tensor:
        """Đóng gói tensor `[B, 3, 128, 32]` = `[Mix_norm, Residual_Mask_i, Prev_Spk_i | Profile_i]`."""
        left = self.prev_mask[:, spk_idx : spk_idx + 1]  # [B, 1, 128, 16]
        if self.profile_feedback:
            right = self.profile[:, spk_idx : spk_idx + 1].unsqueeze(-1).expand(-1, -1, -1, self.step)
        else:
            right = left.new_zeros(*left.shape[:-1], self.step)
        cond_i = torch.cat([left, right], dim=-1)
        return torch.cat([mix_win, residual_mask, cond_i], dim=1)

    def update(self, mix_win: torch.Tensor, masks_new_16: torch.Tensor) -> None:
        """Cập nhật `prev_mask` và hồ sơ giọng `profile` cho cả 3 kênh (giữ được đồ thị BPTT ngắn
        với chặn chuẩn gradient liên khối để chuỗi 12 lượt U²-Net không tràn float32 > 3.4e38).
        """
        clamped = masks_new_16.clamp(0.0, 1.0)
        if clamped.requires_grad:
            clamped.register_hook(lambda g: torch.nan_to_num(g, 0.0, 0.0, 0.0).clamp(-1.0, 1.0) * 0.25)
        self.prev_mask = clamped
        if not self.profile_feedback:
            return
        mix_new = mix_win[:, :, :, self.hist : self.hist + self.step]  # [B, 1, 128, 16] in [0, 1]
        weighted = clamped * mix_new  # [B, 3, 128, 16]
        energy = weighted.mean(dim=(-1, -2))  # [B, 3]
        strongest = energy.max(dim=1, keepdim=True).values
        active = (energy >= RSAN_PROFILE_RATIO * strongest) & (energy > RSAN_PROFILE_FLOOR)
        current = weighted.mean(dim=-1)  # [B, 3, 128]
        blended = torch.where(
            self.ready.unsqueeze(-1),
            (1.0 - RSAN_PROFILE_EMA) * self.profile + RSAN_PROFILE_EMA * current,
            current,
        )
        new_prof = torch.where(active.unsqueeze(-1), blended, self.profile)
        if new_prof.requires_grad:
            new_prof.register_hook(lambda g: torch.nan_to_num(g, 0.0, 0.0, 0.0).clamp(-1.0, 1.0) * 0.25)
        self.profile = new_prof
        self.ready = self.ready | active


def _match_self_order_3spk(
    pred_16: torch.Tensor,
    mix_mag_blk: torch.Tensor,
    tgt_mag_blk: torch.Tensor,
    slot_to_ref: torch.Tensor,
) -> torch.Tensor:
    """Tìm chỉ số hoán vị `gather_idx` `[B, 3]` ánh xạ mặt nạ tự dự đoán sang thứ tự `slot_to_ref`.

    Bổ sung ưu tiên giữ nguyên khe hiện tại (`1e-5`) khi các kênh đang im lặng để không tráo
    ngẫu nhiên hồ sơ giọng `profile` của các người nói đang nghỉ lấy hơi.
    """
    perms = list(permutations(range(3)))
    perms_t = torch.tensor(perms, device=pred_16.device)  # [6, 3]
    id_slots = torch.arange(3, device=pred_16.device).view(1, 3)
    est = pred_16.detach() * mix_mag_blk
    errs = []
    for p_idx, p in enumerate(perms):
        l1 = (est[:, p] - tgt_mag_blk).abs().mean(dim=(1, 2, 3))
        cand_gather = perms_t[p_idx].unsqueeze(0).expand_as(slot_to_ref).gather(1, slot_to_ref)
        stay_bonus = 1e-5 * (cand_gather == id_slots).float().sum(dim=-1)
        errs.append(l1 - stay_bonus)
    best_idx = torch.stack(errs, dim=-1).argmin(dim=-1)
    chosen = perms_t[best_idx]  # ref -> raw_slot
    return chosen.gather(1, slot_to_ref)  # desired_slot -> raw_slot


class K210RSANStreamNet(BaseModel):
    """Phương án A1: Mạng tách tuần tự 3 lượt kiểu RSAN trên đúng 1 `.kmodel` `[3, 128, 32] -> [1, 128, 32]`."""

    def __init__(
        self,
        input_dim: int = 129,
        n_srcs: int = 3,
        n_fft: int = 256,
        stride: int = 128,
        window: str = "hann",
        channels: Sequence[int] = (16, 32, 48),
        mid_channels: Sequence[int] = (12, 16, 24),
        bottleneck_ch: int = 64,
        bottleneck_blocks: int = 6,
        profile_feedback: bool = True,
        bptt_blocks: int = 4,
        mix_clip_max: float = DEFAULT_MIX_CLIP_MAX,
        qat_enabled: bool = True,
        sample_rate: int = 8000,
        frontend: Optional[Dict] = None,
        eps: float = 1e-5,
        **kwargs,
    ):
        super().__init__(sample_rate=sample_rate)
        if (sample_rate, n_fft, stride, n_srcs, window) != (8000, 256, 128, 3, "hann"):
            raise ValueError("K210RSANStreamNet requires 8 kHz, FFT256/hop128, Hann, 3 sources")
        self.input_dim = int(input_dim)
        self.in_channels = 3
        self.out_channels = 1
        self.n_srcs = 3
        self.n_fft = 256
        self.stride = 128
        self.n_freqs = 129
        self.n_freqs_net = 128
        self.window_name = "hann"
        self.eps = float(eps)
        self.profile_feedback = bool(profile_feedback)
        self.bptt_blocks = max(1, int(bptt_blocks))
        self.mix_clip_max = float(mix_clip_max)
        self.qat_enabled = bool(qat_enabled)
        self.export_k210: bool = False
        self.frontend = FrontendConfig(**(frontend or {}))

        self.core = KPUCleanUNetCore(
            in_channels=3,
            out_channels=1,
            channels=channels,
            mid_channels=mid_channels,
            bottleneck_ch=bottleneck_ch,
            bottleneck_blocks=bottleneck_blocks,
            init_head_bias=0.10,
        )
        self.set_qat(self.qat_enabled)

    @property
    def num_spk(self) -> int:
        return self.n_srcs

    def set_qat(self, enabled: bool) -> None:
        self.qat_enabled = bool(enabled)
        self.core.set_qat(self.qat_enabled)

    def set_export_k210(self, export_mode: bool = True) -> None:
        self.export_k210 = bool(export_mode)
        self.core.set_export_k210(self.export_k210)

    def forward_mask_core(self, feat_2d: torch.Tensor) -> torch.Tensor:
        """Một lượt KPU `[B, 3, 128, 32] -> [B, 1, 128, 32]`."""
        return self.core(feat_2d)

    def run_rsan_block(self, mix_win: torch.Tensor, state: RSANState) -> torch.Tensor:
        """Chạy tuần tự 3 lượt trích người nói kèm trừ mặt nạ dư `R_{b,i} = clamp(R_{b,i-1} - M_{b,i-1}, 0, 1)`."""
        residual = torch.ones_like(mix_win)
        spk_masks = []
        for spk_idx in range(3):
            inp = state.iter_input(mix_win, residual, spk_idx)
            m_i = self.forward_mask_core(inp)  # [B, 1, 128, 32] in [0, 1]
            spk_masks.append(m_i)
            if spk_idx < 2:
                residual = (residual - m_i).clamp(0.0, 1.0)
                if residual.requires_grad:
                    residual.register_hook(
                        lambda g: torch.nan_to_num(g, 0.0, 0.0, 0.0).clamp(-2.0, 2.0) * 0.5
                    )
        return torch.cat(spk_masks, dim=1)  # [B, 3, 128, 32]

    def compute_stft_feature(self, wav: torch.Tensor):
        with torch.autocast(device_type=wav.device.type, enabled=False):
            spec = analyze(wav.float(), self.frontend)
            return spec, spec.abs(), normalize_mix_01(spec, self.frontend, self.mix_clip_max)

    def forward_with_details(
        self,
        wav: torch.Tensor,
        return_windows: bool = False,
        self_shuffle_src_mag: Optional[torch.Tensor] = None,
        self_shuffle_order: Optional[torch.Tensor] = None,
        realign_all_blocks: bool = False,
        **kwargs,
    ):
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        if wav.ndim != 2 or wav.shape[-1] == 0:
            raise ValueError("Expected nonempty mono PCM [batch, samples]")

        with torch.autocast(device_type=wav.device.type, enabled=False):
            spec = analyze(wav.float(), self.frontend)
            feat = normalize_mix_01(spec, self.frontend, self.mix_clip_max)  # [B, 1, 128, T]
            bsz, _, _, count = feat.shape
            hist = self.frontend.history_frames
            step = self.frontend.new_frames
            pad_tail = (-count) % step
            padded = F.pad(feat, (hist, pad_tail), value=0.0)

            use_shuffle = (
                self_shuffle_src_mag is not None and self_shuffle_order is not None
            )
            if use_shuffle:
                mix_mag_pad = F.pad(spec.abs()[:, :128, :], (0, pad_tail), value=0.0).unsqueeze(1)
                src_mag_pad = F.pad(self_shuffle_src_mag.detach().to(feat.dtype), (0, pad_tail), value=0.0)

            state = RSANState(bsz, self.frontend, feat, profile_feedback=self.profile_feedback)
            chunks = []
            windows = [] if return_windows else None

            for blk_idx, start in enumerate(range(0, count, step)):
                valid = min(step, count - start)
                if not self.training or (blk_idx > 0 and blk_idx % self.bptt_blocks == 0):
                    state.detach_()
                mix_win = padded[..., start : start + 32]
                out_32 = self.run_rsan_block(mix_win, state)  # [B, 3, 128, 32]
                if return_windows:
                    windows.append(out_32)
                new_16 = out_32[..., hist : hist + step]
                chunks.append(new_16[..., :valid])

                fed_16 = new_16 if self.training else new_16.detach()
                if use_shuffle and (blk_idx == 0 or realign_all_blocks):
                    # Căn mặt nạ tự dự đoán sang đúng thứ tự `self_shuffle_order` trước khi đưa vào
                    # `state` của khối kế tiếp (giữ nguyên BPTT qua `.gather()` trong cửa sổ `bptt_blocks`
                    # và ngăn hiện tượng trôi trạng thái làm lệch nhãn `fixed_order_sequence_loss` ở khối 2..K-1).
                    gather_idx = _match_self_order_3spk(
                        new_16,
                        mix_mag_pad[..., start : start + step],
                        src_mag_pad[..., start : start + step],
                        self_shuffle_order,
                    )
                    if blk_idx == 0:
                        state.update(mix_win, fed_16)
                        state.reorder_(gather_idx)
                    else:
                        fed_aligned = fed_16.gather(
                            1, gather_idx[:, :, None, None].expand_as(fed_16)
                        )
                        state.update(mix_win, fed_aligned)
                else:
                    state.update(mix_win, fed_16)

            masks = torch.cat(chunks, dim=-1)
            full_masks = F.pad(masks, (0, 0, 0, 1))
            est = synthesize(spec.unsqueeze(1) * full_masks, wav.shape[-1], self.frontend)

        if return_windows:
            return est, None, masks, torch.stack(windows, dim=1)
        return est, None, masks

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.export_k210:
            return self.forward_mask_core(input)
        return self.forward_with_details(input)[0]

    def get_model_args(self) -> Dict:
        return {
            "input_dim": self.input_dim,
            "n_srcs": self.n_srcs,
            "n_fft": self.n_fft,
            "stride": self.stride,
            "window": self.window_name,
            "channels": list(self.core.channels),
            "mid_channels": list(self.core.mid_channels),
            "bottleneck_ch": self.core.bottleneck_ch,
            "bottleneck_blocks": self.core.bottleneck_blocks,
            "profile_feedback": self.profile_feedback,
            "bptt_blocks": self.bptt_blocks,
            "mix_clip_max": self.mix_clip_max,
            "qat_enabled": self.qat_enabled,
            "sample_rate": self._sample_rate,
            "frontend": self.frontend.to_dict(),
        }


# ==============================================================================
# PHƯƠNG ÁN A2: Hybrid Encoder `.kmodel` + C Causal Attention/GRU (`16x4`) + Decoder `.kmodel`
# ==============================================================================
class KPUHybridEncoder(nn.Module):
    """Encoder `.kmodel` (`[B, 1, 128, 32] -> [B, latent_ch, 16, 4]`, 100% `KPUConv2D`)."""

    def __init__(
        self,
        in_channels: int = 1,
        channels: Sequence[int] = (16, 32, 48),
        mid_channels: Sequence[int] = (12, 16, 24),
        latent_ch: int = 48,
    ):
        super().__init__()
        c1, c2, c3 = (int(c) for c in channels)
        m1, m2, m3 = (int(m) for m in mid_channels)
        self.in_channels = int(in_channels)
        self.channels = (c1, c2, c3)
        self.mid_channels = (m1, m2, m3)
        self.latent_ch = int(latent_ch)

        self.enc1 = KPUResidualUBlock(self.in_channels, m1, c1, depth=3)
        self.pool1 = QATConvBNReLU6(c1, c1, kernel_size=3, stride=2, groups=c1, act=True)

        self.enc2 = KPUResidualUBlock(c1, m2, c2, depth=3)
        self.pool2 = QATConvBNReLU6(c2, c2, kernel_size=3, stride=2, groups=c2, act=True)

        self.enc3 = KPUResidualUBlock(c2, m3, c3, depth=2)
        self.pool3 = QATConvBNReLU6(c3, c3, kernel_size=3, stride=2, groups=c3, act=True)

        self.proj = QATConvBNReLU6(c3, self.latent_ch, kernel_size=3, act=True)

    def set_qat(self, enabled: bool) -> None:
        flag = bool(enabled)
        for mod in self.modules():
            if isinstance(mod, (QATConvBNReLU6, KPUClamp01)):
                mod.qat_active = flag

    def set_export_k210(self, export_mode: bool = True) -> None:
        flag = bool(export_mode)
        for mod in self.modules():
            if isinstance(mod, (QATConvBNReLU6, KPUClamp01)):
                mod.export_mode = flag

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.pool1(self.enc1(x))
        e2 = self.pool2(self.enc2(e1))
        e3 = self.pool3(self.enc3(e2))
        return self.proj(e3)


class CausalBottleneckAttnGRU(nn.Module):
    """Tầng tuần tự nhân quả tại cổ chai `[B, D=48, F'=16, T'=4]` chạy bằng C FPU trên RISC-V 400 MHz.

    Gồm 2 bước tường minh để khớp số học 1-1 với `sep_core.c`:
    1. Intra-Frame Cross-Frequency 4-Head Self-Attention trên `16` dải tần con (`F'=16`).
    2. Continuous-State Causal GRU theo trục thời gian `t' = 0, 1, 2, 3`, lưu trạng thái sau `t' = 1`
       (đúng ranh giới khung thứ `16` đầu cửa sổ kế tiếp) để chuỗi thời gian liên tục tuyệt đối.
    """

    def __init__(
        self,
        latent_ch: int = 48,
        freq_subbands: int = 16,
        n_heads: int = 4,
        gru_hidden: int = 128,
        guidance_ch: int = 3,
    ):
        super().__init__()
        if latent_ch % n_heads != 0:
            raise ValueError(f"latent_ch ({latent_ch}) must be divisible by n_heads ({n_heads})")
        self.latent_ch = int(latent_ch)
        self.freq_subbands = int(freq_subbands)
        self.n_heads = int(n_heads)
        self.head_dim = self.latent_ch // self.n_heads
        self.gru_hidden = int(gru_hidden)
        self.guidance_ch = int(guidance_ch)
        flat_dim = self.freq_subbands * self.latent_ch

        self.ln_freq = nn.LayerNorm(self.latent_ch, eps=1e-5)
        self.q_proj = nn.Linear(self.latent_ch, self.latent_ch, bias=True)
        self.k_proj = nn.Linear(self.latent_ch, self.latent_ch, bias=True)
        self.v_proj = nn.Linear(self.latent_ch, self.latent_ch, bias=True)
        self.o_proj = nn.Linear(self.latent_ch, self.latent_ch, bias=True)

        self.ln_time = nn.LayerNorm(flat_dim, eps=1e-5)
        self.time_in = nn.Linear(flat_dim, self.gru_hidden, bias=True)
        self.gru_cell = nn.GRUCell(self.gru_hidden, self.gru_hidden)
        self.time_out = nn.Linear(self.gru_hidden, flat_dim, bias=True)
        self.guide_proj = nn.Linear(self.latent_ch, self.guidance_ch, bias=True)

    def forward(
        self,
        z: torch.Tensor,
        h_state: Optional[torch.Tensor] = None,
        save_step_idx: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """`z` `[B, D, F'=16, T'=4]` -> `(guidance [B, Cg, 16, 4], h_next [B, H])`."""
        bsz, dim, f_sub, t_sub = z.shape
        if (dim, f_sub) != (self.latent_ch, self.freq_subbands):
            raise ValueError(f"Expected [B, {self.latent_ch}, {self.freq_subbands}, T'], got {tuple(z.shape)}")

        x = z.permute(0, 3, 2, 1).contiguous()  # [B, T', F', D]
        x_ln = self.ln_freq(x)
        q = self.q_proj(x_ln).view(bsz, t_sub, f_sub, self.n_heads, self.head_dim).transpose(2, 3)
        k = self.k_proj(x_ln).view(bsz, t_sub, f_sub, self.n_heads, self.head_dim).transpose(2, 3)
        v = self.v_proj(x_ln).view(bsz, t_sub, f_sub, self.n_heads, self.head_dim).transpose(2, 3)

        scale = 1.0 / math.sqrt(float(self.head_dim))
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale  # [B, T', H, F', F']
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).transpose(2, 3).contiguous().view(bsz, t_sub, f_sub, dim)
        u = x + self.o_proj(ctx)  # [B, T', F', D]

        u_flat = u.view(bsz, t_sub, f_sub * dim)
        g_in = self.time_in(self.ln_time(u_flat))  # [B, T', H_gru]

        h = z.new_zeros(bsz, self.gru_hidden) if h_state is None else h_state
        h_steps = []
        h_next = h
        for t in range(t_sub):
            h = self.gru_cell(g_in[:, t], h)
            h_steps.append(h)
            if t == save_step_idx:
                h_next = h
        h_seq = torch.stack(h_steps, dim=1)  # [B, T', H_gru]

        v_sub = u + self.time_out(h_seq).view(bsz, t_sub, f_sub, dim)
        guidance = torch.sigmoid(self.guide_proj(v_sub))  # [B, T', F', Cg]
        return guidance.permute(0, 3, 2, 1).contiguous(), h_next

    def forward_sequence(
        self,
        z_seq: torch.Tensor,
        h_state: Optional[torch.Tensor] = None,
        save_step_idx: int = 1,
        bptt_blocks: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Chạy chuỗi `K` khối cổ chai `[B, K, D=48, F'=16, T'=4]` khớp số học 1-1 với `forward` từng khối.

        Vector hóa toàn bộ Self-Attention `16x16` và phép chiếu tuyến tính trên `B * K` cửa sổ, chỉ lặp
        nhân quả qua `GRUCell` dọc `k = 0..K-1, t = 0..3` (lưu trạng thái liên khối sau `t = save_step_idx`).
        Trả về `(guidance_seq [B, K, Cg, 16, 4], logits_seq [B, K, Cg, 16, 4], h_next [B, H])`.
        """
        if z_seq.ndim != 5:
            raise ValueError(f"Expected 5D [B, K, D, F', T'], got {tuple(z_seq.shape)}")
        bsz, n_blocks, dim, f_sub, t_sub = z_seq.shape
        if (dim, f_sub) != (self.latent_ch, self.freq_subbands):
            raise ValueError(
                f"Expected [B, K, {self.latent_ch}, {self.freq_subbands}, T'], got {tuple(z_seq.shape)}"
            )

        bk = bsz * n_blocks
        x = z_seq.reshape(bk, dim, f_sub, t_sub).permute(0, 3, 2, 1).contiguous()  # [B*K, T', F', D]
        x_ln = self.ln_freq(x)
        q = self.q_proj(x_ln).view(bk, t_sub, f_sub, self.n_heads, self.head_dim).transpose(2, 3)
        k = self.k_proj(x_ln).view(bk, t_sub, f_sub, self.n_heads, self.head_dim).transpose(2, 3)
        v = self.v_proj(x_ln).view(bk, t_sub, f_sub, self.n_heads, self.head_dim).transpose(2, 3)

        scale = 1.0 / math.sqrt(float(self.head_dim))
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).transpose(2, 3).contiguous().view(bk, t_sub, f_sub, dim)
        u = x + self.o_proj(ctx)  # [B*K, T', F', D]

        u_flat = u.view(bk, t_sub, f_sub * dim)
        g_in_seq = self.time_in(self.ln_time(u_flat)).view(bsz, n_blocks, t_sub, self.gru_hidden)

        h = z_seq.new_zeros(bsz, self.gru_hidden) if h_state is None else h_state
        h_blocks = []
        for k_idx in range(n_blocks):
            if bptt_blocks > 0 and k_idx > 0 and (k_idx % bptt_blocks == 0):
                h = h.detach()
            h_cur = h
            steps_k = []
            for t in range(t_sub):
                h_cur = self.gru_cell(g_in_seq[:, k_idx, t], h_cur)
                steps_k.append(h_cur)
                if t == save_step_idx:
                    h = h_cur
            h_blocks.append(torch.stack(steps_k, dim=1))
        h_all = torch.stack(h_blocks, dim=1).reshape(bk, t_sub, self.gru_hidden)

        v_sub = u + self.time_out(h_all).view(bk, t_sub, f_sub, dim)
        logits = self.guide_proj(v_sub)  # [B*K, T', F', Cg]
        logits_seq = logits.permute(0, 3, 2, 1).contiguous().view(bsz, n_blocks, self.guidance_ch, f_sub, t_sub)
        guidance_seq = torch.sigmoid(logits_seq)
        return guidance_seq, logits_seq, h

    SEP_HYBRID_WEIGHT_KEYS = (
        "ln_freq.weight",
        "ln_freq.bias",
        "q_proj.weight",
        "q_proj.bias",
        "k_proj.weight",
        "k_proj.bias",
        "v_proj.weight",
        "v_proj.bias",
        "o_proj.weight",
        "o_proj.bias",
        "ln_time.weight",
        "ln_time.bias",
        "time_in.weight",
        "time_in.bias",
        "gru_cell.weight_ih",
        "gru_cell.bias_ih",
        "gru_cell.weight_hh",
        "gru_cell.bias_hh",
        "time_out.weight",
        "time_out.bias",
        "guide_proj.weight",
        "guide_proj.bias",
    )

    def export_c_weights_dict(self) -> Dict[str, torch.Tensor]:
        """Trích xuất toàn bộ trọng số float32 theo đúng thứ tự mảng C99 trong `sep_core.c`."""
        return {k: v.detach().cpu().float() for k, v in self.state_dict().items()}

    def export_c_weights_flat(self) -> torch.Tensor:
        """Trả về vector 1D float32 khớp byte-for-byte với `sep_hybrid_weights_t` trong `sep_core.h`."""
        sd = self.export_c_weights_dict()
        return torch.cat([sd[k].reshape(-1) for k in self.SEP_HYBRID_WEIGHT_KEYS], dim=0).contiguous()


class K210HybridAttnStreamNet(BaseModel):
    """Phương án A2: Encoder `.kmodel` + C FPU Causal Attention/GRU tại `16x4` + Decoder `.kmodel`."""

    def __init__(
        self,
        input_dim: int = 129,
        n_srcs: int = 3,
        n_fft: int = 256,
        stride: int = 128,
        window: str = "hann",
        enc_channels: Sequence[int] = (16, 32, 48),
        enc_mid_channels: Sequence[int] = (12, 16, 24),
        latent_ch: int = 48,
        n_heads: int = 4,
        gru_hidden: int = 128,
        guidance_ch: int = 3,
        dec_in_channels: int = 4,
        dec_channels: Sequence[int] = (16, 32, 48),
        dec_mid_channels: Sequence[int] = (12, 16, 24),
        dec_bottleneck_ch: int = 64,
        dec_bottleneck_blocks: int = 4,
        bptt_blocks: int = 0,
        mix_clip_max: float = DEFAULT_MIX_CLIP_MAX,
        qat_enabled: bool = True,
        sample_rate: int = 8000,
        frontend: Optional[Dict] = None,
        eps: float = 1e-5,
        **kwargs,
    ):
        super().__init__(sample_rate=sample_rate)
        if (sample_rate, n_fft, stride, n_srcs, window) != (8000, 256, 128, 3, "hann"):
            raise ValueError("K210HybridAttnStreamNet requires 8 kHz, FFT256/hop128, Hann, 3 sources")
        self.input_dim = int(input_dim)
        self.in_channels = 1
        self.n_srcs = 3
        self.n_fft = 256
        self.stride = 128
        self.n_freqs = 129
        self.n_freqs_net = 128
        self.window_name = "hann"
        self.eps = float(eps)
        self.latent_ch = int(latent_ch)
        self.n_heads = int(n_heads)
        self.gru_hidden = int(gru_hidden)
        self.guidance_ch = int(guidance_ch)
        self.dec_in_channels = int(dec_in_channels)
        self.bptt_blocks = max(0, int(bptt_blocks))
        self.mix_clip_max = float(mix_clip_max)
        self.qat_enabled = bool(qat_enabled)
        self.export_k210: bool = False
        self.export_part: str = "encoder"
        self.frontend = FrontendConfig(**(frontend or {}))

        if self.guidance_ch != 3:
            raise ValueError("K210HybridAttnStreamNet requires guidance_ch=3 (1 soft gate per speaker)")
        if self.dec_in_channels not in (3, 4):
            raise ValueError("dec_in_channels must be 4 ([Mix, G0, G1, G2] for C firmware) or 3")
        self.encoder = KPUHybridEncoder(
            in_channels=1,
            channels=enc_channels,
            mid_channels=enc_mid_channels,
            latent_ch=self.latent_ch,
        )
        self.seq_bottleneck = CausalBottleneckAttnGRU(
            latent_ch=self.latent_ch,
            freq_subbands=16,
            n_heads=self.n_heads,
            gru_hidden=self.gru_hidden,
            guidance_ch=self.guidance_ch,
        )
        self.decoder = KPUCleanUNetCore(
            in_channels=self.dec_in_channels,
            out_channels=3,
            channels=dec_channels,
            mid_channels=dec_mid_channels,
            bottleneck_ch=dec_bottleneck_ch,
            bottleneck_blocks=dec_bottleneck_blocks,
            init_head_bias=0.10,
        )
        self.set_qat(self.qat_enabled)

    @property
    def num_spk(self) -> int:
        return self.n_srcs

    def set_qat(self, enabled: bool) -> None:
        self.qat_enabled = bool(enabled)
        self.encoder.set_qat(self.qat_enabled)
        self.decoder.set_qat(self.qat_enabled)

    def set_export_k210(self, export_mode: bool = True, part: str = "encoder") -> None:
        self.export_k210 = bool(export_mode)
        self.export_part = str(part)
        self.encoder.set_export_k210(self.export_k210)
        self.decoder.set_export_k210(self.export_k210)

    def pack_decoder_input(self, mix_win: torch.Tensor, guidance: torch.Tensor) -> torch.Tensor:
        """Đóng gói đầu vào cho `KPUHybridDecoder`:
        - Mặc định `dec_in_channels == 4`: ghép tách biệt `[Mix_norm, Guide_0, Guide_1, Guide_2]`
          (`[B, 4, 128, 32]`) qua `kpu_upload` đa kênh của `kendryte-standalone-sdk`, giữ nguyên 100%
          chi tiết hài âm 128 bin của `Mix_norm` và tính trực giao của 3 kênh định hướng người nói.
        - Dự phòng `dec_in_channels == 3`: trộn `0.5 * Mix_norm + 0.5 * Guide_c`.
        """
        guide_up = F.interpolate(guidance, scale_factor=8, mode="nearest").clamp(0.0, 1.0)
        if self.dec_in_channels == 4:
            dec_in = torch.cat([mix_win.clamp(0.0, 1.0), guide_up], dim=1)
        else:
            dec_in = (0.5 * mix_win + 0.5 * guide_up).clamp(0.0, 1.0)
        if self.qat_enabled and not self.export_k210:
            dec_q = torch.round(dec_in * 255.0) / 255.0
            dec_in = dec_in + (dec_q - dec_in).detach()
        return dec_in

    def run_hybrid_block(
        self,
        mix_win: torch.Tensor,
        h_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Chạy 1 khối 32 khung: Encoder KPU -> C Attn/GRU (`16x4`) -> Upsample `8x8` + Mix -> Decoder KPU."""
        z_enc = self.encoder(mix_win)  # [B, latent_ch, 16, 4]
        guidance, h_next = self.seq_bottleneck(z_enc, h_state=h_state, save_step_idx=1)
        dec_in = self.pack_decoder_input(mix_win, guidance)  # [B, 3, 128, 32]
        out_32 = self.decoder(dec_in)  # [B, 3, 128, 32]
        return out_32, h_next

    def compute_stft_feature(self, wav: torch.Tensor):
        with torch.autocast(device_type=wav.device.type, enabled=False):
            spec = analyze(wav.float(), self.frontend)
            return spec, spec.abs(), normalize_mix_01(spec, self.frontend, self.mix_clip_max)

    def forward_with_details(
        self,
        wav: torch.Tensor,
        return_windows: bool = False,
        return_guidance_logits: bool = False,
        **kwargs,
    ):
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        if wav.ndim != 2 or wav.shape[-1] == 0:
            raise ValueError("Expected nonempty mono PCM [batch, samples]")

        with torch.autocast(device_type=wav.device.type, enabled=False):
            spec = analyze(wav.float(), self.frontend)
            feat = normalize_mix_01(spec, self.frontend, self.mix_clip_max)
            bsz, _, _, count = feat.shape
            hist = self.frontend.history_frames
            step = self.frontend.new_frames
            padded = F.pad(feat, (hist, (-count) % step), value=0.0)

            # Cắt toàn bộ `K` cửa sổ 32 khung một lượt (`[B, K, 1, 128, 32]`), chạy Encoder & Decoder
            # theo lô `B * K` để tăng tốc 5-8x trên A100 khi train chuỗi hội thoại dài 12-16s mà vẫn
            # khớp số học 1-1 với `run_hybrid_block` tuần tự trong chế độ suy luận.
            mix_wins = padded.unfold(-1, hist + step, step).permute(0, 3, 1, 2, 4).contiguous()
            n_blocks = mix_wins.shape[1]
            bk = bsz * n_blocks
            mix_flat = mix_wins.view(bk, 1, 128, hist + step)

            z_seq = self.encoder(mix_flat).view(bsz, n_blocks, self.latent_ch, 16, 4)
            guidance_seq, logits_seq, _ = self.seq_bottleneck.forward_sequence(
                z_seq,
                h_state=None,
                save_step_idx=1,
                bptt_blocks=self.bptt_blocks if self.training else 0,
            )
            dec_in_flat = self.pack_decoder_input(
                mix_flat,
                guidance_seq.view(bk, self.guidance_ch, 16, 4),
            )
            out_all = self.decoder(dec_in_flat).view(bsz, n_blocks, 3, 128, hist + step)

            masks = (
                out_all[..., hist : hist + step]
                .permute(0, 2, 3, 1, 4)
                .reshape(bsz, 3, 128, n_blocks * step)[..., :count]
            )
            full_masks = F.pad(masks, (0, 0, 0, 1))
            est = synthesize(spec.unsqueeze(1) * full_masks, wav.shape[-1], self.frontend)

        aux = logits_seq if return_guidance_logits else None
        if return_windows:
            return est, aux, masks, out_all
        return est, aux, masks

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.export_k210:
            if self.export_part == "decoder":
                return self.decoder(input)
            return self.encoder(input)
        return self.forward_with_details(input)[0]

    def get_model_args(self) -> Dict:
        return {
            "input_dim": self.input_dim,
            "n_srcs": self.n_srcs,
            "n_fft": self.n_fft,
            "stride": self.stride,
            "window": self.window_name,
            "enc_channels": list(self.encoder.channels),
            "enc_mid_channels": list(self.encoder.mid_channels),
            "latent_ch": self.latent_ch,
            "n_heads": self.n_heads,
            "gru_hidden": self.gru_hidden,
            "guidance_ch": self.guidance_ch,
            "dec_in_channels": self.dec_in_channels,
            "dec_channels": list(self.decoder.channels),
            "dec_mid_channels": list(self.decoder.mid_channels),
            "dec_bottleneck_ch": self.decoder.bottleneck_ch,
            "dec_bottleneck_blocks": self.decoder.bottleneck_blocks,
            "mix_clip_max": self.mix_clip_max,
            "qat_enabled": self.qat_enabled,
            "sample_rate": self._sample_rate,
            "frontend": self.frontend.to_dict(),
        }


# ==============================================================================
# PHƯƠNG ÁN A3: Mở rộng cửa sổ CSS chuẩn (`T=64` hoặc `96`) + Viterbi/VAD-Lock
# ==============================================================================
class K210CSSWideNet(BaseModel):
    """Phương án A3: Cửa sổ CSS mở rộng (`T=64` khung = `1.024s`, chồng lấp `768ms`) thuần CNN 1 `.kmodel`."""

    def __init__(
        self,
        input_dim: int = 129,
        n_srcs: int = 3,
        n_fft: int = 256,
        stride: int = 128,
        window: str = "hann",
        channels: Sequence[int] = (16, 32, 48),
        mid_channels: Sequence[int] = (12, 16, 24),
        bottleneck_ch: int = 64,
        bottleneck_blocks: int = 6,
        skip1_ch: int = 4,
        skip2_ch: int = 8,
        history_frames: int = 48,
        new_frames: int = 16,
        use_viterbi_infer: bool = False,
        mix_clip_max: float = DEFAULT_MIX_CLIP_MAX,
        qat_enabled: bool = True,
        sample_rate: int = 8000,
        frontend: Optional[Dict] = None,
        eps: float = 1e-5,
        **kwargs,
    ):
        super().__init__(sample_rate=sample_rate)
        if (sample_rate, n_fft, stride, n_srcs, window) != (8000, 256, 128, 3, "hann"):
            raise ValueError("K210CSSWideNet requires 8 kHz, FFT256/hop128, Hann, 3 sources")
        fe_kwargs = dict(frontend or {})
        fe_kwargs.setdefault("history_frames", int(history_frames))
        fe_kwargs.setdefault("new_frames", int(new_frames))
        self.frontend = WideFrontendConfig(**fe_kwargs)

        self.input_dim = int(input_dim)
        self.in_channels = 3
        self.n_srcs = 3
        self.n_fft = 256
        self.stride = 128
        self.n_freqs = 129
        self.n_freqs_net = 128
        self.window_name = "hann"
        self.eps = float(eps)
        self.use_viterbi_infer = bool(use_viterbi_infer)
        self.mix_clip_max = float(mix_clip_max)
        self.qat_enabled = bool(qat_enabled)
        self.export_k210: bool = False

        self.core = KPUCleanUNetCore(
            in_channels=3,
            out_channels=3,
            channels=channels,
            mid_channels=mid_channels,
            bottleneck_ch=bottleneck_ch,
            bottleneck_blocks=bottleneck_blocks,
            skip1_ch=skip1_ch,
            skip2_ch=skip2_ch,
            init_head_bias=0.10,
        )
        self.set_qat(self.qat_enabled)

    @property
    def num_spk(self) -> int:
        return self.n_srcs

    @property
    def window_frames(self) -> int:
        return self.frontend.window_frames

    def set_qat(self, enabled: bool) -> None:
        self.qat_enabled = bool(enabled)
        self.core.set_qat(self.qat_enabled)

    def set_export_k210(self, export_mode: bool = True) -> None:
        self.export_k210 = bool(export_mode)
        self.core.set_export_k210(self.export_k210)

    def forward_mask_core(self, feat_2d: torch.Tensor) -> torch.Tensor:
        return self.core(feat_2d)

    def _pack_multiscale_mix(self, mix_1ch: torch.Tensor) -> torch.Tensor:
        """Tận dụng đủ 3 kênh `[3, 128, T_W]` đối xứng theo thời gian (không dùng phản hồi lệch nửa):
        `[mix_norm, mix_norm^0.5, mix_norm^2]` đều nằm trong `[0, 1]`, làm giàu độ tương phản phổ yếu/mạnh.
        """
        c0 = mix_1ch.clamp(0.0, 1.0)
        c1 = torch.sqrt(c0 + 1e-8).clamp(0.0, 1.0)
        c2 = (c0 * c0).clamp(0.0, 1.0)
        return torch.cat([c0, c1, c2], dim=1)

    def compute_stft_feature(self, wav: torch.Tensor):
        with torch.autocast(device_type=wav.device.type, enabled=False):
            spec = analyze(wav.float(), self.frontend)
            feat1 = normalize_mix_01(spec, self.frontend, self.mix_clip_max)
            return spec, spec.abs(), self._pack_multiscale_mix(feat1)

    def forward_with_details(
        self,
        wav: torch.Tensor,
        return_windows: bool = False,
        apply_viterbi_lock: Optional[bool] = None,
        **kwargs,
    ):
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        if wav.ndim != 2 or wav.shape[-1] == 0:
            raise ValueError("Expected nonempty mono PCM [batch, samples]")

        use_lock = self.use_viterbi_infer if apply_viterbi_lock is None else bool(apply_viterbi_lock)

        with torch.autocast(device_type=wav.device.type, enabled=False):
            spec = analyze(wav.float(), self.frontend)
            feat1 = normalize_mix_01(spec, self.frontend, self.mix_clip_max)
            bsz, _, _, count = feat1.shape
            hist = self.frontend.history_frames
            step = self.frontend.new_frames
            win_t = self.frontend.window_frames
            padded = F.pad(feat1, (hist, (-count) % step), value=0.0)

            windows = []
            chunks = []
            for start in range(0, count, step):
                valid = min(step, count - start)
                win_1ch = padded[..., start : start + win_t]
                inp_3ch = self._pack_multiscale_mix(win_1ch)
                out_w = self.forward_mask_core(inp_3ch)  # [B, 3, 128, T_W]
                windows.append(out_w)
                chunks.append(out_w[..., hist : hist + valid])

            win_stack = torch.stack(windows, dim=1)  # [B, K, 3, 128, T_W]
            if use_lock and not self.training:
                from k210_streaming.pipeline import viterbi_vad_anchor_align_masks

                masks = torch.stack(
                    [
                        viterbi_vad_anchor_align_masks(
                            win_stack[b].detach(), spec[b].detach(), self.frontend
                        )[0]
                        for b in range(bsz)
                    ],
                    dim=0,
                ).to(spec.real.dtype)
            else:
                masks = torch.cat(chunks, dim=-1)

            full_masks = F.pad(masks, (0, 0, 0, 1))
            est = synthesize(spec.unsqueeze(1) * full_masks, wav.shape[-1], self.frontend)

        if return_windows:
            return est, None, masks, win_stack
        return est, None, masks

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.export_k210:
            return self.forward_mask_core(input)
        return self.forward_with_details(input)[0]

    def get_model_args(self) -> Dict:
        return {
            "input_dim": self.input_dim,
            "n_srcs": self.n_srcs,
            "n_fft": self.n_fft,
            "stride": self.stride,
            "window": self.window_name,
            "channels": list(self.core.channels),
            "mid_channels": list(self.core.mid_channels),
            "bottleneck_ch": self.core.bottleneck_ch,
            "bottleneck_blocks": self.core.bottleneck_blocks,
            "skip1_ch": self.core.skip1_ch,
            "skip2_ch": self.core.skip2_ch,
            "history_frames": self.frontend.history_frames,
            "new_frames": self.frontend.new_frames,
            "use_viterbi_infer": self.use_viterbi_infer,
            "mix_clip_max": self.mix_clip_max,
            "qat_enabled": self.qat_enabled,
            "sample_rate": self._sample_rate,
            "frontend": self.frontend.to_dict(),
        }
