"""Block student K210U2StreamNet với hợp đồng âm thanh nhân quả tường minh & tham chiếu bài báo.

Nền tảng kiến trúc & kỹ thuật cho nâng cấp phần cứng/train lại trong tương lai:
1. Backbone U²-Net RSU + SuDoRM-RF + TDANet Bottleneck (100% K210 KPU Ops):
   - Qin et al. (Pattern Recognition 2020, arXiv:2005.09007): Residual U-block (RSU) đa tỷ lệ.
   - Tzinis et al. (IEEE MLSP 2020, arXiv:2007.06833): SuDoRM-RF U-Conv downsampling/upsampling.
   - Li et al. (ICLR 2023, arXiv:2205.14901): TDANet Top-Down Attention Sigmoid Gate.
   - Jacob et al. (CVPR 2018, arXiv:1712.05877): INT8 Quantization-Aware Training (QAT STE).
2. Streaming CSS Contract (16 khung lịch sử + 16 khung mới = T32 @ 8 kHz):
   - Yoshioka et al. (Microsoft Research, ICASSP 2019, arXiv:1904.06478): Cửa sổ trượt 50%
     overlap và chỉ trích xuất 16 khung mới phía sau `[16:32]` khi tổng hợp WOLA tuyến tính.
3. Nâng cấp Tự hồi quy 3 kênh RGB cho thế hệ tiếp theo (Autoregressive Mask Conditioning):
   - Zhang et al. (Interspeech 2021, arXiv:2110.14838 — Recurrent Selective Attention):
     Khi nạp K210 qua ảnh RGB `[3, 128, 32]` (hoặc đổi sang NPU mạnh hơn), tận dụng 2 kênh G, B
     đang bỏ trống (`[Mix, Mix, Mix]` cũ) thành `[Mix, Prev_Mask1(0:16)|0, Prev_Mask2(0:16)|0]`.
     Bằng cách chỉ thay đổi `in_ch` đầu vào của `enc1` hoặc bật `autoregressive_rgb=True` khi train
     lại trên A100, mạng tự nhìn thấy danh tính kênh của 16 khung cũ để nối liền mạch sang `[16:32]`
     với **0 byte SRAM tăng thêm** và không cần `Speaker Enrollment`.
4. Ràng buộc RTF < 1.0 trên chip độc lập (AGENTS.md):
   - Bản hiện tại (`372,163` params) mất `486 ms` trên KPU cho mỗi `256 ms` âm thanh (`RTF=1.90x`).
     Lần kiến trúc lại tiếp theo nên giảm số kênh / độ sâu khối RSU (~2.5x MACs) để đạt
     `KPU.forward <= 180-220 ms / 256 ms` (`RTF < 1.0`).
"""
import torch

from .k210_u2net import K210U2SepNet
from k210_streaming.frontend import FrontendConfig, analyze, features
from k210_streaming.pipeline import separate_blocks


class K210U2StreamNet(K210U2SepNet):
    def __init__(self, frontend=None, autoregressive_rgb: bool = False,
                 profile_feedback: bool = False, **kwargs):
        self.autoregressive_rgb = bool(autoregressive_rgb)
        # Nửa phải [16:32] của kênh G/B mang hồ sơ giọng dài hạn thay vì 0 (xem FeedbackState).
        self.profile_feedback = bool(profile_feedback)
        if self.profile_feedback and not self.autoregressive_rgb:
            raise ValueError('profile_feedback requires autoregressive_rgb')
        in_ch = 3 if self.autoregressive_rgb else int(kwargs.pop("in_channels", 1))
        super().__init__(in_channels=in_ch, **kwargs)
        self.frontend = FrontendConfig(**(frontend or {}))
        if (self._sample_rate, self.n_fft, self.stride, self.n_srcs, self.window_name) != (8000, 256, 128, 3, 'hann'):
            raise ValueError('Streaming contract requires 8 kHz, FFT256/hop128, Hann, three sources')

    def compute_stft_feature(self, wav):
        # Used by calibration as well as training; wav is physical PCM, not std-normalized.
        with torch.autocast(device_type=wav.device.type, enabled=False):
            spec = analyze(wav.float(), self.frontend)
            return spec, spec.abs(), features(spec, self.frontend)

    def forward_with_details(self, wav, oracle_masks=None, oracle_prob: float = 0.0,
                             oracle_first: bool = False, return_windows: bool = False,
                             self_shuffle_src_mag=None, self_shuffle_order=None):
        # oracle_masks / oracle_prob chỉ dùng khi train (xem predict_masks_autoregressive).
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        if wav.ndim != 2 or wav.shape[-1] == 0:
            raise ValueError('Expected nonempty mono PCM [batch, samples]')
        with torch.autocast(device_type=wav.device.type, enabled=False):
            sep = separate_blocks(
                self.forward_mask_core,
                wav.float(),
                self.frontend,
                autoregressive_rgb=self.autoregressive_rgb,
                oracle_masks=oracle_masks,
                oracle_prob=oracle_prob,
                profile_feedback=self.profile_feedback,
                oracle_first=oracle_first,
                return_windows=return_windows,
                stateless_rgb=(not self.autoregressive_rgb and self.in_channels == 3),
                self_shuffle_src_mag=self_shuffle_src_mag,
                self_shuffle_order=self_shuffle_order,
            )
        if return_windows:
            est, masks, windows = sep
            return est, None, masks, windows
        est, masks = sep
        return est, None, masks

    def get_model_args(self):
        args = {**super().get_model_args(), 'sample_rate': self._sample_rate,
                'frontend': self.frontend.to_dict()}
        if self.autoregressive_rgb:
            args['autoregressive_rgb'] = True
        if self.profile_feedback:
            args['profile_feedback'] = True
        return args
