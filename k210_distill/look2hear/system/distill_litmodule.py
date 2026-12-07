"""LightningModule cho huấn luyện Chưng cất tri thức trực tuyến (Online Knowledge Distillation).

Hỗ trợ chưng cất từ mô hình Teacher ``SPMamba`` (16 kHz, 6.04M tham số) sang mô hình
Student siêu nhẹ ``K210SepUNet`` (8 kHz, ~235K tham số) trên cụm máy chủ DGX A100:

1. Teacher được giữ ngoài danh sách ``nn.Module`` con của LightningModule (lưu trong
   ``self._teacher_holder``) để:
   - Lightning không tự động bật ``.train()`` lên Teacher ở đầu mỗi epoch.
   - File checkpoint ``.ckpt`` của Student không bị phình lên bởi 6.04M tham số của Teacher.
2. Tự động hạ mẫu chống răng cưa 16 kHz -> 8 kHz trên GPU bằng ``Resampler16kTo8k``.
3. Căn chỉnh thứ tự hoán vị 3 người nói (PIT Permutation Alignment) trước khi tính
   tổ hợp 3 hàm mất mát:
   - ``hard_loss``: PIT negative SI-SNR giữa Student và nhãn gốc 8 kHz.
   - ``tea_wav_loss``: Negative SI-SNR giữa sóng âm Student và Teacher đã căn chỉnh.
   - ``tea_mag_loss``: L1 loss trên phổ ``log1p(|STFT|)`` chuẩn hoá giữa Student và Teacher.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau

from ..losses import PITLossWrapper, multisrc_neg_sisdr, pairwise_neg_sisdr
from ..models.k210_unet import Resampler16kTo8k
from .config_utils import flatten_dict
from k210_streaming.losses import sequence_pit


def load_teacher_model(ckpt_path: str, map_location: str = "cpu") -> nn.Module:
    """Nạp checkpoint Teacher SPMamba (ví dụ ``epoch=91-best.ckpt``) và đóng băng toàn bộ trọng số."""
    import look2hear.models

    try:
        ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=map_location)

    if "training_config" in ckpt and "audionet" in ckpt["training_config"]:
        t_conf = ckpt["training_config"]
        audionet_name = t_conf["audionet"]["audionet_name"]
        audionet_cfg = dict(t_conf["audionet"]["audionet_config"])
        sample_rate = t_conf.get("datamodule", {}).get("data_config", {}).get("sample_rate", 16000)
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

    teacher_cls = getattr(look2hear.models, audionet_name)
    teacher = teacher_cls(
        sample_rate=sample_rate,
        **audionet_cfg,
    )

    state_dict = ckpt.get("state_dict", ckpt)
    clean_sd = {}
    for k, v in state_dict.items():
        if k.startswith("audio_model."):
            clean_sd[k[len("audio_model.") :]] = v
        elif k.startswith("model."):
            clean_sd[k[len("model.") :]] = v
        else:
            clean_sd[k] = v

    missing, unexpected = teacher.load_state_dict(clean_sd, strict=False)
    if missing:
        raise RuntimeError(f"Checkpoint Teacher thieu tham so quan trong: {missing[:5]}")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


class DistillLightningModule(pl.LightningModule):
    """Module huấn luyện Student ``K210SepUNet`` có chưng cất từ Teacher ``SPMamba``."""

    def __init__(
        self,
        audio_model: nn.Module,
        teacher_model: Optional[nn.Module] = None,
        video_model: Optional[nn.Module] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        loss_func: Optional[Dict[str, Any]] = None,
        train_loader: Any = None,
        val_loader: Any = None,
        test_loader: Any = None,
        scheduler: Any = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.audio_model = audio_model
        self.video_model = video_model
        self.optimizer = optimizer
        self.loss_func = loss_func
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.scheduler = scheduler
        self.config = {} if config is None else config

        # Lưu Teacher trong list thường để KHÔNG đăng ký vào state_dict của Student
        self._teacher_holder = [teacher_model] if teacher_model is not None else []

        # Cấu hình tần số lấy mẫu dữ liệu gốc (16 kHz) và Student (8 kHz)
        data_cfg = self.config.get("datamodule", {}).get("data_config", {})
        self.source_sr = int(data_cfg.get("sample_rate", 16000))
        student_sr = getattr(self.audio_model, "_sample_rate", 8000)
        self.student_sr = int(student_sr)

        if self.source_sr == 16000 and self.student_sr == 8000:
            self.resampler: Optional[nn.Module] = Resampler16kTo8k()
        elif self.source_sr == self.student_sr:
            self.resampler = None
        else:
            raise ValueError(
                f"Chi ho tro (source_sr=16000, student_sr=8000) hoac bang nhau, "
                f"nhan source_sr={self.source_sr}, student_sr={self.student_sr}"
            )

        # Trọng số hàm mất mát chưng cất
        distill_cfg = self.config.get("distill", {})
        self.alpha_hard = float(distill_cfg.get("alpha_hard", 0.5))
        self.beta_tea_wav = float(distill_cfg.get("beta_tea_wav", 0.5))
        self.gamma_tea_mag = float(distill_cfg.get("gamma_tea_mag", 10.0))
        self.delta_tile_t32 = float(distill_cfg.get("delta_tile_t32", 0.5))
        self.qat_start_epoch = int(distill_cfg.get("qat_start_epoch", 5))

        # Dynamic mixing (chống overfit): trộn lại nguồn giữa các mẫu trong batch.
        # data_30h.h5: mix = s1 + s2 + s3 + noise (gain ~1.0), nên noise = mix - sum(s).
        dm_cfg = self.config.get("dynamic_mix", {}) or {}
        self.dm_enabled = bool(dm_cfg.get("enabled", False))
        self.dm_prob = float(dm_cfg.get("prob", 0.8))
        self.dm_gain_db = float(dm_cfg.get("gain_db", 3.0))
        self.sequence_cfg = self.config.get('sequence', {})
        self.sequence_enabled = bool(self.sequence_cfg.get('enabled', False))
        # Chỉ áp dụng lúc train; validation luôn chạy đúng lịch suy luận trên thiết bị.
        self.gain_augment_db = float(self.sequence_cfg.get('gain_augment_db', 0.0))
        oracle_cfg = self.sequence_cfg.get('oracle_feedback', {}) or {}
        self.oracle_prob_start = float(oracle_cfg.get('prob_start', 0.0))
        self.oracle_prob_end = float(oracle_cfg.get('prob_end', 0.0))
        self.oracle_decay_epochs = int(oracle_cfg.get('decay_epochs', 0))
        self.oracle_random_order = bool(oracle_cfg.get('random_order', False))
        raw_follow_ratio = oracle_cfg.get('follow_batch_ratio', 0.0)
        if raw_follow_ratio is None:
            raw_follow_ratio = 0.0
        if isinstance(raw_follow_ratio, bool):
            raise ValueError(f"follow_batch_ratio must be a float in [0.0, 1.0], got {raw_follow_ratio!r}")
        self.oracle_follow_batch_ratio = float(raw_follow_ratio)
        if not (0.0 <= self.oracle_follow_batch_ratio <= 1.0):
            raise ValueError(
                f"follow_batch_ratio must be in [0.0, 1.0], got {self.oracle_follow_batch_ratio}"
            )

        def _parse_nonneg_int(val: Any, name: str) -> int:
            if val is None:
                return 0
            if isinstance(val, bool):
                raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
            if isinstance(val, float):
                if not val.is_integer():
                    raise ValueError(f"{name} must be an integer, got {val!r}")
                parsed = int(val)
            elif isinstance(val, int):
                parsed = val
            else:
                raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
            if parsed < 0:
                raise ValueError(f"{name} must be >= 0, got {parsed}")
            return parsed

        self.follow_warmup_epochs = _parse_nonneg_int(
            oracle_cfg.get('follow_warmup_epochs', 0), 'follow_warmup_epochs'
        )
        self.follow_ramp_epochs = _parse_nonneg_int(
            oracle_cfg.get('follow_ramp_epochs', 0), 'follow_ramp_epochs'
        )
        self.oracle_noise_std = float(oracle_cfg.get('oracle_noise_std', 0.0))
        self.self_mask_shuffle = bool(oracle_cfg.get('self_mask_shuffle', False))
        self.supervise_full_window32 = bool(self.sequence_cfg.get('supervise_full_window32', False))
        self.window32_loss_weight = float(self.sequence_cfg.get('window32_loss_weight', 0.5))
        self.overlap_cons_weight = float(self.sequence_cfg.get('overlap_cons_weight', 0.5))
        self.worst_half_weight = float(self.sequence_cfg.get('worst_half_weight', 0.5))
        if self.sequence_enabled:
            from ..models.k210_option_a import (
                K210CSSWideNet,
                K210HybridAttnStreamNet,
                K210RSANStreamNet,
            )
            from ..models.k210_u2net_stream import K210U2StreamNet

            allowed_seq_cls = (
                K210U2StreamNet,
                K210RSANStreamNet,
                K210HybridAttnStreamNet,
                K210CSSWideNet,
            )
            if not isinstance(self.audio_model, allowed_seq_cls):
                raise ValueError(
                    "Sequence training requires K210U2StreamNet, K210RSANStreamNet, "
                    "K210HybridAttnStreamNet, or K210CSSWideNet"
                )
            if self.dm_enabled:
                raise ValueError('Disable dynamic_mix until mixture residual has been audited')

        # Bộ căn chỉnh thứ tự kênh (PIT) dùng chung cho Teacher và Student
        self.pit_aligner = PITLossWrapper(
            pairwise_neg_sisdr, pit_from="pw_mtx", threshold_byloss=False
        )

        self.default_monitor = "val_loss/dataloader_idx_0"
        self.save_hyperparameters(self.config_to_hparams(self.config))
        self.validation_step_outputs = []
        self.test_step_outputs = []

    @property
    def teacher_model(self) -> Optional[nn.Module]:
        return self._teacher_holder[0] if self._teacher_holder else None

    def _ensure_teacher_on_device(self, device: torch.device) -> Optional[nn.Module]:
        teacher = self.teacher_model
        if teacher is None:
            return None
        if next(teacher.parameters()).device != device:
            teacher.to(device)
        if teacher.training:
            teacher.eval()
        return teacher

    def _maybe_downsample(self, x: torch.Tensor) -> torch.Tensor:
        if self.resampler is None:
            return x
        return self.resampler(x)

    def _compute_norm_log_mag(self, wavs: torch.Tensor) -> torch.Tensor:
        """Tính phổ ``log1p(|STFT|)`` đã chuẩn hoá biên độ cho tensor ``[B, n_srcs, T_8k]``."""
        b, s, t = wavs.shape
        n_fft = getattr(self.audio_model, "n_fft", 256)
        hop = getattr(self.audio_model, "stride", 128)
        eps = getattr(self.audio_model, "eps", 1e-5)

        with torch.autocast(device_type=wavs.device.type, enabled=False):
            flat = wavs.float().reshape(b * s, t)
            std = flat.std(dim=-1, keepdim=True).clamp(min=eps)
            flat_norm = flat / std
            window = torch.hann_window(n_fft, device=flat.device)
            spec = torch.stft(
                flat_norm,
                n_fft=n_fft,
                hop_length=hop,
                win_length=n_fft,
                window=window,
                center=True,
                pad_mode="reflect",
                normalized=False,
                onesided=True,
                return_complex=True,
            )
            log_mag = torch.log1p(torch.abs(spec))
        return log_mag.view(b, s, log_mag.shape[-2], log_mag.shape[-1])

    def _compute_complex_stft_loss(
        self, est_wavs: torch.Tensor, tgt_wavs: torch.Tensor
    ) -> torch.Tensor:
        """Tính hàm mất mát phổ phức (Log-Magnitude + Real/Imag) đã chuẩn hoá theo biên độ nguồn thật."""
        b, s, t = est_wavs.shape
        n_fft = getattr(self.audio_model, "n_fft", 256)
        hop = getattr(self.audio_model, "stride", 128)
        eps = getattr(self.audio_model, "eps", 1e-5)

        with torch.autocast(device_type=est_wavs.device.type, enabled=False):
            est_f = est_wavs.float().reshape(b * s, t)
            tgt_f = tgt_wavs.float().reshape(b * s, t)
            est_zm = est_f - est_f.mean(dim=-1, keepdim=True)
            tgt_zm = tgt_f - tgt_f.mean(dim=-1, keepdim=True)

            # Căn chỉnh biên độ tối ưu (projection) để L1 trên Real/Imag nhất quán với SI-SNR
            dot = torch.sum(est_zm * tgt_zm, dim=-1, keepdim=True)
            est_energy = torch.sum(est_zm ** 2, dim=-1, keepdim=True).clamp(min=eps)
            scale = (dot / est_energy).detach().clamp(min=0.05, max=20.0)
            est_scaled = est_zm * scale

            tgt_std = tgt_zm.std(dim=-1, keepdim=True).clamp(min=eps)
            est_norm = est_scaled / tgt_std
            tgt_norm = tgt_zm / tgt_std

            window = torch.hann_window(n_fft, device=est_f.device)
            spec_est = torch.stft(
                est_norm, n_fft=n_fft, hop_length=hop, win_length=n_fft,
                window=window, center=True, pad_mode="reflect",
                normalized=False, onesided=True, return_complex=True,
            )
            spec_tgt = torch.stft(
                tgt_norm, n_fft=n_fft, hop_length=hop, win_length=n_fft,
                window=window, center=True, pad_mode="reflect",
                normalized=False, onesided=True, return_complex=True,
            )
            mag_loss = F.l1_loss(torch.log1p(torch.abs(spec_est)), torch.log1p(torch.abs(spec_tgt)))
            ri_loss = F.l1_loss(spec_est.real, spec_tgt.real) + F.l1_loss(spec_est.imag, spec_tgt.imag)
            return mag_loss + 0.5 * ri_loss

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        return self.audio_model(wav)

    @torch.no_grad()
    def _dynamic_mix(
        self, mixtures: torch.Tensor, sources: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Trộn lại nguồn trong batch: mỗi kênh nguồn hoán vị độc lập + gain ngẫu nhiên,
        cộng noise (mix - sum(s)) của một mẫu ngẫu nhiên. Áp dụng với xác suất ``dm_prob``."""
        bsz, n_src, _ = sources.shape
        if bsz < 2 or torch.rand(()).item() > self.dm_prob:
            return mixtures, sources
        dev = sources.device
        noise = mixtures - sources.sum(dim=1)
        new_src = torch.stack(
            [sources[torch.randperm(bsz, device=dev), i] for i in range(n_src)], dim=1
        )
        gain_db = (torch.rand(bsz, n_src, 1, device=dev) * 2 - 1) * self.dm_gain_db
        new_src = new_src * (10.0 ** (gain_db / 20.0))
        new_mix = new_src.sum(dim=1) + noise[torch.randperm(bsz, device=dev)]
        return new_mix, new_src

    def on_train_epoch_start(self) -> None:
        follow_r = self._follow_batch_ratio() if self.sequence_enabled else 0.0
        if hasattr(self.audio_model, "set_qat"):
            use_qat = self.current_epoch >= self.qat_start_epoch
            self.audio_model.set_qat(use_qat)
            print(
                f"[QAT] epoch={self.current_epoch} train_fake_quant={use_qat}"
                f" follow_batch_ratio={follow_r:.4f}",
                flush=True,
            )
            self.log("qat_active", float(use_qat), on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        if self.sequence_enabled:
            self.log(
                "follow_batch_ratio",
                float(follow_r),
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                sync_dist=True,
            )

    def training_step(self, batch, batch_nb):
        if self.sequence_enabled:
            loss = self._sequence_objective(batch, use_teacher=True)
            self.log('train_loss', loss, on_step=True, on_epoch=True, sync_dist=True)
            return {'loss': loss}
        mixtures_raw, targets_raw = batch[0], batch[1]
        if self.dm_enabled:
            mixtures_raw, targets_raw = self._dynamic_mix(mixtures_raw, targets_raw)
        teacher = self._ensure_teacher_on_device(mixtures_raw.device)

        # 1. Nếu có Teacher SPMamba (16 kHz), suy luận Teacher trên tín hiệu gốc trước khi hạ mẫu
        teacher_est_8k = None
        if teacher is not None:
            with torch.no_grad():
                teacher_est_16k = teacher(mixtures_raw)
                teacher_est_8k = self._maybe_downsample(teacher_est_16k)

        # 2. Hạ mẫu hỗn hợp và nhãn thật xuống 8 kHz cho Student K210U2SepNet / K210SepUNet
        mixtures_8k = self._maybe_downsample(mixtures_raw)
        targets_8k = self._maybe_downsample(targets_raw)

        # 3. Chạy Student trên tín hiệu 8 kHz (toàn đoạn + cửa sổ phần cứng K210 T=32 frames = 4096 mẫu)
        est_sources_8k = self(mixtures_8k)

        # 4. Tính Hard PIT Loss và lấy est_sources đã căn chỉnh theo thứ tự targets_8k
        hard_loss, stu_aligned = self.loss_func["train"](
            est_sources_8k, targets_8k, return_ests=True
        )

        # 5. Huấn luyện trực tiếp trên cửa sổ ngắn T=32 frames (4096 mẫu @ 8kHz) đúng bằng kích thước KPU K210
        tile_loss = torch.tensor(0.0, device=mixtures_8k.device)
        t_len = mixtures_8k.shape[-1]
        tile_samples = 31 * getattr(self.audio_model, "stride", 128)  # 3968 mẫu -> đúng 32 khung STFT
        if self.delta_tile_t32 > 0.0 and t_len > tile_samples:
            max_start = t_len - tile_samples
            start_idx = int(torch.randint(0, max_start, (1,), device=mixtures_8k.device).item())
            mix_tile = mixtures_8k[..., start_idx : start_idx + tile_samples]
            tgt_tile = targets_8k[..., start_idx : start_idx + tile_samples]
            est_tile = self(mix_tile)
            tile_loss, _ = self.loss_func["train"](est_tile, tgt_tile, return_ests=True)

        if teacher_est_8k is not None:
            with torch.no_grad():
                _, tea_aligned = self.pit_aligner(
                    teacher_est_8k, targets_8k, return_ests=True
                )
                tea_log_mag = self._compute_norm_log_mag(tea_aligned)

            tea_wav_loss = multisrc_neg_sisdr(stu_aligned.float(), tea_aligned.float()).mean()
            stu_log_mag = self._compute_norm_log_mag(stu_aligned)
            tea_mag_loss = F.l1_loss(stu_log_mag, tea_log_mag)
            stft_complex_loss = self._compute_complex_stft_loss(stu_aligned, tea_aligned)

            loss = (
                self.alpha_hard * hard_loss
                + self.beta_tea_wav * tea_wav_loss
                + self.gamma_tea_mag * (tea_mag_loss + 0.5 * stft_complex_loss)
                + self.delta_tile_t32 * tile_loss
            )

            self.log("train_hard_sisnr", -hard_loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True, logger=True)
            self.log("train_tea_sisnr", -tea_wav_loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True, logger=True)
            self.log("train_tile_sisnr", -tile_loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True, logger=True)
            self.log("train_mag_l1", tea_mag_loss, on_step=False, on_epoch=True, prog_bar=False, sync_dist=True, logger=True)
        else:
            stft_loss = self._compute_complex_stft_loss(stu_aligned, targets_8k)
            loss = (
                hard_loss
                + self.gamma_tea_mag * stft_loss
                + self.delta_tile_t32 * tile_loss
            )
            self.log("train_hard_sisnr", -hard_loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True, logger=True)
            self.log("train_tile_sisnr", -tile_loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True, logger=True)
            self.log("train_mag_l1", stft_loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True, logger=True)

        self.log(
            "train_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
            logger=True,
        )
        return {"loss": loss}

    def validation_step(self, batch, batch_nb, dataloader_idx=0):
        if self.sequence_enabled:
            if dataloader_idx == 1 and (self.trainer.current_epoch % 10 != 0):
                return None
            previous_qat = self.audio_model.qat_enabled
            gb_follow_loss = None
            gb_swap_rate = None
            vad_metrics = None
            self_gb_metrics = None
            rsan_metrics = None
            hybrid_sisnri = None
            from ..models.k210_option_a import K210HybridAttnStreamNet, K210RSANStreamNet
            try:
                self.audio_model.set_qat(True)
                loss = self._sequence_objective(batch, use_teacher=False)
                if dataloader_idx == 0 and isinstance(self.audio_model, K210RSANStreamNet):
                    rsan_metrics = self._eval_rsan_metrics(batch)
                elif dataloader_idx == 0 and isinstance(self.audio_model, K210HybridAttnStreamNet):
                    hybrid_sisnri = self._eval_hybrid_metrics(batch)
                elif dataloader_idx == 0 and self.supervise_full_window32:
                    vad_metrics = self._eval_vad_lock_metrics(batch)
                elif (
                    dataloader_idx == 0
                    and self.self_mask_shuffle
                    and getattr(self.audio_model, 'autoregressive_rgb', False)
                ):
                    self_gb_metrics = self._eval_self_gb_metrics(batch)
                elif (
                    dataloader_idx == 0
                    and batch_nb < 8
                    and getattr(self.audio_model, 'autoregressive_rgb', False)
                ):
                    gb_follow_loss, gb_swap_rate = self._eval_gb_follow_metrics(batch)
                self.audio_model.set_qat(False)
                float_loss = self._sequence_objective(batch, use_teacher=False)
            finally:
                self.audio_model.set_qat(previous_qat)
            metric = 'val_loss' if dataloader_idx == 0 else 'test_loss'
            self.log(metric, loss, on_epoch=True, sync_dist=True)
            self.log(metric + '_fp32', float_loss, on_epoch=True, sync_dist=True)
            self.log(metric + '_quant_gap', loss - float_loss, on_epoch=True, sync_dist=True)
            if rsan_metrics is not None:
                r_follow_loss, r_swap_rate, r_raw_db = rsan_metrics
                rsan_score = 0.5 * loss + 0.5 * r_follow_loss
                self.log('val_rsan_follow_loss', r_follow_loss, on_epoch=True, prog_bar=True, sync_dist=True)
                self.log('val_rsan_swap_rate', r_swap_rate, on_epoch=True, prog_bar=True, sync_dist=True)
                self.log('val_raw_sisnri_db', r_raw_db, on_epoch=True, prog_bar=True, sync_dist=True)
                self.log('val_rsan_score', rsan_score, on_epoch=True, prog_bar=True, sync_dist=True)
            if hybrid_sisnri is not None:
                h_raw_db, h_ora_db, h_gap_db = hybrid_sisnri
                self.log('val_raw_sisnri_db', h_raw_db, on_epoch=True, prog_bar=True, sync_dist=True)
                self.log('val_ora256_sisnri_db', h_ora_db, on_epoch=True, prog_bar=True, sync_dist=True)
                self.log('val_perm_gap_db', h_gap_db, on_epoch=True, prog_bar=True, sync_dist=True)
            if vad_metrics is not None:
                vad_loss, vad_db, raw_db, ov_acc = vad_metrics
                self.log('val_vad_lock_loss', vad_loss, on_epoch=True, prog_bar=True, sync_dist=True)
                self.log('val_vad_sisnri_db', vad_db, on_epoch=True, prog_bar=True, sync_dist=True)
                self.log('val_raw_sisnri_db', raw_db, on_epoch=True, prog_bar=True, sync_dist=True)
                self.log('val_ov_match_rate', ov_acc, on_epoch=True, prog_bar=True, sync_dist=True)
            if self_gb_metrics is not None:
                s_follow_loss, s_swap_rate = self_gb_metrics
                path_a_score = 0.5 * loss + 0.5 * s_follow_loss
                self.log('val_self_follow_loss', s_follow_loss, on_epoch=True, prog_bar=True, sync_dist=True)
                self.log('val_self_gb_swap_rate', s_swap_rate, on_epoch=True, prog_bar=True, sync_dist=True)
                self.log('val_path_a_score', path_a_score, on_epoch=True, prog_bar=True, sync_dist=True)
            if gb_follow_loss is not None and gb_swap_rate is not None:
                self.log('val_follow_loss', gb_follow_loss, on_epoch=True, prog_bar=True, sync_dist=True)
                self.log('val_gb_swap_rate', gb_swap_rate, on_epoch=True, sync_dist=True)
            if batch_nb == 0 and dataloader_idx == 0:
                extra = ""
                if rsan_metrics is not None:
                    r_follow_loss, r_swap_rate, r_raw_db = rsan_metrics
                    extra = (
                        f" val_rsan_follow={r_follow_loss.detach().item():.4f}"
                        f" val_rsan_swap={r_swap_rate.detach().item():.3f}"
                        f" val_raw_sisnri={r_raw_db.detach().item():+.2f}dB"
                    )
                elif hybrid_sisnri is not None:
                    h_raw_db, h_ora_db, h_gap_db = hybrid_sisnri
                    extra = (
                        f" val_raw_sisnri={h_raw_db.detach().item():+.2f}dB"
                        f" val_ora256={h_ora_db.detach().item():+.2f}dB"
                        f" val_perm_gap={h_gap_db.detach().item():.2f}dB"
                    )
                elif vad_metrics is not None:
                    vad_loss, vad_db, raw_db, ov_acc = vad_metrics
                    extra = (
                        f" val_vad_lock_loss={vad_loss.detach().item():.4f}"
                        f" val_vad_sisnri={vad_db.detach().item():+.2f}dB"
                        f" val_raw_sisnri={raw_db.detach().item():+.2f}dB"
                        f" val_ov_match={ov_acc.detach().item():.3f}"
                    )
                elif self_gb_metrics is not None:
                    s_follow_loss, s_swap_rate = self_gb_metrics
                    path_a_score = 0.5 * loss + 0.5 * s_follow_loss
                    extra = (
                        f" val_self_follow_loss={s_follow_loss.detach().item():.4f}"
                        f" val_self_gb_swap_rate={s_swap_rate.detach().item():.3f}"
                        f" val_path_a_score={path_a_score.detach().item():.4f}"
                    )
                elif gb_follow_loss is not None and gb_swap_rate is not None:
                    extra = (
                        f" val_follow_loss={gb_follow_loss.detach().item():.4f}"
                        f" val_gb_swap_rate={gb_swap_rate.detach().item():.3f}"
                    )
                print(f"[Validation] eval_mode={not self.audio_model.training} "
                      f"fake_quant_loss={loss.detach().item():.6f} "
                      f"fp32_loss={float_loss.detach().item():.6f}{extra}", flush=True)
            outputs = self.validation_step_outputs if dataloader_idx == 0 else self.test_step_outputs
            outputs.append(loss.detach())
            return {metric: loss}
        if dataloader_idx == 0:
            mixtures_raw, targets_raw = batch[0], batch[1]
            mixtures_8k = self._maybe_downsample(mixtures_raw)
            targets_8k = self._maybe_downsample(targets_raw)

            est_sources_8k = self(mixtures_8k)
            loss = self.loss_func["val"](est_sources_8k, targets_8k)
            self.log(
                "val_loss",
                loss,
                on_epoch=True,
                prog_bar=True,
                sync_dist=True,
                logger=True,
            )
            self.validation_step_outputs.append(loss)
            return {"val_loss": loss}

        if (self.trainer.current_epoch) % 10 == 0 and dataloader_idx == 1:
            mixtures_raw, targets_raw = batch[0], batch[1]
            mixtures_8k = self._maybe_downsample(mixtures_raw)
            targets_8k = self._maybe_downsample(targets_raw)

            est_sources_8k = self(mixtures_8k)
            tloss = self.loss_func["val"](est_sources_8k, targets_8k)
            self.log(
                "test_loss",
                tloss,
                on_epoch=True,
                prog_bar=True,
                sync_dist=True,
                logger=True,
            )
            self.test_step_outputs.append(tloss)
            return {"test_loss": tloss}

    def _gain_augment(self, mixture, sources):
        """Nhân cùng một hệ số âm lượng ngẫu nhiên (theo dB) cho hỗn hợp và các nguồn sạch."""
        if self.gain_augment_db <= 0.0:
            return mixture, sources
        bsz = mixture.shape[0]
        gain_db = (torch.rand(bsz, device=mixture.device) * 2.0 - 1.0) * self.gain_augment_db
        gain = 10.0 ** (gain_db / 20.0)
        # Không cho hỗn hợp vượt biên độ 1.0 (mức bão hòa của PCM trên thiết bị).
        peak = mixture.reshape(bsz, -1).abs().amax(dim=-1).clamp_min(1e-8)
        gain = torch.minimum(gain, 0.99 / peak).to(mixture.dtype)
        return (mixture * gain.view(bsz, *([1] * (mixture.ndim - 1))),
                sources * gain.view(bsz, *([1] * (sources.ndim - 1))))

    def _oracle_feedback_prob(self):
        """Xác suất phản hồi mặt nạ đúng, giảm tuyến tính theo epoch."""
        if self.oracle_decay_epochs <= 0:
            return self.oracle_prob_start
        progress = min(1.0, self.current_epoch / self.oracle_decay_epochs)
        return self.oracle_prob_start + (self.oracle_prob_end - self.oracle_prob_start) * progress

    def _follow_batch_ratio(self, epoch: Optional[int] = None) -> float:
        """Tỉ lệ batch huấn luyện theo thứ tự phản hồi (`follow_batch_ratio`) tại `epoch` hiện tại.

        - `epoch < follow_warmup_epochs`: trả về `0.0` để mạng học tách 3 người nói sạch bằng PIT
          trước khi bật `self_mask_shuffle` / `fixed_order_sequence_loss`.
        - `follow_ramp_epochs > 0`: tăng tuyến tính từ epoch đầu tiên sau warm-up
          (`ramp_step = epoch - follow_warmup_epochs + 1`) tới `oracle_follow_batch_ratio`.
        """
        if self.oracle_follow_batch_ratio <= 0.0:
            return 0.0
        ep = int(self.current_epoch if epoch is None else epoch)
        if ep < self.follow_warmup_epochs:
            return 0.0
        if self.follow_ramp_epochs <= 0:
            return self.oracle_follow_batch_ratio
        ramp_step = ep - self.follow_warmup_epochs + 1
        progress = min(1.0, max(0.0, float(ramp_step) / float(self.follow_ramp_epochs)))
        return self.oracle_follow_batch_ratio * progress

    @torch.no_grad()
    def _eval_gb_follow_metrics(self, batch):
        """Đo trực tiếp trên val xem các khối sau có đọc và bám theo kênh G/B hay không."""
        from k210_streaming.losses import fixed_order_sequence_loss
        from k210_streaming.pipeline import ideal_ratio_masks

        mixture = self._maybe_downsample(batch[0])
        target = self._maybe_downsample(batch[1])
        first_block = self.audio_model.frontend.new_frames * self.audio_model.frontend.hop
        ref_masks = ideal_ratio_masks(mixture, target, self.audio_model.frontend)
        swap_idx = torch.tensor([1, 0, 2], device=target.device)

        est_orig = self.audio_model.forward_with_details(
            mixture, oracle_masks=ref_masks, oracle_prob=1.0, oracle_first=True
        )[0]
        est_swap = self.audio_model.forward_with_details(
            mixture, oracle_masks=ref_masks[:, swap_idx], oracle_prob=1.0, oracle_first=True
        )[0]

        follow_orig = fixed_order_sequence_loss(
            est_orig[..., first_block:], target[..., first_block:], block_samples=first_block
        )
        follow_swap = fixed_order_sequence_loss(
            est_swap[:, swap_idx][..., first_block:], target[..., first_block:], block_samples=first_block
        )
        val_follow_loss = 0.5 * (follow_orig + follow_swap)

        tail_len = est_orig.shape[-1] - first_block
        n_blk = tail_len // first_block
        if n_blk > 0:
            bsz = est_orig.shape[0]
            end = first_block + n_blk * first_block
            a = est_orig[:, :2, first_block:end].float().reshape(bsz, 2, n_blk, first_block)
            b = est_swap[:, :2, first_block:end].float().reshape(bsz, 2, n_blk, first_block)
            a = a - a.mean(dim=-1, keepdim=True)
            b = b - b.mean(dim=-1, keepdim=True)
            a_norm = a.norm(dim=-1).clamp_min(1e-8)
            b_norm = b.norm(dim=-1).clamp_min(1e-8)
            c00 = (a[:, 0] * b[:, 0]).sum(dim=-1) / (a_norm[:, 0] * b_norm[:, 0])
            c11 = (a[:, 1] * b[:, 1]).sum(dim=-1) / (a_norm[:, 1] * b_norm[:, 1])
            c01 = (a[:, 0] * b[:, 1]).sum(dim=-1) / (a_norm[:, 0] * b_norm[:, 1])
            c10 = (a[:, 1] * b[:, 0]).sum(dim=-1) / (a_norm[:, 1] * b_norm[:, 0])
            swap_rate = ((c01 + c10) > (c00 + c11)).float().mean()
        else:
            swap_rate = est_orig.new_zeros(())
        return val_follow_loss, swap_rate

    @torch.no_grad()
    def _eval_self_gb_metrics(self, batch):
        """Đo trực tiếp G/B trên MẶT NẠ TỰ DỰ ĐOÁN (khớp 100% gb_feedback_probe.py, không dùng IRM)."""
        from k210_streaming.frontend import analyze, features
        from k210_streaming.losses import fixed_order_sequence_loss
        from k210_streaming.pipeline import FeedbackState

        mixture = self._maybe_downsample(batch[0])
        target = self._maybe_downsample(batch[1])
        cfg = self.audio_model.frontend
        first_block = cfg.new_frames * cfg.hop
        bsz, n_samples = mixture.shape

        # 1. Phép đo 1-bước hoán đổi G/B trên mặt nạ thật (y hệt gb_feedback_probe.py)
        spec = analyze(mixture.float(), cfg)
        feat = features(spec, cfg)
        count = feat.shape[-1]
        silence = -cfg.feature_mean / cfg.feature_std
        padded = F.pad(feat, (cfg.history_frames, (-count) % cfg.new_frames), value=silence)
        mag = spec.abs()[:, :cfg.freq_bins, :]
        state = FeedbackState(bsz, cfg, feat, self.audio_model.profile_feedback)
        core = self.audio_model.forward_mask_core

        swap_hits = []
        for k, start in enumerate(range(0, count, cfg.new_frames)):
            mix_win = padded[..., start:start + 32]
            rgb = state.core_input(mix_win)
            out_o = core(rgb)[..., 16:32]
            if k >= 1:
                valid = min(16, count - start)
                out_s = core(rgb[:, [0, 2, 1]])[..., 16:32]
                w = mag[:, None, :, start:start + valid]
                o_w = out_o[:, :2, :, :valid] * w
                s_w = out_s[:, :2, :, :valid] * w
                o_flat = o_w.flatten(-2)
                s_flat = s_w.flatten(-2)
                o_norm = o_flat.norm(dim=-1).clamp_min(1e-8)
                s_norm = s_flat.norm(dim=-1).clamp_min(1e-8)
                c00 = (s_flat[:, 0] * o_flat[:, 0]).sum(dim=-1) / (s_norm[:, 0] * o_norm[:, 0])
                c11 = (s_flat[:, 1] * o_flat[:, 1]).sum(dim=-1) / (s_norm[:, 1] * o_norm[:, 1])
                c01 = (s_flat[:, 0] * o_flat[:, 1]).sum(dim=-1) / (s_norm[:, 0] * o_norm[:, 1])
                c10 = (s_flat[:, 1] * o_flat[:, 0]).sum(dim=-1) / (s_norm[:, 1] * o_norm[:, 0])
                active = (o_flat[:, 0].norm(dim=-1) > 1e-3) & (o_flat[:, 1].norm(dim=-1) > 1e-3)
                if active.any():
                    swap_hits.append(((c01 + c10) > (c00 + c11))[active].float())
            state.update(mix_win, out_o.clamp(0.0, 1.0))

        swap_rate = torch.cat(swap_hits).mean() if swap_hits else mixture.new_zeros(())

        # 2. Loss khi G/B truyền chính mặt nạ tự dự đoán theo thứ tự gốc và thứ tự đảo [1, 0, 2]
        src_mag = analyze(target.float().reshape(bsz * 3, n_samples), cfg).abs().view(
            bsz, 3, -1, count
        )[:, :, :cfg.freq_bins, :]
        orig_idx = torch.tensor([0, 1, 2], device=target.device).unsqueeze(0).expand(bsz, 3)
        swap_idx = torch.tensor([1, 0, 2], device=target.device).unsqueeze(0).expand(bsz, 3)
        est_orig = self.audio_model.forward_with_details(
            mixture, oracle_prob=1.0, oracle_first=True,
            self_shuffle_src_mag=src_mag, self_shuffle_order=orig_idx,
        )[0]
        est_swap = self.audio_model.forward_with_details(
            mixture, oracle_prob=1.0, oracle_first=True,
            self_shuffle_src_mag=src_mag, self_shuffle_order=swap_idx,
        )[0]
        f_orig = fixed_order_sequence_loss(
            est_orig[..., first_block:], target[..., first_block:], block_samples=first_block
        )
        f_swap = fixed_order_sequence_loss(
            est_swap[:, [1, 0, 2]][..., first_block:], target[..., first_block:], block_samples=first_block
        )
        val_self_follow_loss = 0.5 * (f_orig + f_swap)
        return val_self_follow_loss, swap_rate

    @staticmethod
    def _batch_pit_sisnri_db(est_w: torch.Tensor, target: torch.Tensor, mixture: torch.Tensor) -> torch.Tensor:
        from itertools import permutations

        a = est_w.float() - est_w.float().mean(dim=-1, keepdim=True)
        b = target.float() - target.float().mean(dim=-1, keepdim=True)
        m = mixture.float() - mixture.float().mean(dim=-1, keepdim=True)
        b_en = (b * b).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        ae = a.unsqueeze(2)
        br = b.unsqueeze(1)
        proj = ((ae * br).sum(dim=-1, keepdim=True) / b_en.unsqueeze(1)) * br
        pw = 10.0 * torch.log10(
            (proj * proj).sum(dim=-1).clamp_min(1e-12)
            / ((ae - proj) ** 2).sum(dim=-1).clamp_min(1e-12)
        )
        perms = list(permutations(range(3)))
        best_est = torch.stack([pw[:, list(p), [0, 1, 2]].mean(dim=-1) for p in perms], dim=-1).max(dim=-1).values
        me = m.unsqueeze(1).expand_as(b)
        proj_m = ((me * b).sum(dim=-1, keepdim=True) / b_en) * b
        base = 10.0 * torch.log10(
            (proj_m * proj_m).sum(dim=-1).clamp_min(1e-12)
            / ((me - proj_m) ** 2).sum(dim=-1).clamp_min(1e-12)
        ).mean(dim=-1)
        return (best_est - base).mean()

    @torch.no_grad()
    def _eval_raw_sisnri_db(self, batch):
        mixture = self._maybe_downsample(batch[0])
        target = self._maybe_downsample(batch[1])
        est = self.audio_model(mixture)
        return self._batch_pit_sisnri_db(est, target, mixture)

    @torch.no_grad()
    def _eval_hybrid_metrics(self, batch):
        """Đo đồng thời `SI-SNRi` ghép nguyên đoạn và trần `Oracle 256 ms` cho Phương án A2."""
        from itertools import permutations
        from k210_streaming.losses import pairwise_cost

        mixture = self._maybe_downsample(batch[0])
        target = self._maybe_downsample(batch[1])
        est = self.audio_model(mixture)
        raw_db = self._batch_pit_sisnri_db(est, target, mixture)

        blk_len = self.audio_model.frontend.new_frames * self.audio_model.frontend.hop
        n_full = target.shape[-1] // blk_len
        if n_full <= 0:
            return raw_db, raw_db, raw_db.new_zeros(())

        bsz = est.shape[0]
        head_len = n_full * blk_len
        est_blk = (
            est[..., :head_len]
            .reshape(bsz, 3, n_full, blk_len)
            .permute(0, 2, 1, 3)
            .reshape(bsz * n_full, 3, blk_len)
        )
        tgt_blk = (
            target[..., :head_len]
            .reshape(bsz, 3, n_full, blk_len)
            .permute(0, 2, 1, 3)
            .reshape(bsz * n_full, 3, blk_len)
        )
        cost_bk = pairwise_cost(est_blk, tgt_blk)
        perms = torch.tensor(list(permutations(range(3))), device=est.device)
        ref_idx = torch.arange(3, device=est.device)
        scores = torch.stack([cost_bk[:, p, ref_idx].mean(dim=-1) for p in perms], dim=-1)
        chosen_bk = perms[scores.argmin(dim=-1)]
        aligned_bk = est_blk.gather(1, chosen_bk.unsqueeze(-1).expand_as(est_blk))
        stitched_ora = (
            aligned_bk.view(bsz, n_full, 3, blk_len)
            .permute(0, 2, 1, 3)
            .reshape(bsz, 3, head_len)
        )
        ora_db = self._batch_pit_sisnri_db(
            stitched_ora, target[..., :head_len], mixture[..., :head_len]
        )
        raw_head_db = self._batch_pit_sisnri_db(
            est[..., :head_len], target[..., :head_len], mixture[..., :head_len]
        )
        return raw_db, ora_db, (ora_db - raw_head_db)

    def _compute_hybrid_guidance_loss(
        self,
        guide_logits_seq: torch.Tensor,
        mixture: torch.Tensor,
        target: torch.Tensor,
        chosen_perm: torch.Tensor,
    ) -> torch.Tensor:
        """Giám sát trực tiếp bản đồ `Guidance` `[B, K, 3, 16, 4]` ở đầu ra GRU theo đúng hoán vị toàn cục `chosen_perm`."""
        from k210_streaming.frontend import analyze

        cfg = self.audio_model.frontend
        bsz, n_blocks, _, _, _ = guide_logits_seq.shape
        hist = cfg.history_frames
        step = cfg.new_frames

        with torch.no_grad(), torch.autocast(device_type=mixture.device.type, enabled=False):
            mix_mag = analyze(mixture.float(), cfg).abs()[:, :128, :]
            count = mix_mag.shape[-1]
            src_mag = (
                analyze(target.float().reshape(bsz * 3, -1), cfg)
                .abs()[:, :128, :]
                .view(bsz, 3, 128, count)
            )
            denom = src_mag.sum(dim=1, keepdim=True) + 0.05 * mix_mag.unsqueeze(1) + 1e-6
            irm = (src_mag / denom).clamp(0.0, 1.0)

            pad_tail = (-count) % step
            irm_pad = F.pad(irm, (hist, pad_tail), value=0.0)
            mag_pad = F.pad(mix_mag.unsqueeze(1), (hist, pad_tail), value=0.0)

            irm_pool = F.avg_pool2d(
                irm_pad.reshape(bsz * 3, 1, 128, -1), kernel_size=8, stride=8
            ).view(bsz, 3, 16, -1)
            tgt_guide = irm_pool.unfold(-1, 4, 2).permute(0, 3, 1, 2, 4).contiguous()
            if tgt_guide.shape[1] != n_blocks:
                tgt_guide = tgt_guide[:, :n_blocks]

            mag_pool = F.avg_pool2d(mag_pad, kernel_size=8, stride=8)
            mag_sub = mag_pool.unfold(-1, 4, 2).permute(0, 3, 1, 2, 4).contiguous()[:, :n_blocks]
            mag_peak = mag_sub.amax(dim=(1, 3, 4), keepdim=True).clamp_min(1e-5)
            w_tf = 0.25 + 0.75 * (mag_sub / mag_peak).clamp(0.0, 1.0)

        with torch.autocast(device_type=mixture.device.type, enabled=False):
            idx_5d = chosen_perm[:, None, :, None, None].expand_as(guide_logits_seq)
            logits_al = guide_logits_seq.float().gather(2, idx_5d)
            bce = F.binary_cross_entropy_with_logits(logits_al, tgt_guide.float(), reduction="none")
            prob_al = torch.sigmoid(logits_al)
            l1 = (prob_al - tgt_guide.float()).abs()
            return ((0.5 * bce + 0.5 * l1) * w_tf).mean()

    @torch.no_grad()
    def _eval_rsan_metrics(self, batch):
        """Đo trực tiếp cho Phương án A1 (`K210RSANStreamNet`): SI-SNRi tự do + tỉ lệ đảo khe người nói 0<->1."""
        from ..models.k210_option_a import RSANState, normalize_mix_01
        from k210_streaming.frontend import analyze
        from k210_streaming.losses import fixed_order_sequence_loss

        mixture = self._maybe_downsample(batch[0])
        target = self._maybe_downsample(batch[1])
        cfg = self.audio_model.frontend
        first_block = cfg.new_frames * cfg.hop
        bsz, n_samples = mixture.shape

        est_raw = self.audio_model(mixture)
        raw_db = self._batch_pit_sisnri_db(est_raw, target, mixture)

        # Phép thử 1 bước: hoán đổi lịch sử/profile khe 0 <-> khe 1 ở các khối k >= 1
        spec = analyze(mixture.float(), cfg)
        feat = normalize_mix_01(spec, cfg, self.audio_model.mix_clip_max)
        count = feat.shape[-1]
        padded = F.pad(feat, (cfg.history_frames, (-count) % cfg.new_frames), value=0.0)
        mag = spec.abs()[:, : cfg.freq_bins, :]
        state = RSANState(bsz, cfg, feat, profile_feedback=self.audio_model.profile_feedback)
        swap_perm = torch.tensor([1, 0, 2], device=mixture.device).unsqueeze(0).expand(bsz, 3)

        swap_hits = []
        for k, start in enumerate(range(0, count, cfg.new_frames)):
            mix_win = padded[..., start : start + 32]
            out_o = self.audio_model.run_rsan_block(mix_win, state)[..., 16:32]
            if k >= 1:
                swapped_state = RSANState(bsz, cfg, feat, profile_feedback=self.audio_model.profile_feedback)
                swapped_state.prev_mask = state.prev_mask.clone()
                swapped_state.profile = state.profile.clone()
                swapped_state.ready = state.ready.clone()
                swapped_state.reorder_(swap_perm)
                out_s = self.audio_model.run_rsan_block(mix_win, swapped_state)[..., 16:32]
                valid = min(16, count - start)
                w = mag[:, None, :, start : start + valid]
                o_flat = (out_o[:, :2, :, :valid] * w).flatten(-2)
                s_flat = (out_s[:, :2, :, :valid] * w).flatten(-2)
                o_norm = o_flat.norm(dim=-1).clamp_min(1e-8)
                s_norm = s_flat.norm(dim=-1).clamp_min(1e-8)
                c00 = (s_flat[:, 0] * o_flat[:, 0]).sum(dim=-1) / (s_norm[:, 0] * o_norm[:, 0])
                c11 = (s_flat[:, 1] * o_flat[:, 1]).sum(dim=-1) / (s_norm[:, 1] * o_norm[:, 1])
                c01 = (s_flat[:, 0] * o_flat[:, 1]).sum(dim=-1) / (s_norm[:, 0] * o_norm[:, 1])
                c10 = (s_flat[:, 1] * o_flat[:, 0]).sum(dim=-1) / (s_norm[:, 1] * o_norm[:, 0])
                active = (o_flat[:, 0].norm(dim=-1) > 1e-3) & (o_flat[:, 1].norm(dim=-1) > 1e-3)
                if active.any():
                    swap_hits.append(((c01 + c10) > (c00 + c11))[active].float())
            state.update(mix_win, out_o.detach())

        swap_rate = torch.cat(swap_hits).mean() if swap_hits else mixture.new_zeros(())

        src_mag = analyze(target.float().reshape(bsz * 3, n_samples), cfg).abs().view(
            bsz, 3, -1, count
        )[:, :, : cfg.freq_bins, :]
        orig_idx = torch.tensor([0, 1, 2], device=target.device).unsqueeze(0).expand(bsz, 3)
        est_orig = self.audio_model.forward_with_details(
            mixture, self_shuffle_src_mag=src_mag, self_shuffle_order=orig_idx
        )[0]
        est_swap = self.audio_model.forward_with_details(
            mixture, self_shuffle_src_mag=src_mag, self_shuffle_order=swap_perm
        )[0]
        f_orig = fixed_order_sequence_loss(
            est_orig[..., first_block:], target[..., first_block:], block_samples=first_block
        )
        f_swap = fixed_order_sequence_loss(
            est_swap[:, [1, 0, 2]][..., first_block:], target[..., first_block:], block_samples=first_block
        )
        return 0.5 * (f_orig + f_swap), swap_rate, raw_db

    @torch.no_grad()
    def _eval_vad_lock_metrics(self, batch):
        """Đo trực tiếp SI-SNRi (dB) sau khóa mù (VAD-Lock hoặc Viterbi-Lock) và tỉ lệ khớp vùng chồng lấp."""
        from itertools import permutations
        from ..models.k210_option_a import K210CSSWideNet
        from k210_streaming.frontend import analyze, synthesize
        from k210_streaming.losses import scale_normalized_spectral_l1
        from k210_streaming.pipeline import (
            blind_vad_anchor_align_masks,
            viterbi_vad_anchor_align_masks,
        )

        mixture = self._maybe_downsample(batch[0])
        target = self._maybe_downsample(batch[1])
        cfg = self.audio_model.frontend
        bsz, n_samples = mixture.shape
        is_wide_css = isinstance(self.audio_model, K210CSSWideNet) or bool(
            self.sequence_cfg.get("use_viterbi_lock", False)
        )

        if isinstance(self.audio_model, K210CSSWideNet):
            est_raw, _, _, windows = self.audio_model.forward_with_details(
                mixture, return_windows=True, apply_viterbi_lock=False
            )
        else:
            est_raw, _, _, windows = self.audio_model.forward_with_details(
                mixture, return_windows=True
            )
        spec = analyze(mixture.float(), cfg)

        win_cpu = windows.detach().cpu()
        spec_cpu = spec.detach().cpu()
        align_fn = viterbi_vad_anchor_align_masks if is_wide_css else blind_vad_anchor_align_masks
        vad_masks = torch.stack(
            [align_fn(win_cpu[b], spec_cpu[b], cfg)[0] for b in range(bsz)],
            dim=0,
        ).to(mixture.device)
        est_vad = synthesize(spec.unsqueeze(1) * F.pad(vad_masks, (0, 0, 0, 1)), n_samples, cfg)

        hard_vad, aligned_vad, _ = sequence_pit(est_vad, target)
        vad_lock_loss = hard_vad + self.gamma_tea_mag * scale_normalized_spectral_l1(aligned_vad, target)

        vad_sisnri_db = self._batch_pit_sisnri_db(est_vad, target, mixture)
        raw_sisnri_db = self._batch_pit_sisnri_db(est_raw, target, mixture)

        # Tỉ lệ khớp chồng lấp [step:T_W] -> [0:hist] đoán đúng hoán vị oracle của khối kế tiếp
        count = spec.shape[-1]
        win_t = int(windows.shape[-1])
        hist = int(cfg.history_frames)
        step = int(cfg.new_frames)
        pad_tail = (-count) % step
        spec_refs = analyze(target.float().reshape(bsz * 3, n_samples), cfg).abs().view(bsz, 3, -1, count)[:, :, :128, :]
        spec_refs_pad = F.pad(spec_refs, (hist, pad_tail), value=0.0)
        mag_mix_pad = F.pad(spec.abs()[:, :128, :], (hist, pad_tail), value=0.0)
        tgt_win = spec_refs_pad.unfold(-1, win_t, step).permute(0, 3, 1, 2, 4)  # [B, K, 3, 128, T_W]
        mix_win_mag = mag_mix_pad.unfold(-1, win_t, step).permute(0, 2, 1, 3)   # [B, K, 128, T_W]

        perms_t = torch.tensor(list(permutations(range(3))), device=mixture.device)
        est_tail_mag = windows[:, :, :, :, hist:win_t] * mix_win_mag[:, :, None, :, hist:win_t]
        tgt_tail_mag = tgt_win[:, :, :, :, hist:win_t]
        errs = torch.stack(
            [(est_tail_mag[:, :, p] - tgt_tail_mag).abs().mean(dim=(2, 3, 4)) for p in perms_t],
            dim=-1,
        )  # [B, K, 6]
        ora_idx = errs.argmin(dim=-1)          # [B, K]
        ora_perm = perms_t[ora_idx]            # [B, K, 3]

        if windows.shape[1] > 1:
            prev_al = windows.gather(2, ora_perm[:, :, :, None, None].expand_as(windows))[:, :-1, :, 5:128, step:win_t]
            prev_al = (prev_al * mix_win_mag[:, :-1, None, 5:128, step:win_t]).flatten(-2)
            cur_hd = (windows[:, 1:, :, 5:128, :hist] * mix_win_mag[:, 1:, None, 5:128, :hist]).flatten(-2)
            prev_n = prev_al / prev_al.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            cur_n = cur_hd / cur_hd.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            sim = torch.matmul(prev_n, cur_n.transpose(-1, -2))
            sim_scores = torch.stack([sim[:, :, [0, 1, 2], p].sum(dim=-1) for p in perms_t], dim=-1)
            ov_pred_idx = sim_scores.argmax(dim=-1)
            ov_match_rate = (ov_pred_idx == ora_idx[:, 1:]).float().mean()
        else:
            ov_match_rate = mixture.new_zeros(())

        return vad_lock_loss, vad_sisnri_db, raw_sisnri_db, ov_match_rate

    def _sequence_objective(self, batch, use_teacher, epoch_override: Optional[int] = None):
        from ..models.k210_option_a import (
            K210CSSWideNet,
            K210HybridAttnStreamNet,
            K210RSANStreamNet,
        )
        from k210_streaming.losses import (
            centroid_order_rate,
            fixed_order_sequence_loss,
            multi_subblock_css_loss,
            scale_normalized_spectral_l1,
            spectral_centroid_tiebreak_loss,
            spectral_l1,
            teacher_distillation,
            window32_css_loss,
        )
        mixture_raw, target_raw = batch[0], batch[1]
        if self.training:
            mixture_raw, target_raw = self._gain_augment(mixture_raw, target_raw)
        mixture = self._maybe_downsample(mixture_raw)
        target = self._maybe_downsample(target_raw)
        oracle_prob = self._oracle_feedback_prob() if self.training else 0.0
        follow_ratio = self._follow_batch_ratio(epoch=epoch_override) if self.training else 0.0
        # Số mẫu đầu thuộc khối 0 (chưa có phản hồi).
        first_block = self.audio_model.frontend.new_frames * self.audio_model.frontend.hop
        frac0 = first_block / target.shape[-1]
        windows_32 = None
        pred_masks = None
        guide_logits_seq = None
        is_rsan = isinstance(self.audio_model, K210RSANStreamNet)
        is_hybrid = isinstance(self.audio_model, K210HybridAttnStreamNet)
        is_wide_css = isinstance(self.audio_model, K210CSSWideNet)
        rsan_overmask_w = float(
            self.sequence_cfg.get("rsan_overmask_weight", 0.5 if is_rsan else 0.0)
        )
        hybrid_guide_w = float(
            self.sequence_cfg.get("hybrid_guidance_weight", 0.0)
        )
        is_split_follow_cfg = (
            self.oracle_random_order and self.oracle_follow_batch_ratio > 0.0
        )
        use_split_follow = (
            self.training
            and is_split_follow_cfg
            and follow_ratio > 0.0
            and (getattr(self.audio_model, 'autoregressive_rgb', False) or is_rsan)
        )
        if use_split_follow:
            from k210_streaming.pipeline import ideal_ratio_masks

            bsz = mixture.shape[0]
            expected_follow = float(bsz) * follow_ratio
            if follow_ratio >= 1.0:
                n_follow = bsz
            elif bsz == 1:
                n_follow = 1 if torch.rand((), device=mixture.device).item() < follow_ratio else 0
            else:
                rounded = int(round(expected_follow))
                if rounded >= 1:
                    n_follow = min(bsz - 1, rounded)
                else:
                    n_follow = 1 if torch.rand((), device=mixture.device).item() < expected_follow else 0
            n_free = bsz - n_follow

            est_parts = []
            aligned_parts = []
            mask_parts = []
            win_parts = []
            hard_sum = mixture.new_zeros(())

            if n_follow > 0:
                mix_f, tgt_f = mixture[:n_follow], target[:n_follow]
                with torch.no_grad():
                    slot_to_ref = torch.argsort(torch.rand(tgt_f.shape[:2], device=tgt_f.device), dim=1)
                    if self.self_mask_shuffle or is_rsan:
                        from k210_streaming.frontend import analyze
                        cfg = self.audio_model.frontend
                        src_mag = analyze(
                            tgt_f.float().reshape(n_follow * 3, tgt_f.shape[-1]), cfg
                        ).abs()
                        src_mag = src_mag[:, :cfg.freq_bins, :].view(n_follow, 3, cfg.freq_bins, -1)
                        oracle = None
                    else:
                        ref_masks = ideal_ratio_masks(mix_f, tgt_f, self.audio_model.frontend)
                        oracle = ref_masks.gather(1, slot_to_ref[:, :, None, None].expand_as(ref_masks))
                        if self.oracle_noise_std > 0.0:
                            oracle = (oracle + self.oracle_noise_std * torch.randn_like(oracle)).clamp(0.0, 1.0)
                        src_mag = None
                sep_f = self.audio_model.forward_with_details(
                    mix_f,
                    oracle_masks=oracle,
                    oracle_prob=1.0 if (self.self_mask_shuffle or is_rsan) else oracle_prob if self.oracle_decay_epochs > 0 else 1.0,
                    oracle_first=True,
                    return_windows=self.supervise_full_window32,
                    self_shuffle_src_mag=src_mag,
                    self_shuffle_order=slot_to_ref if (self.self_mask_shuffle or is_rsan) else None,
                    **({"realign_all_blocks": bool(self.training)} if is_rsan else {}),
                )
                est_f = sep_f[0]
                if sep_f[2] is not None:
                    mask_parts.append(sep_f[2])
                if self.supervise_full_window32:
                    win_parts.append(sep_f[3])
                ref_to_slot = torch.argsort(slot_to_ref, dim=1)
                aligned_full = est_f.gather(1, ref_to_slot.unsqueeze(-1).expand_as(est_f))
                # Khối 0: chưa có phản hồi -> dùng PIT cho cả hard loss lẫn aligned (không rò rỉ slot_to_ref).
                hard0, aligned0, _ = sequence_pit(est_f[..., :first_block], tgt_f[..., :first_block])
                follow_tail = fixed_order_sequence_loss(
                    aligned_full[..., first_block:], tgt_f[..., first_block:], block_samples=first_block
                )
                hard_f = frac0 * hard0 + (1.0 - frac0) * follow_tail
                aligned_f = torch.cat([aligned0, aligned_full[..., first_block:]], dim=-1)
                est_parts.append(est_f)
                aligned_parts.append(aligned_f)
                hard_sum = hard_sum + n_follow * hard_f
                self.log('train_follow_hard', hard_f.detach(), on_step=False, on_epoch=True, sync_dist=False)

            if n_free > 0:
                mix_free, tgt_free = mixture[n_follow:], target[n_follow:]
                sep_free = self.audio_model.forward_with_details(
                    mix_free, return_windows=self.supervise_full_window32
                )
                est_free = sep_free[0]
                if sep_free[2] is not None:
                    mask_parts.append(sep_free[2])
                if self.supervise_full_window32:
                    win_parts.append(sep_free[3])
                hard_free, aligned_free, _ = sequence_pit(est_free, tgt_free, block_samples=first_block)
                est_parts.append(est_free)
                aligned_parts.append(aligned_free)
                hard_sum = hard_sum + n_free * hard_free
                self.log('train_free_hard', hard_free.detach(), on_step=False, on_epoch=True, sync_dist=False)

            estimate = torch.cat(est_parts, dim=0)
            aligned = torch.cat(aligned_parts, dim=0)
            if mask_parts:
                pred_masks = torch.cat(mask_parts, dim=0)
            if self.supervise_full_window32 and win_parts:
                windows_32 = torch.cat(win_parts, dim=0)
            hard = hard_sum / float(bsz)
        else:
            follow_order = False
            if (
                oracle_prob > 0.0
                and not is_split_follow_cfg
                and getattr(self.audio_model, 'autoregressive_rgb', False)
            ):
                from k210_streaming.pipeline import ideal_ratio_masks
                with torch.no_grad():
                    ref_masks = ideal_ratio_masks(mixture, target, self.audio_model.frontend)
                    if self.oracle_random_order:
                        slot_to_ref = torch.argsort(torch.rand(target.shape[:2], device=target.device), dim=1)
                    else:
                        _, _, chosen = sequence_pit(self(mixture), target)
                        slot_to_ref = torch.argsort(chosen, dim=1)
                    oracle = ref_masks.gather(1, slot_to_ref[:, :, None, None].expand_as(ref_masks))
                sep_out = self.audio_model.forward_with_details(
                    mixture, oracle_masks=oracle, oracle_prob=oracle_prob,
                    oracle_first=self.oracle_random_order,
                    return_windows=self.supervise_full_window32)
                estimate = sep_out[0]
                pred_masks = sep_out[2]
                if self.supervise_full_window32:
                    windows_32 = sep_out[3]
                self.log('oracle_feedback_prob', oracle_prob, on_step=False, on_epoch=True, sync_dist=True)
                follow_order = self.oracle_random_order
            elif self.supervise_full_window32:
                if is_wide_css:
                    estimate, _, pred_masks, windows_32 = self.audio_model.forward_with_details(
                        mixture, return_windows=True, apply_viterbi_lock=False
                    )
                else:
                    estimate, _, pred_masks, windows_32 = self.audio_model.forward_with_details(
                        mixture, return_windows=True
                    )
            elif is_rsan and rsan_overmask_w > 0.0:
                estimate, _, pred_masks = self.audio_model.forward_with_details(mixture)
            elif is_hybrid and hybrid_guide_w > 0.0:
                estimate, guide_logits_seq, pred_masks = self.audio_model.forward_with_details(
                    mixture, return_guidance_logits=True
                )
            else:
                estimate = self(mixture)
            chosen_seq = None
            if follow_order:
                ref_to_slot = torch.argsort(slot_to_ref, dim=1)
                aligned_full = estimate.gather(1, ref_to_slot.unsqueeze(-1).expand_as(estimate))
                # Khối 0: chưa có phản hồi, giữ PIT cho cả hard loss lẫn aligned.
                hard0, aligned0, _ = sequence_pit(estimate[..., :first_block], target[..., :first_block])
                follow_cost = fixed_order_sequence_loss(
                    aligned_full[..., first_block:], target[..., first_block:], block_samples=first_block
                )
                hard = frac0 * hard0 + (1.0 - frac0) * follow_cost
                aligned = torch.cat([aligned0, aligned_full[..., first_block:]], dim=-1)
            else:
                hard, aligned, chosen_seq = sequence_pit(estimate, target, block_samples=first_block)
        # Validation always measures clean references through the deployed schedule.
        if self.sequence_cfg.get("use_scale_normalized_l1", False):
            spec_loss = scale_normalized_spectral_l1(aligned, target)
            loss = hard + self.gamma_tea_mag * spec_loss
            mix_cons_w = float(self.sequence_cfg.get("mixture_consistency_weight", 0.0))
            if mix_cons_w > 0.0:
                mix_cons_loss = (
                    (estimate.sum(dim=1) - mixture).abs().mean()
                    / mixture.abs().mean().clamp_min(1e-4)
                )
                loss = loss + mix_cons_w * mix_cons_loss
            if use_teacher:
                tie_w = float(self.sequence_cfg.get("centroid_tiebreak_weight", 0.0))
                if tie_w > 0.0:
                    tie_loss = spectral_centroid_tiebreak_loss(
                        estimate[..., :first_block], sample_rate=self.student_sr
                    ) / 1000.0
                    loss = loss + tie_w * tie_loss
            if is_rsan and rsan_overmask_w > 0.0 and pred_masks is not None:
                # Chặn một phía sum(M_i) <= 1.0 theo RSAN (Zhang et al., ICASSP 2022) để bất biến tỉ lệ
                # của SI-SDR không thổi phồng M_0 + M_1 > 1 làm cạn kiệt mặt nạ dư R_2 của người thứ 3,
                # đồng thời an toàn trên nền ồn (không ép sum(M_i) >= 1 ở bin chỉ có nhiễu).
                overmask_loss = F.relu(pred_masks.float().sum(dim=1) - 1.0).mean()
                loss = loss + rsan_overmask_w * overmask_loss
                if self.training:
                    self.log('train_rsan_overmask', overmask_loss.detach(), on_step=False, on_epoch=True, sync_dist=True)
            if is_hybrid and hybrid_guide_w > 0.0 and guide_logits_seq is not None and chosen_seq is not None:
                guide_loss = self._compute_hybrid_guidance_loss(
                    guide_logits_seq, mixture, target, chosen_seq
                )
                loss = loss + hybrid_guide_w * guide_loss
                self.log(
                    'train_guide_loss' if self.training else 'val_guide_loss',
                    guide_loss.detach(),
                    on_step=False,
                    on_epoch=True,
                    sync_dist=True,
                    prog_bar=True,
                )
            with torch.no_grad():
                order_rate = centroid_order_rate(estimate[..., :first_block], sample_rate=self.student_sr)
            self.log('tie_order_rate' if self.training else 'val_tie_order_rate', order_rate,
                     on_step=False, on_epoch=True, sync_dist=True, prog_bar=True)
        else:
            loss = hard + self.gamma_tea_mag * spectral_l1(aligned, target)
        if self.supervise_full_window32 and windows_32 is not None and self.window32_loss_weight > 0.0:
            css_fn = multi_subblock_css_loss if windows_32.shape[-1] != 32 else window32_css_loss
            win32_loss = css_fn(
                windows_32,
                mixture,
                target,
                self.audio_model.frontend,
                gamma_mag=self.gamma_tea_mag,
                overlap_cons_weight=self.overlap_cons_weight,
                worst_half_weight=self.worst_half_weight,
            )
            if self.window32_loss_weight >= 1.0:
                loss = win32_loss
            else:
                loss = (1.0 - self.window32_loss_weight) * loss + self.window32_loss_weight * win32_loss
            if self.training:
                self.log('train_win32_loss', win32_loss.detach(), on_step=False, on_epoch=True, sync_dist=True)
        teacher = self._ensure_teacher_on_device(mixture_raw.device) if use_teacher else None
        if teacher is not None:
            with torch.no_grad():
                if mixture_raw.shape[-1] > 80000 and mixture_raw.shape[0] > 1:
                    t_outs = [teacher(mixture_raw[b_i : b_i + 1]) for b_i in range(mixture_raw.shape[0])]
                    teacher_raw = torch.cat(t_outs, dim=0)
                else:
                    teacher_raw = teacher(mixture_raw)
                teacher_est = self._maybe_downsample(teacher_raw)
                _, teacher_aligned, _ = sequence_pit(teacher_est, target)
            kd = teacher_distillation(aligned, teacher_aligned, target,
                                      self.audio_model.frontend.new_frames * self.audio_model.frontend.hop,
                                      float(self.sequence_cfg.get('teacher_min_sisdr_db', 0.0)))
            loss = self.alpha_hard * loss + self.beta_tea_wav * kd
        return loss

    def on_validation_epoch_end(self):
        if self.validation_step_outputs:
            avg_loss = torch.stack(self.validation_step_outputs).mean()
            val_loss = torch.mean(self.all_gather(avg_loss))
            if self.optimizer is not None:
                self.log(
                    "lr",
                    self.optimizer.param_groups[0]["lr"],
                    on_epoch=True,
                    prog_bar=True,
                    sync_dist=True,
                )
            if self.sequence_enabled:
                self.log('val_sequence_objective', val_loss, on_epoch=True, prog_bar=True)
            else:
                self.log("val_pit_sisnr", -val_loss, on_epoch=True, prog_bar=True)

        if (self.trainer.current_epoch) % 10 == 0 and self.test_step_outputs:
            avg_tloss = torch.stack(self.test_step_outputs).mean()
            test_loss = torch.mean(self.all_gather(avg_tloss))
            if self.sequence_enabled:
                self.log('test_sequence_objective', test_loss, on_epoch=True)
            else:
                self.log("test_pit_sisnr", -test_loss, on_epoch=True, prog_bar=False)

        self.validation_step_outputs.clear()
        self.test_step_outputs.clear()

    def configure_optimizers(self):
        if self.scheduler is None:
            return self.optimizer

        if not isinstance(self.scheduler, (list, tuple)):
            self.scheduler = [self.scheduler]

        epoch_schedulers = []
        for sched in self.scheduler:
            if not isinstance(sched, dict):
                if isinstance(sched, ReduceLROnPlateau):
                    sched = {"scheduler": sched, "monitor": self.default_monitor}
                epoch_schedulers.append(sched)
            else:
                sched.setdefault("monitor", self.default_monitor)
                sched.setdefault("frequency", 1)
                if sched["interval"] == "batch":
                    sched["interval"] = "step"
                assert sched["interval"] in [
                    "epoch",
                    "step",
                ], "Scheduler interval should be either step or epoch"
                epoch_schedulers.append(sched)
        return [self.optimizer], epoch_schedulers

    def train_dataloader(self):
        return self.train_loader

    def val_dataloader(self):
        return [self.val_loader, self.test_loader]

    def on_save_checkpoint(self, checkpoint):
        checkpoint["training_config"] = self.config
        return checkpoint

    @staticmethod
    def config_to_hparams(dic):
        dic = flatten_dict(dic)
        for k, v in dic.items():
            if v is None:
                dic[k] = str(v)
            elif isinstance(v, (list, tuple)):
                dic[k] = torch.tensor(v)
        return dic
