"""Kiểm thử toàn diện cho gói Fine-Tune Hội thoại 12s của Phương án A2 (`K210HybridAttnStreamNet`)."""

from __future__ import annotations

import os
import tempfile
import unittest

import h5py
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from look2hear.datas.h5_datamodule import ConversationalH5Dataset, H5DataModule
from look2hear.losses import PITLossWrapper, PairwiseNegSDR
from look2hear.models.k210_option_a import K210HybridAttnStreamNet, normalize_mix_01
from look2hear.system.distill_litmodule import DistillLightningModule
from k210_streaming.frontend import analyze, synthesize


def _build_synthetic_librimix_h5(path: str, n_speakers: int = 8, clips_per_spk: int = 3) -> None:
    """Tạo file HDF5 giả lập cấu trúc `data_30h.h5` với mã người nói chuẩn `<spk>-<chap>-<utt>_...`."""
    sr = 16000
    n_samples_clip = 64000
    rng = np.random.default_rng(1234)
    t = np.arange(n_samples_clip, dtype=np.float32) / float(sr)

    pool = []
    for spk_i in range(n_speakers):
        spk_code = str(1000 + spk_i)
        f0 = 110.0 + 35.0 * spk_i
        for c_i in range(clips_per_spk):
            sig = (
                0.18 * np.sin(2.0 * np.pi * f0 * t)
                + 0.09 * np.sin(2.0 * np.pi * (2.0 * f0) * t)
            ).astype(np.float32)
            # Giả lập đệm 0 cuối câu giống `fit_lengths` của Libri3Mix
            sig[int(2.6 * sr) :] = 0.0
            pool.append((f"{spk_code}-100-{c_i:04d}", sig))

    n_mix = 20
    mids = []
    with h5py.File(path, "w") as f:
        f.attrs["sample_rate"] = sr
        f.attrs["n_src"] = 3
        f.attrs["n_samples"] = n_mix
        f.attrs["target_length"] = n_samples_clip
        mix_grp = f.create_group("mixtures")
        for m_idx in range(n_mix):
            picks = rng.choice(len(pool), size=3, replace=False)
            tags = [pool[int(p)][0] for p in picks]
            mid = "_".join(tags)
            while mid in mids:
                mid = mid + f"x{m_idx}"
            mids.append(mid)
            g = mix_grp.create_group(mid)
            s1, s2, s3 = (pool[int(p)][1] for p in picks)
            noise = (0.015 * rng.standard_normal(n_samples_clip)).astype(np.float32)
            g.create_dataset("s1", data=s1)
            g.create_dataset("s2", data=s2)
            g.create_dataset("s3", data=s3)
            g.create_dataset("mix", data=(s1 + s2 + s3 + noise).astype(np.float32))
        dt = h5py.string_dtype(encoding="utf-8")
        f.create_dataset("mixture_ids", data=np.array(mids, dtype=object), dtype=dt)


class TestA2ConversationalFinetune(unittest.TestCase):
    def test_01_conversational_dataset_zero_leakage_and_pauses(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            h5_path = os.path.join(tmpdir, "tiny_30h.h5")
            _build_synthetic_librimix_h5(h5_path)

            dm = H5DataModule(
                h5_path=h5_path,
                sample_rate=16000,
                n_src=3,
                segment=8.0,
                batch_size=2,
                num_workers=0,
                val_ratio=0.2,
                test_ratio=0.1,
                seed=42,
                conversational_mix={
                    "enabled": True,
                    "train_segment": 8.0,
                    "train_virtual_length": 12,
                    "val_enabled": True,
                    "val_segment": 8.0,
                    "val_virtual_length": 6,
                    "pause_range_sec": [0.8, 1.5],
                    "stagger_onset_prob": 1.0,
                    "max_onset_sec": 1.8,
                    "turn_len_range_sec": [1.2, 2.0],
                    "turn_gain_db": 4.0,
                    "clean_mix_prob": 0.5,
                    "snr_range_db": [8.0, 16.0],
                },
            )
            dm.setup()
            self.assertIsInstance(dm.data_train, ConversationalH5Dataset)
            self.assertIsInstance(dm.data_val, ConversationalH5Dataset)

            # Kiểm tra tuyệt đối không giao nhau giữa pool mixture_ids của train, val, test
            train_mids = set(dm.data_train.subset_mids)
            val_mids = set(dm.data_val.subset_mids)
            test_mids = set(dm.data_test.mixture_ids)
            self.assertEqual(len(train_mids & val_mids), 0)
            self.assertEqual(len(train_mids & test_mids), 0)
            self.assertEqual(len(val_mids & test_mids), 0)

            try:
                # Validation phải tất định 100% giữa hai lần gọi cùng chỉ số
                m_v1, s_v1, id_v1 = dm.data_val[2]
                m_v2, s_v2, id_v2 = dm.data_val[2]
                self.assertEqual(id_v1, id_v2)
                self.assertTrue(torch.equal(m_v1, m_v2))
                self.assertTrue(torch.equal(s_v1, s_v2))

                # Kiểm tra hình dạng `8.0s = 128000` mẫu, có khoảng nghỉ 0 thật sự giữa câu, không bão hòa > 1.0
                mix, src, _ = dm.data_train[0]
                self.assertEqual(tuple(mix.shape), (128000,))
                self.assertEqual(tuple(src.shape), (3, 128000))
                self.assertLessEqual(float(mix.abs().max().item()), 1.0)
                # Mỗi kênh phải có cả vùng nói tích cực và vùng nghỉ hoàn toàn (RMS=0 trên khung 250ms = 4000 mẫu)
                win = 4000
                frames = src.view(3, 128000 // win, win)
                blk_rms = frames.pow(2).mean(dim=-1).sqrt()
                self.assertTrue(bool((blk_rms > 1e-2).any()))
                self.assertTrue(bool((blk_rms < 1e-6).any()))
            finally:
                for ds in (dm.data_train, dm.data_val, dm.data_test):
                    if hasattr(ds, "close"):
                        ds.close()

    def test_02_batched_sequence_parity_with_step_by_step_block(self):
        torch.manual_seed(7)
        wav = 0.15 * torch.randn(2, 24000)  # 3.0s @ 8kHz (~12 blocks)

        for qat_flag, max_tol, mean_tol in [(False, 1e-5, 1e-6), (True, 1.0 / 255.0 + 1e-5, 5e-4)]:
            model = K210HybridAttnStreamNet(qat_enabled=qat_flag).eval()
            with torch.no_grad():
                est_fast, logits_seq, masks_fast, wins_fast = model.forward_with_details(
                    wav, return_windows=True, return_guidance_logits=True
                )
                self.assertIsNotNone(logits_seq)

                # Đối chiếu trực tiếp với vòng lặp tuần tự `run_hybrid_block` từng khối
                spec = analyze(wav.float(), model.frontend)
                feat = normalize_mix_01(spec, model.frontend, model.mix_clip_max)
                _, _, _, count = feat.shape
                hist = model.frontend.history_frames
                step = model.frontend.new_frames
                padded = F.pad(feat, (hist, (-count) % step), value=0.0)
                h_state = None
                seq_chunks = []
                seq_wins = []
                for start in range(0, count, step):
                    valid = min(step, count - start)
                    out_32, h_state = model.run_hybrid_block(padded[..., start : start + 32], h_state=h_state)
                    seq_wins.append(out_32)
                    seq_chunks.append(out_32[..., hist : hist + valid])
                masks_seq = torch.cat(seq_chunks, dim=-1)
                est_seq = synthesize(
                    spec.unsqueeze(1) * F.pad(masks_seq, (0, 0, 0, 1)), wav.shape[-1], model.frontend
                )

            self.assertLessEqual(float((masks_fast - masks_seq).abs().max().item()), max_tol)
            self.assertLess(float((masks_fast - masks_seq).abs().mean().item()), mean_tol)
            self.assertLessEqual(float((est_fast - est_seq).abs().max().item()), max_tol)
            self.assertEqual(wins_fast.shape, torch.stack(seq_wins, dim=1).shape)

    def test_03_checkpoint_compat_and_guidance_loss_bptt(self):
        conf_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "configs",
            "distill-k210-optA2-conv12s-ft-a100.yml",
        )
        with open(conf_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        aud_cfg = dict(cfg["audionet"]["audionet_config"])
        sr = int(aud_cfg.pop("sample_rate", 8000))
        model = K210HybridAttnStreamNet(sample_rate=sr, **aud_cfg)

        probe_ckpt = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "output_k210",
            "optA2_probe",
            "epoch=9-best.ckpt",
        )
        if os.path.isfile(probe_ckpt):
            raw = torch.load(probe_ckpt, map_location="cpu", weights_only=False)
            sd = {
                k[len("audio_model.") :]: v
                for k, v in raw["state_dict"].items()
                if k.startswith("audio_model.")
            }
            missing, unexpected = model.load_state_dict(sd, strict=True)
            self.assertEqual(len(missing), 0)
            self.assertEqual(len(unexpected), 0)

        pit_loss = PITLossWrapper(PairwiseNegSDR("sisdr"), pit_from="pw_mtx")
        lit = DistillLightningModule(
            audio_model=model,
            teacher_model=None,
            optimizer=torch.optim.AdamW(model.parameters(), lr=3e-4),
            loss_func={"train": pit_loss, "val": pit_loss},
            config=cfg,
        )
        lit.train()
        t_axis = torch.arange(48000, dtype=torch.float32) / 16000.0
        s0 = 0.12 * torch.sin(2.0 * np.pi * 140.0 * t_axis)
        s1 = 0.12 * torch.sin(2.0 * np.pi * 270.0 * t_axis)
        s2 = 0.12 * torch.sin(2.0 * np.pi * 430.0 * t_axis)
        tgt = torch.stack([s0, s1, s2], dim=0).unsqueeze(0).repeat(2, 1, 1)
        batch = (tgt.sum(dim=1), tgt)  # 3.0s @ 16kHz với 3 nguồn hài âm tách biệt
        out = lit.training_step(batch, 0)
        loss = out["loss"]
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(model.seq_bottleneck.gru_cell.weight_hh.grad)
        self.assertGreater(float(model.seq_bottleneck.gru_cell.weight_hh.grad.abs().max().item()), 0.0)
        self.assertIsNotNone(model.seq_bottleneck.guide_proj.weight.grad)
        self.assertGreater(float(model.seq_bottleneck.guide_proj.weight.grad.abs().max().item()), 0.0)

        lit.eval()
        raw_db, ora_db, gap_db = lit._eval_hybrid_metrics(batch)
        self.assertTrue(torch.isfinite(raw_db))
        self.assertTrue(torch.isfinite(ora_db))
        self.assertGreaterEqual(float(gap_db.item()), -0.05)


if __name__ == "__main__":
    unittest.main()
