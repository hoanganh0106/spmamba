# -*- coding: utf-8 -*-
"""Kiểm thử toàn diện cho cả 3 kiến trúc Phương án A (A1 RSAN, A2 Hybrid Attn/GRU, A3 CSS Wide):
1. Toán học chính xác của `KPUClamp01`, gradient surrogate ngoài [0, 1] và chế độ QAT INT8.
2. A1 (`K210RSANStreamNet`): lan truyền gradient qua phép trừ phần dư 3 lượt nội khối, BPTT ngắn
   liên khối, quản lý hồ sơ cả 3 người nói, và trường hợp biên (im lặng, độ dài lẻ, rỗng).
3. A2 (`K210HybridAttnStreamNet`): đồng bộ thời gian liên tục của `CausalBottleneckAttnGRU` tại
   cột `t'=1` qua khoảng nghỉ im lặng, backward toàn chuỗi Encoder -> Attn/GRU -> Decoder.
4. A3 (`K210CSSWideNet`): cửa sổ `T=64` & `T=96`, hàm mất mát `multi_subblock_css_loss` phạt lật
   hoán vị nội khối, và bộ ghép `viterbi_vad_anchor_align_masks` khôi phục đúng hoán vị qua 10 khối.
5. Đối chiếu số học C99 (`k210_firmware/c/sep_core.c` biên dịch với `-Wall -Wextra -Werror`) so với
   Python cho cả 3 cơ chế A1 (`sep_rsan_t`), A2 (`sep_hybrid_step`) và A3 (`sep_viterbi_step`).
6. Tích hợp `DistillLightningModule` (train + val) và `eval_k210.py` trên cả 3 file YAML cấu hình.
7. Xuất ONNX (`export_k210.py`) + biên dịch `.kmodel` thật bằng `ncc.exe` (`nncase v0.2.0`), kiểm tra
   `ir_lowering.dot` đảm bảo `QuantizedConv2D == 0`, `working_memory <= 2 MiB`, và `ncc infer` khớp FP32.
"""

from __future__ import annotations

from collections import Counter
import ctypes
from itertools import permutations
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import h5py
import numpy as np
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from eval_k210 import evaluate_k210_model  # noqa: E402
from export_k210 import (  # noqa: E402
    _export_clean_onnx,
    audit_k210_kpu_compatibility,
    export_calib_samples,
    validate_export_shape,
)
from k210_streaming.frontend import analyze  # noqa: E402
from k210_streaming.losses import multi_subblock_css_loss  # noqa: E402
from k210_streaming.pipeline import viterbi_vad_anchor_align_masks  # noqa: E402
from look2hear.models.k210_option_a import (  # noqa: E402
    K210CSSWideNet,
    K210HybridAttnStreamNet,
    K210RSANStreamNet,
    KPUClamp01,
    RSANState,
    WideFrontendConfig,
)
from look2hear.system.distill_litmodule import DistillLightningModule  # noqa: E402

NCC_EXE = os.path.join(ROOT, "output_k210", "ncc_win", "ncc.exe")
SEP_CORE_C = os.path.join(ROOT, "k210_firmware", "c", "sep_core.c")


def _compile_sep_core_dll():
    gcc = shutil.which("gcc")
    if gcc is None:
        return None, None
    tmp_d = tempfile.mkdtemp(prefix="sep_core_optA_")
    dll_p = os.path.join(tmp_d, "sep_core.dll" if os.name == "nt" else "libsep_core.so")
    subprocess.run(
        [gcc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-o", dll_p, SEP_CORE_C],
        check=True,
    )
    return ctypes.CDLL(dll_p), tmp_d


def test_01_kpu_clamp01_exact_math_and_surrogate_grad():
    mod = KPUClamp01(channels=3, leaky_slope=0.02)
    x = torch.linspace(-3.0, 4.0, 141).view(1, 3, 1, 47).clone().requires_grad_(True)
    mod.train()
    mod.qat_active = False
    y = mod(x)
    assert torch.allclose(y, x.detach().clamp(0.0, 1.0), atol=1e-6)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    # Ngoài [0, 1] vẫn có gradient rò 0.02 để không bị chết nơ-ron
    assert float(x.grad[x.detach() < -0.5].min()) > 0.015
    assert float(x.grad[x.detach() > 1.5].min()) > 0.015

    # Chế độ QAT 8-bit và export ONNX
    mod.eval()
    mod.qat_active = True
    yq = mod(x.detach())
    assert torch.allclose(yq * 255.0, torch.round(yq * 255.0), atol=1e-5)
    mod.export_mode = True
    ye = mod(x.detach())
    assert torch.allclose(ye, x.detach().clamp(min=0.0), atol=1e-6)
    assert torch.allclose(ye.clamp(max=1.0), x.detach().clamp(0.0, 1.0), atol=1e-6)


def test_02_a1_rsan_residual_bptt_and_edge_cases():
    gen = torch.Generator().manual_seed(101)
    model = K210RSANStreamNet(bptt_blocks=3, qat_enabled=True)
    audit_k210_kpu_compatibility(model)
    validate_export_shape(model, 32)

    # 1. Kiểm tra gradient đi ngược từ lượt i=2 về các lượt i=0, 1 thông qua mặt nạ dư R_{b,i}
    model.train()
    state = RSANState(2, model.frontend, torch.zeros(1), profile_feedback=True)
    mix_win = torch.rand(2, 1, 128, 32, generator=gen, requires_grad=True)
    out_32 = model.run_rsan_block(mix_win, state)
    assert out_32.shape == (2, 3, 128, 32)
    assert float(out_32.detach().min()) >= 0.0 and float(out_32.detach().max()) <= 1.0
    # Chỉ lấy loss trên kênh người nói cuối cùng (spk 2) để chứng minh phụ thuộc vào R_2 = 1 - M_0 - M_1
    out_32[:, 2].mean().backward()
    assert mix_win.grad is not None and float(mix_win.grad.abs().sum()) > 0.0

    # 2. Kiểm tra BPTT xuyên khối 0 -> 1 và chống trôi trạng thái `realign_all_blocks=True` qua các khối 2..5
    model.zero_grad()
    t_ax = torch.arange(0, 16000, dtype=torch.float32) / 8000.0
    s_a = 0.08 * torch.sin(2 * np.pi * 260.0 * t_ax)
    s_b = 0.08 * torch.sin(2 * np.pi * 920.0 * t_ax)
    s_c = 0.08 * torch.sin(2 * np.pi * 2150.0 * t_ax)
    tgt_3 = torch.stack([s_a, s_b, s_c], dim=0).unsqueeze(0)
    mix_3 = tgt_3.sum(dim=1)
    src_mag_3 = analyze(tgt_3.reshape(3, -1), model.frontend).abs()[:, :128, :].unsqueeze(0)

    # Trạng thái ở khối k>=2 phải khác nhau rõ rệt khi đặt 2 thứ tự mục tiêu ngược nhau [0,1,2] vs [2,0,1]
    model.eval()
    with torch.no_grad():
        pad_t3 = (-src_mag_3.shape[-1]) % 16
        feat_3 = torch.nn.functional.pad(
            model.compute_stft_feature(mix_3)[2], (16, pad_t3), value=0.0
        )
        mix_mag_p = torch.nn.functional.pad(
            analyze(mix_3, model.frontend).abs()[:, :128, :], (0, pad_t3), value=0.0
        ).unsqueeze(1)
        src_mag_p = torch.nn.functional.pad(src_mag_3, (0, pad_t3), value=0.0)
        st_ord0 = RSANState(1, model.frontend, feat_3, profile_feedback=True)
        st_ord1 = RSANState(1, model.frontend, feat_3, profile_feedback=True)
        ord0 = torch.tensor([[0, 1, 2]])
        ord1 = torch.tensor([[2, 0, 1]])
        from look2hear.models.k210_option_a import _match_self_order_3spk
        for b_i, st_f in enumerate(range(0, src_mag_3.shape[-1], 16)):
            mw = feat_3[..., st_f : st_f + 32]
            o0 = model.run_rsan_block(mw, st_ord0)[..., 16:32]
            o1 = model.run_rsan_block(mw, st_ord1)[..., 16:32]
            g0 = _match_self_order_3spk(o0, mix_mag_p[..., st_f:st_f+16], src_mag_p[..., st_f:st_f+16], ord0)
            g1 = _match_self_order_3spk(o1, mix_mag_p[..., st_f:st_f+16], src_mag_p[..., st_f:st_f+16], ord1)
            st_ord0.update(mw, o0.gather(1, g0[:, :, None, None].expand_as(o0)))
            st_ord1.update(mw, o1.gather(1, g1[:, :, None, None].expand_as(o1)))
            if b_i == 3:
                assert not torch.equal(g0, g1) or not torch.allclose(st_ord0.prev_mask, st_ord1.prev_mask)

    model.train()
    est_bptt, _, masks_bptt = model.forward_with_details(
        mix_3,
        self_shuffle_src_mag=src_mag_3,
        self_shuffle_order=torch.tensor([[2, 0, 1]]),
        realign_all_blocks=True,
    )
    assert est_bptt.shape == (1, 3, 16000)
    # Loss chỉ lấy từ khối 1 (`frames 16:32`) vẫn phải truyền gradient ngược về trọng số mạng qua khối 0
    masks_bptt[..., 16:32].mean().backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0.0 for p in model.parameters())

    # 3. Kiểm tra chạy đầy đủ chuỗi âm thanh lẻ mẫu, im lặng và rỗng
    model.zero_grad()
    for n_samples in (257, 4097, 10000):
        wav = 0.05 * torch.randn(2, n_samples, generator=gen)
        est = model(wav)
        assert est.shape == (2, 3, n_samples)
        assert torch.isfinite(est).all()

    est_silent = model(torch.zeros(1, 4096))
    assert est_silent.shape == (1, 3, 4096) and float(est_silent.detach().abs().max()) == 0.0

    try:
        model(torch.zeros(1, 0))
        raise AssertionError("Empty audio must raise ValueError")
    except ValueError:
        pass


def test_03_a2_hybrid_causal_gru_timeline_and_silence_memory():
    gen = torch.Generator().manual_seed(202)
    model = K210HybridAttnStreamNet(qat_enabled=True)
    audit_k210_kpu_compatibility(model)
    validate_export_shape(model, 32)

    # 1. Kiểm tra đồng bộ thời gian nhân quả của CausalBottleneckAttnGRU tại cột t'=1:
    # Cửa sổ 0 nhìn [z0, z1, z2, z3] -> lưu h_after_z1.
    # Cửa sổ 1 (trượt 50%) nhìn [z2, z3, z4, z5] khởi đầu từ h_after_z1 -> phải khớp hệt chạy thẳng [z0..z5]!
    model.eval()
    z_six = torch.rand(2, model.latent_ch, 16, 6, generator=gen)
    _, h_after_win0 = model.seq_bottleneck(z_six[..., 0:4], h_state=None, save_step_idx=1)
    g_win1, _ = model.seq_bottleneck(z_six[..., 2:6], h_state=h_after_win0, save_step_idx=1)
    g_full, _ = model.seq_bottleneck(z_six, h_state=None, save_step_idx=1)
    # Tại bước t'=2..5, Intra-Freq Attention độc lập theo cột t' và GRU nhân quả cùng lịch sử z0, z1!
    assert torch.allclose(g_win1, g_full[..., 2:6], atol=1e-5)

    # 2. Kiểm tra trạng thái GRU không bị xóa trắng qua 6 khối im lặng (1.5 giây khoảng nghỉ)
    z_speech = torch.rand(1, model.latent_ch, 16, 4, generator=gen)
    z_zero = torch.zeros(1, model.latent_ch, 16, 4)
    _, h = model.seq_bottleneck(z_speech, h_state=None)
    _, h_zero_ref = model.seq_bottleneck(z_zero, h_state=None)
    for _ in range(6):
        _, h = model.seq_bottleneck(z_zero, h_state=h)
    assert float((h - h_zero_ref).detach().norm()) > 1e-3

    # 3. Kiểm tra `dec_in_channels == 4` tách biệt hoàn toàn kênh 0 (`Mix_norm`) với 3 kênh `Guide`
    assert model.dec_in_channels == 4
    mix_dummy = torch.rand(2, 1, 128, 32, generator=gen)
    guide_dummy = torch.rand(2, 3, 16, 4, generator=gen)
    model.eval()
    model.set_qat(False)
    packed_4 = model.pack_decoder_input(mix_dummy, guide_dummy)
    assert packed_4.shape == (2, 4, 128, 32)
    assert torch.allclose(packed_4[:, :1], mix_dummy.clamp(0.0, 1.0), atol=1e-6)
    flat_w = model.seq_bottleneck.export_c_weights_flat()
    assert flat_w.numel() == sum(p.numel() for p in model.seq_bottleneck.parameters())
    model.set_qat(True)

    # 4. Kiểm tra backward đầu-cuối Encoder -> Attn/GRU -> Decoder
    model.train()
    wav = 0.08 * torch.randn(2, 8192, generator=gen)
    est = model(wav)
    assert est.shape == (2, 3, 8192)
    loss = est.square().mean()
    loss.backward()
    enc_grads = [p.grad for p in model.encoder.parameters() if p.requires_grad and p.grad is not None]
    seq_grads = [p.grad for p in model.seq_bottleneck.parameters() if p.requires_grad and p.grad is not None]
    dec_grads = [p.grad for p in model.decoder.parameters() if p.requires_grad and p.grad is not None]
    assert len(enc_grads) > 0 and len(seq_grads) > 0 and len(dec_grads) > 0


def test_04_a3_css_wide_and_viterbi_dominance_stitching():
    gen = torch.Generator().manual_seed(303)
    model_64 = K210CSSWideNet(history_frames=48, new_frames=16, use_viterbi_infer=True)
    model_96 = K210CSSWideNet(
        channels=(12, 24, 40),
        mid_channels=(10, 14, 20),
        bottleneck_ch=56,
        history_frames=64,
        new_frames=32,
        use_viterbi_infer=True,
    )
    audit_k210_kpu_compatibility(model_64)
    audit_k210_kpu_compatibility(model_96)
    validate_export_shape(model_64, 64)
    validate_export_shape(model_96, 96)

    for m in (model_64, model_96):
        m.eval()
        out = m(0.05 * torch.randn(1, 12000, generator=gen))
        assert out.shape == (1, 3, 12000) and torch.isfinite(out).all()

    # Kiểm tra khôi phục hoán vị của `viterbi_vad_anchor_align_masks` khi đảo kênh ngẫu nhiên qua 10 khối
    cfg = WideFrontendConfig(history_frames=48, new_frames=16)
    t = torch.arange(0, 16000, dtype=torch.float32) / 8000.0
    s0 = 0.08 * torch.sin(2 * np.pi * 280.0 * t) * (1.0 + 0.5 * torch.sin(2 * np.pi * 3.0 * t))
    s1 = 0.08 * torch.sin(2 * np.pi * 950.0 * t) * (1.0 + 0.5 * torch.cos(2 * np.pi * 4.0 * t))
    s2 = 0.08 * torch.sin(2 * np.pi * 2100.0 * t) * (1.0 + 0.5 * torch.sin(2 * np.pi * 5.0 * t))
    # Tạo khoảng nghỉ hoàn toàn của s1 ở giữa câu (0.7s -> 1.3s)
    s1[(t >= 0.7) & (t <= 1.3)] = 0.0
    sources = torch.stack([s0, s1, s2], dim=0)  # [3, N]
    mix = sources.sum(dim=0, keepdim=True)  # [1, N]

    spec_mix = analyze(mix, cfg)[0]  # [129, T]
    spec_src = analyze(sources, cfg)[:, :128, :]  # [3, 128, T]
    irm = (spec_src.abs() / spec_mix[:128].abs().unsqueeze(0).clamp_min(1e-8)).clamp(0.0, 1.0)
    n_frames = irm.shape[-1]
    pad_tail = (-n_frames) % 16
    irm_pad = torch.nn.functional.pad(irm, (48, pad_tail), value=0.0)
    gt_win = irm_pad.unfold(-1, 64, 16).permute(2, 0, 1, 3).contiguous()  # [K, 3, 128, 64]

    perms_s3 = list(permutations(range(3)))
    rng = np.random.default_rng(77)
    scrambled = []
    applied_perms = []
    for k in range(gt_win.shape[0]):
        p = (0, 1, 2) if k == 0 else perms_s3[int(rng.integers(0, 6))]
        applied_perms.append(p)
        inv_p = [0, 0, 0]
        for slot, raw_c in enumerate(p):
            inv_p[raw_c] = slot
        scrambled.append(gt_win[k, inv_p])
    scrambled_t = torch.stack(scrambled, dim=0)

    stitched, recovered_perms = viterbi_vad_anchor_align_masks(scrambled_t, spec_mix, cfg, lookahead_blocks=2)
    assert recovered_perms == applied_perms, f"Mismatch: {recovered_perms} != {applied_perms}"
    assert torch.allclose(stitched, irm, atol=1e-5)

    # Kiểm tra hồi quy lỗi khoảng lặng đầu câu (1.0s = 4 khối im lặng đầu câu + đảo hoán vị ngẫu nhiên sau đó)
    t_sil = torch.arange(0, 24000, dtype=torch.float32) / 8000.0
    s0_l = 0.08 * torch.sin(2 * np.pi * 280.0 * t_sil)
    s1_l = 0.08 * torch.sin(2 * np.pi * 950.0 * t_sil)
    s2_l = 0.08 * torch.sin(2 * np.pi * 2100.0 * t_sil)
    for sx in (s0_l, s1_l, s2_l):
        sx[t_sil < 1.0] = 0.0
    src_l = torch.stack([s0_l, s1_l, s2_l], dim=0)
    mix_l = src_l.sum(dim=0, keepdim=True)
    spec_mix_l = analyze(mix_l, cfg)[0]
    spec_src_l = analyze(src_l, cfg)[:, :128, :]
    irm_l = (spec_src_l.abs() / spec_mix_l[:128].abs().unsqueeze(0).clamp_min(1e-8)).clamp(0.0, 1.0)
    nf_l = irm_l.shape[-1]
    pt_l = (-nf_l) % 16
    gt_win_l = torch.nn.functional.pad(irm_l, (48, pt_l), value=0.0).unfold(-1, 64, 16).permute(2, 0, 1, 3).contiguous()
    scram_l, app_l = [], []
    for k in range(gt_win_l.shape[0]):
        p = (0, 1, 2) if k <= 4 else perms_s3[int(rng.integers(0, 6))]
        app_l.append(p)
        inv_p = [0, 0, 0]
        for slot, raw_c in enumerate(p):
            inv_p[raw_c] = slot
        scram_l.append(gt_win_l[k, inv_p])
    scram_lt = torch.stack(scram_l, dim=0)
    for la_mode in (0, 2):
        st_l, rec_l = viterbi_vad_anchor_align_masks(scram_lt, spec_mix_l, cfg, lookahead_blocks=la_mode)
        assert rec_l[4:] == app_l[4:], f"Leading-silence Viterbi mismatch (la={la_mode}): {rec_l[4:]} != {app_l[4:]}"
        assert torch.allclose(st_l[:, 64:], irm_l[:, 64:], atol=1e-5)

    # Kiểm tra `multi_subblock_css_loss` phạt nặng khi nửa cửa sổ bị lật hoán vị
    win_good = gt_win.unsqueeze(0)  # [1, K, 3, 128, 64]
    win_flip = win_good.clone()
    win_flip[:, :, [0, 1], :, :32] = win_flip[:, :, [1, 0], :, :32]
    loss_good = multi_subblock_css_loss(win_good, mix, sources.unsqueeze(0), cfg, worst_half_weight=0.5)
    loss_flip = multi_subblock_css_loss(win_flip, mix, sources.unsqueeze(0), cfg, worst_half_weight=0.5)
    assert float(loss_flip) > float(loss_good) + 3.0


def test_05_c99_sep_core_parity_a1_a2_a3():
    lib, tmp_d = _compile_sep_core_dll()
    if lib is None:
        print("SKIP C99 parity: gcc not found")
        return
    try:
        def u8_p(a):
            return a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        def f32_p(a):
            return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        # --- 5A. C99 Parity cho A1 (`sep_rsan_t`) ---
        rng = np.random.default_rng(12)
        rsan_c = ctypes.create_string_buffer(131072)
        lib.sep_rsan_init(rsan_c, ctypes.c_float(0.0), ctypes.c_float(1.0), 1)
        rsan_py = RSANState(1, K210RSANStreamNet().frontend, torch.zeros(1), profile_feedback=True)
        scale_01 = np.float32(1.0 / 255.0)
        for blk in range(6):
            mix_u8 = rng.integers(0, 256, size=(128, 32), dtype=np.uint8)
            mix_f = torch.from_numpy(mix_u8.astype(np.float32) * scale_01)[None, None]
            lib.sep_rsan_begin_block(rsan_c)
            res_py = torch.ones_like(mix_f)
            outs_1ch = []
            for spk in range(3):
                kpu_in_c = np.zeros((3, 128, 32), dtype=np.uint8)
                lib.sep_rsan_pack_iter(rsan_c, u8_p(mix_u8), int(spk), u8_p(kpu_in_c))
                in_py = rsan_py.iter_input(mix_f, res_py, spk)[0].numpy()
                in_py_u8 = np.clip(np.floor(in_py * 255.0 + 0.5), 0, 255).astype(np.uint8)
                diff = np.abs(kpu_in_c.astype(np.int16) - in_py_u8.astype(np.int16))
                assert int(diff.max()) <= 1, (blk, spk, int(diff.max()))

                fake_1ch = rng.uniform(-0.1, 0.85, size=(1, 128, 32)).astype(np.float32)
                if blk == 2 and spk == 2:
                    fake_1ch *= 0.005  # kênh 2 im lặng
                lib.sep_rsan_accept_iter(rsan_c, int(spk), f32_p(fake_1ch))
                m_t = torch.from_numpy(fake_1ch)[None].clamp(0.0, 1.0)
                outs_1ch.append(m_t)
                if spk < 2:
                    res_py = (res_py - m_t).clamp(0.0, 1.0)

            lib.sep_rsan_finish_block(rsan_c, u8_p(mix_u8))
            rsan_py.update(mix_f, torch.cat(outs_1ch, dim=1)[..., 16:32])

        # --- 5B. C99 Parity cho A2 (`sep_hybrid_step` + `sep_hybrid_pack_decoder_input` 4ch & 3ch) ---
        hyb_model = K210HybridAttnStreamNet(dec_in_channels=4).eval()
        hyb_model.set_qat(False)
        w_flat = hyb_model.seq_bottleneck.export_c_weights_flat().numpy().astype(np.float32)
        st_c = ctypes.create_string_buffer(65536)
        lib.sep_hybrid_reset(st_c)
        h_py = None
        for blk in range(5):
            z_np = rng.uniform(0.0, 1.0, size=(48, 16, 4)).astype(np.float32)
            guide_c = np.zeros((3, 16, 4), dtype=np.float32)
            lib.sep_hybrid_step(st_c, f32_p(w_flat), f32_p(z_np), f32_p(guide_c))
            with torch.no_grad():
                guide_py, h_py = hyb_model.seq_bottleneck(
                    torch.from_numpy(z_np)[None], h_state=h_py, save_step_idx=1
                )
            assert np.allclose(guide_c, guide_py[0].numpy(), atol=1e-5), f"Hybrid guide diff at blk {blk}"
            h_c_view = np.frombuffer(st_c.raw[: 128 * 4], dtype=np.float32)
            assert np.allclose(h_c_view, h_py[0].numpy(), atol=1e-5), f"Hybrid h_state diff at blk {blk}"

            mix_u8 = rng.integers(0, 256, size=(128, 32), dtype=np.uint8)
            dec_in_c = np.zeros((4, 128, 32), dtype=np.uint8)
            lib.sep_hybrid_pack_decoder_input(
                u8_p(mix_u8),
                f32_p(guide_c),
                ctypes.c_int(4),
                ctypes.c_float(0.0),
                ctypes.c_float(1.0),
                ctypes.c_float(0.0),
                ctypes.c_float(0.85),
                u8_p(dec_in_c),
            )
            mix_f_t = torch.from_numpy(mix_u8.astype(np.float32) / 255.0)[None, None]
            dec_in_py = hyb_model.pack_decoder_input(mix_f_t, guide_py)[0].numpy()
            dec_in_py_u8 = np.clip(np.floor((dec_in_py / 0.85) * 255.0 + 0.5), 0, 255).astype(np.uint8)
            assert int(np.abs(dec_in_c.astype(np.int16) - dec_in_py_u8.astype(np.int16)).max()) <= 1

        # --- 5C. C99 Parity cho A3 (`sep_css_pack_input` + `sep_viterbi_step` T=64 có im lặng đầu câu) ---
        css_m = K210CSSWideNet(history_frames=48, new_frames=16).eval()
        mix64_u8 = rng.integers(0, 256, size=(128, 64), dtype=np.uint8)
        css_in_c = np.zeros((3, 128, 64), dtype=np.uint8)
        lib.sep_css_pack_input(
            u8_p(mix64_u8),
            ctypes.c_int(64),
            ctypes.c_float(0.0),
            ctypes.c_float(1.0),
            ctypes.c_float(0.0),
            ctypes.c_float(0.90),
            u8_p(css_in_c),
        )
        mix64_f = torch.from_numpy(mix64_u8.astype(np.float32) / 255.0)[None, None]
        css_in_py = css_m._pack_multiscale_mix(mix64_f)[0].numpy()
        css_in_py_u8 = np.clip(np.floor((css_in_py / 0.90) * 255.0 + 0.5), 0, 255).astype(np.uint8)
        assert int(np.abs(css_in_c.astype(np.int16) - css_in_py_u8.astype(np.int16)).max()) <= 1

        vit_c = ctypes.create_string_buffer(524288)
        lib.sep_viterbi_init(
            vit_c, 64, 16, ctypes.c_float(2.0), ctypes.c_float(0.15), ctypes.c_float(0.75)
        )
        lib.sep_viterbi_step.restype = ctypes.c_int

        cfg64 = WideFrontendConfig(history_frames=48, new_frames=16)
        wav_mix = torch.from_numpy(rng.normal(scale=0.05, size=(1, 16000)).astype(np.float32))
        wav_mix[:, :4096] = 0.0  # 0.512s im lặng đầu câu
        spec_m = analyze(wav_mix, cfg64)[0]
        n_f = spec_m.shape[-1]
        pad_t = (-n_f) % 16
        mag_pad = torch.nn.functional.pad(spec_m[:128].abs(), (48, pad_t), value=0.0).float()
        n_blks = (n_f + pad_t) // 16
        raw_blks = torch.from_numpy(rng.uniform(0.05, 0.95, size=(n_blks, 3, 128, 64)).astype(np.float32))

        stitched_py, perms_py = viterbi_vad_anchor_align_masks(
            raw_blks, spec_m, cfg64, dominance_ratio=2.0, ema_alpha=0.15, overlap_weight=0.75, lookahead_blocks=0
        )
        perms_s3 = list(permutations(range(3)))
        c_chunks = []
        c_perms = []
        for k in range(n_blks):
            mag_win = np.ascontiguousarray(mag_pad[:, k * 16 : k * 16 + 64].numpy())
            m_win = np.ascontiguousarray(raw_blks[k].numpy())
            al_new = np.zeros((3, 128, 16), dtype=np.float32)
            q_idx = lib.sep_viterbi_step(vit_c, f32_p(m_win), f32_p(mag_win), f32_p(al_new))
            c_perms.append(perms_s3[q_idx])
            c_chunks.append(torch.from_numpy(al_new))
        stitched_c = torch.cat(c_chunks, dim=-1)[..., :n_f]
        assert c_perms == perms_py, f"C Viterbi perms {c_perms} != Py {perms_py}"
        assert torch.allclose(stitched_c, stitched_py, atol=1e-6)
    finally:
        shutil.rmtree(tmp_d, ignore_errors=True)


def _create_temp_h5(path: str, n_samples: int = 20, sr: int = 16000, seconds: float = 1.5) -> None:
    rng = np.random.default_rng(42)
    length = int(sr * seconds)
    t = np.arange(length, dtype=np.float32) / float(sr)
    with h5py.File(path, "w") as f:
        f.attrs["sample_rate"] = sr
        f.attrs["n_src"] = 3
        f.attrs["n_samples"] = n_samples
        f.attrs["target_length"] = length
        mids = [f"utt_{i:04d}" for i in range(n_samples)]
        f.create_dataset("mixture_ids", data=np.array(mids, dtype="S16"))
        grp = f.create_group("mixtures")
        for i, mid in enumerate(mids):
            g = grp.create_group(mid)
            s1 = (
                0.08 * np.sin(2 * np.pi * (220 + 7 * i) * t)
                + 0.04 * np.sin(2 * np.pi * (440 + 14 * i) * t)
                + rng.normal(0.0, 0.02, size=length)
            ).astype(np.float32)
            s2 = (
                0.08 * np.sin(2 * np.pi * (680 + 11 * i) * t)
                + 0.04 * np.sin(2 * np.pi * (1360 + 22 * i) * t)
                + rng.normal(0.0, 0.02, size=length)
            ).astype(np.float32)
            s3 = (
                0.08 * np.sin(2 * np.pi * (1520 + 13 * i) * t)
                + 0.04 * np.sin(2 * np.pi * (3040 + 26 * i) * t)
                + rng.normal(0.0, 0.02, size=length)
            ).astype(np.float32)
            noise = rng.normal(0.0, 0.015, size=length).astype(np.float32)
            mix = (s1 + s2 + s3 + noise).astype(np.float32)
            g.create_dataset("mix", data=mix)
            g.create_dataset("s1", data=s1)
            g.create_dataset("s2", data=s2)
            g.create_dataset("s3", data=s3)


def test_06_lightning_configs_and_eval_roundtrip_all3():
    cfgs = [
        "configs/distill-k210-optA1-rsan-a100.yml",
        "configs/distill-k210-optA2-hybrid-gru-a100.yml",
        "configs/distill-k210-optA3-css-t64-a100.yml",
    ]
    tmp_d = tempfile.mkdtemp(prefix="lit_optA_")
    try:
        h5_p = os.path.join(tmp_d, "mini_data.h5")
        _create_temp_h5(h5_p, n_samples=20, sr=16000, seconds=1.5)

        gen = torch.Generator().manual_seed(55)
        batch_16k = (
            0.05 * torch.randn(2, 24000, generator=gen),
            0.03 * torch.randn(2, 3, 24000, generator=gen),
        )

        for rel_cfg in cfgs:
            cfg_path = os.path.join(ROOT, rel_cfg)
            with open(cfg_path, encoding="utf-8") as fh:
                cfg = yaml.safe_load(fh)
            cfg["distill"]["enabled"] = False

            import look2hear.models
            model_cls = getattr(look2hear.models, cfg["audionet"]["audionet_name"])
            net_cfg = dict(cfg["audionet"]["audionet_config"])
            sr = int(net_cfg.pop("sample_rate", 8000))
            model = model_cls(sample_rate=sr, **net_cfg)
            lit = DistillLightningModule(audio_model=model, teacher_model=None, config=cfg)

            lit.train()
            lit.audio_model.set_qat(True)
            tr_out = lit.training_step(batch_16k, 0)
            loss = tr_out["loss"]
            assert torch.isfinite(loss), f"{rel_cfg}: non-finite train loss {loss}"
            loss.backward()
            grads = [p.grad for p in lit.audio_model.parameters() if p.requires_grad and p.grad is not None]
            assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads), rel_cfg

            lit.eval()
            val_out = lit.validation_step(batch_16k, 0, dataloader_idx=0)
            assert torch.isfinite(val_out["val_loss"]), rel_cfg

            # Kiểm tra lưu serialize() (có qat_enabled=True) và Lightning .ckpt (kể cả thiếu training_config) -> khớp FP32 100%
            pth_path = os.path.join(tmp_d, f"{Path(rel_cfg).stem}.pth")
            ckpt_raw_path = os.path.join(tmp_d, f"{Path(rel_cfg).stem}_raw.ckpt")
            csv_path = os.path.join(tmp_d, f"{Path(rel_cfg).stem}.csv")
            csv_ckpt_path = os.path.join(tmp_d, f"{Path(rel_cfg).stem}_raw.csv")
            torch.save(lit.audio_model.serialize(), pth_path)
            torch.save(
                {"state_dict": {f"audio_model.{k}": v for k, v in lit.audio_model.state_dict().items()}},
                ckpt_raw_path,
            )
            summary = evaluate_k210_model(
                ckpt_path=pth_path,
                conf_dir=cfg_path,
                h5_path=h5_p,
                split="test",
                max_samples=1,
                save_csv=csv_path,
                device_str="cpu",
            )
            summary_raw = evaluate_k210_model(
                ckpt_path=ckpt_raw_path,
                conf_dir=cfg_path,
                h5_path=h5_p,
                split="test",
                max_samples=1,
                save_csv=csv_ckpt_path,
                device_str="cpu",
            )
            assert np.isfinite(summary["sisnri_avg"]), rel_cfg
            assert np.isfinite(summary["ora256_sisnri_avg"]), rel_cfg
            assert abs(summary["sisnri_avg"] - summary_raw["sisnri_avg"]) < 1e-6, rel_cfg
    finally:
        shutil.rmtree(tmp_d, ignore_errors=True)


def _compile_and_verify_kmodel(
    onnx_path: str,
    calib_bin_dir: str,
    out_shape: tuple[int, ...],
    tag: str,
    artifact_dir: str | None = None,
) -> dict:
    import onnxruntime as ort

    work_d = tempfile.mkdtemp(prefix=f"kmodel_{tag}_")
    try:
        kmodel_p = os.path.join(work_d, f"{tag}.kmodel")
        res = subprocess.run(
            [
                NCC_EXE, "compile", onnx_path, kmodel_p,
                "-i", "onnx", "-t", "k210",
                "--dataset", calib_bin_dir,
                "--dataset-format", "raw",
                "--input-type", "uint8",
                "--max-allocator-solve-secs", "5",
                "--dump-ir",
            ],
            cwd=work_d,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"[{tag}] ncc compile failed: {res.stderr} {res.stdout}"
        dot_p = os.path.join(work_d, "ir_lowering.dot")
        dot_txt = Path(dot_p).read_text(encoding="utf-8")
        ops = Counter(re.findall(r'label="\{([^}|]+)', dot_txt))
        mem_m = re.findall(r"Working memory usage:\s*(\d+)\s*B", res.stdout + "\n" + res.stderr, re.I)
        assert mem_m, f"[{tag}] Could not parse working memory from: {res.stdout}"
        working_mem = int(mem_m[-1])
        assert ops["QuantizedConv2D"] == 0, f"[{tag}] CPU fallback detected: QuantizedConv2D={ops['QuantizedConv2D']}"
        assert working_mem <= 2 * 1024 * 1024, f"[{tag}] Working memory {working_mem} exceeds 2 MiB!"

        # Tính thang lượng tử đầu vào no_clip từ tập hiệu chuẩn float32 rồi tạo mẫu uint8 cho `ncc infer`
        f32_bins = sorted(Path(calib_bin_dir).glob("*.bin"))
        assert len(f32_bins) >= 1
        cal_arrays = [np.fromfile(fp, dtype=np.float32) for fp in f32_bins]
        obs_min = float(min(a.min() for a in cal_arrays))
        obs_max = float(max(a.max() for a in cal_arrays))
        # nncase v0.2.0 (`no_clip`, `--input-type uint8`) luôn mở rộng dải lượng tử đầu vào chứa 0.0:
        #   q_min = min(0.0, obs_min), q_max = max(0.0, obs_max), val(b) = q_min + (b / 255.0) * (q_max - q_min).
        q_min = min(0.0, obs_min)
        q_max = max(0.0, obs_max)
        span = max(q_max - q_min, 1e-6)

        infer_in = os.path.join(work_d, "infer_in_u8")
        infer_out = os.path.join(work_d, "infer_out")
        os.makedirs(infer_in, exist_ok=True)
        os.makedirs(infer_out, exist_ok=True)

        sample0_f32 = np.clip(cal_arrays[0], q_min, q_max)
        sample0_u8 = np.clip(np.rint((sample0_f32 - q_min) / span * 255.0), 0, 255).astype(np.uint8)
        sample0_u8.tofile(os.path.join(infer_in, "sample_0000.bin"))

        res_inf = subprocess.run(
            [
                NCC_EXE, "infer", kmodel_p, infer_out,
                "--dataset", infer_in,
                "--dataset-format", "raw",
            ],
            cwd=work_d,
            capture_output=True,
            text=True,
        )
        assert res_inf.returncode == 0, f"[{tag}] ncc infer failed: {res_inf.stderr} {res_inf.stdout}"
        bin_outs = sorted(Path(infer_out).glob("*.bin"))
        assert len(bin_outs) >= 1
        arr_k210 = np.fromfile(bin_outs[0], dtype=np.float32)
        assert arr_k210.size == int(np.prod(out_shape)), f"[{tag}] size {arr_k210.size} != {out_shape}"
        assert np.isfinite(arr_k210).all()

        # Đối chiếu đầu ra INT8 của `.kmodel` với ONNX Runtime FP32 trên đúng giá trị giải lượng tử `deq_in`
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        in_shape = tuple(sess.get_inputs()[0].shape)
        deq_in = (q_min + (sample0_u8.astype(np.float32) / 255.0) * span).reshape(in_shape)
        arr_ort = sess.run(None, {in_name: deq_in})[0].reshape(-1).astype(np.float32)
        mae = float(np.mean(np.abs(arr_k210 - arr_ort)))
        denom = float(np.linalg.norm(arr_k210) * np.linalg.norm(arr_ort))
        cos_sim = float(np.dot(arr_k210, arr_ort) / max(denom, 1e-12)) if denom > 1e-8 else 1.0
        assert mae < 0.08, f"[{tag}] High INT8 quantization MAE={mae:.4f}"
        assert cos_sim > 0.97, f"[{tag}] Low INT8 cosine similarity={cos_sim:.4f}"

        if artifact_dir:
            os.makedirs(artifact_dir, exist_ok=True)
            shutil.copy2(kmodel_p, os.path.join(artifact_dir, f"{tag}.kmodel"))
            shutil.copy2(dot_p, os.path.join(artifact_dir, f"{tag}_ir_lowering.dot"))

        return {
            "kmodel_bytes": os.path.getsize(kmodel_p),
            "working_mem_bytes": working_mem,
            "q_min": round(q_min, 6),
            "q_max": round(q_max, 6),
            "ncc_infer_mae": round(mae, 6),
            "ncc_infer_cos": round(cos_sim, 6),
            "KPUConv2D": ops["KPUConv2D"],
            "QuantizedConv2D": ops["QuantizedConv2D"],
            "KPUUpload": ops["KPUUpload"],
            "Concat": ops["Concat"],
            "ResizeImage": ops["ResizeImage"],
            "StridedSlice": ops["StridedSlice"],
            "QuantizedBinary": ops["QuantizedBinary"],
            "TableLookup1D": ops["TableLookup1D"],
        }
    finally:
        shutil.rmtree(work_d, ignore_errors=True)


def test_07_export_onnx_and_ncc_kmodel_compile_all3():
    import json

    if not os.path.isfile(NCC_EXE):
        print("SKIP ncc.exe compile test: ncc.exe not found")
        return
    tmp_d = tempfile.mkdtemp(prefix="ncc_all3_")
    # Tuân thủ AGENTS.md: mặc định ghi ra thư mục tạm để chạy kiểm thử không bao giờ ghi đè output_k210/
    explicit_out = os.environ.get("OPTA_NEW_ARTIFACT_DIR")
    if explicit_out:
        if os.path.exists(explicit_out) and os.listdir(explicit_out):
            raise FileExistsError(f"Refusing to overwrite non-empty artifact dir: {explicit_out}")
        artifact_dir = explicit_out
    else:
        artifact_dir = os.path.join(tmp_d, "optA_kmodel_verify")
    try:
        torch.manual_seed(707)
        gen = torch.Generator().manual_seed(707)
        h5_p = os.path.join(tmp_d, "calib_src.h5")
        _create_temp_h5(h5_p, n_samples=20, sr=16000, seconds=1.5)

        # 1. A1 RSAN
        m_a1 = K210RSANStreamNet().eval()
        _, bin_a1, _, _ = export_calib_samples(m_a1, h5_p, os.path.join(tmp_d, "cal_a1"), n_samples=4, time_frames=32)
        m_a1.set_export_k210(True)
        onnx_a1 = os.path.join(tmp_d, "optA1_rsan.onnx")
        _export_clean_onnx(m_a1, torch.rand(1, 3, 128, 32, generator=gen), onnx_a1)
        stats_a1 = _compile_and_verify_kmodel(onnx_a1, bin_a1, (1, 1, 128, 32), "optA1_rsan", artifact_dir)
        print("  [ncc OK A1]", stats_a1)

        # 2. A2 Hybrid (Encoder + Decoder)
        m_a2 = K210HybridAttnStreamNet().eval()
        cal_a2_root = os.path.join(tmp_d, "cal_a2")
        _, bin_a2_enc, _, _ = export_calib_samples(m_a2, h5_p, cal_a2_root, n_samples=4, time_frames=32)
        bin_a2_dec = os.path.join(cal_a2_root, "bin_decoder")
        m_a2.set_export_k210(True, part="encoder")
        onnx_a2_enc = os.path.join(tmp_d, "optA2_enc.onnx")
        _export_clean_onnx(m_a2, torch.rand(1, 1, 128, 32, generator=gen), onnx_a2_enc)
        stats_a2_enc = _compile_and_verify_kmodel(onnx_a2_enc, bin_a2_enc, (1, 48, 16, 4), "optA2_enc", artifact_dir)

        m_a2.set_export_k210(True, part="decoder")
        onnx_a2_dec = os.path.join(tmp_d, "optA2_dec.onnx")
        _export_clean_onnx(m_a2, torch.rand(1, m_a2.dec_in_channels, 128, 32, generator=gen), onnx_a2_dec)
        stats_a2_dec = _compile_and_verify_kmodel(onnx_a2_dec, bin_a2_dec, (1, 3, 128, 32), "optA2_dec", artifact_dir)
        c_weights_bin = os.path.join(artifact_dir, "optA2_c_attn_gru.bin")
        m_a2.seq_bottleneck.export_c_weights_flat().numpy().astype(np.float32).tofile(c_weights_bin)
        print("  [ncc OK A2 Enc]", stats_a2_enc, "[A2 Dec]", stats_a2_dec)

        # 3. A3 CSS Wide T=64
        m_a3 = K210CSSWideNet(history_frames=48, new_frames=16).eval()
        _, bin_a3, _, _ = export_calib_samples(m_a3, h5_p, os.path.join(tmp_d, "cal_a3"), n_samples=4, time_frames=64)
        m_a3.set_export_k210(True)
        onnx_a3 = os.path.join(tmp_d, "optA3_css_t64.onnx")
        _export_clean_onnx(m_a3, torch.rand(1, 3, 128, 64, generator=gen), onnx_a3)
        stats_a3 = _compile_and_verify_kmodel(onnx_a3, bin_a3, (1, 3, 128, 64), "optA3_css_t64", artifact_dir)
        print("  [ncc OK A3]", stats_a3)

        report = {
            "optA1_rsan": {**stats_a1, "params": sum(p.numel() for p in m_a1.parameters())},
            "optA2_hybrid": {
                "total_params": sum(p.numel() for p in m_a2.parameters()),
                "encoder_params": sum(p.numel() for p in m_a2.encoder.parameters()),
                "c_fpu_bottleneck_params": sum(p.numel() for p in m_a2.seq_bottleneck.parameters()),
                "decoder_params": sum(p.numel() for p in m_a2.decoder.parameters()),
                "encoder_kmodel": stats_a2_enc,
                "decoder_kmodel": stats_a2_dec,
            },
            "optA3_css_t64": {**stats_a3, "params": sum(p.numel() for p in m_a3.parameters())},
        }
        Path(os.path.join(artifact_dir, "optA_kmodel_ir_report.json")).write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
    finally:
        shutil.rmtree(tmp_d, ignore_errors=True)


def test_08_riscv64_firmware_cross_compile_all_modes():
    sdk_dir = r"D:\k210_toolchain\sdk"
    tc_bin = r"D:\k210_toolchain\kendryte-toolchain\bin"
    cmake_exe = shutil.which("cmake")
    artifact_dir = os.path.join(ROOT, "output_k210", "optA_kmodel_verify")
    if not (
        os.path.isdir(sdk_dir)
        and os.path.isfile(os.path.join(tc_bin, "riscv64-unknown-elf-gcc.exe"))
        and cmake_exe is not None
        and os.path.isfile(os.path.join(artifact_dir, "optA1_rsan.kmodel"))
    ):
        print("SKIP RISC-V firmware cross-compile: K210 SDK/toolchain or kmodels not found")
        return

    build_fw_py = os.path.join(ROOT, "k210_firmware", "c", "build_firmware.py")
    tmp_d = tempfile.mkdtemp(prefix="k210_fw_all_")
    created_src_dirs = []
    try:
        cases = [
            (
                "ar_rgb",
                "fw_test_ar_rgb",
                [
                    "--mode", "ar_rgb",
                    "--kmodel", os.path.join(artifact_dir, "optA1_rsan.kmodel"),
                ],
            ),
            (
                "opt_a1",
                "fw_test_opt_a1",
                [
                    "--mode", "opt_a1",
                    "--kmodel", os.path.join(artifact_dir, "optA1_rsan.kmodel"),
                ],
            ),
            (
                "opt_a2",
                "fw_test_opt_a2",
                [
                    "--mode", "opt_a2",
                    "--kmodel", os.path.join(artifact_dir, "optA2_enc.kmodel"),
                    "--kmodel2", os.path.join(artifact_dir, "optA2_dec.kmodel"),
                    "--c_weights", os.path.join(artifact_dir, "optA2_c_attn_gru.bin"),
                ],
            ),
            (
                "opt_a3",
                "fw_test_opt_a3",
                [
                    "--mode", "opt_a3",
                    "--kmodel", os.path.join(artifact_dir, "optA3_css_t64.kmodel"),
                ],
            ),
        ]
        for mode_name, proj_name, extra_args in cases:
            b_dir = os.path.join(tmp_d, f"build_{proj_name}")
            created_src_dirs.append(os.path.join(sdk_dir, "src", proj_name))
            cmd = [
                sys.executable,
                build_fw_py,
                "--sdk", sdk_dir,
                "--toolchain", tc_bin,
                "--proj_name", proj_name,
                "--build_dir", b_dir,
                *extra_args,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            assert res.returncode == 0, f"[{mode_name}] firmware build failed:\n{res.stdout}\n{res.stderr}"
            bin_p = os.path.join(b_dir, f"{proj_name}.bin")
            assert os.path.isfile(bin_p), f"[{mode_name}] missing {bin_p}"
            bin_sz = os.path.getsize(bin_p)
            assert 50_000 < bin_sz < 4 * 1024 * 1024, f"[{mode_name}] unexpected .bin size {bin_sz}"
            print(f"  [RISC-V FW OK {mode_name}] {proj_name}.bin = {bin_sz:,} B")
    finally:
        for sd in created_src_dirs:
            shutil.rmtree(sd, ignore_errors=True)
        shutil.rmtree(tmp_d, ignore_errors=True)


def test_09_a1_v2_config_and_eval_roundtrip():
    rel_cfg = "configs/distill-k210-optA1-rsan-v2-a100.yml"
    cfg_path = os.path.join(ROOT, rel_cfg)
    tmp_d = tempfile.mkdtemp(prefix="lit_optA1_v2_")
    try:
        h5_p = os.path.join(tmp_d, "mini_data.h5")
        _create_temp_h5(h5_p, n_samples=20, sr=16000, seconds=1.5)
        gen = torch.Generator().manual_seed(91)
        batch_16k = (
            0.05 * torch.randn(2, 24000, generator=gen),
            0.03 * torch.randn(2, 3, 24000, generator=gen),
        )
        with open(cfg_path, encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        assert cfg["sequence"]["oracle_feedback"]["follow_warmup_epochs"] == 5
        assert cfg["sequence"]["oracle_feedback"]["follow_ramp_epochs"] == 5
        assert abs(cfg["sequence"]["oracle_feedback"]["follow_batch_ratio"] - 0.6) < 1e-9
        assert cfg["distill"]["qat_start_epoch"] == 10
        cfg["distill"]["enabled"] = False

        import look2hear.models
        model_cls = getattr(look2hear.models, cfg["audionet"]["audionet_name"])
        net_cfg = dict(cfg["audionet"]["audionet_config"])
        sr = int(net_cfg.pop("sample_rate", 8000))
        model = model_cls(sample_rate=sr, **net_cfg)
        lit = DistillLightningModule(audio_model=model, teacher_model=None, config=cfg)

        # Epoch 0 (warm-up) + Epoch 9 (full follow_batch_ratio=0.6)
        lit.train()
        lit.audio_model.set_qat(False)
        loss_warm = lit.training_step(batch_16k, 0)["loss"]
        assert torch.isfinite(loss_warm)
        loss_warm.backward()
        lit.zero_grad()
        loss_ramp = lit._sequence_objective(batch_16k, use_teacher=True, epoch_override=9)
        assert torch.isfinite(loss_ramp)
        loss_ramp.backward()

        lit.eval()
        val_out = lit.validation_step(batch_16k, 0, dataloader_idx=0)
        assert torch.isfinite(val_out["val_loss"])

        pth_path = os.path.join(tmp_d, "optA1_v2.pth")
        csv_path = os.path.join(tmp_d, "optA1_v2.csv")
        torch.save(lit.audio_model.serialize(), pth_path)
        summary = evaluate_k210_model(
            ckpt_path=pth_path,
            conf_dir=cfg_path,
            h5_path=h5_p,
            split="test",
            max_samples=1,
            save_csv=csv_path,
            device_str="cpu",
        )
        assert np.isfinite(summary["sisnri_avg"])
        assert np.isfinite(summary["ora256_sisnri_avg"])
    finally:
        shutil.rmtree(tmp_d, ignore_errors=True)


if __name__ == "__main__":
    torch.set_num_threads(min(4, os.cpu_count() or 4))
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name, flush=True)
