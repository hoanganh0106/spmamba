#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Xuất mô hình Student K210U2StreamNet / K210U2SepNet sang định dạng ONNX tĩnh + dữ liệu hiệu chuẩn cho K210.

Sau khi huấn luyện xong trên cụm DGX A100, chạy lệnh:
    python export_k210.py \\
        --ckpt output_k210/a100_sequence_deploy/best_sequence.ckpt \\
        --h5_path data/data_30h.h5 \\
        --out_onnx k210_u2stream_t32.onnx \\
        --time_frames 32 \\
        --calib_dir calib_sequence

Hoặc kiểm tra xuất đồ thị ONNX trước khi train (dùng trọng số ngẫu nhiên):
    python export_k210.py --dummy --arch K210U2StreamNet --time_frames 32 --out_onnx k210_u2stream_t32.onnx
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Tuple, Union

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
import torch.nn as nn

import look2hear.models
from look2hear.models.k210_option_a import (
    K210CSSWideNet,
    K210HybridAttnStreamNet,
    K210RSANStreamNet,
)
from look2hear.models.k210_u2net import K210U2SepNet
from look2hear.models.k210_u2net_stream import K210U2StreamNet
from look2hear.models.k210_unet import Resampler16kTo8k

K210ModelType = Union[
    K210U2StreamNet,
    K210U2SepNet,
    K210RSANStreamNet,
    K210HybridAttnStreamNet,
    K210CSSWideNet,
]


def validate_export_shape(model, time_frames):
    if time_frames <= 0 or time_frames % 16:
        raise ValueError('Export time_frames must be a positive multiple of 16')
    if isinstance(model, (K210U2StreamNet, K210RSANStreamNet, K210HybridAttnStreamNet)) and time_frames != 32:
        raise ValueError('T32 streaming contract requires exactly time_frames=32')
    if isinstance(model, K210CSSWideNet) and time_frames != model.window_frames:
        raise ValueError(f'K210CSSWideNet requires time_frames={model.window_frames}, got {time_frames}')

ALLOWED_KPU_LEAF_TYPES = (
    nn.Conv2d,
    nn.BatchNorm2d,
    nn.ReLU,
    nn.ReLU6,
    nn.LeakyReLU,
    nn.Sigmoid,
    nn.MaxPool2d,
    nn.AvgPool2d,
    nn.Upsample,
)


def audit_k210_kpu_compatibility(model: K210ModelType) -> None:
    """Kiểm tra nghiêm ngặt mọi lớp trong lõi mạng trước khi xuất sang nncase."""
    if isinstance(model, (K210RSANStreamNet, K210CSSWideNet)):
        core_modules = [("core", model.core)]
    elif isinstance(model, K210HybridAttnStreamNet):
        core_modules = [("encoder", model.encoder), ("decoder", model.decoder)]
    else:
        core_modules = [
            ("enc1", model.enc1),
            ("pool1", model.pool1),
            ("enc2", model.enc2),
            ("pool2", model.pool2),
            ("enc3", model.enc3),
            ("pool3", model.pool3),
            ("bottleneck", model.bottleneck),
            ("up3", model.up3),
            ("dec3", model.dec3),
            ("up2", model.up2),
            ("dec2", model.dec2),
            ("up1", model.up1),
            ("dec1", model.dec1),
            ("head", model.head),
        ]
    for prefix, root_mod in core_modules:
        if hasattr(root_mod, "enc1") and hasattr(root_mod.enc1, "conv_in"):
            entry_ch = int(root_mod.enc1.conv_in.conv.in_channels)
            if not (1 <= entry_ch <= 1024):
                raise ValueError(
                    f"[K210 Audit FAIL] '{prefix}' có in_channels={entry_ch} ngoài giới hạn phần cứng KPU (1..1024)!"
                )
        for sub_name, mod in root_mod.named_modules():
            if len(list(mod.children())) > 0:
                continue
            full_name = f"{prefix}.{sub_name}" if sub_name else prefix
            if not isinstance(mod, ALLOWED_KPU_LEAF_TYPES):
                raise TypeError(
                    f"[K210 Audit FAIL] Lớp '{full_name}' ({type(mod).__name__}) "
                    "không nằm trong danh sách hỗ trợ phần cứng của KPU K210!"
                )
            if isinstance(mod, nn.Conv2d):
                kh, kw = mod.kernel_size
                if (kh, kw) not in ((1, 1), (3, 3)):
                    raise ValueError(
                        f"[K210 Audit FAIL] Conv2d '{full_name}' có kernel_size={(kh, kw)}. "
                        "KPU K210 chỉ hỗ trợ phần cứng cho kernel 1x1 và 3x3!"
                    )
                if tuple(mod.dilation) != (1, 1):
                    raise ValueError(
                        f"[K210 Audit FAIL] Conv2d '{full_name}' có dilation={mod.dilation}. "
                        "KPU K210 chỉ tăng tốc dilation=(1, 1)!"
                    )
                if mod.groups > 1 and (kh, kw) != (3, 3):
                    raise ValueError(
                        f"[K210 Audit FAIL] Depthwise/Grouped Conv2d '{full_name}' có groups={mod.groups}, "
                        f"kernel_size={(kh, kw)}. nncase v0.2.0 chỉ hỗ trợ Depthwise ở kernel 3x3!"
                    )


def load_student_for_export(
    ckpt_path: str | None,
    dummy: bool = False,
    arch: str = "K210U2StreamNet",
    conf_dir: str | None = None,
) -> K210ModelType:
    """Nạp K210U2StreamNet / Option-A từ best_model.pth, Lightning .ckpt, hoặc khởi tạo mới nếu dummy=True."""
    if dummy or ckpt_path is None:
        if conf_dir and os.path.isfile(conf_dir):
            import yaml

            with open(conf_dir, encoding="utf-8") as fh:
                y_conf = yaml.safe_load(fh) or {}
            audionet_sec = y_conf.get("audionet", {})
            model_name = audionet_sec.get("audionet_name", arch)
            net_cfg = dict(audionet_sec.get("audionet_config", {}))
            sample_rate = net_cfg.pop("sample_rate", 8000)
            model_cls = getattr(look2hear.models, model_name, K210U2StreamNet)
            model = model_cls(sample_rate=sample_rate, **net_cfg)
            model.eval()
            return model
        model_cls = getattr(look2hear.models, arch, K210U2StreamNet)
        model = model_cls(sample_rate=8000)
        model.eval()
        return model

    try:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        raw = torch.load(ckpt_path, map_location="cpu")

    # Trường hợp 1: file best_model.pth do BaseModel.serialize() lưu
    if "model_args" in raw and "state_dict" in raw:
        args = dict(raw["model_args"])
        sample_rate = args.pop("sample_rate", 8000)
        model_name = raw.get("model_name")
        if not model_name:
            model_name = "K210U2StreamNet" if "frontend" in args else "K210U2SepNet"
        model_cls = getattr(look2hear.models, model_name, K210U2StreamNet)
        model = model_cls(sample_rate=sample_rate, **args)
        model.load_state_dict(raw["state_dict"], strict=True)
        model.eval()
        return model

    # Trường hợp 2: file .ckpt của PyTorch Lightning
    if "state_dict" in raw:
        t_conf = raw.get("training_config", {})
        if (not t_conf or "audionet" not in t_conf) and conf_dir and os.path.isfile(conf_dir):
            import yaml

            with open(conf_dir, encoding="utf-8") as fh:
                t_conf = yaml.safe_load(fh) or {}
        audionet_sec = t_conf.get("audionet", {})
        model_name = audionet_sec.get("audionet_name", arch)
        net_cfg = dict(audionet_sec.get("audionet_config", {}))
        sample_rate = net_cfg.pop("sample_rate", 8000)
        model_cls = getattr(look2hear.models, model_name, K210U2SepNet)
        model = model_cls(sample_rate=sample_rate, **net_cfg)
        clean_sd = {}
        for k, v in raw["state_dict"].items():
            if k.startswith("audio_model."):
                clean_sd[k[len("audio_model.") :]] = v
            elif not k.startswith("resampler.") and not k.startswith("pit_aligner."):
                clean_sd[k] = v
        strict_load = isinstance(
            model,
            (K210U2StreamNet, K210RSANStreamNet, K210HybridAttnStreamNet, K210CSSWideNet),
        )
        model.load_state_dict(clean_sd, strict=strict_load)
        model.eval()
        return model

    raise ValueError(f"Không nhận diện được định dạng checkpoint tại: {ckpt_path}")


def load_student_checkpoint(ckpt_path: str | None, conf_dir: str | None = None) -> K210ModelType:
    """Hàm tiện ích nạp checkpoint cho eval_k210.py (hỗ trợ cả embedded training_config lẫn --conf_dir)."""
    return load_student_for_export(ckpt_path=ckpt_path, dummy=(ckpt_path is None), conf_dir=conf_dir)


def export_calib_samples(
    model: K210ModelType,
    h5_path: str | None,
    calib_dir: str,
    n_samples: int = 100,
    time_frames: int = 32,
) -> Tuple[int, str, float, float]:
    """Sinh tập dữ liệu hiệu chuẩn (Calibration dataset) cho nncase PTQ/QAT INT8 và lưu input_min, input_max."""
    if isinstance(model, (K210U2StreamNet, K210RSANStreamNet, K210HybridAttnStreamNet, K210CSSWideNet)):
        req_t = model.window_frames if isinstance(model, K210CSSWideNet) else 32
        if time_frames != req_t or not h5_path or not os.path.isfile(h5_path):
            raise ValueError(f'Sequence calibration requires T={req_t} and real H5 data; no synthetic fallback')
        import h5py
        from k210_streaming.calibration import export_sequence_calibration, h5_waveforms
        prev_export = bool(getattr(model, "export_k210", False))
        prev_part = getattr(model, "export_part", "encoder")
        if hasattr(model, "set_export_k210"):
            model.set_export_k210(False) if not isinstance(model, K210HybridAttnStreamNet) else model.set_export_k210(False, part=prev_part)
        try:
            with h5py.File(h5_path, 'r') as data:
                source_rate = int(data.attrs['sample_rate'])
            return export_sequence_calibration(model, h5_waveforms(h5_path, source_rate), calib_dir, n_samples)
        finally:
            if hasattr(model, "set_export_k210"):
                model.set_export_k210(prev_export) if not isinstance(model, K210HybridAttnStreamNet) else model.set_export_k210(prev_export, part=prev_part)
    out_dir = Path(calib_dir)
    npy_dir = out_dir / "npy"
    bin_dir = out_dir / "bin"
    npy_dir.mkdir(parents=True, exist_ok=True)
    bin_dir.mkdir(parents=True, exist_ok=True)

    resampler = Resampler16kTo8k()
    saved = 0
    all_mins = []
    all_maxs = []

    wav_8k_len = max((time_frames + 2) * model.stride, 8000)
    wav_16k_len = wav_8k_len * 2

    if h5_path and os.path.isfile(h5_path):
        import h5py

        print(f"[Calibration] Đang trích xuất {n_samples} mẫu phổ từ {h5_path}...")
        with h5py.File(h5_path, "r") as f:
            if "mixture_ids" in f:
                mids = [
                    m.decode("utf-8") if isinstance(m, bytes) else str(m)
                    for m in f["mixture_ids"][:n_samples]
                ]
            else:
                mids = list(f["mixtures"].keys())[:n_samples]

            for idx, mid in enumerate(mids):
                mix_np = f["mixtures"][mid]["mix"][:wav_16k_len]
                wav_16k = torch.from_numpy(np.asarray(mix_np, dtype=np.float32)).unsqueeze(0)
                with torch.no_grad():
                    wav_8k = resampler(wav_16k)
                    std = wav_8k.std(dim=-1, keepdim=True).clamp(min=model.eps)
                    _, _, feat = model.compute_stft_feature(wav_8k / std)
                    feat_crop = feat[:, :, : model.n_freqs_net, :time_frames]
                    if feat_crop.shape[-1] < time_frames:
                        pad = time_frames - feat_crop.shape[-1]
                        feat_crop = torch.nn.functional.pad(feat_crop, (0, pad))
                    arr = feat_crop.squeeze(0).cpu().numpy().astype(np.float32)  # [1, 128, time_frames]

                all_mins.append(float(arr.min()))
                all_maxs.append(float(arr.max()))
                np.save(npy_dir / f"calib_{idx:04d}.npy", arr)
                arr.tofile(bin_dir / f"calib_{idx:04d}.bin")
                saved += 1
    else:
        # Thử dùng các file wav mẫu có sẵn trong output_k210/demo_audio hoặc mixdata nếu không có h5_path
        demo_wavs = (
            list(Path("output_k210").rglob("*mix*.wav")) if Path("output_k210").exists() else []
        ) + (
            list(Path("mixdata").rglob("*.wav")) if Path("mixdata").exists() else []
        )
        if demo_wavs:
            import soundfile as sf
            print(f"[Calibration] Trích xuất {n_samples} khung phổ thực tế từ {len(demo_wavs)} file mix.wav...")
            rng = np.random.default_rng(42)
            for idx in range(n_samples):
                w_path = demo_wavs[idx % len(demo_wavs)]
                wav_np, sr = sf.read(str(w_path), dtype="float32")
                if wav_np.ndim > 1:
                    wav_np = wav_np[:, 0]
                wav_t = torch.from_numpy(wav_np).unsqueeze(0)
                if sr == 16000:
                    wav_t = resampler(wav_t)
                with torch.no_grad():
                    std = wav_t.std(dim=-1, keepdim=True).clamp(min=model.eps)
                    _, _, feat = model.compute_stft_feature(wav_t / std)
                    total_t = feat.shape[-1]
                    start_t = int(rng.integers(0, max(1, total_t - time_frames)))
                    feat_crop = feat[:, :, : model.n_freqs_net, start_t : start_t + time_frames]
                    if feat_crop.shape[-1] < time_frames:
                        pad = time_frames - feat_crop.shape[-1]
                        feat_crop = torch.nn.functional.pad(feat_crop, (0, pad))
                    arr = feat_crop.squeeze(0).cpu().numpy().astype(np.float32)
                all_mins.append(float(arr.min()))
                all_maxs.append(float(arr.max()))
                np.save(npy_dir / f"calib_{idx:04d}.npy", arr)
                arr.tofile(bin_dir / f"calib_{idx:04d}.bin")
                saved += 1
        else:
            print(
                f"[Calibration] Không có --h5_path hợp lệ; sinh {n_samples} mẫu phổ chuẩn hóa Z-score..."
            )
            rng = np.random.default_rng(42)
            for idx in range(n_samples):
                arr = np.clip(
                    rng.standard_normal((1, model.n_freqs_net, time_frames)), -1.5, 4.5
                ).astype(np.float32)
                all_mins.append(float(arr.min()))
                all_maxs.append(float(arr.max()))
                np.save(npy_dir / f"calib_{idx:04d}.npy", arr)
                arr.tofile(bin_dir / f"calib_{idx:04d}.bin")
                saved += 1

    input_min = float(min(all_mins)) if all_mins else -1.535
    input_max = float(max(all_maxs)) if all_maxs else 5.072
    meta_path = out_dir / "k210_quant_meta.json"
    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump(
            {
                "input_min": input_min,
                "input_max": input_max,
                "time_frames": time_frames,
                "freq_bins": model.n_freqs_net,
                "n_samples": saved,
            },
            mf,
            indent=2,
        )
    return saved, str(bin_dir), input_min, input_max


def _export_clean_onnx(
    module: nn.Module,
    dummy_input: torch.Tensor,
    out_onnx: str,
    input_name: str = "input_mag",
    output_name: str = "output_masks",
) -> None:
    try:
        torch.onnx.export(
            module,
            dummy_input,
            out_onnx,
            export_params=True,
            opset_version=11,
            do_constant_folding=True,
            input_names=[input_name],
            output_names=[output_name],
            dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            module,
            dummy_input,
            out_onnx,
            export_params=True,
            opset_version=11,
            do_constant_folding=True,
            input_names=[input_name],
            output_names=[output_name],
        )

    try:
        import onnx
        from onnx import shape_inference

        m_onnx = onnx.load(out_onnx)
        id_map = {}
        new_nodes = []
        for node in m_onnx.graph.node:
            if node.op_type == "Identity":
                src = id_map.get(node.input[0], node.input[0])
                id_map[node.output[0]] = src
            else:
                for idx, inp in enumerate(node.input):
                    if inp in id_map:
                        node.input[idx] = id_map[inp]
                new_nodes.append(node)
        graph_out_names = {o.name for o in m_onnx.graph.output}
        for out_name, src_name in list(id_map.items()):
            if out_name in graph_out_names:
                for node in new_nodes:
                    for idx, o in enumerate(node.output):
                        if o == src_name:
                            node.output[idx] = out_name
        del m_onnx.graph.node[:]
        m_onnx.graph.node.extend(new_nodes)
        del m_onnx.graph.value_info[:]
        m_onnx = shape_inference.infer_shapes(m_onnx)
        onnx.save(m_onnx, out_onnx)
        print(f"[OK] Đã làm sạch các nút Identity và suy diễn kích thước ONNX: {out_onnx}")
    except Exception as exc:
        print(f"[Cảnh báo] Không thể chạy hậu xử lý ONNX Identity: {exc}")

    try:
        import onnx
        from onnxsim import simplify

        onnx_model = onnx.load(out_onnx)
        model_simp, check = simplify(onnx_model)
        if check:
            onnx.save(model_simp, out_onnx)
            print(f"[OK] Đã tối ưu hoá đồ thị bằng onnx-simplifier: {out_onnx}")
    except ImportError:
        pass


def main():
    ap = argparse.ArgumentParser(description="Xuất K210U2StreamNet / K210U2SepNet sang ONNX + Calibration cho nncase")
    ap.add_argument("--ckpt", default=None, help="Đường dẫn tới best_model.pth hoặc .ckpt")
    ap.add_argument("--dummy", action="store_true", help="Xuất thử với trọng số ngẫu nhiên")
    ap.add_argument("--ar_rgb", action="store_true", help="Bật chế độ 3 kênh tự hồi quy RGB [Mix, Prev_Mask1, Prev_Mask2] khi dùng --dummy")
    ap.add_argument("--arch", default="K210U2StreamNet", help="Tên kiến trúc khi dùng --dummy (mặc định K210U2StreamNet)")
    ap.add_argument("--out_onnx", default="k210_u2sep_t32.onnx", help="Tên file ONNX đầu ra")
    ap.add_argument("--time_frames", type=int, default=32, help="Số khung thời gian tĩnh (mặc định 32 ~ 0.512s @ 8kHz)")
    ap.add_argument("--h5_path", default=None, help="Đường dẫn data.h5 để trích mẫu Calibration INT8")
    ap.add_argument("--calib_dir", default="k210_calib", help="Thư mục lưu mẫu Calibration")
    ap.add_argument("--calib_samples", type=int, default=100, help="Số mẫu Calibration")
    ap.add_argument('--skip_calibration', action='store_true', help='Export graph only; no INT8 calibration claim')
    args = ap.parse_args()

    if args.time_frames % 16 != 0:
        raise ValueError(f"--time_frames phải chia hết cho 16 (nhận {args.time_frames})")

    if args.dummy and args.ar_rgb:
        model_cls = getattr(look2hear.models, args.arch, K210U2StreamNet)
        model = model_cls(sample_rate=8000, autoregressive_rgb=True).eval()
    else:
        model = load_student_for_export(args.ckpt, dummy=args.dummy, arch=args.arch)
    validate_export_shape(model, args.time_frames)
    audit_k210_kpu_compatibility(model)

    total_params = sum(p.numel() for p in model.parameters())
    freq_bins = model.n_freqs_net
    t_frames = args.time_frames
    in_ch = int(getattr(model, "in_channels", 1))

    # Bật chế độ xuất phần lõi KPU (tách bỏ STFT/iSTFT và tắt nhánh FakeQuant QAT)
    if hasattr(model, "set_export_k210"):
        model.set_export_k210(True)
    else:
        model.export_k210 = True
    model.eval()

    if isinstance(model, K210HybridAttnStreamNet):
        out_p = Path(args.out_onnx)
        stem = str(out_p.with_suffix(""))
        enc_onnx = args.out_onnx
        dec_onnx = f"{stem}_decoder.onnx"
        c_npz = f"{stem}_c_attn_gru.npz"
        c_bin = f"{stem}_c_attn_gru.bin"
        c_hdr = f"{stem}_c_attn_gru_weights.h"
        dec_in_ch = int(getattr(model, "dec_in_channels", 4))

        model.set_export_k210(True, part="encoder")
        dummy_enc = torch.rand(1, 1, freq_bins, t_frames, dtype=torch.float32)
        with torch.no_grad():
            out_enc = model(dummy_enc)
        _export_clean_onnx(model, dummy_enc, enc_onnx, input_name="input_mix", output_name="latent_16x4")

        model.set_export_k210(True, part="decoder")
        dummy_dec = torch.rand(1, dec_in_ch, freq_bins, t_frames, dtype=torch.float32)
        with torch.no_grad():
            out_dec = model(dummy_dec)
        _export_clean_onnx(model, dummy_dec, dec_onnx, input_name="input_mix_guide", output_name="output_masks")

        c_weights = {k: v.numpy() for k, v in model.seq_bottleneck.export_c_weights_dict().items()}
        np.savez(c_npz, **c_weights)
        c_flat = model.seq_bottleneck.export_c_weights_flat().numpy().astype(np.float32)
        c_flat.tofile(c_bin)
        with open(c_hdr, "w", encoding="ascii") as hf:
            hf.write("#include \"sep_core.h\"\n")
            hf.write(f"/* Generated from {type(model).__name__} ({c_flat.size} float32 values) */\n")
            hf.write("const float g_hybrid_weights_flat[] = {\n")
            for i in range(0, c_flat.size, 8):
                vals = ", ".join(f"{float(v):.8e}f" for v in c_flat[i : i + 8])
                hf.write(f"    {vals},\n")
            hf.write("};\n")
        Path(args.out_onnx + '.frontend.json').write_text(
            json.dumps(model.frontend.to_dict(), indent=2), encoding='utf-8'
        )
        print("=" * 68)
        print("KIỂM TRA ĐỒ THỊ HYBRID K210 (ENCODER + C ATTN/GRU + DECODER)")
        print("=" * 68)
        print(f"  Tổng số tham số       : {total_params:,} params")
        print(f"  Encoder ONNX          : {enc_onnx} {list(dummy_enc.shape)} -> {list(out_enc.shape)}")
        print(f"  C Bottleneck Weights  : {c_bin} ({c_flat.nbytes:,} B), {c_hdr}, {c_npz}")
        print(f"  Decoder ONNX          : {dec_onnx} {list(dummy_dec.shape)} -> {list(out_dec.shape)}")
        if args.skip_calibration:
            return
        saved_cnt, bin_dir, in_min, in_max = export_calib_samples(
            model=model,
            h5_path=args.h5_path,
            calib_dir=args.calib_dir,
            n_samples=args.calib_samples,
            time_frames=t_frames,
        )
        dec_bin_dir = str(Path(args.calib_dir) / "bin_decoder")
        print(f"[OK] Đã lưu {saved_cnt} mẫu hiệu chuẩn Hybrid tại: {bin_dir} & {dec_bin_dir} (Range: [{in_min:.3f}, {in_max:.3f}])")
        print(
            f"  ncc compile {enc_onnx} optA2_enc.kmodel -i onnx -t k210 --dataset {bin_dir} --dataset-format raw --input-type uint8\n"
            f"  ncc compile {dec_onnx} optA2_dec.kmodel -i onnx -t k210 --dataset {dec_bin_dir} --dataset-format raw --input-type uint8"
        )
        return

    dummy_input = torch.randn(1, in_ch, freq_bins, t_frames, dtype=torch.float32)
    with torch.no_grad():
        dummy_out = model(dummy_input)

    print("=" * 68)
    print("KIỂM TRA ĐỒ THỊ K210 KPU TRƯỚC KHI XUẤT ONNX")
    print("=" * 68)
    print(f"  Kiến trúc             : {type(model).__name__} (export_k210=True)")
    print(f"  Tổng số tham số       : {total_params:,} params (~{total_params / 1024:.1f} KB INT8)")
    print(f"  Input Tensor (NCHW)   : {list(dummy_input.shape)} (float32)")
    print(f"  Output Tensor (Masks) : {list(dummy_out.shape)} (float32)")
    print('  Python operator precheck: PASS; compiler partition and board performance remain unverified')

    _export_clean_onnx(model, dummy_input, args.out_onnx)
    print(f"\n[OK] Đã xuất file ONNX tại: {args.out_onnx}")

    if hasattr(model, "frontend"):
        Path(args.out_onnx + '.frontend.json').write_text(
            json.dumps(model.frontend.to_dict(), indent=2), encoding='utf-8')
    if args.skip_calibration:
        return
    saved_cnt, bin_dir, in_min, in_max = export_calib_samples(
        model=model,
        h5_path=args.h5_path,
        calib_dir=args.calib_dir,
        n_samples=args.calib_samples,
        time_frames=t_frames,
    )
    print(f"[OK] Đã lưu {saved_cnt} mẫu hiệu chuẩn tại: {bin_dir} (Range: [{in_min:.3f}, {in_max:.3f}])")

    print("\n" + "=" * 68)
    print("LỆNH BIÊN DỊCH SANG .KMODEL BẰNG NNCASE (v0.2.0-beta4)")
    print("=" * 68)
    print(
        f"  ncc compile {args.out_onnx} k210_sep3_t32_u8.kmodel \\\n"
        f"      -i onnx -t k210 \\\n"
        f"      --dataset {bin_dir} \\\n"
        f"      --dataset-format raw \\\n"
        f"      --input-type uint8"
    )
    print("=" * 68)


if __name__ == "__main__":
    main()
