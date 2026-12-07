"""Kiểm tra firmware C trên board K210 qua UART (giao thức trong k210_firmware/c/main.c).

1. Reset board (chân DTR), chờ dòng READY, đặt tốc độ UART.
2. Dựng hỗn hợp 3 giọng KUL khô (mỗi giọng RMS 0.012), cắt khối 16+16 khung, lượng tử đầu vào
   theo compiler_quant.json rồi gửi lệnh B32AR từng khối.
3. So mặt nạ board với PyTorch chạy cùng đầu vào đã lượng tử (đường FeedbackState), đo kpu_ms /
   chip_ms do board báo, và tính SI-SNRi (hoán vị tốt nhất cho cả đoạn) cho cả board lẫn PyTorch.

Dùng: python board_check_c_firmware.py --ckpt <ckpt> --qmeta <compiler_quant.json> [--seconds 40]
"""
import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import serial
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from gb_feedback_probe import load_model, read_8k, si_snr  # noqa: E402
from k210_streaming.frontend import analyze, features, synthesize  # noqa: E402
from k210_streaming.pipeline import FeedbackState  # noqa: E402


class Board:
    def __init__(self, port, baud):
        self.s = serial.Serial()
        self.s.port, self.s.baudrate, self.s.timeout = port, 115200, 0.2
        self.s.dtr = False
        self.s.rts = False
        self.s.open()
        self.s.dtr = True
        time.sleep(0.2)
        self.s.dtr = False
        print("ready:", self.line("READY", 15))
        if baud != 115200:
            self.s.write(f"BAUD|{baud}\n".encode())
            print(self.line("BAUD", 3))
            time.sleep(0.1)
            self.s.baudrate = baud
            time.sleep(0.1)
        self.s.write(b"PING\n")
        print(self.line("PONG", 3))

    def line(self, prefix, timeout):
        buf, t0 = b"", time.time()
        while time.time() - t0 < timeout:
            buf += self.s.read(1)
            if buf.endswith(b"\n"):
                text = buf.decode("latin-1").strip()
                if text.startswith(prefix) or text.startswith("M_ERR"):
                    return text
                buf = b""
        raise TimeoutError(f"no {prefix} line")

    def exact(self, n, timeout=10):
        buf, t0 = b"", time.time()
        while len(buf) < n and time.time() - t0 < timeout:
            buf += self.s.read(n - len(buf))
        if len(buf) != n:
            raise TimeoutError(f"got {len(buf)}/{n} bytes")
        return buf

    def command(self, text, prefix):
        self.s.write(text.encode() + b"\n")
        return self.line(prefix, 5)

    def block(self, mix_u8):
        self.s.write(b"B32AR\n" + mix_u8.tobytes())
        head = self.line("R32", 10)
        if head.startswith("M_ERR"):
            raise RuntimeError(head)
        _, max_m, kpu_ms, chip_ms, _ = head.split("|")
        masks = np.frombuffer(self.exact(3 * 128 * 32), dtype=np.uint8).reshape(3, 128, 32)
        return masks.astype(np.float32) / 255.0 * float(max_m), float(kpu_ms), float(chip_ms)


def kul_mixture(seconds, rms=0.012):
    kul = os.path.join(ROOT, "data_kul_aad")
    tracks = [read_8k(os.path.join(kul, f)) for f in
              ("part3_track1_dry_8k.wav", "part3_track2_dry_8k.wav", "part4_track1_dry_8k.wav")]
    n = seconds * 8000
    src = np.stack([tracks[0][:n], tracks[1][:n], np.roll(tracks[2], 45 * 8000)[:n]])
    src = src / (np.sqrt((src ** 2).mean(axis=1, keepdims=True)) + 1e-9) * rms
    return src.sum(axis=0).astype(np.float32), src.astype(np.float32)


def score(spec, masks, mix, refs, cfg):
    est = synthesize(spec.unsqueeze(1) * F.pad(torch.from_numpy(masks)[None], (0, 0, 0, 1)),
                     mix.shape[-1], cfg)[0].numpy()
    base = np.mean([si_snr(mix, r) for r in refs])
    return max(np.mean([si_snr(est[p[i]], refs[i]) for i in range(3)])
               for p in itertools.permutations(range(3))) - base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--qmeta", required=True)
    ap.add_argument("--port", default="COM4")
    ap.add_argument("--baud", type=int, default=500000)
    ap.add_argument("--seconds", type=int, default=40)
    args = ap.parse_args()

    q = json.load(open(args.qmeta, encoding="utf-8"))
    q_min, q_max = float(q["q_min"]), float(q["q_max"])
    scale = np.float32((q_max - q_min) / 255.0)
    model = load_model(args.ckpt)
    model.set_export_k210(True)
    cfg = model.frontend

    mix, refs = kul_mixture(args.seconds)
    spec = analyze(torch.from_numpy(mix)[None], cfg)
    feat = features(spec, cfg)
    count = feat.shape[-1]
    padded = F.pad(feat, (16, (-count) % 16), value=0.0)[0, 0].numpy()

    board = Board(args.port, args.baud)
    print(board.command(f"QRANGE|{q_min:.9f}|{q_max:.9f}", "QRANGE"))
    print(board.command("PROFILE|1" if model.profile_feedback else "PROFILE|0", "PROFILE"))
    print(board.command("RESET_LOCK", "LOCK"))

    state = FeedbackState(1, cfg, torch.zeros(1), model.profile_feedback)
    board_m, pt_m, kpu, chip, mae, cosv = [], [], [], [], [], []
    t_start = time.time()
    for k, start in enumerate(range(0, count, 16)):
        valid = min(16, count - start)
        win = padded[:, start:start + 32]
        mix_u8 = np.clip(np.floor((win - q_min) / scale + 0.5), 0, 255).astype(np.uint8)
        hw, kpu_ms, chip_ms = board.block(np.ascontiguousarray(mix_u8))
        with torch.no_grad():
            mix_q = torch.from_numpy(mix_u8.astype(np.float32) * scale + q_min)[None, None]
            out = model.forward_mask_core(state.core_input(mix_q))[0].numpy()
            state.update(mix_q, torch.from_numpy(out)[None, :, :, 16:].clamp(0.0, 1.0))
        a, b = hw[:, :, 16:16 + valid], out[:, :, 16:16 + valid]
        mae.append(float(np.abs(a - b).mean()))
        cosv.append(float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)))
        board_m.append(a)
        pt_m.append(b)
        kpu.append(kpu_ms)
        chip.append(chip_ms)
        if k % 40 == 0:
            print(f"  block {k}: kpu {kpu_ms:.1f} ms, chip {chip_ms:.1f} ms, MAE {mae[-1]:.4f}, cos {cosv[-1]:.4f}")
    board.s.close()

    board_m = np.concatenate(board_m, axis=-1)
    pt_m = np.concatenate(pt_m, axis=-1)
    print(f"\n{len(kpu)} khoi trong {time.time() - t_start:.0f} s (gom UART)")
    print(f"kpu_ms trung binh {np.mean(kpu):.1f} | chip_ms trung binh {np.mean(chip):.1f} "
          f"| RTF (chip/256 ms) {np.mean(chip) / 256:.2f}")
    print(f"board vs PyTorch: MAE {np.mean(mae):.4f}, cos {np.mean(cosv):.4f}")
    print(f"SI-SNRi board {score(spec, board_m, mix, refs, cfg):+.2f} dB | "
          f"PyTorch {score(spec, pt_m, mix, refs, cfg):+.2f} dB")


if __name__ == "__main__":
    main()
