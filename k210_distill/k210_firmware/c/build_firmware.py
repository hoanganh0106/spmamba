"""Biên dịch firmware C cho K210 bằng kendryte-standalone-sdk (nhánh develop) + kendryte-toolchain.

Dùng:
  python build_firmware.py --kmodel <file.kmodel> --sdk D:/k210_toolchain/sdk \
      --toolchain D:/k210_toolchain/kendryte-toolchain/bin
Kết quả: <sdk>/build_k210_sep/k210_sep.bin (nạp vào địa chỉ 0 bằng kflash).
Cần cmake trong PATH (pip install cmake). make lấy từ toolchain.
"""
import argparse
import os
import shutil
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = "k210_sep"
MODE_TO_ID = {"ar_rgb": 0, "opt_a1": 1, "opt_a2": 2, "opt_a3": 3}


def _emit_u8_array(fh, sym_name, data, comment):
    fh.write(f"/* {comment}, {len(data)} byte */\n")
    fh.write(f"const uint8_t {sym_name}[] __attribute__((aligned(128))) = {{\n")
    for i in range(0, len(data), 24):
        fh.write(",".join(str(b) for b in data[i : i + 24]) + ",\n")
    fh.write("};\n\n")


def write_model_c(kmodel, out_path, kmodel2=None, c_weights=None):
    data = open(kmodel, "rb").read()
    total = len(data)
    with open(out_path, "w", encoding="ascii") as fh:
        fh.write("#include <stdint.h>\n")
        fh.write('#include "sep_core.h"\n\n')
        _emit_u8_array(fh, "kmodel_data", data, f"sinh tu {os.path.basename(kmodel)}")
        if kmodel2 is not None:
            data2 = open(kmodel2, "rb").read()
            total += len(data2)
            _emit_u8_array(fh, "kmodel_dec_data", data2, f"sinh tu {os.path.basename(kmodel2)}")
        if c_weights is not None:
            arr = np.fromfile(c_weights, dtype=np.float32)
            expected = (
                2 * 48 + 4 * (48 * 48 + 48) + 2 * 768
                + (128 * 768 + 128) + 2 * (3 * 128 * 128 + 3 * 128)
                + (768 * 128 + 768) + (3 * 48 + 3)
            )
            if arr.size != expected:
                raise ValueError(f"c_weights size {arr.size} != sizeof(sep_hybrid_weights_t)/4 ({expected})")
            raw_w = arr.tobytes()
            total += len(raw_w)
            fh.write(f"/* sinh tu {os.path.basename(c_weights)}, {arr.size} float32 */\n")
            fh.write("const uint8_t g_hybrid_weights_bytes[] __attribute__((aligned(16))) = {\n")
            for i in range(0, len(raw_w), 24):
                fh.write(",".join(str(b) for b in raw_w[i : i + 24]) + ",\n")
            fh.write("};\n")
    return total


def strip_fast_math(sdk):
    """Bỏ -ffast-math / -fsingle-precision-constant khỏi cờ biên dịch của SDK.

    Với hai cờ này, runtime nncase cho mặt nạ lệch ONNX (cos ~0.93, MAE ~0.14) trên board;
    bỏ đi thì cos ~0.997, MAE ~0.025 (đo 21/11/2026, kmodel k210_u2stream_ar_rgb_ep17).
    """
    path = os.path.join(sdk, "cmake", "compile-flags.cmake")
    lines = open(path, encoding="utf-8").read().splitlines()
    kept = [ln for ln in lines if ln.strip() not in ("-ffast-math", "-fsingle-precision-constant")]
    if len(kept) != len(lines):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(kept) + "\n")
        print(f"removed {len(lines) - len(kept)} fast-math flags from {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kmodel", required=True)
    ap.add_argument("--kmodel2", default=None, help="Decoder .kmodel cho --mode opt_a2")
    ap.add_argument("--c_weights", default=None, help="File .bin trọng số C FPU cho --mode opt_a2")
    ap.add_argument("--mode", choices=sorted(MODE_TO_ID.keys()), default="ar_rgb")
    ap.add_argument("--proj_name", default=PROJ)
    ap.add_argument("--build_dir", default=None)
    ap.add_argument("--sdk", required=True)
    ap.add_argument("--toolchain", required=True)
    args = ap.parse_args()

    mode_id = MODE_TO_ID[args.mode]
    if args.mode == "opt_a2" and (not args.kmodel2 or not args.c_weights):
        raise ValueError("--mode opt_a2 requires both --kmodel2 and --c_weights")

    strip_fast_math(args.sdk)
    proj = args.proj_name
    src = os.path.join(args.sdk, "src", proj)
    os.makedirs(src, exist_ok=True)
    for name in ("sep_core.c", "sep_core.h"):
        shutil.copy2(os.path.join(HERE, name), src)
    with open(os.path.join(HERE, "main.c"), encoding="utf-8") as fh:
        main_src = fh.read()
    prefix = f"#define SEP_FW_MODE {mode_id}\n"
    with open(os.path.join(src, "main.c"), "w", encoding="utf-8") as fh:
        fh.write(prefix + main_src)
    size = write_model_c(
        args.kmodel,
        os.path.join(src, "model_data.c"),
        kmodel2=args.kmodel2,
        c_weights=args.c_weights,
    )
    print(f"[{args.mode}] embedded payload {size} byte -> {src}")

    build = args.build_dir or os.path.join(args.sdk, f"build_{proj}")
    os.makedirs(build, exist_ok=True)
    sdk_abs = os.path.abspath(args.sdk).replace("\\", "/")
    toolchain = args.toolchain.replace("\\", "/")
    # SDK ép CMAKE_MAKE_PROGRAM về make.exe trong toolchain, nên dùng generator Makefiles.
    subprocess.run(["cmake", "-G", "MinGW Makefiles", f"-DPROJ={proj}", f"-DTOOLCHAIN={toolchain}",
                    "-DCMAKE_BUILD_TYPE=Release",
                    # SDK khai báo cmake_minimum_required(3.0); CMake >= 4 cần cờ này.
                    "-DCMAKE_POLICY_VERSION_MINIMUM=3.5", sdk_abs], cwd=build, check=True)
    subprocess.run(["cmake", "--build", ".", "--", "-j8"], cwd=build, check=True)
    print("OK:", os.path.join(build, f"{proj}.bin"))


if __name__ == "__main__":
    main()
