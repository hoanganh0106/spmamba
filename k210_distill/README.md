# Tách 3 Người Nói Streaming Trên Kendryte K210 (8 kHz) & Giải Mã Chú Ý Thính Giác Ear-EEG AAD (C99)

Thư mục này chứa toàn bộ mã nguồn huấn luyện chưng cất tri thức từ **Teacher SPMamba** (`16 kHz`, `6.05M` tham số), các kiến trúc tách âm streaming tương thích phần cứng **Kendryte K210** (`8 kHz`, `KPU SRAM <= 2 MiB`, `QuantizedConv2D == 0`), firmware nhúng **C99** (`k210_firmware/c/`), và bộ benchmark thống kê 3 tầng **Ear-EEG AAD** trên toàn bộ tập dữ liệu **KU Leuven (`S1..S16`, `320` trial)**.

> **Tài liệu bắt buộc đọc trước khi làm việc:**
> 1. **[`AGENTS.md`](AGENTS.md)** — Ràng buộc sản phẩm, ràng buộc vật lý K210, quy tắc báo cáo số liệu, 6 luật cụm DGX A100 và quy trình cập nhật GitHub bắt buộc.
> 2. **[`WORKLOG.md`](WORKLOG.md)** — Nhật ký công việc mới nhất của các thành viên và trạng thái các Job SLURM đang chạy.
> 3. **[`HANDOFF_2026_12_07.md`](HANDOFF_2026_12_07.md)** — Giải thích tổng quan dễ hiểu (Phần I), bảng số liệu kiểm chứng chi tiết (Phần II) và hướng dẫn truy cập Tailscale + SSH + SLURM A100 (Phần III).

---

## 1. Kiến trúc hệ thống & Các nhánh mô hình trên K210

Thiết bị mục tiêu là máy trợ thính độc lập: tách mù **3 người nói** (không dùng speaker enrollment), sau đó dùng **8 kênh Ear-EEG quanh tai** (`FT7, T7, TP7, P7, FT8, T8, TP8, P8`) chọn kênh người nghe đang tập trung chú ý.

* **STFT Frontend (`k210_streaming/frontend.py`, `8 kHz`):** `N_FFT = 256` (`32 ms`), `hop = 128` (`16 ms`, `62.5 Hz`), đầu vào KPU theo khối trượt `32` khung (`512 ms`) với bước nhảy `16` khung mới (`256 ms`), chỉ xuất mặt nạ nhân quả ở nửa sau `[16:32]`. *(Lưu ý: trong bài đo hiện tại, STFT/iSTFT và luồng EEG test vẫn truyền qua UART từ PC; chỉ phần KPU, C99 FPU bottleneck và C99 `sep_aad_step` đang chạy trực tiếp on-chip).*
* **Các kiến trúc tách âm đã triển khai & kiểm chứng (`QuantizedConv2D == 0` trên `nncase v0.2.0`):**
  1. **`K210U2StreamNet` (`AR-RGB`, `180,803` tham số, `look2hear/models/k210_u2net_stream.py`)**: Mạng RSU + MBConv thuần KPU nhận `[Mix, Prev_Mask0 | Profile0, Prev_Mask1 | Profile1]` kích thước `[3, 128, 32] → [3, 128, 32]`.
  2. **`K210RSANStreamNet` (Phương án A1 / A1 v2, `206,561` tham số, `look2hear/models/k210_option_a.py`)**: Tách tuần tự 3 lượt `[3, 128, 32] → [1, 128, 32]` với mặt nạ phần dư ở độ phân giải `128 × 32` (đã xác nhận giới hạn xung đột `BatchNorm` 3 lượt và không hội tụ trên 3 người nói, `Oracle-256ms = -3.74 dB`, `Job 18131`).
  3. **`K210HybridAttnStreamNet` (Phương án A2 / A2-FT12s, `533,190` tham số, `look2hear/models/k210_option_a.py`)**: Chia thành `KPUHybridEncoder` (`[1, 128, 32] → [48, 16, 4]`), khối `CausalBottleneckAttnGRU` chạy bằng C99 FPU trên RISC-V (`~74 ms/khối`), và `KPUHybridDecoder` (`[4, 128, 32] → [3, 128, 32]`). Đã fine-tune hội thoại đa lượt `12.0 s` (`ConversationalH5Dataset`, `Job 18174`) và xác nhận giới hạn vật lý của cổ chai `16 × 4` (`250 Hz/ô` làm nhòe họa âm $F_0$).
  4. **`K210CSSWideNet` (Phương án A3, `201,755` tham số)**: Mở rộng cửa sổ CSS lên `[3, 128, 64]` (`1.024 s`).
* **Lõi giải mã Ear-EEG AAD nhúng (`sep_aad_step` trong `k210_firmware/c/sep_core.c`):** Chuẩn hóa `CAR` nội bộ trên 8 kênh quanh tai, lọc thông dải SOS `0.5–8 Hz`, tích chập Backward Ridge `20` trễ (`160` trọng số `w[160]` huấn luyện LOTO không rò rỉ), cập nhật tương quan trượt `8 s` và State-Space Gain (~`7.2–13.2 ms` cho mỗi khối `256 ms` trên K210).

---

## 2. Tóm tắt kết quả đã kiểm chứng (Mốc `07/12/2026`)

Nguồn đầy đủ: [`reports/kul_aad_3tier_s1_s16/REPORT_3TIER_S1_S16.md`](reports/kul_aad_3tier_s1_s16/REPORT_3TIER_S1_S16.md), [`per_subject_metrics.csv`](reports/kul_aad_3tier_s1_s16/per_subject_metrics.csv), [`board_reports/`](reports/kul_aad_3tier_s1_s16/board_reports/).

### 2.1. Đối chứng 3 Tầng trên KU Leuven (`S1..S16`, `N = 16` đối tượng, `320` trial, LOTO C99 `sep_aad_step`)

| Tầng & Mô hình | Nguồn đo | `SI-SNRi` (dB) | `2-spk 10s` (%) | `2-spk 30s` (%) | `3-spk 30s` (%) | `ttest p_holm` (`2-spk 30s`) |
|---|---|---:|---:|---:|---:|---:|
| **Tier 1**: Clean Envelopes (`Dry Refs`) | `[C99 sep_core]` | Tham chiếu | `57.0 ± 4.3` | **`60.7 ± 6.4`** | **`47.8 ± 6.5`** | `1.01e-05` (`d = 1.68`) |
| **Tier 2a**: `Teacher SPMamba` (`16 kHz`, `6.05M`) | `[A100 CUDA + C99 sep_core]` | **`+4.53`** | `53.4 ± 3.2` | **`55.6 ± 4.7`** | **`41.2 ± 4.6`** | `0.0006` (`d = 1.19`) |
| **Tier 2b**: `AR-RGB ep41` (`Oracle-256ms`) | `[PyTorch FP32 + C99 sep_core]` | **`+4.08`** | `53.2 ± 2.9` | **`55.6 ± 5.1`** | **`41.2 ± 4.5`** | `0.0008` (`d = 1.10`) |
| **Tier 2b**: `A2-FT12s ep59` (`Oracle-256ms`, QAT) | `[PyTorch QAT INT8 + C99 sep_core]` | `+3.61` | `54.1 ± 2.8` | **`57.0 ± 4.7`** | **`42.6 ± 5.5`** | `5.60e-05` (`d = 1.48`) |
| **Tier 3**: `AR-RGB ep41` (`Blind`, `global_perm`) | `[PyTorch FP32 + C99 sep_core]` | `-0.04` | `51.8 ± 2.0` | `53.1 ± 3.1` | `35.9 ± 3.0` | — (`switch_rate = 70.6%`) |
| **Tier 3**: `A2-FT12s ep59` (`Blind`, FP32 / QAT) | `[PyTorch + C99 sep_core]` | `+0.08` / `-0.44` | `51.5` / `51.1` | `52.7` / `52.1` | `35.9` / `36.7` | — (`switch_rate = 70.6–71.0%`) |

*(Ngưỡng ngẫu nhiên: `50.0%` cho 2 người nói cạnh tranh, `33.3%` cho 3 kênh đầy đủ).*

### 2.2. Đo trực tiếp trên Board K210 (`COM4`, `[Board K210 COM4]`)

* **`AR-RGB ep41`** (`ELF tĩnh = 1.3833 MiB` / `6 MiB` SRAM): `kpu_ms = 338.5 ms`, `chip_ms = 354.3 ms` mỗi khối `256 ms` (`RTF_chip = 1.38`), `cos_vs_pt = 0.9965`, parity C99 AAD `ACTIVE_POST_WARMUP` (`21` khối, `cos_prob = 1.000000`).
* **`A2-FT12s ep59`** (`ELF tĩnh = 2.7334 MiB`, `enc/dec working_mem = 0.8125 / 1.0000 MiB`, `QuantizedConv2D = 0`): `kpu_ms = 456.1 ms`, `chip_ms = 544.1 ms` mỗi khối `256 ms` (`RTF_chip = 2.13`), Active AAD Probe `26` khối đạt `post_warmup_cos_prob = 0.999619`.

---

## 3. Cấu trúc thư mục `k210_distill/`

| Đường dẫn | Vai trò |
|---|---|
| `AGENTS.md`, `WORKLOG.md`, `HANDOFF_2026_12_07.md` | Quy chuẩn làm việc, sổ nhật ký cập nhật nhóm và tài liệu bàn giao kỹ thuật + hướng dẫn A100 |
| `look2hear/models/k210_option_a.py`, `k210_u2net_stream.py` | Kiến trúc `K210RSANStreamNet` (A1), `K210HybridAttnStreamNet` (A2), `K210CSSWideNet` (A3), `K210U2StreamNet` (AR-RGB) |
| `look2hear/datas/h5_datamodule.py` | Nạp dữ liệu `data_30h.h5` và bộ ghép hội thoại đa lượt 12s có khoảng nghỉ `ConversationalH5Dataset` |
| `look2hear/system/distill_litmodule.py`, `k210_streaming/` | Module huấn luyện PyTorch Lightning, QAT INT8, hàm mất mát chuỗi, ghép khối và hiệu chuẩn |
| `kul_aad_benchmark/` | Pipeline đánh giá 3 tầng KU Leuven `S1..S16` trên lõi C99 `sep_aad_step` & runner đo phần cứng K210 `COM4` |
| `k210_firmware/c/` | Mã nguồn firmware C99 (`sep_core.h`, `sep_core.c`, `main.c`) và trình biên dịch `build_firmware.py` |
| `configs/`, `*.slurm`, `submit_*.sh`, `deploy_optA_to_a100.py` | Cấu hình YAML và bộ công cụ đóng gói / nộp / kiểm tra job trên cụm SLURM DGX A100 |
| `distill_train.py`, `eval_k210.py`, `export_k210.py` | Script huấn luyện, chấm điểm `SI-SNRi` + trần `Oracle-256ms` trên `data_30h.h5`, và xuất ONNX + hiệu chuẩn INT8 |
| `tests/` | Bộ kiểm thử tự động (parity C99 ↔ Python, LOTO zero-leakage, kiến trúc Option A, hội thoại 12s) |
| `reports/` | Bản sao nhẹ (`.md`, `.csv`, `.json`) của các kết quả đo đã kiểm chứng để lưu trữ trên Git |

---

## 4. Hướng dẫn chạy nhanh (từ thư mục `k210_distill/`)

### 4.1. Chạy bộ kiểm thử tự động & Parity C99
```powershell
cd d:\Project\spmamba\k210_distill
$env:PYTHONPATH = "d:\Project\spmamba\k210_distill;d:\Project\spmamba\.venv-k210\Lib\site-packages"
python tests/test_sep_core.py
python -m unittest discover -s tests -p "test_*.py" -v
python -m pytest tests/test_option_a_architectures.py tests/test_feedback_state.py tests/test_follow_v2_objective.py -v
```

### 4.2. Chạy đánh giá 3 Tầng KU Leuven `S1..S16` (`320` trial)
```powershell
python kul_aad_benchmark/run_kul_3tier_s1_s16.py --workers 4
# Hoặc chỉ xuất lại bảng/CSV từ dữ liệu đã cache:
python kul_aad_benchmark/run_kul_3tier_s1_s16.py --refresh-from-json
```

### 4.3. Làm việc với Cụm DGX A100 (`172.16.3.8`)
*(Xem đầy đủ hướng dẫn kết nối Tailscale, SSH, biến môi trường `SLURM_CONF` và **6 Luật Cụm A100** tại mục III.3 của [`HANDOFF_2026_12_07.md`](HANDOFF_2026_12_07.md))*:
```powershell
# Kiểm tra hàng chờ SLURM (chỉ đọc):
python deploy_optA_to_a100.py --check_only

# Đóng gói & đẩy code lên thư mục runs/ mới trên A100 mà CHƯA gọi sbatch:
python deploy_optA_to_a100.py --stage_only --target a1_v2 --tag 20261208-<ten_ban>
```
Trên server (từ bên trong thư mục run `/home/user05/my_project/runs/<thu_muc_run>/`, sau khi nạp `SLURM_CONF` & `conda activate spmamba`):
```bash
# Chấm 1.350 mẫu test của data_30h.h5 (xuất cả SI-SNRi và trần Oracle-256ms):
sbatch --export=ALL,CKPT=checkpoints/epoch=47-best.ckpt eval_optA_test.slurm
```

### 4.4. Xuất `.kmodel` (`nncase v0.2.0`) & Nạp Firmware C lên K210 (`COM4`)
```powershell
python export_k210.py --ckpt <epoch-best.ckpt> --out_onnx output_k210/<run_moi>/model.onnx --h5_path <data_30h.h5> --calib_dir output_k210/<run_moi>/calib

# Biên dịch firmware C (ví dụ với opt_a1 hoặc ar_rgb):
python k210_firmware/c/build_firmware.py --mode opt_a1 --kmodel <model.kmodel> --sdk D:/k210_toolchain/sdk --toolchain D:/k210_toolchain/kendryte-toolchain/bin

# Nạp xuống board K210 ở cổng COM4:
python -m kflash -p COM4 -b 1500000 D:/k210_toolchain/sdk/build_k210_sep/k210_sep.bin
```
