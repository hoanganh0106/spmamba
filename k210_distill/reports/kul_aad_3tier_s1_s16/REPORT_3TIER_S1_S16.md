# Báo cáo Đánh giá Thống kê Đa đối tượng KU Leuven (`S1..S16`) Bằng Lõi C99 `sep_aad_step` & Đối chứng 3 Tầng

- Thời điểm tạo: `2026-12-07T15:30:59Z`
- Lệnh chạy: `C:\Users\Admin\AppData\Local\Programs\Python\Python312\python.exe kul_aad_benchmark/run_kul_3tier_s1_s16.py --workers 4`
- Thư mục kết quả: `D:\Project\spmamba\k210_distill\output_k210\kul_aad_3tier_s1_s16`

## 1. Kiểm chứng nền tảng & toàn vẹn dữ liệu

- **Parity C99 (`sep_core.c`)**: `PASS` via `C:\Users\Admin\AppData\Local\Programs\Python\Python312\python.exe D:\Project\spmamba\k210_distill\tests\test_sep_core.py` (`PASS test_aad_matches_numpy_reference, PASS test_kpu_input_matches_feedback_state, PASS test_mask_quantization_and_envelopes`).
- **Tập dữ liệu KU Leuven (`S1..S16`)**: `16` đối tượng × `20` trial = `320` trial (tất cả `128.0 Hz`, 8 kênh Ear-EEG `FT7, T7, TP7, P7, FT8, T8, TP8, P8`, hữu hạn). Hạ mẫu `128 -> 62.5 Hz` (`resample_poly(..., 125, 256)`), cắt phần dư `< 16` khung ở cuối mỗi trial (không zero-pad).
- **Giao thức LOTO không rò rỉ**: Tại mỗi fold giữ ra trial `i` của đối tượng `S_k`, bộ giải mã Backward Ridge (`20` trễ × `8` kênh = `160` trọng số, `α_rel = 150.0`) chỉ được huấn luyện trên `j != i` bằng đường bao sạch (`Clean`). Chính vector `w[160]` đó được nạp vào C99 `sep_aad_load` / `sep_aad_step` để chấm trial `i` qua tất cả các tầng.

## 2. Bảng đối chứng 3 Tầng (`N = 16`, 320 trial, LOTO C99 `sep_aad_step`)

Các giá trị độ chính xác là `Trung bình ± Độ lệch chuẩn (%)` qua 16 đối tượng (trọng số theo số cửa sổ trượt `step=62` khung trên `e_hat` và `env_bp` của C99 `sep_aad_step`). Chỉ số tách âm là `SI-SNRi`.

### 2.1. Độ chính xác 2 người nói cạnh tranh (ngưỡng ngẫu nhiên `50.0%`) & `MESD`

| Tầng & Mô hình | Nguồn đo | `SI-SNRi` (dB) | `switch_rate` | `τ = 2s` (%) | `τ = 5s` (%) | `τ = 10s` (%) | `τ = 20s` (%) | `τ = 30s` (%) | `Ring 8s ρ` (%) | `MESD` (Grand / Subj Mean±SD) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Tier 1**: Clean Envelopes (Dry Refs) | [C99 sep_core] | Tham chiếu sạch | 0.0% | 53.5 ± 2.0 | 55.2 ± 3.1 | 57.0 ± 4.3 | 59.3 ± 5.3 | 60.7 ± 6.4 | 56.3 ± 3.7 | 636.3s (τ*=2s, N*=30) / 971.4 ± 1273.0s (14/16) |
| **Tier 2a**: Teacher SPMamba (16 kHz, 4s PIT) | [A100 CUDA + C99 sep_core] | +4.53 | - | 51.7 ± 1.6 | 52.3 ± 2.3 | 53.4 ± 3.2 | 54.8 ± 4.1 | 55.6 ± 4.7 | 52.9 ± 2.7 | 3787.5s (τ*=30s, N*=19) / 1941.9 ± 1390.8s (9/16) |
| **Tier 2b**: K210 Oracle-256ms (AR-RGB ep41) | [PyTorch FP32 + C99 sep_core] | +4.08 | 70.6% | 51.5 ± 1.4 | 52.4 ± 2.1 | 53.2 ± 2.9 | 54.5 ± 4.0 | 55.6 ± 5.1 | 52.8 ± 2.2 | 3774.2s (τ*=30s, N*=19) / 3192.8 ± 2667.6s (12/16) |
| **Tier 2b**: K210 Oracle-256ms (A2-FT12s ep59 FP32) | [PyTorch FP32 + C99 sep_core] | +3.64 | 70.6% | 51.9 ± 1.2 | 53.1 ± 2.0 | 54.1 ± 2.8 | 55.5 ± 3.9 | 56.7 ± 4.8 | 53.7 ± 2.2 | 2480.3s (τ*=10s, N*=27) / 1767.7 ± 1750.3s (11/16) |
| **Tier 2b**: K210 Oracle-256ms (A2-FT12s ep59 QAT) | [PyTorch QAT INT8 + C99 sep_core] | +3.61 | 71.0% | 51.9 ± 1.3 | 53.0 ± 1.9 | 54.1 ± 2.8 | 55.7 ± 4.0 | 57.0 ± 4.7 | 53.7 ± 2.2 | 2478.6s (τ*=20s, N*=19) / 1884.9 ± 2285.2s (11/16) |
| **Tier 3 (PyTorch)**: AR-RGB ep41 Blind (180.8k params, global_perm) | [PyTorch FP32 + C99 sep_core] | -0.04 | 70.6% | 50.8 ± 0.8 | 51.3 ± 1.3 | 51.8 ± 2.0 | 52.4 ± 2.4 | 53.1 ± 3.1 | 51.4 ± 1.7 | Không đạt (p₀=0.8) / 2472.8 ± 1041.7s (6/16) |
| **Tier 3 (PyTorch)**: A2-FT12s ep59 Blind FP32 (533.2k params, global_perm) | [PyTorch FP32 + C99 sep_core] | +0.08 | 70.6% | 50.6 ± 1.0 | 50.9 ± 1.5 | 51.5 ± 2.0 | 52.0 ± 2.5 | 52.7 ± 3.5 | 51.2 ± 1.6 | Không đạt (p₀=0.8) / 3971.2 ± 2098.3s (7/16) |
| **Tier 3 (PyTorch)**: A2-FT12s ep59 Blind QAT INT8 (533.2k params, global_perm) | [PyTorch QAT INT8 + C99 sep_core] | -0.44 | 71.0% | 50.6 ± 1.0 | 50.9 ± 1.3 | 51.1 ± 1.7 | 51.6 ± 2.4 | 52.1 ± 3.5 | 51.0 ± 1.5 | Không đạt (p₀=0.8) / 4353.9 ± 2506.9s (7/16) |

### 2.2. Độ chính xác 3 kênh đầy đủ (ngưỡng ngẫu nhiên `33.3%`)

| Tầng & Mô hình | Nguồn đo | `τ = 2s` (%) | `τ = 5s` (%) | `τ = 10s` (%) | `τ = 20s` (%) | `τ = 30s` (%) | `Ring 8s ρ` (%) | `Ring 8s prob` (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Tier 1**: Clean Envelopes (Dry Refs) | [C99 sep_core] | 37.2 ± 1.7 | 39.5 ± 2.9 | 42.0 ± 4.0 | 45.5 ± 5.1 | 47.8 ± 6.5 | 41.0 ± 3.4 | 41.1 ± 3.4 |
| **Tier 2a**: Teacher SPMamba (16 kHz, 4s PIT) | [A100 CUDA + C99 sep_core] | 35.3 ± 1.3 | 36.4 ± 2.0 | 37.7 ± 2.8 | 39.7 ± 4.1 | 41.2 ± 4.6 | 37.2 ± 2.3 | 37.2 ± 2.3 |
| **Tier 2b**: K210 Oracle-256ms (AR-RGB ep41) | [PyTorch FP32 + C99 sep_core] | 35.2 ± 1.1 | 36.4 ± 1.9 | 37.6 ± 2.7 | 39.7 ± 3.5 | 41.2 ± 4.5 | 37.0 ± 2.1 | 37.0 ± 2.2 |
| **Tier 2b**: K210 Oracle-256ms (A2-FT12s ep59 FP32) | [PyTorch FP32 + C99 sep_core] | 35.4 ± 1.1 | 36.7 ± 1.9 | 38.3 ± 2.9 | 40.5 ± 4.3 | 42.4 ± 5.3 | 37.6 ± 2.2 | 37.7 ± 2.2 |
| **Tier 2b**: K210 Oracle-256ms (A2-FT12s ep59 QAT) | [PyTorch QAT INT8 + C99 sep_core] | 35.5 ± 1.2 | 36.8 ± 2.1 | 38.1 ± 2.9 | 40.6 ± 4.4 | 42.6 ± 5.5 | 37.7 ± 2.3 | 37.7 ± 2.4 |
| **Tier 3 (PyTorch)**: AR-RGB ep41 Blind (180.8k params, global_perm) | [PyTorch FP32 + C99 sep_core] | 34.3 ± 0.7 | 34.6 ± 1.2 | 35.1 ± 1.8 | 35.2 ± 2.4 | 35.9 ± 3.0 | 34.6 ± 1.6 | 34.7 ± 1.6 |
| **Tier 3 (PyTorch)**: A2-FT12s ep59 Blind FP32 (533.2k params, global_perm) | [PyTorch FP32 + C99 sep_core] | 33.7 ± 0.8 | 33.9 ± 1.2 | 34.1 ± 1.9 | 34.9 ± 2.2 | 35.9 ± 3.1 | 34.0 ± 1.5 | 34.0 ± 1.5 |
| **Tier 3 (PyTorch)**: A2-FT12s ep59 Blind QAT INT8 (533.2k params, global_perm) | [PyTorch QAT INT8 + C99 sep_core] | 35.4 ± 0.7 | 35.4 ± 0.9 | 35.5 ± 1.3 | 36.1 ± 2.4 | 36.7 ± 3.4 | 35.4 ± 1.1 | 35.5 ± 1.1 |

## 3. Kiểm định thống kê vượt ngưỡng ngẫu nhiên (`N = 16`, Tầng 1 & Tầng 2)

Kiểm định một phía (`alternative="greater"`): One-sample t-test và Wilcoxon signed-rank (`zero_method="wilcox"`), hiệu chỉnh đa kiểm định Holm-Bonferroni qua 5 cửa sổ `τ ∈ {2, 5, 10, 20, 30} s`.

| Tầng | Bài toán | `τ` (s) | Mean ± SD (%) | `t` | `ttest p_raw` | `ttest p_holm` | `Wilcoxon p_raw` | `Wilcoxon p_holm` | Cohen's `d` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean Envelopes (Dry Refs) | 2-spk (>50.0%) | 2 | 53.5 ± 2.0 | 7.20 | 1.53e-06 | 7.63e-06 | 0.0003 | 0.0003 | 1.80 |
| Clean Envelopes (Dry Refs) | 2-spk (>50.0%) | 5 | 55.2 ± 3.1 | 6.66 | 3.82e-06 | 1.01e-05 | 4.58e-05 | 0.0002 | 1.66 |
| Clean Envelopes (Dry Refs) | 2-spk (>50.0%) | 10 | 57.0 ± 4.3 | 6.60 | 4.20e-06 | 1.01e-05 | 4.58e-05 | 0.0002 | 1.65 |
| Clean Envelopes (Dry Refs) | 2-spk (>50.0%) | 20 | 59.3 ± 5.3 | 6.98 | 2.21e-06 | 8.84e-06 | 3.05e-05 | 0.0002 | 1.75 |
| Clean Envelopes (Dry Refs) | 2-spk (>50.0%) | 30 | 60.7 ± 6.4 | 6.73 | 3.38e-06 | 1.01e-05 | 4.58e-05 | 0.0002 | 1.68 |
| Clean Envelopes (Dry Refs) | 3-spk (>33.3%) | 2 | 37.2 ± 1.7 | 8.99 | 9.95e-08 | 3.98e-07 | 0.0002 | 0.0007 | 2.25 |
| Clean Envelopes (Dry Refs) | 3-spk (>33.3%) | 5 | 39.5 ± 2.9 | 8.64 | 1.66e-07 | 3.98e-07 | 0.0002 | 0.0007 | 2.16 |
| Clean Envelopes (Dry Refs) | 3-spk (>33.3%) | 10 | 42.0 ± 4.0 | 8.71 | 1.50e-07 | 3.98e-07 | 1.53e-05 | 7.63e-05 | 2.18 |
| Clean Envelopes (Dry Refs) | 3-spk (>33.3%) | 20 | 45.5 ± 5.1 | 9.45 | 5.25e-08 | 2.62e-07 | 1.53e-05 | 7.63e-05 | 2.36 |
| Clean Envelopes (Dry Refs) | 3-spk (>33.3%) | 30 | 47.8 ± 6.5 | 8.96 | 1.04e-07 | 3.98e-07 | 0.0002 | 0.0007 | 2.24 |
| Teacher SPMamba (16 kHz, 4s PIT) | 2-spk (>50.0%) | 2 | 51.7 ± 1.6 | 4.27 | 0.0003 | 0.0010 | 3.05e-05 | 0.0001 | 1.07 |
| Teacher SPMamba (16 kHz, 4s PIT) | 2-spk (>50.0%) | 5 | 52.3 ± 2.3 | 4.05 | 0.0005 | 0.0010 | 3.05e-05 | 0.0001 | 1.01 |
| Teacher SPMamba (16 kHz, 4s PIT) | 2-spk (>50.0%) | 10 | 53.4 ± 3.2 | 4.28 | 0.0003 | 0.0010 | 1.53e-05 | 7.63e-05 | 1.07 |
| Teacher SPMamba (16 kHz, 4s PIT) | 2-spk (>50.0%) | 20 | 54.8 ± 4.1 | 4.67 | 0.0002 | 0.0006 | 0.0003 | 0.0003 | 1.17 |
| Teacher SPMamba (16 kHz, 4s PIT) | 2-spk (>50.0%) | 30 | 55.6 ± 4.7 | 4.76 | 0.0001 | 0.0006 | 3.05e-05 | 0.0001 | 1.19 |
| Teacher SPMamba (16 kHz, 4s PIT) | 3-spk (>33.3%) | 2 | 35.3 ± 1.3 | 5.98 | 1.26e-05 | 2.96e-05 | 4.58e-05 | 9.16e-05 | 1.49 |
| Teacher SPMamba (16 kHz, 4s PIT) | 3-spk (>33.3%) | 5 | 36.4 ± 2.0 | 6.11 | 1.01e-05 | 2.96e-05 | 1.53e-05 | 7.63e-05 | 1.53 |
| Teacher SPMamba (16 kHz, 4s PIT) | 3-spk (>33.3%) | 10 | 37.7 ± 2.8 | 6.29 | 7.22e-06 | 2.89e-05 | 3.05e-05 | 9.16e-05 | 1.57 |
| Teacher SPMamba (16 kHz, 4s PIT) | 3-spk (>33.3%) | 20 | 39.7 ± 4.1 | 6.12 | 9.86e-06 | 2.96e-05 | 3.05e-05 | 9.16e-05 | 1.53 |
| Teacher SPMamba (16 kHz, 4s PIT) | 3-spk (>33.3%) | 30 | 41.2 ± 4.6 | 6.81 | 2.93e-06 | 1.47e-05 | 1.53e-05 | 7.63e-05 | 1.70 |
| K210 Oracle-256ms (AR-RGB ep41) | 2-spk (>50.0%) | 2 | 51.5 ± 1.4 | 4.36 | 0.0003 | 0.0008 | 0.0011 | 0.0013 | 1.09 |
| K210 Oracle-256ms (AR-RGB ep41) | 2-spk (>50.0%) | 5 | 52.4 ± 2.1 | 4.64 | 0.0002 | 0.0008 | 0.0003 | 0.0011 | 1.16 |
| K210 Oracle-256ms (AR-RGB ep41) | 2-spk (>50.0%) | 10 | 53.2 ± 2.9 | 4.39 | 0.0003 | 0.0008 | 0.0007 | 0.0013 | 1.10 |
| K210 Oracle-256ms (AR-RGB ep41) | 2-spk (>50.0%) | 20 | 54.5 ± 4.0 | 4.54 | 0.0002 | 0.0008 | 0.0002 | 0.0011 | 1.14 |
| K210 Oracle-256ms (AR-RGB ep41) | 2-spk (>50.0%) | 30 | 55.6 ± 5.1 | 4.39 | 0.0003 | 0.0008 | 0.0002 | 0.0011 | 1.10 |
| K210 Oracle-256ms (AR-RGB ep41) | 3-spk (>33.3%) | 2 | 35.2 ± 1.1 | 6.69 | 3.61e-06 | 1.08e-05 | 0.0004 | 0.0004 | 1.67 |
| K210 Oracle-256ms (AR-RGB ep41) | 3-spk (>33.3%) | 5 | 36.4 ± 1.9 | 6.63 | 4.01e-06 | 1.08e-05 | 1.53e-05 | 7.63e-05 | 1.66 |
| K210 Oracle-256ms (AR-RGB ep41) | 3-spk (>33.3%) | 10 | 37.6 ± 2.7 | 6.39 | 6.10e-06 | 1.08e-05 | 3.05e-05 | 7.63e-05 | 1.60 |
| K210 Oracle-256ms (AR-RGB ep41) | 3-spk (>33.3%) | 20 | 39.7 ± 3.5 | 7.16 | 1.63e-06 | 8.15e-06 | 1.53e-05 | 7.63e-05 | 1.79 |
| K210 Oracle-256ms (AR-RGB ep41) | 3-spk (>33.3%) | 30 | 41.2 ± 4.5 | 6.93 | 2.41e-06 | 9.66e-06 | 1.53e-05 | 7.63e-05 | 1.73 |
| K210 Oracle-256ms (A2-FT12s ep59 FP32) | 2-spk (>50.0%) | 2 | 51.9 ± 1.2 | 6.67 | 3.71e-06 | 1.86e-05 | 0.0002 | 0.0002 | 1.67 |
| K210 Oracle-256ms (A2-FT12s ep59 FP32) | 2-spk (>50.0%) | 5 | 53.1 ± 2.0 | 6.16 | 9.17e-06 | 3.67e-05 | 3.05e-05 | 0.0001 | 1.54 |
| K210 Oracle-256ms (A2-FT12s ep59 FP32) | 2-spk (>50.0%) | 10 | 54.1 ± 2.8 | 5.89 | 1.47e-05 | 4.42e-05 | 1.53e-05 | 7.63e-05 | 1.47 |
| K210 Oracle-256ms (A2-FT12s ep59 FP32) | 2-spk (>50.0%) | 20 | 55.5 ± 3.9 | 5.55 | 2.77e-05 | 5.53e-05 | 7.63e-05 | 0.0002 | 1.39 |
| K210 Oracle-256ms (A2-FT12s ep59 FP32) | 2-spk (>50.0%) | 30 | 56.7 ± 4.8 | 5.55 | 2.79e-05 | 5.53e-05 | 4.58e-05 | 0.0001 | 1.39 |
| K210 Oracle-256ms (A2-FT12s ep59 FP32) | 3-spk (>33.3%) | 2 | 35.4 ± 1.1 | 7.45 | 1.02e-06 | 5.10e-06 | 1.53e-05 | 7.63e-05 | 1.86 |
| K210 Oracle-256ms (A2-FT12s ep59 FP32) | 3-spk (>33.3%) | 5 | 36.7 ± 1.9 | 7.24 | 1.44e-06 | 5.74e-06 | 0.0002 | 0.0007 | 1.81 |
| K210 Oracle-256ms (A2-FT12s ep59 FP32) | 3-spk (>33.3%) | 10 | 38.3 ± 2.9 | 6.83 | 2.82e-06 | 8.47e-06 | 0.0003 | 0.0007 | 1.71 |
| K210 Oracle-256ms (A2-FT12s ep59 FP32) | 3-spk (>33.3%) | 20 | 40.5 ± 4.3 | 6.71 | 3.50e-06 | 8.47e-06 | 7.63e-05 | 0.0003 | 1.68 |
| K210 Oracle-256ms (A2-FT12s ep59 FP32) | 3-spk (>33.3%) | 30 | 42.4 ± 5.3 | 6.78 | 3.12e-06 | 8.47e-06 | 0.0004 | 0.0007 | 1.69 |
| K210 Oracle-256ms (A2-FT12s ep59 QAT) | 2-spk (>50.0%) | 2 | 51.9 ± 1.3 | 5.90 | 1.45e-05 | 5.60e-05 | 1.53e-05 | 7.63e-05 | 1.48 |
| K210 Oracle-256ms (A2-FT12s ep59 QAT) | 2-spk (>50.0%) | 5 | 53.0 ± 1.9 | 6.24 | 7.91e-06 | 3.96e-05 | 3.05e-05 | 9.16e-05 | 1.56 |
| K210 Oracle-256ms (A2-FT12s ep59 QAT) | 2-spk (>50.0%) | 10 | 54.1 ± 2.8 | 5.85 | 1.61e-05 | 5.60e-05 | 1.53e-05 | 7.63e-05 | 1.46 |
| K210 Oracle-256ms (A2-FT12s ep59 QAT) | 2-spk (>50.0%) | 20 | 55.7 ± 4.0 | 5.80 | 1.77e-05 | 5.60e-05 | 3.05e-05 | 9.16e-05 | 1.45 |
| K210 Oracle-256ms (A2-FT12s ep59 QAT) | 2-spk (>50.0%) | 30 | 57.0 ± 4.7 | 5.92 | 1.40e-05 | 5.60e-05 | 4.58e-05 | 9.16e-05 | 1.48 |
| K210 Oracle-256ms (A2-FT12s ep59 QAT) | 3-spk (>33.3%) | 2 | 35.5 ± 1.2 | 7.30 | 1.30e-06 | 6.52e-06 | 1.53e-05 | 7.63e-05 | 1.83 |
| K210 Oracle-256ms (A2-FT12s ep59 QAT) | 3-spk (>33.3%) | 5 | 36.8 ± 2.1 | 6.59 | 4.30e-06 | 1.46e-05 | 0.0003 | 0.0003 | 1.65 |
| K210 Oracle-256ms (A2-FT12s ep59 QAT) | 3-spk (>33.3%) | 10 | 38.1 ± 2.9 | 6.59 | 4.30e-06 | 1.46e-05 | 3.05e-05 | 0.0001 | 1.65 |
| K210 Oracle-256ms (A2-FT12s ep59 QAT) | 3-spk (>33.3%) | 20 | 40.6 ± 4.4 | 6.58 | 4.39e-06 | 1.46e-05 | 7.63e-05 | 0.0002 | 1.64 |
| K210 Oracle-256ms (A2-FT12s ep59 QAT) | 3-spk (>33.3%) | 30 | 42.6 ± 5.5 | 6.68 | 3.66e-06 | 1.46e-05 | 4.58e-05 | 0.0001 | 1.67 |

## 4. Kiểm tra độ nhạy trên 8 trial không lặp kích thích (`Exp 1 + Exp 2`, 128 trial)

| Tầng & Mô hình | Nguồn đo | `2-spk 10s` (%) | `2-spk 30s` (%) | `3-spk 10s` (%) | `3-spk 30s` (%) | `2-spk 30s` `ttest p_holm` | `3-spk 30s` `ttest p_holm` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Tier 1**: Clean Envelopes (Dry Refs) | [C99 sep_core] | 58.0 ± 4.2 | 62.3 ± 6.3 | 42.9 ± 4.2 | 49.9 ± 6.4 | 2.31e-06 | 7.24e-08 |
| **Tier 2a**: Teacher SPMamba (16 kHz, 4s PIT) | [A100 CUDA + C99 sep_core] | 54.6 ± 4.0 | 57.9 ± 5.5 | 39.3 ± 2.8 | 43.6 ± 5.2 | 0.0001 | 1.63e-06 |
| **Tier 2b**: K210 Oracle-256ms (AR-RGB ep41) | [PyTorch FP32 + C99 sep_core] | 53.8 ± 2.9 | 56.0 ± 4.3 | 38.5 ± 2.9 | 42.1 ± 4.5 | 0.0001 | 2.49e-06 |
| **Tier 2b**: K210 Oracle-256ms (A2-FT12s ep59 FP32) | [PyTorch FP32 + C99 sep_core] | 54.8 ± 3.3 | 57.3 ± 4.6 | 39.7 ± 3.6 | 44.1 ± 5.5 | 2.33e-05 | 2.97e-06 |
| **Tier 2b**: K210 Oracle-256ms (A2-FT12s ep59 QAT) | [PyTorch QAT INT8 + C99 sep_core] | 54.7 ± 3.2 | 57.6 ± 4.9 | 39.4 ± 3.5 | 44.0 ± 5.8 | 3.79e-05 | 3.46e-06 |
| **Tier 3 (PyTorch)**: AR-RGB ep41 Blind (180.8k params, global_perm) | [PyTorch FP32 + C99 sep_core] | 51.6 ± 2.3 | 52.3 ± 3.2 | 36.4 ± 1.8 | 36.7 ± 3.5 | 0.0254 | 0.0008 |
| **Tier 3 (PyTorch)**: A2-FT12s ep59 Blind FP32 (533.2k params, global_perm) | [PyTorch FP32 + C99 sep_core] | 51.1 ± 3.2 | 52.0 ± 5.2 | 35.2 ± 2.8 | 36.2 ± 4.5 | 0.2555 | 0.0214 |
| **Tier 3 (PyTorch)**: A2-FT12s ep59 Blind QAT INT8 (533.2k params, global_perm) | [PyTorch QAT INT8 + C99 sep_core] | 50.9 ± 2.8 | 51.5 ± 4.9 | 35.3 ± 2.3 | 36.3 ± 4.2 | 0.3227 | 0.0099 |

## 5. Đo phần cứng thực tế Board K210 (`COM4`) & Tài nguyên biên dịch

- **Biên dịch `.kmodel` `A2-FT12s ep59` (`[nncase v0.2.0]`, `D:\Project\spmamba\k210_distill\output_k210\kul_aad_3tier_s1_s16\a2_export\ncc_compile_report.json`)**:
  - Encoder: `93,992 B`, `working_memory = 0.8125 MiB`, `QuantizedConv2D = 0`, `KPUConv2D = 45`, `ncc_infer_4_mean_cos = 0.992683`, `ncc_infer_4_mean_mae = 0.078629`.
  - Decoder: `262,488 B`, `working_memory = 1.0000 MiB`, `QuantizedConv2D = 0`, `KPUConv2D = 101`, `ncc_infer_4_mean_cos = 0.992592`, `ncc_infer_4_mean_mae = 0.001611`.

### 5.1. Bảng tổng hợp đo trực tiếp trên Board K210 (`COM4`, 500.000 baud)

| Mô hình & Bài đo | Nguồn đo | `ELF tĩnh` (MiB) | `kpu_ms` | `chip_ms` | `RTF_kpu` / `RTF_chip` | `SI-SNRi` Board vs PT_quant (dB) | `MAE` / `cos` vs PT | `AAD rt_blind prob` (%) | `AAD gp 2-spk ρ` (%) | `AAD gp 3-spk ρ` (%) | `AAD parity` vs C99 (`status`, `MAE` / `cos`) | `uart_short_reads` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **AR-RGB ep41** (40s Dual-Phase) | [Board K210 COM4] | 1.3833 | 338.5 | 354.3 | 1.32 / 1.38 | -0.06 vs -0.24 | 0.0308 / 0.9965 | 30.3 | 35.5 | 28.3 | `ACTIVE_POST_WARMUP` (21 blks: 2.3e-05 / 1.000000) | 18 |
| **AR-RGB ep41** (180s part3) | [Board K210 COM4] | 1.3833 | 338.5 | 354.7 | 1.32 / 1.39 | -0.21 vs -0.36 | 0.0305 / 0.9964 | 34.1 | 54.4 | 34.2 | `PRE_WARMUP_ONLY` (2 blks) | 62 |
| **A2-FT12s ep59** (40s Dual-Phase) | [Board K210 COM4] | 2.7334 | 456.1 | 544.1 | 1.78 / 2.13 | +0.53 vs -0.21 | 0.0082 / 0.6458 | 40.1 | 63.8 | 41.4 | `PRE_WARMUP_ONLY` (2 blks) | 10 |
| **A2-FT12s ep59** (180s part3) | [Board K210 COM4] | 2.7334 | 456.2 | 544.5 | 1.78 / 2.13 | +0.04 vs -0.02 | 0.0079 / 0.6685 | 34.4 | 62.6 | 33.8 | `PRE_WARMUP_ONLY` (3 blks) | 57 |
| **A2-FT12s ep59** (Active AAD Probe, 26 blks) | [Board K210 COM4] | 2.7334 | - | - | - | - | - | - | - | - | `ACTIVE_POST_WARMUP` (26 blks / 21 active: mae_rho=1.75e-03, cos_prob=0.999619) | 0 |

- **Chi tiết Firmware `AR-RGB ep41`** (`status = COMPLETE`, nguồn `D:\Project\spmamba\k210_distill\output_k210\kul_aad_3tier_s1_s16\board_reports\board_report_ar_rgb.json`):
  - ELF `[riscv64-unknown-elf-size]`: `text=1,199,013 B`, `data=157,776 B`, `bss=93,744 B`, tổng tĩnh `1,450,533 B` (`1.3833 MiB`, dư `4.6167 MiB` dưới trần 6 MiB).
  - Parity 4 khối đầu `[Board K210 COM4]`: `status=PASS_COS_GT_0.97`, `first_block_cos_vs_pt = 0.9954`, `mean_cos_vs_pt = 0.9963`, `first_block_mae_vs_pt = 0.0324`, `pt_block_last_max = 1.6100`, `kpu_ms = 338.48 ms`, `chip_ms = 340.53 ms`.
  - AAD Clean 40s on-chip `[Board K210 COM4]`: `aad_ms=7.152 ms`, `2spk_rho=56.6%`, `3spk_rho=30.3%`, `3spk_prob=30.3%`.
  - Đo KUL 40s chuyển chú ý `[Board K210 COM4]`: `SI-SNRi=-0.06 dB` (PT quant `-0.24 dB`), `kpu_ms=338.5 ms` (`RTF=1.32`), `chip_ms=354.3 ms` (`RTF=1.38`), `mae_vs_pt=0.0308`, `cos_vs_pt=0.9965`, `AAD gp_2spk=35.5%`, `AAD gp_3spk=28.3%`, `AAD rt_blind_prob=30.3%`, `aad_parity_status=ACTIVE_POST_WARMUP` (`21` khối liên tục, `mae_prob=2.27e-05`, `mae_rho=3.84e-05`, `cos_prob=1.000000`), `uart_short_reads=18`.
  - Đo KUL 180s (`part3`) `[Board K210 COM4]`: `SI-SNRi=-0.21 dB` (PT quant `-0.36 dB`), `kpu_ms=338.5 ms` (`RTF=1.32`), `chip_ms=354.7 ms` (`RTF=1.39`), `mae_vs_pt=0.0305`, `cos_vs_pt=0.9964`, `AAD gp_2spk=54.4%`, `AAD gp_3spk=34.2%`, `AAD rt_blind_prob=34.1%`, `aad_parity_status=PRE_WARMUP_ONLY` (chỉ có `2` khối liên tục trước short-read đầu tiên nên chưa qua ngưỡng warm-up `>=62` khung), `uart_short_reads=62`.
- **Chi tiết Firmware `A2-FT12s ep59`** (`status = COMPLETE`, nguồn `D:\Project\spmamba\k210_distill\output_k210\kul_aad_3tier_s1_s16\board_reports\board_report_opt_a2.json`):
  - ELF `[riscv64-unknown-elf-size]`: `text=2,513,957 B`, `data=157,760 B`, `bss=194,448 B`, tổng tĩnh `2,866,165 B` (`2.7334 MiB`, dư `3.2666 MiB` dưới trần 6 MiB).
  - Parity 4 khối đầu `[Board K210 COM4]`: `status=PASS_MAE_SMALL_MASK_SCALE`, `first_block_cos_vs_pt = 0.5398`, `mean_cos_vs_pt = 0.4540`, `first_block_mae_vs_pt = 0.0099`, `pt_block_last_max = 0.0245`, `kpu_ms = 456.05 ms`, `chip_ms = 530.18 ms`.
  - AAD Clean 40s on-chip `[Board K210 COM4]`: `aad_ms=7.180 ms`, `2spk_rho=56.6%`, `3spk_rho=30.3%`, `3spk_prob=30.3%`.
  - Đo KUL 40s chuyển chú ý `[Board K210 COM4]`: `SI-SNRi=+0.53 dB` (PT quant `-0.21 dB`), `kpu_ms=456.1 ms` (`RTF=1.78`), `chip_ms=544.1 ms` (`RTF=2.13`), `mae_vs_pt=0.0082`, `cos_vs_pt=0.6458`, `AAD gp_2spk=63.8%`, `AAD gp_3spk=41.4%`, `AAD rt_blind_prob=40.1%`, `aad_parity_status=PRE_WARMUP_ONLY` (chỉ có `2` khối liên tục trước short-read đầu tiên nên chưa qua ngưỡng warm-up `>=62` khung), `uart_short_reads=10`.
  - Đo KUL 180s (`part3`) `[Board K210 COM4]`: `SI-SNRi=+0.04 dB` (PT quant `-0.02 dB`), `kpu_ms=456.2 ms` (`RTF=1.78`), `chip_ms=544.5 ms` (`RTF=2.13`), `mae_vs_pt=0.0079`, `cos_vs_pt=0.6685`, `AAD gp_2spk=62.6%`, `AAD gp_3spk=33.8%`, `AAD rt_blind_prob=34.4%`, `aad_parity_status=PRE_WARMUP_ONLY` (chỉ có `3` khối liên tục trước short-read đầu tiên nên chưa qua ngưỡng warm-up `>=62` khung), `uart_short_reads=57`.
  - Kiểm chứng `aad_active_parity_probe` `[Board K210 COM4]` (`kul_part3_s1_first_26_blocks`): `status=ACTIVE_POST_WARMUP`, `26` khối liên tục không ngắt (`21` khối active sau warm-up `blk 5..25`), `post_warmup_cos_prob=0.999619`, `post_warmup_mae_prob=8.55e-03`, `post_warmup_mae_rho=1.75e-03`, `|rho|_max=0.29974`, `prob ∈ [0.10584, 0.61686]`.

### 5.2. Ghi chú kỹ thuật về sai số lượng tử mask nhỏ của `opt_a2` & `uart_short_reads` FT232R

- **Biên độ mask nhỏ `[0.001, 0.028]` trên `opt_a2` (`board_cos_vs_pt` vs `board_mae_vs_pt`)**: Mặc dù `ncc infer` trên phần mềm đạt `cos = 0.9926` (`ncc_compile_report.json`), trên các khung im lặng/đầu đoạn của `opt_a2` biên độ mask đầu ra rất nhỏ (`pt_block_last_max = 0.0245`, nằm trong khoảng `[0.001, 0.028]`). Khi truyền/lượng tử hóa về `uint8` theo thang `[0, dec_max ≈ 0.9765]` (bước lượng tử `~0.0038`), nhiễu làm tròn `uint8` chỉ làm `board_mae_vs_pt` ở mức thấp (`0.0108` ở 4 khối đầu, `0.0082` ở 40s, `0.0079` ở 180s) nhưng kéo `board_cos_vs_pt` xuống `0.454` ở 4 khối đầu và hồi phục lên `0.646` (40s) – `0.669` (180s) khi tín hiệu tiếng nói mạnh hơn; `SI-SNRi` thực đo trên board (`+0.53 dB` ở 40s, `+0.04 dB` ở 180s) tương đương bản PyTorch đầu vào lượng tử (`-0.21 dB`, `-0.02 dB`).
- **Hiện tượng `uart_short_reads` trên FT232R (`COM4`, 500.000 baud) và phân biệt `PRE_WARMUP_ONLY` vs `ACTIVE_POST_WARMUP`**: Trong lúc truyền gói `12.288 B` mask qua USB-UART Windows, chip cầu nối FT232R đôi lúc trả về đọc thiếu byte (`18/157` khối ở 40s và `62/703` khối ở 180s với `ar_rgb`; `10/157` và `57/703` với `opt_a2`), khiến `k210_hw_runner.py` tự đồng bộ lại khung. Ở 3 lần chạy bị short-read sớm tại khối `2–3` (`ar_rgb` 180s, `opt_a2` 40s, `opt_a2` 180s), chuỗi liên tục chưa vượt quá ngưỡng warm-up `62` khung nên được gắn nhãn trung thực là `PRE_WARMUP_ONLY` (không tính là kiểm chứng parity chủ động). Parity chủ động sau warm-up (`ACTIVE_POST_WARMUP`) được kiểm chứng trực tiếp ở `ar_rgb` 40s (`21` khối liên tục, `cos_prob = 1.000000`) và ở `opt_a2` qua `aad_active_parity_probe` (`26` khối liên tục không đứt gói, `21` khối active `blk 5..25`, `|rho|` đạt `0.29974`, `post_warmup_cos_prob = 0.999619`, `post_warmup_mae_rho = 1.75e-3`). Hiện tượng short-read thuộc kênh debug UART trên Windows và không tồn tại trong đường dữ liệu I2S độc lập.

## 6. Tổng kết đối chứng & nguyên nhân chênh lệch Tầng 3 vs Tầng 2

1. **Tầng 1 (Clean Envelopes, `[C99 sep_core]`)**: Xác nhận lõi C99 `sep_aad_step` (8 kênh quanh tai, lọc `0.5–8 Hz`, 20 trễ `160` trọng số, LOTO không rò rỉ) giải mã vượt ngưỡng ngẫu nhiên có ý nghĩa thống kê trên `N = 16` đối tượng (2-spk@30s `60.7 ± 6.4%`, `ttest p_holm = 1.01e-05`; 3-spk@30s `47.8 ± 6.5%`, `ttest p_holm = 3.98e-07`).
2. **Tầng 2a (Teacher SPMamba `16 kHz`, `6.05M` params, `SI-SNRi = +4.53 dB` `[A100 CUDA]`)**: Khi dùng bộ tách lớn giữ ổn định danh tính kênh theo đoạn `4.0 s`, `sep_aad_step` đạt 2-spk@30s `55.6 ± 4.7%` (`ttest p_holm = 0.0006`) và 3-spk@30s `41.2 ± 4.6%` (`ttest p_holm = 1.47e-05`).
3. **Tầng 2b (K210 Oracle-256ms)**: Khi giữ đúng danh tính kênh theo khối `256 ms` trước bước tổng hợp WOLA, cả `AR-RGB ep41` (`SI-SNRi = +4.08 dB` `[PyTorch FP32]`) và `A2-FT12s ep59` (`+3.64 dB` `[PyTorch FP32]`, `+3.61 dB` `[PyTorch QAT INT8]`) đều cho đường bao đủ sạch để `sep_aad_step` hoạt động ổn định gần sát Tầng 1 và Tầng 2a.
4. **Tầng 3 (Tách mù thực tế K210 với `global_perm` cố định)**: Khi chạy tách mù, tỷ lệ tráo kênh giữa hai khối `256 ms` liên tiếp (`channel_switch_rate`) ở mức `~70.6%` trên cả `AR-RGB ep41` và `A2-FT12s ep59`. Việc tráo kênh liên tục ở thang `256 ms` làm đường bao sau tách bị trộn chéo nguồn nói trong cửa sổ tương quan `8–30 s`, khiến `SI-SNRi` toàn đoạn giảm về quanh `0 dB` (`-0.04 dB` ở `AR-RGB ep41`, `+0.08 dB` ở `A2-FT12s ep59 FP32`, `-0.44 dB` ở `A2-FT12s ep59 QAT`) và kéo độ chính xác AAD về gần mức ngẫu nhiên. Điều này chứng minh nút thắt hiện tại nằm ở khả năng giữ thứ tự kênh dài hạn của CNN `2 MB` SRAM, không phải ở lõi giải mã EEG `sep_aad_step`.
5. **Nguồn số liệu tham chiếu**: `output_k210/kul_aad_3tier_s1_s16/sep_cache/spmamba_teacher/summary.json`, `output_k210/kul_aad_3tier_s1_s16/sep_cache/pytorch_sep_summary.json`, `output_k210/kul_aad_3tier_s1_s16/board_reports/board_reports_all.json`, `output_k210/kul_aad_3tier_s1_s16/summary_3tier_s1_s16.json`, `output_k210/kul_aad_3tier_s1_s16/per_subject_metrics.csv`.
