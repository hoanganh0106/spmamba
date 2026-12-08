# Nhật Ký Công Việc Nhóm (Team Worklog — K210 & Ear-EEG AAD)

File này là **sổ bàn giao liên tục trên GitHub** giữa các thành viên và AI agent trong nhóm.
**Quy tắc bắt buộc (theo `AGENTS.md` §6):**
1. Mỗi lần hoàn thành một thay đổi mã nguồn, phép đo hoặc thí nghiệm, hãy **chèn mục mới lên TRÊN CÙNG** của phần `Lịch sử cập nhật` (ngay bên dưới khung mẫu), **không xóa các mục cũ**.
2. Mọi số liệu phải ghi rõ thẻ nguồn đo (`[PyTorch FP32]`, `[PyTorch QAT INT8]`, `[Board K210]`, `[C99 sep_core]`, `[A100 CUDA]`, `[Compiler/IR]`, hoặc `Chưa kiểm chứng`).
3. Các file báo cáo `.md` / `.json` / `.csv` nhẹ (`< 500 KB`) cần chép bản sao vào `k210_distill/reports/<ten_thi_nghiem>/` để push kèm lên Git (vì `output_k210/` nằm trong `.gitignore`).

## Mẫu ghi cập nhật mới (copy khung này dán lên đầu mục Lịch sử)

```markdown
### [YYYY-MM-DD HH:MM] — <Tên thành viên> (`<branch>`)
- **Mục tiêu & Thay đổi chính:** <Mô tả ngắn gọn 1–3 dòng; mỗi thí nghiệm chỉ đổi 1 thứ>
- **File tác động:** `<đường dẫn file code / config / report>`
- **Kiểm chứng & Số đo:**
  - Test: `<lệnh test đã chạy>` → `<PASS/FAIL>`
  - Số đo: `<SI-SNRi PyTorch / Board K210 / Oracle-256ms hoặc AAD N đối tượng, số trial, LOTO + thẻ nguồn>`
- **Trạng thái Server / Board & Bước tiếp theo:** `<Job SLURM nào đang chạy, việc cần làm tiếp>`
```

---

## Lịch sử cập nhật (Mới nhất ở trên)

### [2026-12-08 12:12] — Hoàng Anh (`main`)
- **Mục tiêu & Thay đổi chính:**
  1. Kiểm tra kết quả chạy qua đêm của nhánh **Option A1 v2 (`K210RSANStreamNet`, `Job 18131`, `16h28p` trên `dgx01`)**, chẩn đoán nguyên nhân không hội tụ trên giọng thật KUL, và dừng `Job 18131` (`scancel 18131`, giữ nguyên toàn bộ `epoch=0,2,3,4,5-best.ckpt` & `last.ckpt`, không chạm job `18258`/`18264` của đồng nghiệp) để giải phóng GPU `dgx01`.
  2. Khép lại trọn bộ thực nghiệm cả 3 nhánh Phương án A (`A1`, `A2`, `A3`) trên phần cứng K210 (`2 MiB` KPU SRAM).
- **File tác động:**
  - `k210_distill/WORKLOG.md`, `k210_distill/HANDOFF_2026_12_07.md`, `AGENTS.md`, `k210_distill/AGENTS.md`, `README.md`, `k210_distill/README.md`
  - `k210_distill/reports/optA1_v2_probe/optA1_v2_ep5_kul_probe.json`
- **Kiểm chứng & Số đo:**
  - Validation trên `data_30h.h5` qua 6 epoch (`[A100 CUDA]`, nguồn `k210-optA1-rsan-v2-18131.out`): Epoch 0 `val_raw_sisnri_db = -2.73 dB` (`val_rsan_score = 9.7362`, best duy nhất); Epoch 1 `-11.70 dB`; Epoch 2 `-6.39 dB`; Epoch 3 `-5.26 dB`; Epoch 4 `-5.79 dB` (kết thúc 5 epoch PIT warmup); Epoch 5 `-5.24 dB` (`val_rsan_score = 12.8136`, `EarlyStopping wait_count = 5/18`).
  - Phép thử trên 4 đoạn `4 s` giọng 3 người KUL với `last.ckpt` (`[PyTorch CPU]`, `reports/optA1_v2_probe/optA1_v2_ep5_kul_probe.json`): `eval()` FP32 `SI-SNRi = -4.51 dB`, trần `Oracle-256ms = -3.74 dB`, biên độ mặt nạ 3 lượt lệch mạnh `[0.367, 0.163, 0.143]` và chồng chéo cao (`cosine = 0.396..0.520`); `eval()` QAT INT8 `-4.62 dB` (`Oracle-256ms = -3.76 dB`); `train()` BN FP32 `-3.14 dB` (`Oracle-256ms = -2.81 dB`).
  - Nguyên nhân: Ép 1 mạng `out_channels = 1` dùng chung `BatchNorm2d` chạy 3 lượt tuần tự khiến thống kê `running_mean/var` bị lượt cuối (`Residual = 1 - M_0 - M_1`) ghi đè, đồng thời ở khối đầu khi `Profile = 0` mạng 1 đầu ra không phân tách được người nói nào cần trích trước trong 3 giọng chồng nhau (kèm chi phí phần cứng K210 3 lượt KPU `RTF ≈ 4.0` `[Ước lượng từ số đo Board K210]`).
  - Test: `python tests/test_sep_core.py` → `3/3 PASS`.
- **Trạng thái Server / Board & Bước tiếp theo:**
  - Không còn job K210 nào của nhánh Option A đang chạy trên `dgx01` (trên cụm hiện có `Job 18258` trên `dgx02` và `18264` `PENDING` của đồng nghiệp — giữ nguyên tuyệt đối).
  - Kết luận kỹ thuật trên K210 đã khép kín (`AR-RGB ep41` và `A2-FT12s ep59` là 2 mốc tách cục bộ tốt nhất `+3.61 .. +4.08 dB` `Oracle-256ms`); bước tiếp theo của dự án tập trung hoàn thiện nối chuỗi STFT/iSTFT/I2S nhúng hoặc tiến hóa sang vi điều khiển thế hệ mạnh hơn (ví dụ K230 RVV 1.0 / STM32N6 / HiFi 5 DSP) để chạy mô hình giữ trạng thái kênh dài hạn ở độ phân giải hẹp `31.25 Hz/bin` với `RTF < 1.0`.

### [2026-12-07 23:35] — Hoàng Anh (`main`)
- **Mục tiêu & Thay đổi chính:**
  1. Xây dựng và nghiệm thu trọn bộ benchmark thống kê đa đối tượng **KU Leuven (`S1..S16`, `N = 16`, `320` trial, LOTO zero-leakage)** chạy trực tiếp trên lõi nhúng **C99 `sep_aad_step`** qua 3 tầng đối chứng (`Tier 1 Clean`, `Tier 2a Teacher SPMamba` + `Tier 2b K210 Oracle-256ms`, `Tier 3 Blind K210` trên cả PyTorch lẫn phần cứng `COM4`).
  2. Hoàn tất huấn luyện hội thoại đa lượt `12 s` có khoảng nghỉ cho nhánh `Option A2` (`Job 18174`, `60` epoch), biên dịch `.kmodel` (`QuantizedConv2D = 0`), đo trên board K210 `COM4`, và chẩn đoán nguyên nhân cổ chai `16 × 4` làm mất họa âm $F_0$ khi khóa kênh trên KUL.
  3. Soạn tài liệu bàn giao chi tiết `k210_distill/HANDOFF_2026_12_07.md` và thiết lập quy chuẩn cộng tác nhóm trong `AGENTS.md`.
- **File tác động:**
  - `AGENTS.md`, `k210_distill/AGENTS.md`, `k210_distill/HANDOFF_2026_12_07.md`, `k210_distill/WORKLOG.md`
  - `k210_distill/kul_aad_benchmark/*`, `k210_distill/look2hear/models/k210_option_a.py`, `k210_distill/look2hear/datas/h5_datamodule.py`, `k210_distill/look2hear/system/distill_litmodule.py`, `k210_distill/k210_firmware/c/*`
  - `k210_distill/tests/test_kul_aad_pipeline.py`, `test_a2_conversational_finetune.py`, `test_option_a_architectures.py`, `test_sep_core.py`
  - `k210_distill/reports/kul_aad_3tier_s1_s16/*`, `reports/optA2_conv12s_ft_eval/*`, `reports/optA2_probe/*`
- **Kiểm chứng & Số đo:**
  - Test: `python tests/test_sep_core.py` (`3/3 PASS`); `python -m unittest discover -s tests -p "test_*.py" -v` (`16/16 PASS`).
  - `Tier 1 Clean` (`N=16`, `320` trial LOTO, `[C99 sep_core]`): 2-spk@30s = **`60.7 ± 6.4%`** (`p_holm = 1.01e-05`), 3-spk@30s = **`47.8 ± 6.5%`** (`p_holm = 3.98e-07`).
  - `Tier 2a Teacher SPMamba` (`SI-SNRi = +4.53 dB` `[A100 CUDA + C99 sep_core]`): 2-spk@30s = **`55.6 ± 4.7%`** (`p_holm = 0.0006`).
  - `Tier 2b K210 Oracle-256ms` (`[PyTorch + C99 sep_core]`): `AR-RGB ep41` (`+4.08 dB`) đạt **`55.6 ± 5.1%`**; `A2-FT12s ep59 QAT` (`+3.61 dB`) đạt **`57.0 ± 4.7%`**.
  - `Tier 3 Blind K210`: tráo kênh `~70.6–71.0%` làm `SI-SNRi` toàn đoạn còn `-0.44 .. +0.08 dB` (`[PyTorch]`), AAD 2-spk@30s còn `52.1–53.1%`.
  - Đo thực tế `[Board K210 COM4]`: `AR-RGB ep41` (`ELF 1.3833 MiB`, `kpu = 338.5 ms`, `chip = 354.3 ms`, `RTF = 1.38`, `cos_prob = 1.000000`); `A2-FT12s ep59` (`ELF 2.7334 MiB`, `kpu = 456.1 ms`, `chip = 544.1 ms`, `RTF = 2.13`, `post_warmup_cos_prob = 0.999619`).
- **Trạng thái Server / Board & Bước tiếp theo:**
  - **SLURM Job `18131` (`k210-optA1-rsan-v2` — `K210RSANStreamNet` `128 × 32`) đang `RUNNING` trên `dgx01`** (đang ở Epoch 1 lúc `23:29 07/12/2026`). **Không được hủy.**
  - Bước tiếp theo: Khi `Job 18131` hội tụ (sau warmup ep `0..4`, ramp ep `5..9`, QAT ep `10+`), chấm checkpoint tốt nhất trên `data_30h` (`eval_optA_test.slurm`), đưa vào `kul_aad_benchmark/` (`Tier 3`) và biên dịch `.kmodel` nạp thử trên `COM4` (`--mode opt_a1`).
