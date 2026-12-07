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
