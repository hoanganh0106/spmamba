# Hệ Thống Tách Nguồn Âm Thanh, Trợ Thính K210 + Ear-EEG AAD & Phân Tích Âm Tim/Phổi (SPMamba)

Kho lưu trữ này tổng hợp mã nguồn nghiên cứu và thực nghiệm dựa trên kiến trúc **SPMamba** (*State-Space Model for Audio Source Separation*), được tổ chức thành **3 thư mục độc lập** tương ứng với 3 hạng mục của đề tài:

```text
.
├── AGENTS.md                  # Quy chuẩn bắt buộc cho mọi thành viên và AI agent (Cursor, Codex, Antigravity, Claude, Copilot)
├── spmamba/                   # 1. Mô hình Teacher SPMamba tách 3 người nói (16 kHz, 6.05M tham số)
├── hls/                       # 2. Tách âm Tim/Phổi & Nhận dạng âm bệnh lý bất thường (HLS-CMDS, 4 kHz)
├── k210_distill/              # 3. Máy trợ thính độc lập Kendryte K210 (8 kHz) + Giải mã chú ý thính giác Ear-EEG AAD (C99)
│   ├── HANDOFF_2026_12_07.md  # Tài liệu bàn giao đầy đủ (giải thích dễ hiểu + số liệu kiểm chứng + hướng dẫn DGX A100)
│   ├── WORKLOG.md             # Sổ nhật ký bàn giao liên tục trên GitHub của cả nhóm
│   ├── kul_aad_benchmark/     # Pipeline đánh giá thống kê 3 tầng trên KU Leuven S1..S16 (320 trial, LOTO C99)
│   ├── k210_firmware/c/       # Firmware C99 chạy trực tiếp trên Kendryte K210 (KPU + FPU + sep_aad_step)
│   └── reports/               # Báo cáo & bảng số liệu đã kiểm chứng lưu trong Git
└── LICENSE
```

---

## Dành cho Thành viên mới & AI Agent trong Nhóm

Trước khi chỉnh sửa mã nguồn, nộp job trên cụm **DGX A100 (`172.16.3.8`)** hoặc nạp firmware lên **Board K210 (`COM4`)**, mọi thành viên và AI agent bắt buộc đọc theo thứ tự:

1. **[`AGENTS.md`](AGENTS.md)**: Ràng buộc sản phẩm máy trợ thính độc lập, ràng buộc vật lý K210, quy tắc báo cáo số liệu kèm thẻ nguồn, 6 luật vận hành cụm DGX A100, và quy trình cập nhật tiến độ lên GitHub sau mỗi phiên làm việc.
2. **[`k210_distill/WORKLOG.md`](k210_distill/WORKLOG.md)**: Mục mới nhất ở đầu file để biết đồng nghiệp vừa làm gì và Job SLURM nào đang chạy.
3. **[`k210_distill/HANDOFF_2026_12_07.md`](k210_distill/HANDOFF_2026_12_07.md)**: Bức tranh tổng quan dễ hiểu (Phần I), bảng số liệu kiểm chứng đầy đủ (Phần II), và hướng dẫn kết nối Tailscale + SSH + SLURM A100 (Phần III).

---

## 1. [`spmamba/`](spmamba/README.md) — Tách Nguồn Tiếng Nói Đa Người Nói (Teacher 16 kHz)

- **Bài toán:** Tách 3 nguồn người nói từ hỗn hợp có nhiễu ở tần số lấy mẫu `16 kHz` (`6.05M` tham số).
- **Tính năng chính:**
  - Pipeline nạp dữ liệu HDF5 tốc độ cao (`H5DataModule`) hỗ trợ chia tập tất định (`train`/`val`/`test`), cắt đoạn ngẫu nhiên khi huấn luyện và đánh giá toàn phần khi kiểm thử.
  - Hỗ trợ tự động khôi phục huấn luyện (`--resume`), lưu checkpoint định kỳ và theo dõi qua Weights & Biases (`--wandb`).
  - Bộ cấu hình cho Colab T4 16GB (`configs/spmamba-3speakers.yml`), RTX 5080 16GB (`configs/spmamba-h5-5080.yml`), NVIDIA A100 80GB (`configs/spmamba-h5-a100.yml`) và H100 80GB (`configs/spmamba-h5-h100.yml`).
  - Công cụ kiểm toán độ phức tạp tính toán (`measure_macs.py`) có tính phần `selective_scan` trong kernel CUDA của Mamba.
- Xem hướng dẫn chi tiết tại: **[`spmamba/README.md`](spmamba/README.md)**.

---

## 2. [`hls/`](hls/README.md) — Tách Âm Tim/Phổi & Nhận Dạng Âm Bất Thường (HLS-CMDS, 4 kHz)

- **Bài toán:** Gồm 2 giai đoạn nối tiếp trên bộ dữ liệu âm thanh ống nghe số **HLS-CMDS** (`4 kHz`):
  1. **Giai đoạn 1 — Tách âm Tim và Phổi (`audio_train.py`, `test_hls.py`):** Huấn luyện SPMamba với `FixedOrderLossWrapper` để cố định kênh đầu ra `ch0 = Tim`, `ch1 = Phổi`, đảm bảo phân hoạch dữ liệu tách biệt nguồn (*source-disjoint split*).
  2. **Giai đoạn 2 — Nhận dạng âm bất thường (`train_hls_cls.py`, `test_hls_cls.py`):** Mô hình `HLSClassifier` (Log-Mel Frontend + CNN + Dual-Head) dự đoán đồng thời xác suất bất thường nhị phân và phân loại bệnh lý đa lớp (10 lớp âm tim, 6 lớp âm phổi) với kiểm định chéo lồng nhau 5-fold.
- Xem hướng dẫn chi tiết tại: **[`hls/README.md`](hls/README.md)** và **[`hls/DATASETS.md`](hls/DATASETS.md)**.

---

## 3. [`k210_distill/`](k210_distill/README.md) — Tách Âm Streaming Trên Kendryte K210 (8 kHz) & Giải Mã Chú Ý Thính Giác Ear-EEG AAD

- **Bài toán sản phẩm:** Máy trợ thính độc lập (không phụ thuộc PC khi vận hành) thực hiện **tách mù 3 người nói** theo luồng cửa sổ trượt `8 kHz` (`[3, 128, 32]`, cửa sổ `512 ms`, bước nhảy `256 ms`) trên chip **Kendryte K210** (`6 MiB` SRAM chung + `2 MiB` KPU SRAM), nối tiếp bởi tầng **8 kênh Ear-EEG AAD (`sep_aad_step` C99)** để chọn kênh người dùng đang chú ý nghe.
- **Hiện trạng đã kiểm chứng (mốc `07/12/2026`):**
  - **Chứng minh thống kê lõi C99 Ear-EEG AAD trên toàn bộ 16 đối tượng KU Leuven (`S1..S16`, `320` trial, LOTO không rò rỉ):**
    - **Tầng 1 (Đường bao sạch, `[C99 sep_core]`)**: 2-spk@30s đạt **`60.7 ± 6.4%`** (ngẫu nhiên `50.0%`, `p_holm = 1.01e-05`), 3-spk@30s đạt **`47.8 ± 6.5%`** (ngẫu nhiên `33.3%`, `p_holm = 3.98e-07`).
    - **Tầng 2 (Khóa kênh chuẩn)**: `Teacher SPMamba` (`SI-SNRi = +4.53 dB` `[A100 CUDA + C99 sep_core]`) đạt **`55.6 ± 4.7%`**; mô hình K210 giữ kênh `Oracle-256ms` (`AR-RGB ep41` `+4.08 dB`, `A2-FT12s ep59` `+3.64 / +3.61 dB` `[PyTorch + C99 sep_core]`) đạt **`55.6% – 57.0%`**, xác nhận chất lượng tách cục bộ `256 ms` của K210 đủ sạch cho AAD.
    - **Tầng 3 (Tách mù K210)**: tỷ lệ tráo kênh giữa các khối `256 ms` hiện ở mức `~70.6%`, làm `SI-SNRi` toàn bài giảm về `-0.44 .. +0.08 dB` và AAD 2-spk@30s về `52.1–53.1%` (đã hoàn tất kiểm chứng giới hạn vật lý của cả 3 nhánh `Option A1 / A2 / A3` trên K210 `2 MiB` SRAM; xem chi tiết tại `k210_distill/HANDOFF_2026_12_07.md`).
  - **Đo trực tiếp trên phần cứng K210 (`COM4`, `[Board K210]`):**
    - Firmware C99 (`k210_firmware/c/`) biên dịch sạch với `QuantizedConv2D == 0` trên `nncase v0.2.0`, chạy khớp C99 AAD `cos_prob = 0.999619 – 1.000000` (`AR-RGB ep41`: `ELF 1.38 MiB`, `chip_ms = 354.3 ms`, `RTF = 1.38`; `A2-FT12s ep59`: `ELF 2.73 MiB`, `chip_ms = 544.1 ms`, `RTF = 2.13`).
- Xem hướng dẫn đầy đủ tại: **[`k210_distill/README.md`](k210_distill/README.md)** và **[`k210_distill/HANDOFF_2026_12_07.md`](k210_distill/HANDOFF_2026_12_07.md)**.

---

## Cài đặt môi trường

Mỗi thư mục đi kèm tệp cấu hình môi trường Conda `look2hear.yml` (Python 3.10+, PyTorch 2.x, `mamba-ssm`, `pytorch-lightning`):

```bash
conda env create -f spmamba/look2hear.yml
conda activate look2hear
```
