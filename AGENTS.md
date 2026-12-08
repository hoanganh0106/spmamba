# AGENTS.md — Quy chuẩn dự án máy trợ thính SPMamba & K210

File này dành cho **mọi thành viên và mọi AI agent** làm việc trong repo (Antigravity, Cursor, Codex, Claude Code, GitHub Copilot). Bản ở `k210_distill/AGENTS.md` phải giống hệt bản ở gốc repo; sửa một bản thì bắt buộc chép sang bản kia.

Trả lời người dùng bằng tiếng Việt, ngắn gọn, trung tính, dựa trên số đo thực tế.

---

## 1. Ràng buộc sản phẩm (không được vi phạm)

Sản phẩm cuối là **máy trợ thính độc lập**: người dùng đeo thiết bị, không có PC bên cạnh.

1. **Không phụ thuộc PC khi vận hành.** Toàn bộ chuỗi Mic (I2S) → STFT → tách âm (KPU/NPU) → khóa kênh → iSTFT → DAC (I2S) phải chạy trên phần cứng nhúng. PC và A100 chỉ dùng để huấn luyện, mô phỏng, debug và nạp firmware. Không đề xuất thiết kế nào đẩy tính toán runtime về PC.
2. **Không dùng Target Speaker Extraction hay speaker enrollment.** Khi vận hành, thiết bị không có mẫu giọng hay embedding nào của người nói từ trước. Bài toán là **tách mù (blind speech separation)** và tự giữ thứ tự kênh theo thời gian. Không đề xuất trích một người nói dựa trên mẫu giọng đăng ký trước, kể cả dưới tên gọi khác.
3. **EEG (AAD) là tầng chọn kênh, đứng sau bộ tách âm.** Nó chọn kênh nào được khuếch đại trong số các kênh đã tách.
4. **Tách 3 người nói.** Không đề xuất giảm xuống 2 kênh để bài toán dễ hơn.
5. **Đầu vào KPU chuẩn là `[3, 128, 32]`** (cửa sổ 512 ms, bước nhảy 256 ms ở 8 kHz, thuần CNN trên KPU SRAM ≤ 2 MB, không rơi toán tử conv xuống CPU `QuantizedConv2D == 0`). Không nhét BiGRU/Attention nặng ở độ phân giải đầy đủ lên CPU RISC-V 400 MHz của K210. Độ dài đoạn âm thanh dùng lúc train (số cửa sổ nối tiếp nhau, ví dụ 4 s hoặc 12 s) được phép đổi.

Nếu một yêu cầu của người dùng có vẻ mâu thuẫn với các điều trên, hãy nêu rõ mâu thuẫn và hỏi lại trước khi làm.

---

## 2. Ràng buộc vật lý

- **Thời gian thực**: RTF < 1,0 tính trên toàn bộ chip (KPU + DSP + AAD), không chỉ riêng `KPU.forward`.
- **Độ trễ mic → loa**: lý tưởng ≤ 20–30 ms; với xử lý theo khối, chấp nhận ≤ 100–250 ms. Độ trễ gồm thời gian đệm khối cộng thời gian tính, nên RTF < 1 chưa đủ để đạt.
- **KPU K210**: SRAM 2 MB (ngoài 6 MB SRAM chung), vừa khối T ≤ 32 khung (0,512 s ở 8 kHz, bước 0,256 s).
- **CPU RISC-V 400 MHz, không SIMD**: không chạy nổi Attention hay BiGRU trên phổ đầy đủ; từng đo RTF > 3.
- **UART chỉ để debug.** Trên thiết bị độc lập, dữ liệu đi I2S In → SRAM → KPU → I2S Out.

Những điều đã quan sát được từ file IR của `nncase` (luôn kiểm lại bằng `ir_lowering.dot` sau mỗi lần biên dịch `.kmodel`):

- Feature map có cạnh nhỏ hơn 4 (ví dụ `8×2`) rơi khỏi KPU, sinh `QuantizedConv2D` chạy trên CPU.
- Conv stride 2, `Upsample`/`ResizeImage`, `Concat` và phép cộng residual chạy trên CPU, kèm một lượt KPU → RAM → KPU (`KPUUpload`).
- Vì vậy thời gian suy luận không tỉ lệ với số tham số hay MACs. Trước khi đề xuất đổi kiến trúc, phải biên dịch thử `.kmodel` và đếm số toán tử trong IR (`QuantizedConv2D == 0`, `working_memory <= 2 MiB`), không chỉ đếm tham số.

---

## 3. Cách làm việc (mọi agent phải tuân thủ)

Các quy tắc dưới đây xuất phát từ lỗi thực tế từng xảy ra trong repo: tài liệu ghi số liệu không ai đo, báo cáo ghi "100% on-chip" khi STFT còn chạy trên PC, script dọn dẹp xóa mất checkpoint.

### Số liệu và tuyên bố

- **Mỗi con số đưa ra phải kèm nguồn**: đường dẫn file kết quả hoặc lệnh đã chạy, kèm thẻ rõ ràng: `[Board K210]`, `[PyTorch FP32]`, `[PyTorch QAT INT8]`, `[C99 sep_core]`, `[A100 CUDA]`, `[Compiler/IR]`, hoặc `[Ước lượng]`.
- Chỉ nói "xong", "đạt", "đã sửa" sau khi đã chạy kiểm chứng và đọc kết quả thực tế. Nếu không chạy được (không có board, không SSH được server), nói thẳng là **chưa kiểm chứng**.
- Chỉ gọi là **"on-chip"** phần thực sự chạy trên K210. Hiện tại STFT, iSTFT và dữ liệu EEG vẫn truyền từ PC qua UART để test; I2S mic và DAC chưa nối.
- Chỉ số tách âm chính là **SI-SNRi**. `SDR`/`SDRi` trong repo cũ đang đáng ngờ (độ lệch chuẩn 0,03 dB qua 1.350 mẫu), **không dùng để kết luận** cho tới khi hàm tính được kiểm tra lại.
- Khi báo kết quả tách âm, đưa cùng lúc **3 con số**: `PyTorch FP32` (hoặc `QAT`), `Board K210`, và `Trần với hoán vị Oracle theo khối 256 ms`. Ba số này chỉ ra lỗi nằm ở mô hình, ở lượng tử hóa, hay ở khóa kênh.
- Kết quả AAD trên 1 đối tượng và 1 đoạn 40 s không có ý nghĩa thống kê. Phải ghi rõ **số đối tượng (`N`)**, **tổng số trial**, và **cách chia train/test** (ví dụ Leave-One-Trial-Out không rò rỉ trên `S1..S16`, `320` trial).
- **Văn phong kỹ thuật ngắn gọn, trung tính.** Không dùng từ tâng bốc ("đột phá", "xuất sắc", "hoàn thiện 100%", "triệt để"). Trích dẫn bài báo không thay cho số đo.

### Thí nghiệm

- **Mỗi lần chỉ đổi một thứ**, giữ nguyên số đo của bản trước để đối chiếu công bằng.
- Trước khi nộp job train dài, kiểm tra giả thuyết bằng **phép thử rẻ nhất có thể** (ví dụ: hoán đổi kênh đầu vào `G ↔ B` hoặc `Guide_0 ↔ Guide_2` lúc suy luận để xem mạng có thực sự đọc kênh phản hồi không).
- Luôn đánh giá trên **cả tập in-domain (`data_30h.h5`, 1.350 mẫu test) lẫn tập thực tế KU Leuven (`KUL`)**. Hai tập có phân bố cao độ và khoảng nghỉ rất khác nhau.

### An toàn tài nguyên

- **Không xóa hay ghi đè** bất kỳ checkpoint, `.kmodel`, file kết quả hay thư mục nào đã có trong `output_k210/` hoặc `/home/user05/my_project/runs/`. Mọi thí nghiệm mới phải ghi ra thư mục mới có gắn ngày/nhãn.
- **Không tự ý nộp (`sbatch`/`srun`) hay hủy (`scancel`) job SLURM**, không chạy script "clean" hay "dọn dẹp", nếu chưa được người phụ trách đồng ý rõ cho đúng hành động đó. Trước khi thao tác trên server, kiểm tra `squeue` để không đụng job đang chạy của đồng nghiệp.
- Không sửa đè các file báo cáo lịch sử hoặc `HANDOFF_YYYY_MM_DD.md` cũ khi không được yêu cầu; tạo bản mới theo ngày hoặc ghi tiếp vào `k210_distill/WORKLOG.md`.

### Môi trường & Truy cập Server DGX A100 (`172.16.3.8`)

- Repo có ba package cùng tên `look2hear` (`k210_distill/`, `spmamba/`, `hls/`). Mọi việc liên quan K210 và EEG-AAD chạy từ thư mục `k210_distill/` (đặt `PYTHONPATH` trỏ vào `k210_distill`; in `look2hear.models.__file__` nếu nghi import nhầm).
- Board K210 cắm ở cổng serial (mặc định `COM4` trên máy chính).
- **Quy trình kết nối Server DGX A100 (`172.16.3.8`, port `22`)** *(chi tiết đầy đủ xem tại mục III.3 trong `k210_distill/HANDOFF_2026_12_07.md`)*:
  1. **Tailscale VPN:** Nhận riêng `Tailscale Auth Key` từ trưởng nhóm, chạy `tailscale up --authkey=<KEY>` và kiểm tra `tailscale status` (`Running`). Trên Windows + WSL2, ưu tiên dùng OpenSSH gốc trên Windows hoặc `python deploy_optA_to_a100.py` trên Windows vì WSL2 có thể mất route Tailscale sau khi sleep.
  2. **SSH & Biến xác thực:** Nhận riêng `<SSH_USER>` và `<SSH_PASSWORD>` từ trưởng nhóm để `ssh <SSH_USER>@172.16.3.8`. Nếu thêm SSH public key cá nhân vào `~/.ssh/authorized_keys` trên server, **bắt buộc nối thêm bằng `>>`** (tuyệt đối không dùng `>` ghi đè mất key của đồng nghiệp). Khi chạy `deploy_optA_to_a100.py`, truyền qua biến môi trường phiên terminal (`DGX_SSH_PASSWORD` hoặc `DGX_SSH_KEY`). **Cấm tuyệt đối** ghi key Tailscale, user/pass hay private key vào bất kỳ file nào trong Git.
  3. **Môi trường SLURM & Conda trên Headnode (`bcm-headnode02`):** Luôn nạp `export PATH="/cm/shared/apps/slurm/21.08.8/bin:$PATH"`, `export SLURM_CONF=/cm/shared/apps/slurm/var/etc/slurm-hust/slurm.conf`, và `source /home/user05/miniconda3/etc/profile.d/conda.sh && conda activate spmamba`. Mọi script `.slurm`/`.sh` gửi lên Linux phải dùng ký tự xuống dòng `LF` (`\n`).
  4. **Đường dẫn chuẩn trên A100:** dữ liệu `/home/user05/my_project/data/data_30h.h5` (stage NVMe `/tmp/user05_data_30h.h5`), teacher `/home/user05/my_project/output/epoch=91-best.ckpt`, thư mục chạy `/home/user05/my_project/runs/<ten_dot_chay>/`. Kiểm tra nhanh từ local bằng `python deploy_optA_to_a100.py --check_only`.
  5. **Cách dùng Script chính & 6 Luật Cụm A100 (bắt buộc tuân thủ, chi tiết tại Bước 5–6 mục III.3 trong `k210_distill/HANDOFF_2026_12_07.md`):**
     - **Cấm chạy Python/PyTorch nặng trên headnode `bcm-headnode02`** (không có GPU, dùng chung toàn trường; mọi train/eval phải qua `sbatch` hoặc `srun`).
     - **Quota `partition=defq`**: tài khoản dùng chung chạy tối đa ~2 GPU job đồng thời; luôn kiểm tra `squeue -u <SSH_USER>` và `scontrol show node dgx01 dgx02` trước, mỗi job K210 chỉ xin `--gres=gpu:1` (eval xin `8 CPU / 32G / 01:30:00`, train xin `12–16 CPU / 64–128G`).
     - **Cô lập thư mục chạy**: mỗi thí nghiệm giải nén vào thư mục mới `/home/user05/my_project/runs/<ten_nhanh>-<YYYYMMDD>-<ten_ban>/` (ví dụ qua `python deploy_optA_to_a100.py --stage_only --target {a1_v2,a2_ft12s,all3} --tag ...`). **Cấm sửa code trong thư mục của job đang `RUNNING`/`PENDING`**.
     - **Bảo vệ cache NVMe**: cấm xóa hoặc `cp` tay đè lên `/tmp/user05_data_30h.h5` (các script `.slurm` đã đồng bộ tự động bằng `flock` trên `/tmp/user05_data_30h.lock`).
     - **Scripts chuẩn**: train bằng `train_optA1_rsan_v2_a100.slurm` / `train_optA2_conv12s_ft_a100.slurm` (`distill_train.py` có `--resume`, `--init_ckpt`, `--fast_dev_run`); chấm 1.350 mẫu test bằng `sbatch --export=ALL,CKPT=checkpoints/epoch=XX-best.ckpt eval_optA_test.slurm`; xuất ONNX + hiệu chuẩn INT8 cho `ncc` bằng `export_k210.py`.
     - **Khai báo chủ sở hữu Job**: khi được duyệt nộp job mới lên A100, phải ghi ngay `JobID` + thư mục `runs/...` + tên người chạy vào đầu `k210_distill/WORKLOG.md` và push GitHub.

---

## 4. Thứ tự đọc tài liệu khi bắt đầu phiên làm việc

Trước khi kết luận về hiện trạng hoặc viết code mới, mọi agent phải đọc theo thứ tự sau:

1. **`k210_distill/WORKLOG.md`** (đọc mục mới nhất ở đầu file để biết đồng nghiệp vừa cập nhật gì và job nào đang chạy).
2. **Handoff mới nhất**: `k210_distill/HANDOFF_2026_12_07.md` (hoặc file `k210_distill/HANDOFF_YYYY_MM_DD.md` có ngày mới hơn nếu có).
3. **Báo cáo số liệu đã kiểm chứng lưu trong Git**: `k210_distill/reports/kul_aad_3tier_s1_s16/REPORT_3TIER_S1_S16.md`, `per_subject_metrics.csv`, `board_reports/*.json`, `k210_distill/reports/optA2_conv12s_ft_eval/`, `k210_distill/reports/optA2_probe/`.
4. **Code chính**:
   - Mô hình & huấn luyện: `k210_distill/look2hear/models/k210_option_a.py`, `k210_u2net_stream.py`, `k210_distill/look2hear/datas/h5_datamodule.py`, `k210_distill/look2hear/system/distill_litmodule.py`, `k210_distill/k210_streaming/`.
   - Firmware C99 K210: `k210_distill/k210_firmware/c/{sep_core.h,sep_core.c,main.c,build_firmware.py}`.
   - Benchmark 3 tầng KUL Ear-EEG: `k210_distill/kul_aad_benchmark/` và `k210_distill/tests/`.

**Cảnh báo tài liệu cũ lỗi thời (không lấy số liệu từ đây)**: `HANDOFF.md` bản 29/10 và `Survey_Report_SPMamba_EarEEG.md` mô tả kiến trúc cũ (`K210SepUNet` có BiGRU trên RISC-V / Whisper trên PC với các số `+8,34 dB`, trễ `26 ms`, `RTF 0,65`) không khớp đo đạc thực tế.

---

## 5. Hiện trạng kỹ thuật & Các nhánh đã kiểm chứng (mốc 07/12/2026)

Chi tiết đầy đủ xem tại `k210_distill/HANDOFF_2026_12_07.md` và `k210_distill/reports/kul_aad_3tier_s1_s16/REPORT_3TIER_S1_S16.md`:

1. **Đã chứng minh thống kê lõi C99 Ear-EEG AAD (`sep_aad_step`, 8 kênh quanh tai, LOTO trên `S1..S16`, `N = 16`, `320` trial):**
   - **Tầng 1 (Đường bao sạch, `[C99 sep_core]`)**: 2-spk@30s đạt **`60,7 ± 6,4%`** (ngẫu nhiên `50,0%`, `ttest p_holm = 1,01e-05`, `d = 1,68`); 3-spk@30s đạt **`47,8 ± 6,5%`** (ngẫu nhiên `33,3%`, `p_holm = 3,98e-07`).
   - **Tầng 2a (`Teacher SPMamba` `6,05M`, `SI-SNRi = +4,53 dB` `[A100 CUDA + C99 sep_core]`)**: 2-spk@30s **`55,6 ± 4,7%`** (`p_holm = 0,0006`); 3-spk@30s **`41,2 ± 4,6%`**.
   - **Tầng 2b (K210 khóa kênh `Oracle-256ms`, `[PyTorch + C99 sep_core]`)**: `AR-RGB ep41` (`+4,08 dB`) đạt **`55,6 ± 5,1%`**; `A2-FT12s ep59` (`+3,64 dB` FP32 / `+3,61 dB` QAT) đạt **`56,7% – 57,0%`** (`p_holm <= 5,60e-05`). Tách cục bộ `256 ms` của K210 đã đủ sạch cho AAD.
   - **Tầng 3 (Tách mù K210 `global_perm`)**: tỷ lệ tráo kênh giữa các khối `256 ms` còn `~70,6–71,0%`, kéo `SI-SNRi` toàn bài về `-0,44 .. +0,08 dB` và AAD 2-spk@30s về `52,1–53,1%`.
2. **Đo phần cứng thực tế Board K210 (`COM4`, `[Board K210]`):**
   - `AR-RGB ep41` (`ELF 1,3833 MiB`): `kpu_ms = 338,5 ms`, `chip_ms = 354,3 ms` mỗi khối `256 ms` (`RTF = 1,38`), `cos_vs_pt = 0,9965`, parity AAD `cos_prob = 1,000000`.
   - `A2-FT12s ep59` (`ELF 2,7334 MiB`, `QuantizedConv2D = 0`): `kpu_ms = 456,1 ms`, `chip_ms = 544,1 ms` (`RTF = 2,13`), parity AAD sau warm-up `cos_prob = 0,999619`.
3. **Các hướng đã xác nhận giới hạn trên K210 (đừng lặp lại vô ích):**
   - **Nén cổ chai `16 × 4` cho Attention/GRU (`Option A2`)**: mỗi ô ở `16 × 4` rộng `250 Hz × 128 ms` làm nhòe họa âm $F_0$ (`100–250 Hz`); phép thử tráo `Guide_0 ↔ Guide_2` chỉ làm đổi đầu ra Decoder `MAE = 0,0013`.
   - **Gắn hậu xử lý `VAD-Lock` / `Viterbi-Lock` lên đầu ra cửa sổ không giám sát phần đầu `[:16]` của `A2`**: làm sụt `SI-SNRi` trên KUL xuống `-0,19 .. -0,56 dB`.
   - **Ép 1 mạng `out_channels = 1` chạy 3 lượt tuần tự trừ phần dư (`Option A1 v2` — `K210RSANStreamNet`, Job `18131`)**: xung đột thống kê `BatchNorm2d` giữa 3 lượt có phân bố `Residual_Mask` khác nhau và không phá được đối xứng 3 người nói ở khối đầu khiến `val_raw_sisnri_db` kẹt ở `-5,24 dB` sau 6 epoch (`16h28p`), trần `Oracle-256ms` trên KUL âm `-3,74 dB` (`reports/optA1_v2_probe/optA1_v2_ep5_kul_probe.json`), đồng thời tốn `3×` thời gian KPU (`RTF ≈ 4,0` `[Ước lượng]`).

---

## 6. Quy tắc cộng tác nhóm & Cập nhật tiến độ lên GitHub (Bắt buộc)

Để mọi thành viên và AI agent của từng người luôn nắm được việc người khác đã làm mà không dẫm chân nhau, **mỗi lần làm việc trên repo phải thực hiện đúng quy trình 3 bước sau**:

### Bước 1 — Trước khi làm (`Pull & Đọc trạng thái mới nhất`)

1. Chạy `git pull --rebase` để lấy code và nhật ký mới nhất từ GitHub.
2. Đọc mục trên cùng của `k210_distill/WORKLOG.md` và file `HANDOFF_YYYY_MM_DD.md` mới nhất để biết:
   - Ai vừa sửa module nào, kết quả đo gần nhất là bao nhiêu.
   - Job SLURM nào đang chạy trên `172.16.3.8` để tuyệt đối không hủy/ghi đè.

### Bước 2 — Sau khi hoàn thành công việc (`Cập nhật nhật ký & Báo cáo nhẹ vào Repo`)

Mỗi khi hoàn thành một thay đổi code, sửa lỗi, huấn luyện, hoặc chạy đo kiểm chứng xong, **trước khi kết thúc phiên làm việc, agent bắt buộc phải ghi lại những gì đã làm vào repo**:

1. **Ghi thêm một mục mới lên ĐẦU file `k210_distill/WORKLOG.md`** (ngay dưới phần hướng dẫn mẫu, **không xóa lịch sử cũ**) gồm đủ 5 ý ngắn gọn:
   - **Thời gian & Người làm / Nhánh Git**: `YYYY-MM-DD HH:MM — <Tên thành viên> (<branch>)`.
   - **Mục tiêu & Thay đổi chính**: đã sửa/thêm gì (nhắc lại quy tắc: mỗi thí nghiệm chỉ đổi 1 thứ).
   - **File mã nguồn / cấu hình tác động**: liệt kê đường dẫn tương đối trong repo.
   - **Lệnh kiểm chứng & Số đo thực tế**: ghi rõ lệnh test đã chạy (`PASS`/`FAIL`) và các con số đo được kèm thẻ nguồn (`[PyTorch FP32]`, `[Board K210]`, `[C99 sep_core]`, trần `Oracle-256ms`, hoặc ghi rõ *"Chưa kiểm chứng trên board / server"*).
   - **Trạng thái bàn giao tiếp theo**: Job ID đang chạy (nếu có), vấn đề tồn đọng, gợi ý bước kế tiếp.
2. **Sao lưu file kết quả dạng chữ vào `k210_distill/reports/<ten_hang_muc>/`**:
   - Thư mục `output_k210/` bị chặn trong `.gitignore` vì chứa dữ liệu nặng. Nếu có bảng kết quả mới (`.md`, `.csv`, `.json` tổng hợp dung lượng nhỏ `< 500 KB`), hãy chép bản sao vào `k210_distill/reports/<ten_hang_muc>/` để đồng nghiệp pull về có số liệu gốc kiểm tra được ngay.
   - Nếu chốt một cột mốc lớn chuyển giao giai đoạn, tạo thêm `k210_distill/HANDOFF_YYYY_MM_DD.md` (phần giải thích dễ hiểu ở trên, bảng chi tiết ở dưới).
3. **Đồng bộ file quy tắc**: Nếu có cập nhật `AGENTS.md`, bắt buộc chép y nguyên sang `k210_distill/AGENTS.md`.

### Bước 3 — Kiểm tra an toàn & Push lên GitHub

1. **Chạy kiểm thử** liên quan (ví dụ từ `k210_distill/`: `python tests/test_sep_core.py`, `unittest` / `pytest`) và xác nhận `PASS`.
2. **Soát file trước khi commit (`git status` & `git diff --cached --stat`)**:
   - **CẤM ĐẨY LÊN GIT**: trọng số/mô hình nhị phân (`*.ckpt`, `*.pth`, `*.onnx`, `*.kmodel`, `*.bin`, `*.elf`), dữ liệu âm thanh/EEG (`*.h5`, `*.mat`, `*.wav`, `*.zip`, `*.npy`), thư mục tạm (`output_k210/`, `node_modules/`, `.pytest_cache/`, `.codegraph/`), hoặc thông tin nhạy cảm (khóa SSH, mật khẩu, IP/token cá nhân).
3. **Commit rõ nghĩa & Push lên GitHub**:
   - Với thay đổi nhỏ / cập nhật kết quả / nhánh được phân công: `git pull --rebase` → `git commit -m "<loại>(<phạm_vi>): <mô tả ngắn>"` → `git push`.
   - Với thay đổi kiến trúc hoặc sửa file lõi đang có người khác cùng sửa: đẩy lên nhánh riêng `<ten>/<tinh-nang>` và tạo Pull Request kèm tóm tắt từ `WORKLOG.md`.
