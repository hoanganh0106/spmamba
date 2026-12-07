"""Hàm mục tiêu huấn luyện streaming tách 3 nguồn âm (kèm trích dẫn bài báo cho nâng cấp sau).

Tài liệu tham chiếu học thuật:
1. Utterance-level Permutation Invariant Training (uPIT):
   - Yu et al. (Interspeech 2016, arXiv:1607.00325v2) & Kolbaek et al. (IEEE/ACM TASLP 2017, arXiv:1703.06284v2).
   - Lưu ý quan trọng khi train lại kiến trúc mới (Huang et al. 2019, arXiv:1912.11613; Zhang et al. 2021,
     arXiv:2110.14142): uPIT trên CNN không trạng thái (stateless) dễ gây Mask Hedging; cần truyền
     trạng thái/mặt nạ lịch sử xuyên khối (Zhang et al., Interspeech 2021) hoặc phá vỡ đối xứng khối đầu.
2. Scale-Normalized Spectral Loss & Mixture Consistency (nâng cấp thay spectral_l1 ở thế hệ tiếp theo):
   - Le Roux et al. (MERL, ICASSP 2019, arXiv:1811.02508) & Wisdom et al. (Google Research, ICASSP 2019):
     Chiếu chuẩn hóa biên độ từng nguồn trước khi tính L1 phổ để tránh lớp Sigmoid co dải động về
     [0.000, 0.086] làm mất độ phân giải 8-bit `uint8` trên NPU/KPU.
"""
from itertools import permutations

import torch
import torch.nn.functional as F


def pairwise_cost(estimate, target, silence_rms=1e-4):
    if estimate.shape != target.shape or target.ndim != 3 or target.shape[1] != 3:
        raise ValueError('Expected equal [batch, 3, samples] tensors')
    if target.shape[-1] < 2:
        raise ValueError('Sequence loss needs at least two samples')
    est, ref = estimate.float(), target.float()
    e = (est - est.mean(-1, keepdim=True)).unsqueeze(2)
    r = (ref - ref.mean(-1, keepdim=True)).unsqueeze(1)
    projection = (e * r).sum(-1, keepdim=True) * r / r.square().sum(-1, keepdim=True).clamp_min(1e-8)
    ratio = projection.square().sum(-1) / (e - projection).square().sum(-1).clamp_min(1e-8)
    active_cost = -10 * torch.log10(ratio.clamp_min(1e-8))
    silent_cost = 10 * torch.log10(1 + est.square().mean(-1).unsqueeze(2) / silence_rms ** 2)
    active = ref.square().mean(-1).unsqueeze(1) >= silence_rms ** 2
    return torch.where(active, active_cost, silent_cost)


def sequence_pit(estimate, target, block_samples=2048):
    """Utterance-level PIT (Kolbaek et al., TASLP 2017) kết hợp phạt local 256ms.

    CẢNH BÁO KIẾN TRÚC (Huang et al., 2019; Zhang et al., 2021): Nếu mạng CNN hoàn toàn
    stateless (không truyền Prev_Mask qua 3 kênh RGB hoặc hidden state xuyên khối), uPIT ép
    mặt nạ trung bình mờ (Mask Hedging). Khi nâng cấp kiến trúc/train lại trên A100, hãy bật
    Autoregressive Mask Conditioning (`Zhang et al., Interspeech 2021`) cùng hàm loss này.
    """
    cost = pairwise_cost(estimate, target)
    local_cost = torch.zeros_like(cost)
    valid_samples = 0
    total_len = target.shape[-1]
    n_full = total_len // block_samples if block_samples >= 2 else 0
    if n_full > 0:
        bsz = estimate.shape[0]
        head_len = n_full * block_samples
        est_blk = (
            estimate[..., :head_len]
            .reshape(bsz, 3, n_full, block_samples)
            .permute(0, 2, 1, 3)
            .reshape(bsz * n_full, 3, block_samples)
        )
        tgt_blk = (
            target[..., :head_len]
            .reshape(bsz, 3, n_full, block_samples)
            .permute(0, 2, 1, 3)
            .reshape(bsz * n_full, 3, block_samples)
        )
        blk_cost = pairwise_cost(est_blk, tgt_blk).view(bsz, n_full, 3, 3).sum(dim=1)
        local_cost = local_cost + block_samples * blk_cost
        valid_samples += head_len
    rem_start = n_full * block_samples if block_samples >= 2 else 0
    rem = total_len - rem_start
    if rem >= 2:
        local_cost = local_cost + rem * pairwise_cost(
            estimate[..., rem_start:], target[..., rem_start:]
        )
        valid_samples += rem
    if valid_samples:
        cost = 0.5 * (cost + local_cost / valid_samples)
    perms = torch.tensor(list(permutations(range(3))), device=estimate.device)
    ref_indices = torch.arange(3, device=estimate.device)
    scores = torch.stack([cost[:, p, ref_indices].mean(-1) for p in perms], dim=-1)
    best, indices = scores.min(-1)
    chosen = perms[indices]  # reference slot -> raw output slot, fixed for whole sequence
    aligned = estimate.gather(1, chosen.unsqueeze(-1).expand_as(estimate))
    return best.mean(), aligned, chosen


def fixed_order_sequence_loss(estimate, target, block_samples=2048):
    """Mất mát chuỗi theo thứ tự kênh cố định (không PIT), giữ cùng cấu trúc global + local 256 ms như `sequence_pit`."""
    cost = pairwise_cost(estimate, target)
    local_cost = torch.zeros_like(cost)
    valid_samples = 0
    total_len = target.shape[-1]
    n_full = total_len // block_samples if block_samples >= 2 else 0
    if n_full > 0:
        bsz = estimate.shape[0]
        head_len = n_full * block_samples
        est_blk = (
            estimate[..., :head_len]
            .reshape(bsz, 3, n_full, block_samples)
            .permute(0, 2, 1, 3)
            .reshape(bsz * n_full, 3, block_samples)
        )
        tgt_blk = (
            target[..., :head_len]
            .reshape(bsz, 3, n_full, block_samples)
            .permute(0, 2, 1, 3)
            .reshape(bsz * n_full, 3, block_samples)
        )
        blk_cost = pairwise_cost(est_blk, tgt_blk).view(bsz, n_full, 3, 3).sum(dim=1)
        local_cost = local_cost + block_samples * blk_cost
        valid_samples += head_len
    rem_start = n_full * block_samples if block_samples >= 2 else 0
    rem = total_len - rem_start
    if rem >= 2:
        local_cost = local_cost + rem * pairwise_cost(
            estimate[..., rem_start:], target[..., rem_start:]
        )
        valid_samples += rem
    if valid_samples:
        cost = 0.5 * (cost + local_cost / valid_samples)
    return torch.diagonal(cost, dim1=1, dim2=2).mean()


def window32_css_loss(
    windows: torch.Tensor,
    mixture: torch.Tensor,
    target: torch.Tensor,
    config,
    gamma_mag: float = 0.2,
    overlap_cons_weight: float = 0.5,
    worst_half_weight: float = 0.5,
) -> torch.Tensor:
    """Giám sát đầy đủ cửa sổ 32 khung [0:32] cho Continuous Speech Separation (Yoshioka et al., ICASSP 2019).

    - Ép cả 16 khung lịch sử [0:16] và 16 khung mới [16:32] trong mỗi cửa sổ `windows` [B, K, 3, 128, 32]
      tách sạch 3 người nói dưới CÙNG MỘT hoán vị nội bộ p_k*.
    - `worst_half_weight > 0` cộng thêm `max(cost_head, cost_tail)` để chặn tình trạng hai nửa
      [0:16] và [16:32] tách sạch dưới hai hoán vị khác nhau.
    """
    from .frontend import analyze, synthesize

    bsz, n_win, n_src, _, _ = windows.shape
    hist = config.history_frames
    step = config.new_frames

    spec_mix = analyze(mixture.float(), config)  # [B, 129, T]
    count = spec_mix.shape[-1]
    spec_tgt = analyze(target.float().reshape(bsz * n_src, -1), config).view(bsz, n_src, -1, count)

    pad_tail = (-count) % step
    spec_mix_pad = F.pad(spec_mix, (hist, pad_tail), value=0.0)
    spec_tgt_pad = F.pad(spec_tgt, (hist, pad_tail), value=0.0)

    # Cắt K cửa sổ 32 khung: [B, K, 129, 32] và [B, K, 3, 129, 32]
    mix_win = spec_mix_pad.unfold(-1, 32, step).permute(0, 2, 1, 3)
    tgt_win = spec_tgt_pad.unfold(-1, 32, step).permute(0, 3, 1, 2, 4)

    full_masks = F.pad(windows.float(), (0, 0, 0, 1))
    est_win = mix_win.unsqueeze(2) * full_masks

    win_samples = 31 * config.hop  # 3968 mẫu cho 32 khung STFT
    mid = win_samples // 2         # 1984 mẫu: ranh giới [0:16] và [16:32]

    wav_est = synthesize(
        est_win.reshape(bsz * n_win * n_src, -1, 32), win_samples, config
    ).view(bsz, n_win, n_src, win_samples)
    wav_tgt = synthesize(
        tgt_win.reshape(bsz * n_win * n_src, -1, 32), win_samples, config
    ).view(bsz, n_win, n_src, win_samples)

    flat_n = bsz * n_win
    cost_tail = pairwise_cost(
        wav_est[..., mid:].reshape(flat_n, n_src, -1),
        wav_tgt[..., mid:].reshape(flat_n, n_src, -1),
    ).view(bsz, n_win, n_src, n_src)
    cost_head = pairwise_cost(
        wav_est[..., :mid].reshape(flat_n, n_src, -1),
        wav_tgt[..., :mid].reshape(flat_n, n_src, -1),
    ).view(bsz, n_win, n_src, n_src)

    # Khối k=0 có nửa trái [0:16] là khoảng đệm 0 đầu câu, chỉ chấm nửa phải [16:32];
    # Từ khối k>=1 kết hợp trung bình hai nửa + phạt nửa tệ hơn để ép chung một hoán vị.
    if n_win > 1:
        mean_half = 0.5 * (cost_head[:, 1:] + cost_tail[:, 1:])
        if worst_half_weight > 0.0:
            worst_half = torch.maximum(cost_head[:, 1:], cost_tail[:, 1:])
            tail_plus_head = (1.0 - worst_half_weight) * mean_half + worst_half_weight * worst_half
        else:
            tail_plus_head = mean_half
        cost_all = torch.cat([cost_tail[:, :1], tail_plus_head], dim=1)
    else:
        cost_all = cost_tail

    perms = torch.tensor(list(permutations(range(n_src))), device=windows.device)
    ref_idx = torch.arange(n_src, device=windows.device)
    scores = torch.stack([cost_all[:, :, p, ref_idx].mean(dim=-1) for p in perms], dim=-1)  # [B, K, 6]
    best_win_cost, best_idx = scores.min(dim=-1)
    chosen = perms[best_idx]  # [B, K, 3]: ref slot -> raw output channel

    wav_est_al = wav_est.gather(2, chosen.unsqueeze(-1).expand_as(wav_est))
    loss = best_win_cost.mean()

    if gamma_mag > 0.0:
        spec_l1_val = scale_normalized_spectral_l1(
            wav_est_al.reshape(flat_n, n_src, win_samples),
            wav_tgt.reshape(flat_n, n_src, win_samples),
        )
        loss = loss + gamma_mag * spec_l1_val

    if overlap_cons_weight > 0.0 and n_win > 1:
        win_al = windows.float().gather(
            2, chosen[:, :, :, None, None].expand_as(windows)
        )  # [B, K, 3, 128, 32]
        mag_ov = mix_win[:, 1:, None, :128, :16].abs()  # [B, K-1, 1, 128, 16]
        prev_tail_tf = win_al[:, :-1, :, :, 16:32] * mag_ov
        curr_head_tf = win_al[:, 1:, :, :, :16] * mag_ov
        ov_loss = (prev_tail_tf - curr_head_tf).abs().mean() / mag_ov.mean().clamp_min(1e-4)
        loss = loss + overlap_cons_weight * ov_loss

    return loss


def multi_subblock_css_loss(
    windows: torch.Tensor,
    mixture: torch.Tensor,
    target: torch.Tensor,
    config,
    gamma_mag: float = 0.2,
    overlap_cons_weight: float = 0.5,
    worst_half_weight: float = 0.5,
) -> torch.Tensor:
    """Hàm mục tiêu CSS tổng quát cho cửa sổ mở rộng `T_W in {32, 64, 96}` (Phương án A3).

    - Chia mỗi cửa sổ `T_W` khung thành `Q = T_W // 16` phân đoạn con (~256 ms/phân đoạn).
    - Loại bỏ các phân đoạn đệm 0 đầu câu, ép TẤT CẢ các phân đoạn hợp lệ trong cùng cửa sổ
      tách sạch 3 người nói dưới DUY NHẤT một hoán vị `p_k*` thông qua tổ hợp
      `(1 - worst_half_weight) * mean_q + worst_half_weight * max_q`.
    - Phạt sai khác biên độ vùng chồng lấp dài `hist = T_W - step` khung giữa cửa sổ `k-1` và `k`.
    """
    from .frontend import analyze, synthesize

    bsz, n_win, n_src, _, win_t = windows.shape
    hist = int(config.history_frames)
    step = int(config.new_frames)
    if win_t % 16 != 0 or hist + step != win_t:
        raise ValueError(f"Expected T_W multiple of 16 and hist+step==T_W, got T_W={win_t}, hist={hist}, step={step}")

    spec_mix = analyze(mixture.float(), config)
    count = spec_mix.shape[-1]
    spec_tgt = analyze(target.float().reshape(bsz * n_src, -1), config).view(bsz, n_src, -1, count)

    pad_tail = (-count) % step
    spec_mix_pad = F.pad(spec_mix, (hist, pad_tail), value=0.0)
    spec_tgt_pad = F.pad(spec_tgt, (hist, pad_tail), value=0.0)

    mix_win = spec_mix_pad.unfold(-1, win_t, step).permute(0, 2, 1, 3)  # [B, K, 129, T_W]
    tgt_win = spec_tgt_pad.unfold(-1, win_t, step).permute(0, 3, 1, 2, 4)  # [B, K, 3, 129, T_W]

    full_masks = F.pad(windows.float(), (0, 0, 0, 1))
    est_win = mix_win.unsqueeze(2) * full_masks

    win_samples = (win_t - 1) * config.hop
    wav_est = synthesize(
        est_win.reshape(bsz * n_win * n_src, -1, win_t), win_samples, config
    ).view(bsz, n_win, n_src, win_samples)
    wav_tgt = synthesize(
        tgt_win.reshape(bsz * n_win * n_src, -1, win_t), win_samples, config
    ).view(bsz, n_win, n_src, win_samples)

    n_sub = win_t // 16
    bounds = [int(round(q * win_samples / n_sub)) for q in range(n_sub + 1)]
    flat_n = bsz * n_win
    sub_costs = []
    for q in range(n_sub):
        s0, s1 = bounds[q], bounds[q + 1]
        c_q = pairwise_cost(
            wav_est[..., s0:s1].reshape(flat_n, n_src, -1),
            wav_tgt[..., s0:s1].reshape(flat_n, n_src, -1),
        ).view(bsz, n_win, n_src, n_src)
        sub_costs.append(c_q)
    sub_stack = torch.stack(sub_costs, dim=2)  # [B, K, Q, 3, 3]

    # Xác định các phân đoạn con chứa âm thanh thật (không nằm trọn trong vùng đệm 0 `0..hist`)
    k_idx = torch.arange(n_win, device=windows.device).unsqueeze(1)  # [K, 1]
    q_idx = torch.arange(n_sub, device=windows.device).unsqueeze(0)  # [1, Q]
    valid_q = ((k_idx * step + (q_idx + 1) * 16) > hist) & ((k_idx * step + q_idx * 16) < (hist + count))
    # Luôn giữ phân đoạn cuối cùng làm dự phòng nếu mẫu cực ngắn
    fallback_q = torch.zeros_like(valid_q)
    fallback_q[:, -1] = True
    valid_q = torch.where(valid_q.any(dim=-1, keepdim=True), valid_q, fallback_q)  # [K, Q]

    valid_f = valid_q.to(sub_stack.dtype)[None, :, :, None, None]  # [1, K, Q, 1, 1]
    mean_sub = (sub_stack * valid_f).sum(dim=2) / valid_f.sum(dim=2).clamp_min(1.0)
    if worst_half_weight > 0.0:
        masked_for_max = torch.where(valid_q[None, :, :, None, None], sub_stack, torch.full_like(sub_stack, -1e9))
        worst_sub = masked_for_max.max(dim=2).values
        cost_all = (1.0 - worst_half_weight) * mean_sub + worst_half_weight * worst_sub
    else:
        cost_all = mean_sub

    perms = torch.tensor(list(permutations(range(n_src))), device=windows.device)
    ref_idx = torch.arange(n_src, device=windows.device)
    scores = torch.stack([cost_all[:, :, p, ref_idx].mean(dim=-1) for p in perms], dim=-1)  # [B, K, 6]
    best_win_cost, best_idx = scores.min(dim=-1)
    chosen = perms[best_idx]  # [B, K, 3]

    wav_est_al = wav_est.gather(2, chosen.unsqueeze(-1).expand_as(wav_est))
    loss = best_win_cost.mean()

    if gamma_mag > 0.0:
        spec_l1_val = scale_normalized_spectral_l1(
            wav_est_al.reshape(flat_n, n_src, win_samples),
            wav_tgt.reshape(flat_n, n_src, win_samples),
        )
        loss = loss + gamma_mag * spec_l1_val

    if overlap_cons_weight > 0.0 and n_win > 1:
        win_al = windows.float().gather(2, chosen[:, :, :, None, None].expand_as(windows))
        mag_ov = mix_win[:, 1:, None, :128, :hist].abs()  # [B, K-1, 1, 128, hist]
        prev_ov_tf = win_al[:, :-1, :, :, step:win_t] * mag_ov
        curr_ov_tf = win_al[:, 1:, :, :, :hist] * mag_ov
        ov_loss = (prev_ov_tf - curr_ov_tf).abs().mean() / mag_ov.mean().clamp_min(1e-4)
        loss = loss + overlap_cons_weight * ov_loss

    return loss


def _safe_complex_abs(spec: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Biên độ phức khả vi an toàn tại 0 + 0j (tránh đạo hàm 0/0 = NaN của `complex.abs()`)."""
    return (spec.real.square() + spec.imag.square() + eps).sqrt()


def spectral_l1(estimate, target):
    """Scale-sensitive clean-reference supervision (giữ tương thích checkpoint K210U2StreamNet cũ).

    Lưu ý: Vì không chuẩn hóa tỉ lệ giữa estimate và target, kết hợp với SI-SDR bất biến tỉ lệ
    có thể làm Sigmoid co về [0.00, 0.086]. Thế hệ train tiếp theo nên thay bằng
    `scale_normalized_spectral_l1(...)` bên dưới.
    """
    from .frontend import FrontendConfig, analyze
    a = analyze(estimate.float(), FrontendConfig())
    b = analyze(target.float(), FrontendConfig())
    return (torch.log1p(_safe_complex_abs(a)) - torch.log1p(_safe_complex_abs(b))).abs().mean()


def scale_normalized_spectral_l1(estimate: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Scale-Normalized Spectral L1 Loss (Le Roux et al., ICASSP 2019; Wisdom et al., ICASSP 2019).

    Trước khi tính sai số phổ `log1p`, chiếu tối ưu biên độ ước lượng `est` lên nguồn sạch `target`
    theo hệ số `alpha = <est, target> / (||est||^2 + eps)` (chặn dương). Nhờ đó loss tách biệt hoàn
    toàn với sai số hệ số khuếch đại toàn cục, giúp mặt nạ Sigmoid bung trọn vẹn dải `[0.0, 1.0]`
    và khai thác đủ 256 mức `uint8` trên NPU/KPU khi lượng tử hóa 8-bit.
    """
    from .frontend import FrontendConfig, analyze

    est = estimate.float()
    ref = target.float()
    dot = torch.sum(est * ref, dim=-1, keepdim=True)
    energy = torch.sum(est.square(), dim=-1, keepdim=True).clamp_min(eps)
    alpha = (dot / energy).clamp(min=0.0, max=20.0).detach()
    est_scaled = est * alpha

    cfg = FrontendConfig()
    a = analyze(est_scaled, cfg)
    b = analyze(ref, cfg)
    return (torch.log1p(_safe_complex_abs(a)) - torch.log1p(_safe_complex_abs(b))).abs().mean()


def spectral_centroid_tiebreak_loss(
    estimate: torch.Tensor,
    sample_rate: int = 8000,
    margin_hz: float = 120.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Phá vỡ đối xứng tất định theo Trọng tâm Phổ ở khối đầu (Hershey et al., ICASSP 2016; Kolbaek et al., 2017).

    Khuyến khích 3 kênh tách giữ thứ tự tự nhiên từ trầm đến cao (`centroid_0 <= centroid_1 <= centroid_2`)
    hoặc làm thành phần điều chuẩn phụ trợ tại khối khởi đầu k=0 trước khi kích hoạt bộ nhớ tự hồi quy,
    giảm phương sai gradient của hoán vị 3! = 6 mà không cần Speaker Enrollment đầu vào.
    """
    centroid = spectral_centroids(estimate, sample_rate=sample_rate, eps=eps)
    if centroid.shape[1] < 2:
        return centroid.new_zeros(())
    diffs = centroid[:, :-1] - centroid[:, 1:] + margin_hz
    return F.relu(diffs).mean()


def spectral_centroids(estimate: torch.Tensor, sample_rate: int = 8000, eps: float = 1e-8) -> torch.Tensor:
    """Trọng tâm phổ (Hz) của từng kênh: `[B, C, samples]` -> `[B, C]`."""
    from .frontend import FrontendConfig, analyze

    cfg = FrontendConfig(sample_rate=sample_rate)
    mag = _safe_complex_abs(analyze(estimate.float(), cfg))  # [B, C, F, T]
    n_freqs = mag.shape[-2]
    freqs_hz = torch.linspace(0.0, sample_rate / 2.0, steps=n_freqs, device=mag.device, dtype=mag.dtype)
    power = mag[:, :, 2:, :].sum(dim=-1)  # bỏ DC/sub-bass (< 62.5 Hz), shape [B, C, F-2]
    freqs_sub = freqs_hz[2:].view(1, 1, -1)
    return (power * freqs_sub).sum(dim=-1) / power.sum(dim=-1).clamp_min(eps)


def centroid_order_rate(estimate: torch.Tensor, sample_rate: int = 8000) -> torch.Tensor:
    """Tỉ lệ mẫu có trọng tâm phổ tăng dần theo kênh (0 <= 1 <= 2). Xếp ngẫu nhiên cho 1/6."""
    centroid = spectral_centroids(estimate, sample_rate=sample_rate)
    return (centroid[:, :-1] <= centroid[:, 1:]).all(dim=1).float().mean()


def teacher_distillation(estimate, teacher, target, block_samples=2048, min_sisdr_db=0.0):
    """Teacher mapping is fixed globally; unreliable local source targets contribute zero.

    The reliability threshold is a research control, not a speaker-ID confidence.
    Teacher/target silence is excluded from KD; hard supervision remains active.
    """
    if estimate.shape != teacher.shape or estimate.shape != target.shape:
        raise ValueError('Student, teacher and clean targets must share sample timeline')
    pad = (-target.shape[-1]) % block_samples
    length = target.shape[-1]
    def blocks(x):
        return F.pad(x.float(), (0, pad)).reshape(*x.shape[:2], -1, block_samples)
    est, tea, ref = blocks(estimate), blocks(teacher.detach()), blocks(target)
    valid = (torch.arange(est.shape[-2] * block_samples, device=est.device) < length).reshape(-1, block_samples)
    weights = valid.to(est.dtype)
    count = weights.sum(-1).clamp_min(1)
    def centered(x):
        return (x - (x * weights).sum(-1, keepdim=True) / count[..., None]) * weights
    tea_z, ref_z = centered(tea), centered(ref)
    projection = (tea_z * ref_z).sum(-1, keepdim=True) * ref_z / ref_z.square().sum(-1, keepdim=True).clamp_min(1e-8)
    quality = 10 * torch.log10((projection.square().sum(-1) /
                               (tea_z - projection).square().sum(-1).clamp_min(1e-8)).clamp_min(1e-8))
    trusted = ((ref.square() * weights).sum(-1) / count > 1e-8) & (quality >= min_sisdr_db)
    # Per-source RMS normalization comes only from clean reference, with a floor.
    scale = ((ref.square() * weights).sum(-1) / count).sqrt().clamp_min(1e-3)
    error = ((est - tea).abs() * weights).sum(-1) / count / scale
    return (error * trusted).sum() / trusted.sum().clamp_min(1)
