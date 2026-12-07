"""Static F128/T32 core calls; only the last 16 masks belong to new frames.

Cơ sở khoa học & bài báo tham chiếu (lưu vết cho nâng cấp phần cứng & slide báo cáo):
- Continuous Speech Separation (CSS) 50% overlap & causal output slicing [16:32]:
  Yoshioka et al. (Microsoft Research, ICASSP 2019, arXiv:1904.06478) & Chen et al.
  (LibriCSS, ICASSP 2020, arXiv:2001.11482).
- Soft-Mask / Ideal Ratio Mask (IRM) linear WOLA synthesis (tránh cắt ngưỡng cứng WTA):
  Wang, Narayanan & Wang (IEEE/ACM TASLP 2014).
- 2-Stage Blind Permutation Tracking qua khoảng nghỉ (VAD-Gated Prototype Tracking):
  Kolbaek et al. (TASLP 2017, arXiv:1703.06284) & Boeddeker et al. (ICASSP 2019, GSS).
- Nâng cấp tương lai khi bỏ qua giới hạn stateless CNN (Autoregressive Mask RGB Input):
  Zhang et al. (Interspeech 2021, arXiv:2110.14838) — truyền [Mix, Prev_Mask1, Prev_Mask2].
"""
from itertools import permutations

import torch
import torch.nn.functional as F

from .frontend import analyze, features, synthesize, StreamingSTFT, StreamingISTFT


def mask_windows(spec, config):
    """Tạo cửa sổ trượt 32 khung (16 khung lịch sử + 16 khung mới) theo chuẩn CSS (Yoshioka et al., 2019)."""
    feat = features(spec, config)
    silence = -config.feature_mean / config.feature_std
    count = spec.shape[-1]
    padded = F.pad(feat, (config.history_frames, (-count) % config.new_frames), value=silence)
    for start in range(0, count, config.new_frames):
        yield padded[..., start:start + 32], min(config.new_frames, count - start)


# Hồ sơ giọng dài hạn của từng kênh (cùng quy tắc với anchor_spec trên firmware):
# trung bình trượt 7/8 cũ + 1/8 mới, chỉ cập nhật khi kênh đủ to so với kênh mạnh nhất.
PROFILE_EMA = 0.125
PROFILE_ENERGY_RATIO = 0.25
PROFILE_ENERGY_FLOOR = 0.002


class FeedbackState:
    """Trạng thái phản hồi giữa các khối cho kênh G/B của ảnh `[3, 128, 32]`.

    Đây là nơi duy nhất định nghĩa hợp đồng phản hồi; train, suy luận tham chiếu và
    calibration đều đi qua lớp này để không lệch nhau.

    - Nửa trái `[0:16]` của G/B: mặt nạ kênh 0 và kênh 1 của 16 khung trước.
    - Nửa phải `[16:32]` của G/B: bằng 0, hoặc (khi `profile_feedback=True`) hồ sơ giọng
      dài hạn của kênh đó, lặp lại theo trục thời gian. Hồ sơ lấy từ chính mặt nạ đã phản
      hồi nên không cần mẫu giọng đăng ký trước, và nó giữ nguyên khi kênh im lặng.
    """

    def __init__(self, bsz, config, like, profile_feedback: bool = False):
        self.hist = config.history_frames
        self.step = config.new_frames
        self.silence = -config.feature_mean / config.feature_std
        self.profile_feedback = bool(profile_feedback)
        self.masks = like.new_zeros(bsz, 3, config.freq_bins, self.hist)
        self.profile = like.new_zeros(bsz, 2, config.freq_bins)
        self.ready = torch.zeros(bsz, 2, dtype=torch.bool, device=like.device)

    def core_input(self, mix_win):
        """`mix_win` [B, 1, F, 32] -> ảnh `[B, 3, F, 32]` đưa vào lõi KPU."""
        left = self.masks[:, :2]
        if self.profile_feedback:
            right = self.profile.unsqueeze(-1).expand(-1, -1, -1, self.step)
        else:
            right = left.new_zeros(*left.shape[:-1], self.step)
        return torch.cat([mix_win, torch.cat([left, right], dim=-1)], dim=1)

    def update(self, mix_win, fed):
        """`fed` [B, 3, F, 16]: mặt nạ trong [0, 1] mà khối kế tiếp sẽ nhìn thấy."""
        self.masks = fed
        if not self.profile_feedback:
            return
        mix_pos = mix_win[..., self.hist:self.hist + self.step] - self.silence
        weighted = fed * mix_pos
        energy = weighted.mean(dim=(-1, -2))  # [B, 3]
        strongest = energy.max(dim=1, keepdim=True).values
        active = (energy[:, :2] >= PROFILE_ENERGY_RATIO * strongest) & (energy[:, :2] > PROFILE_ENERGY_FLOOR)
        current = weighted[:, :2].mean(dim=-1)  # [B, 2, F]
        blended = torch.where(self.ready.unsqueeze(-1),
                              (1.0 - PROFILE_EMA) * self.profile + PROFILE_EMA * current, current)
        self.profile = torch.where(active.unsqueeze(-1), blended, self.profile)
        self.ready = self.ready | active


def ideal_ratio_masks(mixture, sources, config):
    """Mặt nạ đúng `|S_c| / |Y|` kẹp [0, 1]: `[B, S]` và `[B, C, S]` -> `[B, C, 128, T]`."""
    mix_mag = analyze(mixture.float(), config).abs()[..., :config.freq_bins, :]
    src_mag = analyze(sources.float(), config).abs()[..., :config.freq_bins, :]
    return (src_mag / mix_mag.unsqueeze(1).clamp_min(1e-8)).clamp(0.0, 1.0)


def _match_self_mask_order(fed_raw, mix_mag_blk, tgt_mag_blk, slot_to_ref):
    """Căn lại mặt nạ tự dự đoán `fed_raw` [B, 3, F, step] sang đúng thứ tự người nói `slot_to_ref` [B, 3]."""
    perms = list(permutations(range(3)))
    est = fed_raw * mix_mag_blk
    errs = torch.stack(
        [(est[:, p] - tgt_mag_blk).abs().mean(dim=(1, 2, 3)) for p in perms], dim=-1
    )
    best_idx = errs.argmin(dim=-1)
    chosen = torch.tensor(perms, device=fed_raw.device)[best_idx]  # [B, 3]: ref -> raw_slot
    gather_idx = chosen.gather(1, slot_to_ref)  # [B, 3]: desired_slot -> raw_slot
    return fed_raw.gather(1, gather_idx[:, :, None, None].expand_as(fed_raw))


def predict_masks_autoregressive(core, spec, config, oracle_masks=None, oracle_prob: float = 0.0,
                                 profile_feedback: bool = False, oracle_first: bool = False,
                                 return_windows: bool = False,
                                 self_shuffle_src_mag=None, self_shuffle_order=None):
    """Tự hồi quy truyền mặt nạ qua 3 kênh RGB `[Mix, Prev_Mask1, Prev_Mask2]` (Zhang et al., Interspeech 2021).

    Hỗ trợ thêm `self_shuffle_src_mag` `[B, 3, 128, T]` + `self_shuffle_order` `[B, 3]`:
    thay vì đưa mặt nạ IRM sạch vào G/B (dễ tạo lối tắt 2 chế độ), lấy chính mặt nạ dự đoán
    `new_16.detach().clamp(0, 1)` của khối trước rồi hoán vị 3 kênh của nó sang thứ tự
    `self_shuffle_order` để khối kế tiếp học đọc chính mặt nạ thật của mạng.
    """
    feat = features(spec, config)  # [B, 1, F, T]
    bsz, _, _, count = feat.shape
    hist = config.history_frames
    step = config.new_frames
    silence = -config.feature_mean / config.feature_std
    padded = F.pad(feat, (hist, (-count) % step), value=silence)
    use_oracle = oracle_masks is not None and oracle_prob > 0.0
    if use_oracle:
        oracle_padded = F.pad(oracle_masks.detach().to(feat.dtype), (0, (-count) % step))
    use_self_shuffle = (
        self_shuffle_src_mag is not None
        and self_shuffle_order is not None
        and oracle_prob > 0.0
    )
    if use_self_shuffle:
        pad_tail = (-count) % step
        mix_mag_pad = F.pad(spec.abs()[:, :config.freq_bins, :], (0, pad_tail), value=0.0).unsqueeze(1)
        src_mag_pad = F.pad(self_shuffle_src_mag.detach().to(feat.dtype), (0, pad_tail), value=0.0)

    state = FeedbackState(bsz, config, feat, profile_feedback)
    chunks = []
    windows = [] if return_windows else None
    for start in range(0, count, step):
        valid = min(step, count - start)
        mix_win = padded[..., start : start + 32]
        out_32 = core(state.core_input(mix_win))  # [B, 3, F, 32]
        if return_windows:
            windows.append(out_32)
        new_16 = out_32[..., hist : hist + step]
        fed = new_16.detach().clamp(0.0, 1.0)
        if use_self_shuffle:
            shuffled = _match_self_mask_order(
                fed,
                mix_mag_pad[..., start : start + step],
                src_mag_pad[..., start : start + step],
                self_shuffle_order,
            )
            pick = torch.rand(bsz, 1, 1, 1, device=feat.device) < oracle_prob
            if oracle_first and start == 0:
                pick = torch.ones_like(pick)
            fed = torch.where(pick, shuffled, fed)
        elif use_oracle:
            pick = torch.rand(bsz, 1, 1, 1, device=feat.device) < oracle_prob
            if oracle_first and start == 0:
                pick = torch.ones_like(pick)
            fed = torch.where(pick, oracle_padded[..., start : start + step], fed)
        state.update(mix_win, fed)
        chunks.append(new_16[..., :valid])
    stitched = torch.cat(chunks, dim=-1)
    if return_windows:
        return stitched, torch.stack(windows, dim=1)
    return stitched


def predict_masks(core, spec, config, autoregressive_rgb: bool = False, oracle_masks=None,
                  oracle_prob: float = 0.0, profile_feedback: bool = False, oracle_first: bool = False,
                  return_windows: bool = False, stateless_rgb: bool = False,
                  self_shuffle_src_mag=None, self_shuffle_order=None):
    """Chỉ trích 16 khung nhân quả [16:16+valid] (hỗ trợ 1-kênh stateless, 3-kênh stateless [Mix,Mix,Mix], và 3-kênh AR-RGB)."""
    if autoregressive_rgb:
        return predict_masks_autoregressive(core, spec, config, oracle_masks=oracle_masks,
                                            oracle_prob=oracle_prob, profile_feedback=profile_feedback,
                                            oracle_first=oracle_first, return_windows=return_windows,
                                            self_shuffle_src_mag=self_shuffle_src_mag,
                                            self_shuffle_order=self_shuffle_order)
    wins = []
    chunks = []
    for window, valid in mask_windows(spec, config):
        if stateless_rgb:
            window = window.expand(-1, 3, -1, -1)
        out_32 = core(window)
        if return_windows:
            wins.append(out_32)
        chunks.append(out_32[..., 16:16 + valid])
    stitched = torch.cat(chunks, dim=-1)
    if return_windows:
        return stitched, torch.stack(wins, dim=1)
    return stitched


def separate_blocks(core, wav, config, autoregressive_rgb: bool = False, oracle_masks=None,
                    oracle_prob: float = 0.0, profile_feedback: bool = False, oracle_first: bool = False,
                    return_windows: bool = False, stateless_rgb: bool = False,
                    self_shuffle_src_mag=None, self_shuffle_order=None):
    """Tổng hợp WOLA tuyến tính từ mặt nạ mềm (Soft-Mask / IRM, Wang et al., TASLP 2014)."""
    spec = analyze(wav.float(), config)
    pred = predict_masks(core, spec, config, autoregressive_rgb=autoregressive_rgb,
                         oracle_masks=oracle_masks, oracle_prob=oracle_prob,
                         profile_feedback=profile_feedback, oracle_first=oracle_first,
                         return_windows=return_windows, stateless_rgb=stateless_rgb,
                         self_shuffle_src_mag=self_shuffle_src_mag,
                         self_shuffle_order=self_shuffle_order)
    if return_windows:
        masks, windows = pred
    else:
        masks = pred
    full_masks = F.pad(masks, (0, 0, 0, 1))  # Nyquist is explicitly zero, as in baseline.
    est = synthesize(spec.unsqueeze(1) * full_masks, wav.shape[-1], config)
    if return_windows:
        return est, masks, windows
    return est, masks


def blind_vad_anchor_align_masks(
    raw_block_masks: torch.Tensor,
    spec_mix: torch.Tensor,
    config,
    vad_energy_ratio: float = 0.25,
    ema_alpha: float = 0.125,
) -> tuple[torch.Tensor, list[tuple[int, int, int]]]:
    """Khóa hoán vị mù 2 tầng cho chuỗi khối [K, 3, 128, 32] (KHÔNG dùng nhãn sạch).

    Cơ sở khoa học:
    - Tầng 0 (Block 0): Phá vỡ đối xứng hoán vị bằng trọng tâm phổ (Spectral Centroid Ordering)
      từ thấp đến cao để cố định thứ tự khởi đầu tất định (Hershey et al., ICASSP 2016;
      Kolbaek et al., TASLP 2017).
    - Tầng 1..K-1 (CSS Continuity + VAD-Gated EMA Anchor): Kết hợp liên tục biên chồng lấp
      kề nhau (60%) với mỏ neo phổ giọng nói `anchors` (40%), đóng băng hoàn toàn `anchors`
      khi kênh im lặng/rò rỉ (Boeddeker et al., ICASSP 2019 GSS VAD Gate).
    """
    if raw_block_masks.ndim != 4 or raw_block_masks.shape[1] != 3:
        raise ValueError(f"Expected raw_block_masks shape [K, 3, 128, 32], got {tuple(raw_block_masks.shape)}")
    mag = torch.abs(spec_mix.squeeze(0)) if spec_mix.ndim == 3 else torch.abs(spec_mix)
    n_frames_total = mag.shape[-1]
    hist = int(getattr(config, "history_frames", 16))
    step = int(getattr(config, "new_frames", 16))
    n_blocks = raw_block_masks.shape[0]
    pad_tail = (-n_frames_total) % step
    mag_pad = F.pad(mag[:128, :], (hist, pad_tail), value=0.0).float()

    speech_slice = slice(5, 128)
    freqs_w = torch.arange(5, 128, device=mag_pad.device, dtype=torch.float32).unsqueeze(-1)
    perms_list = list(permutations(range(3)))

    def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
        na = float(torch.linalg.norm(a).item())
        nb = float(torch.linalg.norm(b).item())
        if na < 1e-8 or nb < 1e-8:
            return 0.0
        return float(torch.sum(a * b).item() / (na * nb))

    # Block 0: Sắp xếp tất định theo Spectral Centroid trên vùng nhân quả [16:32]
    m0 = raw_block_masks[0].float()
    mag0_new = mag_pad[speech_slice, hist : hist + step]
    centroids = []
    for c in range(3):
        spec_c = m0[c, speech_slice, hist : hist + step] * mag0_new
        denom = float(spec_c.sum().item()) + 1e-8
        centroids.append(float((spec_c * freqs_w).sum().item() / denom))
    init_perm = tuple(sorted(range(3), key=lambda idx: centroids[idx]))
    perms_out: list[tuple[int, int, int]] = [init_perm]

    m0_al = m0[list(init_perm)]
    causal_chunks = [m0_al[:, :, hist : hist + step]]

    prev_tail_tf = m0_al[:, speech_slice, hist : hist + step] * mag0_new.unsqueeze(0)
    prev_profile = prev_tail_tf.mean(dim=-1)  # [3, 123]
    anchors = prev_profile.clone()
    tail_energies = (prev_tail_tf ** 2).sum(dim=(1, 2))
    anchor_ready = [bool(float(tail_energies[c].item()) > 1e-7) for c in range(3)]

    for k in range(1, n_blocks):
        st = k * step
        mk = raw_block_masks[k].float()
        mag_ov = mag_pad[speech_slice, st : st + hist]
        mag_new = mag_pad[speech_slice, st + hist : st + hist + step]

        cur_head_tf = mk[:, speech_slice, :hist] * mag_ov.unsqueeze(0)
        cur_tail_tf = mk[:, speech_slice, hist : hist + step] * mag_new.unsqueeze(0)
        cur_profile = cur_tail_tf.mean(dim=-1)

        sim_mat = torch.zeros((3, 3), dtype=torch.float32)
        for pc in range(3):
            for cc in range(3):
                s_ov = _cos(prev_tail_tf[pc], cur_head_tf[cc])
                s_anc = _cos(anchors[pc], cur_profile[cc]) if anchor_ready[pc] else s_ov
                sim_mat[pc, cc] = 0.6 * s_ov + 0.4 * s_anc

        best_p = max(perms_list, key=lambda p: float(sim_mat[0, p[0]] + sim_mat[1, p[1]] + sim_mat[2, p[2]]))
        perms_out.append(best_p)

        mk_al = mk[list(best_p)]
        causal_chunks.append(mk_al[:, :, hist : hist + step])

        prev_tail_tf = mk_al[:, speech_slice, hist : hist + step] * mag_new.unsqueeze(0)
        cur_al_profile = prev_tail_tf.mean(dim=-1)
        cur_energies = (prev_tail_tf ** 2).sum(dim=(1, 2))
        max_e = max(float(cur_energies.max().item()), 1e-10)

        for c in range(3):
            ec = float(cur_energies[c].item())
            assign_sim = float(sim_mat[c, best_p[c]].item())
            if ec > 1e-7 and ec >= vad_energy_ratio * max_e and (not anchor_ready[c] or assign_sim >= 0.70):
                if anchor_ready[c]:
                    anchors[c] = (1.0 - ema_alpha) * anchors[c] + ema_alpha * cur_al_profile[c]
                else:
                    anchors[c] = cur_al_profile[c].clone()
                    anchor_ready[c] = True

    stitched = torch.cat(causal_chunks, dim=-1)[..., :n_frames_total]
    return stitched, perms_out


def viterbi_vad_anchor_align_masks(
    raw_block_masks: torch.Tensor,
    spec_mix: torch.Tensor,
    config,
    dominance_ratio: float = 2.0,
    ema_alpha: float = 0.15,
    overlap_weight: float = 0.75,
    lookahead_blocks: int = 2,
) -> tuple[torch.Tensor, list[tuple[int, int, int]]]:
    """Ghép nối cửa sổ CSS tổng quát (`T=32/64/96`) bằng Trellis Viterbi 6 trạng thái + Mỏ neo Cổng ưu thế.

    Khắc phục 3 lỗi của `blind_vad_anchor_align_masks` cũ:
    1. Tương quan chồng lấp trên TOÀN BỘ vùng chồng lấp `hist = T_W - step` (ví dụ `48` khung = `768 ms`
       với `T=64, step=16`) và đủ dải tiếng nói `bins 5..127`.
    2. Cổng ưu thế năng lượng (`E_c >= dominance_ratio * E_other_max`, mặc định `2.0x`): chỉ cập nhật
       mỏ neo giọng nói khi kênh `c` thực sự trội hơn hẳn hai kênh còn lại, chặn nhiễm chéo khi 3 người
       nói đè lên nhau.
    3. Giải mã Viterbi 6 giả thuyết hoán vị (`S_3`) kèm cửa sổ nhìn trước hữu hạn `lookahead_blocks`
       (hoặc `lookahead_blocks=0` cho chế độ nhân quả tức thời khớp C99 `sep_viterbi_step`).
    """
    if (
        raw_block_masks.ndim != 4
        or raw_block_masks.shape[1] != 3
        or raw_block_masks.shape[2] != 128
    ):
        raise ValueError(
            f"Expected raw_block_masks shape [K, 3, 128, T_W], got {tuple(raw_block_masks.shape)}"
        )
    win_t = int(raw_block_masks.shape[-1])
    hist = int(getattr(config, "history_frames", win_t - 16))
    step = int(getattr(config, "new_frames", win_t - hist))
    if hist + step != win_t or hist <= 0 or step <= 0:
        raise ValueError(f"Window mismatch: hist={hist} + step={step} != T_W={win_t}")

    mag = torch.abs(spec_mix.squeeze(0)) if spec_mix.ndim == 3 else torch.abs(spec_mix)
    n_frames_total = int(mag.shape[-1])
    n_blocks = int(raw_block_masks.shape[0])
    pad_tail = (-n_frames_total) % step
    mag_pad = F.pad(mag[:128, :], (hist, pad_tail), value=0.0).float()

    speech_slice = slice(5, 128)
    n_bins = 123
    freqs_w = torch.arange(5, 128, device=mag_pad.device, dtype=torch.float32).unsqueeze(-1)
    perms_list: list[tuple[int, int, int]] = list(permutations(range(3)))
    n_states = len(perms_list)  # 6

    def _cos_vec(a: torch.Tensor, b: torch.Tensor) -> float:
        na = float(torch.linalg.norm(a).item())
        nb = float(torch.linalg.norm(b).item())
        if na < 1e-8 or nb < 1e-8:
            return 0.0
        return float(torch.sum(a * b).item() / (na * nb))

    # Trì hoãn khóa đối xứng toàn cục đến khối đầu tiên thực sự có tiếng nói (`total_en > 1e-7`)
    # để tránh lỗi khoảng lặng đầu câu làm 6 trạng thái S_3 phân nhánh đối xứng gương có điểm bằng nhau.
    dp = torch.full((n_states,), -1e9, dtype=torch.float32)
    locked = False
    backpointers: list[list[int]] = []
    dp_history: list[torch.Tensor] = []

    # Mỗi giả thuyết q in 0..5 giữ bộ 3 mỏ neo phổ độc lập để tránh nhiễm bẩn chéo nhánh sai
    state_anchors = torch.zeros((n_states, 3, n_bins), dtype=torch.float32, device=mag_pad.device)
    state_ready = torch.zeros((n_states, 3), dtype=torch.bool, device=mag_pad.device)
    prev_ov_raw = torch.zeros((3, n_bins, hist), dtype=torch.float32, device=mag_pad.device)
    anc_w = 1.0 - float(overlap_weight)

    for k in range(n_blocks):
        st = k * step
        mk = raw_block_masks[k].float().to(mag_pad.device)
        mag_ov = mag_pad[speech_slice, st : st + hist]
        mag_new = mag_pad[speech_slice, st + hist : st + win_t]

        cur_ov_raw = mk[:, speech_slice, :hist] * mag_ov.unsqueeze(0)  # [3, 123, hist]
        cur_new_raw = mk[:, speech_slice, hist:win_t] * mag_new.unsqueeze(0)  # [3, 123, step]
        cur_prof_raw = cur_new_raw.mean(dim=-1)  # [3, 123]
        cur_en_raw = (cur_new_raw ** 2).sum(dim=(1, 2))  # [3]
        total_en = float(cur_en_raw.sum().item())

        if not locked:
            if total_en <= 1e-7 and k < n_blocks - 1:
                dp_silent = torch.full((n_states,), -1e9, dtype=torch.float32)
                dp_silent[0] = 0.0
                backpointers.append([0] * n_states)
                dp_history.append(dp_silent)
                prev_ov_raw = mk[:, speech_slice, step:win_t] * mag_pad[speech_slice, st + step : st + win_t].unsqueeze(0)
                continue

            centroids = []
            for c in range(3):
                spec_c = cur_new_raw[c]
                denom = float(spec_c.sum().item()) + 1e-8
                centroids.append(float((spec_c * freqs_w).sum().item() / denom))
            init_perm = tuple(sorted(range(3), key=lambda idx: centroids[idx]))
            init_idx = perms_list.index(init_perm)

            dp.fill_(-1e9)
            dp[init_idx] = 0.0
            locked = True
            for s in range(3):
                rc = init_perm[s]
                others_max = max(
                    float(cur_en_raw[(rc + 1) % 3].item()),
                    float(cur_en_raw[(rc + 2) % 3].item()),
                    1e-12,
                )
                if float(cur_en_raw[rc].item()) > 1e-7 and float(cur_en_raw[rc].item()) >= dominance_ratio * others_max:
                    state_anchors[init_idx, s] = cur_prof_raw[rc]
                    state_ready[init_idx, s] = True
            backpointers.append(list(range(n_states)))
            dp_history.append(dp.clone())
            prev_ov_raw = mk[:, speech_slice, step:win_t] * mag_pad[speech_slice, st + step : st + win_t].unsqueeze(0)
            continue

        ov_mat = torch.zeros((3, 3), dtype=torch.float32)
        for rp in range(3):
            for rc in range(3):
                ov_mat[rp, rc] = _cos_vec(prev_ov_raw[rp], cur_ov_raw[rc])

        new_dp = torch.full((n_states,), -1e9, dtype=torch.float32)
        new_bp = [0] * n_states
        next_anchors = state_anchors.clone()
        next_ready = state_ready.clone()

        for q_cur, p_cur in enumerate(perms_list):
            best_score = -1e18
            best_prev = 0
            for q_prev, p_prev in enumerate(perms_list):
                if float(dp[q_prev].item()) <= -1e8:
                    continue
                step_sim = 0.0
                for s in range(3):
                    s_ov = float(ov_mat[p_prev[s], p_cur[s]].item())
                    if bool(state_ready[q_prev, s].item()):
                        s_anc = _cos_vec(state_anchors[q_prev, s], cur_prof_raw[p_cur[s]])
                        step_sim += float(overlap_weight) * s_ov + anc_w * s_anc
                    else:
                        step_sim += s_ov
                stay_tiebreak = 1e-4 if q_cur == q_prev else 0.0
                cand = float(dp[q_prev].item()) + (step_sim / 3.0) + stay_tiebreak
                if cand > best_score:
                    best_score = cand
                    best_prev = q_prev

            new_dp[q_cur] = best_score
            new_bp[q_cur] = best_prev
            next_anchors[q_cur] = state_anchors[best_prev]
            next_ready[q_cur] = state_ready[best_prev]

            for s in range(3):
                rc = p_cur[s]
                ec = float(cur_en_raw[rc].item())
                other_max = max(
                    float(cur_en_raw[(rc + 1) % 3].item()),
                    float(cur_en_raw[(rc + 2) % 3].item()),
                    1e-12,
                )
                if ec > 1e-7 and ec >= dominance_ratio * other_max:
                    if bool(next_ready[q_cur, s].item()):
                        next_anchors[q_cur, s] = (
                            (1.0 - ema_alpha) * next_anchors[q_cur, s] + ema_alpha * cur_prof_raw[rc]
                        )
                    else:
                        next_anchors[q_cur, s] = cur_prof_raw[rc]
                        next_ready[q_cur, s] = True

        dp = new_dp
        state_anchors = next_anchors
        state_ready = next_ready
        backpointers.append(new_bp)
        dp_history.append(dp.clone())
        prev_ov_raw = mk[:, speech_slice, step:win_t] * mag_pad[speech_slice, st + step : st + win_t].unsqueeze(0)

    # Giải mã trạng thái theo lookahead hữu hạn (hoặc toàn cục nếu lookahead_blocks < 0)
    chosen_states = [0] * n_blocks
    if lookahead_blocks < 0:
        st_idx = int(dp.argmax().item())
        for k in range(n_blocks - 1, -1, -1):
            chosen_states[k] = st_idx
            st_idx = backpointers[k][st_idx]
    else:
        la = int(lookahead_blocks)
        for k in range(n_blocks):
            end_k = min(n_blocks - 1, k + la)
            st_idx = int(dp_history[end_k].argmax().item())
            for back_k in range(end_k, k, -1):
                st_idx = backpointers[back_k][st_idx]
            chosen_states[k] = st_idx

    perms_out = [perms_list[idx] for idx in chosen_states]
    causal_chunks = []
    for k in range(n_blocks):
        mk_al = raw_block_masks[k].float()[list(perms_out[k])]
        causal_chunks.append(mk_al[:, :, hist : hist + step])

    stitched = torch.cat(causal_chunks, dim=-1)[..., :n_frames_total]
    return stitched, perms_out


class BlockSeparator:
    """Incremental reference scheduler; core may be PyTorch, ONNX or a board adapter.

    This Python class is a diagnostic/training reference, not standalone firmware.
    State has constant size; reset by constructing a new instance per recording.
    """
    def __init__(self, core, config, autoregressive_rgb: bool = False,
                 profile_feedback: bool = False, stateless_rgb: bool = False):
        self.core, self.config = core, config
        self.autoregressive_rgb = bool(autoregressive_rgb)
        self.profile_feedback = bool(profile_feedback)
        self.stateless_rgb = bool(stateless_rgb)
        self.analysis = StreamingSTFT(config)
        self.synthesis = StreamingISTFT(config)
        self.pending = self.history = self.feedback = None
        self.closed = False

    @torch.no_grad()
    def push(self, pcm):
        if self.closed:
            raise RuntimeError('Separator already flushed')
        spec = self.analysis.push(pcm)
        self.pending = spec if self.pending is None else torch.cat([self.pending, spec], dim=-1)
        return self._drain(False)

    def _drain(self, final):
        cfg = self.config
        outputs = []
        silence = -cfg.feature_mean / cfg.feature_std
        while self.pending.shape[-1] >= cfg.new_frames or (final and self.pending.shape[-1]):
            count = min(cfg.new_frames, self.pending.shape[-1])
            spec, self.pending = self.pending[..., :count], self.pending[..., count:]
            new = features(spec, cfg)
            if self.history is None:
                self.history = new.new_full((*new.shape[:-1], cfg.history_frames), silence)
            mix_window = torch.cat([self.history, F.pad(new, (0, cfg.new_frames - count), value=silence)], -1)
            if self.autoregressive_rgb:
                if self.feedback is None:
                    self.feedback = FeedbackState(new.shape[0], cfg, new, self.profile_feedback)
                out_32 = self.core(self.feedback.core_input(mix_window))
                new_16 = out_32[..., cfg.history_frames : cfg.history_frames + cfg.new_frames]
                self.feedback.update(mix_window, new_16.clamp(0.0, 1.0))
                mask = new_16[..., :count]
            else:
                inp = mix_window.expand(-1, 3, -1, -1) if self.stateless_rgb else mix_window
                mask = self.core(inp)[..., cfg.history_frames:cfg.history_frames + count]
            outputs.append(self.synthesis.push(spec.unsqueeze(1) * F.pad(mask, (0, 0, 0, 1))))
            self.history = mix_window[..., -cfg.history_frames:]
        if outputs:
            return torch.cat(outputs, -1)
        return self.pending.real.new_empty(self.pending.shape[0], 3, 0)

    @torch.no_grad()
    def flush(self):
        if self.closed or self.pending is None:
            raise RuntimeError('Separator requires input and exactly one flush')
        self.closed = True
        self.pending = torch.cat([self.pending, self.analysis.flush()], -1)
        tail = self._drain(True)
        return torch.cat([tail, self.synthesis.flush(self.analysis.samples)], -1)
