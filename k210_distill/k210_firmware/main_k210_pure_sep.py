# -*- coding: utf-8 -*-
"""Firmware K210 Độc Lập 100% On-Chip: Tách Âm AR-RGB [3, 128, 32] + Giải Mã 8-ch Ear-EEG AAD.

Toàn bộ suy luận chạy hoàn toàn trên phần cứng Kendryte K210 (Zero-PC Runtime Dependency):
- Trên KPU K210: Mạng K210U2StreamNet tự hồi quy 3 kênh `[Mix, Prev_M1, Prev_M2]` (270.09 KiB,
  1.00 MiB SRAM) tách 3 phổ giọng nói nhân quả `[16:32]`.
- Trên CPU RISC-V K210:
  1. (Tùy chọn B32/B32_AAD) Khóa hoán vị mù 2 tầng có cổng VAD-Gated Spectral Anchor.
  2. Trích đường bao năng lượng nén lũy thừa 0.6 (`|X*M|^0.6`) cho cả 3 nguồn tách qua LUT.
  3. Tiền xử lý 8 kênh Ear-EEG: CAR nội bộ + lọc thông dải IIR Butterworth `0.5–8.0 Hz`
     (2 tầng biquad nhân quả Direct Form II Transposed @ `62.5 Hz`).
  4. Bộ giải mã Backward Ridge (`L = 20`, 160 trọng số = `640 bytes`), cửa sổ trượt Pearson
     `8.0 giây` (`500` khung), và State-Space Softmax Gain Control nén nền `-15 dB`.
"""

import gc
import math
import time
import image
import KPU
import machine

try:
    from uarray import array
except Exception:
    from array import array

try:
    import ustruct as struct
except Exception:
    import struct

try:
    import lcd
    lcd.init()
    lcd.clear(0)
    del lcd
except Exception:
    pass

kbd_disabled = 0
try:
    import micropython
    micropython.kbd_intr(-1)
    kbd_disabled = 1
except Exception:
    micropython = None

_HAS_TICKS_US = hasattr(time, "ticks_us")


def _ticks_now_us():
    return time.ticks_us() if _HAS_TICKS_US else time.ticks_ms()


def _ticks_elapsed_ms(t_start):
    if _HAS_TICKS_US:
        return time.ticks_diff(time.ticks_us(), t_start) * 0.001
    return float(time.ticks_diff(time.ticks_ms(), t_start))


def build_rgb565_channel_luts():
    """Tạo 4 bảng LUT 256 phần tử cho tách gói RGB565 làm tròn nửa LSB tối ưu."""
    r_hi = bytearray(256)
    g_hi = bytearray(256)
    g_lo = bytearray(256)
    b_lo = bytearray(256)
    for v in range(256):
        r5 = (v * 31 + 127) // 255
        g6 = (v * 63 + 127) // 255
        b5 = (v * 31 + 127) // 255
        r_hi[v] = r5 << 3
        g_hi[v] = g6 >> 3
        g_lo[v] = (g6 & 0x07) << 5
        b_lo[v] = b5
    return r_hi, g_hi, g_lo, b_lo


_S3 = (
    (0, 1, 2),
    (0, 2, 1),
    (1, 0, 2),
    (1, 2, 0),
    (2, 0, 1),
    (2, 1, 0),
)

# Bộ lọc Butterworth bậc 2 (4 cực, 2 tầng SOS) thông dải 0.5–8.0 Hz @ 62.5 Hz (Direct Form II Transposed)
_SOS0_B0 = 0.09131490043583199
_SOS0_B1 = 0.18262980087166397
_SOS0_B2 = 0.09131490043583199
_SOS0_A1 = -0.9895961683731845
_SOS0_A2 = 0.37285773432108604

_SOS1_B0 = 1.0
_SOS1_B1 = -2.0
_SOS1_B2 = 1.0
_SOS1_A1 = -1.9297133221441947
_SOS1_A2 = 0.9324344457672739

_AAD_N_CH = 8
_AAD_LAGS = 20
_AAD_HIST_LEN = 35   # 19 khung lịch sử + 16 khung mới
_AAD_RING_LEN = 500  # 8.0 s @ 62.5 Hz
_AAD_MIN_CORR_FRAMES = 62
_AAD_MIN_GAIN = 0.17782794  # 10^(-15/20) = -15 dB
_AAD_ALPHA_BLK = 0.44012667  # 0.95^16 cho mỗi bước khối 256 ms
_AAD_BETA_TEMP = 18.0


def fast_isqrt(n):
    if n <= 0:
        return 1
    x = int(n)
    y = (x + 1) >> 1
    while y < x:
        x = y
        y = (x + n // x) >> 1
    return x or 1


def run():
    gc.collect()
    in_img = image.Image(size=(32, 128))
    img_bytes = in_img.to_bytes()

    # Tự động nhận diện thứ tự byte RGB565 (Big-Endian hay Little-Endian) của MaixPy
    in_img.set_pixel(0, 0, (255, 0, 0))
    is_be = 1 if (img_bytes[0] == 0xF8 and img_bytes[1] == 0x00) else 0
    for i in range(len(img_bytes)):
        img_bytes[i] = 0

    r_hi, g_hi, g_lo, b_lo = build_rgb565_channel_luts()
    mask_buf = bytearray(12288)
    mv_mask = memoryview(mask_buf)
    prev_m1 = bytearray(2048)
    prev_m2 = bytearray(2048)
    gc.collect()

    uart = machine.UART.repl_uart()
    cur_baud = 115200

    m_sep = KPU.load(0x300000)
    KPU.set_outputs(m_sep, 0, 3, 128, 32)
    gc.collect()

    # Tham số lượng tử hóa khớp ncc / compiler_quant.json (k210-block-v2-ar-rgb)
    q_min = 0.0
    q_max = 2.534438133239746
    q_inv = 255.0 / (q_max - q_min)
    q_zero = 0

    # LUT chuyển đổi tức thời |X|^0.6 và M^0.6 cho trích đường bao 62.5 Hz trên CPU RISC-V
    mag_pow06_lut = array("f", [0.0] * 256)
    mask_pow06_lut = array("f", [0.0] * 256)
    for v_i in range(256):
        mask_pow06_lut[v_i] = (v_i / 255.0) ** 0.6

    def rebuild_mag_lut():
        step_q = (q_max - q_min) / 255.0
        for v_i in range(256):
            log_val = v_i * step_q + q_min
            if log_val > 1e-8:
                mag_val = math.exp(log_val) - 1.0
                mag_pow06_lut[v_i] = (mag_val ** 0.6) if mag_val > 1e-8 else 0.0
            else:
                mag_pow06_lut[v_i] = 0.0

    rebuild_mag_lut()

    # Trạng thái bộ khóa hoán vị 2D-TF + Spectral Anchor (Pure Integer)
    is_first_block = 1
    anchor_ready = [0, 0, 0]
    prev_tail_tf = [[0] * 128 for _ in range(3)]
    prev_tail_norm = [1, 1, 1]
    anchor_spec = [[0] * 16 for _ in range(3)]
    cur_head_tf = [[0] * 128 for _ in range(3)]
    cur_head_norm = [1, 1, 1]
    cur_spec = [[0] * 16 for _ in range(3)]
    cur_spec_norm = [1, 1, 1]
    anchor_norm = [1, 1, 1]
    corr_mat = [[0] * 3 for _ in range(3)]

    # Trạng thái bộ giải mã 8-ch Ear-EEG AAD + State-Space Gain Control 100% On-Chip (~11 KB float32)
    aad_w = array("f", [0.0] * (_AAD_LAGS * _AAD_N_CH))  # 160 floats = 640 B
    eeg_biquad = array("f", [0.0] * (_AAD_N_CH * 4))      # 8 ch * (s0_z1, s0_z2, s1_z1, s1_z2)
    env_biquad = array("f", [0.0] * (3 * 4))              # 3 spk * 4 states
    eeg_hist = array("f", [0.0] * (_AAD_HIST_LEN * _AAD_N_CH))  # 35 * 8 = 280 floats
    env_delay_q = [array("f", [0.0] * _AAD_HIST_LEN) for _ in range(3)]
    env_spk_ring = [array("f", [0.0] * _AAD_RING_LEN) for _ in range(3)]
    env_hat_ring = array("f", [0.0] * _AAD_RING_LEN)
    env_raw_blk = [array("f", [0.0] * 16) for _ in range(3)]
    eeg_seen = 0
    ring_pos = 0
    ring_count = 0
    prob_state = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
    gain_state = [
        _AAD_MIN_GAIN + (1.0 - _AAD_MIN_GAIN) / 3.0,
        _AAD_MIN_GAIN + (1.0 - _AAD_MIN_GAIN) / 3.0,
        _AAD_MIN_GAIN + (1.0 - _AAD_MIN_GAIN) / 3.0,
    ]
    rho_state = [0.0, 0.0, 0.0]
    gc.collect()

    def set_qrange(new_min, new_max):
        nonlocal q_min, q_max, q_inv, q_zero
        if new_max <= new_min:
            raise ValueError("q_max<=q_min")
        q_min = float(new_min)
        q_max = float(new_max)
        q_inv = 255.0 / (q_max - q_min)
        qz = int((0.0 - q_min) * q_inv + 0.5)
        if qz < 0:
            qz = 0
        elif qz > 255:
            qz = 255
        q_zero = qz
        pm1 = prev_m1
        pm2 = prev_m2
        for i in range(2048):
            pm1[i] = qz
            pm2[i] = qz
        rebuild_mag_lut()

    def reset_ar_state():
        nonlocal is_first_block
        is_first_block = 1
        qz = q_zero
        pm1 = prev_m1
        pm2 = prev_m2
        for i in range(2048):
            pm1[i] = qz
            pm2[i] = qz
        for c in range(3):
            anchor_ready[c] = 0
            prev_tail_norm[c] = 1
            anchor_norm[c] = 1
            ptf = prev_tail_tf[c]
            for i in range(128):
                ptf[i] = 0
            asp = anchor_spec[c]
            for i in range(16):
                asp[i] = 0
            row_c = corr_mat[c]
            row_c[0] = 0
            row_c[1] = 0
            row_c[2] = 0

    def reset_aad_state():
        nonlocal eeg_seen, ring_pos, ring_count
        eeg_seen = 0
        ring_pos = 0
        ring_count = 0
        for i in range(len(eeg_biquad)):
            eeg_biquad[i] = 0.0
        for i in range(len(env_biquad)):
            env_biquad[i] = 0.0
        for i in range(len(eeg_hist)):
            eeg_hist[i] = 0.0
        for c in range(3):
            dq = env_delay_q[c]
            for i in range(_AAD_HIST_LEN):
                dq[i] = 0.0
            rg = env_spk_ring[c]
            for i in range(_AAD_RING_LEN):
                rg[i] = 0.0
            prob_state[c] = 1.0 / 3.0
            gain_state[c] = _AAD_MIN_GAIN + (1.0 - _AAD_MIN_GAIN) / 3.0
            rho_state[c] = 0.0
        for i in range(_AAD_RING_LEN):
            env_hat_ring[i] = 0.0

    def pack_rgb_ar(spec_4096):
        rh = r_hi
        gh = g_hi
        gl = g_lo
        bl = b_lo
        ib = img_bytes
        pm1 = prev_m1
        pm2 = prev_m2
        qz = q_zero
        gz_hi = gh[qz]
        gb_lo = gl[qz] | bl[qz]
        if is_be:
            for f in range(128):
                r_row = f << 5
                m_row = f << 4
                p = f << 6
                for t in range(16):
                    r = spec_4096[r_row + t]
                    g = pm1[m_row + t]
                    b = pm2[m_row + t]
                    ib[p] = rh[r] | gh[g]
                    ib[p + 1] = gl[g] | bl[b]
                    p += 2
                for t in range(16, 32):
                    r = spec_4096[r_row + t]
                    ib[p] = rh[r] | gz_hi
                    ib[p + 1] = gb_lo
                    p += 2
        else:
            for f in range(128):
                r_row = f << 5
                m_row = f << 4
                p = f << 6
                for t in range(16):
                    r = spec_4096[r_row + t]
                    g = pm1[m_row + t]
                    b = pm2[m_row + t]
                    ib[p] = gl[g] | bl[b]
                    ib[p + 1] = rh[r] | gh[g]
                    p += 2
                for t in range(16, 32):
                    r = spec_4096[r_row + t]
                    ib[p] = gb_lo
                    ib[p + 1] = rh[r] | gz_hi
                    p += 2

    def pack_rgb_raw(raw_12288):
        rh = r_hi
        gh = g_hi
        gl = g_lo
        bl = b_lo
        ib = img_bytes
        if is_be:
            for i in range(4096):
                r = raw_12288[i]
                g = raw_12288[4096 + i]
                b = raw_12288[8192 + i]
                p = i << 1
                ib[p] = rh[r] | gh[g]
                ib[p + 1] = gl[g] | bl[b]
        else:
            for i in range(4096):
                r = raw_12288[i]
                g = raw_12288[4096 + i]
                b = raw_12288[8192 + i]
                p = i << 1
                ib[p] = gl[g] | bl[b]
                ib[p + 1] = rh[r] | gh[g]

    def quantize_out_full(out):
        max_m = 0.0001
        for k_i in range(12288):
            v_m = out[k_i]
            if v_m > max_m:
                max_m = v_m
        scale_m = 255.0 / max_m
        mb = mask_buf
        for i in range(4096):
            m0 = int(out[i] * scale_m + 0.5)
            m1 = int(out[4096 + i] * scale_m + 0.5)
            m2 = int(out[8192 + i] * scale_m + 0.5)
            mb[i] = 255 if m0 > 255 else (0 if m0 < 0 else m0)
            mb[4096 + i] = 255 if m1 > 255 else (0 if m1 < 0 else m1)
            mb[8192 + i] = 255 if m2 > 255 else (0 if m2 < 0 else m2)
        return max_m

    def update_prev_masks_from_out(out, ch0_idx, ch1_idx):
        pm1 = prev_m1
        pm2 = prev_m2
        qm = q_min
        qi = q_inv
        base0 = ch0_idx * 4096 + 16
        base1 = ch1_idx * 4096 + 16
        for f in range(128):
            r0 = base0 + (f << 5)
            r1 = base1 + (f << 5)
            mr = f << 4
            for t in range(16):
                v0 = out[r0 + t]
                if v0 < 0.0:
                    v0 = 0.0
                elif v0 > 1.0:
                    v0 = 1.0
                s0 = (v0 - qm) * qi + 0.5
                q0 = 0 if s0 <= 0.0 else int(s0)
                pm1[mr + t] = 255 if q0 > 255 else q0

                v1 = out[r1 + t]
                if v1 < 0.0:
                    v1 = 0.0
                elif v1 > 1.0:
                    v1 = 1.0
                s1 = (v1 - qm) * qi + 0.5
                q1 = 0 if s1 <= 0.0 else int(s1)
                pm2[mr + t] = 255 if q1 > 255 else q1

    def extract_envs_from_mask_buf(spec_4096, max_m, perm_tuple):
        mb = mask_buf
        mlut = mag_pow06_lut
        klut = mask_pow06_lut
        e0 = env_raw_blk[0]
        e1 = env_raw_blk[1]
        e2 = env_raw_blk[2]
        b0 = perm_tuple[0] * 4096
        b1 = perm_tuple[1] * 4096
        b2 = perm_tuple[2] * 4096
        scale06 = max_m ** 0.6
        for t_off in range(16):
            col = 16 + t_off
            s0 = 0.0
            s1 = 0.0
            s2 = 0.0
            for f_row in range(160, 4096, 64):  # bins 5..127 step 2 (62 bins)
                idx_col = f_row + col
                sp_w = mlut[spec_4096[idx_col]]
                s0 += klut[mb[b0 + idx_col]] * sp_w
                s1 += klut[mb[b1 + idx_col]] * sp_w
                s2 += klut[mb[b2 + idx_col]] * sp_w
            e0[t_off] = s0 * scale06
            e1[t_off] = s1 * scale06
            e2[t_off] = s2 * scale06

    def pearson_ring(ring_a, ring_b, count):
        mx = 0.0
        my = 0.0
        for i in range(count):
            mx += ring_a[i]
            my += ring_b[i]
        inv_n = 1.0 / float(count)
        mx *= inv_n
        my *= inv_n
        num = 0.0
        vx = 0.0
        vy = 0.0
        for i in range(count):
            dx = ring_a[i] - mx
            dy = ring_b[i] - my
            num += dx * dy
            vx += dx * dx
            vy += dy * dy
        denom = math.sqrt(vx * vy)
        if denom < 1e-12:
            return 0.0
        return num / denom

    def step_aad_block(eeg_512, envs_blk):
        nonlocal eeg_seen, ring_pos, ring_count
        ebq = eeg_biquad
        vbq = env_biquad
        ehst = eeg_hist
        w_aad = aad_w
        dq0, dq1, dq2 = env_delay_q[0], env_delay_q[1], env_delay_q[2]
        er0, er1, er2 = env_spk_ring[0], env_spk_ring[1], env_spk_ring[2]
        ehr = env_hat_ring
        ev0, ev1, ev2 = envs_blk[0], envs_blk[1], envs_blk[2]

        s0b0, s0b1, s0b2, s0a1, s0a2 = _SOS0_B0, _SOS0_B1, _SOS0_B2, _SOS0_A1, _SOS0_A2
        s1b0, s1b1, s1b2, s1a1, s1a2 = _SOS1_B0, _SOS1_B1, _SOS1_B2, _SOS1_A1, _SOS1_A2

        for i in range(16):
            raw8 = struct.unpack_from("<8f", eeg_512, i * 32)
            mean8 = (raw8[0] + raw8[1] + raw8[2] + raw8[3] + raw8[4] + raw8[5] + raw8[6] + raw8[7]) * 0.125
            h_base = (19 + i) * 8
            for ch in range(8):
                x_in = raw8[ch] - mean8
                st = ch << 2
                y0 = s0b0 * x_in + ebq[st]
                ebq[st] = s0b1 * x_in - s0a1 * y0 + ebq[st + 1]
                ebq[st + 1] = s0b2 * x_in - s0a2 * y0
                y1 = s1b0 * y0 + ebq[st + 2]
                ebq[st + 2] = s1b1 * y0 - s1a1 * y1 + ebq[st + 3]
                ebq[st + 3] = s1b2 * y0 - s1a2 * y1
                ehst[h_base + ch] = y1

            # Lọc thông dải 0.5–8.0 Hz cho 3 đường bao giọng tách
            for c_env, ev_in, dq_c in ((0, ev0[i], dq0), (1, ev1[i], dq1), (2, ev2[i], dq2)):
                st_e = c_env << 2
                y0 = s0b0 * ev_in + vbq[st_e]
                vbq[st_e] = s0b1 * ev_in - s0a1 * y0 + vbq[st_e + 1]
                vbq[st_e + 1] = s0b2 * ev_in - s0a2 * y0
                y1 = s1b0 * y0 + vbq[st_e + 2]
                vbq[st_e + 2] = s1b1 * y0 - s1a1 * y1 + vbq[st_e + 3]
                vbq[st_e + 3] = s1b2 * y0 - s1a2 * y1
                dq_c[19 + i] = y1

            eeg_seen += 1
            if eeg_seen >= _AAD_LAGS:
                base_pos = i * 8
                e_hat = 0.0
                for j in range(160):
                    e_hat += ehst[base_pos + j] * w_aad[j]
                rp = ring_pos
                ehr[rp] = e_hat
                er0[rp] = dq0[i]
                er1[rp] = dq1[i]
                er2[rp] = dq2[i]
                rp += 1
                if rp >= _AAD_RING_LEN:
                    rp = 0
                ring_pos = rp
                if ring_count < _AAD_RING_LEN:
                    ring_count += 1

        # Dịch 19 khung lịch sử cuối khối về đầu bộ đệm 35 khung cho khối kế tiếp
        for j in range(152):
            ehst[j] = ehst[j + 128]
        for j in range(19):
            jn = j + 16
            dq0[j] = dq0[jn]
            dq1[j] = dq1[jn]
            dq2[j] = dq2[jn]

        if ring_count >= _AAD_MIN_CORR_FRAMES:
            r0 = pearson_ring(ehr, er0, ring_count)
            r1 = pearson_ring(ehr, er1, ring_count)
            r2 = pearson_ring(ehr, er2, ring_count)
            rho_state[0] = r0
            rho_state[1] = r1
            rho_state[2] = r2

            rmax = r0 if r0 >= r1 else r1
            if r2 > rmax:
                rmax = r2
            ex0 = math.exp(_AAD_BETA_TEMP * (r0 - rmax))
            ex1 = math.exp(_AAD_BETA_TEMP * (r1 - rmax))
            ex2 = math.exp(_AAD_BETA_TEMP * (r2 - rmax))
            inv_sum = 1.0 / (ex0 + ex1 + ex2)
            a_keep = _AAD_ALPHA_BLK
            a_new = 1.0 - a_keep
            prob_state[0] = a_keep * prob_state[0] + a_new * (ex0 * inv_sum)
            prob_state[1] = a_keep * prob_state[1] + a_new * (ex1 * inv_sum)
            prob_state[2] = a_keep * prob_state[2] + a_new * (ex2 * inv_sum)
            span = 1.0 - _AAD_MIN_GAIN
            gain_state[0] = _AAD_MIN_GAIN + span * prob_state[0]
            gain_state[1] = _AAD_MIN_GAIN + span * prob_state[1]
            gain_state[2] = _AAD_MIN_GAIN + span * prob_state[2]
        else:
            rho_state[0] = 0.0
            rho_state[1] = 0.0
            rho_state[2] = 0.0

    def compute_vad_anchor_perm(spec_4096):
        nonlocal is_first_block
        mb = mask_buf
        for c in range(3):
            base = c * 4096
            htf = cur_head_tf[c]
            csp = cur_spec[c]
            p = 0
            sn = 0
            f_idx = 0
            for f_row in range(64, 2112, 128):
                for t in range(0, 16, 2):
                    idx = f_row + t
                    v = (mb[base + idx] * spec_4096[idx]) >> 8
                    htf[p] = v
                    sn += v * v
                    p += 1
                sf_sum = 0
                for t in range(16, 32, 2):
                    idx = f_row + t
                    sf_sum += (mb[base + idx] * spec_4096[idx]) >> 8
                csp[f_idx] = sf_sum
                f_idx += 1
            cur_head_norm[c] = sn or 1
            san = 0
            for v in csp:
                san += v * v
            cur_spec_norm[c] = san or 1

        best_p_idx = 0
        if not is_first_block:
            for pc in range(3):
                p_v = prev_tail_tf[pc]
                pn = prev_tail_norm[pc]
                pa = anchor_spec[pc]
                pan = anchor_norm[pc]
                row_c = corr_mat[pc]
                for cc in range(3):
                    c_v = cur_head_tf[cc]
                    cn = cur_head_norm[cc]
                    ca = cur_spec[cc]
                    can = cur_spec_norm[cc]

                    dot_tf = 0
                    for i in range(128):
                        dot_tf += p_v[i] * c_v[i]
                    stf = (dot_tf * 16384) // fast_isqrt(pn * cn)

                    dot_a = 0
                    for i in range(16):
                        dot_a += pa[i] * ca[i]
                    sa = (dot_a * 16384) // fast_isqrt(pan * can)

                    row_c[cc] = (stf * 6 + sa * 4) // 10

            best_score = -1000000
            for p_i in range(6):
                p = _S3[p_i]
                sc = corr_mat[0][p[0]] + corr_mat[1][p[1]] + corr_mat[2][p[2]]
                if sc > best_score:
                    best_score = sc
                    best_p_idx = p_i
        else:
            is_first_block = 0

        cur_perm = _S3[best_p_idx]

        max_tail_norm = cur_spec_norm[0]
        if cur_spec_norm[1] > max_tail_norm:
            max_tail_norm = cur_spec_norm[1]
        if cur_spec_norm[2] > max_tail_norm:
            max_tail_norm = cur_spec_norm[2]

        for c in range(3):
            rc = cur_perm[c]
            base = rc * 4096
            ttf = prev_tail_tf[c]
            p = 0
            sn = 0
            for f in range(64, 2112, 128):
                for t in range(16, 32, 2):
                    idx = f + t
                    v = (mb[base + idx] * spec_4096[idx]) >> 8
                    ttf[p] = v
                    sn += v * v
                    p += 1
            prev_tail_norm[c] = sn or 1

            if (
                cur_spec_norm[rc] > 1000
                and cur_spec_norm[rc] * 4 >= max_tail_norm
                and (anchor_ready[c] == 0 or corr_mat[c][rc] > 7000)
            ):
                anc = anchor_spec[c]
                ca = cur_spec[rc]
                san = 0
                for f_i in range(16):
                    nv = (anc[f_i] * 7 + ca[f_i]) >> 3 if (anchor_ready[c] and anc[f_i] > 0) else ca[f_i]
                    anc[f_i] = nv
                    san += nv * nv
                anchor_norm[c] = san or 1
                anchor_ready[c] = 1
            elif anchor_norm[c] <= 1 and cur_spec_norm[rc] > 1000:
                anc = anchor_spec[c]
                ca = cur_spec[rc]
                san = 0
                for f_i in range(16):
                    nv = ca[f_i]
                    anc[f_i] = nv
                    san += nv * nv
                anchor_norm[c] = san or 1
                anchor_ready[c] = 1

        return best_p_idx, cur_perm

    def send_mask_bytes(perm_tuple):
        for ch_idx in perm_tuple:
            base = ch_idx * 4096
            uart.write(mv_mask[base : base + 2048])
            uart.write(mv_mask[base + 2048 : base + 4096])

    def send_r32(max_m, kpu_ms, chip_ms, perm_tuple, perm_idx):
        uart.write(("R32|%.6f|%.2f|%.2f|%d\n" % (max_m, kpu_ms, chip_ms, perm_idx)).encode("ascii"))
        send_mask_bytes(perm_tuple)

    def send_r32_aad(max_m, kpu_ms, aad_ms, chip_ms, perm_tuple, perm_idx):
        hdr = "R32AAD|%.6f|%.2f|%.2f|%.2f|%d|%.5f|%.5f|%.5f|%.5f|%.5f|%.5f|%.5f|%.5f|%.5f\n" % (
            max_m,
            kpu_ms,
            aad_ms,
            chip_ms,
            perm_idx,
            prob_state[0],
            prob_state[1],
            prob_state[2],
            gain_state[0],
            gain_state[1],
            gain_state[2],
            rho_state[0],
            rho_state[1],
            rho_state[2],
        )
        uart.write(hdr.encode("ascii"))
        send_mask_bytes(perm_tuple)

    rx_buf = bytearray()

    def read_exact_bin(n_needed, timeout_ms=2500):
        nonlocal rx_buf
        t0 = time.ticks_ms()
        while len(rx_buf) < n_needed:
            av = uart.any()
            if av > 0:
                ch = uart.read(av)
                if ch:
                    rx_buf.extend(ch)
            else:
                if time.ticks_diff(time.ticks_ms(), t0) > timeout_ms:
                    return None
                time.sleep_ms(1)
        out_b = bytes(rx_buf[:n_needed])
        rx_buf = rx_buf[n_needed:]
        return out_b

    def exec_b32raw(raw_12288):
        t_chip = _ticks_now_us()
        pack_rgb_raw(raw_12288)
        in_img.pix_to_ai()
        t_kpu = _ticks_now_us()
        out = KPU.forward(m_sep, in_img)
        kpu_ms = _ticks_elapsed_ms(t_kpu)
        max_m = quantize_out_full(out)
        chip_ms = _ticks_elapsed_ms(t_chip)
        send_r32(max_m, kpu_ms, chip_ms, (0, 1, 2), 0)

    def exec_b32ar(spec_4096):
        t_chip = _ticks_now_us()
        pack_rgb_ar(spec_4096)
        in_img.pix_to_ai()
        t_kpu = _ticks_now_us()
        out = KPU.forward(m_sep, in_img)
        kpu_ms = _ticks_elapsed_ms(t_kpu)
        max_m = quantize_out_full(out)
        update_prev_masks_from_out(out, 0, 1)
        chip_ms = _ticks_elapsed_ms(t_chip)
        send_r32(max_m, kpu_ms, chip_ms, (0, 1, 2), 0)

    def exec_b32_locked(spec_4096):
        t_chip = _ticks_now_us()
        pack_rgb_ar(spec_4096)
        in_img.pix_to_ai()
        t_kpu = _ticks_now_us()
        out = KPU.forward(m_sep, in_img)
        kpu_ms = _ticks_elapsed_ms(t_kpu)
        max_m = quantize_out_full(out)
        best_p_idx, cur_perm = compute_vad_anchor_perm(spec_4096)
        update_prev_masks_from_out(out, cur_perm[0], cur_perm[1])
        chip_ms = _ticks_elapsed_ms(t_chip)
        send_r32(max_m, kpu_ms, chip_ms, cur_perm, best_p_idx)

    def exec_b32ar_aad(spec_4096, eeg_512):
        t_chip = _ticks_now_us()
        pack_rgb_ar(spec_4096)
        in_img.pix_to_ai()
        t_kpu = _ticks_now_us()
        out = KPU.forward(m_sep, in_img)
        kpu_ms = _ticks_elapsed_ms(t_kpu)
        max_m = quantize_out_full(out)
        update_prev_masks_from_out(out, 0, 1)
        t_aad = _ticks_now_us()
        extract_envs_from_mask_buf(spec_4096, max_m, (0, 1, 2))
        step_aad_block(eeg_512, env_raw_blk)
        aad_ms = _ticks_elapsed_ms(t_aad)
        chip_ms = _ticks_elapsed_ms(t_chip)
        send_r32_aad(max_m, kpu_ms, aad_ms, chip_ms, (0, 1, 2), 0)

    def exec_b32_locked_aad(spec_4096, eeg_512):
        t_chip = _ticks_now_us()
        pack_rgb_ar(spec_4096)
        in_img.pix_to_ai()
        t_kpu = _ticks_now_us()
        out = KPU.forward(m_sep, in_img)
        kpu_ms = _ticks_elapsed_ms(t_kpu)
        max_m = quantize_out_full(out)
        best_p_idx, cur_perm = compute_vad_anchor_perm(spec_4096)
        update_prev_masks_from_out(out, cur_perm[0], cur_perm[1])
        t_aad = _ticks_now_us()
        extract_envs_from_mask_buf(spec_4096, max_m, cur_perm)
        step_aad_block(eeg_512, env_raw_blk)
        aad_ms = _ticks_elapsed_ms(t_aad)
        chip_ms = _ticks_elapsed_ms(t_chip)
        send_r32_aad(max_m, kpu_ms, aad_ms, chip_ms, cur_perm, best_p_idx)

    uart.write(("READY_PURE_K210|AR_RGB_AAD|%d|%d|%d|%d\n" % (cur_baud, gc.mem_free(), kbd_disabled, is_be)).encode("ascii"))

    while True:
        try:
            av = uart.any()
            if av > 0:
                raw = uart.read(av)
                if raw:
                    if b"\x03\x03\x03\x03" in raw:
                        if cur_baud != 115200:
                            uart.init(115200)
                        if micropython is not None:
                            micropython.kbd_intr(3)
                        break
                    rx_buf.extend(raw)
                    if len(rx_buf) > 24576:
                        rx_buf = rx_buf[-16384:]
            else:
                time.sleep_ms(1)
                continue

            while b"\n" in rx_buf:
                nl_idx = 0
                for k_nl in range(len(rx_buf)):
                    if rx_buf[k_nl] == 10:
                        nl_idx = k_nl
                        break
                line_b = bytes(rx_buf[:nl_idx]).strip()
                rx_buf = rx_buf[nl_idx + 1 :]
                if not line_b:
                    continue

                if line_b == b"PING":
                    uart.write(("PONG_K210|AR_RGB_AAD|%d|%d|%d|%d\n" % (cur_baud, gc.mem_free(), kbd_disabled, is_be)).encode("ascii"))

                elif line_b.startswith(b"QRANGE|"):
                    parts = line_b[7:].decode("ascii").split("|")
                    if len(parts) == 2:
                        set_qrange(float(parts[0]), float(parts[1]))
                        uart.write(("QRANGE_OK|%.6f|%.6f|%d\n" % (q_min, q_max, q_zero)).encode("ascii"))
                    else:
                        uart.write(b"M_ERR|BAD_QRANGE\n")

                elif line_b == b"RESET_LOCK":
                    reset_ar_state()
                    uart.write(b"LOCK_RESET_OK\n")

                elif line_b == b"AAD_RESET":
                    reset_aad_state()
                    uart.write(b"AAD_RESET_OK\n")

                elif line_b == b"AAD_LOAD":
                    w_640 = read_exact_bin(640, 2000)
                    if w_640 is not None and len(w_640) == 640:
                        w_vals = struct.unpack("<160f", w_640)
                        for idx_w in range(160):
                            aad_w[idx_w] = w_vals[idx_w]
                        reset_aad_state()
                        uart.write(b"AAD_LOAD_OK\n")
                    else:
                        uart.write(b"M_ERR|TIMEOUT_640\n")

                elif line_b == b"AAD_CLEAN":
                    pl_704 = read_exact_bin(704, 2500)
                    if pl_704 is not None and len(pl_704) == 704:
                        t_aad = _ticks_now_us()
                        e_vals = struct.unpack_from("<48f", pl_704, 512)
                        for c_e in range(3):
                            er_c = env_raw_blk[c_e]
                            off_e = c_e * 16
                            for t_e in range(16):
                                er_c[t_e] = e_vals[off_e + t_e]
                        step_aad_block(pl_704[:512], env_raw_blk)
                        aad_ms = _ticks_elapsed_ms(t_aad)
                        rsp = "RAAD|%.2f|%.5f|%.5f|%.5f|%.5f|%.5f|%.5f|%.5f|%.5f|%.5f\n" % (
                            aad_ms,
                            prob_state[0],
                            prob_state[1],
                            prob_state[2],
                            gain_state[0],
                            gain_state[1],
                            gain_state[2],
                            rho_state[0],
                            rho_state[1],
                            rho_state[2],
                        )
                        uart.write(rsp.encode("ascii"))
                    else:
                        uart.write(b"M_ERR|TIMEOUT_704\n")

                elif line_b == b"REPL":
                    uart.write(b"REPL_OK\n")
                    time.sleep_ms(30)
                    if cur_baud != 115200:
                        uart.init(115200)
                    if micropython is not None:
                        micropython.kbd_intr(3)
                    return

                elif line_b.startswith(b"BAUD|"):
                    new_baud = int(line_b[5:].decode("ascii").strip())
                    if new_baud in (115200, 230400, 460800, 500000, 921600, 1000000):
                        uart.write(b"BAUD_OK\n")
                        time.sleep_ms(40)
                        uart.init(new_baud)
                        cur_baud = new_baud
                    else:
                        uart.write(b"M_ERR|UNSUPPORTED_BAUD\n")

                elif line_b == b"B32RAW":
                    raw_12288 = read_exact_bin(12288, 4000)
                    if raw_12288 is not None and len(raw_12288) == 12288:
                        exec_b32raw(raw_12288)
                    else:
                        uart.write(b"M_ERR|TIMEOUT_12288\n")

                elif line_b == b"B32AR":
                    spec_4096 = read_exact_bin(4096, 2500)
                    if spec_4096 is not None and len(spec_4096) == 4096:
                        exec_b32ar(spec_4096)
                    else:
                        uart.write(b"M_ERR|TIMEOUT_4096\n")

                elif line_b == b"B32":
                    spec_4096 = read_exact_bin(4096, 2500)
                    if spec_4096 is not None and len(spec_4096) == 4096:
                        exec_b32_locked(spec_4096)
                    else:
                        uart.write(b"M_ERR|TIMEOUT_4096\n")

                elif line_b == b"B32AR_AAD":
                    pl_4608 = read_exact_bin(4608, 3000)
                    if pl_4608 is not None and len(pl_4608) == 4608:
                        exec_b32ar_aad(pl_4608[:4096], pl_4608[4096:])
                    else:
                        uart.write(b"M_ERR|TIMEOUT_4608\n")

                elif line_b == b"B32_AAD":
                    pl_4608 = read_exact_bin(4608, 3000)
                    if pl_4608 is not None and len(pl_4608) == 4608:
                        exec_b32_locked_aad(pl_4608[:4096], pl_4608[4096:])
                    else:
                        uart.write(b"M_ERR|TIMEOUT_4608\n")
        except Exception as e:
            try:
                uart.write(("M_ERR|" + type(e).__name__ + ":" + str(e) + "\n").encode("ascii"))
            except Exception:
                pass


run()
