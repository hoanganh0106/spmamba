#include "sep_core.h"

#include <math.h>
#include <string.h>

static uint8_t quantize(const sep_feedback_t *s, float value)
{
    float q = (value - s->q_min) / s->q_scale + 0.5f;
    if (q <= 0.0f)
        return 0;
    if (q >= 255.0f)
        return 255;
    return (uint8_t)q;
}

static float clamp01(float v)
{
    if (v < 0.0f)
        return 0.0f;
    if (v > 1.0f)
        return 1.0f;
    return v;
}

void sep_feedback_init(sep_feedback_t *s, float q_min, float q_max, int profile_feedback)
{
    s->q_min = q_min;
    s->q_scale = (q_max - q_min) / 255.0f;
    s->profile_feedback = profile_feedback;
    s->q_zero = quantize(s, 0.0f);
    for (int v = 0; v < 256; v++) {
        float feature = (float)v * s->q_scale + q_min;
        float mag = expf(feature) - 1.0f;
        s->feature_lut[v] = feature;
        s->mag06_lut[v] = mag > 1e-8f ? powf(mag, 0.6f) : 0.0f;
    }
    sep_feedback_reset(s);
}

void sep_feedback_reset(sep_feedback_t *s)
{
    memset(s->prev_mask, s->q_zero, sizeof(s->prev_mask));
    memset(s->profile, 0, sizeof(s->profile));
    s->profile_ready[0] = 0;
    s->profile_ready[1] = 0;
}

void sep_pack_input(const sep_feedback_t *s, const uint8_t *mix_u8, uint8_t *kpu_in)
{
    memcpy(kpu_in, mix_u8, SEP_PLANE);
    for (int c = 0; c < 2; c++) {
        uint8_t *plane = kpu_in + (c + 1) * SEP_PLANE;
        for (int f = 0; f < SEP_F; f++) {
            uint8_t *row = plane + f * SEP_T;
            uint8_t right = s->profile_feedback ? quantize(s, s->profile[c][f]) : s->q_zero;
            memcpy(row, &s->prev_mask[c][f * SEP_HIST], SEP_HIST);
            memset(row + SEP_HIST, right, SEP_STEP);
        }
    }
}

void sep_feedback_update(sep_feedback_t *s, const uint8_t *mix_u8, const float *kpu_out)
{
    float energy[3] = {0.0f, 0.0f, 0.0f};
    float current[2][SEP_F];

    for (int c = 0; c < 3; c++) {
        const float *plane = kpu_out + c * SEP_PLANE;
        for (int f = 0; f < SEP_F; f++) {
            const float *out_row = plane + f * SEP_T + SEP_HIST;
            const uint8_t *mix_row = mix_u8 + f * SEP_T + SEP_HIST;
            float row_sum = 0.0f;
            for (int t = 0; t < SEP_STEP; t++) {
                float mask = clamp01(out_row[t]);
                row_sum += mask * s->feature_lut[mix_row[t]];
                if (c < 2)
                    s->prev_mask[c][f * SEP_HIST + t] = quantize(s, mask);
            }
            energy[c] += row_sum;
            if (c < 2)
                current[c][f] = row_sum / (float)SEP_STEP;
        }
        energy[c] /= (float)(SEP_F * SEP_STEP);
    }
    if (!s->profile_feedback)
        return;

    float strongest = energy[0];
    if (energy[1] > strongest)
        strongest = energy[1];
    if (energy[2] > strongest)
        strongest = energy[2];
    for (int c = 0; c < 2; c++) {
        /* Chỉ cập nhật hồ sơ khi kênh đang có tiếng nói; im lặng thì giữ nguyên. */
        if (energy[c] < SEP_PROFILE_ENERGY_RATIO * strongest || energy[c] <= SEP_PROFILE_ENERGY_FLOOR)
            continue;
        if (s->profile_ready[c]) {
            for (int f = 0; f < SEP_F; f++)
                s->profile[c][f] = (1.0f - SEP_PROFILE_EMA) * s->profile[c][f] + SEP_PROFILE_EMA * current[c][f];
        } else {
            memcpy(s->profile[c], current[c], sizeof(current[c]));
            s->profile_ready[c] = 1;
        }
    }
}

void sep_clamp01_inplace(float *buf, int count)
{
    for (int i = 0; i < count; i++)
        buf[i] = clamp01(buf[i]);
}

float sep_quantize_masks(const float *kpu_out, uint8_t *mask_u8)
{
    float max_m = 0.0001f;
    for (int i = 0; i < SEP_OUT_VALUES; i++)
        if (kpu_out[i] > max_m)
            max_m = kpu_out[i];
    float scale = 255.0f / max_m;
    for (int i = 0; i < SEP_OUT_VALUES; i++) {
        float q = kpu_out[i] * scale + 0.5f;
        mask_u8[i] = q <= 0.0f ? 0 : (q >= 255.0f ? 255 : (uint8_t)q);
    }
    return max_m;
}

void sep_extract_envelopes(const sep_feedback_t *s, const uint8_t *mix_u8, const float *kpu_out,
                           float envs[3][SEP_STEP])
{
    for (int t = 0; t < SEP_STEP; t++) {
        float sum[3] = {0.0f, 0.0f, 0.0f};
        for (int f = 5; f < SEP_F; f += 2) {
            int idx = f * SEP_T + SEP_HIST + t;
            float mag06 = s->mag06_lut[mix_u8[idx]];
            for (int c = 0; c < 3; c++) {
                float mask = kpu_out[c * SEP_PLANE + idx];
                if (mask > 0.0f)
                    sum[c] += powf(mask, 0.6f) * mag06;
            }
        }
        for (int c = 0; c < 3; c++)
            envs[c][t] = sum[c];
    }
}

/* Butterworth thông dải 0.5-8 Hz ở 62.5 Hz, 2 tầng biquad, Direct Form II Transposed. */
static const double SOS[2][5] = {
    {0.09131490043583199, 0.18262980087166397, 0.09131490043583199, -0.9895961683731845, 0.37285773432108604},
    {1.0, -2.0, 1.0, -1.9297133221441947, 0.9324344457672739},
};

#define AAD_MIN_GAIN 0.17782794 /* -15 dB */
#define AAD_ALPHA_BLK 0.44012667 /* 0.95^16 cho mỗi khối 256 ms */
#define AAD_BETA_TEMP 18.0

static double bandpass(double state[4], double x)
{
    double y0 = SOS[0][0] * x + state[0];
    state[0] = SOS[0][1] * x - SOS[0][3] * y0 + state[1];
    state[1] = SOS[0][2] * x - SOS[0][4] * y0;
    double y1 = SOS[1][0] * y0 + state[2];
    state[2] = SOS[1][1] * y0 - SOS[1][3] * y1 + state[3];
    state[3] = SOS[1][2] * y0 - SOS[1][4] * y1;
    return y1;
}

static double pearson(const double *a, const double *b, int count)
{
    double mean_a = 0.0, mean_b = 0.0;
    for (int i = 0; i < count; i++) {
        mean_a += a[i];
        mean_b += b[i];
    }
    mean_a /= count;
    mean_b /= count;
    double num = 0.0, var_a = 0.0, var_b = 0.0;
    for (int i = 0; i < count; i++) {
        double da = a[i] - mean_a, db = b[i] - mean_b;
        num += da * db;
        var_a += da * da;
        var_b += db * db;
    }
    double denom = sqrt(var_a * var_b);
    return denom < 1e-12 ? 0.0 : num / denom;
}

void sep_aad_reset(sep_aad_t *a)
{
    memset(a->eeg_bq, 0, sizeof(a->eeg_bq));
    memset(a->env_bq, 0, sizeof(a->env_bq));
    memset(a->eeg_hist, 0, sizeof(a->eeg_hist));
    memset(a->env_delay, 0, sizeof(a->env_delay));
    memset(a->env_ring, 0, sizeof(a->env_ring));
    memset(a->hat_ring, 0, sizeof(a->hat_ring));
    a->seen = 0;
    a->ring_pos = 0;
    a->ring_count = 0;
    for (int c = 0; c < 3; c++) {
        a->prob[c] = 1.0 / 3.0;
        a->gain[c] = AAD_MIN_GAIN + (1.0 - AAD_MIN_GAIN) / 3.0;
        a->rho[c] = 0.0;
    }
}

void sep_aad_load(sep_aad_t *a, const float *w160)
{
    memcpy(a->w, w160, sizeof(a->w));
    sep_aad_reset(a);
}

void sep_aad_step(sep_aad_t *a, const float *eeg, const float envs[3][SEP_STEP])
{
    for (int i = 0; i < SEP_STEP; i++) {
        const float *raw = eeg + i * AAD_CH;
        double mean = 0.0;
        for (int ch = 0; ch < AAD_CH; ch++)
            mean += raw[ch];
        mean /= AAD_CH;
        /* Tham chiếu trung bình chung 8 kênh rồi lọc thông dải. */
        for (int ch = 0; ch < AAD_CH; ch++)
            a->eeg_hist[AAD_LAGS - 1 + i][ch] = bandpass(a->eeg_bq[ch], raw[ch] - mean);
        for (int c = 0; c < 3; c++)
            a->env_delay[c][AAD_LAGS - 1 + i] = bandpass(a->env_bq[c], envs[c][i]);

        a->seen++;
        if (a->seen >= AAD_LAGS) {
            /* Tái tạo đường bao tại khung cách đây 19 khung từ 20 khung EEG sau nó. */
            double e_hat = 0.0;
            for (int lag = 0; lag < AAD_LAGS; lag++)
                for (int ch = 0; ch < AAD_CH; ch++)
                    e_hat += a->eeg_hist[i + lag][ch] * a->w[lag * AAD_CH + ch];
            a->hat_ring[a->ring_pos] = e_hat;
            for (int c = 0; c < 3; c++)
                a->env_ring[c][a->ring_pos] = a->env_delay[c][i];
            a->ring_pos = (a->ring_pos + 1) % AAD_RING;
            if (a->ring_count < AAD_RING)
                a->ring_count++;
        }
    }
    memmove(a->eeg_hist, a->eeg_hist[SEP_STEP], (AAD_LAGS - 1) * sizeof(a->eeg_hist[0]));
    for (int c = 0; c < 3; c++)
        memmove(a->env_delay[c], a->env_delay[c] + SEP_STEP, (AAD_LAGS - 1) * sizeof(double));

    if (a->ring_count < AAD_MIN_CORR_FRAMES) {
        a->rho[0] = a->rho[1] = a->rho[2] = 0.0;
        return;
    }
    double best = -2.0, weight[3], total = 0.0;
    for (int c = 0; c < 3; c++) {
        a->rho[c] = pearson(a->hat_ring, a->env_ring[c], a->ring_count);
        if (a->rho[c] > best)
            best = a->rho[c];
    }
    for (int c = 0; c < 3; c++) {
        weight[c] = exp(AAD_BETA_TEMP * (a->rho[c] - best));
        total += weight[c];
    }
    for (int c = 0; c < 3; c++) {
        a->prob[c] = AAD_ALPHA_BLK * a->prob[c] + (1.0 - AAD_ALPHA_BLK) * (weight[c] / total);
        a->gain[c] = AAD_MIN_GAIN + (1.0 - AAD_MIN_GAIN) * a->prob[c];
    }
}

/* ============================================================================
 * PHƯƠNG ÁN A1: RSAN Tuần tự 3 lượt trên [3, 128, 32] -> [1, 128, 32]
 * ============================================================================ */
static uint8_t rsan_quantize(const sep_rsan_t *s, float value)
{
    float q = (value - s->q_min) / s->q_scale + 0.5f;
    if (q <= 0.0f)
        return 0;
    if (q >= 255.0f)
        return 255;
    return (uint8_t)q;
}

void sep_rsan_init(sep_rsan_t *s, float q_min, float q_max, int profile_feedback)
{
    s->q_min = q_min;
    s->q_scale = (q_max - q_min) / 255.0f;
    s->profile_feedback = profile_feedback;
    s->q_zero = rsan_quantize(s, 0.0f);
    for (int v = 0; v < 256; v++) {
        s->feature_lut[v] = clamp01((float)v * s->q_scale + q_min);
    }
    sep_rsan_reset(s);
}

void sep_rsan_reset(sep_rsan_t *s)
{
    memset(s->prev_mask, s->q_zero, sizeof(s->prev_mask));
    memset(s->profile, 0, sizeof(s->profile));
    memset(s->profile_ready, 0, sizeof(s->profile_ready));
    memset(s->block_masks, 0, sizeof(s->block_masks));
    sep_rsan_begin_block(s);
}

void sep_rsan_begin_block(sep_rsan_t *s)
{
    for (int i = 0; i < SEP_PLANE; i++)
        s->residual[i] = 1.0f;
}

void sep_rsan_pack_iter(const sep_rsan_t *s, const uint8_t *mix_u8, int spk_idx, uint8_t *kpu_in)
{
    uint8_t *res_plane = kpu_in + SEP_PLANE;
    uint8_t *cond_plane = kpu_in + 2 * SEP_PLANE;

    memcpy(kpu_in, mix_u8, SEP_PLANE);
    for (int i = 0; i < SEP_PLANE; i++)
        res_plane[i] = rsan_quantize(s, s->residual[i]);

    for (int f = 0; f < SEP_F; f++) {
        uint8_t *row = cond_plane + f * SEP_T;
        uint8_t right = s->profile_feedback ? rsan_quantize(s, s->profile[spk_idx][f]) : s->q_zero;
        memcpy(row, &s->prev_mask[spk_idx][f * SEP_HIST], SEP_HIST);
        memset(row + SEP_HIST, right, SEP_STEP);
    }
}

void sep_rsan_accept_iter(sep_rsan_t *s, int spk_idx, const float *kpu_out_1ch)
{
    float *dst = s->block_masks + spk_idx * SEP_PLANE;
    for (int i = 0; i < SEP_PLANE; i++) {
        float m = clamp01(kpu_out_1ch[i]);
        dst[i] = m;
        if (spk_idx < 2)
            s->residual[i] = clamp01(s->residual[i] - m);
    }
}

void sep_rsan_finish_block(sep_rsan_t *s, const uint8_t *mix_u8)
{
    float energy[3] = {0.0f, 0.0f, 0.0f};
    float current[3][SEP_F];

    for (int c = 0; c < 3; c++) {
        const float *plane = s->block_masks + c * SEP_PLANE;
        for (int f = 0; f < SEP_F; f++) {
            const float *out_row = plane + f * SEP_T + SEP_HIST;
            const uint8_t *mix_row = mix_u8 + f * SEP_T + SEP_HIST;
            float row_sum = 0.0f;
            for (int t = 0; t < SEP_STEP; t++) {
                float mask = clamp01(out_row[t]);
                row_sum += mask * s->feature_lut[mix_row[t]];
                s->prev_mask[c][f * SEP_HIST + t] = rsan_quantize(s, mask);
            }
            energy[c] += row_sum;
            current[c][f] = row_sum / (float)SEP_STEP;
        }
        energy[c] /= (float)(SEP_F * SEP_STEP);
    }
    if (!s->profile_feedback)
        return;

    float strongest = energy[0];
    if (energy[1] > strongest)
        strongest = energy[1];
    if (energy[2] > strongest)
        strongest = energy[2];

    for (int c = 0; c < 3; c++) {
        if (energy[c] < SEP_PROFILE_ENERGY_RATIO * strongest || energy[c] <= SEP_PROFILE_ENERGY_FLOOR)
            continue;
        if (s->profile_ready[c]) {
            for (int f = 0; f < SEP_F; f++)
                s->profile[c][f] = (1.0f - SEP_PROFILE_EMA) * s->profile[c][f] + SEP_PROFILE_EMA * current[c][f];
        } else {
            memcpy(s->profile[c], current[c], sizeof(current[c]));
            s->profile_ready[c] = 1;
        }
    }
}

/* ============================================================================
 * PHƯƠNG ÁN A2: Hybrid C FPU Causal Subband Attention + GRU tại cổ chai 16x4
 * ============================================================================ */
static void layernorm_1d(const float *x, const float *w, const float *b, int dim, float *out)
{
    double sum = 0.0;
    for (int i = 0; i < dim; i++)
        sum += (double)x[i];
    float mean = (float)(sum / (double)dim);

    double var_sum = 0.0;
    for (int i = 0; i < dim; i++) {
        double d = (double)x[i] - (double)mean;
        var_sum += d * d;
    }
    float inv_std = 1.0f / sqrtf((float)(var_sum / (double)dim) + 1e-5f);
    for (int i = 0; i < dim; i++)
        out[i] = ((x[i] - mean) * inv_std) * w[i] + b[i];
}

static void linear_1d(const float *x, const float *w, const float *b, int in_dim, int out_dim, float *out)
{
    for (int o = 0; o < out_dim; o++) {
        const float *w_row = w + o * in_dim;
        float acc = b[o];
        for (int i = 0; i < in_dim; i++)
            acc += w_row[i] * x[i];
        out[o] = acc;
    }
}

static float fast_sigmoid(float x)
{
    if (x >= 0.0f) {
        float e = expf(-x);
        return 1.0f / (1.0f + e);
    } else {
        float e = expf(x);
        return e / (1.0f + e);
    }
}

void sep_hybrid_reset(sep_hybrid_state_t *st)
{
    memset(st->h_state, 0, sizeof(st->h_state));
}

void sep_hybrid_step(sep_hybrid_state_t *st, const sep_hybrid_weights_t *w,
                     const float *z_enc, float *guidance_out)
{
    float proj_ctx[HYB_D];
    const float scale = 1.0f / sqrtf((float)HYB_HDIM);

    /* Bước 1: Intra-Frame 4-Head Self-Attention dọc 16 dải tần cho từng cột thời gian t = 0..3 */
    for (int t = 0; t < HYB_T; t++) {
        for (int f = 0; f < HYB_F; f++) {
            float x_ft[HYB_D];
            for (int d = 0; d < HYB_D; d++)
                x_ft[d] = z_enc[(d * HYB_F + f) * HYB_T + t];
            memcpy(st->u[t][f], x_ft, sizeof(x_ft));
            layernorm_1d(x_ft, w->ln_freq_w, w->ln_freq_b, HYB_D, st->x_ln[f]);
            linear_1d(st->x_ln[f], w->q_w, w->q_b, HYB_D, HYB_D, st->q[f]);
            linear_1d(st->x_ln[f], w->k_w, w->k_b, HYB_D, HYB_D, st->k[f]);
            linear_1d(st->x_ln[f], w->v_w, w->v_b, HYB_D, HYB_D, st->v[f]);
        }

        memset(st->ctx, 0, sizeof(st->ctx));
        for (int hd = 0; hd < HYB_HEADS; hd++) {
            int off = hd * HYB_HDIM;
            for (int fi = 0; fi < HYB_F; fi++) {
                float scores[HYB_F];
                float max_s = -1e30f;
                for (int fj = 0; fj < HYB_F; fj++) {
                    float dot = 0.0f;
                    for (int m = 0; m < HYB_HDIM; m++)
                        dot += st->q[fi][off + m] * st->k[fj][off + m];
                    scores[fj] = dot * scale;
                    if (scores[fj] > max_s)
                        max_s = scores[fj];
                }
                float denom = 0.0f;
                for (int fj = 0; fj < HYB_F; fj++) {
                    scores[fj] = expf(scores[fj] - max_s);
                    denom += scores[fj];
                }
                float inv_d = 1.0f / denom;
                for (int fj = 0; fj < HYB_F; fj++) {
                    float a_ij = scores[fj] * inv_d;
                    for (int m = 0; m < HYB_HDIM; m++)
                        st->ctx[fi][off + m] += a_ij * st->v[fj][off + m];
                }
            }
        }

        for (int f = 0; f < HYB_F; f++) {
            linear_1d(st->ctx[f], w->o_w, w->o_b, HYB_D, HYB_D, proj_ctx);
            for (int d = 0; d < HYB_D; d++)
                st->u[t][f][d] += proj_ctx[d];
        }
    }

    /* Bước 2: Continuous-State Causal GRU dọc t = 0..3; lưu h_state tại t = 1 */
    float h[HYB_GRU];
    float h_saved[HYB_GRU];
    memcpy(h, st->h_state, sizeof(h));
    memcpy(h_saved, st->h_state, sizeof(h_saved));

    for (int t = 0; t < HYB_T; t++) {
        float g_in[HYB_GRU];
        float gi[3 * HYB_GRU], gh[3 * HYB_GRU];

        layernorm_1d(&st->u[t][0][0], w->ln_time_w, w->ln_time_b, HYB_FLAT, st->u_ln);
        linear_1d(st->u_ln, w->time_in_w, w->time_in_b, HYB_FLAT, HYB_GRU, g_in);

        linear_1d(g_in, w->gru_w_ih, w->gru_b_ih, HYB_GRU, 3 * HYB_GRU, gi);
        linear_1d(h, w->gru_w_hh, w->gru_b_hh, HYB_GRU, 3 * HYB_GRU, gh);

        for (int i = 0; i < HYB_GRU; i++) {
            float r_gate = fast_sigmoid(gi[i] + gh[i]);
            float z_gate = fast_sigmoid(gi[HYB_GRU + i] + gh[HYB_GRU + i]);
            float n_cand = tanhf(gi[2 * HYB_GRU + i] + r_gate * gh[2 * HYB_GRU + i]);
            h[i] = (1.0f - z_gate) * n_cand + z_gate * h[i];
        }
        if (t == 1)
            memcpy(h_saved, h, sizeof(h));

        linear_1d(h, w->time_out_w, w->time_out_b, HYB_GRU, HYB_FLAT, st->u_exp);
        for (int f = 0; f < HYB_F; f++) {
            float v_ft[HYB_D];
            float g_ft[HYB_GUIDE];
            for (int d = 0; d < HYB_D; d++)
                v_ft[d] = st->u[t][f][d] + st->u_exp[f * HYB_D + d];
            linear_1d(v_ft, w->guide_w, w->guide_b, HYB_D, HYB_GUIDE, g_ft);
            for (int c = 0; c < HYB_GUIDE; c++)
                guidance_out[(c * HYB_F + f) * HYB_T + t] = fast_sigmoid(g_ft[c]);
        }
    }

    memcpy(st->h_state, h_saved, sizeof(h_saved));
}

void sep_hybrid_pack_decoder_input(const uint8_t *mix_u8, const float *guidance_3x16x4,
                                   int dec_in_ch,
                                   float mix_q_min, float mix_q_max,
                                   float dec_q_min, float dec_q_max, uint8_t *dec_kpu_in)
{
    float mix_scale = (mix_q_max - mix_q_min) / 255.0f;
    float dec_scale = (dec_q_max - dec_q_min) / 255.0f;
    if (dec_in_ch == 4) {
        /* Kênh 0 = Mix_norm đầy đủ 128 bin; Kênh 1..3 = Guide_0..2 nội suy 8x8 độc lập */
        uint8_t *mix_plane = dec_kpu_in;
        for (int i = 0; i < SEP_PLANE; i++) {
            float mix_val = clamp01((float)mix_u8[i] * mix_scale + mix_q_min);
            float q = (mix_val - dec_q_min) / dec_scale + 0.5f;
            mix_plane[i] = q <= 0.0f ? 0 : (q >= 255.0f ? 255 : (uint8_t)q);
        }
        for (int c = 0; c < HYB_GUIDE; c++) {
            uint8_t *plane = dec_kpu_in + (c + 1) * SEP_PLANE;
            for (int f = 0; f < SEP_F; f++) {
                int f_sub = f >> 3;
                uint8_t *row = plane + f * SEP_T;
                for (int t = 0; t < SEP_T; t++) {
                    int t_sub = t >> 3;
                    float g_val = clamp01(guidance_3x16x4[(c * HYB_F + f_sub) * HYB_T + t_sub]);
                    float q = (g_val - dec_q_min) / dec_scale + 0.5f;
                    row[t] = q <= 0.0f ? 0 : (q >= 255.0f ? 255 : (uint8_t)q);
                }
            }
        }
        return;
    }
    for (int c = 0; c < HYB_GUIDE; c++) {
        uint8_t *plane = dec_kpu_in + c * SEP_PLANE;
        for (int f = 0; f < SEP_F; f++) {
            int f_sub = f >> 3;
            uint8_t *row = plane + f * SEP_T;
            const uint8_t *mix_row = mix_u8 + f * SEP_T;
            for (int t = 0; t < SEP_T; t++) {
                int t_sub = t >> 3;
                float mix_val = clamp01((float)mix_row[t] * mix_scale + mix_q_min);
                float g_val = clamp01(guidance_3x16x4[(c * HYB_F + f_sub) * HYB_T + t_sub]);
                float blended = 0.5f * mix_val + 0.5f * g_val;
                float q = (blended - dec_q_min) / dec_scale + 0.5f;
                row[t] = q <= 0.0f ? 0 : (q >= 255.0f ? 255 : (uint8_t)q);
            }
        }
    }
}

void sep_css_pack_input(const uint8_t *mix_u8, int win_t,
                        float mix_q_min, float mix_q_max,
                        float kpu_q_min, float kpu_q_max, uint8_t *kpu_in_3ch)
{
    const int plane = SEP_F * win_t;
    const float mix_scale = (mix_q_max - mix_q_min) / 255.0f;
    const float kpu_scale = (kpu_q_max - kpu_q_min) / 255.0f;
    uint8_t *p0 = kpu_in_3ch;
    uint8_t *p1 = kpu_in_3ch + plane;
    uint8_t *p2 = kpu_in_3ch + 2 * plane;

    for (int i = 0; i < plane; i++) {
        float c0 = clamp01((float)mix_u8[i] * mix_scale + mix_q_min);
        float c1 = clamp01(sqrtf(c0 + 1e-8f));
        float c2 = clamp01(c0 * c0);
        float q0 = (c0 - kpu_q_min) / kpu_scale + 0.5f;
        float q1 = (c1 - kpu_q_min) / kpu_scale + 0.5f;
        float q2 = (c2 - kpu_q_min) / kpu_scale + 0.5f;
        p0[i] = q0 <= 0.0f ? 0 : (q0 >= 255.0f ? 255 : (uint8_t)q0);
        p1[i] = q1 <= 0.0f ? 0 : (q1 >= 255.0f ? 255 : (uint8_t)q1);
        p2[i] = q2 <= 0.0f ? 0 : (q2 >= 255.0f ? 255 : (uint8_t)q2);
    }
}

/* ============================================================================
 * PHƯƠNG ÁN A3: Trellis Viterbi 6 trạng thái + Cổng ưu thế cho cửa sổ CSS
 * ============================================================================ */
static const int PERMS_S3[6][3] = {
    {0, 1, 2}, {0, 2, 1}, {1, 0, 2},
    {1, 2, 0}, {2, 0, 1}, {2, 1, 0},
};

static float cos_vec_f32(const float *a, const float *b, int n)
{
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    if (na < 1e-16 || nb < 1e-16)
        return 0.0f;
    return (float)(dot / sqrt(na * nb));
}

void sep_viterbi_init(sep_viterbi_lock_t *v, int win_t, int step,
                      float dominance_ratio, float ema_alpha, float overlap_weight)
{
    v->win_t = win_t;
    v->step = step;
    v->hist = win_t - step;
    v->dominance_ratio = dominance_ratio;
    v->ema_alpha = ema_alpha;
    v->overlap_weight = overlap_weight;
    sep_viterbi_reset(v);
}

void sep_viterbi_reset(sep_viterbi_lock_t *v)
{
    v->block_idx = 0;
    v->locked = 0;
    for (int q = 0; q < 6; q++)
        v->dp[q] = -1e9f;
    memset(v->anchors, 0, sizeof(v->anchors));
    memset(v->anchor_ready, 0, sizeof(v->anchor_ready));
    memset(v->prev_ov_raw, 0, sizeof(v->prev_ov_raw));
}

int sep_viterbi_step(sep_viterbi_lock_t *v, const float *raw_masks_3ch,
                     const float *mix_mag_win, float *aligned_new_out)
{
    const int win_t = v->win_t;
    const int hist = v->hist;
    const int step = v->step;
    const int plane = SEP_F * win_t;
    const int ov_elems = VIT_BINS * hist;

    float cur_prof_raw[3][VIT_BINS];
    float cur_en_raw[3] = {0.0f, 0.0f, 0.0f};
    float centroids[3] = {0.0f, 0.0f, 0.0f};

    for (int rc = 0; rc < 3; rc++) {
        const float *m_plane = raw_masks_3ch + rc * plane;
        double weighted_f = 0.0, sum_mag = 1e-8;
        for (int b = 0; b < VIT_BINS; b++) {
            int f = b + 5;
            const float *m_row = m_plane + f * win_t + hist;
            const float *mag_row = mix_mag_win + f * win_t + hist;
            float acc = 0.0f;
            for (int t = 0; t < step; t++) {
                float tf = m_row[t] * mag_row[t];
                acc += tf;
                cur_en_raw[rc] += tf * tf;
            }
            cur_prof_raw[rc][b] = acc / (float)step;
            weighted_f += (double)acc * (double)f;
            sum_mag += (double)acc;
        }
        centroids[rc] = (float)(weighted_f / sum_mag);
    }

    float total_en = cur_en_raw[0] + cur_en_raw[1] + cur_en_raw[2];
    int chosen_q = 0;
    if (!v->locked) {
        if (total_en > 1e-7f) {
            /* Khóa đối xứng toàn cục tại khối ĐẦU TIÊN có tiếng nói thật */
            int order[3] = {0, 1, 2};
            for (int i = 0; i < 2; i++) {
                for (int j = i + 1; j < 3; j++) {
                    if (centroids[order[j]] < centroids[order[i]]) {
                        int tmp = order[i];
                        order[i] = order[j];
                        order[j] = tmp;
                    }
                }
            }
            for (int q = 0; q < 6; q++) {
                if (PERMS_S3[q][0] == order[0] && PERMS_S3[q][1] == order[1] && PERMS_S3[q][2] == order[2]) {
                    chosen_q = q;
                    break;
                }
            }
            for (int q = 0; q < 6; q++)
                v->dp[q] = -1e9f;
            v->dp[chosen_q] = 0.0f;
            v->locked = 1;
            for (int s = 0; s < 3; s++) {
                int rc = PERMS_S3[chosen_q][s];
                float o1 = cur_en_raw[(rc + 1) % 3], o2 = cur_en_raw[(rc + 2) % 3];
                float o_max = o1 > o2 ? o1 : o2;
                if (o_max < 1e-12f)
                    o_max = 1e-12f;
                if (cur_en_raw[rc] > 1e-7f && cur_en_raw[rc] >= v->dominance_ratio * o_max) {
                    memcpy(v->anchors[chosen_q][s], cur_prof_raw[rc], sizeof(cur_prof_raw[rc]));
                    v->anchor_ready[chosen_q][s] = 1;
                }
            }
        }
    } else {
        for (int rc = 0; rc < 3; rc++) {
            const float *m_plane = raw_masks_3ch + rc * plane;
            for (int b = 0; b < VIT_BINS; b++) {
                int f = b + 5;
                const float *m_row = m_plane + f * win_t;
                const float *mag_row = mix_mag_win + f * win_t;
                float *dst = &v->cur_ov_raw[rc][b * hist];
                for (int t = 0; t < hist; t++)
                    dst[t] = m_row[t] * mag_row[t];
            }
        }

        float ov_mat[3][3];
        for (int rp = 0; rp < 3; rp++)
            for (int rc = 0; rc < 3; rc++)
                ov_mat[rp][rc] = cos_vec_f32(v->prev_ov_raw[rp], v->cur_ov_raw[rc], ov_elems);

        float new_dp[6];
        uint8_t next_ready[6][3];
        float anc_w = 1.0f - v->overlap_weight;

        for (int q_cur = 0; q_cur < 6; q_cur++) {
            float best_score = -1e18f;
            int best_prev = 0;
            for (int q_prev = 0; q_prev < 6; q_prev++) {
                if (v->dp[q_prev] <= -1e8f)
                    continue;
                float step_sim = 0.0f;
                for (int s = 0; s < 3; s++) {
                    int rp = PERMS_S3[q_prev][s];
                    int rc = PERMS_S3[q_cur][s];
                    float s_ov = ov_mat[rp][rc];
                    if (v->anchor_ready[q_prev][s]) {
                        float s_anc = cos_vec_f32(v->anchors[q_prev][s], cur_prof_raw[rc], VIT_BINS);
                        step_sim += v->overlap_weight * s_ov + anc_w * s_anc;
                    } else {
                        step_sim += s_ov;
                    }
                }
                float stay_tiebreak = (q_cur == q_prev) ? 1e-4f : 0.0f;
                float cand = v->dp[q_prev] + step_sim / 3.0f + stay_tiebreak;
                if (cand > best_score) {
                    best_score = cand;
                    best_prev = q_prev;
                }
            }
            new_dp[q_cur] = best_score;
            memcpy(v->next_anchors[q_cur], v->anchors[best_prev], sizeof(v->next_anchors[q_cur]));
            memcpy(next_ready[q_cur], v->anchor_ready[best_prev], sizeof(next_ready[q_cur]));

            for (int s = 0; s < 3; s++) {
                int rc = PERMS_S3[q_cur][s];
                float o1 = cur_en_raw[(rc + 1) % 3], o2 = cur_en_raw[(rc + 2) % 3];
                float o_max = o1 > o2 ? o1 : o2;
                if (o_max < 1e-12f)
                    o_max = 1e-12f;
                if (cur_en_raw[rc] > 1e-7f && cur_en_raw[rc] >= v->dominance_ratio * o_max) {
                    if (next_ready[q_cur][s]) {
                        for (int b = 0; b < VIT_BINS; b++)
                            v->next_anchors[q_cur][s][b] = (1.0f - v->ema_alpha) * v->next_anchors[q_cur][s][b]
                                                           + v->ema_alpha * cur_prof_raw[rc][b];
                    } else {
                        memcpy(v->next_anchors[q_cur][s], cur_prof_raw[rc], sizeof(cur_prof_raw[rc]));
                        next_ready[q_cur][s] = 1;
                    }
                }
            }
        }

        memcpy(v->dp, new_dp, sizeof(new_dp));
        memcpy(v->anchors, v->next_anchors, sizeof(v->anchors));
        memcpy(v->anchor_ready, next_ready, sizeof(v->anchor_ready));

        chosen_q = 0;
        for (int q = 1; q < 6; q++) {
            if (v->dp[q] > v->dp[chosen_q])
                chosen_q = q;
        }
    }

    /* Lưu vùng chồng lấp [step : win_t] của khối hiện tại cho bước kế tiếp */
    for (int rc = 0; rc < 3; rc++) {
        const float *m_plane = raw_masks_3ch + rc * plane;
        for (int b = 0; b < VIT_BINS; b++) {
            int f = b + 5;
            const float *m_row = m_plane + f * win_t + step;
            const float *mag_row = mix_mag_win + f * win_t + step;
            float *dst = &v->prev_ov_raw[rc][b * hist];
            for (int t = 0; t < hist; t++)
                dst[t] = m_row[t] * mag_row[t];
        }
    }

    if (aligned_new_out != NULL) {
        for (int s = 0; s < 3; s++) {
            int rc = PERMS_S3[chosen_q][s];
            const float *src_plane = raw_masks_3ch + rc * plane;
            float *dst_plane = aligned_new_out + s * (SEP_F * step);
            for (int f = 0; f < SEP_F; f++)
                memcpy(dst_plane + f * step, src_plane + f * win_t + hist, (size_t)step * sizeof(float));
        }
    }

    v->block_idx++;
    return chosen_q;
}
