/*
 * Phần xử lý không phụ thuộc phần cứng của firmware tách âm K210 (C99 thuần, không gọi SDK).
 * Tách riêng để biên dịch và kiểm thử được trên PC (xem tests/test_sep_core.py).
 *
 * Hợp đồng dữ liệu khớp với k210_streaming/pipeline.py (FeedbackState):
 *   - Ảnh vào KPU: uint8 CHW [3, 128, 32], chỉ số = c*4096 + f*32 + t.
 *     Kênh 0 = đặc trưng hỗn hợp; kênh 1, 2 = phản hồi của kênh đầu ra 0 và 1.
 *     Nửa trái t < 16: mặt nạ của 16 khung trước. Nửa phải t >= 16: 0, hoặc hồ sơ giọng
 *     dài hạn của kênh đó khi profile_feedback = 1.
 *   - Đầu ra KPU: float CHW [3, 128, 32]; chỉ 16 khung sau (t >= 16) được dùng.
 *   - Lượng tử đầu vào: giá_trị = byte * q_scale + q_min (lấy từ compiler_quant.json).
 */
#ifndef SEP_CORE_H
#define SEP_CORE_H

#include <stdint.h>

#define SEP_F 128
#define SEP_T 32
#define SEP_HIST 16
#define SEP_STEP 16
#define SEP_PLANE (SEP_F * SEP_T)
#define SEP_IN_BYTES (3 * SEP_PLANE)
#define SEP_OUT_VALUES (3 * SEP_PLANE)

#define SEP_PROFILE_EMA 0.125f
#define SEP_PROFILE_ENERGY_RATIO 0.25f
#define SEP_PROFILE_ENERGY_FLOOR 0.002f

typedef struct {
    float q_min;
    float q_scale;
    uint8_t q_zero;
    int profile_feedback;
    float feature_lut[256];                 /* byte -> đặc trưng log1p(|X|) */
    float mag06_lut[256];                   /* byte -> |X|^0.6, dùng cho đường bao AAD */
    uint8_t prev_mask[2][SEP_F * SEP_HIST]; /* đã lượng tử bằng bộ lượng tử đầu vào */
    float profile[2][SEP_F];
    uint8_t profile_ready[2];
} sep_feedback_t;

void sep_feedback_init(sep_feedback_t *s, float q_min, float q_max, int profile_feedback);
void sep_feedback_reset(sep_feedback_t *s);
void sep_pack_input(const sep_feedback_t *s, const uint8_t *mix_u8, uint8_t *kpu_in);
void sep_feedback_update(sep_feedback_t *s, const uint8_t *mix_u8, const float *kpu_out);

/* Kẹp tại chỗ mảng mặt nạ đầu ra KPU về [0.0, 1.0] (khớp hợp đồng KPUClamp01 + export_mode). */
void sep_clamp01_inplace(float *buf, int count);

/* Chuẩn hóa 3 mặt nạ theo giá trị lớn nhất rồi ghi ra uint8 để gửi UART; trả về giá trị lớn nhất. */
float sep_quantize_masks(const float *kpu_out, uint8_t *mask_u8);

/* Đường bao luật mũ 0.6 của 16 khung mới cho 3 kênh (bin 5..127, bước 2). */
void sep_extract_envelopes(const sep_feedback_t *s, const uint8_t *mix_u8, const float *kpu_out,
                           float envs[3][SEP_STEP]);

#define AAD_CH 8
#define AAD_LAGS 20
#define AAD_HIST (AAD_LAGS - 1 + SEP_STEP)
#define AAD_RING 500
#define AAD_MIN_CORR_FRAMES 62

typedef struct {
    float w[AAD_LAGS * AAD_CH];
    double eeg_bq[AAD_CH][4];
    double env_bq[3][4];
    double eeg_hist[AAD_HIST][AAD_CH];
    double env_delay[3][AAD_HIST];
    double env_ring[3][AAD_RING];
    double hat_ring[AAD_RING];
    int seen;
    int ring_pos;
    int ring_count;
    double prob[3];
    double gain[3];
    double rho[3];
} sep_aad_t;

void sep_aad_reset(sep_aad_t *a);
void sep_aad_load(sep_aad_t *a, const float *w160);
/* eeg: 16 khung x 8 kênh (thô, 62.5 Hz); envs: 3 kênh x 16 khung. */
void sep_aad_step(sep_aad_t *a, const float *eeg, const float envs[3][SEP_STEP]);

/* ============================================================================
 * PHƯƠNG ÁN A1: RSAN Tuần tự 3 lượt trên 1 `.kmodel` [3, 128, 32] -> [1, 128, 32]
 * ============================================================================ */
typedef struct {
    float q_min;
    float q_scale;
    uint8_t q_zero;
    int profile_feedback;
    float feature_lut[256];
    uint8_t prev_mask[3][SEP_F * SEP_HIST];
    float profile[3][SEP_F];
    uint8_t profile_ready[3];
    float residual[SEP_PLANE];
    float block_masks[3 * SEP_PLANE];
} sep_rsan_t;

void sep_rsan_init(sep_rsan_t *s, float q_min, float q_max, int profile_feedback);
void sep_rsan_reset(sep_rsan_t *s);
void sep_rsan_begin_block(sep_rsan_t *s);
void sep_rsan_pack_iter(const sep_rsan_t *s, const uint8_t *mix_u8, int spk_idx, uint8_t *kpu_in);
void sep_rsan_accept_iter(sep_rsan_t *s, int spk_idx, const float *kpu_out_1ch);
void sep_rsan_finish_block(sep_rsan_t *s, const uint8_t *mix_u8);

/* ============================================================================
 * PHƯƠNG ÁN A2: Hybrid C FPU Causal Subband Attention + GRU tại cổ chai 16x4
 * ============================================================================ */
#define HYB_D 48
#define HYB_F 16
#define HYB_T 4
#define HYB_HEADS 4
#define HYB_HDIM 12
#define HYB_FLAT (HYB_F * HYB_D) /* 768 */
#define HYB_GRU 128
#define HYB_GUIDE 3
#define HYB_DEC_IN_CH 4

typedef struct {
    float ln_freq_w[HYB_D];
    float ln_freq_b[HYB_D];
    float q_w[HYB_D * HYB_D];
    float q_b[HYB_D];
    float k_w[HYB_D * HYB_D];
    float k_b[HYB_D];
    float v_w[HYB_D * HYB_D];
    float v_b[HYB_D];
    float o_w[HYB_D * HYB_D];
    float o_b[HYB_D];
    float ln_time_w[HYB_FLAT];
    float ln_time_b[HYB_FLAT];
    float time_in_w[HYB_GRU * HYB_FLAT];
    float time_in_b[HYB_GRU];
    float gru_w_ih[3 * HYB_GRU * HYB_GRU];
    float gru_b_ih[3 * HYB_GRU];
    float gru_w_hh[3 * HYB_GRU * HYB_GRU];
    float gru_b_hh[3 * HYB_GRU];
    float time_out_w[HYB_FLAT * HYB_GRU];
    float time_out_b[HYB_FLAT];
    float guide_w[HYB_GUIDE * HYB_D];
    float guide_b[HYB_GUIDE];
} sep_hybrid_weights_t;

typedef struct {
    float h_state[HYB_GRU];
    /* Vùng nhớ đệm đặt trong struct (.bss) để khung ngăn xếp < 4 KiB (dưới trần 32 KiB của K210) */
    float u[HYB_T][HYB_F][HYB_D];
    float x_ln[HYB_F][HYB_D];
    float q[HYB_F][HYB_D];
    float k[HYB_F][HYB_D];
    float v[HYB_F][HYB_D];
    float ctx[HYB_F][HYB_D];
    float u_ln[HYB_FLAT];
    float u_exp[HYB_FLAT];
} sep_hybrid_state_t;

void sep_hybrid_reset(sep_hybrid_state_t *st);
void sep_hybrid_step(sep_hybrid_state_t *st, const sep_hybrid_weights_t *w,
                     const float *z_enc, float *guidance_out);
void sep_hybrid_pack_decoder_input(const uint8_t *mix_u8, const float *guidance_3x16x4,
                                   int dec_in_ch,
                                   float mix_q_min, float mix_q_max,
                                   float dec_q_min, float dec_q_max, uint8_t *dec_kpu_in);

/* ============================================================================
 * PHƯƠNG ÁN A3: Cửa sổ mở rộng CSS (T <= 96) + Viterbi 6 trạng thái & Cổng ưu thế
 * ============================================================================ */
#define VIT_BINS 123 /* bins 5..127 */
#define VIT_MAX_HIST 80

typedef struct {
    int win_t;
    int hist;
    int step;
    int block_idx;
    uint8_t locked;
    float dominance_ratio;
    float ema_alpha;
    float overlap_weight;
    float dp[6];
    float anchors[6][3][VIT_BINS];
    float next_anchors[6][3][VIT_BINS];
    uint8_t anchor_ready[6][3];
    float prev_ov_raw[3][VIT_BINS * VIT_MAX_HIST];
    float cur_ov_raw[3][VIT_BINS * VIT_MAX_HIST];
} sep_viterbi_lock_t;

void sep_css_pack_input(const uint8_t *mix_u8, int win_t,
                        float mix_q_min, float mix_q_max,
                        float kpu_q_min, float kpu_q_max, uint8_t *kpu_in_3ch);
void sep_viterbi_init(sep_viterbi_lock_t *v, int win_t, int step,
                      float dominance_ratio, float ema_alpha, float overlap_weight);
void sep_viterbi_reset(sep_viterbi_lock_t *v);
int sep_viterbi_step(sep_viterbi_lock_t *v, const float *raw_masks_3ch,
                     const float *mix_mag_win, float *aligned_new_out);

#endif
