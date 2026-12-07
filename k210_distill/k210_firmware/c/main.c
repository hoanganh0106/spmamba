/*
 * Firmware C cho K210 (kendryte-standalone-sdk): tách âm trên KPU + giải mã AAD trên CPU.
 * Hỗ trợ 4 chế độ biên dịch qua cờ `-DSEP_FW_MODE=...` (mặc định `0` giữ nguyên giao thức cũ):
 *   0 (`ar_rgb`): AR-RGB đơn `.kmodel` `[3, 128, 32] -> [3, 128, 32]` (`B32AR` / `B32AR_AAD`)
 *   1 (`opt_a1`): Phương án A1 RSAN tuần tự 3 lượt `[3, 128, 32] -> [1, 128, 32]` (`B32AR` / `B32AR_AAD`)
 *   2 (`opt_a2`): Phương án A2 Hybrid Encoder `.kmodel` + C FPU Attn/GRU `16x4` + Decoder `.kmodel`
 *   3 (`opt_a3`): Phương án A3 CSS cửa sổ rộng `T=64` `[3, 128, 64] -> [3, 128, 64]` + Viterbi 6 trạng thái (`B64CSS` / `B64CSS_AAD`)
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dmac.h"
#include "fpioa.h"
#include "kpu.h"
#include "sleep.h"
#include "sysctl.h"
#include "uarths.h"

#include "sep_core.h"

#ifndef SEP_FW_MODE
#define SEP_FW_MODE 0
#endif

extern const uint8_t kmodel_data[];
#if SEP_FW_MODE == 2
extern const uint8_t kmodel_dec_data[];
extern const uint8_t g_hybrid_weights_bytes[];
#endif

#define DEFAULT_MIX_CLIP_MAX 2.6f
#if SEP_FW_MODE == 0
#define DEFAULT_Q_MIN 0.0f
#define DEFAULT_Q_MAX 2.534438133239746f /* compiler_quant.json của k210_u2stream_ar_rgb_ep17 */
#define KPU_DMA_BUF_BYTES SEP_IN_BYTES
#define PAYLOAD_MIX_BYTES SEP_PLANE
#elif SEP_FW_MODE == 1
#define DEFAULT_Q_MIN 0.0f
#define DEFAULT_Q_MAX 1.0f
#define KPU_DMA_BUF_BYTES SEP_IN_BYTES
#define PAYLOAD_MIX_BYTES SEP_PLANE
#elif SEP_FW_MODE == 2
#define DEFAULT_Q_MIN 0.0f
#define DEFAULT_Q_MAX 1.0f
#define KPU_DMA_BUF_BYTES (HYB_DEC_IN_CH * SEP_PLANE)
#define PAYLOAD_MIX_BYTES SEP_PLANE
#elif SEP_FW_MODE == 3
#define CSS_T 64
#define CSS_PLANE (SEP_F * CSS_T)
#define DEFAULT_Q_MIN 0.0f
#define DEFAULT_Q_MAX 1.0f
#define KPU_DMA_BUF_BYTES (3 * CSS_PLANE)
#define PAYLOAD_MIX_BYTES CSS_PLANE
#else
#error "Unsupported SEP_FW_MODE"
#endif

static kpu_model_context_t g_task;
#if SEP_FW_MODE == 2
static kpu_model_context_t g_task_dec;
static sep_hybrid_state_t g_hyb_state;
static float g_dec_q_min = 0.0f;
static float g_dec_q_max = 1.0f;
static float g_z_buf[HYB_D * HYB_F * HYB_T];
static float g_guide_buf[HYB_GUIDE * HYB_F * HYB_T];
static float g_dec_out_copy[SEP_OUT_VALUES];
#elif SEP_FW_MODE == 1
static sep_rsan_t g_rsan;
#elif SEP_FW_MODE == 3
static sep_viterbi_lock_t g_viterbi;
static float g_kpu_q_min = 0.0f;
static float g_kpu_q_max = 1.0f;
static float g_css_masks[3 * CSS_PLANE];
static float g_mix_mag_win[CSS_PLANE];
static float g_aligned_new[3 * SEP_F * SEP_STEP];
static float g_out32_compat[SEP_OUT_VALUES];
#endif

static volatile int g_ai_done;
static sep_feedback_t g_feedback;
static sep_aad_t g_aad;
static float g_q_min = DEFAULT_Q_MIN;
static float g_q_max = DEFAULT_Q_MAX;
static uint8_t g_kpu_in_storage[KPU_DMA_BUF_BYTES] __attribute__((aligned(128)));
/* DMA nạp đầu vào KPU đọc thẳng RAM; ghi qua vùng địa chỉ không cache (trừ 0x40000000)
 * để DMA không đọc phải dữ liệu cũ còn nằm trong cache. */
#define g_kpu_in ((uint8_t *)((uintptr_t)g_kpu_in_storage - 0x40000000))
static uint8_t g_mask_u8[SEP_OUT_VALUES];
static uint8_t g_payload[PAYLOAD_MIX_BYTES + SEP_STEP * AAD_CH * 4 + 3 * SEP_STEP * 4];
static uint32_t g_baud = 115200;

static void ai_done(void *ctx)
{
    (void)ctx;
    g_ai_done = 1;
}

static double elapsed_ms(uint64_t start_us)
{
    return (double)(sysctl_get_time_us() - start_us) / 1000.0;
}

static void send_text(const char *text)
{
    uarths_send_data((const uint8_t *)text, strlen(text));
}

static int read_exact(uint8_t *buf, size_t count, uint32_t timeout_ms)
{
    uint64_t start = sysctl_get_time_us();
    size_t got = 0;
    while (got < count) {
        int c = uarths_getc();
        if (c != EOF) {
            buf[got++] = (uint8_t)c;
        } else if (sysctl_get_time_us() - start > (uint64_t)timeout_ms * 1000ULL) {
            return -1;
        }
    }
    return 0;
}

static size_t read_line(char *line, size_t capacity)
{
    size_t len = 0;
    for (;;) {
        int c = uarths_getc();
        if (c == EOF)
            continue;
        if (c == '\n')
            break;
        /* Byte 0 xuất hiện trên đường thu khi board vừa reset; bỏ qua để lệnh đầu không hỏng. */
        if (c != '\r' && c != 0 && len + 1 < capacity)
            line[len++] = (char)c;
    }
    line[len] = '\0';
    return len;
}

static const float *run_kpu_ctx(kpu_model_context_t *task, size_t expected_floats, double *kpu_ms)
{
    float *out = NULL;
    size_t out_bytes = 0;
    uint64_t start = sysctl_get_time_us();
    g_ai_done = 0;
    if (kpu_run_kmodel(task, g_kpu_in, DMAC_CHANNEL5, ai_done, NULL) != 0)
        return NULL;
    while (!g_ai_done)
        ;
    if (kpu_get_output(task, 0, (uint8_t **)&out, &out_bytes) != 0)
        return NULL;
    *kpu_ms += elapsed_ms(start);
    return out_bytes == expected_floats * sizeof(float) ? out : NULL;
}

static void format_aad(char *text, size_t capacity)
{
    snprintf(text, capacity, "%.5f|%.5f|%.5f|%.5f|%.5f|%.5f|%.5f|%.5f|%.5f\n",
             g_aad.prob[0], g_aad.prob[1], g_aad.prob[2],
             g_aad.gain[0], g_aad.gain[1], g_aad.gain[2],
             g_aad.rho[0], g_aad.rho[1], g_aad.rho[2]);
}

/* Một khối bước 256 ms: đóng gói ảnh, chạy KPU (A0/A1/A2/A3), cập nhật trạng thái, tùy chọn giải mã AAD. */
static void run_block(const uint8_t *mix_u8, const uint8_t *eeg_bytes)
{
    char header[256], aad_text[160];
    float envs[3][SEP_STEP];
    float eeg[SEP_STEP * AAD_CH];
    double kpu_ms = 0.0, aad_ms = 0.0;
    int perm_idx = 0;
    const float *out_masks_3ch = NULL;
    const uint8_t *mix_tail_32 = mix_u8;
    uint64_t chip_start = sysctl_get_time_us();

#if SEP_FW_MODE == 0
    sep_pack_input(&g_feedback, mix_u8, g_kpu_in);
    out_masks_3ch = run_kpu_ctx(&g_task, SEP_OUT_VALUES, &kpu_ms);
    if (out_masks_3ch == NULL) {
        send_text("M_ERR|KPU\n");
        return;
    }
    float max_m = sep_quantize_masks(out_masks_3ch, g_mask_u8);
    sep_feedback_update(&g_feedback, mix_u8, out_masks_3ch);
#elif SEP_FW_MODE == 1
    sep_rsan_begin_block(&g_rsan);
    for (int spk = 0; spk < 3; spk++) {
        sep_rsan_pack_iter(&g_rsan, mix_u8, spk, g_kpu_in);
        const float *out_1ch = run_kpu_ctx(&g_task, SEP_PLANE, &kpu_ms);
        if (out_1ch == NULL) {
            send_text("M_ERR|KPU_RSAN\n");
            return;
        }
        sep_rsan_accept_iter(&g_rsan, spk, out_1ch);
    }
    sep_rsan_finish_block(&g_rsan, mix_u8);
    out_masks_3ch = g_rsan.block_masks;
    float max_m = sep_quantize_masks(out_masks_3ch, g_mask_u8);
#elif SEP_FW_MODE == 2
    memcpy(g_kpu_in, mix_u8, SEP_PLANE);
    const float *z_out = run_kpu_ctx(&g_task, HYB_D * HYB_F * HYB_T, &kpu_ms);
    if (z_out == NULL) {
        send_text("M_ERR|KPU_ENC\n");
        return;
    }
    memcpy(g_z_buf, z_out, sizeof(g_z_buf));
    sep_hybrid_step(&g_hyb_state, (const sep_hybrid_weights_t *)g_hybrid_weights_bytes, g_z_buf, g_guide_buf);
    sep_hybrid_pack_decoder_input(mix_u8, g_guide_buf, HYB_DEC_IN_CH,
                                  g_q_min, g_q_max, g_dec_q_min, g_dec_q_max, g_kpu_in);
    const float *dec_out = run_kpu_ctx(&g_task_dec, SEP_OUT_VALUES, &kpu_ms);
    if (dec_out == NULL) {
        send_text("M_ERR|KPU_DEC\n");
        return;
    }
    memcpy(g_dec_out_copy, dec_out, sizeof(g_dec_out_copy));
    sep_clamp01_inplace(g_dec_out_copy, SEP_OUT_VALUES);
    out_masks_3ch = g_dec_out_copy;
    float max_m = sep_quantize_masks(out_masks_3ch, g_mask_u8);
#elif SEP_FW_MODE == 3
    sep_css_pack_input(mix_u8, CSS_T, g_q_min, g_q_max, g_kpu_q_min, g_kpu_q_max, g_kpu_in);
    const float *css_out = run_kpu_ctx(&g_task, 3 * CSS_PLANE, &kpu_ms);
    if (css_out == NULL) {
        send_text("M_ERR|KPU_CSS\n");
        return;
    }
    memcpy(g_css_masks, css_out, sizeof(g_css_masks));
    sep_clamp01_inplace(g_css_masks, 3 * CSS_PLANE);
    {
        float mix_scale = (g_q_max - g_q_min) / 255.0f;
        for (int i = 0; i < CSS_PLANE; i++) {
            float mn = (float)mix_u8[i] * mix_scale + g_q_min;
            if (mn < 0.0f)
                mn = 0.0f;
            if (mn > 1.0f)
                mn = 1.0f;
            float mag = expf(mn * DEFAULT_MIX_CLIP_MAX) - 1.0f;
            g_mix_mag_win[i] = mag > 0.0f ? mag : 0.0f;
        }
    }
    perm_idx = sep_viterbi_step(&g_viterbi, g_css_masks, g_mix_mag_win, g_aligned_new);
    memset(g_out32_compat, 0, sizeof(g_out32_compat));
    for (int c = 0; c < 3; c++) {
        for (int f = 0; f < SEP_F; f++) {
            memcpy(&g_out32_compat[c * SEP_PLANE + f * SEP_T + SEP_HIST],
                   &g_aligned_new[c * (SEP_F * SEP_STEP) + f * SEP_STEP],
                   SEP_STEP * sizeof(float));
        }
    }
    /* Trích 32 khung cuối của mix_u8 [128, 64] sang bố cục [128, 32] cho sep_extract_envelopes */
    static uint8_t mix_tail_buf[SEP_PLANE];
    for (int f = 0; f < SEP_F; f++)
        memcpy(&mix_tail_buf[f * SEP_T], &mix_u8[f * CSS_T + (CSS_T - SEP_T)], SEP_T);
    mix_tail_32 = mix_tail_buf;
    out_masks_3ch = g_out32_compat;
    float max_m = sep_quantize_masks(out_masks_3ch, g_mask_u8);
#endif

    if (eeg_bytes != NULL) {
        uint64_t aad_start = sysctl_get_time_us();
        memcpy(eeg, eeg_bytes, sizeof(eeg));
        sep_extract_envelopes(&g_feedback, mix_tail_32, out_masks_3ch, envs);
        sep_aad_step(&g_aad, eeg, (const float (*)[SEP_STEP])envs);
        aad_ms = elapsed_ms(aad_start);
        format_aad(aad_text, sizeof(aad_text));
        snprintf(header, sizeof(header), "R32AAD|%.6f|%.2f|%.2f|%.2f|%d|%s",
                 max_m, kpu_ms, aad_ms, elapsed_ms(chip_start), perm_idx, aad_text);
    } else {
        snprintf(header, sizeof(header), "R32|%.6f|%.2f|%.2f|%d\n",
                 max_m, kpu_ms, elapsed_ms(chip_start), perm_idx);
    }
    send_text(header);
    uarths_send_data(g_mask_u8, sizeof(g_mask_u8));
}

static void reset_mode_state(void)
{
#if SEP_FW_MODE == 0
    sep_feedback_reset(&g_feedback);
#elif SEP_FW_MODE == 1
    sep_rsan_reset(&g_rsan);
#elif SEP_FW_MODE == 2
    sep_hybrid_reset(&g_hyb_state);
#elif SEP_FW_MODE == 3
    sep_viterbi_reset(&g_viterbi);
#endif
}

static const char *fw_mode_tag(void)
{
#if SEP_FW_MODE == 0
    return "C_AR_RGB_AAD";
#elif SEP_FW_MODE == 1
    return "C_OPTA1_RSAN_AAD";
#elif SEP_FW_MODE == 2
    return "C_OPTA2_HYBGRU_AAD";
#elif SEP_FW_MODE == 3
    return "C_OPTA3_CSST64_AAD";
#endif
}

static void handle_line(char *line)
{
    char text[200];
    if (strcmp(line, "PING") == 0) {
        int prof = 0;
#if SEP_FW_MODE == 0
        prof = g_feedback.profile_feedback;
#elif SEP_FW_MODE == 1
        prof = g_rsan.profile_feedback;
#endif
        snprintf(text, sizeof(text), "PONG_K210|%s|%u|%d\n", fw_mode_tag(), g_baud, prof);
        send_text(text);
    } else if (strncmp(line, "QRANGE|", 7) == 0) {
        float q_min, q_max;
        if (sscanf(line + 7, "%f|%f", &q_min, &q_max) == 2 && q_max > q_min) {
            g_q_min = q_min;
            g_q_max = q_max;
#if SEP_FW_MODE == 0
            sep_feedback_init(&g_feedback, q_min, q_max, g_feedback.profile_feedback);
#elif SEP_FW_MODE == 1
            sep_rsan_init(&g_rsan, q_min, q_max, g_rsan.profile_feedback);
            sep_feedback_init(&g_feedback, q_min * DEFAULT_MIX_CLIP_MAX, q_max * DEFAULT_MIX_CLIP_MAX, 0);
#elif SEP_FW_MODE == 2
            sep_feedback_init(&g_feedback, q_min * DEFAULT_MIX_CLIP_MAX, q_max * DEFAULT_MIX_CLIP_MAX, 0);
            sep_hybrid_reset(&g_hyb_state);
#elif SEP_FW_MODE == 3
            g_kpu_q_min = q_min;
            g_kpu_q_max = q_max;
            sep_feedback_init(&g_feedback, q_min * DEFAULT_MIX_CLIP_MAX, q_max * DEFAULT_MIX_CLIP_MAX, 0);
            sep_viterbi_reset(&g_viterbi);
#endif
            snprintf(text, sizeof(text), "QRANGE_OK|%.6f|%.6f|%d\n", q_min, q_max, g_feedback.q_zero);
            send_text(text);
        } else {
            send_text("M_ERR|BAD_QRANGE\n");
        }
#if SEP_FW_MODE == 2
    } else if (strncmp(line, "QRANGE2|", 8) == 0) {
        float e_min, e_max, d_min, d_max;
        if (sscanf(line + 8, "%f|%f|%f|%f", &e_min, &e_max, &d_min, &d_max) == 4 && e_max > e_min && d_max > d_min) {
            g_q_min = e_min;
            g_q_max = e_max;
            g_dec_q_min = d_min;
            g_dec_q_max = d_max;
            sep_feedback_init(&g_feedback, e_min * DEFAULT_MIX_CLIP_MAX, e_max * DEFAULT_MIX_CLIP_MAX, 0);
            sep_hybrid_reset(&g_hyb_state);
            snprintf(text, sizeof(text), "QRANGE2_OK|%.6f|%.6f|%.6f|%.6f\n", e_min, e_max, d_min, d_max);
            send_text(text);
        } else {
            send_text("M_ERR|BAD_QRANGE2\n");
        }
#elif SEP_FW_MODE == 3
    } else if (strncmp(line, "QRANGE2|", 8) == 0) {
        float m_min, m_max, k_min, k_max;
        if (sscanf(line + 8, "%f|%f|%f|%f", &m_min, &m_max, &k_min, &k_max) == 4 && m_max > m_min && k_max > k_min) {
            g_q_min = m_min;
            g_q_max = m_max;
            g_kpu_q_min = k_min;
            g_kpu_q_max = k_max;
            sep_feedback_init(&g_feedback, m_min * DEFAULT_MIX_CLIP_MAX, m_max * DEFAULT_MIX_CLIP_MAX, 0);
            sep_viterbi_reset(&g_viterbi);
            snprintf(text, sizeof(text), "QRANGE2_OK|%.6f|%.6f|%.6f|%.6f\n", m_min, m_max, k_min, k_max);
            send_text(text);
        } else {
            send_text("M_ERR|BAD_QRANGE2\n");
        }
#endif
    } else if (strncmp(line, "PROFILE|", 8) == 0) {
        int en = line[8] == '1';
#if SEP_FW_MODE == 1
        g_rsan.profile_feedback = en;
        sep_rsan_reset(&g_rsan);
#else
        g_feedback.profile_feedback = en;
        reset_mode_state();
#endif
        send_text(en ? "PROFILE_OK|1\n" : "PROFILE_OK|0\n");
    } else if (strcmp(line, "RESET_LOCK") == 0) {
        reset_mode_state();
        send_text("LOCK_RESET_OK\n");
    } else if (strcmp(line, "AAD_RESET") == 0) {
        sep_aad_reset(&g_aad);
        send_text("AAD_RESET_OK\n");
    } else if (strcmp(line, "AAD_LOAD") == 0) {
        float weights[AAD_LAGS * AAD_CH];
        if (read_exact(g_payload, sizeof(weights), 2000) == 0) {
            memcpy(weights, g_payload, sizeof(weights));
            sep_aad_load(&g_aad, weights);
            send_text("AAD_LOAD_OK\n");
        } else {
            send_text("M_ERR|TIMEOUT_640\n");
        }
    } else if (strcmp(line, "AAD_CLEAN") == 0) {
        float eeg[SEP_STEP * AAD_CH];
        float envs[3][SEP_STEP];
        if (read_exact(g_payload, sizeof(eeg) + sizeof(envs), 2500) == 0) {
            uint64_t start = sysctl_get_time_us();
            memcpy(eeg, g_payload, sizeof(eeg));
            memcpy(envs, g_payload + sizeof(eeg), sizeof(envs));
            sep_aad_step(&g_aad, eeg, (const float (*)[SEP_STEP])envs);
            int used = snprintf(text, sizeof(text), "RAAD|%.2f|", elapsed_ms(start));
            format_aad(text + used, sizeof(text) - (size_t)used);
            send_text(text);
        } else {
            send_text("M_ERR|TIMEOUT_704\n");
        }
    } else if (strcmp(line, "B32AR") == 0 || strcmp(line, "B64CSS") == 0) {
        if (read_exact(g_payload, PAYLOAD_MIX_BYTES, 3500) == 0)
            run_block(g_payload, NULL);
        else
            send_text("M_ERR|TIMEOUT_MIX\n");
    } else if (strcmp(line, "B32AR_AAD") == 0 || strcmp(line, "B64CSS_AAD") == 0) {
        if (read_exact(g_payload, PAYLOAD_MIX_BYTES + SEP_STEP * AAD_CH * 4, 4000) == 0)
            run_block(g_payload, g_payload + PAYLOAD_MIX_BYTES);
        else
            send_text("M_ERR|TIMEOUT_MIX_AAD\n");
    } else if (strncmp(line, "BAUD|", 5) == 0) {
        uint32_t baud = (uint32_t)strtoul(line + 5, NULL, 10);
        if (baud == 115200 || baud == 230400 || baud == 460800 || baud == 500000 ||
            baud == 921600 || baud == 1000000) {
            send_text("BAUD_OK\n");
            usleep(40000);
            uarths_config(baud, UARTHS_STOP_1);
            g_baud = baud;
        } else {
            send_text("M_ERR|UNSUPPORTED_BAUD\n");
        }
    } else if (line[0] != '\0') {
        send_text("M_ERR|UNKNOWN_CMD\n");
    }
}

int main(void)
{
    char line[64];

    sysctl_pll_set_freq(SYSCTL_PLL0, 800000000UL);
    sysctl_pll_set_freq(SYSCTL_PLL1, 400000000UL);
    sysctl_clock_enable(SYSCTL_CLOCK_AI);
    /* SDK (nhánh develop) gán chân 4/5 của cổng USB-serial cho UART3 để chạy printf.
     * Giao thức này dùng UARTHS nên phải gán lại; từ đây printf không còn ra cổng USB. */
    fpioa_set_function(4, FUNC_UARTHS_RX);
    fpioa_set_function(5, FUNC_UARTHS_TX);
    uarths_config(115200, UARTHS_STOP_1);
    /* SDK không khởi tạo UARTHS nên bộ thu đang tắt; bật thu kiểu polling, không ngắt. */
    uarths->txctrl.txen = 1;
    uarths->rxctrl.rxen = 1;
    uarths->rxctrl.rxcnt = 0;
    uarths->ie.rxwm = 0;
    uarths->ie.txwm = 0;

    if (kpu_load_kmodel(&g_task, kmodel_data) != 0) {
        send_text("M_ERR|BAD_KMODEL\n");
        return 1;
    }
#if SEP_FW_MODE == 2
    if (kpu_load_kmodel(&g_task_dec, kmodel_dec_data) != 0) {
        send_text("M_ERR|BAD_KMODEL_DEC\n");
        return 1;
    }
#endif

#if SEP_FW_MODE == 0
    sep_feedback_init(&g_feedback, DEFAULT_Q_MIN, DEFAULT_Q_MAX, 0);
#elif SEP_FW_MODE == 1
    sep_rsan_init(&g_rsan, DEFAULT_Q_MIN, DEFAULT_Q_MAX, 1);
    sep_feedback_init(&g_feedback, DEFAULT_Q_MIN * DEFAULT_MIX_CLIP_MAX, DEFAULT_Q_MAX * DEFAULT_MIX_CLIP_MAX, 0);
#elif SEP_FW_MODE == 2
    sep_feedback_init(&g_feedback, DEFAULT_Q_MIN * DEFAULT_MIX_CLIP_MAX, DEFAULT_Q_MAX * DEFAULT_MIX_CLIP_MAX, 0);
    sep_hybrid_reset(&g_hyb_state);
#elif SEP_FW_MODE == 3
    sep_feedback_init(&g_feedback, DEFAULT_Q_MIN * DEFAULT_MIX_CLIP_MAX, DEFAULT_Q_MAX * DEFAULT_MIX_CLIP_MAX, 0);
    sep_viterbi_init(&g_viterbi, CSS_T, SEP_STEP, 2.0f, 0.15f, 0.75f);
#endif
    memset(&g_aad, 0, sizeof(g_aad));
    sep_aad_reset(&g_aad);
    {
        char ready_msg[128];
        int init_prof = (SEP_FW_MODE == 1) ? 1 : 0;
        snprintf(ready_msg, sizeof(ready_msg), "READY_PURE_K210|%s|115200|%d\n", fw_mode_tag(), init_prof);
        send_text(ready_msg);
    }

    for (;;) {
        read_line(line, sizeof(line));
        handle_line(line);
    }
    return 0;
}
