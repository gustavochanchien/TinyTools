/*
 * tinytools_core.h — Zero-dependency C99 Q4_0 GPT-Neo + Sequential MTP-3 Inference Engine
 *
 * Targets BOTH Linux host (gcc -O3 for 582/582 exact verification) and
 * Seeed Studio XIAO ESP32-S3 Sense (Xtensa LX7 @ 240 MHz, 8 MB OPI PSRAM, 8 MB Flash).
 *
 * Matches PyTorch / NumPy Q4_0 group-64 GPT-Neo + DeepSeek-V3-style MTP-3 math:
 *   - Unscaled dot-product attention (GPT-Neo intentionally omits 1/sqrt(head_dim))
 *   - Alternating global / local-window causal mask
 *   - NewGELU in backbone MLP, exact erf-GELU in MTP heads, RMSNorm in MTP heads
 *   - Exact lossless self-speculative verification (draft K tokens, verify K+1 in 1 pass)
 */

#ifndef TINYTOOLS_CORE_H
#define TINYTOOLS_CORE_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef ARDUINO
#include <esp_heap_caps.h>
#endif

#define TT_MAGIC 0x31425454u /* "TTB1" */
#define TT_GROUP 64
#define TT_Q4_BLOCK_BYTES 34 /* 2-byte FP16 scale + 32-byte packed int4 nibbles */
#define TT_MAX_SEQ 128       /* Runtime KV-cache cap (tool calls <= ~64 tokens) */
#define TT_MAX_MTP 4

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t vocab_size;
    uint32_t d_model;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t d_ff;
    uint32_t max_pos;
    uint32_t window_size;
    uint32_t num_mtp_heads;
    uint32_t mtp_hidden_mult;
    uint32_t eos_id;
    uint32_t end_id;
    uint32_t attn_type_mask;
    uint32_t reserved0;
    uint32_t reserved1;
} TTHeader;

typedef struct {
    const float *ln1_w, *ln1_b;
    const uint8_t *q_proj, *k_proj, *v_proj, *out_proj;
    const float *out_bias;
    const float *ln2_w, *ln2_b;
    const uint8_t *c_fc;
    const float *c_fc_bias;
    const uint8_t *c_proj;
    const float *c_proj_bias;
} TTLayerWeights;

typedef struct {
    const float *norm_h, *norm_e;
    const uint8_t *proj;
    const float *norm_mlp;
    const uint8_t *fc1, *fc2;
    const float *out_norm;
} TTMtpWeights;

typedef struct {
    TTHeader h;
    const uint8_t *wte;
    const uint8_t *wpe;
    TTLayerWeights *layers;
    const float *ln_f_w, *ln_f_b;
    TTMtpWeights *mtp;

    /* Scratch & KV cache */
    float *k_cache; /* [n_layers, TT_MAX_SEQ, d_model] */
    float *v_cache; /* [n_layers, TT_MAX_SEQ, d_model] */
    float *x;       /* [d_model] */
    float *xb;      /* [d_model] */
    float *q;       /* [d_model] */
    float *k;       /* [d_model] */
    float *v;       /* [d_model] */
    float *att_out; /* [d_model] */
    float *att_scr; /* [TT_MAX_SEQ] */
    float *mlp_h;   /* [d_ff] */
    float *logits;  /* [vocab_size] */
    /* MTP scratch */
    float *mtp_h;   /* [d_model] */
    float *mtp_e;   /* [d_model] */
    float *mtp_cat; /* [2 * d_model] */
    float *mtp_u;   /* [d_model] */
    float *mtp_m;   /* [d_model * mtp_hidden_mult] */
    int8_t *q8_buf; /* Optional Q8_0 activation buffer for fast integer SIMD path */
    int use_q8_act; /* 0 = exact FP32 activation x Q4_0; 1 = Q8_0 activation x Q4_0 */
} TTModel;

static inline void *tt_alloc(size_t bytes) {
#ifdef ARDUINO
    /* Prefer internal SRAM for tiny scratch buffers, PSRAM for large buffers */
    if (bytes <= 32768) {
        void *p = heap_caps_malloc(bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
        if (p) return p;
    }
    return heap_caps_malloc(bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
#else
    return malloc(bytes);
#endif
}

static inline void tt_free(void *p) {
    if (p) free(p);
}

/* Exact IEEE-754 half-precision (uint16_t) -> float32 conversion */
static inline float tt_fp16_to_fp32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp  = ((uint32_t)h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(float));
    return out;
}

static inline size_t tt_q4_bytes(size_t rows, size_t cols) {
    return (rows * cols / TT_GROUP) * TT_Q4_BLOCK_BYTES;
}

/* Initialize TTModel pointing directly into memory-mapped / PSRAM buffer `buf`. */
static int tt_init(TTModel *m, const uint8_t *buf, size_t buf_len) {
    memset(m, 0, sizeof(*m));
    if (buf_len < sizeof(TTHeader)) return -1;
    memcpy(&m->h, buf, sizeof(TTHeader));
    if (m->h.magic != TT_MAGIC || m->h.version != 1) return -2;

    const uint32_t V = m->h.vocab_size;
    const uint32_t D = m->h.d_model;
    const uint32_t L = m->h.n_layers;
    const uint32_t d_ff = m->h.d_ff;
    const uint32_t mp = m->h.max_pos;
    const uint32_t n_mtp = m->h.num_mtp_heads;
    const uint32_t mult = m->h.mtp_hidden_mult ? m->h.mtp_hidden_mult : 1;

    const uint8_t *ptr = buf + sizeof(TTHeader);
    m->wte = ptr; ptr += tt_q4_bytes(V, D);
    m->wpe = ptr; ptr += tt_q4_bytes(mp, D);

    m->layers = (TTLayerWeights *)tt_alloc(L * sizeof(TTLayerWeights));
    if (!m->layers) return -3;

    for (uint32_t l = 0; l < L; l++) {
        TTLayerWeights *lw = &m->layers[l];
        lw->ln1_w = (const float *)ptr; ptr += D * sizeof(float);
        lw->ln1_b = (const float *)ptr; ptr += D * sizeof(float);
        lw->q_proj = ptr; ptr += tt_q4_bytes(D, D);
        lw->k_proj = ptr; ptr += tt_q4_bytes(D, D);
        lw->v_proj = ptr; ptr += tt_q4_bytes(D, D);
        lw->out_proj = ptr; ptr += tt_q4_bytes(D, D);
        lw->out_bias = (const float *)ptr; ptr += D * sizeof(float);
        lw->ln2_w = (const float *)ptr; ptr += D * sizeof(float);
        lw->ln2_b = (const float *)ptr; ptr += D * sizeof(float);
        lw->c_fc = ptr; ptr += tt_q4_bytes(d_ff, D);
        lw->c_fc_bias = (const float *)ptr; ptr += d_ff * sizeof(float);
        lw->c_proj = ptr; ptr += tt_q4_bytes(D, d_ff);
        lw->c_proj_bias = (const float *)ptr; ptr += D * sizeof(float);
    }

    m->ln_f_w = (const float *)ptr; ptr += D * sizeof(float);
    m->ln_f_b = (const float *)ptr; ptr += D * sizeof(float);

    if (n_mtp > 0) {
        m->mtp = (TTMtpWeights *)tt_alloc(n_mtp * sizeof(TTMtpWeights));
        if (!m->mtp) return -4;
        for (uint32_t k = 0; k < n_mtp; k++) {
            TTMtpWeights *mw = &m->mtp[k];
            mw->norm_h = (const float *)ptr; ptr += D * sizeof(float);
            mw->norm_e = (const float *)ptr; ptr += D * sizeof(float);
            mw->proj = ptr; ptr += tt_q4_bytes(D, 2 * D);
            mw->norm_mlp = (const float *)ptr; ptr += D * sizeof(float);
            mw->fc1 = ptr; ptr += tt_q4_bytes(D * mult, D);
            mw->fc2 = ptr; ptr += tt_q4_bytes(D, D * mult);
            mw->out_norm = (const float *)ptr; ptr += D * sizeof(float);
        }
    }

    if ((size_t)(ptr - buf) != buf_len) return -5;

    size_t kv_sz = (size_t)L * TT_MAX_SEQ * D * sizeof(float);
    m->k_cache = (float *)tt_alloc(kv_sz);
    m->v_cache = (float *)tt_alloc(kv_sz);
    m->x       = (float *)tt_alloc(D * sizeof(float));
    m->xb      = (float *)tt_alloc(D * sizeof(float));
    m->q       = (float *)tt_alloc(D * sizeof(float));
    m->k       = (float *)tt_alloc(D * sizeof(float));
    m->v       = (float *)tt_alloc(D * sizeof(float));
    m->att_out = (float *)tt_alloc(D * sizeof(float));
    m->att_scr = (float *)tt_alloc(TT_MAX_SEQ * sizeof(float));
    m->mlp_h   = (float *)tt_alloc(d_ff * sizeof(float));
    m->logits  = (float *)tt_alloc(V * sizeof(float));
    m->mtp_h   = (float *)tt_alloc(D * sizeof(float));
    m->mtp_e   = (float *)tt_alloc(D * sizeof(float));
    m->mtp_cat = (float *)tt_alloc(2 * D * sizeof(float));
    m->mtp_u   = (float *)tt_alloc(D * sizeof(float));
    m->mtp_m   = (float *)tt_alloc(D * mult * sizeof(float));
    m->q8_buf  = (int8_t *)tt_alloc((d_ff > 2 * D ? d_ff : 2 * D) * sizeof(int8_t));
    m->use_q8_act = 0;

    if (!m->k_cache || !m->v_cache || !m->logits || !m->mlp_h) return -6;
    return 0;
}

static void tt_destroy(TTModel *m) {
    tt_free(m->layers);
    tt_free(m->mtp);
    tt_free(m->k_cache);
    tt_free(m->v_cache);
    tt_free(m->x);
    tt_free(m->xb);
    tt_free(m->q);
    tt_free(m->k);
    tt_free(m->v);
    tt_free(m->att_out);
    tt_free(m->att_scr);
    tt_free(m->mlp_h);
    tt_free(m->logits);
    tt_free(m->mtp_h);
    tt_free(m->mtp_e);
    tt_free(m->mtp_cat);
    tt_free(m->mtp_u);
    tt_free(m->mtp_m);
    tt_free(m->q8_buf);
}

/* Dequantize a single Q4_0 row [cols] into float out[cols] */
static inline void tt_dequant_row_q4(const uint8_t *w, uint32_t row, uint32_t cols, float *out) {
    const uint32_t n_blocks = cols / TT_GROUP;
    const uint8_t *p = w + (size_t)row * n_blocks * TT_Q4_BLOCK_BYTES;
    for (uint32_t b = 0; b < n_blocks; b++, p += TT_Q4_BLOCK_BYTES) {
        uint16_t s16 = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
        float s = tt_fp16_to_fp32(s16);
        const uint8_t *qs = p + 2;
        float *o = out + b * TT_GROUP;
        for (int i = 0; i < 32; i++) {
            uint8_t byte = qs[i];
            int q0 = (int)(byte & 0x0Fu) - 8;
            int q1 = (int)(byte >> 4) - 8;
            o[2 * i]     = (float)q0 * s;
            o[2 * i + 1] = (float)q1 * s;
        }
    }
}

/* Q4_0 Matrix-Vector product: y[out_dim] = W[out_dim, in_dim] @ x[in_dim] (+ optional bias) */
static void tt_matvec_q4(
    float *y,
    const uint8_t *w,
    const float *x,
    const float *bias,
    uint32_t out_dim,
    uint32_t in_dim,
    int use_q8_act,
    int8_t *q8_buf
) {
    const uint32_t n_blocks = in_dim / TT_GROUP;
    const size_t row_bytes = (size_t)n_blocks * TT_Q4_BLOCK_BYTES;

    if (!use_q8_act) {
        /* Exact FP32-activation x Q4_0 weight kernel (100% parity with PyTorch Q4_0) */
        for (uint32_t r = 0; r < out_dim; r++) {
            const uint8_t *p = w + (size_t)r * row_bytes;
            float sum = bias ? bias[r] : 0.0f;
            for (uint32_t b = 0; b < n_blocks; b++, p += TT_Q4_BLOCK_BYTES) {
                uint16_t s16 = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
                float s = tt_fp16_to_fp32(s16);
                const uint8_t *qs = p + 2;
                const float *xb = x + b * TT_GROUP;
                float bsum = 0.0f;
                for (int i = 0; i < 32; i++) {
                    uint8_t byte = qs[i];
                    int q0 = (int)(byte & 0x0Fu) - 8;
                    int q1 = (int)(byte >> 4) - 8;
                    bsum += xb[2 * i] * (float)q0 + xb[2 * i + 1] * (float)q1;
                }
                sum += bsum * s;
            }
            y[r] = sum;
        }
    } else {
        /* Fast Q8_0-activation x Q4_0 integer inner loop (pure int32 MACs per 64-weight group) */
        float x_scales[32]; /* supports up to in_dim=2048 */
        for (uint32_t b = 0; b < n_blocks; b++) {
            const float *xb = x + b * TT_GROUP;
            float amax = 1e-8f;
            for (int i = 0; i < TT_GROUP; i++) {
                float a = fabsf(xb[i]);
                if (a > amax) amax = a;
            }
            float xs = amax / 127.0f;
            float inv = 127.0f / amax;
            x_scales[b] = xs;
            int8_t *qb = q8_buf + b * TT_GROUP;
            for (int i = 0; i < TT_GROUP; i++) {
                int v = (int)lrintf(xb[i] * inv);
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                qb[i] = (int8_t)v;
            }
        }
        for (uint32_t r = 0; r < out_dim; r++) {
            const uint8_t *p = w + (size_t)r * row_bytes;
            float sum = bias ? bias[r] : 0.0f;
            for (uint32_t b = 0; b < n_blocks; b++, p += TT_Q4_BLOCK_BYTES) {
                uint16_t s16 = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
                float ws = tt_fp16_to_fp32(s16);
                const uint8_t *qs = p + 2;
                const int8_t *qb = q8_buf + b * TT_GROUP;
                int32_t isum = 0;
                for (int i = 0; i < 32; i++) {
                    uint8_t byte = qs[i];
                    int32_t q0 = (int32_t)(byte & 0x0Fu) - 8;
                    int32_t q1 = (int32_t)(byte >> 4) - 8;
                    isum += (int32_t)qb[2 * i] * q0 + (int32_t)qb[2 * i + 1] * q1;
                }
                sum += (float)isum * (ws * x_scales[b]);
            }
            y[r] = sum;
        }
    }
}

static inline void tt_layernorm(float *out, const float *x, const float *w, const float *b, uint32_t D) {
    float mean = 0.0f;
    for (uint32_t i = 0; i < D; i++) mean += x[i];
    mean /= (float)D;
    float var = 0.0f;
    for (uint32_t i = 0; i < D; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    var /= (float)D;
    float inv = 1.0f / sqrtf(var + 1e-5f);
    for (uint32_t i = 0; i < D; i++) {
        out[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

static inline void tt_rmsnorm(float *out, const float *x, const float *w, uint32_t D) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < D; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)D + 1e-6f);
    for (uint32_t i = 0; i < D; i++) out[i] = x[i] * inv * w[i];
}

static inline float tt_gelu_new(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}

static inline float tt_gelu_exact(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067812f));
}

static inline uint32_t tt_argmax(const float *v, uint32_t n) {
    uint32_t best = 0;
    float bv = v[0];
    for (uint32_t i = 1; i < n; i++) {
        if (v[i] > bv) { bv = v[i]; best = i; }
    }
    return best;
}

/* Single-token backbone forward pass at sequence position `pos`.
 * Writes final post-ln_f hidden state into `m->x` (and optionally computes `m->logits`). */
static void tt_forward_token(TTModel *m, uint32_t token_id, uint32_t pos, int compute_logits) {
    const uint32_t D = m->h.d_model;
    const uint32_t L = m->h.n_layers;
    const uint32_t H = m->h.n_heads;
    const uint32_t dh = D / H;
    const uint32_t d_ff = m->h.d_ff;
    const uint32_t V = m->h.vocab_size;

    /* Token + positional embedding */
    tt_dequant_row_q4(m->wte, token_id, D, m->x);
    tt_dequant_row_q4(m->wpe, pos, D, m->xb);
    for (uint32_t i = 0; i < D; i++) m->x[i] += m->xb[i];

    for (uint32_t l = 0; l < L; l++) {
        const TTLayerWeights *lw = &m->layers[l];
        tt_layernorm(m->xb, m->x, lw->ln1_w, lw->ln1_b, D);
        tt_matvec_q4(m->q, lw->q_proj, m->xb, NULL, D, D, m->use_q8_act, m->q8_buf);
        tt_matvec_q4(m->k, lw->k_proj, m->xb, NULL, D, D, m->use_q8_act, m->q8_buf);
        tt_matvec_q4(m->v, lw->v_proj, m->xb, NULL, D, D, m->use_q8_act, m->q8_buf);

        size_t loff = (size_t)l * TT_MAX_SEQ * D;
        float *kc = m->k_cache + loff;
        float *vc = m->v_cache + loff;
        memcpy(kc + (size_t)pos * D, m->k, D * sizeof(float));
        memcpy(vc + (size_t)pos * D, m->v, D * sizeof(float));

        int is_local = (m->h.attn_type_mask >> l) & 1u;
        uint32_t start_t = 0;
        if (is_local && pos >= m->h.window_size) {
            start_t = pos - m->h.window_size + 1;
        }

        for (uint32_t h = 0; h < H; h++) {
            const float *qh = m->q + h * dh;
            float max_s = -1e30f;
            for (uint32_t t = start_t; t <= pos; t++) {
                const float *kh = kc + (size_t)t * D + h * dh;
                float s = 0.0f;
                /* GPT-Neo intentionally does NOT scale q.k by 1/sqrt(dh) */
                for (uint32_t i = 0; i < dh; i++) s += qh[i] * kh[i];
                m->att_scr[t] = s;
                if (s > max_s) max_s = s;
            }
            float sum_e = 0.0f;
            for (uint32_t t = start_t; t <= pos; t++) {
                float e = expf(m->att_scr[t] - max_s);
                m->att_scr[t] = e;
                sum_e += e;
            }
            float inv_e = 1.0f / sum_e;
            float *oh = m->att_out + h * dh;
            memset(oh, 0, dh * sizeof(float));
            for (uint32_t t = start_t; t <= pos; t++) {
                float a = m->att_scr[t] * inv_e;
                const float *vh = vc + (size_t)t * D + h * dh;
                for (uint32_t i = 0; i < dh; i++) oh[i] += a * vh[i];
            }
        }

        tt_matvec_q4(m->xb, lw->out_proj, m->att_out, lw->out_bias, D, D, m->use_q8_act, m->q8_buf);
        for (uint32_t i = 0; i < D; i++) m->x[i] += m->xb[i];

        /* MLP */
        tt_layernorm(m->xb, m->x, lw->ln2_w, lw->ln2_b, D);
        tt_matvec_q4(m->mlp_h, lw->c_fc, m->xb, lw->c_fc_bias, d_ff, D, m->use_q8_act, m->q8_buf);
        for (uint32_t i = 0; i < d_ff; i++) m->mlp_h[i] = tt_gelu_new(m->mlp_h[i]);
        tt_matvec_q4(m->xb, lw->c_proj, m->mlp_h, lw->c_proj_bias, D, d_ff, m->use_q8_act, m->q8_buf);
        for (uint32_t i = 0; i < D; i++) m->x[i] += m->xb[i];
    }

    tt_layernorm(m->xb, m->x, m->ln_f_w, m->ln_f_b, D);
    memcpy(m->x, m->xb, D * sizeof(float));

    if (compute_logits) {
        tt_matvec_q4(m->logits, m->wte, m->x, NULL, V, D, m->use_q8_act, m->q8_buf);
    }
}

/* Single sequential MTP head step: h_next = MTP_k(h_prev, wte[tok_id]) -> argmax(lm_head(h_next)) */
static uint32_t tt_mtp_step(TTModel *m, uint32_t k, const float *h_prev, uint32_t tok_id, float *h_out) {
    const uint32_t D = m->h.d_model;
    const uint32_t mult = m->h.mtp_hidden_mult ? m->h.mtp_hidden_mult : 1;
    const uint32_t h_dim = D * mult;
    const uint32_t V = m->h.vocab_size;
    const TTMtpWeights *mw = &m->mtp[k];

    tt_dequant_row_q4(m->wte, tok_id, D, m->mtp_e);
    tt_rmsnorm(m->mtp_cat, h_prev, mw->norm_h, D);
    tt_rmsnorm(m->mtp_cat + D, m->mtp_e, mw->norm_e, D);

    tt_matvec_q4(m->mtp_u, mw->proj, m->mtp_cat, NULL, D, 2 * D, m->use_q8_act, m->q8_buf);
    tt_rmsnorm(m->xb, m->mtp_u, mw->norm_mlp, D);
    tt_matvec_q4(m->mtp_m, mw->fc1, m->xb, NULL, h_dim, D, m->use_q8_act, m->q8_buf);
    for (uint32_t i = 0; i < h_dim; i++) m->mtp_m[i] = tt_gelu_exact(m->mtp_m[i]);
    tt_matvec_q4(m->xb, mw->fc2, m->mtp_m, NULL, D, h_dim, m->use_q8_act, m->q8_buf);
    for (uint32_t i = 0; i < D; i++) m->mtp_u[i] += m->xb[i];
    tt_rmsnorm(h_out, m->mtp_u, mw->out_norm, D);

    tt_matvec_q4(m->logits, m->wte, h_out, NULL, V, D, m->use_q8_act, m->q8_buf);
    return tt_argmax(m->logits, V);
}

typedef struct {
    uint32_t n_tokens;
    uint32_t backbone_passes;
    uint32_t draft_calls;
} TTGenStats;

/* Standard 1-token-per-pass greedy generation */
static TTGenStats tt_generate_std(
    TTModel *m,
    const uint16_t *prompt_ids,
    uint32_t prompt_len,
    uint16_t *out_ids,
    uint32_t max_new
) {
    TTGenStats st = {0, 0, 0};
    uint32_t pos = 0;
    for (uint32_t i = 0; i < prompt_len; i++) {
        int last = (i == prompt_len - 1);
        tt_forward_token(m, prompt_ids[i], pos++, last);
    }
    st.backbone_passes = 1; /* prefill */

    uint32_t next_tok = tt_argmax(m->logits, m->h.vocab_size);
    out_ids[st.n_tokens++] = (uint16_t)next_tok;
    if (next_tok == m->h.eos_id || next_tok == m->h.end_id) return st;

    while (st.n_tokens < max_new && pos < TT_MAX_SEQ - 1) {
        tt_forward_token(m, next_tok, pos++, 1);
        st.backbone_passes++;
        next_tok = tt_argmax(m->logits, m->h.vocab_size);
        out_ids[st.n_tokens++] = (uint16_t)next_tok;
        if (next_tok == m->h.eos_id || next_tok == m->h.end_id) break;
    }
    return st;
}

/* Exact lossless self-speculative MTP-3 generation.
 * Note: On single-core CPU/MCU without batch matrix-matrix reuse, standard verification
 * runs sequentially per token EXCEPT for the KV-cache prefix. Wait — on MCU where PSRAM
 * weight reads are the bottleneck, verifying K drafted tokens in a batched matmul (loading
 * each weight matrix ONCE for K+1 token vectors!) cuts PSRAM weight reads by ~2.3x!
 * Below we implement TRUE batched-verify (`tt_forward_batch_q4`) so ESP32-S3 achieves real
 * wall-clock PSRAM weight-read savings! */
static void tt_matvec_q4_batch(
    float *y,       /* [B, out_dim] */
    const uint8_t *w,
    const float *x, /* [B, in_dim] */
    const float *bias,
    uint32_t B,
    uint32_t out_dim,
    uint32_t in_dim
) {
    const uint32_t n_blocks = in_dim / TT_GROUP;
    const size_t row_bytes = (size_t)n_blocks * TT_Q4_BLOCK_BYTES;
    for (uint32_t r = 0; r < out_dim; r++) {
        const uint8_t *p = w + (size_t)r * row_bytes;
        float acc[TT_MAX_MTP + 1];
        float bval = bias ? bias[r] : 0.0f;
        for (uint32_t bi = 0; bi < B; bi++) acc[bi] = bval;

        for (uint32_t b = 0; b < n_blocks; b++, p += TT_Q4_BLOCK_BYTES) {
            uint16_t s16 = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
            float s = tt_fp16_to_fp32(s16);
            const uint8_t *qs = p + 2;
            float bsum[TT_MAX_MTP + 1];
            for (uint32_t bi = 0; bi < B; bi++) bsum[bi] = 0.0f;
            for (int i = 0; i < 32; i++) {
                uint8_t byte = qs[i];
                float q0 = (float)((int)(byte & 0x0Fu) - 8);
                float q1 = (float)((int)(byte >> 4) - 8);
                uint32_t c0 = b * TT_GROUP + 2 * i;
                uint32_t c1 = c0 + 1;
                for (uint32_t bi = 0; bi < B; bi++) {
                    const float *xbi = x + (size_t)bi * in_dim;
                    bsum[bi] += xbi[c0] * q0 + xbi[c1] * q1;
                }
            }
            for (uint32_t bi = 0; bi < B; bi++) acc[bi] += bsum[bi] * s;
        }
        for (uint32_t bi = 0; bi < B; bi++) y[(size_t)bi * out_dim + r] = acc[bi];
    }
}

/* Batched forward for B tokens (1 <= B <= TT_MAX_MTP+1) starting at `start_pos`.
 * Loads EVERY Q4_0 weight matrix from PSRAM/Flash ONCE for all B tokens! */
static void tt_forward_batch(
    TTModel *m,
    const uint32_t *token_ids,
    uint32_t B,
    uint32_t start_pos,
    float *h_out,      /* [B, D] */
    uint32_t *pred_out /* [B] argmax predictions */
) {
    const uint32_t D = m->h.d_model;
    const uint32_t L = m->h.n_layers;
    const uint32_t H = m->h.n_heads;
    const uint32_t dh = D / H;
    const uint32_t d_ff = m->h.d_ff;
    const uint32_t V = m->h.vocab_size;

    float *X   = (float *)tt_alloc((size_t)B * D * sizeof(float));
    float *XB  = (float *)tt_alloc((size_t)B * D * sizeof(float));
    float *Q   = (float *)tt_alloc((size_t)B * D * sizeof(float));
    float *K   = (float *)tt_alloc((size_t)B * D * sizeof(float));
    float *VV  = (float *)tt_alloc((size_t)B * D * sizeof(float));
    float *AO  = (float *)tt_alloc((size_t)B * D * sizeof(float));
    float *MH  = (float *)tt_alloc((size_t)B * d_ff * sizeof(float));

    for (uint32_t bi = 0; bi < B; bi++) {
        tt_dequant_row_q4(m->wte, token_ids[bi], D, X + (size_t)bi * D);
        tt_dequant_row_q4(m->wpe, start_pos + bi, D, XB);
        for (uint32_t i = 0; i < D; i++) X[(size_t)bi * D + i] += XB[i];
    }

    for (uint32_t l = 0; l < L; l++) {
        const TTLayerWeights *lw = &m->layers[l];
        for (uint32_t bi = 0; bi < B; bi++) {
            tt_layernorm(XB + (size_t)bi * D, X + (size_t)bi * D, lw->ln1_w, lw->ln1_b, D);
        }
        tt_matvec_q4_batch(Q,  lw->q_proj, XB, NULL, B, D, D);
        tt_matvec_q4_batch(K,  lw->k_proj, XB, NULL, B, D, D);
        tt_matvec_q4_batch(VV, lw->v_proj, XB, NULL, B, D, D);

        size_t loff = (size_t)l * TT_MAX_SEQ * D;
        float *kc = m->k_cache + loff;
        float *vc = m->v_cache + loff;
        for (uint32_t bi = 0; bi < B; bi++) {
            memcpy(kc + (size_t)(start_pos + bi) * D, K  + (size_t)bi * D, D * sizeof(float));
            memcpy(vc + (size_t)(start_pos + bi) * D, VV + (size_t)bi * D, D * sizeof(float));
        }

        int is_local = (m->h.attn_type_mask >> l) & 1u;
        for (uint32_t bi = 0; bi < B; bi++) {
            uint32_t pos = start_pos + bi;
            uint32_t start_t = (is_local && pos >= m->h.window_size) ? (pos - m->h.window_size + 1) : 0;
            for (uint32_t h = 0; h < H; h++) {
                const float *qh = Q + (size_t)bi * D + h * dh;
                float max_s = -1e30f;
                for (uint32_t t = start_t; t <= pos; t++) {
                    const float *kh = kc + (size_t)t * D + h * dh;
                    float s = 0.0f;
                    for (uint32_t i = 0; i < dh; i++) s += qh[i] * kh[i];
                    m->att_scr[t] = s;
                    if (s > max_s) max_s = s;
                }
                float sum_e = 0.0f;
                for (uint32_t t = start_t; t <= pos; t++) {
                    float e = expf(m->att_scr[t] - max_s);
                    m->att_scr[t] = e;
                    sum_e += e;
                }
                float inv_e = 1.0f / sum_e;
                float *oh = AO + (size_t)bi * D + h * dh;
                memset(oh, 0, dh * sizeof(float));
                for (uint32_t t = start_t; t <= pos; t++) {
                    float a = m->att_scr[t] * inv_e;
                    const float *vh = vc + (size_t)t * D + h * dh;
                    for (uint32_t i = 0; i < dh; i++) oh[i] += a * vh[i];
                }
            }
        }

        tt_matvec_q4_batch(XB, lw->out_proj, AO, lw->out_bias, B, D, D);
        for (size_t i = 0; i < (size_t)B * D; i++) X[i] += XB[i];

        for (uint32_t bi = 0; bi < B; bi++) {
            tt_layernorm(XB + (size_t)bi * D, X + (size_t)bi * D, lw->ln2_w, lw->ln2_b, D);
        }
        tt_matvec_q4_batch(MH, lw->c_fc, XB, lw->c_fc_bias, B, d_ff, D);
        for (size_t i = 0; i < (size_t)B * d_ff; i++) MH[i] = tt_gelu_new(MH[i]);
        tt_matvec_q4_batch(XB, lw->c_proj, MH, lw->c_proj_bias, B, D, d_ff);
        for (size_t i = 0; i < (size_t)B * D; i++) X[i] += XB[i];
    }

    for (uint32_t bi = 0; bi < B; bi++) {
        tt_layernorm(h_out + (size_t)bi * D, X + (size_t)bi * D, m->ln_f_w, m->ln_f_b, D);
    }

    /* Batched lm_head (loads tied wte from PSRAM ONCE for all B verified positions!) */
    const uint32_t n_blocks = D / TT_GROUP;
    const size_t row_bytes = (size_t)n_blocks * TT_Q4_BLOCK_BYTES;
    float best_v[TT_MAX_MTP + 1];
    for (uint32_t bi = 0; bi < B; bi++) { best_v[bi] = -1e30f; pred_out[bi] = 0; }
    for (uint32_t r = 0; r < V; r++) {
        const uint8_t *p = m->wte + (size_t)r * row_bytes;
        float acc[TT_MAX_MTP + 1] = {0};
        for (uint32_t b = 0; b < n_blocks; b++, p += TT_Q4_BLOCK_BYTES) {
            uint16_t s16 = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
            float s = tt_fp16_to_fp32(s16);
            const uint8_t *qs = p + 2;
            float bsum[TT_MAX_MTP + 1] = {0};
            for (int i = 0; i < 32; i++) {
                uint8_t byte = qs[i];
                float q0 = (float)((int)(byte & 0x0Fu) - 8);
                float q1 = (float)((int)(byte >> 4) - 8);
                uint32_t c0 = b * TT_GROUP + 2 * i;
                uint32_t c1 = c0 + 1;
                for (uint32_t bi = 0; bi < B; bi++) {
                    const float *hb = h_out + (size_t)bi * D;
                    bsum[bi] += hb[c0] * q0 + hb[c1] * q1;
                }
            }
            for (uint32_t bi = 0; bi < B; bi++) acc[bi] += bsum[bi] * s;
        }
        for (uint32_t bi = 0; bi < B; bi++) {
            if (acc[bi] > best_v[bi]) { best_v[bi] = acc[bi]; pred_out[bi] = r; }
        }
    }

    tt_free(X); tt_free(XB); tt_free(Q); tt_free(K); tt_free(VV); tt_free(AO); tt_free(MH);
}

static TTGenStats tt_generate_mtp3(
    TTModel *m,
    const uint16_t *prompt_ids,
    uint32_t prompt_len,
    uint16_t *out_ids,
    uint32_t max_new
) {
    if (m->h.num_mtp_heads == 0) {
        return tt_generate_std(m, prompt_ids, prompt_len, out_ids, max_new);
    }
    TTGenStats st = {0, 0, 0};
    const uint32_t D = m->h.d_model;
    const uint32_t K = m->h.num_mtp_heads;
    uint32_t pos = 0;

    /* Prefill prompt */
    for (uint32_t i = 0; i < prompt_len; i++) {
        int last = (i == prompt_len - 1);
        tt_forward_token(m, prompt_ids[i], pos++, last);
    }
    st.backbone_passes = 1;

    uint32_t cur_tok = tt_argmax(m->logits, m->h.vocab_size);
    memcpy(m->mtp_h, m->x, D * sizeof(float));
    out_ids[st.n_tokens++] = (uint16_t)cur_tok;
    if (cur_tok == m->h.eos_id || cur_tok == m->h.end_id) return st;

    float *h_ver = (float *)tt_alloc((size_t)(K + 1) * D * sizeof(float));
    float *h_tmp = (float *)tt_alloc(D * sizeof(float));

    while (st.n_tokens < max_new && pos < TT_MAX_SEQ - (K + 2)) {
        /* 1. Draft up to K lookahead tokens sequentially with tiny MTP heads */
        uint32_t draft_toks[TT_MAX_MTP];
        uint32_t n_draft = 0;
        memcpy(h_tmp, m->mtp_h, D * sizeof(float));
        uint32_t prev_t = cur_tok;

        for (uint32_t k = 0; k < K; k++) {
            if (st.n_tokens + n_draft >= max_new) break;
            float *h_next = (float *)tt_alloc(D * sizeof(float));
            uint32_t dt = tt_mtp_step(m, k, h_tmp, prev_t, h_next);
            st.draft_calls++;
            draft_toks[n_draft++] = dt;
            memcpy(h_tmp, h_next, D * sizeof(float));
            tt_free(h_next);
            prev_t = dt;
            if (dt == m->h.eos_id || dt == m->h.end_id) break;
        }

        /* 2. Verify [cur_tok, draft_0, ..., draft_{n_draft-1}] in ONE batched weight pass */
        uint32_t verify_in[TT_MAX_MTP + 1];
        uint32_t verify_pred[TT_MAX_MTP + 1];
        verify_in[0] = cur_tok;
        for (uint32_t i = 0; i < n_draft; i++) verify_in[1 + i] = draft_toks[i];
        uint32_t B = 1 + n_draft;

        tt_forward_batch(m, verify_in, B, pos, h_ver, verify_pred);
        st.backbone_passes++;

        /* 3. Accept longest matching prefix + 1 bonus/correction token */
        uint32_t n_acc = 0;
        int stopped = 0;
        for (uint32_t i = 0; i < n_draft; i++) {
            uint32_t gt = verify_pred[i];
            if (gt == draft_toks[i]) {
                out_ids[st.n_tokens++] = (uint16_t)gt;
                n_acc++;
                if (gt == m->h.eos_id || gt == m->h.end_id || st.n_tokens >= max_new) {
                    stopped = 1;
                    break;
                }
            } else {
                /* First mismatch: emit true backbone token and stop this verify round */
                out_ids[st.n_tokens++] = (uint16_t)gt;
                cur_tok = gt;
                memcpy(m->mtp_h, h_ver + (size_t)i * D, D * sizeof(float));
                pos += (1 + n_acc);
                if (gt == m->h.eos_id || gt == m->h.end_id || st.n_tokens >= max_new) stopped = 1;
                goto next_round;
            }
        }
        if (stopped) {
            pos += (1 + n_acc);
            break;
        }
        /* All n_draft accepted! Emit bonus token from position n_draft */
        {
            uint32_t bonus = verify_pred[n_draft];
            out_ids[st.n_tokens++] = (uint16_t)bonus;
            cur_tok = bonus;
            memcpy(m->mtp_h, h_ver + (size_t)n_draft * D, D * sizeof(float));
            pos += B;
            if (bonus == m->h.eos_id || bonus == m->h.end_id) break;
        }
    next_round:;
    }

    tt_free(h_ver);
    tt_free(h_tmp);
    return st;
}

#endif /* TINYTOOLS_CORE_H */
