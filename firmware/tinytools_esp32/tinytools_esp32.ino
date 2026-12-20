/*
 * tinytools_esp32.ino — Real Silicon Benchmark for Seeed Studio XIAO ESP32-S3 Sense
 * (Dual-core Xtensa LX7 @ 240 MHz, 8 MB OPI PSRAM, 8 MB Flash).
 *
 * Loads a Q4_0 `.ttbin` model from the custom 6.375 MB `weights` Flash partition
 * (offset 0x190000) into OPI PSRAM, runs stratified MASSIVE test prompts in:
 *   1. Exact FP32-act x Q4_0 Standard 1-token greedy decode
 *   2. Exact FP32-act x Q4_0 Lossless MTP-3 Self-Speculative decode (if MTP heads > 0)
 *   3. Fast Q8_0-act x Q4_0 Standard decode
 * Verifies token accuracy against PyTorch INT4 references on-device and outputs
 * machine-readable JSON telemetry over USB CDC Serial.
 */

#include <Arduino.h>
#include <esp_partition.h>
#include <esp_heap_caps.h>
#include <esp_timer.h>

#include "tinytools_core.h"
#include "bench_prompts.h"

static size_t tt_expected_bytes(const TTHeader *h) {
    const size_t V = h->vocab_size;
    const size_t D = h->d_model;
    const size_t L = h->n_layers;
    const size_t d_ff = h->d_ff;
    const size_t mp = h->max_pos;
    const size_t n_mtp = h->num_mtp_heads;
    const size_t mult = h->mtp_hidden_mult ? h->mtp_hidden_mult : 1;

    size_t sz = sizeof(TTHeader);
    sz += tt_q4_bytes(V, D);
    sz += tt_q4_bytes(mp, D);
    size_t layer_sz =
        4 * D * sizeof(float) +                 /* ln1_w, ln1_b, ln2_w, ln2_b */
        4 * tt_q4_bytes(D, D) +                 /* q, k, v, out */
        2 * D * sizeof(float) +                 /* out_bias, c_proj_bias */
        tt_q4_bytes(d_ff, D) + d_ff * sizeof(float) + /* c_fc + bias */
        tt_q4_bytes(D, d_ff);                   /* c_proj */
    sz += L * layer_sz;
    sz += 2 * D * sizeof(float);                /* ln_f */
    if (n_mtp > 0) {
        size_t mtp_sz =
            4 * D * sizeof(float) +             /* norm_h, norm_e, norm_mlp, out_norm */
            tt_q4_bytes(D, 2 * D) +
            tt_q4_bytes(D * mult, D) +
            tt_q4_bytes(D, D * mult);
        sz += n_mtp * mtp_sz;
    }
    return sz;
}

typedef struct {
    double avg_ms;
    double prefill_ms;
    double decode_tok_s;
    double avg_tokens;
    double avg_passes;
    uint32_t exact_ref;
    uint32_t exact_std;
} ModeResult;

static ModeResult run_mode(
    TTModel *m,
    int use_mtp,
    int use_q8,
    uint16_t std_outputs[TT_BENCH_N][32],
    uint16_t std_lens[TT_BENCH_N],
    int record_std
) {
    m->use_q8_act = use_q8;
    uint64_t total_us = 0;
    uint64_t total_prefill_us = 0;
    uint32_t total_tokens = 0;
    uint32_t total_passes = 0;
    uint32_t exact_ref = 0;
    uint32_t exact_std = 0;
    uint16_t out_ids[32];

    for (int i = 0; i < TT_BENCH_N; i++) {
        const TTBenchCase *c = &TT_BENCH_CASES[i];
        /* Measure prefill separately on first 6 prompts to keep total runtime crisp */
        if (i < 6 && !use_mtp) {
            uint64_t tp0 = esp_timer_get_time();
            for (uint32_t p = 0; p < c->prompt_len; p++) {
                tt_forward_token(m, c->prompt_ids[p], p, p == (uint32_t)(c->prompt_len - 1));
            }
            total_prefill_us += (esp_timer_get_time() - tp0);
        }

        uint64_t t0 = esp_timer_get_time();
        TTGenStats st = use_mtp
            ? tt_generate_mtp3(m, c->prompt_ids, c->prompt_len, out_ids, 32)
            : tt_generate_std(m, c->prompt_ids, c->prompt_len, out_ids, 32);
        uint64_t dt = esp_timer_get_time() - t0;

        total_us += dt;
        total_tokens += st.n_tokens;
        total_passes += st.backbone_passes;

        if (record_std) {
            std_lens[i] = (uint16_t)st.n_tokens;
            memcpy(std_outputs[i], out_ids, st.n_tokens * sizeof(uint16_t));
        }

        int ok_ref = (st.n_tokens == c->ref_len);
        for (uint32_t k = 0; ok_ref && k < st.n_tokens; k++) {
            if (out_ids[k] != c->ref_ids[k]) ok_ref = 0;
        }
        if (ok_ref) exact_ref++;

        int ok_std = (st.n_tokens == std_lens[i]);
        for (uint32_t k = 0; ok_std && k < st.n_tokens; k++) {
            if (out_ids[k] != std_outputs[i][k]) ok_std = 0;
        }
        if (ok_std) exact_std++;
        yield();
    }

    ModeResult r;
    r.avg_ms = (double)total_us / 1000.0 / (double)TT_BENCH_N;
    r.prefill_ms = (double)total_prefill_us / 1000.0 / 6.0;
    double total_s = (double)total_us / 1e6;
    double decode_s = total_s - ((r.prefill_ms / 1000.0) * (double)TT_BENCH_N);
    if (decode_s <= 0.001) decode_s = total_s;
    r.decode_tok_s = (double)total_tokens / decode_s;
    r.avg_tokens = (double)total_tokens / (double)TT_BENCH_N;
    r.avg_passes = (double)total_passes / (double)TT_BENCH_N;
    r.exact_ref = exact_ref;
    r.exact_std = exact_std;
    return r;
}

static char g_report[1536];

void setup() {
    Serial.begin(115200);
    unsigned long t_wait = millis();
    while (!Serial && (millis() - t_wait < 4000)) {
        delay(20);
    }
    delay(500);
    Serial.println("\n=== TinyTools Real Silicon Benchmark (Seeed XIAO ESP32-S3 Sense) ===");

    const esp_partition_t *part = esp_partition_find_first(
        ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x99, "weights"
    );
    if (!part) {
        Serial.println("ERROR: weights partition not found!");
        return;
    }

    TTHeader hdr;
    esp_partition_read(part, 0, &hdr, sizeof(TTHeader));
    if (hdr.magic != TT_MAGIC) {
        Serial.printf("ERROR: invalid TTBIN magic 0x%08X (expected 0x%08X)\n", hdr.magic, TT_MAGIC);
        return;
    }

    size_t model_bytes = tt_expected_bytes(&hdr);
    Serial.printf("Found %s | V=%u D=%u L=%u H=%u MTP=%u | weights=%.2f KB\n",
        TT_BENCH_MODEL_ID, hdr.vocab_size, hdr.d_model, hdr.n_layers, hdr.n_heads,
        hdr.num_mtp_heads, (double)model_bytes / 1024.0);

    size_t psram_before = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    size_t sram_before  = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);

    uint8_t *buf = (uint8_t *)heap_caps_malloc(model_bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!buf) {
        Serial.println("ERROR: PSRAM malloc failed!");
        return;
    }

    uint64_t t_load0 = esp_timer_get_time();
    /* Read in 64 KB chunks to keep WDT happy */
    for (size_t off = 0; off < model_bytes; off += 65536) {
        size_t chunk = (model_bytes - off > 65536) ? 65536 : (model_bytes - off);
        esp_partition_read(part, off, buf + off, chunk);
        yield();
    }
    double load_ms = (double)(esp_timer_get_time() - t_load0) / 1000.0;

    TTModel m;
    int rc = tt_init(&m, buf, model_bytes);
    if (rc != 0) {
        Serial.printf("ERROR: tt_init failed rc=%d\n", rc);
        return;
    }

    size_t psram_after = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    size_t sram_after  = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    double used_psram_kb = (double)(psram_before - psram_after) / 1024.0;
    double used_sram_kb  = (double)(sram_before - sram_after) / 1024.0;

    static uint16_t std_outputs[TT_BENCH_N][32];
    static uint16_t std_lens[TT_BENCH_N];

    Serial.printf("Loaded in %.1f ms | Used PSRAM=%.1f KB | Used SRAM=%.1f KB\n",
        load_ms, used_psram_kb, used_sram_kb);
    Serial.printf("Running %d stratified MASSIVE prompts...\n", TT_BENCH_N);

    ModeResult r_std = run_mode(&m, 0, 0, std_outputs, std_lens, 1);
    Serial.printf("  [FP32-act std ] avg=%.1f ms/cmd | prefill=%.1f ms | dec=%.2f tok/s | ref=%u/%d\n",
        r_std.avg_ms, r_std.prefill_ms, r_std.decode_tok_s, r_std.exact_ref, TT_BENCH_N);

    ModeResult r_q8 = run_mode(&m, 0, 1, std_outputs, std_lens, 0);
    Serial.printf("  [Q8_0-act std ] avg=%.1f ms/cmd | prefill=%.1f ms | dec=%.2f tok/s | ref=%u/%d | vs_std=%u/%d\n",
        r_q8.avg_ms, r_q8.prefill_ms, r_q8.decode_tok_s, r_q8.exact_ref, TT_BENCH_N, r_q8.exact_std, TT_BENCH_N);

    ModeResult r_mtp = r_std;
    double wall_speedup = 1.0;
    double pass_speedup = 1.0;
    if (hdr.num_mtp_heads > 0) {
        r_mtp = run_mode(&m, 1, 0, std_outputs, std_lens, 0);
        wall_speedup = r_std.avg_ms / (r_mtp.avg_ms > 0.001 ? r_mtp.avg_ms : 0.001);
        pass_speedup = r_std.avg_passes / (r_mtp.avg_passes > 0.001 ? r_mtp.avg_passes : 0.001);
        Serial.printf("  [FP32-act MTP3] avg=%.1f ms/cmd | passes=%.2f (%.2fx) | wall=%.2fx | bit_exact=%u/%d\n",
            r_mtp.avg_ms, r_mtp.avg_passes, pass_speedup, wall_speedup, r_mtp.exact_std, TT_BENCH_N);
    }

    snprintf(
        g_report, sizeof(g_report),
        "BENCH_JSON: {\"model\":\"%s\",\"n\":%d,\"weights_kb\":%.2f,\"load_ms\":%.1f,"
        "\"used_psram_kb\":%.1f,\"free_psram_kb\":%.1f,\"used_sram_kb\":%.1f,\"free_sram_kb\":%.1f,"
        "\"std_ms\":%.2f,\"prefill_ms\":%.2f,\"std_tok_s\":%.2f,\"avg_tokens\":%.2f,"
        "\"std_exact_ref\":%u,\"q8_ms\":%.2f,\"q8_tok_s\":%.2f,\"q8_exact_ref\":%u,\"q8_exact_std\":%u,"
        "\"mtp_heads\":%u,\"mtp_ms\":%.2f,\"mtp_passes\":%.2f,\"pass_speedup\":%.3f,"
        "\"wall_speedup\":%.3f,\"mtp_bit_exact\":%u}",
        TT_BENCH_MODEL_ID, TT_BENCH_N, (double)model_bytes / 1024.0, load_ms,
        used_psram_kb, (double)psram_after / 1024.0, used_sram_kb, (double)sram_after / 1024.0,
        r_std.avg_ms, r_std.prefill_ms, r_std.decode_tok_s, r_std.avg_tokens,
        r_std.exact_ref, r_q8.avg_ms, r_q8.decode_tok_s, r_q8.exact_ref, r_q8.exact_std,
        hdr.num_mtp_heads, r_mtp.avg_ms, r_mtp.avg_passes, pass_speedup,
        wall_speedup, r_mtp.exact_std
    );
    Serial.println(g_report);
    Serial.println("BENCH_DONE");

    tt_destroy(&m);
    free(buf);
}

void loop() {
    delay(5000);
    if (g_report[0]) {
        Serial.println(g_report);
        Serial.println("BENCH_DONE");
    }
}
