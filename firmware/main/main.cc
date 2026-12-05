// V2 Edge firmware: boot self-test against embedded golden windows, then Mode A HIL serving.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "dsp_cpw.h"
#include "edge_infer.h"
#include "edge_model_data.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_memory_utils.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "hil_protocol.h"

#if __has_include("golden_selftest_data.h")
#include "golden_selftest_data.h"
#define HAVE_GOLDEN 1
#else
#define HAVE_GOLDEN 0
#endif

// Pre-registered parity tolerances (plan, 2026-12-05). Never widened after seeing results.
constexpr float kTolS = 1e-3f;          // max |S_cpp - S_py|
constexpr float kTolQMatch = 0.99f;     // fraction of identical int8 inputs; the rest within +-1
constexpr int kTolQLsb = 1;
constexpr int kTolLogitLsb = 1;         // model-only and end-to-end; argmax 100% end-to-end

namespace {
int argmax3(const int8_t* v) { return (v[1] > v[0]) ? ((v[2] > v[1]) ? 2 : 1) : ((v[2] > v[0]) ? 2 : 0); }

int max_lsb(const int8_t* a, const int8_t* b, int n) {
  int m = 0;
  for (int i = 0; i < n; ++i) m = std::max(m, std::abs(a[i] - b[i]));
  return m;
}

#if HAVE_GOLDEN
bool selftest() {
  static float S[2][kSpecBins];
  static int8_t q[2 * kSpecBins];
  int8_t lg_m[3], lg_e[3];
  float worst_s = 0.0f;
  int q_same = 0, q_total = 0, worst_q = 0, worst_lm = 0, worst_le = 0, arg_ok = 0;
  bool ok = true;
  printf("SELFTEST windows %d (fold-0 OOF, cfg_hash %s)\n", kGoldenN, DSP_V2_CFG_HASH);
  printf("SELFTEST  i y | model-only logits (golden) dLSB | max|dS| q_same q_maxd | e2e logits dLSB argmax | dsp_us cnn_us (QEMU, not real latency)\n");
  for (int i = 0; i < kGoldenN; ++i) {
    ok &= edge_infer_run(kGoldenQ[i], lg_m);
    const int64_t t0 = esp_timer_get_time();
    dsp_cpw_compute(kGoldenX[i], S, q);
    const int64_t t1 = esp_timer_get_time();
    ok &= edge_infer_run(q, lg_e);
    const int64_t t2 = esp_timer_get_time();

    float ds = 0.0f;
    for (int c = 0; c < 2; ++c)
      for (int w = 0; w < kSpecBins; ++w) ds = std::max(ds, fabsf(S[c][w] - kGoldenS[i][c][w]));
    int same = 0;
    for (int j = 0; j < 2 * kSpecBins; ++j) same += q[j] == kGoldenQ[i][j];
    const int dq = max_lsb(q, kGoldenQ[i], 2 * kSpecBins);
    const int dm = max_lsb(lg_m, kGoldenLogits[i], 3), de = max_lsb(lg_e, kGoldenLogits[i], 3);
    const bool am = argmax3(lg_e) == argmax3(kGoldenLogits[i]);
    worst_s = std::max(worst_s, ds);
    q_same += same;
    q_total += 2 * kSpecBins;
    worst_q = std::max(worst_q, dq);
    worst_lm = std::max(worst_lm, dm);
    worst_le = std::max(worst_le, de);
    arg_ok += am;
    printf("SELFTEST %2d %d | [%4d %4d %4d] ([%4d %4d %4d]) %d | %.3e %3d/256 %d | [%4d %4d %4d] %d %s | %lld %lld\n", i,
           kGoldenLabel[i], lg_m[0], lg_m[1], lg_m[2], kGoldenLogits[i][0], kGoldenLogits[i][1], kGoldenLogits[i][2],
           dm, ds, same, dq, lg_e[0], lg_e[1], lg_e[2], de, am ? "ok" : "MISMATCH", t1 - t0, t2 - t1);
    vTaskDelay(1);
  }
  const float qfrac = static_cast<float>(q_same) / q_total;
  const bool p_s = worst_s <= kTolS, p_q = qfrac >= kTolQMatch && worst_q <= kTolQLsb;
  const bool p_m = worst_lm <= kTolLogitLsb, p_e = worst_le <= kTolLogitLsb && arg_ok == kGoldenN;
  printf("SELFTEST S      max|dS| %.3e (tol %.0e) %s\n", worst_s, kTolS, p_s ? "PASS" : "FAIL");
  printf("SELFTEST int8in identical %d/%d = %.4f (tol >= %.2f), max |dq| %d (tol %d) %s\n", q_same, q_total, qfrac,
         kTolQMatch, worst_q, kTolQLsb, p_q ? "PASS" : "FAIL");
  printf("SELFTEST model  max |dlogit| %d LSB (tol %d) %s\n", worst_lm, kTolLogitLsb, p_m ? "PASS" : "FAIL");
  printf("SELFTEST e2e    max |dlogit| %d LSB (tol %d), argmax %d/%d %s\n", worst_le, kTolLogitLsb, arg_ok, kGoldenN,
         p_e ? "PASS" : "FAIL");
  ok &= p_s && p_q && p_m && p_e;
  printf("SELFTEST %s\n", ok ? "PASS" : "FAIL");
  return ok;
}
#endif
}  // namespace

extern "C" void app_main(void) {
  const uint8_t check[] = "123456789";
  const uint16_t crc = crc16_ccitt(check, 9);
  printf("BOOT V2 edge firmware | cfg_hash %s | model %u B | CRC16(\"123456789\") 0x%04X %s\n", DSP_V2_CFG_HASH,
         g_edge_model_data_len, crc, crc == 0x29B1 ? "ok" : "BAD");

  if (!dsp_cpw_init() || !edge_infer_init()) {
    printf("INIT FAIL\n");
    return;
  }
  const void* m = edge_model_ptr();
  printf("MEM model @%p (%s) | arena used %u / %u B | heap internal free %u, min %u, largest %u\n", m,
         esp_ptr_internal(m) ? "internal SRAM" : "NOT internal", (unsigned)edge_arena_used_bytes(),
         (unsigned)edge_arena_size_bytes(), (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
         (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL),
         (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL));
#if HAVE_GOLDEN
  selftest();
#else
  printf("SELFTEST SKIPPED (golden_selftest_data.h not generated: python -m ml.tools.export_v2_golden)\n");
#endif
  printf("HIL READY\n");
  fflush(stdout);
  vTaskDelay(pdMS_TO_TICKS(50));
  esp_log_level_set("*", ESP_LOG_NONE);
  hil_serve_forever();
}
