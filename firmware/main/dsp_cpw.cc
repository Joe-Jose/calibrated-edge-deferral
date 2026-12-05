// V2 DSP port. Reference: ml/src/dsp/features.py (extract_one, _cpw_squared_envelope, _norm_log_spec).
// All real FFTs run as kWinLen-point complex FFTs with zero imaginary part (parity first).
// The inverse FFT uses |ifft(Z)|^2 = |fft(conj(Z))|^2 / N^2 (esp-dsp has no inverse FFT).
#include "dsp_cpw.h"

#include <cmath>
#include <cstring>

#include "dsps_fft2r.h"
#include "edge_model_data.h"

namespace {
constexpr int N = kWinLen;
constexpr int kHalf = N / 2;

alignas(16) float s_fft_table[N];  // sin/cos table, kept internal (no malloc -> never PSRAM)
alignas(16) float s_buf[2 * N];    // complex work buffer: re0, im0, re1, im1, ...
alignas(16) float s_hann[N];
alignas(16) float s_v[N];          // mean-removed vibration

void fft_inplace() {
  dsps_fft2r_fc32(s_buf, N);
  dsps_bit_rev_fc32(s_buf, N);
}

inline float pw(int k) { return s_buf[2 * k] * s_buf[2 * k] + s_buf[2 * k + 1] * s_buf[2 * k + 1]; }

float mean_f(const float* a, int n) {
  double acc = 0.0;
  for (int i = 0; i < n; ++i) acc += a[i];
  return static_cast<float>(acc / n);
}

// log(p + kLogEps * mean(p)), per-window z-score, clip to [-kZClip, kZClip]
void norm_log_spec(const float* p, float* out) {
  const float floor_v = kLogEps * mean_f(p, kSpecBins) + 1e-30f;
  for (int i = 0; i < kSpecBins; ++i) out[i] = logf(p[i] + floor_v);
  const float m = mean_f(out, kSpecBins);
  double var = 0.0;
  for (int i = 0; i < kSpecBins; ++i) {
    const float d = out[i] - m;
    var += static_cast<double>(d) * d;
  }
  const float sd = sqrtf(static_cast<float>(var / kSpecBins));
  for (int i = 0; i < kSpecBins; ++i) {
    const float z = (out[i] - m) / (sd + kEps);
    out[i] = z < -kZClip ? -kZClip : (z > kZClip ? kZClip : z);
  }
}
}  // namespace

bool dsp_cpw_init() {
  if (dsps_fft2r_init_fc32(s_fft_table, N) != ESP_OK) return false;
  // scipy.signal.windows.hann(N, sym=True), evaluated in double like scipy, stored as float32
  for (int i = 0; i < N; ++i) s_hann[i] = static_cast<float>(0.5 - 0.5 * cos(2.0 * M_PI * i / (N - 1)));
  return true;
}

void dsp_cpw_compute(const float* x, float S[2][kSpecBins], int8_t* q) {
  static float raw[kSpecBins], env[kSpecBins];

  const float mu = mean_f(x, N);
  for (int i = 0; i < N; ++i) s_v[i] = x[i] - mu;

  // --- raw channel: Hann-windowed rFFT power, bins k=1..kRawMaxBin pooled into kSpecBins means
  for (int i = 0; i < N; ++i) {
    s_buf[2 * i] = s_v[i] * s_hann[i];
    s_buf[2 * i + 1] = 0.0f;
  }
  fft_inplace();
  for (int b = 0; b < kSpecBins; ++b) {
    double acc = 0.0;
    for (int k = kRawEdges[b] + 1; k <= kRawEdges[b + 1]; ++k) acc += pw(k);
    raw[b] = static_cast<float>(acc / (kRawEdges[b + 1] - kRawEdges[b]));
  }

  // --- CPW squared envelope: unwindowed rFFT, whitened band, analytic signal via inverse FFT
  for (int i = 0; i < N; ++i) {
    s_buf[2 * i] = s_v[i];
    s_buf[2 * i + 1] = 0.0f;
  }
  fft_inplace();
  double mag_acc = 0.0;
  for (int k = 0; k <= kHalf; ++k) mag_acc += sqrtf(pw(k));  // mean |V| over all rFFT bins 0..N/2
  const float floor_v = kCpwFloorRel * static_cast<float>(mag_acc / (kHalf + 1)) + 1e-30f;
  for (int k = 0; k < N; ++k) {
    if (k >= kCpwLoBin && k <= kCpwHiBin) {
      const float mag = sqrtf(pw(k));
      const float g = 2.0f / (mag > floor_v ? mag : floor_v);
      s_buf[2 * k] = s_buf[2 * k] * g;            // Re Z
      s_buf[2 * k + 1] = -(s_buf[2 * k + 1] * g);  // -Im Z: conj for the inverse via forward FFT
    } else {
      s_buf[2 * k] = 0.0f;
      s_buf[2 * k + 1] = 0.0f;
    }
  }
  fft_inplace();
  constexpr float kInvN = 1.0f / N;
  for (int i = 0; i < N; ++i) {
    const float re = s_buf[2 * i] * kInvN, im = s_buf[2 * i + 1] * kInvN;
    s_v[i] = re * re + im * im;  // e[n] (reuses s_v)
  }
  const float emu = mean_f(s_v, N);
  for (int i = 0; i < N; ++i) {
    s_buf[2 * i] = (s_v[i] - emu) * s_hann[i];
    s_buf[2 * i + 1] = 0.0f;
  }
  fft_inplace();
  for (int b = 0; b < kSpecBins; ++b) env[b] = pw(kEnvFirstBin + b);

  norm_log_spec(raw, S[0]);
  norm_log_spec(env, S[1]);

  // --- int8 input: round-half-even(S / scale) + zp, clamped; NHWC interleave
  for (int w = 0; w < kSpecBins; ++w) {
    for (int c = 0; c < 2; ++c) {
      const float r = nearbyintf(S[c][w] / kEdgeInputScale) + static_cast<float>(kEdgeInputZeroPoint);
      q[2 * w + c] = static_cast<int8_t>(r < -128.0f ? -128.0f : (r > 127.0f ? 127.0f : r));
    }
  }
}
