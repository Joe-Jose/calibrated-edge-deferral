// Streaming /2 half-band decimator for the IIS3DWB: 26.667 kHz int16 samples -> 13.333 kHz int32 (input LSB units).
// Bit-exact port of ml/src/dsp/decim.py (decimate2_q15 / Decim2Stream): integer arithmetic only, pure C++
// (no ESP-IDF headers), so the same file builds on the host for pytest and on the ESP32-S3.
//   y[n] = (sum_j h[j] * x[2n + D - j] + 2^(S-1)) >> S,   x[i < 0] = 0 after reset()
// Output n is emitted when input 2n + D arrives (D = kDecimDelay): after the first D inputs, one output per 2 inputs.
// Taps: 41-tap Kaiser(5) half-band (scipy resample_poly(x, 1, 2) design) in Q15; see PHASE1_SPEC sec 14.5.
#pragma once
#include <cstdint>

#include "dsp_decim_config.h"

class Decim2 {
 public:
  Decim2() { reset(); }
  void reset();
  // Consumes n samples and writes the outputs that became available to out (at most n / 2 + 1). Returns the count.
  int push(const int16_t* x, int n, int32_t* out);

 private:
  int16_t ring_[2 * kDecimTaps];  // every sample stored twice, so the last kDecimTaps samples are contiguous
  int pos_;                       // next write slot in [0, kDecimTaps)
  int warm_;                      // samples consumed, saturating at kDecimDelay
  int phase_;                     // 0: the next sample completes an output
};
