// See dsp_decim.h. Worst-case |acc| = kDecimAbsSum * 32768 < 2^31 (static_assert in dsp_decim_config.h), so the
// int32 accumulator is exact; the arithmetic right shift is the round-half-up of the Python reference (C++20).
#include "dsp_decim.h"

#include <cstring>

void Decim2::reset() {
  std::memset(ring_, 0, sizeof(ring_));
  pos_ = 0;
  warm_ = 0;
  phase_ = 0;
}

int Decim2::push(const int16_t* x, int n, int32_t* out) {
  int n_out = 0;
  for (int k = 0; k < n; ++k) {
    ring_[pos_] = ring_[pos_ + kDecimTaps] = x[k];
    pos_ = (pos_ + 1 == kDecimTaps) ? 0 : pos_ + 1;
    if (warm_ < kDecimDelay) {  // inputs 0 .. D-1 complete no output
      ++warm_;
      continue;
    }
    const int emit = phase_ == 0;  // inputs D, D+2, D+4, ... complete outputs 0, 1, 2, ...
    phase_ ^= 1;
    if (!emit) continue;
    const int16_t* w = ring_ + pos_;  // w[0 .. kDecimTaps-1] = x[i-40 .. i], oldest first
    int32_t acc = 0;
    for (int j = 0; j < kDecimTaps; ++j) acc += static_cast<int32_t>(kDecimTapsQ15[j]) * w[kDecimTaps - 1 - j];
    out[n_out++] = (acc + (1 << (kDecimShift - 1))) >> kDecimShift;
  }
  return n_out;
}
