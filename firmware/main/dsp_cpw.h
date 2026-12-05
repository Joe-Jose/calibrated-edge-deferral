// V2 DSP on the ESP32-S3: 4096 vibration samples (13.333 kHz) -> S (2 x 128) float -> int8 model input.
// Exact port of ml/src/dsp/features.py DSPFeatureExtractor (profile v2: rel_floor log, CPW envelope).
#pragma once
#include <cstdint>

#include "dsp_v2_config.h"

// Must be called once (inits the esp-dsp FFT table and the Hann window). Returns false on failure.
bool dsp_cpw_init();

// x: kWinLen float32 samples. S: [2][kSpecBins] (0 = log raw, 1 = log env), z-scored and clipped.
// q: 2 * kSpecBins int8 model input in NHWC order, element (w, c) at 2 * w + c.
void dsp_cpw_compute(const float* x, float S[2][kSpecBins], int8_t* q);
