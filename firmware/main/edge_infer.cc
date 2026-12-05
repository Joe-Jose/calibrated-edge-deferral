#include "edge_infer.h"

#include <cstring>

#include "edge_model_data.h"
#include "esp_heap_caps.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

namespace {
constexpr size_t kArenaSize = 64 * 1024;  // upper bound; the measured use is reported
alignas(16) uint8_t s_arena[kArenaSize];   // .bss = internal DRAM
uint8_t* s_model = nullptr;
tflite::MicroInterpreter* s_interp = nullptr;
}  // namespace

bool edge_infer_init() {
  s_model = static_cast<uint8_t*>(
      heap_caps_aligned_alloc(16, g_edge_model_data_len, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
  if (!s_model) return false;
  memcpy(s_model, g_edge_model_data, g_edge_model_data_len);

  const tflite::Model* model = tflite::GetModel(s_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) return false;

  static tflite::MicroMutableOpResolver<5> resolver;
  if (resolver.AddAveragePool2D() != kTfLiteOk || resolver.AddConv2D() != kTfLiteOk ||
      resolver.AddFullyConnected() != kTfLiteOk || resolver.AddMaxPool2D() != kTfLiteOk ||
      resolver.AddReshape() != kTfLiteOk)
    return false;

  static tflite::MicroInterpreter interp(model, resolver, s_arena, kArenaSize);
  if (interp.AllocateTensors() != kTfLiteOk) return false;
  TfLiteTensor* in = interp.input(0);
  TfLiteTensor* out = interp.output(0);
  if (in->type != kTfLiteInt8 || in->bytes != 2 * kEdgeSpecBins || out->type != kTfLiteInt8 ||
      out->bytes != kEdgeNumClasses)
    return false;
  s_interp = &interp;
  return true;
}

bool edge_infer_run(const int8_t* q_in, int8_t* logits) {
  memcpy(s_interp->input(0)->data.int8, q_in, 2 * kEdgeSpecBins);
  if (s_interp->Invoke() != kTfLiteOk) return false;
  memcpy(logits, s_interp->output(0)->data.int8, kEdgeNumClasses);
  return true;
}

size_t edge_arena_used_bytes() { return s_interp ? s_interp->arena_used_bytes() : 0; }
size_t edge_arena_size_bytes() { return kArenaSize; }
const void* edge_model_ptr() { return s_model; }
