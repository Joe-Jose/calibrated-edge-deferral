// TFLite Micro runner for the V2 fold-0 INT8 Edge model (firmware/src/edge_model_data.cc).
#pragma once
#include <cstddef>
#include <cstdint>

// Copies the FlatBuffer into 16-byte-aligned internal SRAM, builds the 5-op resolver, allocates tensors.
bool edge_infer_init();

// q_in: 256 int8 (NHWC, 2 * w + c). logits: 3 int8 [Healthy, Outer_Race, Inner_Race]. Returns false on error.
bool edge_infer_run(const int8_t* q_in, int8_t* logits);

size_t edge_arena_used_bytes();  // measured after AllocateTensors
size_t edge_arena_size_bytes();
const void* edge_model_ptr();     // where the model lives at run time
