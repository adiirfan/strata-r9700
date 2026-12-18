// src/mistral5/m5_cpu.hpp - strata-mistral5's CPU side: the routed experts the card does not hold (see m5_cpu.cpp)
#pragma once
#include <cstdint>

namespace m5_cpu {

// one MXFP4 matrix as the engine stores it: rows of n_in / 2 nibble bytes (q; a 32-value block is 16 bytes, low nibbles
// values 0-15, high 16-31), and n_in / 32 scale bytes a row (e)
struct Mat { const uint8_t* q; const uint8_t* e; };
// a routed expert: up (n_ff x n_in) and down (n_in x n_ff), no gate, no biases
struct Expert { Mat up, down; };

// the worker threads (0: one per physical core); once
void init(int threads);
// workers spin while a writing step is under way, sleep otherwise
void set_active(bool active);
// y (n_in) = sum_k w[k] * down_k(relu2c(up_k x)), relu2c(v) = relu(c tanh(v / c))^2
void moe(const float* x, int n_in, int n_ff, int n, const Expert* ex, const float* w, float clamp, float* y);
// R rows (up to 4) at once: y[r] = sum_u w[u * R + r] * down_u(relu2c(up_u x[r])) over nu experts, each expert's weights
// read once for the rows that chose it (w[u * R + r] != 0)
void moe_rows(int R, const float* const* x, int n_in, int n_ff, int nu, const Expert* ex, const float* w, float clamp, float* const* y);

}  // namespace m5_cpu
