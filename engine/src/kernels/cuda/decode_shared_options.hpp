#pragma once

#include <cstdint>

namespace strata::kernels::decode_shared {

inline bool enabled(const char* value) {
    return value && value[0] == '1' && value[1] == '\0';
}

enum class DownPath { baseline, simt, tc };

constexpr DownPath down_path(bool fuse, bool tc, bool simt, int n_tok) {
    if (!fuse || n_tok < 1 || n_tok > 16) return DownPath::baseline;
    if (tc) return DownPath::tc;
    return simt && n_tok <= 8 ? DownPath::simt : DownPath::baseline;
}

}  // namespace strata::kernels::decode_shared

namespace strata::kernels {
bool dense_i8_tc_pair_swiglu(const void* gate, const void* up, const void* xq, float* y,
                              int n_in, int n_out, int n_tok, void* stream);
void decode_shared_quantize_gate(const float* x, void* xq, const uint16_t* w, float* g,
                                 int n_tok, void* stream);
decode_shared::DownPath decode_shared_down_path(const void* weights, int n_tok);
void decode_shared_down_simt(const void* weights, const void* xq, float* y, float* g, int n_tok, void* stream);
void decode_shared_down_tc(const void* weights, const void* xq, float* y, const float* g, int n_tok, void* stream);
}
