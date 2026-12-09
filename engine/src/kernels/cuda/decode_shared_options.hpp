#pragma once

namespace strata::kernels::decode_shared {

inline bool enabled(const char* value) {
    return value && value[0] == '1' && value[1] == '\0';
}

}  // namespace strata::kernels::decode_shared

namespace strata::kernels {
bool dense_i8_tc_pair_swiglu(const void* gate, const void* up, const void* xq, float* y,
                              int n_in, int n_out, int n_tok, void* stream);
}
