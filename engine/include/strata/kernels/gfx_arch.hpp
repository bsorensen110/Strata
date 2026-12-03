// include/strata/kernels/gfx_arch.hpp - which AMD architecture names the gfx11 matrix-core code (and the gfx12 native
// prompt-expert kernels) was built for.
//
// The WMMA kernels select their intrinsic with `#if defined(__gfx1100__) || ... || defined(__gfx1151__)`: a gfx11 part
// outside that list (gfx1152, ...) gets an empty or trapping body.  The runtime gates therefore match the SAME
// list, not the "gfx11" prefix, so such a part falls back to hipBLASLt / the portable kernels instead of launching code
// that is not there.  Pure string matching (no HIP headers), usable from host code of any build.
#pragma once

#include <cstddef>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {

/// `gcn` is hipDeviceProp_t::gcnArchName ("gfx1151", or "gfx1151:sramecc-:xnack-"): true when it is exactly `name`.
inline bool gfx_arch_is(const char* gcn, const char* name) {
    if (gcn == nullptr) return false;
    const std::size_t n = std::strlen(name);
    return std::strncmp(gcn, name, n) == 0 && (gcn[n] == '\0' || gcn[n] == ':');
}

/// Discrete RDNA3 desktop / workstation GPUs (RX 7900 XTX / XT / GRE / W7900 = gfx1100,
/// RX 7800 XT / 7700 XT = gfx1101, RX 7600 / 7600 XT = gfx1102).
inline bool gfx_arch_is_discrete_rdna3(const char* gcn) {
    return gfx_arch_is(gcn, "gfx1100") || gfx_arch_is(gcn, "gfx1101") || gfx_arch_is(gcn, "gfx1102");
}

/// The gfx11 targets the matrix-core kernels (prompt GEMM / attention / scorer / fused experts) are compiled for.
inline bool gfx_arch_is_gfx11_wmma(const char* gcn) {
    return gfx_arch_is(gcn, "gfx1100") || gfx_arch_is(gcn, "gfx1101") || gfx_arch_is(gcn, "gfx1102") || gfx_arch_is(gcn, "gfx1103") ||
           gfx_arch_is(gcn, "gfx1150") || gfx_arch_is(gcn, "gfx1151");
}

/// The gfx12 (RDNA4) targets the gfx12 matrix-core kernels are compiled for (`#if defined(__gfx1200__) ||
/// defined(__gfx1201__)`): the R9700 / 9070 (XT) are gfx1201, the 9060 (XT) gfx1200.
inline bool gfx_arch_is_gfx12_wmma(const char* gcn) { return gfx_arch_is(gcn, "gfx1200") || gfx_arch_is(gcn, "gfx1201"); }

/// Strix Halo (Ryzen AI Max, RDNA3.5): the part the gfx1151 defaults (docs/STRIX_HALO.md) are measured on.
inline bool gfx_arch_is_gfx1151(const char* gcn) { return gfx_arch_is(gcn, "gfx1151"); }

/// RDNA4 (Radeon AI PRO R9700 = gfx1201, RX 9070 / 9070 XT = gfx1201, RX 9060 = gfx1200).
inline bool gfx_arch_is_gfx12(const char* gcn) { return gfx_arch_is(gcn, "gfx1200") || gfx_arch_is(gcn, "gfx1201"); }

/// Parses an explicit column threshold (1..16) from `STRATA_RDNA_Q80_WMMA_MIN_COLS`; returns 0 if unset/invalid.
inline int parse_rdna_q80_wmma_min_cols_override(const char* min_cols_env) noexcept {
    if (min_cols_env == nullptr || min_cols_env[0] == '\0') return 0;
    long v = 0;
    for (const char* p = min_cols_env; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return 0;
        v = v * 10 + (*p - '0');
        if (v > 16) return 0;
    }
    return (v >= 1 && v <= 16) ? static_cast<int>(v) : 0;
}

/// Minimum verify-window columns before dispatching Q8_0 Wave32 WMMA (default 8; opt-in 4 via
/// STRATA_HIP_Q80_WMMA_PAD=1, or 1..16 via STRATA_RDNA_Q80_WMMA_MIN_COLS).
inline int parse_rdna_q80_wmma_min_cols(const char* min_cols_env, const char* pad_env) noexcept {
    if (const int ov = parse_rdna_q80_wmma_min_cols_override(min_cols_env); ov > 0) return ov;
    if (pad_env != nullptr && pad_env[0] == '1' && pad_env[1] == '\0') return 4;
    return 8;
}

inline int rdna_q80_wmma_min_cols() noexcept {
    return parse_rdna_q80_wmma_min_cols(std::getenv("STRATA_RDNA_Q80_WMMA_MIN_COLS"),
                                        std::getenv("STRATA_HIP_Q80_WMMA_PAD"));
}

/// True when Q8_0 Wave32 WMMA is enabled: STRATA_RDNA_Q80_WMMA=0 disables; STRATA_RDNA_Q80_WMMA=1,
/// STRATA_HIP_Q80_WMMA_PAD=1, or a valid STRATA_RDNA_Q80_WMMA_MIN_COLS opts in directly; otherwise
/// falls back to `base_rdna_enabled` (STRATA_RDNA_Q6K=1 / STRATA_HIP_FAST_DEC=1).
inline bool rdna_q80_wmma_gate_enabled(bool base_rdna_enabled, const char* wmma_env,
                                       const char* min_cols_env, const char* pad_env) noexcept {
    if (wmma_env != nullptr && wmma_env[0] == '0') return false;
    if (wmma_env != nullptr && wmma_env[0] == '1' && wmma_env[1] == '\0') return true;
    if (parse_rdna_q80_wmma_min_cols_override(min_cols_env) > 0) return true;
    if (pad_env != nullptr && pad_env[0] == '1' && pad_env[1] == '\0') return true;
    return base_rdna_enabled;
}

}  // namespace strata::kernels
