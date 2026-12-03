# RDNA4 / R9700 optimization proposals — Strata v0.1.30

Date: 2026-09-30. Source: upstream `Niko1221/Strata` @ `30ec18ec7094550fcc594fd948220d511d80464e` (v0.1.30), cloned to `/home/soren/Strata-upstream`.
Probe hardware: AMD Radeon AI PRO R9700 (gfx1201, wave32), ROCm nightly 10.2.0a20260914 at `/opt/rocm`, clang 24.
Probe artifacts: `/home/soren/.hermes/cache/scratch/{builtin_probe,rdna4_isa_probe,wmma_gfx12_probe,wmma_gfx12_matrix}.cu` — all compile and ran on the card.

## What the HIP backend does today

- CUDA-shaped `.cu` kernels compile as HIP via `cmake/hip_backend.cmake` + `include/strata/hip_compat/` shims.
- Hardware-accelerated on RDNA4: `__dp4a` → `v_dot4_i32_iu8` (`__builtin_amdgcn_sudot4`), wave32 shuffle/ballot.
- **Emulated in scalar loops** (`intrinsics.hpp`): `__vsub4`, `__vsubss4`, `__vcmpne4`, `__byte_perm` — 8–12 instructions each. These sit in the IQ3_XXS/IQ dequant hot loops (`iq_kernels.cu`: 28 uses, `native_mmvq.cu`: 14 uses).
- **Compiled out on AMD** (`#if defined(__HIPCC__)` → warp fallback): `mma.sync` + `cp.async` tensor-core path in `qsa_prompt_attn.cu` (long-prompt attention) and TF32 MMA in `qsa_select.cu` (QSA key selection).
- No `cp.async`/`memcpy_async` equivalent used anywhere; no WMMA anywhere.

## Measured ISA facts on gfx1201 (probed, not assumed)

**Present and working:**
- `v_perm_b32` — single-instruction byte permute (the `__byte_perm` equivalent).
- `v_dot4_i32_i8`, `v_bfe_u32`, `v_bfm_b32`, `v_min_u16`, `v_max_u16`, `v_lshlrev_b16`, `v_pack_b32_f16`, `v_add_f16`, `v_fma_f16`, `v_dot2_f32_f16`.
- **gfx12-specific WMMA builtins — all compile AND execute on the R9700** (`wmma_gfx12_matrix` ran clean):
  - `wmma_f32_16x16x16_f16_w32_gfx12` (f16→f32)
  - `wmma_f32_16x16x16_bf16_w32_gfx12` (bf16→f32)
  - `wmma_f16_16x16x16_f16_w32_gfx12` (f16→f16)
  - `wmma_bf16_16x16x16_bf16_w32_gfx12`
  - `wmma_i32_16x16x16_iu8_w32_gfx12` (int8→int32, signed/unsigned flags)
  - `wmma_i32_16x16x16_iu4_w32_gfx12` (int4→int32)
  - `wmma_i32_16x16x32_iu4_w32_gfx12` (int4, K=32)
  - `wmma_f32_16x16x16_fp8_fp8_w32_gfx12` (+ bf8 variants)
- Other gfx12 builtins available: `global_load_tr_b128_v8f16/v8bf16` (transposed 128-bit loads), `s_prefetch_data`, named barriers (`s_barrier_init/join/leave/signal`), `permlane16_var`, `ds_bpermute_fi_b32`, `s_sleep_var`.

**Absent on gfx1201** (RDNA1/2-era packed-byte ops, removed from the ISA):
`v_sub_u8`, `v_add_u8`, `v_sub_u16`, `v_add_u16`, `v_min_u8`, `v_max_u8`, `v_cmp_ne_u8`, `v_add3_u16`, `v_lshl_add_u16`, `v_bfpe_b32`, `v_permlane16_swap`, `v_mat_*`, `v_cvt_pk_bf16_f32`, `v_sadl_u8`.
→ The `intrinsics.hpp` emulation is *necessary*; only `__byte_perm` maps 1:1 to hardware (`v_perm_b32`).

## Proposals, ranked

### P1 — QSA prompt-attention tensor-core path for RDNA4 (`qsa_prompt_attn.cu`)
The sm_80 path (`mma16816` + `cp.async` pipeline) is compiled out on AMD; RDNA4 falls back to the older warp kernel. RDNA4 **has** the equivalent: `wmma_f32_16x16x16_f16_w32_gfx12` (verified executing) + `global_load_tr_b128_v8f16` for transposed K/V staging + `s_prefetch_data`.
- Target: long-prompt prefill. Upstream R9700 numbers: 4K prompt 982 tok/s cold / 1794 warm; 16K 1402/1804. Attention is the scaling term at 16K+.
- The int8 KV decode path already packs int8→half2 exactly for the NVIDIA MMA (`i8x2_to_h2`); the same packing feeds gfx12 f16 WMMA unchanged.
- Effort: medium. Structure exists; it is a port of the fragment loads/stores to the wave32 gfx12 layout (8 f16 per lane, not 4×8-bit NVIDIA fragments).
- Gate: parity vs the existing warp kernel on real shards (pattern already in `tests/hip/`), then `tools/hip/bench_prefill.py` A/B.

### P2 — Grouped-expert decode via `wmma_i32_16x16x16_iu8_w32_gfx12` (`s2_expert_grouped.cu`)
The GPU expert kernel is warp-per-row `__dp4a` gemv over int8 activations × int8 codes. The iu8 WMMA is the same arithmetic, 16×16×16 per instruction, and the K=32 int4 variant matches Q2_0's 2-bit codes after nibble unpack.
- Decode is expert-bound: 48 layers × top-10 experts per token; the cache holds 12,288 slots on the R9700.
- Caveat: gemv is memory-bandwidth-bound, not compute-bound — WMMA wins only when many rows share an activation (the grouped/batched prefill and verify-window paths), not single-row decode. Expect prefill-side and multi-token gains first.
- Effort: medium-high (fragment layout + scale application per 32/64-element group).

### P3 — `v_perm_b32`-based packed-byte emulation in `intrinsics.hpp`
`__byte_perm` → `v_perm_b32` is a direct 1-instruction win (today: 3–4 shifts + masks + or per call). For `__vsub4`/`__vcmpne4`, the 16-bit lanes (`v_min_u16`/`v_max_u16` present) plus permute-based byte replication give a 2–3 instruction form vs the current 8–12-instruction scalar loop.
- This is exactly the overlay we run locally (fast-intrinsics patch, measured +20% decode vs stock v0.1.30: 55.0 → 67.5 tok/s). **Recommend upstreaming it** — the gain is reproduced on two independent machines (ours + the pattern of doplxyz's reports).
- Effort: low. The patch exists (`upgrade-backups/v0.1.30-dda723cd/fast-intrinsics-v0.1.30.patch`) with an exhaustive 262,144-case GPU parity test.

### P4 — QSA select via f16 WMMA (`qsa_select.cu`)
TF32 MMA path is AMD-compiled-out; gfx12 f16/bf16 WMMA replaces it. Smaller win than P1 (indexer is O(n·128) not O(n·2560)), same port pattern. Effort: low-medium.

### P5 — `cp.async`-style staging with `global_load_tr_b128` + `s_prefetch_data`
RDNA4 has no `cp.async`, but transposed 128-bit global loads + data prefetch cover the K/V staging the NVIDIA pipeline uses. Pairs with P1; also applicable to the PLE row reads (currently host-side direct SSD reads).

### P6 — Doorbell store hygiene (`elementwise.cu`)
The RDNA4 L2 quirk (plain store to mapped pinned memory invisible to host until stream sync) is already handled with `volatile` + `__threadfence_system()`. A system-scope atomic store (`atomic_ref`, one instruction) is the documented-clean form; the code comment already lists it as validated. Cosmetic, zero-risk.

### P7 — Expert-cache fill pipeline (`expert_cache.cpp`)
HIP blocking fills do `memcpy → staging → cudaMemcpy` (two copies, synchronous). A double-buffered pinned ring — mmap reader → pinned slot → `cudaMemcpyAsync` on the fill stream — overlaps SSD reads with PCIe and removes the blocking stall at cache-miss tokens. CUDA path already has the queued variant; HIP has only the blocking one.

## What NOT to chase (probed)
- Packed-byte ISA (`v_sub_u8` etc.): **not on the ISA**, emulation is mandatory.
- BF16 scalar ops (`v_add_bf16`, `v_fma_bf16`, `v_cvt_pk_bf16_f32`): absent; use the bf16 **WMMA** for dense projections, scalar f16/f32 elsewhere.
- hipBLASLt tuning: upstream measured 0–3% on gfx1201 (within noise) and ships no gfx1201 table. Our local 32-row profile gives ~4% decode — worth keeping locally, not worth upstreaming as a default.
- Layer-split on a second card: upstream measured it *loses* on R9700+9070XT pairs; skip.

## Suggested order
P3 (upstream the existing patch, lowest risk, measured +20% decode) → P1 (biggest structural win, long-prompt prefill) → P4 → P2 → P7 → P5/P6.
