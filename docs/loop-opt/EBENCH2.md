# E-BENCH2: eager loop-pass work

Status: **partial**. `engine/tools/loop_bench/lpb1.hpp` implements the LPB1
encoder and `loop_bench_lpb1_test` checks its bytes and refusals without a
device. There is no `loop_bench` executable, eager pass API, fixture maker,
dry-run validator, or gate-off identity recording. The encoder has no serving
call site and does not emit a pass file on its own.

## Shared fixture and output

The helper's `docs/loop-opt/BENCH_FORMAT.md` at Seabraid commit `2482847ac`
now defines LPB1 and the fixture. The input directory is `inputs/`, containing
`geometry.json`, `activations.bin`, `state.lsb2`, `rope.rcp1`, and
`positions.lph2`. The JSON contains exactly the six unsigned fields `tokens`,
`pass`, `generation`, `pos0`, `hidden`, and `expert_slots`; the activation
file contains **both** current and previous FP32 `[T,4,2560]` images. The
bootstrap embeds RCP1 and the sidecar must match. See the helper's production
reader at `compat/strata/strata-ext/src/helper_loop_bench.cpp:44-103,233-265`.

This differs from the requested geometry JSON with model paths and RoPE fields
and from the previous single-image `act.f32` proposal. The helper explicitly
rejects unknown geometry keys. Both `R_anchor` and `R_mprev` are needed:
`loop_workspace_entry` and `loop_cross_pass_mixer` consume them in
`engine/src/core/verify.cpp:2638-2648` and
`engine/src/kernels/cuda/loop_adapter.cu:2184-2207,2256-2284`. A compatible
generator must write the helper's exact input layout; model paths and the
GGUF-derived RoPE metadata need a separately agreed sidecar or tool arguments,
not extra fields in `inputs/geometry.json`.

LPB1 is a 32-byte little-endian header followed by FP32
`[tokens,4,2560]` reply bytes. The encoder takes already-little-endian
payload bytes, rejects missing keys or mismatched geometry, and leaves its
output unchanged on refusal. The host test checks an exact header, payload
preservation, invalid sizes and the maximum 16-token image. The helper also
defines `stages.bin` (STG1); this work does not emit stage records or
`digests.json`.

## Eager traversal: remaining implementation

Use the verifier's actual pre/post schedule rather than a second
implementation of GDN, QSA or MoE. Its loop plan and local lambda bodies are
at `engine/src/core/verify.cpp:2611-2612,2627,4691,5140-5149`. Capture calls
`record_window` after `cudaStreamBeginCapture` (`:5491-5522`). Merely calling
that function eagerly would also stage token embeddings, traverse the entire
schedule, and enqueue the head and handoff, rather than one injected core
pass. The pass needs the full-model schedule's pass-1 state ordinals
(`loop_adapter.cu:1990-2074`, `verify.cpp:2986,3393`), the independent
anchor and previous images, logical-cell and position-base staging, and
materialized output before coda.

For expert misses, choose **host-side doorbell service**, not pre-raising
flags. Each layer's `pre` publishes its actual router inputs and IDs
(`verify.cpp:4518-4550`); `post` can wait for the corresponding CPU/PCIe
results (`:4870-4985`). The existing host loop waits for each sequence,
invokes the pool with those inputs, publishes the expert plan and releases
flags (`:6396-6555` onward). Pre-raising the flags without computing those
rows could combine stale or uninitialized expert outputs. An eager version
must preserve that handshake and its timeout/error cleanup while a worker
submits the same pre/post launches, with an explicit fence before returning.

The implementation must also account for loop adapter execution context and
all side-stream dependencies, not just launch calls on a nominal stream.
`stage_inputs` currently fills position arrays from `pos0+t`
(`verify.cpp:5883-5924`); LPH2 permits a distinct logical cell and position
base. The range-pass API must stage those separately and reject unsupported
position geometries rather than silently conflate them.

No shared traversal extraction was committed: its required gate-off proof is
not yet available. A valid proof must record the pre-change kernel launch
order **and outputs**, then run the gate-off capture path through the same
refactored function and compare both against that baseline. A mock recording
only the outer `pre`/`post` loop is not a kernel launch/output proof. The
baseline cannot be obtained from the current host tests alone; this task
prohibits a device pass while production holds VRAM.

## Footprint and validation

`WeightTable::pool_bytes` computes the selected pack's dense arena
(`engine/src/core/weights.cpp:95`); `session_bytes` and
`session_loop_extra_bytes` size base and extra state (`session.cpp:56-92`);
`Verifier::arena_bytes` prices its scratch (`verify.hpp`). Add the actual
adapter, expert tier, output, and runtime allocations to those values.
The [E-BENCH census](EBENCH.md) gives the known **182,562,832 B** subtotal
for one extra-pass state bank and a 16-token input; it is not sufficient
free VRAM for the eventual tool.

The existing build was reconfigured with `STRATA_WITH_LOOP_BUILD=ON`
(previously OFF) for `flash_next` HIP/gfx1201. The `strata` target and five
targeted host tests built and passed. Filtered CTest selected 375 tests:
369 passed, 6 skipped, none failed. Besides the requested GPU exclusions,
`runtime_options_test` and `seabraid_retier_argv` were excluded because they
launch the engine. A full default-target build was attempted but
`seabraid-helper-xvendor` failed to link against the concurrently updated
Seabraid helper's loop symbols; the `strata` target itself linked. No device
pass or engine launch was performed.
