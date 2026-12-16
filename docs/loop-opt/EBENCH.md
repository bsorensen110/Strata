# E-BENCH: standalone engine loop-pass oracle

Status: **blocked; no executable target is added.** The current engine has no
standalone, uncaptured layer-range traversal that accepts an activation and a
loop-state image, executes one complete extra core pass, and returns the
result. Emitting an LPB1 file without that execution path would create
success-shaped but invalid parity data.

## Fixture input contract

The fixture directory is intended to contain:

| File | Contract |
| --- | --- |
| `geometry.json` | `T`, `hidden` (2560), `hc` (4), `layers` (`[16,32)`), `theta`, `n_rot` (64), `scaling` (`none` for the supported v2 producer), `table_rows`, `pack_dir`, `adapter_path`, and `pos0`. Paths are resolved relative to the fixture directory unless absolute. |
| `act.f32` | Exactly `T * 4 * 2560` little-endian FP32 values, row-major `[T,4,2560]`; this is the input residual at the selected traversal boundary. |
| `state.bin` | The complete LSB2 v2 bootstrap image: 24-byte LSB2 envelope, unchanged LST1 image, then the 32-byte RCP1 block. The LST1 layout and serializer are `engine/include/strata/core/loop_state_bridge.hpp` and `loop_bootstrap_v2.hpp`. |
| `pos.bin` | LPH2 v2: 32-byte header and `T` 16-byte `{logical_cell, position_base}` records. Validate generation/pass against LST1 and `position_base + logical_cell == pos0 + token`, with contiguous cells and a common base. |

`pack_dir` is to be measured/loaded through the engine's production
`WeightTable` path; `adapter_path` through `loop_adapter_load`. A bench must
not implement a second GGUF, pack, or safetensors decoder.

## LPB1 output contract is unpinned

No LPB1 output header or payload definition is present in the pinned Seabraid
tree available for this task; searches of its loop-opt docs and adapter source
found no `LPB1`, `loop-bench`, or `pass1.bin` definition. The request refers to
an “S2 spec” without a path or byte layout. Therefore the engine cannot claim
symmetry or safely choose the fields, byte order, output stage, or payload
semantics for `pass1.bin`. The Seabraid owner must provide/pin the exact LPB1
byte contract (including which residual boundary is serialized) before either
side writes comparable artifacts. Do not invent a private variant.

## Execution seam census

The verifier's loop plan is expanded in `engine/src/core/verify.cpp:2611-2612`;
its `pre`/`post` traversal functions are local lambdas at `:2627` and `:4691`,
and the schedule executes at `:5140-5149`. They are part of
`Verifier::record_window`, not exported as a callable pass function.
`Verifier::capture` begins graph capture at `:5491` and invokes
`record_window` while the stream is capturing at `:5521`. `Verifier::run`
calls `capture(T, err)` before graph execution (`:6158` onward), and accepts
token IDs rather than an injected `[T,4,2560]` residual. Thus calling the
verifier would violate the no-verifier/no-graph requirement and would not
consume the requested activation fixture.

`engine/src/kernels/cuda/loop_adapter.cu:2184` and `:2256` implement
workspace-entry and cross-pass mixer kernels; they do not traverse the
GDN/QSA/MoE layer sequence. The other host traversal,
`session_loop` (`engine/src/core/session.cpp:709-714`), explicitly refuses
uncaptured `SessionGraphs`; those graphs are constructed by
`session_capture` (`:317-325`). It also requires a doorbell/pool path for
MoE. This is not a no-graph substitute.

Production loader entry points are `WeightTable::pool_bytes` and `WeightTable::load`
(`engine/src/core/weights.cpp`; called from `engine/src/program/generate.cpp:6992-7043`),
and `loop_adapter_load` (`loop_adapter.cu:1821`, called from
`generate.cpp:6831`). Reusing them still does not supply the missing
uncaptured traversal, state/activation injection point, or expert-pool
execution context.

## VRAM footprint known from current loader geometry

For the state subset represented by the bridge, the persistent extra-pass
state is:

```text
12 * 3,268,608 B GDN + 4 * 35,671,044 B QSA = 181,907,472 B
```

For the maximum `T=16` input activation:

```text
16 * 4 * 2,560 * sizeof(float) = 655,360 B
```

The known subtotal is **182,562,832 B (174.105 MiB)**, excluding output,
scratch, shared base-session state, dense weights, expert residency, and
adapter allocations. The serializer's LST1 state image is 181,908,024 bytes
including its manifest/records; that is the host bootstrap representation,
not an additional device allocation.

There is no honest single minimum-free-VRAM number without the fixture's pack,
adapter, context, expert-cache plan, and verifier-arena size. The complete
budget must use `WeightTable::pool_bytes` (production pack geometry),
`session_bytes` / `session_loop_extra_bytes` (`engine/src/core/session.cpp:56-92`),
`Verifier::arena_bytes` (`verify.cpp`, public declaration in `verify.hpp`),
plus the expert tier and adapter allocations. The engine's load path allocates
the dense arena before session/cache allocations (`generate.cpp:6992-7043`).
Do not treat the fixed 174.105 MiB subtotal as sufficient free VRAM.

## Required unblock

Extract or add an engine-owned uncaptured range-pass API that accepts the
production `WeightTable`, adapter, session state, `[16,32)` range, activation
and positions; executes each layer's real pre/pool/post work in order; and
returns the agreed pass boundary without constructing a verifier/session
graph. Then pin LPB1 in Seabraid and engine documentation together, implement
the production loaders and output/digests, and add the requested dry-run and
device test coverage. Until then, no `loop_bench` target or `pass1.bin`
producer is registered.
