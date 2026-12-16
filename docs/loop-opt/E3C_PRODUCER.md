# E3c bootstrap producer

Status: partial; no verifier capture hook or helper consumer is connected.
The host producer is not an executable parity arm.

## Implemented

`engine/include/strata/core/loop_bootstrap_v2.hpp` provides a gated LSB2/RCP1
serializer around the existing `loop_state_serialize`, and an LPH2 position
serializer plus a bounds-checked fixed-offset reply writer. Disabled calls
write zero bytes and do not touch the output. The resolved-config entry point
uses `strata::kernels::rope_scaling()`: this is the same value that
`engine/src/program/generate.cpp:6668-6724` resolves/sets and
`engine/src/core/layer.cpp:1379-1388` uses to build the actual table. The
producer refuses scaled RoPE, unsupported rotation width, and all session
layouts rejected by the existing LST1 bridge. `table_rows` is the session's
actual `max_cells`; the current bridge intentionally supports only 16384.
The callback must finish device-to-host copies before image publication.

The vendored helper fixture is
`engine/tests/core/data/e3b_v2_wire_golden.txt`, identical to the file at
Seabraid commit `07b153cda`, git blob `17e882121e4b632a48fb5c5f2a3efc6bd0aca321`,
SHA-256 `835ae3990cb139a9b0fe40ea4a20fd9ea9bfe10ca31215719594f529f6c8c271`.
`loop_v2_fixture_hash` verifies that hash. `loop_state_bridge_test` compares
producer envelope, config, and position bytes to the fixture and, when an
E3b helper source is configured, compiles the helper's actual `loop_session`
parser into the host test and parses the producer's output. It tests a
non-default process-resolved base, disabled buffers, scaled RoPE rejection,
stale position and reply bounds. It does not run device copies or a verifier
window. The fixture contains envelope/config/position bytes, not a complete
181 MB state image; the inner LST1 host test remains separate.

## Contract offset issue requiring Seabraid re-pin

The pinned E3b contract chooses `loop_reply + 655360` for LPH2. The actual
v13 layout allocates `window_max_t * loop_hc * hidden * 4 + 16384` bytes
for the reply before page alignment
(`adapters/strata/wire/strata/seabraid/channel_layout.hpp:395-419`). With
hidden=2560, HC=4 and `window_max_t=8`, the reply-to-miss-control span is
344064 bytes, so the fixed offset is 311296 bytes **past** that boundary.
With `window_max_t=16`, the 48-byte golden LPH2 fits. The host test computes
both layouts through `seabraid::Layout::of` and checks refusal. Capacity must
be the *actual* reply region span, not the full mapping or an assumed 16K
tail. The sender must not publish a request if this check fails.

Proposed contract delta for the Seabraid owner: either explicitly require
`window_max_t=16` for position-v2 admission or negotiate a position offset
computed from the actual allocated activation maximum; update helper parser,
client, and tests together. The helper tree was read-only for E3c, so its
contract was not modified here. The fixed-offset writer is usable only when
the actual span covers the complete LPH2 image.

## Parity capture format and missing hook

The intended capture artifact follows
`compat/strata/tools/loop_capture.py` and
`docs/loop-opt/W2C_GDN_CAPTURE.md` in Seabraid: a fresh directory, canonical
`seabraid-loop-capture-v1` JSON manifest with metadata
`model_sha256`, `adapter_sha256`, `engine_commit`, `geometry`, `quantization`,
`window_length`, `n_keep`; records keyed by generation, pass, layer, position,
stage, token, accepted_prefix and phase, with dtype, shape, payload file,
byte count and SHA-256. `activation_current` and `activation_previous` are
FP32 `[T,4,2560]`; final extra-core output can use `layer_output` at the
last layer, with phase and position specified by the harness. A bootstrap
image needs a separately agreed manifest extension/sidecar: the current W2c
record schema has no LSB2/bootstrap stage. Do not label an arbitrary stage as
bootstrap or claim the existing reader consumes an unregistered extension.

No P4 exporter exists yet. The local verifier builds `record_window` under
stream capture (`engine/src/core/verify.cpp:5491-5524`) and reuses the graph
at runtime (`:6334-6360`). Its anchor, previous and result live in reused
device buffers at pass boundaries (`:2627-2648,5070-5085,5137-5149`); reading
them during graph construction would capture no live token data. A correct
opt-in exporter needs pass-indexed device-to-host staging copies recorded in
the graph, a pre-window snapshot of the appropriate pass state, completion
fences and lifetime management across graph reuse, verdict-dependent `n_keep`
metadata, a non-overwriting artifact publisher, and a W2c bootstrap sidecar
agreement. Neither a capture directory writer nor these device hooks are
implemented. No `STRATA_LOOP_REMOTE` or parity mode is added to the hot path.
The requested capture-off **same-function launch-order/output fixture** is
also absent; untouched verifier code and disabled serializer tests are not
that proof.

## Parity-window prerequisites

Before any authorized window, finish the graph-safe capture exporter and
off-state proof, settle the bootstrap sidecar and fixed-offset contract,
check helper QSA readiness/position-v2 and selected geometry, and validate
actual device-to-host state/image bytes against the helper parser. The window
script must then set `STRATA_LOOP_REMOTE=1`, the eventual explicitly named
parity-capture mode and a new empty capture directory, and record
model/adapter hashes, engine revision, unscaled resolved RoPE, session context,
per-pass position records and accepted prefix. No name or command for the
unimplemented mode is promised.
