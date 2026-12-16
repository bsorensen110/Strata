# E1b4 engine consumer status

Status: blocked. The remote consumer, R12 recovery, and required identity and
replay proofs are not implemented. The verifier still executes the existing
local path; this is not the requested same-function off-state identity proof.

## What changed

The existing LST1 bridge now rejects split sessions and incompatible GDN
convolution and QSA pool/indexer dimensions before touching state. The local
extra-state slot numbering depends on the stage end
(`engine/src/kernels/cuda/loop_adapter.cu:2025-2053`), whereas the bridge's
slots are based on the full model. Accepting a partial stage could serialize
the wrong pass. Its fixed-sized copies also require the exact matching
geometry. `engine/tests/core/loop_state_bridge_test.cpp` exercises rejection
of these layouts; the bridge remains unconnected to the verifier.

## Handoff and recovery prerequisites

- The candidate traversal in `engine/src/core/verify.cpp:5137-5149` runs while
  constructing a graph, not once per request: `capture()` begins stream
  capture and calls `record_window()` at `:5510-5521`; actual windows launch
  the graph at `:6360`. A synchronous host `loop_carry` at that traversal
  cannot consume per-window activations, and a capture exclusion there would
  leave the normal path ineligible. A runtime graph partition/handoff and
  rejoin is needed, including a way to invoke the same local pass for replay.
- `RemoteExperts` also writes the channel request mailbox and maintains its
  own sequence (`engine/src/core/remote_experts.cpp:1490,1679-1680`).
  `LoopClient` requires exclusive mailbox ownership for its lifetime
  (`adapters/strata/wire/strata/seabraid/loop_client.hpp:27-32`); being on the
  verifier thread alone does not make the existing expert client stop using
  that mailbox. A shared fence/sequence ownership scheme is needed.
- The requested T1/T2 details do not match the current read-only helper/client
  contract. A timeout, malformed response or echo drift immediately poisons
  `LoopClient`; `ready()` refuses further requests and `loop_abort()` calls
  `ready()` (`loop_client.hpp:126-167,283-293`). Thus a second malformed
  response on that client, or an abort sent through it after a timeout, cannot
  occur. A stale generation is rejected before cancel by the helper
  (`compat/strata/strata-ext/src/helper_serve.cpp:285-300,357-359`).
  `LoopSession::cancel` discards pending work, not an engine-visible
  checkpoint/suffix-replay protocol (`loop_session.cpp:806-818`). Recovery
  requires a specified poisoned-channel and stale-generation disposition rather
  than pretending these cases continued remotely.
- A single helper `LoopSession` has one active generation/pass bank;
  bootstrap requires a newer generation (`loop_session.cpp:617-631`) and
  passes must match the bootstrapped bank (`helper_serve.cpp:297-300`).
  Multi-extra-pass handoff therefore needs an explicit per-pass bank/session
  strategy; alternating pass requests through one active bank is not valid.
- The consumer also needs the engine-owned bootstrap snapshot, bounded
  per-token anchor ring, local-only generation latch, and commit-echo ledger
  wired to the actual verifier commit. None is present. The existing bridge's
  helper-parser cross-fixture remains unverified. A fake state machine would
  not establish bit-exact replay through the production traversal.

The helper's QSA path still lacks RoPE handling
(`compat/strata/strata-ext/src/loop_qsa_cuda.cu:215-256`), so resource-probe
success does not establish production inference correctness. Keep the remote
path disabled until these contracts and executor validation are resolved.

## Validation

`strata` and `loop_state_bridge_test` built successfully. The filtered engine
CTest selected 370 tests: 364 passed, 6 skipped, none failed. The excluded
GPU-heavy tests match the E1b4 expression and were excluded due to the prior
environment VRAM failures. Seabraid host CTest passed 59/59. No engine or
helper executable was launched.
