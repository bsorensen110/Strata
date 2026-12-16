# E1b5: runtime handoff design

Status: blocked on a HIP verifier runtime pass boundary. No remote consumer,
recovery implementation, or off-state identity proof is added. This design is
for the HIP build in the brief, not an assertion that every Strata backend
uses graphs. Seabraid source citations below refer to committed revision
`246828b`, not concurrent uncommitted work in that separate tree.

## D1: capture census and verdict

There is **no uncaptured full verify-window traversal in the HIP/CUDA
verifier**. The only calls to `record_window` in `engine/src/core/verify.cpp`
are:

- `capture`, `:5491-5524`: an already-captured variant returns immediately;
  otherwise stream capture starts before `record_window`. An error starting
  capture returns failure rather than executing the window eagerly.
  `run`, `:6198-6218,6334-6360`, selects and launches a captured tree,
  resident, or nonresident graph. `prelaunch`, `:6064-6088`, requires and
  launches an already captured graph. These variants, including cyclic/split
  and tree selection, are not eager windows.
- `capture_batch`, `:7427-7457`: batch and mirror variants also invoke
  `record_window` only inside capture. `stage_batch`, `:8260-8299`, requires
  that capture; `run_slot_rows`, `:8425-8426`, launches it.
  Deferred and pipelined batch paths launch captured graphs at
  `:7789-7852,7935-7967,8935-8937`.
- `capture_all`, `:9193-9210`, prepares graphs for pipelining, and `pl_launch`,
  `:9260-9302`, requires and launches one. A first-window upload failure
  falls back to uploading on first **graph launch**, not eager execution
  (`:5654-5665`). Pre-capture table warmup at `:1852` is not a window.
  `prepare`, `:8239-8256`, returns capture failure/VRAM status rather than
  executing an eager fallback. Shared-expert fallback `:988-1030,6519-6526`
  is a part of graph servicing, not an uncaptured whole-window traversal.
  `STRATA_GRAPH_PRIO`, `STRATA_BATCH_GRAPH_UPLOAD`, graph eviction, tree,
  bypass, and resident/nonresident selection choose graph properties or banks;
  none is an eager-window switch.

`engine/sycl/src/core/verify.cpp:92-98,2367-2371,2767,2877-2879` does have
an eager window under `STRATA_VERIFY_EAGER` (presence) or
`STRATA_SYCL_NO_GRAPH` (as parsed there), with stepped mode excluded.
It is a separate SYCL implementation, not the requested HIP verifier.
Metal's `window_run` branch (`engine/src/core/verify.cpp:6144-6164`) and the
q4lite engine are likewise different implementations, not HIP alternatives.

Consequently D4 is not implemented. The v1 non-captured-window eligibility
precondition cannot be met on the target backend. No performance effect is
claimed: the T=2 remote arm must measure window latency, throughput, capture
and transfer overhead in an authorized window against the same local setup.
Here T=2 denotes two loop passes, not necessarily a two-token verify window.

## Runtime graph restructure to implement next

1. Keep the existing graph bank and launch path byte-for-byte unchanged when
   `STRATA_LOOP_REMOTE` is unset, including capture and commit selection.
   Gate-on eligibility is checked before any capture/launch decision, per
   attach and generation, and declines to that same local graph before any
   remote mutation. Exclude tree, batch, cyclic or layer split, prelaunch,
   pipelining, capture-incompatible hooks and unsupported geometry. Account
   for asynchronous prior commit with `wait_commit` before snapshot.
2. Refactor the *existing* plan traversal and commit construction, without
   changing local order, into graph-recordable ranges: prefix through pass 0;
   one complete `[16,32)` extra-pass range per pass; and coda/head. Preserve
   `pre`/`post` ordering and all stream dependencies. The prefix must stop
   after `R_anchor` and pass-0 `R_mprev` are materialized
   (`verify.cpp:5070-5085`) and **before** the next pass's workspace entry in
   `pre` (`:2627-2648`). For every extra pass the saved local range includes
   workspace entry, cross-pass mixer, layer kernels, final residual write,
   LoopCD/taps where applicable, and `R_mprev` handoff. Either implement
   compatible LoopCD/taps for the remote result or exclude them explicitly.
   Do not execute `pre` for the extra pass before invoking the helper: the
   helper consumes the unmodified anchor and previous image.
3. Capture/instantiate separate prefix, each local pass, and suffix graphs
   for eligible shapes. A runtime coordinator launches the prefix, services
   every expert doorbell as today, waits for completion on the actual stream,
   copies the complete `[T,4,2560]` anchor/previous images to host, then
   submits one helper carry. After validating echo, length and finiteness,
   copy `Rt` back with a stream dependency, perform the same end-of-pass
   materialization/LoopCD handling and run the next pass or suffix.
   Do not invoke the synchronous client inside stream capture or a GPU host
   callback. Every wait, copy and launch needs explicit error handling and
   ownership through the pending verdict.
4. The present commit graph covers base and extra state slots together
   (`verify.cpp:5693-5839`); simply skipping the remote pass leaves its saved
   GDN/QSA commit inputs unwritten. Split or mask the graph so remote-owned
   slots are never read from stale local scratch while base slots use the
   existing commit implementation. Test accepted prefixes and one-token
   self-commit (`:2377,7222-7258`); a design that keeps the original unmasked
   commit graph is not safe. `loop_commit(n_keep)` happens only after the
   actual verifier verdict, and any returned prefix replay reply must agree
   with what the verifier consumed or the result must be recomputed.
5. Before `loop_begin`, reserve the ring for the maximum generation horizon
   including speculative in-flight rows; if that bound exceeds 4096 tokens,
   refuse handoff. Keep copied anchor and previous images per token **and per
   extra pass**, ordered with position, pass and accepted/provisional status.
   Two FP32 images require 81,920 bytes/token/pass: at 4096 tokens this is
   320 MiB per pass, excluding metadata and snapshots. Keep each pass's
   independent bootstrap image until local-only recovery completes.
6. On T2, quarantine an ambiguous channel; do not send on it. Latch the
   generation local-only before resuming; restore each affected pass from its
   own bootstrap, then replay accepted ring rows through the corresponding
   local pass graph in token order, followed by any uncommitted current suffix.
   Reconstruct local recurrent state for *all* accepted rows, including those
   at or below `committed_prefix`: skipping externally visible/semantic commit
   events must not skip the state updates required to rebuild the local bank.
   A pass-indexed ledger must distinguish state reconstruction from publishing
   token acceptance, and resolve ambiguous commit outcomes without publishing
   an accepted token twice. Resume coda/head and the single verifier verdict
   path only after replay is complete. If an event or copy cannot be reconciled,
   fail closed to the untouched local path before handoff; after handoff this
   needs an explicitly tested recovery policy, not a silent success.
7. Identity proof: record the pre-change kernel launch order and bitwise
   outputs from the original verifier traversal in a committed fixture, then
   exercise the *same refactored production traversal* with the gate unset.
   Compare both, including commit; synthetic stand-alone loop tests are not
   a substitute. Test T2 at k>0, accepted-prefix ledger, partial acceptance,
   multiple passes, in-flight errors, ring bound, and stale/nonfinite replies
   with production coordinator/classes and CPU doubles. The current bridge
   still needs helper-parser cross-fixtures.

## D2: pinned mailbox ownership

Use one engine-side per-channel arbiter as the sole sequencing point, shared
by `RemoteExperts` and `LoopClient`; no wire layout change. An expert
transaction holds its lease from before header/payload writes and
`req_seq` publication through response acquisition and payload consumption,
even when launch and finish are split. A loop verb takes the same lease for
the equivalent interval. Under the lease, assert `req_seq == resp_seq`, seed
the next sequence from that shared header, publish once with release ordering,
and consume the matching response with acquire ordering. Remove/synchronize
the independent cached `bl_seq_` advancement in
`engine/src/core/remote_experts.cpp:1490,1679-1680`; the finish wait at
`:1687-1700` is part of the same lease. Drain/finish expert work before loop
handoff and prohibit reentrant requests on the main mailbox. Helper
`compat/strata/strata-ext/src/helper_serve.cpp:170-188,269-271,373-380,423,468-483`
polls and answers the same `req_seq`/`resp_seq`; both owners must obey the
same fence. The loop miss mailbox is separate: its servicing must remain
possible while the main loop lease is held, without reacquiring this lock.
On timeout/ambiguity the arbiter quarantines the channel for **both** owners
until the approved rebuild/replacement contract completes.

Reject separate mappings: they share the same mailbox and create no
ownership. Reject merely checking `req_seq == resp_seq`: check and publish
are not an atomic inter-client lease. Reject a LoopClient-only mutex or a
verifier-thread comment: expert submit/finish can overlap and has its own
sequence. Reject holding a lock across the whole generation: expert requests
between loop verbs would deadlock or be starved.

## D3: E1a3 contract delta request

1. **loop_client timeout/malformed => typed per-verb error with channel REBUILD
   path, poison only on mailbox-ambiguity.** Return operation, transport
   certainty and commit outcome explicitly. An unambiguous completed reply
   with invalid payload may be rejected without pretending it is a timeout;
   stale echo/unknown ownership remains ambiguous unless proven otherwise.
   Define rebuild as a new fenced channel/session or a proven safe drain;
   reopening the same shared mapping alone is not a rebuild. Define what
   happens to concurrent expert ownership. Never reuse an ambiguous sequence.
2. **helper accepts cancel on stale generation.** Define authenticated session
   identity and generation fencing: cancelling a stale request must never
   discard another generation's work. Return a typed result distinguishing
   no matching session from cancellation of the matching session.
3. **cancel EXPOSES suffix-replay status (or typed 'discarded' so engine T2
   knows).** Specify which committed checkpoint and accepted suffix remain,
   whether pending work was discarded or replayed, and whether the same
   session can continue. Current `LoopSession::cancel` discards pending work
   (`compat/strata/strata-ext/src/loop_session.cpp:806-818`); client poisoning
   prevents cancel after an ambiguous timeout
   (`adapters/strata/wire/strata/seabraid/loop_client.hpp:126-167,283-293`).
4. **multi-pass strategy for one-session-many-extra-passes.** The default
   looped engine setting is two total passes, hence one extra pass
   (`engine/src/program/generate.cpp:6827-6832`); the schedule traverses
   `p=1..num_passes-1` (`loop_adapter.cu:2036-2053`). General loading allows
   up to eight total; dual-coda restricts to two or three
   (`loop_adapter.cu:1825-1832,1908-1912`). A two-extra-pass T=3 session
   needs distinct independently checkpointed banks for pass 1 and pass 2,
   keyed by generation and pass, retained across alternating window carries.
   General T>3 must be explicitly negotiated or refused locally.
   Existing `LoopClient::loop_begin` accepts only passes 1..2 and one active
   session (`loop_client.hpp:196-214`); helper admits only its active bank
   (`helper_serve.cpp:285-300`). Request a single session with per-pass
   bootstrap/carry/commit/cancel/echo and independent monotonic positions and
   checkpoint state, or an equivalently specified multiplex with exclusive
   mailbox arbitration. A different generation per pass cannot silently
   replace the sole current bank on every window.

Additional R13 admission delta: committed baseline CAP1 is exactly 40 bytes
and contains no `qsa_ready` (`loop_capability.hpp:19-23,36-44`); unknown is
**not ready**. Concurrent uncommitted Seabraid work has a 48-byte version-2
capability with `qsa_ready`; its final contract and compatibility are not
established by this engine. Request a versioned, explicitly negotiated
readiness capability and typed refusal; do not infer it from `state_ready`.
Under this brief's v1 LST1 bootstrap, no v2 RoPE block is sent and QSA is
refused even if later reported ready. The fixed client pass range `[16,32)`
includes QSA layers 19, 23, 27, 31, so with the current API **no full pass is
remotely eligible**. The separate E3b design is
`docs/loop-opt/E3B_CONTRACT.md` in Seabraid; it is not implemented by this
engine.

## Validation

The HIP `strata` target built. Filtered engine CTest
(`-E 'hip_|parity|expert_cache|mgpu|kv_stream|ple_|batch_rows|private_decode'`)
selected 371 tests: 365 passed, 6 skipped, none failed. The first run had one
test not run because concurrent Seabraid work registered a new protocol test
whose engine-build executable had not been built; building that target and
rerunning produced the result above. The Seabraid host build reported 60/60
passed, not the previously recorded 59/59: it now includes
`seabraid_loop_qsa_protocol_test`. Its source tree has concurrent uncommitted
changes; no Seabraid files were edited here. The filtered exclusions follow
the brief's environment VRAM-failure ruling. No engine or helper was
launched and no serving resources were touched.
