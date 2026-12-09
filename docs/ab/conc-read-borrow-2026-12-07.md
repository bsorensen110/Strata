# Concurrent Read + Borrowed Prompt Tier (Job A, Path 1B) — Design Note

Base commit: `68995dac1db139a93ed147666a6cb70fb28a5625`
Refines: `docs/ab/seabraid-concurrent-read-decode-paths-2026-12-07.md` (§1, §2 Path 1B, §4 S0 census).

Terminology:
- **lend**: helper-held expert bytes -> card 1 per D4 chunk (stays unchanged).
- **borrow / loan**: card-1 expert-cache slots carved as the prompt path's buffers for a request, then refilled.

---

## 1. Census (C1–C6)

### C1 — `Prefill::relayout` caller, thread, and window-boundary guarantee
- **VERIFIED** `engine/src/prefill/prefill.cpp:3103`: `Prefill::relayout` synchronizes `m.cs`, `m.copy`, and `m.kv_copy` (`3114-3115`) and re-carves the borrowed buffer region (`3140`). Its header contract (`engine/include/strata/prefill/prefill.hpp:87`) states: *"The stream must be idle (between prompts)."*
- **VERIFIED** `engine/src/program/generate.cpp:23547`, `23614`: `Prefill::relayout` is called only inside the `lend` lambda (`generate.cpp:23399-23639`).
- **VERIFIED** `generate.cpp:24650`: `lend(to - at, err, plan_lend)` is called on the main/engine thread in the `for (const int64_t to : cuts)` loop, **before** `read_part(at, to, err)` (`24663`) -> `run_conc(q, r)` (`24404`), which spawns `std::thread reader` (`23931`) while the main/engine thread loops calling `batch_step()` (`23950`).
- **VERIFIED** (`generate.cpp:19484, 19808, 19956, 19998`): `batch_step()` runs `ver.run_slot_rows(...)` on the main/engine thread, so `batch_step()` is not executing while `lend()` runs. However, if `defer_wait_commit` is active (`19803`, `19951`), an async `ver.commit_slots` (`commit_done_`) could still be in flight when `batch_step()` returns. Calling `ver.wait_commit(err)` (`verify.hpp:363`, `verify.cpp:5577`) before `lend()` and before `refill()` guarantees the verifier/commit GPU stream is idle at a window boundary.

### C2 — Missing-marking, refill, and restore
- **VERIFIED** `generate.cpp:23563-23630` (inside `lend`):
  1. Collects `(i, host_res[i])` for `host_res[i] >= first` within `[p.lb, p.le)` into `p.lent` (`23563-23567`).
  2. Backs up non-RAM-resident lent slots to `src` loan buffers (`23568-23611`, see C4).
  3. Calls `p.sp->relayout(...)` (`23547` / `23614`).
  4. Marks lent experts missing: `host_res[(size_t) i] = strata::core::kNotResident` (`23622-23625`).
  5. Uploads the residency table to device(s): `if (any) res_upload();` (`23630`, defined at `16873-16881`).
- **VERIFIED** `generate.cpp:23320-23394` (`refill_issue`, `refill_wait`, `refill_one`, `refill`):
  1. `refill_issue` (`23320-23341`) calls `p.cache->scrub_loan_boundary(p.first_now, e)` (`23323`), queues H2D copies via `p.cache->fill_slot_queued` / `fill_slot_queued_parts` (`23328-23336`), and sets `host_res[(size_t) i] = slot` (`23329`, `23338`).
  2. `refill_wait` (`23342-23355`) calls `p.cache->sync_queued(e)` (`23344`), calls `src.deactivate_loan(i)` (`23351`), and clears `p.lent` / `p.lent_chunk` (`23352-23353`).
  3. `refill` (`23371-23394`) runs `refill_one` (or `refill_issue` + `refill_wait`), `src.clear_active_loans()` (`23385`), and `res_upload()` (`23386`) only after `refill_wait` completes.
- **VERIFIED** `engine/src/core/expert_cache.cpp:1900-1925`, `1992-2010`: when `async_staging_active()` is true, `fill_slot_queued` uses `stage_copy_async` on `fill_stream_`, and `sync_queued` synchronizes `fill_stream_` and stream 0.

### C3 — Verifier plans and D4 remote-expert plan residency reads
- **VERIFIED** `engine/src/core/verify.cpp:3455-3485`: the verifier's `resident_plan`, `resident_hits_plan`, `route_tail_renorm`, and `doorbell_publish_res` all read `hits_.d_res + l * g.n_expert`, which is updated by `res_upload()` from `host_res`. Experts marked `kNotResident` in `d_res` are treated as misses by card 1's `resident_plan` and dispatched to CPU/RAM (`FileExpertSource`) or helper.
- **VERIFIED** `engine/include/strata/core/remote_expert_plan.hpp:9-27`, `remote_experts.hpp:108-118`, `remote_expert_opt.hpp:55-66`: `remote_expert_plan.hpp` holds `remote_min_picks()` / `remote_helper_selection_bypassed()`; `RemoteExperts` / `RemoteExpertOpt` track helper-held experts on CUDA1 (disjoint from card 1's borrowed tail slots).
- **What would happen if they did not read current `d_res`:** Card 1's `resident_plan` would treat lent slots as resident and read `Prefill` prompt-buffer scratch bytes from `cache_base + slot_off` as quantized expert weights, corrupting decode window activations (NaN/garbage).

### C4 — File `pread` prevention / RAM complement coverage
- **VERIFIED** `generate.cpp:23568-23611`: when `srcp == &src && !p.lent.empty()`, if `STRATA_LEND_RAM_BACKUP` is on (default ON, `23569-23573`) and `src.complement_ready()` (`23574`), `lend` checks `src.has_resident(l, ex)` (`23579`). For any lent slot not already in the RAM complement, it reserves loan slots (`src.reserve_loan_slots`, `23587`), D2H-copies the expert blob from `p.cache->device_slot(slot)` into `src.loan_buffer(lid)` (`23598`), synchronizes stream 0 (`23609`), and calls `src.activate_loan(i, lid)` (`23607`).
- **VERIFIED** `engine/include/strata/core/expert_source.hpp:879-880`, `engine/src/core/expert_source.cpp:5005`: `FileExpertSource::has_resident_blob` checks `(complement_ready_ || !loan_active_list_.empty()) && has_resident(layer, expert)`, and `has_resident` includes active loan slots.
- **VERIFIED**: This **does** cover a loan taken for a concurrent read, because `lend()` runs synchronously on the main thread before `read_part()` / `run_conc()` starts, and `cudaStreamSynchronize((cudaStream_t) 0)` (`23609`) completes before `host_res` is marked `kNotResident` and uploaded via `res_upload()`.

### C5 — Window-boundary ordering primitives
- **VERIFIED** `generate.cpp:23915-23926`: `ReaderStateGuard reader_state(in_prompt_read, conc_read)` (RAII) sets `in_prompt_read = true; conc_read = true;` for the duration of `run_conc` and clears both on exit.
- **VERIFIED** `generate.cpp:24255-24266`: `ReadEnd read_end{...}` (RAII) joins `reader` and clears `in_prompt_read` / `conc_read` on the pipelined path.
- **VERIFIED** `engine/include/strata/core/batch_concurrent_read.hpp:43-51`: `quiet_boundary(...)` and `tick_at_batch_boundary(in_prompt_read, reader_active, otherwise_quiet, wait, tick)`.
- **VERIFIED** `generate.cpp:19130, 19142, 19152, 19994-20001`: `tick_at_batch_boundary` is called at the end of `batch_step()` with `wait = [&] { return ver.wait_commit(err); }`.
- **Chosen ordering primitive:** `ver.wait_commit(err)` (the same primitive used by `tick_at_batch_boundary` at `generate.cpp:20015`) before `lend()` and before `refill()`. No busy-poll loops, no sleeps.
- **Why no `batch_step` refill-drain hook is needed:** `lend()` runs only at `generate.cpp:24724` on the main thread before `run_conc` spawns `std::thread reader` (`23996`); `reader` is joined before `run_conc` returns (`24032`) or by `ReadEnd` (`24320-24331`); and `refill(err)` runs only at `24733` and `24799` on the main thread outside the reader's lifetime, composing `refill_issue` and `refill_wait` synchronously (`refill_one` at `23401` or issue-all/wait-all at `23413-23416`). Thus `batch_step` never executes between `refill_issue` and `refill_wait`, and no queued refill can overlap decode windows. (A future per-chunk loan/refill inside `reader` or async refill across window boundaries would change this and require a boundary drain.) `ver.wait_commit` before `lend()` and `refill()` remains load-bearing because `Prefill::relayout` (`engine/src/prefill/prefill.cpp:3114-3116`) synchronizes only `m.cs`/`m.copy`/`m.kv_copy`, not the verifier/commit stream.

### C6 — Loan sizing, cap expression, and `relayout` chunk/tail semantics
- **VERIFIED** `generate.cpp:13615-13625`, `13984-13986`, `14316-14318`: `part_slots(p, c, tail)` converts `Prefill::bytes_needed(g, *p.ses, c, srcp != nullptr, tail)` to slot count via `cache_slots_for`; `part_bytes(p, first)` returns exact bytes from `first` to `xc.slots()`.
- **VERIFIED** `generate.cpp:23460, 23488-23547`: for `o.batch > 0`, `tail_ok` is `false` (`23460`), so `tail_p = -1` (floor - 1). `want_p` is halved down to at least `256` until `need_p + g_lend_keep <= p.cache->slots()`.
- **Cap expression:** A byte cap `STRATA_CONC_LOAN_MAX_MIB` (default `2304` MiB ≈ 2.25 GiB, corresponding to ~8192-token chunk / ~700 slots instead of 2752 slots / 8.01 GiB) can be enforced in `lend()` by stepping `want_p` down (and capping `want_p <= 8192` when `STRATA_CONC_LOAN_MAX_MIB` is default/active) until `part_bytes(p, (int32_t)(p.cache->slots() - need_p)) <= conc_loan_max_bytes`.
- **Prefill shape impact:** Shrinking the reader's chunk from e.g. 32768 to 8192 changes prefill shape: more chunks per prompt, smaller per-chunk MoE/GEMM batch, and different `ring_slots_for(want_p)` streaming behavior. It is a real behavior change, not a free win.

---

## 2. Chosen Mechanism (Path 1B)

1. **Opt-in sub-mode (`STRATA_BATCH_CONCURRENT_BORROW=1`):** honoured only when `STRATA_BATCH_CONCURRENT_READ=1` is already on and `!o.no_prefill_borrow`. Default unset = off (bit-identical when off).
2. **Startup gate (`batch_concurrent_read.hpp`):** add `bool concurrent_borrow = false;` to `Startup` and relax `!s.no_prefill_borrow` only when `s.concurrent_borrow` is true. All other rejections remain unchanged.
3. **`run_conc` (`generate.cpp:23844`):** allow `!o.no_prefill_borrow` only when `concurrent_borrow_enabled && !conc_loan_degrade`.
4. **Bounded concurrent loan (`STRATA_CONC_LOAN_MAX_MIB`, default `2304`):** in `lend()`, when `conc_borrow_cap_on` holds (scoped to `run_conc`'s eligibility predicate: `concurrent_borrow_enabled && !conc_loan_degrade && o.batch > 0 && stages.empty() && !piped && batch_on() && req_imgs.empty() && co_set.empty() && !kvg.on && conc_loan_max_bytes > 0`), shrink `want_p` (halving down to >= 256) until `part_bytes` fits within `conc_loan_max_bytes`. Requests that fall back to serial (`!req_imgs.empty()`, `!co_set.empty()`, `piped`, `!batch_on()`, or after `conc_loan_degrade`) are sized identically to today. If even 256 tokens exceeds the cap, set `conc_loan_degrade = true` and fall back to serial.
5. **Ordering:** call `ver.wait_commit(err)` before `lend()` and before `refill()`. If `ver.wait_commit` fails at `lend()`, set `conc_loan_degrade = true` and fall back to serial.
6. **Interference control:** `refill()` runs at the window boundary (after `reader.join()` and `ver.wait_commit`), queuing H2D copies on `fill_stream_` (`fill_slot_queued`) and publishing `host_res` / `res_upload()` only after `sync_queued()` completes synchronously inside `refill()`, so refills never overlap `--pcie-frac 0.20` decode traffic or expose un-refilled slots.
7. **Degrade to serial:** any precondition failure (ordering wait unmet, cap unachievable, unexpected shape) sets `conc_loan_degrade = true` so `run_conc` falls back to `run(q, r, e)`.

---

## 3. Rejected Alternatives

1. **Unbounded concurrent loan (Path 1A without cap):** rejected because borrowing ~2752 slots (8.01 GiB) removes ~33% of card-1 expert cache during decode and takes ~330 ms to refill.
2. **Overlapping async `refill_issue` with decode windows:** rejected for Phase A because `refill_issue` mutates `host_res[i] = slot` before `sync_queued()`, risking stale/un-refilled slot exposure if `res_upload()` fires, and H2D refill traffic would contend with `--pcie-frac 0.20`.
3. **Concurrent `Prefill::relayout` without a window boundary:** rejected because `Prefill::relayout` synchronizes prefill streams and overwrites cache slot memory that `verify.cpp:3455` reads via `hits_.d_res`.

---

## 4. `STRATA_PREFILL_REMOTE_COMPUTE=3` (`D4PfMode::NoCompute`)

`STRATA_PREFILL_REMOTE_COMPUTE=3` disables prompt compute on the helper/expert card while keeping the rest of the D4 / Path 2 configuration intact.

- **Why `=0` is not usable at `parallel: 2` (`--batch 2`):** `generate.cpp:13490` only enters the D4 / Path 2 startup gate when `STRATA_PREFILL_REMOTE_COMPUTE` is non-zero. With `=0` (or unset), D4 is off entirely; with `=1` or `=2` and `--batch 2`, `batch_concurrent_read::startup_allowed` checks the Path 2 invariants (refusing misconfigurations with `"batch with STRATA_PREFILL_REMOTE_COMPUTE requires Path 2: <reason>"`, e.g. `"pass --no-prefill-borrow"` when neither `--no-prefill-borrow` nor `STRATA_BATCH_CONCURRENT_BORROW=1` is active), and `RemoteExperts::prefill_open()` refuses startup if the helper has `--prefill-tokens 0` (`"D4: the expert process offers no prefill region ..."`). Mode `3` keeps the non-zero D4 mode so the batch + concurrent-read + concurrent-borrow shape stays admissible, while `prefill_open()` skips the region check, leaves `pf_open_ = false`, and returns `true` with an empty error string.
- **What IS disabled:** prompt-chunk compute on the helper/expert card (`prefill_usable()` stays `false`, and `prefill_choose()` also forces `.compute = false` in `NoCompute`). Every prompt chunk falls back to the existing local read + lend path.
- **What is NOT disabled:**
  - The helper's DECODE expert tier (`seabraid` decode serving is unchanged).
  - Concurrent prompt read and bounded concurrent borrow (`STRATA_BATCH_CONCURRENT_READ=1`, `STRATA_BATCH_CONCURRENT_BORROW=1`).
  - The helper's `--prefill-tokens` host RAM allocation, if the helper was started with non-zero `--prefill-tokens` (reclaiming that host RAM requires restarting the helper with `--prefill-tokens 0`, which is separate from this flag).
