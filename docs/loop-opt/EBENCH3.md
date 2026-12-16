# E-BENCH3: shared loop bench fixture

Status: **partial**. `loop_bench` makes and validates host fixtures. It does
not run a pass. `--bench` returns `LOOP_BENCH_UNSUPPORTED`; it does not emit
LPB1 or STG1 files. No verifier or serving code was changed.

## Fixture

Configure with a Seabraid source tree containing the v2 parser, then build
`loop_bench`. The three paths must already exist; the model is the GGUF
metadata shard, the pack is a directory and the adapter is a readable file.
No weight tensors are loaded in either command.

```
loop_bench --make-fixture DIR --model MODEL.gguf --pack PACK_DIR --adapter ADAPTER.ckpt [--t 16]
loop_bench --dry-run DIR
```

`DIR` must not exist. `--t` is 1 through 16. The format is the helper's
`docs/loop-opt/BENCH_FORMAT.md` at `2482847ac`:

| File in `DIR/inputs` | Contents |
| --- | --- |
| `geometry.json` | Exactly `tokens`, `pass=1`, `generation=1`, `pos0=0`, `hidden=2560`, `expert_slots=16*top_k`, all unsigned integers. |
| `activations.bin` | Current then previous, each little-endian FP32 `[T,4,2560]`; LCG seed `0x5eab`. |
| `state.lsb2` | LSB2 v2 envelope, LST1 keyed [16,32) state and trailing RCP1. Empty GDN/QSA state; resident QSA page tables are identity. |
| `rope.rcp1` | The exact trailing 32 bytes of `state.lsb2`. |
| `positions.lph2` | Generation/pass 1, contiguous logical cells `0..T-1`, position base 0. |
| `bench_meta.json` | Absolute model, pack and adapter paths; theta, n_rot, scaling, table_rows, position_base, layers and seed. Not consumed by the helper. |

`state.lsb2` is the helper's required filename; `state.bin` alone is not
accepted. The fixture is synthetic, not a capture of an actual verifier
window. The metadata sidecar has fixed layers `[16,32]`, 16,384 table rows,
rotation width 64 and unscaled RoPE. GGUF geometry is read through
`core::geometry_from_gguf` and checked against the compiled geometry
(`engine/include/strata/core/family_layout.hpp:31,112`). The RoPE base follows
the no-CLI-override resolution in `engine/src/program/generate.cpp:6634,6670-6703`;
scaled models are refused. The state and positions use
`loop_bootstrap_v2_serialize` and `loop_position_v2_serialize`
(`engine/include/strata/core/loop_bootstrap_v2.hpp:34,93`), with host copies.
QSA's identity mapping matches `engine/src/core/layer.cpp:1387-1397`.

The vendored geometry parser in
`engine/tools/loop_bench/helper_geometry_oracle.inc` copies
`compat/strata/strata-ext/src/helper_loop_bench.cpp:27-104` at `2482847ac`.
Its SHA-256 is
`7915af2bcde0f84e378cf860fbb344b56635cffc8265467cfbe86cef8b285ace`;
`loop_bench_oracle_hash` pins the copy. The host test generates two complete
fixtures in separate directories and compares every file byte-for-byte; it
also passes the generated bootstrap to the helper's actual
`LoopStateBanks::bootstrap` and checks malformed geometry, stale positions,
missing paths and refusal to overwrite. The dry run uses the helper v2
envelope and LPH2 parsers, checks lengths, and validates model metadata and
path types. It is not a weight-loader or device execution test.

## Remaining primitive

The common eager range traversal and the pre-change kernel/output recording
are **not implemented**. `Verifier::record_window` owns the pre/post closures
(`engine/src/core/verify.cpp:2340,2627,4691`) and traverses the full loop
plan (`:5140`); capture invokes it inside stream capture (`:5510-5524`).
The closures also stage whole-window work, not only an injected core pass.
The host MoE service is embedded in `Verifier::run` (`:6396-6555` onward),
not a callable function: it must be extracted alongside the pre/post schedule
and preserve its publication/wait, side-stream and failure semantics. The
pass-specific state schedule is `loop_adapter.cu:1990-2074`, while
`stage_inputs` currently derives positions from `pos0+t` (`verify.cpp:5883`).
The new API must separately stage LPH2 logical and RoPE positions.

No outer-loop mock proves kernel launch order or output identity. Recording a
pre-change output baseline requires a device window, which this task forbids.
Until the shared traversal and a real baseline are available, wiring a
device bench would risk changing capture behavior or producing a false
parity oracle. Production dense/adapter/expert loading, LPB1/STG1 emission,
per-stage digests and the capture identity proof remain outstanding.

## Memory and validation

For T=16, one range's raw recurrent state plus **both** input images is
`181,907,472 + 1,310,720 = 183,218,192` bytes. The serialized state file
is 181,908,080 bytes. This is a lower-bound subtotal, not a minimum free
VRAM figure: a real tool also needs dense weights (`WeightTable::pool_bytes`,
`engine/src/core/weights.cpp:95`), session and extra-pass state
(`session.cpp:56-92`), verifier scratch (`verify.hpp:187`), adapter and
expert pools, outputs, and runtime overhead. Their values depend on the pack,
configuration and eventual eager API.

The HIP/gfx1201 `strata`, `loop_bench` and fixture test targets link. The
filtered host-focused CTest run selected 377 tests: 371 passed and 6 skipped,
none failed. In addition to the requested GPU exclusions it omitted
`runtime_options_test` and `seabraid_retier_argv`, which launch the engine.
The targeted bench tests passed again after the fixture metadata change.
No device pass or engine launch was performed.
