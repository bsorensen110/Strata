# E-BENCH4

## Device-window gate

No engine binary or GPU kernel was launched in this implementation window.
`loop_bench --bench` refuses unless `STRATA_LOOP_BENCH_WINDOW=1` is set.

When an authorized GPU window supplies the marker, run:

```text
STRATA_LOOP_BENCH_WINDOW=1 /home/soren/scratch/e1b-build-engine/loop_bench --bench FIXTURE_DIR
```

The bench validates the fixture, reads `state.lsb2` through the production
LST1/LSB2 restore path, loads the production pack and expert layout plus the
loop adapter, runs one eager raw-stream `[16,32)` pass, fences it, and writes
`pass1.bin` (LPB1) and `stages.bin` (STG1).

## Capture/eager real-device identity window

The authorized follow-up run must build and launch no more than the bench:

```text
ninja -C /home/soren/scratch/e1b-build-engine strata
ninja -C /home/soren/scratch/e1b-build-engine loop_bench
STRATA_LOOP_BENCH_WINDOW=1 /home/soren/scratch/e1b-build-engine/loop_bench --bench FIXTURE_DIR
```

Capture-vs-eager real launch order and output digest require a production
Verifier instance in the window and are intentionally not performed here.
The approved command form is:

```text
STRATA_LOOP_BENCH_WINDOW=1 /home/soren/scratch/e1b-build-engine/loop_bench --bench FIXTURE_DIR
```

The run must record launch `(name, grid)` in capture and eager arms and compare
the captured output digest for `[T,4,2560]` with the eager reply. No graph
object may be used by the eager arm.
