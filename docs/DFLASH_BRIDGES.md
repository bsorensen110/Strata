# DFlash2 bridges for the loop

The bridge changes the hidden state supplied to the drafter, not the target
model's residual stream. Apply it to the copied output tap, before the drafter
quantizes it. Both prompt and verification taps need the same treatment.
The verifier stores taps separately from the residual
(`engine/src/core/verify.cpp:4786-4825`); prompt capture does likewise
(`engine/src/prefill/prefill.cpp:9044-9052`). Other tap styles require separate
validation.

## Convention

**UNVERIFIED:** use `h + B(A(RMSNorm(h) * weight))`, with row-major A
`[64, 2560]` and B `[2560, 64]`, and epsilon `1e-6`. The local inventory
records the names and shapes, but not their operation or epsilon
(`/home/soren/scratch/looped-next-plan/p0-tensor-inventory.md:988-1002`).
The local training definition was not available; the referenced converter
`engine/third_party/strata-gguf-py/converter/conversion/qwen4exp.py` does not
define this bridge. Names and shapes alone do not prove this formula, its
normalization order, residual scaling, or how it was trained. Confirm against
the original training code before relying on an A/B.

The prompt and verifier select the last pass inside the core and pass zero
outside it (`engine/include/strata/kernels/loop_adapter.hpp:259-264`,
`engine/src/core/verify.cpp:4785-4787`,
`engine/src/prefill/prefill.cpp:9044-9051`). The schedule visits the core
again for each extra pass (`engine/src/kernels/cuda/loop_adapter.cu:1259-1290`).
Thus output tap 25 is from the final core pass; 35 and 45 are after the core.
This is a static reading, not a runtime measurement.

Keep the weights in F32, matching the checkpoint. The nine tensors occupy
3,962,880 bytes (3.78 MiB), not 1.96 MB. Their two matrices contain 327,680
parameters per layer, plus 2,560 norm weights.

## Safety and evaluation

The T=1 bypass must not launch bridge work or alter the tap. T=1 and looped
verification use separate graph banks (`engine/src/core/verify.cpp:2074-2125`);
bridge launches must be captured only in the looped bank. Warm-load any new
kernel on every participating device outside capture, before it can enter a
graph. The process-level switch `STRATA_DFLASH_BRIDGES=0` disables the bridge;
its value is fixed before graph capture, so change it by restarting the
process. Incomplete bridge inventories must warn and disable the group.

Acceptance benefit is unknown until A/B. The supplied unbridged T=2 baseline
is 81.3%; this document does not independently verify that measurement.

## Open decisions

- Confirm the training formula, epsilon, and intended tap style from the
  original training implementation.
- Decide whether to enable the bridge after a controlled acceptance and
  performance A/B, including T=1 byte-exact checks and split-device cases.
