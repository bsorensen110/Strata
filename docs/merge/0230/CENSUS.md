# v0.2.30 fork-signature census

Counts are matching engine paths (`git grep -c` reports per-path counts). This was collected before merging or resolving conflicts.

| Identifier | Count on `v0.2.30` | Count on ours (`665e71089`) | Implication for resolution |
|---|---:|---:|---|
| `STRATA_WITH_LOOP_BUILD` | 5 | 5 | Preserve the fork's loop-build option and associated build wiring. |
| `STRATA_SEABRAID_SOURCE_DIR` | 0 | 3 | Upstream does not carry the fork's external seabraid source configuration; retain it. |
| `retier-moves` | 0 | 0 | This exact engine signature is absent on both refs; inspect the merge-base/fork diff for retier behavior rather than infer from this token. |
| `adapt-async` | 12 | 12 | Signature occurs on both sides; resolve the conflicted implementation using upstream integration while preserving any distinct fork behavior. |
| `loop-adapter` | 13 | 15 | Both sides carry it; retain fork-only integration while taking newer upstream changes where compatible. |
| `expert-profile` | 20 | 21 | Both sides carry expert-profile paths; compare conflicted hunks for behavior rather than treating this as fork-exclusive. |
| `conversation-cache-dir` | 0 | 9 | Preserve the fork's conversation-cache CLI/configuration path. |
| `pcie-frac` | 13 | 13 | Present on both sides; retain the fork's live tuning behavior through the integration. |
| `STRATA_GEOMETRY` | 20 | 22 | Preserve the fork's geometry configuration and build integration. |
| `STRATA_SEABRAID_BUILD_HELPERS` | 0 | 1 | Preserve the fork's helper target and its external-source dependency. |
