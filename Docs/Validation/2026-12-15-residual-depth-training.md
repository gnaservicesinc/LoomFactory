# Full-resolution residual depth training

## Reproduction

The Release build at f543967 on an Apple M2 Max intermittently produced
different gradients from the same parameters and unmodified 1024 × 1024
Bark Willow 02 pair. The model used residual v1, width 164, four blocks,
seed 42, absolute error and AdamW at 0.001.

In one single-step run the two sessions agreed for three updates. At the
fourth update both reported loss 0.14242513, but the gradient norms were
29,027,476 and 1.63293. The weights diverged. A separate accumulated run
had norm 136.056 instead of 0.40909 on update two. The gradient of
`body.2.conv1.weight` alone had norm 136.05575 before the optimizer ran.
Both convolution layouts exhibited failures. A successful first update
or a comparison of forward losses alone could miss the problem.

This isolates a failure in the large backward computation. The underlying
Metal implementation detail is unknown. Gradient clipping limits the size
of an update but cannot recover its direction.

## Training change

For residual v1 and v2, when one hidden activation exceeds 128 MiB
(32 × 1024 × 1024 Float32 elements), split the
backward computation into sequential overlapping tiles. The cutoff is a
conservative working-set choice. The exact failure threshold is unknown. This also
avoids issuing the original large graph during layout calibration.

Each output pixel contributes once. Extra input pixels supply the full
convolution context. Detail differences belong to their first pixel, with
up to four additional context pixels and normalization by the whole
image's valid pair count. Gradients stay on the GPU. Clipping, optimizer
state and the moving average advance once per complete update. A failed
tile discards the incomplete accumulation window. Compact and Pyramid
architectures, inference, saved weights and checkpoint formats are unchanged.

## Checks

Run the following from LoomFactory with the original PNGs in the specified
directory. The two optional real-image tests verify the source hashes.

```sh
LOOM_NATIVE_REAL_PAIR_DIRECTORY="/path/to/Bark Willow 02" \
  swift test -c release --filter 'NativeResidualTileTests|testRealFullResolution'
```

The Release LoomNativeTests suite with this pair enabled had 116 passes,
zero failures and three skips (historical Compact fixture, saved roughness
fixture and the opt-in 1K photo run). Both real depth tests ran.

The first three losses and norms matched the existing tolerances of 0.000002
and 0.00002. The fresh, reloaded and single-step sessions produced identical
weights. A longer two-session run matched after each of eight updates.
On a separate Stop check, a cancellation during update two returned about
0.26 seconds after the request. Weights, moments and the moving average
matched the end of update one and pending gradients were zero.

For the two-session 1K run, Metal's reported current allocation after the
fourth update fell from 26.99 GB to 4.07 GB. Median elapsed time per call
over updates two through four rose from 2.70 s to 2.91 s. These are
observations from one machine, with both sessions resident, and include a
bad update in the original run. They are not peak memory measurements or
a throughput guarantee.

The defect could affect models trained on large residual graphs. A repeat
run on saved weights checks current behavior but cannot reconstruct past
gradient errors. Check architecture and held-out accuracy before deciding
whether to retrain a specific model.
