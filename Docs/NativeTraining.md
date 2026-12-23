# Native training

Loom Factory and Loom Workshop use the `LoomNative` Swift library. It implements
the registered `loom-factory-material-pyramid-v1` and
`loom-factory-material-residual-v1` networks with Metal/MPSGraph autodiff and
GPU-resident AdamW, Adam, SGD and Lion updates. Full-model training
updates every weight; Workshop freezes the exact installed base and learns only
low-rank convolution deltas. Safetensors names and OIHW layouts remain compatible
with previously saved models.

Fresh training defaults to the full-resolution residual network, width 164 and
four blocks (1,943,893 scalar parameters). Every feature layer retains the input
pixel grid. Selecting a fresh run from saved Pyramid settings switches to this
network at approximately the same parameter count; the original weights cannot
be continued under a different architecture and remain preserved.

Pyramid remains an explicit experimental choice for existing versions and A/B
work: three scales with widths w, 2w and 4w, residual blocks at quarter
resolution, and skip-connected nearest-neighbor decoders. Its saved brick models
show phase-dependent depth changes under one-pixel crop shifts, including after
detail-loss fine-tuning. It is not the default for geometry-sensitive maps.
Original image crops are exact under both architectures; this sampling is inside
the learned network. Saved identities and output contracts remain unchanged,
and unknown or contradictory descriptors are rejected.

Scalar training has an explicit, independently versioned loss contract. Fresh
Factory depth and roughness runs default to `logit-cross-entropy-v2`: soft-target binary
cross-entropy computed directly from pre-sigmoid logits. Its derivative is
`sigmoid(logit) - target`, preserving a teaching signal when an incorrect scalar
prediction has saturated to white or black. Its stable expression multiplies
the positive and negative parts of the logit by `(1-target)` and `target`, then
adds `log(1+exp(-abs(z)))`. This avoids subtracting large products near target
endpoints; its exponential cannot overflow and its derivative is correct at zero.
Targets retain their original numeric values. Normal products keep their
existing cosine loss.

Training settings, run requests, checkpoints and exports record `scalar_loss`.
Absent loss identities mean legacy `absolute-v1` (mean absolute error after
sigmoid), and continuing a saved run preserves its recorded objective unless the
user explicitly changes **Training objective**. The loss
version changes training behavior without changing either registered inference
architecture, checkpoint tensor shapes or Core ML output interpretation. V2 loss
values include target entropy and must not be compared numerically with V1 L1
values. Original saved runs and source images remain untouched.

The opt-in **Native pixel detail (v3, experimental)** objective is
`native-detail-v3`: v2's stable logit cross-entropy plus twice the arithmetic
mean of the signed native difference errors at offsets 1, 2 and 4 along both
image axes. Each error is `mean(abs((prediction[b]-prediction[a]) -
(target[b]-target[a])))` over all batches, channels and valid pixel positions.
Offsets that do not fit a dimension are omitted; a 1×1 map has no detail term.
Targets are neither resized nor filtered, and output images are not sharpened.
The level term retains corrective gradients when sigmoid detail gradients
vanish at saturation. Normal-map training is unchanged.

Selecting a different objective on saved weights creates a separate run with a
fresh optimizer and epoch schedule; old optimizer moments, best-validation
selection and partial-epoch cursor are not reused across objectives. Lineage,
cumulative work and earlier metrics are preserved, with each earlier loss
labelled by its actual objective. `trainMap` callers opt in with
`scalarLossOverride`; omitting it retains the existing default/resume behavior.
V3 is a candidate for A/B inspection, not a guarantee of artifact-free depth or
roughness. Evaluate whole unseen materials and the intended displacement use.

Training runs outside the project actor so the Stop action can signal a locked
cancellation token immediately. Pixel decoding, conversion and crop loops check
the token, as do GPU boundaries. An already submitted GPU operation finishes
before cancellation returns; the latest completed finite update is checkpointed.
A cancelled run never publishes a completed model descriptor. Factory also saves
the first optimizer update before the end of the first epoch.

ImageIO reads native integer or floating-point pixels without drawing into an
8-bit bitmap or rewriting original files. Crops stay aligned and retain native
dimensions. Input conversion, normal-coordinate transforms and the optional
depth transform affect only training tensors. A bounded decoded-image cache
avoids repeated work where possible. Current metadata and source identity are
checked per use, and original byte hashes are verified before publishing.
The decoded numeric cache uses one eighth of physical memory, bounded between
512 MiB and 8 GiB, and is released at the end of a run. Cached pixels remain
keyed by source file identity and modification time, with validation retained
independently for at most 4,096 unchanged file identities. Evicting decoded
pixels does not require rescanning a successfully validated whole image. Both
caches are released at the end of the run.

Two upcoming batches can prepare concurrently while the serial owner trains
on the GPU. Running and completed preparation jobs share a two-slot limit;
results and errors are consumed in the original submission order. Crop and
augmentation choices are still resolved on the serial owner, and optimizer
updates retain the same ordering. Cancellation joins both preparation workers
before clearing decoded pixels.

New training settings use seed `-1`, resolved once from
`SystemRandomNumberGenerator` before the run is recorded. Requests, run metadata,
checkpoints and model descriptors contain the resolved nonnegative seed. An
explicit seed remains reproducible; missing legacy seeds retain their seed-zero
interpretation. Continuing with `-1` draws a new seed and starts a fresh
optimizer and epoch schedule. Use the recorded fixed seed and matching settings
to resume an unfinished checkpoint with a saved position. The validation seed
remains explicit so architecture comparisons can keep a common material split.

Per-resolution exposures override the default training crop counts. Zero skips
that resolution in source recovery, training, validation and source checks.
Factory applies the resolution limit before skipping tiers, then splits the
remaining material folders. A change in validation crop count or the choice
between live and EMA validation weights starts a new schedule and resets the
best score and early-stopping counter. Compatible optimizer state can carry over.
When one side of a held-out image matches the crop size, four or more validation
crops spread across the longer side. For example, nine 1K crops on a 2K × 1K
image start 128 pixels apart. Older scores from a different grid stay in history.

Each visit uses an exact native crop. A seeded permutation covers all integer origins
over `0...(width-size)` and `0...(height-size)`, including both edges, without
replacement. An origin repeats only after that source's finite set is exhausted.
At a 1K training grid, a 1K original has one origin, 2K has 1,050,625, 8K has
51,394,561, and 16K has 235,960,321. Input and target always share coordinates and
flips; normal vectors follow flips. New runs disable random rotation and always
refresh crop positions each epoch, including when opened from older recipes.
Historical recipes retain their recorded settings. Sampler v2 is recorded in
requests, model descriptors and checkpoints so old cursors cannot silently resume
with a different crop sequence. New cursors preserve the exact sequence on resume.

Before training, Factory checks recognized Poly Haven filenames for missing
diffuse and selected target maps. Levels 1–5 fill tiers through 1×, 2×, 4×, 8× or
16× the base native resolution, capped at published 16K sources. With a 1K base,
levels 4 and 5 request through 8K and 16K while retaining the 1K training crop.
**Match category (up to 8K)** fills gaps through the highest native tier already
present anywhere in that category, capped at 8K. Thus two 8K materials alongside
sixteen 4K materials request the missing 8K sources for all eighteen. It never
automatically requests 16K, even when another local material has 16K files.
16K requires an explicit resolution-level selection. Small training grids use
the provider's native 1K minimum. Published PNG URLs, byte counts and MD5 hashes
come from the provider's live file catalog; downloads must also match native
dimensions before installation. The original bytes are never overwritten or
resized. New files inherit the dataset category and surviving counterpart's
pairing key; manual ignores, roles and pair choices on existing files remain
authoritative. Alternate diffuse color variants retain their own filenames.

**Check & Download** runs the same preparation without training, then
refreshes the visible pair counts. Preparation supports cancellation and records
events in `.loom-factory/source-preparation.log`. Missing published formats and
unrecognized/custom provider names are reported explicitly; their current local
files continue to determine usable pairs.

Core ML export serializes the selected graph and float32 weights in Swift.
Apple Core ML compiles the exported `.mlmodel`, and numerical tests compare native
predictions with the Core ML graph, including scalar and normal products.
Pyramid uses dynamic ND slicing to preserve odd and rectangular inference sizes.
Its native resize has fixed graph dimensions and a supported GPU gradient.

Training keeps the established synchronous graph path and explicit owned,
initialized buffers for gradients and optimizer state. An experiment combining
initialization with command-buffer encoding was rejected after the real 1K
gradient regression diverged. Full-resolution residual sessions compare the two
Float32 convolution layouts once before their first eligible large-grid update.
Independent sessions use the actual starting weights and input, check the loss
and all gradient tensors, and time warmed execution. NCHW is selected when it
passes numerical checks and is at least 3% faster; otherwise training retains
NHWC. Failed optional profiling also retains NHWC, while cancellation propagates.
Pyramid and explicit diagnostic layout choices keep their selected layout.
Calibration preserves optimizer state, update counts and accumulated gradients.
It adds a one-time startup cost, included in the first reported training cycle;
the request/probe report records that cost and the measured selection. A working
set admission check skips calibration for oversized grids. The optional probe
also exposes execution timings and explicit layout switches. See
`Docs/Validation/residual-throughput-2026-10-14.md` for the measured width-118
regression and the historical architecture comparison.

Existing `.loom-factory/runtime` folders are unused by the app and preserved in
place. No interpreter or Python worker is shipped, installed or launched.
CPU training is unavailable in this GPU backend; a saved CPU preference receives
a clear error and can be changed to Automatic or Apple GPU in the controls.

`swift test` verifies learning, independent numerical gradients, optimizer
equations, accumulation, true frozen-base LoRA fusion, cancellation recovery,
image precision and native export. `LoomNativeProbe` is an optional Release
benchmark tool. Execution tests and timings do not qualify learned output on
unseen materials. Large-grid performance must be measured at the intended
architecture and image dimensions.

`NativeScalarLossTests` verifies analytic corrective gradients for saturated
white and black predictions, zero and extreme logits, unchanged normal training,
and exact optimizer-state continuation. Its saved-failure regression is opt-in:
set `LOOM_NATIVE_ROUGHNESS_RUN_DIRECTORY` to an exported collapsed roughness run,
`LOOM_NATIVE_ROUGHNESS_INPUT` and `LOOM_NATIVE_ROUGHNESS_TARGET` to its untouched
1K teaching pair, then run `swift test --filter NativeScalarLossTests`. The test
uses a 64-pixel diagnostic crop and updates only in-memory copies of the saved
weights. This proves a recoverable teaching signal, not whole-material quality.


Compact NAF is available as a separate comparison constructor with immutable ID
`loom-factory-material-compact-naf-v1`. It restores the earlier seven-stage NAF
network, reflection borders, exact nearest-repeat decoder and linear output.
Its fixed `linear-detail-v1` objective compares original pixel values and signed
differences at 1, 2, 4 and 8 pixels; no objective selection is required. Existing
residual/Pyramid weights retain their architectures and losses. Compact testing
and deployment use the complete field because global channel attention cannot
be reproduced by independently tiled inference. Native dimensions must be
multiples of eight and at least 32; memory preflight rejects requests exceeding
its conservative budget without resampling. Raw finite Float32 scalar/normal
output is preserved through EXR and deployment, with clamping confined to previews.
See `Docs/Validation/compact-naf-2026-10-14.md` for exact historical pixel parity,
measured 0.474-second real 1K updates, memory receipts and validation limits.

Compact NAF training and evaluation optimizations preserve strict Float32 NCHW
execution and strictly synchronous single-in-flight GPU command buffers to fit
safely within 64 GiB unified memory: NCHW `depthwiseConvolution2D`, single-op
`split` gating, `reciprocalSquareRoot` normalization, `resize(.nearest)`
upsampling for v1, forward-only `NativeEvaluationGraph` for predict/evaluate,
and a single fused `NativeFusedStepGraph` (`trainStep`) when
`gradientAccumulationSteps == 1`. Additional training controls include GPU-resident
EMA weights (`useEMA`, `emaDecay`, `exportEMAWeights`), selective weight decay
excluding biases/norms/residual scales/depthwise filters
(`excludeNormAndBiasFromWeightDecay`), overflow-safe global L2 gradient norm
calculation, step-based `warmupUpdates`, `wsd` (Warmup-Stable-Decay) and
`cosine_restarts` learning-rate schedules, `cropsPerHighResImage` (distinct
random crops per epoch for 2K–16K sources while keeping 1K sources once per
epoch), and deterministic prefetched `validationCropsPerImage`.

Compact NAF v2.1 uses local 5×5 attention, four dilated middle blocks
`[1, 2, 2, 1]` and a zero-initialized scaled stem skip. A single projection
shared by all four positions in each 2×2 block replaces v2's independently
trainable PixelShuffle filters. Both versions default to `linear-detail-v1`
and support `sharp-detail-v2`. Test Model center-crops to at most 2,048 pixels
per axis before prediction. Context tiles use a 144-pixel halo and an
eight-pixel grid. See [model identities and conversion](ModelProductExtensions.md).

To prevent 8K/16K cache thrashing and re-decode delays across
epochs, `NativeImages` strips unused padding/alpha channels from unpremultiplied
4-component RGB and 2-component Gray decodes at exact native bit depth (~25–50%
RAM reduction), protects expensive 8K/16K entries via decode-cost-aware cache
eviction, bounds concurrent heavy (`>= 32 MiB`) decodes through
`NativeHeavyDecodeGate`, and prefetches up to 12 lightweight 1K crops ahead
(capped at 256 MiB).

## Compact NAF v2.1 stripe check

A flat 64×64 RGB input of 0.4 exposed a repeating eight-pixel pattern in two
trained v2 normal models. After conversion the pattern measured below 1e-7
in both. To measure it, average each output channel by position within an
8×8 grid, subtract that channel's overall mean, then take the root mean square
of the 192 differences. The regression in `NativeCompactV2Tests` also checks
that the output stays flat after training on directional targets.

For each example below, native inference used a 544×544 center crop with
144 pixels of context on every side. The middle 256×256 pixels matched the
original v2 EXR with mean absolute error below 3e-7. No contrast adjustment
or output filtering was applied.

| Normal map example | v2 pattern | v2.1 pattern | v2 error vs target | v2.1 error vs target |
| --- | ---: | ---: | ---: | ---: |
| Baseball playground, 2K, 35,229 updates | 0.002820 | 0.000544 | 0.043710 | 0.043728 |
| Dirt, 8K, 385 updates | 0.006483 | 0.000262 | 0.090238 | 0.090133 |

Error is the mean absolute difference from the matching OpenGL normal map in
linear output values. Real texture can also contribute to the grid measurement.
Check detail on held-out images before approving a converted model.
