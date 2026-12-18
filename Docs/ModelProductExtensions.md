# Model product extension design

Loom Factory currently trains depth, roughness and normal products. Their
versioned architecture IDs, explicit native input/output contracts, and package
catalog are the extension boundary. The current package format is deliberately
limited to those implemented products. Photo-to-diffuse generation and additional
processing stages have separate contracts. The implemented experimental Repair
and Lighting RGB products use the catalog and constructor registry in
`NativeModelProduct.swift`; see [PhotoEnhancerTraining.md](PhotoEnhancerTraining.md).
The experimental `diffuse-flow-v1` (`loom-factory-diffuse-flow-v1`) and
`missing-maps-v1` (`loom-factory-missing-maps-compact-v1`) products also register
their separate input/output contracts in `NativeModelProduct.swift`; see
[DiffuseGenerator.md](DiffuseGenerator.md) and
[MissingMapsReplacer.md](MissingMapsReplacer.md).
The material package remains limited to depth/roughness/normal.

Before introducing another product, extend the existing product rules in
one small product catalog and an architecture-constructor registry. This keeps a
new product from requiring separate, potentially inconsistent conditionals in
the trainer, export, Studio inference and Workshop adaptation code. Do not add a
generic plugin or graph execution framework ahead of a concrete requirement.

A product is distinct from an image's map role. The product definition declares:

- Stable product ID, version and human display name.
- Input and target image roles and the required paired teaching data.
- Native tensor/image names, layout, channels, color space, value range and size
  constraints, including where normalization takes place.
- Architecture ID, construction settings, training loss and permitted transforms.
- Output interpretation and whether that architecture supports LoRA adaptation.

Modifying a product's settings belongs in that definition and its implementation.
A change to its tensor, training or interpretation contract requires a new
version. Architecture constructors should be registered by immutable IDs. Unknown
IDs must be rejected, rather than interpreted as the current residual network.
Continuation and adapters must still match the actual architecture and weights.

Scalar training objectives have independent immutable IDs: `absolute-v1`
preserves the original sigmoid/L1 objective and `logit-cross-entropy-v2`
trains from pre-sigmoid logits to retain gradients at saturated endpoints.
The objective ID is recorded in run settings, requests, checkpoints and exported
model descriptors. Missing IDs identify v1. Fresh scalar runs default to v2;
continuation retains the saved objective. The explicit experimental
`native-detail-v3` choice adds signed original-pixel difference matching at
1, 2 and 4 pixels to stable v2 cross-entropy. Objective changes start a new loss
history, optimizer state and epoch schedule. Prior metrics retain their original
objective labels. These objectives share the exact same inference graph,
tensor interface and architecture IDs, so changing the objective does not
reinterpret existing weights or require another inference constructor.

For a product that needs several stages, introduce an ordered, versioned stage
plan with the product's real package contract. Each stage declares its inputs,
outputs, model artifact, required or optional status, and when it should run. An
optional stage can be bypassed only when the preceding output satisfies the next
stage's input contract. Every possible stage's native model and weights are
packaged and validated at build time; stages cannot silently refer to missing
models or obtain replacement models after installation.

The plan must state which stages run before category classification and which
run after routing to a category. A photo-to-diffuse stage may need to precede a
classifier trained on diffuse maps; it must not create a circular dependency on
that classifier. The classifier, product plans and category models remain one
fixed Texture Loom deployment. Studio and Workshop cannot swap the classifier
independently.

Photo-to-diffuse is an RGB prediction product with its own teaching data, loss
and color contract. It is not another scalar map or a normal-vector prediction.
Potential learned cleanup/redrawing stages should remain optional until tests
show that they improve usable material detail. Learned redrawing can invent or
remove detail; preserving every detail is a quality goal to evaluate, not a
guarantee. Keep original images untouched and compare each stage and its bypass
on held-out materials before deployment.

Extension checks should cover native export/inference parity, paired input
membership, stage input/output compatibility, optional-stage bypass, complete
category routing, and exact base/adapter identity. Change the package schema when
its meaning expands; older consumers should reject an unsupported product or
stage contract clearly.


The optional `loom-factory-material-compact-naf-v1` constructor preserves the
earlier seven-stage NAF design with reflection padding and a raw linear output.
Its scalar and normal component training uses `linear-detail-v1`, with no
sigmoid or normal renormalization. It retains the existing RGB sRGB NCHW input,
native pixel grid and material output name, but declares its raw Float32 output
contract explicitly. Consumers validate this architecture and its metadata;
legacy bounded models keep their existing interpretation. Whole-field spatial
attention precludes silently substituting tiled inference. Widths are editable,
blocks per stage are fixed at one, and native dimensions must be multiples of
eight and at least 32. Only dense convolutions are adapted by LoRA.


`loom-factory-material-residual-v2` keeps the full-resolution residual tensor
shapes and bounded scalar/normal output contract, but uses leaky ReLU with a
negative slope of 0.1 at every hidden activation. Its descriptor must explicitly
record `hidden_activation: leaky-relu` and `negative_slope: 0.1`. This provides a
nonzero gradient through negative hidden features; the original residual and
pyramid IDs retain their exact ReLU graphs. Selecting v2 starts a new model;
old checkpoints are never silently reinterpreted. CoreML export and Workshop
adaptation validate the new identity and activation metadata. Workshop checkpoints
also bind the architecture and training objective, because identical parameter
shapes and weight hashes alone cannot distinguish these two graphs.

The random seed preference is distinct from its resolved run receipt. A requested
`-1` draws a system seed on every start, including continuation, and resets the
optimizer and sampler state. A fixed seed admits compatible saved state. Changing
seed, crop size, target preparation or optimizer contract starts new optimizer
state; changes to image-cache mode and budget do not change training math.

Decoded source pixels are retained only when the user enables a bounded per-run
RAM cache. Images enter on first use, with bounded worker prefetch in both cached
and streaming modes. File identities are captured cheaply at admission; full
source hashes are computed lazily. Early checkpoints preserve weights and
optimizer without waiting for unvisited images. Exact image-position cursors are
included once every source proof is complete; earlier saves continue with a new
epoch schedule. Final export verifies every registered source before and after
export. Each successful save keeps immutable tensors and a matching checkpoint
descriptor, alongside the latest-checkpoint alias for older consumers.

`loom-factory-material-pyramid-v2` retains Pyramid v1's native tensor shapes,
three feature scales, nearest replication/trimming, full-resolution skip,
zero padding and bounded output. Its hidden activations use leaky ReLU with a
0.1 negative slope at every encoder, residual and decoder activation. Both
activation fields, Pyramid scale fields and output-head identity are mandatory
in its descriptor. Normal output uses a normalized raw vector encoded into
[0,1], avoiding the legacy sigmoid head's zero gradient at saturation; scalar
heads retain sigmoid and use the explicitly recorded stable logit objective.
It is a separate constructor; choosing it creates fresh weights, and legacy
Pyramid checkpoints retain their original ReLU graph. Its purpose is to keep
Pyramid's larger spatial context and lower-resolution computation without a
completely inactive hidden branch. That arithmetic property is tested separately
from whole-material learned quality. Core ML export and Workshop validate the
same versioned graph. New source projects retain existing defaults; an explicit
saved architecture/objective is never silently migrated when starting fresh.

Compact NAF v2 and v2.1 accept raw Float32 NCHW input in [0,1] and return
linear Float32 predictions without clamping or normal renormalization. Both use
ten NAF blocks across seven stages (`[1, 1, 1, 4, 1, 1, 1]`), middle dilations
`[1, 2, 2, 1]`, local 5×5 reflect-padded attention at scales 2 and 3, and a
full-resolution stem skip initialized with `stem_scale = 0`. Both support
`linear-detail-v1` (default) and `sharp-detail-v2`. The context halo is 144
pixels with an eight-pixel grid.

- `loom-factory-material-compact-naf-v2` records `pixel-shuffle-2x-v1`. ICNR
  initialization repeats each projection four times. During training the four
  filters and biases can diverge, producing a fixed pattern every two, four
  or eight pixels even on a constant input.
- `loom-factory-material-compact-naf-v2.1` records `nearest-2x-exact-repeat`.
  At all three stages the projection has C output channels for 2C input
  channels. Each result is repeated over a 2×2 block before adding the matching
  encoder skip. This makes a constant input stay spatially constant throughout
  the decoder for any trained weights. The full-resolution skips still carry
  image detail.

Factory can create a separate v2.1 candidate by taking the arithmetic mean of
each group of four consecutive v2 projection rows and biases in PixelShuffle
order. All other parameters are copied exactly. This preserves each projected
block's mean for a given input feature vector. Later nonlinear layers can change
the final predictions. The conversion records the source hash and run, carries
no optimizer state, and requires its own quality review. Use the original
constructor for exact checkpoint replay and keep adapters tied to their base.

## Experimental Flow U-Net v2 material generators

Experimental category generators add Float32 rectified-flow constructors backed
by `NativeFlowNetwork` (`diffuse-flow-v2`, `diffuse-flow-refiner-v2`,
`pbr-flow-v2`, and `pbr-flow-refiner-v2`) alongside the legacy
`diffuse-flow-v1` product (`loom-factory-diffuse-flow-v1`):

- **Single-step native flow (`diffuse-flow-v2`, `pbr-flow-v2`)**: Uses lossless
  4×4 depth-to-space / space-to-depth (`DCR`) to enter and exit a native 256
  grid at `1024×1024` (requiring spatial multiples of `64` and base width `W`
  divisible by `8`).
- **Cascaded flow (`diffuse-flow-refiner-v2`, `pbr-flow-refiner-v2`)**: Pairs a
  `4×`-downsampled base generator (`loom-factory-diffuse-cascade-base-v2` /
  `loom-factory-pbr-cascade-base-v2`) with a `1024×1024` detail refiner
  conditioned on bilinearly upsampled Stage 1 output concatenated channelwise
  (`loom-factory-diffuse-cascade-refiner-v2` /
  `loom-factory-pbr-cascade-refiner-v2`).
- **Architecture and objective contract**: Every Flow v2 constructor uses
  32-frequency sinusoidal + SiLU MLP timestep embeddings (`4W`), GroupNorm(8)
  with AdaGN scale/shift modulation, circular wrap-padded 3×3 convolutions, a
  4-head bottleneck multi-head self-attention block, `flow-velocity-mse-v2`
  scalar objective, and Spec v7 Core ML export parity. Single-step and refiner
  targets are validated strictly per product (`4`-channel diffuse or
  `8`-channel diffuse + OpenGL normal + roughness + height); map training and
  checkpoints reject `flow-velocity-mse-v2` and all generator products.

### Flow U-Net v2.1 (`x1`-to-velocity and variance-stabilized residuals)

Fresh Flow training defaults to six immutable `v2.1` constructors
(`loom-factory-diffuse-flow-unet-v2.1`,
`loom-factory-diffuse-cascade-base-v2.1`,
`loom-factory-diffuse-cascade-refiner-v2.1`,
`loom-factory-pbr-flow-unet-v2.1`, `loom-factory-pbr-cascade-base-v2.1`,
and `loom-factory-pbr-cascade-refiner-v2.1`) while preserving all saved `v2`
constructors intact for existing runs and checkpoints:

- **Clean-data parameterization (`x1-to-velocity-v1`)**: The U-Net predicts the
  clean data tensor $\hat{x}_1$ (with the cascaded refiner predicting a residual
  over bilinearly upsampled Stage 1 conditioning, `x1-cond-residual-to-velocity-v1`)
  and derives velocity inside both the MPSGraph and Core ML Spec v7 graphs as
  $v = (\hat{x}_1 - x_t) / \max(1 - t, 0.05)$ under `flow-velocity-mse-v2`. This
  avoids passing full-rank i.i.d. noise $x_0$ through the `4×4` DCR stem and
  low-width bottleneck.
- **Variance-stabilized skip/residual scaling and zero-init AdaGN**: Every residual
  block sum and decoder skip concatenation scales by $1/\sqrt{2}$
  (`inv-sqrt-2-v1`), channel-changing residual skip projections consume `norm1`
  (`skip_projection: pre-norm1-v1`) so decoder skip chains stay unit-variance
  without adding parameters, and AdaGN `.time.weight` projections initialize to
  zero.
- **Bounded timestep schedule (`rectified-flow-heun-v2.1`)**: Training windows
  and sampling queries stay within $t \le 0.95$ using resolution-matched shifts
  ($\alpha = 3.0$ at `1024×1024` single-step, $\alpha = 2.5$ at `256×256` base,
  $\alpha = 2.0$ at `1024×1024` refiner), landing directly on $\hat{x}_1$ on
  the final Heun/Euler step to $t = 1$.

### Flow U-Net v2.2 (full-resolution native direct-velocity flow)

Fresh Flow training defaults to six immutable `v2.2` constructors
(`loom-factory-diffuse-flow-unet-v2.2`,
`loom-factory-diffuse-cascade-base-v2.2`,
`loom-factory-diffuse-cascade-refiner-v2.2`,
`loom-factory-pbr-flow-unet-v2.2`, `loom-factory-pbr-cascade-base-v2.2`,
and `loom-factory-pbr-cascade-refiner-v2.2`) while keeping saved `v2` and `v2.1`
constructors immutable:

- **Full-resolution pixel graphs (`patch_size: 1`)**: Single-step models use a
  7-stage `[1, 1, 2, 3, 4, 4, 4]` U-Net directly at full `1024×1024` pixel
  resolution down to a `16×16` 4-head self-attention bottleneck (`gridMultiple =
  64`); cascaded base uses `[1, 2, 3, 4, 4]` at `256×256`, and cascaded refiner
  uses `[1, 1, 2, 3, 4]` at full `1024×1024` (`gridMultiple = 16`). This avoids
  the 4×4 DCR Nyquist loss above `256×256` and eliminates 4-pixel boundary
  blocking.
- **Direct velocity prediction (`velocity-v1`)**: The network outputs velocity
  $v = x_1 - x_0$ directly (`flow-velocity-mse-v2`, with no $1/(1-t)$ division),
  eliminating $1/(1-t)^2$ gradient spikes at high $t$ so unclipped training
  remains smooth.
- **Variance stabilization & zero-init AdaGN**: Retains $1/\sqrt{2}$ residual/skip
  scaling (`inv-sqrt-2-v1`), pre-`norm1` channel-changing skip projections
  (`skip_projection: pre-norm1-v1`), and zero-initialized AdaGN `.time.weight`.
- **Shifted logit-normal schedule (`rectified-flow-heun-v2.2`)**: Stratified
  training batches draw $u$ via logit-normal quantiles passed through a moderate
  resolution shift ($\alpha = 2.0$ at `1024×1024` single-step, $\alpha = 1.5$ at
  `256` base / `1024` refiner) and sample smoothly across $(0, 1)$.

### Flow U-Net v2.3 (EDM velocity preconditioning & toroidal `AxialContext`)

Fresh Flow training defaults to six immutable `v2.3` constructors
(`loom-factory-diffuse-flow-unet-v2.3`,
`loom-factory-diffuse-cascade-base-v2.3`,
`loom-factory-diffuse-cascade-refiner-v2.3`,
`loom-factory-pbr-flow-unet-v2.3`, `loom-factory-pbr-cascade-base-v2.3`,
and `loom-factory-pbr-cascade-refiner-v2.3`) while keeping saved `v2`, `v2.1`,
and `v2.2` constructors immutable:

- **Toroidal `AxialContext` (`toroidal-row-col-global-v1`)**: Deep bottleneck
  and coarse spatial scales (`axialContextMinLevel = 3` for 7-stage
  single-step, `2` for 5-stage cascade base and refiner) apply GroupNorm(8),
  row-wise circular 3×1 convolution, column-wise circular 1×3 convolution, and
  global 1×1 pooled context summed and activated with SiLU through a
  zero-initialized 1×1 `.axial.out` residual projection. This spreads global
  masonry course/joint consensus across the entire toroidal tile without losing
  translation equivariance or step-0 identity initialization.
- **EDM velocity preconditioning (`edm-velocity-v1` /
  `edm-velocity-cond-residual-v1`)**: Inside both MPSGraph and Core ML Spec v7,
  noisy data is rescaled by $1 / \sqrt{(1 - t)^2 + t^2 \sigma^2}$ with
  $\sigma = 0.5$ (`edm_sigma_data: 0.5`) so network inputs maintain $O(1)$
  variance across $t \in [0, 1]$, and velocity is formed via analytic skip
  $c_{\text{skip}}(t) = (t\sigma^2 - (1-t)) / \bigl((1-t)^2 + t^2\sigma^2\bigr)$
  plus $c_{\text{out}}(t) = \sigma / \sqrt{(1-t)^2 + t^2\sigma^2}$.
- **EDM SNR velocity objective (`flowEDMVelocityMSELoss`,
  `edm-velocity-snr-v1`)**: Multiplies per-sample velocity MSE by
  $\bigl((1 - t)^2 + t^2\sigma^2\bigr) / \sigma^2$, algebraically equal to
  unit-variance $\|F(x_{\text{in}}, t) - y_{\text{target}}\|^2$ at all $t \in
  [0, 1]$.
- **Cascaded refiner residual & Stage 1 conditioning alignment**: `v2.3`
  cascade refiners restore `usesConditioningResidual: true` (adding Stage 1
  conditioning `c` analytically to velocity so step-0 starts near `cond`), augment
  training conditioning with random circular 3×3 binomial blur
  (`circularBlur3x3`), and clamp Stage 1 inference outputs to `[-1, 1]` before
  4× circular bilinear upsampling.
- **Tail-balanced shifted schedule (`rectified-flow-heun-v2.3`)**: Allocates
  10% linearly to low-SNR layout inception `[0.001, 0.15]`, 80% to
  resolution-shifted logit-normal quantiles (`alpha = 2.0` single-step `1024`,
  `1.5` base `256`, `1.25` refiner `1024`), and 10% linearly to fine-detail
  sharpening `[0.85, 0.999]`.

### Flow U-Net v2.4 (Toroidal RoPE axial/2D attention, gated directional strips, and structural edge loss)

Fresh Flow training defaults to six immutable `v2.4` constructors
(`loom-factory-diffuse-flow-unet-v2.4`,
`loom-factory-diffuse-cascade-base-v2.4`,
`loom-factory-diffuse-cascade-refiner-v2.4`,
`loom-factory-pbr-flow-unet-v2.4`, `loom-factory-pbr-cascade-base-v2.4`,
and `loom-factory-pbr-cascade-refiner-v2.4`) while keeping saved `v2`, `v2.1`,
`v2.2`, and `v2.3` constructors immutable:

- **Toroidal Axial Self-Attention (`toroidal-row-col-rope-v1`)**: Replaces `v2.3`
  row/column mean-pooling `AxialContext` with sequential row-wise and column-wise
  4-head self-attention at mid/coarse layout scales (`{4, 5}` for single-step,
  `{2, 3}` for cascade base, `{4}` plus bottleneck for cascade refiner).
  Positive integer 1D Toroidal Harmonic RoPE (`2π * ((m % 32) + 1) * pos / L`)
  preserves exact circular wrap equivariance while separating same-course head-joint
  spacing from vertical bed-to-bed continuity.
- **2D Toroidal Harmonic RoPE (`toroidal-2d-harmonic-v1`)**: Applies separable Y
  and X harmonic rotary position embeddings across the 4 quarters of each
  attention head in the `middle.attn` 2D bottleneck (single-step and cascade base).
- **Gated circular directional strips (`toroidal-gated-dw-1x7-7x1-v1`)**: Depthwise
  circular `1×7` horizontal and `7×1` vertical filters at high/mid structural
  scales (`{2, 3, 4}` single-step, `{1, 2}` base, `{2, 3}` refiner) mixed and
  cross-gated (`val * SiLU(gate)`) into a zero-initialized 1×1 residual to
  resolve T-junctions without smearing across courses.
- **Anti-aliased circular downsampling (`circular-3x3-stride2-v1`)**: Prepends
  1-pixel wrapped top/left context before a `3×3` stride-2 convolution so thin
  vertical lines do not alias across sub-grid phases.
- **Structural edge-weighted EDM loss (`edm-velocity-snr-structural-v1`)**:
  Combines `flowEDMVelocityMSELoss` (`sigma_data = 0.5`) with an unbiased `2 * t^2`-gated
  L2 penalty on multi-scale (`4×`, `8×`, `16×`) circular horizontal/vertical
  differences of implied clean-image error `(1 - t) * (v_hat - v)`, plus sampler
  `rectified-flow-heun-v2.4`.
