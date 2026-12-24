# Loom material classifier

Use **Classifier** in Loom Room to train a material category model. This model routes a finished diffuse to a category such as Snow or Concrete. The separate map-type classifier identifies the role of a file, such as diffuse or normal.

## Check the data

Choose a minimum side of **1,024** or **2,048** pixels. Each physical material folder contributes one original diffuse with a matching category tag. Factory picks the smallest qualifying native area, with the path breaking ties. Both dimensions must meet the minimum and neither may exceed 8,192. Rectangular maps retain their entire field. Multiple resolutions of the same material belong in the same folder.

The plan counts materials across all categories in the current source folder. It shows skipped folders, total materials, training materials, validation materials and views per epoch. Review flags and notes have no effect. Ignored files, conflicting categories and folders without a qualifying tagged diffuse cannot supply training examples. Reopen closed categories to include them. At least two categories are required for training, and a package needs every category.

**Export Dataset** creates category folders with symbolic links to the same eligible originals. The project stores the label mapping for optional Core ML import. It rescans files and tags when training starts and before publishing the model.

## Choose a split

The validation percentage sets a single rounded budget across all eligible materials. Factory distributes the slots proportionally while retaining at least one training example in each category. For example, 174 eligible materials at 5% gives 165 for training and 9 for validation. Some categories may have no held-out example. Use **Train on all** for zero validation and no held-out score.

Factory hashes same-length files at run start. Byte-identical copies stay together in training to prevent validation leakage. This can reduce the validation count when unique materials are scarce. Conflicting labels on identical inputs stop the run. The start message and saved report show the actual split. Check for near-duplicates and re-encoded copies separately.

## V4 · Texture patches

Choose **V4 · Texture patches** and click **Apply V4 training settings**. The preset keeps the current minimum side, validation percentage and seed. Set all three explicitly when comparing against V3.

V4 uses [Meta DINOv2 Small](https://huggingface.co/facebook/dinov2-small) as a frozen feature extractor. The first run downloads an 88 MB checkpoint from Hugging Face, verifies its SHA-256 and stores it in the user's Loom Factory encoder cache. Training runs locally. Further runs reuse the verified cache until it is cleared. Each saved Core ML model includes its own copy of the encoder and the Apache 2.0 license. It works offline. The separate `weights.safetensors` contains the fitted normalization and classifier head. The `model.json` file identifies the required encoder revision and checksum.

The model averages neighboring pixels, resamples the whole field to 336 × 336 and analyzes 576 patches of 14 × 14 pixels. It combines the whole-image feature with the mean and mean absolute deviation of the patch features. This gives the classifier information about both common patterns and how much they vary across the surface. No object boxes or crop labels are needed. The reduction can hide very fine grain and can stretch rectangular patterns.

Factory fits the center and scale of these 1,152 measurements on the training materials alone. It uses the same bounded normalization, linear softmax head and optimizer as V3. Only the head learns category weights. The pretrained encoder brings knowledge from other images, so comparing V3 and V4 measures the complete models with different pretraining histories.

### Reproduce a paired comparison

From the Loom Factory repository, set `source` to the project and write to a separate, empty output directory. This opt-in evaluation bypasses the active classifier registry and leaves the selected model alone.

```sh
source=/opt/ipde/sources_mats
output="$(mktemp -d)"
for network in V3 V4; do
    LOOM_TEXTURE_EVALUATION_SOURCE="$source" \
    LOOM_TEXTURE_EVALUATION_OUTPUT="$output/$network" \
    LOOM_TEXTURE_EVALUATION_NETWORK="$network" \
    LOOM_TEXTURE_EVALUATION_SEED=536277435 \
    swift test -c release --filter ClassifierTrainingTests/testTextureStatisticsRealMaterialComparisonWhenConfigured
done
```

Compare the two `SPLIT` lines first. Both training and validation digests must match. They cover the category and file contents for each material in order. The test uses 1K minimum, 50% validation, one unmodified view, balancing, 50 epochs and no early stopping. Compare the `HELDOUT` counts for epoch 50 as well as the validation-selected epochs. The latter use validation results to choose the best checkpoint. Repeating seeds on the same collection measures sensitivity to the split. It cannot establish accuracy on an independent collection.

### Initial V4 evaluation

On 23 December 2026, `sources_mats` supplied 176 qualifying materials in 16 categories. Each row uses 88 training and 88 held-out materials. All paired digests matched. Numbers count first-choice hits from the compiled Core ML exports.

| Split seed | V3 epoch 50 | V4 epoch 50 | V3 best (epoch) | V4 best (epoch) |
|---|---:|---:|---:|---:|
| 536277435 | 28 | 61 | 32 (25) | 63 (4) |
| 42 | 31 | 63 | 32 (27) | 63 (14) |
| 20261223 | 27 | 56 | 28 (24) | 58 (3) |

At epoch 50, mean accuracy increased from 32.6% to 68.2%. Mean recall with equal weight for each category increased from 30.9% to 59.0%. The initial feature experiment used the first split. The third split was reserved until the design was fixed. The data overlap across seeds. On the first split, the selected V4 correctly identified one of four Drywall and one of three Medium Particles materials. More examples and fresh evaluation are needed before relying on automatic category selection.

Run the Core ML reference and package tests with `LOOM_TEST_PATCH_ENCODER=1 swift test -c release --filter ClassifierTrainingTests`. Add `LOOM_TEST_PATCH_DOWNLOAD=1` to exercise cancellation and recovery of a corrupted cache with an isolated live download.

## V3 · Multiscale texture statistics

Choose **V3 · Multiscale texture statistics** to learn from grain, seams and repeated surface patterns. The model uses no bounding boxes or object locations. It measures color moments and five directional luminance contrasts at each of eight scales spanning 2 to 256 pixels. Mean absolute contrast, squared energy and soft edge occupancy help distinguish a few strong edges from widespread grain. All 126 measurements describe one material.

Factory computes each orientation once per run with the same Core ML feature extractor used in the export. It fits the center and scale using only the original training fields, bounds the normalized responses with `tanh`, then learns a linear softmax classifier with AdamW. Model width only applies to V2. V3 can still confuse unrelated surfaces with similar colors and structure. A different physical scale per pixel can also change its prediction.

For a first comparison, use 1K minimum side, one view, transforms off, balancing on, 50 epochs, batch size 16, learning rate 0.005, weight decay 0.01 and patience 0. Freeze the folder and seed before comparing. Select a validation budget that leaves enough training examples in each category. Keep a separate set of new materials for a final check.

## V2 · Texture CNN

Five stride-one convolution layers keep the native spatial resolution with bounded `tanh` activations. Their dilation rates are 1, 1, 2, 4 and 8, giving a dense 31-pixel local receptive field without downsampling. Most first-layer filters start as local contrast detectors. The classifier collects whole-field centered RGB first and second moments plus each layer's signed mean and mean-absolute contrast energy into the linear category readout. It has no resized inputs, cropped training views, spatial downsampling or image pyramids.

Metal processes overlapping regions with 15 pixels of surrounding context where available. Each original pixel counts once in the whole-image score. The backward pass uses that score to accumulate gradients for the full material. Batch size controls how many views contribute to an AdamW update, including a shorter last batch. Views stream through a bounded preparation queue. Training uses softmax cross-entropy, cosine learning rate decay and no gradient clipping.

Choose 8, 16 or 32 channels. Optional flips and quarter turns rearrange whole pixels exactly. A material cycles through all eight orientations before one repeats in an epoch. Extra views with transforms disabled repeat the same image. Balancing repeats minority categories up to eight times. Validation always sees unmodified whole fields.

Set **Seed** to **−1** to sample a fresh seed once at the start of each run. The saved report records the actual seed and the requested value. Use the same fixed seed, settings and files to compare runs. Existing V1 preferences migrate to the 1K minimum with one whole view and cap older V1 batch sizes and learning rates to V2 defaults. Check the learning rate and batch size when reusing an older configuration.

## Choose a saved version

Each completed update replaces the last finite weights atomically under `.loom-factory/classifier-checkpoints/<run-id>/`. This folder contains the run settings, resolved seed, category counts and metrics for completed epochs. **Stop** after an update also saves a Core ML model there. A stopped run never changes the active version. These are weights for recovery and inspection, without optimizer or sampler state.

With validation, Factory chooses the epoch with the most correct predictions, breaking ties by lower cross-entropy. Patience counts epochs without improvement. Zero disables early stopping. Factory saves the final epoch separately when it differs from the best. Without validation, the last epoch is the saved version. **Use latest saved model** follows the best available result from the most recent completion. Choosing an explicit model pins it for **Categorize** and **Package**.

Saved validation results come from running the compiled Core ML export on the reserved materials. Training accuracy counts predictions made during updates. Validation helps select the epoch, so check additional unseen materials before approving a model. **Models** records approval separately.

Completed models live under `.loom-factory/runs`. The `loom-factory-texture-cnn-v2`, `loom-factory-texture-statistics-v3` and `loom-factory-texture-patch-v4` models take a Float32 `native_rgb` tensor shaped [1, 3, height, width] with RGB values in 0…1 and return `category` and `probabilities`. Older models retain their original interfaces and reports. V2 remains the default. Classifier weights cannot serve as a material LoRA base.

In Texture Studio use **Import Diffuse** for a finished square map. A manual category choice bypasses classification, including when the source is below the classifier's minimum. The choice is saved with the recipe.
