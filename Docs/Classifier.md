# Loom material classifier

Use **Classifier** in Loom Room to train a material category model. This model routes a finished diffuse to a category such as Snow or Concrete. The separate map-type classifier identifies the role of a file, such as diffuse or normal.

## Check the data

Choose a minimum side of **1,024** or **2,048** pixels. Each physical material folder contributes one original diffuse with a matching category tag. Factory picks the smallest qualifying native area, with the path breaking ties. Both dimensions must meet the minimum and neither may exceed 8,192. Rectangular maps retain their entire field. Multiple resolutions of the same material belong in the same folder.

The plan counts materials across all categories in the current source folder. It shows skipped folders, total materials, training materials, validation materials and views per epoch. Review flags and notes have no effect. Ignored files, conflicting categories and folders without a qualifying tagged diffuse cannot supply training examples. Reopen closed categories to include them. At least two categories are required for training, and a package needs every category.

**Export Dataset** creates category folders with symbolic links to the same eligible originals. The project stores the label mapping for optional Core ML import. It rescans files and tags when training starts and before publishing the model.

## Choose a split

The validation percentage sets a single rounded budget across all eligible materials. Factory distributes the slots proportionally while retaining at least one training example in each category. For example, 174 eligible materials at 5% gives 165 for training and 9 for validation. Some categories may have no held-out example. Use **Train on all** for zero validation and no held-out score.

Factory hashes same-length files at run start. Byte-identical copies stay together in training to prevent validation leakage. This can reduce the validation count when unique materials are scarce. Conflicting labels on identical inputs stop the run. The start message and saved report show the actual split. Check for near-duplicates and re-encoded copies separately.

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

Completed models live under `.loom-factory/runs`. Both `loom-factory-texture-cnn-v2` and `loom-factory-texture-statistics-v3` take a Float32 `native_rgb` tensor shaped [1, 3, height, width] and return `category` and `probabilities`. Older models retain their original interfaces and reports. V2 remains the default. Classifier weights cannot serve as a material LoRA base.

In Texture Studio use **Import Diffuse** for a finished square map. A manual category choice bypasses classification, including when the source is below the classifier's minimum. The choice is saved with the recipe.
