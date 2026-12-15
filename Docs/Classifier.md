# Material category training

Open **Classifier** in Loom Room. Training uses the current source folder and includes all eligible categories, independently of the material browser and map training selections. At least two categories need tagged diffuse images. The separate map-role classifier still identifies diffuse, normal, depth and roughness maps.

## Choose the network

- **Vision + MLP** trains two dense layers on 768 features from the fixed macOS Vision scene encoder v2. The 360 × 360 input is fixed. Choose 64, 128 or 256 hidden units. The encoder runs once per view and its features stay in memory for this run. This is the default for small collections.
- **Texture CNN** learns all filters from scratch. Choose 64, 128, 192 or 256 pixels per side and a starting width of 8, 16 or 32 channels. Five stride-two convolution stages use batch normalization and leaky ReLU. A classifier combines the global average responses from all five scales. Core ML export folds the running statistics into the kernels and biases.

Both use native Swift and Metal with softmax cross-entropy, AdamW, a cosine learning rate schedule and gradient clipping. No separate training app or dataset export is required. Set the initial learning rate, weight decay, maximum epochs, batch size, views per material, augmentation, class balancing, seed, validation percentage and early stopping patience. Every run starts with new weights. **Reuse Settings** copies the selected run's configuration.

## Check the data

Each physical material folder contributes one tagged diffuse image. Factory prefers native 1K and falls back to the closest available resolution. Untagged diffuse images, ignored files and folders with conflicting category tags stay out. Review flags and notes do not affect training. Closed categories with no usable sources need reopening to be included in a new model. Package export requires all categories.

Validation reserves whole materials within each category before augmentation. A nonzero percentage reserves at least one material whenever the category has two or more, and always leaves one for training. A single material stays in training. Use the same seed, files and validation percentage to compare runs.

Each training material gets one full view and additional crops up to the requested count. The CNN refreshes crops each epoch. Vision reuses the same seeded views, keeping its first view unmodified. Optional transforms use flips and quarter turns. Balancing repeats smaller categories up to eight times. The displayed views per epoch include repeats. Validation sees only the unmodified full view of each reserved material.

## Choose a saved version

**Train Classifier** runs in the background. **Stop** cancels the candidate and leaves previous versions intact. With validation, Factory saves the epoch with the highest number of correct predictions, breaking ties by lower validation cross-entropy. Patience counts consecutive epochs without improvement. Zero disables early stopping. Without validation, Factory saves the final epoch and shows no validation score.

The saved model's validation accuracy and category counts come from running the compiled Core ML model on the reserved images. Reduced precision can change close predictions relative to the epoch log. Training accuracy counts predictions during updates on the training views. Validation guides epoch selection, so assess quality separately on unseen materials before approval.

Each completed run in `.loom-factory/runs` contains `model.mlmodel`, `weights.safetensors`, `metrics.csv`, `model.json` and `artifact.json`. The two architecture IDs are `loom-factory-vision-mlp-v1` and `loom-factory-texture-cnn-v1`. Both use the fixed image input `image`, string output `category` and dictionary `probabilities`. Only the classification layers are trained for Vision. Classifier weights do not provide a map LoRA base.

**Use latest saved model** follows new completions. Selecting a specific version pins it for **Categorize** and **Package**. **Models** records approval separately. New runs never replace a pinned choice. With no project classifier the bundled starter can still categorize materials.

**Export Dataset** creates new category directories with symbolic links to native 1,024 × 1,024 diffuse images. This optional export skips folders without a tagged 1K image and reports skipped folders in Run details. The project stores only the category label mapping for import. **Import Core ML Model** accepts a compatible string-label classifier that covers the current categories.
