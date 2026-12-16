# Missing maps replacer

**Missing Maps** trains one model to infer any missing material maps (diffuse, OpenGL normal, roughness or height/depth) from whichever maps are already supplied, following the **Training** tab's source discovery, resolution levels, optimizer, batching, gradient accumulation, clipping, learning-rate schedule, optional validation holdout, live checkpoints, continuation/resume, run naming/notes, and safe cleanup controls.

## Training data and patterns

Training discovers all aligned four-map material sets (`diffuse`, OpenGL `normal`, `roughness` and `depth` at matching pairing key and native dimensions of at least **Training dimensions** — `1,024 × 1,024`, `2,048 × 2,048`, or `4,096 × 4,096`) matching `TrainingPairSelector` rules across the chosen **Source resolution levels** (all local `1K–16K` tiers by default, or explicitly `1×`–`16×`). Projects seed defaults from **Training** settings with `0%` validation holdout unless explicitly raised (so held-out validation evaluates masked-out map accuracy on unseen materials when enabled), and persist changes in `.loom-factory/project.json`. Base-size sets run once per epoch while larger `2K–16K` sets draw `cropsPerHighResImage` (`1–16`) distinct non-repeating random native crops per epoch using the same deterministic permutation, background prefetch pipeline, and bounded RAM image cache as the **Training** tab. When a specific category is selected, clicking **Check & Download** explicitly checks and downloads missing Poly Haven diffuse, OpenGL normal, roughness, and displacement maps at the configured resolution levels while preserving pairing keys and existing files. Review flags and notes do not affect training membership; DirectX normals and ignored files are excluded.

Choose **All categories** or one specific category, then choose a training pattern:
- **Any 1, 2, or 3 missing maps** (default): samples any subset of 1–3 missing maps each step so one model handles single missing maps, pairs of missing maps (such as normal + roughness), or geometry-only inputs.
- **Any 1 missing map**: focuses on completing one missing map from the other three.
- **Any 1 or 2 missing maps**: focuses on one or two missing maps.
- **Normal + Roughness + Height → Diffuse**: pairs normal, roughness and depth/height maps directly against the matching diffuse map.

## Model and native contract

The `missing-maps-v1` product uses Compact NAF v2.1 (`loom-factory-missing-maps-compact-v1`) with 12 input channels (`material_maps_and_mask`: `[diffuse(3), normal(3), roughness(1), depth(1), mask(4)]` in `[0, 1]`) and 8 output channels (`completed_maps`: `[diffuse(3), normal(3), roughness(1), depth(1)]`). The mask channels signal `1` for supplied maps and `0` for missing maps, which are neutral-filled in the input tensor (`0.5`, OpenGL flat `[0.5, 0.5, 1.0]`).

Training uses a mask-aware multi-scale L1 + signed native difference loss plus an OpenGL normal angular term on masked-out maps, with configurable optimizer, gradient accumulation, gradient clipping, learning-rate schedule, EMA weights, and optional whole-material validation holdout / early stopping. Horizontal and vertical flips adjust OpenGL normal X/Y components consistently.

## Live checkpoints, Save & Stop, and resuming

During training, **Run progress** (and the File menu) provides **Save Checkpoint** (`⌘S`) and **Save & Stop**, servicing requests cleanly between optimizer updates (and during validation passes) and preserving immutable versioned archives (`checkpoint-<rev>.safetensors`, `optimizer-<rev>.safetensors`, `ema-<rev>.safetensors`, `best-<rev>.safetensors` when validation improves, and `checkpoint-<rev>.json`) plus `checkpoint.json`, `run-version.json`, `request.json`, `progress.json`, and `training.log` under `.loom-factory/missing-map-replacers/<run-id>/`. Quitting Loom Factory during training prompts to **Save & Quit** safely.

- **Continue saved checkpoint**: Restores saved weights and compatible optimizer, EMA, and best-validation state when a fixed seed, training pattern, and settings match; unfinished (`saved_stopped` or `cancelled`) checkpoints resume from their exact saved epoch, sample order, crop, and mask-seed position (`resume_cursor`). Changing the training pattern, crop/optimizer settings, or using seed **−1** continues from the saved weights with a fresh optimizer and epoch schedule while inheriting prior epoch/update history.
- **Continue exported model weights**: Starts from a completed run's exported `weights.safetensors` with a fresh optimizer while locking channel width.
- **Saved checkpoints and models**: Rename runs, add persistent notes (`.loom-factory/missing-map-replacers/run-metadata.json`), inspect training/validation history, promote any saved checkpoint revision (or its lowest-validation-loss weights) to a standalone model with **Use checkpoint as model**, or move individual runs / all replacer runs safely to the macOS Trash.

## Replacing missing maps

Choose a trained model or saved checkpoint revision (including between live updates while training is active), select 1–3 aligned input maps (matching dimensions, at least 32 pixels on each side and multiples of 8, zero resizing), leave the missing slots empty, and click **Generate Missing Maps**. Outputs are written into a new run output folder under `.loom-factory/missing-map-replacers/<run-id>/outputs/`:
- Missing **diffuse**: 16-bit sRGB PNG (`diffuse.png`).
- Missing **normal**: unit-normalized OpenGL 32-bit Float EXR (`normal.exr`) plus 16-bit PNG preview.
- Missing **roughness**: 32-bit Float EXR (`roughness.exr`) plus 16-bit PNG preview.
- Missing **height / depth**: 32-bit Float EXR (`height.exr`) plus 16-bit PNG preview.

Supplied source files are never modified. The current Texture Loom deployment package does not distribute this experimental product.
