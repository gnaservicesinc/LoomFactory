# Loom Factory

Loom Factory is a native macOS app for preparing material datasets, training and comparing models, and creating custom [Texture Studio](https://github.com/gnaservicesinc/Texture_Studio) deployments. [Loom Workshop](https://github.com/gnaservicesinc/LoomWorkshop) provides LoRA training for an installed deployment.

Use **Classifier** to train the material category model. Use **Training** for depth, roughness and normal models. Use **Photo Training** for experimental RGB noise repair, mild blur cleanup and lighting correction.

Open Loom Room and choose a source folder. The folder owns the entire project: settings, training runs, models and exports live in `.loom-factory`. Choosing another folder opens a different project; reopening the first restores its settings and runs. Imports link to original images rather than copying them.

Loom Room reads current image files. Categories, pairing, map roles, review decisions and notes live on the files as metadata, so renaming a file keeps its identity. There is no saved dataset-membership list. The **Dataset** menu shows categories found in the folder, and the viewer and trainer use the same paired-image selection.

Materials, Models, Training and Test Model remember their selections independently while the project is open. When map training finishes, Test Model selects the new model. **Save & Stop** selects the saved checkpoint. Both leave the current tab open.

You can mark materials reviewed, write notes and test saved weights during training. Model tests run between updates, one checkpoint at a time. **Stop Test** leaves training running. Changes to dataset membership and operations that replace or delete weights remain unavailable during training.

The Materials workspace gives the browser and preview the available window height. Select a material or resolution to see its maps immediately; the separate disclosure arrows are optional. **Mark Reviewed** works directly on a collapsed material, records every map in that physical folder, and preserves its category, notes, map roles, ignore decisions and original bytes. **Not reviewed** finds unchecked materials. Previews use a bounded background cache; unchanged folder polls retain the current view and selection. Known diffuse/color, displacement/height, roughness and normal filename conventions are recognized automatically. Numbered Poly Haven colour variants (`col1`, `coll1`, `col_1`, `col2`, and later variants) pair with their matching maps. Bump maps have their own inspection-only type and never substitute for depth targets. **Needs map type** finds unrecognized files; **Ignore this file** keeps a file available for inspection while excluding it from categorization, classifier dataset export and training. DirectX normals are ignored automatically; normal training uses OpenGL maps.

Filename recognition comes before the bundled native map-type classifier. Bump and known unsupported maps such as AO, metallic, gloss, opacity, emission and packed maps never reach its four-class prediction. Only unresolved names receive a classifier suggestion. Guesses are marked in the browser and Image Review; uncertain predictions retain **Choose map type**. Depth and roughness use stricter acceptance thresholds because the supplied model can confuse them. Confidence is a guardrail, not proof that an image belongs to these classes. Manual choices take priority. Suggestions are cached against the source and classifier identity, and original image bytes are preserved.

1. Categorize each material folder once using one diffuse image. Inspect and correct dataset or map types when needed; manual review is optional. Resuming reuses a folder's consistent existing category for its remaining untagged images. Existing tags and reviewed images are preserved; folders with conflicting categories are listed for correction.
2. Train the depth, roughness or normal models needed for each dataset. Training preserves native map precision and uses aligned crops. Choose the training dimensions, image order and crop augmentation; **Exaggerate features** adjusts depth targets without editing the originals.

3. Open **Classifier** to train **Loom Classifier V2** on complete native diffuse maps with a 1K or 2K minimum side. Verify the training and validation counts, adjust the run settings and click **Train Classifier**. Compare saved versions by their validation results and choose the active model. [Classifier training](Docs/Classifier.md) explains the controls and optional dataset export.
4. Export one `.textureloom` package containing the classifier, category models, trainable weights, identities and checksums. The package contains no source images.

The experimental [Diffuse Generator](Docs/DiffuseGenerator.md) trains on a single category. Draw a new 1K or 2K map from a seed and use **Import Diffuse** in Texture Studio to try the saved PNG.

The experimental [Missing Maps](Docs/MissingMapsReplacer.md) tab trains on aligned four-map materials (`diffuse`, OpenGL `normal`, `roughness`, `depth`) to generate any 1–3 missing maps at native resolution from the maps you supply.
5. Include the package when building Texture Studio. The installed app's base model is fixed by that build. Loom Workshop trains compatible LoRAs for it.

Open **Training** inside Loom Room to configure and monitor a run. The network and model-size pickers show exact parameter counts, through roughly four million parameters and custom width/block settings. Fresh training defaults to Original residual at 1,024 pixels and 1,943,893 scalar parameters, keeping every feature layer at native resolution. Pyramid remains an experimental option because saved brick models show sampling-grid artifacts. Saved runs retain their recorded architecture; current project settings can switch fresh training while keeping a similar parameter budget. Individual or all map-training runs can be moved to Trash from the training workspace. Choose AdamW, Adam, SGD momentum or Lion, batch size, gradient accumulation, clipping and weight decay. Learning-rate controls include a constant or cosine schedule and optional warmup. Advanced optimizer coefficients, device, seeds and checkpoint frequency are editable.

For the earlier fast design, start fresh and choose **Network → Compact NAF (comparison)**, then the approximately **1M parameters** model size: 32 channels, seven stages, 999,937 scalar parameters. Choosing this network sets learning rate **0.0001**, weight decay **0** and **Fixed global norm** clipping. Use AdamW and a maximum norm of 1 for the recorded comparison recipe. Its pixel/detail objective is selected automatically; there is no additional objective choice to configure. Original residual and Pyramid checkpoints remain available for A/B comparisons. The first warmed 1K benchmark measured approximately **0.47 s/update**; startup and image loading take additional time. See the [compact comparison evidence](Docs/Validation/compact-naf-2026-10-14.md).

For new Compact NAF v2 runs, choose **Compact NAF v2.1 (shared upsampling)**. It prevents the original decoder from learning different offsets for neighboring pixels on flat surfaces. To try existing weights, select a legacy v2 model or checkpoint in **Test Model**, click **Create v2.1 Copy**, then **Run Model**. The copy averages the four upsampling filters at each stage. It keeps the original run intact and can be used for further training. Review its detail before approval.

Compact NAF uses native grids that are multiples of eight, with a minimum of 32 pixels. Test Model center-crops both imported and project images to at most 2,048 × 2,048 pixels. V1 uses the largest aligned crop in one pass. V2 and v2.1 can use context tiles to preserve unaligned edges. The canonical Float32 EXR preserves raw predictions, including values outside [0,1]; the PNG preview uses a fixed clamped range. Compare full-material detail against the target before approving the model.

The builder shows source material folders and image files for the selected dataset, followed by the pairs that will train or validate at each original resolution. **Run → Source resolution levels** selects one, two, three or all available levels. Each material starts with its smallest paired original large enough for the training crop; two levels include sources up to twice that resolution, and three include up to four times. Only originals already in the source folder are selected. New projects start with one level; older saved projects retain all available resolutions until changed. The run summary counts training and validation pair uses, batches and optimizer updates across the requested epochs. Browser search and file filters do not change these dataset counts.

Crop positions and flip/rotation choices have independent timing: every use, once per epoch or once per run. Flip choices apply to each image pair, with a 50% chance for each enabled horizontal/vertical flip. Image-order randomization remains separate. Held-out validation separates whole material folders, including every resolution, and uses fixed native center crops. It can save/export the best validation weights and stop after a selected number of epochs without improvement. A single-material dataset trains without held-out validation; early stopping requires another tagged material folder. Manual review is optional: current files, dataset tags and matching map roles determine training membership.

Crop origins can use every native pixel position that fits the selected size. Seed **-1** chooses a new system random seed on each start, including continuation, and records it for replay. Fixed seeds allow compatible optimizer and sampler restoration. Two bounded preparation workers overlap image decoding while consuming crops in the original training order.

**Saved checkpoints and models** appears at the top of Training. Select a run to edit its name and notes, test it, reveal its folder or move it to Trash. **Load checkpoint** restores all recorded training settings, including optimizer, crops, augmentation, validation and schedules; the form remains editable afterward. Compatible interrupted checkpoints restore their optimizer state and next image position. Changed settings or completed runs start a new epoch schedule while preserving prior history, cumulative epochs, updates, image visits and measured time. Names and notes are stored separately from immutable run artifacts. Validation loss and completion describe execution; inspect predictions on unseen materials before calling a model production quality.

**Training objective → Native pixel detail (v3, experimental)** adds matching of signed pixel differences at native resolution for depth and roughness. It can branch from a saved checkpoint or exported model. Changing objectives keeps those weights, starts a fresh optimizer, and labels the prior losses separately. Compare its whole-material output with the preserved original before approving it; the default and ordinary continuation keep their existing objective.

**Models** keeps the chosen saved version and **Approve & Use** visible above independently scrolling groups and details. Approval records a human review and chooses that exact version for export. **Test output** opens any saved model or checkpoint with usable native weights, independently of approval or deployment-package availability. Choose any source diffuse or an external image; paired original maps appear beside the input and result when present. Tests center-crop each dimension to at most 2,048 pixels regardless of available memory. They preserve the original file and pixel scale. Testing inputs do not inherit training membership or ignore filters.

Approving a map model permanently removes its older checkpoint revisions, retaining the latest checkpoint's weights, optimizer and best-validation state, the exported model, and training history. Unapproved runs keep their checkpoints for evaluation. **Models → Clean approved checkpoints…** previews the space recoverable from existing approvals and asks before removing those older checkpoints. Changed exports with stale approvals are skipped. Cleanup validates retained tensor checksums and refuses to run while training, testing or an overnight queue owns the project. Saved A/B output files and their compact checkpoint metadata remain available after cleanup; deleted checkpoints can no longer run inference or resume training. Removing approval does not restore deleted checkpoints.

Once a category's current depth, normal and roughness models are approved, **Models → Close Category…** previews downloadable source files and disk savings. Confirming manually saves a provider recovery list and removes those verified originals. Generated, edited, unrecognized and linked files remain, along with every model and approval. Closed categories remain in Models and package exports. **Reopen Category…** restores missing files and their review/pairing tags from current Poly Haven or ambientCG releases; historical source checksums do not block provider fixes. Nothing closes automatically. See [category closing](Docs/ModelManagement.md#closing-a-finished-category).

The queue utility also supports `LoomTrainingQueue --preview-approved-cleanup SOURCE` (read-only) and `LoomTrainingQueue --cleanup-approved-checkpoints SOURCE`. Both report run/checkpoint/file counts and bytes as JSON; execution recomputes and validates the plan under the exclusive project lease. Cleanup unlinks obsolete files permanently instead of moving them to Trash, which would retain their disk usage.

**Test Model → Saved model and checkpoint history** lists the exported model and every saved checkpoint together, including completed runs. Select an epoch/update and choose **Run Model**, or choose **Run This Run's Checkpoints** to process the same unchanged image through the run's saved history in training order. The progression gallery identifies the run and effective clipping on every card and offers independent A/B checkpoint selectors and full-size inspection. **Show All Outputs** reveals numbered epoch/update folders with Float32 EXRs, fixed-scale 16-bit PNG previews and individual test records; `progression.json` records the order, input checksum and any failed checkpoints. Reopening the same run and unchanged input restores its latest saved progression. The sweep uses one model at a time and keeps finished outputs when stopped. It preserves existing model, checkpoint and source files, and can only test checkpoints that were actually saved.

**Compare Two Runs…** opens two completed models side by side, starting with the run and paired input selected in Test Model. Both receive the same native center crop at the smaller saved training size, capped at 2,048 pixels per side. Run IDs, effective clipping, seeds, exported epochs and settings differences identify both versions. Use this to judge whether a setting changes useful relief and detail across materials, including when seeds differ. **Fixed / Max norm 0** and **Off** both disable clipping; inactive clipping warmup values are labeled **Not used**. Saved clipping counts name the run, epoch and applied cap, independently of edits to the next run's controls.

In **Test Model**, residual and Pyramid inference now uses surrounding native
context and discards tile margins affected by the graph's zero padding. This
removes tile-border contamination without retraining or changing saved weights.
Beyond the actual image boundary, only the temporary model input uses reflected
context. Output dimensions match the test crop at native pixel scale.
**Edge handling → Legacy overlap blend (comparison)** retains the earlier result
for A/B review. Compact NAF v1 uses one complete field. See the
[Paper border diagnosis](Docs/Validation/paper-context-inference-2026-10-16.md)
for saved-weight evidence, cost and quality limits.

**Use checkpoint as model** in Models or saved training versions exports that checkpoint's exact weights into a separate selected model version. The original run, its continuation state and its existing exported model remain intact. Review and approve the new candidate when ready; package export uses the selected version. With validation disabled, ordinary training export uses final weights, so an earlier checkpoint can be a better visual choice.

See [checkpoint and Materials validation](Docs/Validation/checkpoint-materials-usability-2026-10-14.md) for the measured checks and remaining installed/live verification boundary.

In **Package**, **Push Approved Models to HF** publishes a selective download manifest, model cards and a Swift inference example. It includes approved active maps, an explicitly selected or approved classifier and selected diffuse exports. **Publish Exported Package** uploads a complete Texture Loom archive separately. Both use your existing Hugging Face sign-in.

**Remove older diffuse checkpoints after a verified push** is on by default. Turn it off in **Package** before pushing to keep every training state. The setting is saved with the source project. It applies only to **Push Approved Models to HF**, including repeat pushes. It never runs when you open a project, review an existing release or publish a package archive.

After a successful push, Factory checks that the Hub revision matches the commit it just uploaded. It verifies the published files and local recovery state for each included diffuse run that is still selected. Older checkpoint files are permanently removed only for runs that pass. The latest resumable checkpoint, inference exports, history, samples and source images stay local. The Hub cannot restore discarded optimizer states.

The Package tab reports recovered space. Open **Run details** for individual checks and reasons a run was skipped. If verification fails or another operation holds the project lock, the upload remains published. Use **Review Published Checkpoints** to verify it again, see space estimates and clean up a named run without another upload.

See [training a material classifier](Docs/Classifier.md) for V4 texture patches, V3 multiscale statistics, the V2 convolutional model and a reproducible V3/V4 comparison. V4 downloads a verified 88 MB DINOv2 Small encoder on first use and trains locally.

A separate [map-type export utility](Scripts/README.md) creates one image per type per material folder for Create ML, using saved map-type tags. It does not train or integrate a map-type classifier.

## Train photo cleanup models

Choose a source folder, then open the **Photo Training** tab. It is also available from the toolbar and **Edit → Photo Training** (Shift-Command-P).

| Stage | Learns from | Purpose |
| --- | --- | --- |
| **Repair** | Aligned noisy/clean or mildly blurred/sharp RGB pairs, plus clean identity pairs | Camera noise and mild blur cleanup |
| **Lighting** | Unevenly lit RGB paired with neutral references | Illumination correction using separate weights |

1. Choose **Generate Training Pairs…** beneath the stage to open its synthetic preset. Review the generated native 1K pairs, or prepare aligned real photo pairs.
2. Choose **Train Repair…** or **Train Lighting…**, then **Import Last Generated Pairs**, **Import Pair Manifest…** or **Use Imported Dataset…**.
3. Train with editable model width, learning rate, seed, epoch limit and time budget. **Checkpoint**, **Save & Stop** and **Continue Checkpoint…** preserve native weights and optimizer state.
4. Use **Test Saved Enhancer…** or **Test Checkpoint…** to compare candidates on unfamiliar surfaces and already-clean photos. Keep useful surface detail and inspect color shifts, halos and lost grain.
5. Include reviewed exports in a Texture Studio build using `PHOTO_REPAIR_MODEL` and/or `PHOTO_LIGHTING_MODEL`. Photo exports are separate from the material `.textureloom` package.

The trainers run natively using a distinct RGB Compact NAF model. These are experimental workflows without qualified pretrained cleanup weights. Synthetic lighting is an initial experiment; hard-shadow removal, generated microdetail and alpha training still require further work. A short execution check or a lower loss does not establish useful learned quality.

See [photo enhancer training](Docs/PhotoEnhancerTraining.md) for settings, real-pair imports, checkpoints and Studio inclusion, and [synthetic photo data](Docs/SyntheticPhotoData.md) for pair generation and split rules.

## Build and verify

Requires Apple Silicon, macOS 26 and a Swift 6.2 toolchain.

```sh
swift test
Scripts/build-app.sh
Scripts/install-app.sh
```

Training runs in native Swift with Metal and MPSGraph. Parameters, gradients and optimizer moments remain on the Apple GPU between updates. ImageIO reads original pixels at native precision, and the app exports Core ML models and compatible Safetensors weights without an interpreter or conversion worker. Stop signals the worker independently, saves completed finite updates and returns after the current GPU operation. Existing project settings and saved weights remain compatible. See [the package contract](Docs/TextureLoomPackage.md) and [native training notes](Docs/NativeTraining.md).

Execution tests establish file handling, training and export behavior. They do not establish prediction quality. Review trained models on unseen materials before shipping a deployment.

Backend contributors should read [model product extension design](Docs/ModelProductExtensions.md) before adding products or processing stages. Product and architecture contracts are versioned independently of image map roles.
