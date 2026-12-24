import AppKit
import LoomCore
import LoomNative
import SwiftUI

struct TrainingPanel: View {
    @Bindable var model: FactoryModel
    @State private var customArchitecture = false
    @State private var optimizerTuning = false
    @State private var comparingModels = false
    @State private var managedVersionID = ""

    init(model: FactoryModel, showTuning: Bool = false) {
        self.model = model
        _customArchitecture = State(initialValue: showTuning)
        _optimizerTuning = State(initialValue: showTuning)
    }

    var body: some View {
        FactoryPanel("Train a dataset", subtitle: "Train with native Swift and the Apple GPU from paired diffuse and material maps.") {
            datasetSelection.disabled(model.busy)
            if model.selectedCategoryIsClosed {
                Label("This category is closed. Reopen it from Models to restore its sources before training.", systemImage: "archivebox")
                    .font(.callout).foregroundStyle(.orange).accessibilityIdentifier("training.closedCategory")
            }
            trainedModels
            pairReadiness
            trainingSection("Model", symbol: "cube") { architectureSettings }
            trainingSection("Optimizer and batches", symbol: "slider.horizontal.3") { optimizerSettings }
            trainingSection("Run", symbol: "play.circle") { runSettings }
            trainingSection("Crops and image order", symbol: "crop.rotate") { cropSettings }
            trainingSection("Learning-rate schedule", symbol: "chart.xyaxis.line") { learningRateSettings }
            trainingSection("Validation and checkpoints", symbol: "checkmark.seal") { validationSettings }
            runSummary
            if let issue = model.trainingOptionsIssue {
                Label(issue, systemImage: "exclamationmark.triangle")
                    .font(.callout).foregroundStyle(.orange)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("training.optionsIssue")
            }
            FactoryActionButton(title: startButtonTitle, symbol: "play.fill", prominent: true) {
                model.trainMap()
            }.disabled(!model.canTrain)
                .accessibilityIdentifier("training.start")
            TrainingRunDeletionControl(model: model)
        }
        .sheet(isPresented: $comparingModels) { ModelComparisonView(model: model) }
    }

    private var datasetSelection: some View {
        HStack(alignment: .top, spacing: 20) {
            VStack(alignment: .leading, spacing: 7) {
                Text("Dataset").font(.caption.weight(.medium)).foregroundStyle(.secondary)
                Picker("Dataset", selection: Binding(get: { model.selectedDataset?.id ?? "" }, set: { model.selectedDatasetID = $0 })) {
                    Text("Choose a dataset").tag("")
                    ForEach(model.snapshot?.datasets ?? [], id: \.id) { Text($0.name).tag($0.id) }
                }.labelsHidden().frame(maxWidth: .infinity)
                    .accessibilityIdentifier("training.dataset")
            }
            VStack(alignment: .leading, spacing: 7) {
                Text("Map to train").font(.caption.weight(.medium)).foregroundStyle(.secondary)
                Picker("Map to train", selection: $model.selectedMap) {
                    ForEach(MapRole.targets) { Text($0.displayName).tag($0) }
                }.labelsHidden().frame(maxWidth: .infinity)
                    .accessibilityIdentifier("training.map")
            }
        }
    }

    private var pairReadiness: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 9) {
                Image(systemName: "square.stack.3d.up").foregroundStyle(FactoryStyle.accent)
                if let dataset = model.selectedDataset {
                    Text("\(model.eligiblePairCount.formatted()) \(model.selectedMap.displayName.lowercased()) \(model.eligiblePairCount == 1 ? "pair" : "pairs") ready in \(dataset.name)")
                        .font(.callout.weight(.medium))
                } else {
                    Text("Choose the dataset to train.").font(.callout).foregroundStyle(.secondary)
                }
            }
            Text("Uses current files tagged for this dataset with matching map types and native dimensions. Maps share each crop and transform; originals are preserved.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if let plan = model.trainingPlan {
                Divider().padding(.vertical, 4)
                TrainingSourceSummary(plan: plan)
            } else if model.selectedDataset != nil {
                let sources = model.selectedDatasetSourceCounts
                Text("\(countLabel(sources.folders, singular: "source material folder", plural: "source material folders")) · \(countLabel(sources.images, singular: "image file", plural: "image files"))")
                    .font(.caption).monospacedDigit().accessibilityIdentifier("training.sourceCounts")
            }
        }.padding(12).frame(maxWidth: .infinity, alignment: .leading)
            .background(FactoryStyle.accent.opacity(0.06), in: RoundedRectangle(cornerRadius: 9))
    }

    private var runSettings: some View {
        Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 11) {
            row("Training dimensions", detail: "Native pixels; larger maps supply random crops.") {
                Picker("Training dimensions", selection: imageSizeBinding) {
                    ForEach([256, 512, 1024, 2048, 4096], id: \.self) { value in
                        Text("\(value.formatted()) × \(value.formatted())").tag(value)
                    }
                }.labelsHidden().accessibilityIdentifier("training.imageSize")
            }
            row("Source resolution levels", detail: "Missing Poly Haven originals download before training. Match category fills gaps through the category’s highest local tier, capped at 8K. 16K requires an explicit choice. Training still uses native crops.") {
                Picker("Source resolution levels", selection: $model.settings.training.sourceResolutionLevels) {
                    Text("1 (base)").tag(1)
                    Text("2 (up to 2×)").tag(2)
                    Text("3 (up to 4×)").tag(3)
                    Text("4 (up to 8×)").tag(4)
                    Text("5 (up to 16×, includes 16K)").tag(5)
                    Text("Match category (up to 8K)").tag(0)
                }.labelsHidden().accessibilityIdentifier("training.sourceResolutionLevels")
            }
            row("Prepare source images", detail: "Check and download missing diffuse and selected target maps, then refresh dataset counts.") {
                Button("Check & Download") { model.prepareTrainingSources() }
                    .disabled(model.selectedDataset == nil || model.selectedCategoryIsClosed || model.busy || model.effectiveTrainingSettings.validationIssue != nil)
                    .accessibilityIdentifier("training.prepareSources")
            }
            row("Keep decoded images in RAM", detail: "Loads images as training needs them while workers prepare upcoming images. Older entries are evicted at the limit; larger datasets keep training.") {
                Toggle("Keep decoded images in RAM", isOn: $model.settings.training.cacheImagesInMemory)
                    .labelsHidden().toggleStyle(.checkbox).accessibilityIdentifier("training.cacheImagesInMemory")
            }
            if model.settings.training.cacheImagesInMemory {
                numberRow("Image cache limit (MiB)", value: $model.settings.training.imageCacheLimitMB,
                    detail: "Maximum decoded source pixels kept in RAM. Leave enough headroom for Metal training memory; off streams images with bounded prefetch.", identifier: "training.imageCacheLimitMB")
            }
            numberRow("Epochs", value: $model.settings.training.epochs, detail: "One pass through the training images.", identifier: "training.epochs")
            row("Training device", detail: "Native MPSGraph training uses the Apple GPU.") {
                Picker("Training device", selection: $model.settings.training.device) {
                    ForEach([TrainingDevice.automatic, .metal]) { Text($0.displayName).tag($0) }
                    if model.settings.training.device == .cpu { Text("CPU (unavailable for native training)").tag(TrainingDevice.cpu) }
                }.labelsHidden().accessibilityIdentifier("training.device")
            }
            numberRow("Random seed", value: $model.settings.training.seed, detail: "-1 chooses a new system seed on every start or resume, with a fresh optimizer and image order. Set a fixed seed to retain compatible optimizer and sampler state. Run details record the seed actually used.", identifier: "training.seed")
        }
    }

    private var architectureSettings: some View {
        VStack(alignment: .leading, spacing: 11) {
            Picker("Start this run", selection: Binding(get: { model.effectiveStartMode }, set: { model.setTrainingStartMode($0) })) {
                ForEach(FactoryTrainingStartMode.allCases) { Text($0.displayName).tag($0) }
            }.accessibilityIdentifier("training.startMode")
            if continuing {
                Picker("Saved version", selection: Binding(
                    get: { model.selectedTrainingVersion?.id ?? "" }, set: { model.selectedTrainingVersionID = $0 }
                )) {
                    if model.continuableModelVersions.isEmpty { Text("No saved weights for this map").tag("") }
                    ForEach(model.continuableModelVersions) { version in
                        Text(ModelVersionPresentation.title(version)).tag(version.id)
                    }
                }.accessibilityIdentifier("training.continueVersion")
                Text(model.effectiveStartMode == .exportedModel
                     ? "Starts from the exported weights of this version, including lowest validation loss weights when that run exported them. A fresh optimizer uses the settings below."
                     : "Restores saved weights and compatible optimizer state. Unfinished checkpoints resume their saved image position when settings and sources match. Older checkpoints use a fresh optimizer; changing training settings starts a new epoch schedule.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                HStack {
                    Text("Saved settings are loaded. Edit crop size, targets and training controls below; network dimensions must match the selected weights.")
                    Spacer()
                    Button("Restore saved settings") { model.restoreSelectedTrainingSettings() }
                        .accessibilityIdentifier("training.restoreSavedSettings")
                }
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                if model.selectedMap != .normal && model.effectiveTrainingSettings.scalarLoss == .absoluteV1 {
                    Text("This version keeps the original scalar training loss. For saturated white or black output, choose a stable objective below to branch from these weights with a fresh optimizer.")
                        .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                        .accessibilityIdentifier("training.legacyScalarLoss")
                }
            } else {
                Text("Starts new weights and keeps every previous version. A successful replacement becomes the model used for package export.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            if selectedNetwork.isCompact {
                let defaultObjective = selectedNetwork.defaultObjective(for: model.selectedMap)
                let fallbackObjective = continuing
                    ? ((model.effectiveStartMode == .exportedModel
                        ? model.selectedTrainingVersion?.settings?.scalarLoss
                        : model.selectedCheckpoint?.scalarLoss) ?? defaultObjective)
                    : (model.settings.training.scalarLoss.isCompactObjective ? model.settings.training.scalarLoss : defaultObjective)
                let defaultLabel = continuing ? "Saved (\(fallbackObjective.displayName))" : "Default (\(fallbackObjective.displayName))"
                Picker("Training objective", selection: $model.trainingScalarLossOverride) {
                    Text(defaultLabel).tag(Optional<NativeScalarLoss>.none)
                    Text(objectiveOptionLabel(.linearDetailV1, defaultObjective: defaultObjective)).tag(Optional(NativeScalarLoss.linearDetailV1))
                    Text(objectiveOptionLabel(.sharpDetailV2, defaultObjective: defaultObjective)).tag(Optional(NativeScalarLoss.sharpDetailV2))
                    Text(objectiveOptionLabel(.squaredStructureV1, defaultObjective: defaultObjective)).tag(Optional(NativeScalarLoss.squaredStructureV1))
                }.accessibilityIdentifier("training.compactLoss")
                Text(compactObjectiveDescription(model.effectiveTrainingSettings.scalarLoss))
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            } else if model.selectedMap != .normal {
                let defaultObjective = selectedNetwork.defaultObjective(for: model.selectedMap)
                let fallbackObjective = continuing
                    ? ((model.effectiveStartMode == .exportedModel
                        ? model.selectedTrainingVersion?.settings?.scalarLoss
                        : model.selectedCheckpoint?.scalarLoss) ?? defaultObjective)
                    : (!model.settings.training.scalarLoss.isCompactObjective ? model.settings.training.scalarLoss : defaultObjective)
                let defaultLabel = continuing ? "Saved (\(fallbackObjective.displayName))" : "Default (\(fallbackObjective.displayName))"
                Picker("Training objective", selection: $model.trainingScalarLossOverride) {
                    Text(defaultLabel).tag(Optional<NativeScalarLoss>.none)
                    Text(objectiveOptionLabel(.absoluteV1, defaultObjective: defaultObjective)).tag(Optional(NativeScalarLoss.absoluteV1))
                    Text(objectiveOptionLabel(.logitCrossEntropyV2, defaultObjective: defaultObjective)).tag(Optional(NativeScalarLoss.logitCrossEntropyV2))
                    Text(objectiveOptionLabel(.nativeDetailV3, defaultObjective: defaultObjective)).tag(Optional(NativeScalarLoss.nativeDetailV3))
                }.accessibilityIdentifier("training.scalarLoss")
                Text(scalarObjectiveDescription(model.effectiveTrainingSettings.scalarLoss))
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                if continuing, model.trainingScalarLossOverride != nil,
                   model.effectiveTrainingSettings.scalarLoss != model.selectedTrainingVersion?.savedSettings?.scalarLoss {
                    Text("Changing the objective keeps the selected weights and starts a new optimizer and epoch schedule.")
                        .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                        .accessibilityIdentifier("training.changedScalarLoss")
                }
            }
            VStack(alignment: .leading, spacing: 5) {
                Text("Model / checkpoint name").font(.caption.weight(.medium)).foregroundStyle(.secondary)
                TextField("Name this run, e.g. Bark depth · lower learning rate", text: $model.runLabel)
                    .textFieldStyle(.roundedBorder).accessibilityIdentifier("training.runLabel")
            }
            Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 11) {
                row("Network", detail: selectedNetwork.detail) {
                    Picker("Network", selection: networkBinding) {
                        ForEach(TrainingNetwork.allCases) { network in
                            Text(network.displayName).tag(network)
                        }
                    }.labelsHidden().accessibilityIdentifier("training.network")
                }
                row("Model size", detail: "Larger models use more memory and take longer to train.") {
                    Picker("Model size", selection: presetBinding) {
                        ForEach(TrainingModelPreset.allCases) { preset in
                            Text(preset.label(map: model.selectedMap, network: selectedNetwork)).tag(preset)
                        }
                    }.labelsHidden().accessibilityIdentifier("training.modelPreset")
                }
            }.disabled(continuing)
            HStack(spacing: 8) {
                Image(systemName: "number.square").foregroundStyle(FactoryStyle.accent)
                Text("\(model.effectiveTrainingSettings.parameterCount(map: model.selectedMap).formatted()) trainable parameters")
                    .font(.callout.weight(.semibold)).monospacedDigit()
                Spacer()
                Text(selectedNetwork.isCompactV2
                     ? "\(model.effectiveTrainingSettings.modelWidth) channels · 10 blocks · 7 stages"
                     : selectedNetwork == .compactNAF
                        ? "\(model.effectiveTrainingSettings.modelWidth) channels · 7 stages"
                        : "\(model.effectiveTrainingSettings.modelWidth) channels · \(model.effectiveTrainingSettings.modelBlocks) blocks")
                    .font(.caption).foregroundStyle(.secondary)
            }.accessibilityElement(children: .combine).accessibilityIdentifier("training.parameterCount")
            DisclosureGroup("Custom architecture", isExpanded: $customArchitecture) {
                Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 11) {
                    numberRow("Channel width", value: architectureWidthBinding, detail: "8–256 channels. Custom sizes are supported.", identifier: "training.modelWidth")
                    if !selectedNetwork.isCompact {
                        numberRow("Residual blocks", value: architectureBlocksBinding, detail: "1–12 blocks. More blocks add capacity and compute.", identifier: "training.modelBlocks")
                    }
                }.padding(.top, 8).disabled(continuing)
            }.font(.callout)
        }.toggleStyle(.checkbox)
    }

    private var optimizerSettings: some View {
        VStack(alignment: .leading, spacing: 11) {
            Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 11) {
                row("Optimizer", detail: optimizerDescription) {
                    Picker("Optimizer", selection: $model.settings.training.optimizer) {
                        ForEach(TrainingOptimizer.allCases) { Text($0.displayName).tag($0) }
                    }.labelsHidden().accessibilityIdentifier("training.optimizer")
                }
                numberRow("Learning rate", value: $model.settings.training.learningRate, detail: model.settings.training.optimizer == .lion ? "For Lion, consider starting at 0.0001." : "The starting update size.", identifier: "training.learningRate")
                numberRow("Batch size", value: $model.settings.training.batchSize, detail: "Images processed together; raises memory use.", identifier: "training.batchSize")
                numberRow("Gradient accumulation", value: $model.settings.training.gradientAccumulationSteps, detail: "Batches per update. Each batch runs a forward and backward pass; 2 batches therefore take about twice the training work per update.", identifier: "training.gradientAccumulation")
                row("Gradient clipping", detail: "Clips the global L2 norm after all accumulated gradients are averaged, before the optimizer update.") {
                    Picker("Gradient clipping", selection: $model.settings.training.gradientClipPolicy) {
                        ForEach(TrainingGradientClipping.allCases) { Text($0.displayName).tag($0) }
                    }.labelsHidden().accessibilityIdentifier("training.gradientClipPolicy")
                }
                if model.settings.training.gradientClipPolicy != .off {
                    numberRow("Max norm", value: $model.settings.training.gradientClipNorm, detail: "Maximum global norm; warmup increases toward this cap. 0 disables clipping.", identifier: "training.gradientClipping")
                    if model.settings.training.gradientClipPolicy == .warmup && model.settings.training.gradientClipNorm > 0 {
                        numberRow("Initial max norm", value: $model.settings.training.gradientClipWarmupStartNorm, detail: "Smaller cap for the first update; must be at most Max norm.", identifier: "training.gradientClipWarmupStartNorm")
                        numberRow("Warmup updates", value: $model.settings.training.gradientClipWarmupUpdates, detail: "Optimizer updates until the cap reaches Max norm. Separate from learning-rate warmup.", identifier: "training.gradientClipWarmupUpdates")
                    }
                }
            }
            if model.settings.training.gradientClipPolicy != .off && model.settings.training.gradientClipNorm == 0 {
                Label("Clipping off — Max norm is 0. This has the same behavior as choosing Off.", systemImage: "info.circle")
                    .font(.callout).foregroundStyle(.secondary)
                    .accessibilityIdentifier("training.clippingDisabledByZero")
            }
            DisclosureGroup("Optimizer tuning", isExpanded: $optimizerTuning) {
                Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 11) {
                    numberRow("Weight decay", value: $model.settings.training.weightDecay, detail: "Regularization strength. 0 disables it.", identifier: "training.weightDecay")
                    row("Selective weight decay", detail: "Exclude biases, normalization affines, residual branch scales and depthwise spatial filters from decay.") {
                        Toggle("Exclude biases, norms & depthwise from decay", isOn: $model.settings.training.excludeNormAndBiasFromWeightDecay)
                            .labelsHidden().toggleStyle(.checkbox).accessibilityIdentifier("training.excludeNormAndBiasFromWeightDecay")
                    }
                    if model.settings.training.optimizer == .sgd {
                        numberRow("Momentum", value: $model.settings.training.momentum, detail: "Carry part of the previous update forward.", identifier: "training.momentum")
                    } else {
                        numberRow("Beta 1", value: $model.settings.training.beta1, detail: "First-moment decay.", identifier: "training.beta1")
                        numberRow("Beta 2", value: $model.settings.training.beta2, detail: model.settings.training.optimizer == .lion ? "Momentum decay for Lion; 0.99 is a usual starting value." : "Second-moment decay.", identifier: "training.beta2")
                    }
                    row("EMA weights", detail: "Maintain an exponential moving average of trained weights on GPU.") {
                        Toggle("Track exponential moving average (EMA)", isOn: $model.settings.training.useEMA)
                            .labelsHidden().toggleStyle(.checkbox).accessibilityIdentifier("training.useEMA")
                    }
                    if model.settings.training.useEMA {
                        numberRow("EMA decay", value: $model.settings.training.emaDecay, detail: "Smoothing factor (0.5 to < 1.0), typically 0.995 or 0.999.", identifier: "training.emaDecay")
                        row("Export & validate EMA", detail: "Validate and export the smoothed EMA weights instead of raw weights.") {
                            Toggle("Export & validate EMA weights", isOn: $model.settings.training.exportEMAWeights)
                                .labelsHidden().toggleStyle(.checkbox).accessibilityIdentifier("training.exportEMAWeights")
                        }
                    }
                }.padding(.top, 8)
            }.font(.callout)
        }
    }

    private var learningRateSettings: some View {
        Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 11) {
            row("Schedule", detail: scheduleDescription(model.settings.training.learningRateSchedule)) {
                Picker("Learning-rate schedule", selection: $model.settings.training.learningRateSchedule) {
                    ForEach(TrainingLearningRateSchedule.allCases) { Text($0.displayName).tag($0) }
                }.labelsHidden().accessibilityIdentifier("training.learningRateSchedule")
            }
            numberRow("Warmup epochs", value: $model.settings.training.warmupEpochs, detail: "Start with smaller updates. 0 skips epoch warmup.", identifier: "training.warmupEpochs")
            numberRow("Warmup updates", value: $model.settings.training.warmupUpdates, detail: "Step-based linear warmup. Overrides Warmup epochs when greater than 0.", identifier: "training.warmupUpdates")
            if model.settings.training.learningRateSchedule != .constant {
                numberRow("Final rate ratio", value: $model.settings.training.minimumLearningRateRatio, detail: "Fraction of the starting rate at the end; 0.1 means 10%.", identifier: "training.minimumLearningRateRatio")
            }
        }
    }

    private var cropSettings: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Each epoch uses new random native crops from larger sources without scaling or rotation. Set how many times each resolution appears per epoch below (0 skips a resolution).")
                .font(.caption).foregroundStyle(.secondary)
            Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 11) {
                numberRow("Crops per larger image", value: $model.settings.training.cropsPerHighResImage,
                    detail: "Default exposures per epoch for resolutions larger than Training dimensions when no resolution-specific count is set.",
                    identifier: "training.cropsPerHighResImage")
            }
            PerResolutionVisitsControls(
                resolutions: model.trainingPlan?.resolutions ?? [],
                imageSize: model.effectiveTrainingSettings.imageSize,
                defaultHighResVisits: model.settings.training.cropsPerHighResImage,
                visitsPerResolution: $model.settings.training.visitsPerResolution,
                identifierPrefix: "training"
            )
            Toggle("Randomize image order each epoch", isOn: $model.settings.training.shuffleEachEpoch)
                .help("Off keeps the image order the same for every epoch.")
                .accessibilityIdentifier("training.shuffle")
            HStack(spacing: 24) {
                Toggle("Randomly flip crops", isOn: $model.settings.training.flipCrops)
                    .accessibilityIdentifier("training.flip")
            }
            if model.settings.training.flipCrops {
                Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 11) {
                    row("New flips", detail: refreshDescription(model.settings.training.augmentationRefresh, transform: true)) {
                        refreshPicker("New flips", selection: $model.settings.training.augmentationRefresh)
                            .accessibilityIdentifier("training.augmentationRefresh")
                    }
                }
                Text("Random flips choose horizontal and vertical directions; normal-map vectors follow the same transforms.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            if model.selectedMap == .depth {
                Toggle("Exaggerate features", isOn: exaggerationBinding)
                    .help("Apply nonlinear contrast to depth values during training. Original images are unchanged.")
                    .accessibilityIdentifier("training.exaggerateFeatures")
                if model.effectiveTrainingSettings.exaggerateFeatures {
                    Text("Changes depth targets with nonlinear contrast. Turning this on or off during continuation starts a fresh optimizer and schedule from the selected weights.")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
        }.toggleStyle(.checkbox)
    }

    private var validationSettings: some View {
        VStack(alignment: .leading, spacing: 12) {
            Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 11) {
                row("Validation holdout", detail: "Percent of material folders reserved for validation. 0 uses all pairs for training.") {
                    HStack(spacing: 4) {
                        TextField("Validation holdout percent", value: validationPercentBinding, format: .number)
                            .textFieldStyle(.roundedBorder).accessibilityIdentifier("training.validationFraction")
                        Text("%").foregroundStyle(.secondary)
                    }
                }
                if model.settings.training.validationFraction > 0 {
                    numberRow("Validation seed", value: $model.settings.training.validationSeed, detail: "Keeps the same material folders in the holdout.", identifier: "training.validationSeed")
                    numberRow("Validation crops", value: $model.settings.training.validationCropsPerImage, detail: "1 uses center crop; > 1 evaluates deterministic spread crops on larger validation images.", identifier: "training.validationCropsPerImage")
                }
                if model.settings.training.validationFraction > 0 || model.settings.training.earlyStoppingPatience > 0 {
                    numberRow("Early stopping", value: $model.settings.training.earlyStoppingPatience,
                              detail: model.settings.training.validationFraction > 0
                                ? "Stop after N epochs without validation improvement. 0 keeps all epochs."
                                : "Set to 0 to train without validation, or enable a validation holdout.",
                              identifier: "training.earlyStopping")
                }
                numberRow("Checkpoint every", value: $model.settings.training.checkpointEveryEpochs, detail: "Save weights every N epochs, and at the end.", identifier: "training.checkpointEveryEpochs")
            }
            if model.settings.training.validationFraction > 0 {
                Toggle("Export weights with the lowest validation loss", isOn: $model.settings.training.exportBestWeights)
                    .toggleStyle(.checkbox).accessibilityIdentifier("training.exportBest")
                    .help("Off exports the final training weights. Lowest loss does not always produce the best-looking material.")
            }
            if model.trainingPlan?.validationPairCount == 0 {
                Text("Without held-out validation, export uses the final weights. You can test and select a saved checkpoint if an earlier result looks better.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("training.finalWeightsWithoutValidation")
            }
        }
    }

    private var runSummary: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Next training run").font(.subheadline.weight(.semibold))
            Text("\(model.settings.training.optimizer.displayName) · \(effectiveBatchDescription)")
                .font(.callout).monospacedDigit()
            if let plan = model.trainingPlan {
                Text("\(countLabel(plan.trainingPairCount, singular: "training pair", plural: "training pairs")) in \(countLabel(plan.trainingMaterialCount, singular: "material", plural: "materials")) · \(countLabel(plan.validationPairCount, singular: "validation pair", plural: "validation pairs")) in \(countLabel(plan.validationMaterialCount, singular: "material", plural: "materials"))")
                    .font(.caption).foregroundStyle(.secondary).monospacedDigit()
                Text("Per epoch: \(countLabel(plan.batchesPerEpoch, singular: "batch", plural: "batches")) · \(countLabel(plan.optimizerStepsPerEpoch, singular: "optimizer update", plural: "optimizer updates"))")
                    .font(.caption).foregroundStyle(.secondary).monospacedDigit()
                Text("Planned across \(model.effectiveTrainingSettings.epochs.formatted()) epochs: \(plan.trainingSampleVisits.formatted()) training pair uses · \(plan.validationSampleVisits.formatted()) validation pair uses · \(plan.totalBatches.formatted()) batches · \(plan.totalOptimizerUpdates.formatted()) optimizer updates")
                    .font(.caption).foregroundStyle(.secondary).monospacedDigit()
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("training.plannedWork")
                Text("Resolution exposures set how many crops each pair supplies per epoch. Early stopping or Stop can shorten the run.")
                    .font(.caption).foregroundStyle(.secondary)
                if model.settings.training.validationFraction > 0 && plan.validationPairCount == 0 {
                    Text("This dataset needs at least two source materials for a validation holdout. All available pairs will train.")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            Text("Crop positions: new each epoch · Image order: \(model.settings.training.shuffleEachEpoch ? "reshuffled each epoch" : "same each epoch")")
                .font(.caption).foregroundStyle(.secondary)
            if model.settings.training.flipCrops {
                Text("Flips: \(model.settings.training.augmentationRefresh.displayName.lowercased())")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Text("Validation reserves whole material folders so their maps stay together.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }.padding(12).frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.primary.opacity(0.035), in: RoundedRectangle(cornerRadius: 9))
            .accessibilityIdentifier("training.summary")
    }

    @ViewBuilder private var trainedModels: some View {
        if !model.selectedModelVersions.isEmpty {
            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    Text("Saved checkpoints and models").font(.subheadline.weight(.semibold))
                    Spacer()
                    Button("Compare Two Runs…", systemImage: "rectangle.split.2x1") {
                        model.prepareModelComparison()
                        comparingModels = true
                    }
                        .disabled(model.testControlsLocked || model.exportedModelVersions.count < 2).accessibilityIdentifier("training.compare")
                }
                Text("Select a saved run to rename, add notes, test, or load its checkpoint and settings.")
                    .font(.caption).foregroundStyle(.secondary)
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 3) {
                        ForEach(model.selectedModelVersions) { version in
                            Button {
                                managedVersionID = version.id
                            } label: {
                                HStack {
                                    Image(systemName: version.checkpoint == nil ? "cube" : "square.stack.3d.up")
                                    Text(ModelVersionPresentation.title(version)).lineLimit(1)
                                    Spacer()
                                    Text(version.status.capitalized).font(.caption).foregroundStyle(.secondary)
                                    if managedVersion?.id == version.id { Image(systemName: "checkmark") }
                                }.padding(7).frame(maxWidth: .infinity, alignment: .leading)
                                    .background(managedVersion?.id == version.id ? FactoryStyle.accent.opacity(0.12) : Color.clear,
                                        in: RoundedRectangle(cornerRadius: 6))
                            }.buttonStyle(.plain)
                                .accessibilityIdentifier("training.checkpoint.select.\(version.id)")
                        }
                    }
                }.frame(height: min(140, CGFloat(model.selectedModelVersions.count) * 34))
                if let version = managedVersion {
                    ModelVersionRow(model: model, version: version).id(version.id)
                }
            }.padding(.vertical, 8)
            Divider()
        }
    }

    private var managedVersion: ModelVersion? {
        model.selectedModelVersions.first { $0.id == managedVersionID }
            ?? model.selectedModelVersions.first { $0.id == model.selectedTrainingVersion?.id }
            ?? model.selectedModelVersions.first
    }

    private var startButtonTitle: String {
        if continuing { return "Continue \(model.selectedMap.displayName) Training" }
        return model.selectedModelVersions.isEmpty ? "Train \(model.selectedMap.displayName) Model" : "Train Replacement \(model.selectedMap.displayName) Model"
    }

    private var effectiveBatchDescription: String {
        let batch = model.settings.training.batchSize
        let accumulation = model.settings.training.gradientAccumulationSteps
        let (total, overflow) = batch.multipliedReportingOverflow(by: accumulation)
        guard batch > 0, accumulation > 0, !overflow else { return "Check batch and accumulation settings" }
        return "batch \(batch) × \(accumulation) accumulation = up to \(countLabel(total, singular: "image", plural: "images")) per update"
    }

    private func countLabel(_ count: Int, singular: String, plural: String) -> String {
        "\(count.formatted()) \(count == 1 ? singular : plural)"
    }

    private var continuing: Bool { model.continuingTraining }

    private var imageSizeBinding: Binding<Int> {
        Binding(get: { model.effectiveTrainingSettings.imageSize }, set: { model.settings.training.imageSize = $0 })
    }

    private var exaggerationBinding: Binding<Bool> {
        Binding(get: { model.effectiveTrainingSettings.exaggerateFeatures }, set: { model.settings.training.exaggerateFeatures = $0 })
    }

    private var selectedNetwork: TrainingNetwork {
        TrainingNetwork(rawValue: model.effectiveTrainingSettings.modelArchitecture) ?? .residual
    }

    private var networkBinding: Binding<TrainingNetwork> {
        Binding(get: { selectedNetwork }, set: { network in
            guard network != selectedNetwork else { return }
            let currentPreset = TrainingModelPreset.allCases.first {
                $0.width(network: selectedNetwork) == model.settings.training.modelWidth && model.settings.training.modelBlocks == selectedNetwork.blocks
            }
            model.settings.training.modelArchitecture = network.rawValue
            model.settings.training.modelBlocks = network.blocks
            if network.isCompact {
                model.settings.training.scalarLoss = network.defaultObjective(for: model.selectedMap)
                model.settings.training.learningRate = 0.0001
                model.settings.training.weightDecay = 0
                model.settings.training.gradientClipPolicy = .off
            } else if model.settings.training.scalarLoss.isCompactObjective {
                model.settings.training.scalarLoss = network.defaultObjective(for: model.selectedMap)
            }
            model.trainingScalarLossOverride = nil
            if let width = currentPreset?.width(network: network) {
                model.settings.training.modelWidth = width
            } else {
                // Custom widths remain directly editable; changing networks
                // selects a practical size before the user adjusts them.
                let preferred: TrainingModelPreset = network.isCompactV2 ? .extraLarge : .large
                model.settings.training.modelWidth = preferred.width(network: network)!
            }
        })
    }

    private var presetBinding: Binding<TrainingModelPreset> {
        Binding(get: {
            customArchitecture ? .custom : (TrainingModelPreset.allCases.first { $0.width(network: selectedNetwork) == model.effectiveTrainingSettings.modelWidth && model.effectiveTrainingSettings.modelBlocks == selectedNetwork.blocks } ?? .custom)
        }, set: { preset in
            guard let width = preset.width(network: selectedNetwork) else { customArchitecture = true; return }
            customArchitecture = false
            model.settings.training.modelWidth = width
            model.settings.training.modelBlocks = selectedNetwork.blocks
        })
    }

    private var architectureWidthBinding: Binding<Int> {
        Binding(get: { model.effectiveTrainingSettings.modelWidth }, set: { model.settings.training.modelWidth = $0 })
    }

    private var architectureBlocksBinding: Binding<Int> {
        Binding(get: { model.effectiveTrainingSettings.modelBlocks }, set: { model.settings.training.modelBlocks = $0 })
    }

    private var validationPercentBinding: Binding<Double> {
        Binding(get: { model.settings.training.validationFraction * 100 }, set: { model.settings.training.validationFraction = $0 / 100 })
    }

    private func objectiveOptionLabel(_ loss: NativeScalarLoss, defaultObjective: NativeScalarLoss) -> String {
        loss == defaultObjective ? "\(loss.displayName) (Default)" : loss.displayName
    }

    private func compactObjectiveDescription(_ loss: NativeScalarLoss) -> String {
        switch loss {
        case .sharpDetailV2:
            return "L1 error + 6-scale axis & 3-scale diagonal differences (with normal-vector alignment)."
        case .squaredStructureV1:
            return "Experimental squared error across native offsets 1, 4, 16 and 64."
        default:
            return "L1 error + signed pixel differences at offsets 1, 2, 4 and 8."
        }
    }

    private func scalarObjectiveDescription(_ loss: NativeScalarLoss) -> String {
        switch loss {
        case .nativeDetailV3:
            return "Original-scale pixel values + signed differences at offsets 1, 2 and 4."
        case .absoluteV1:
            return "Direct L1 pixel error without logit scaling."
        default:
            return "Logit-space pixel loss to prevent 0/1 saturation."
        }
    }

    private func scheduleDescription(_ schedule: TrainingLearningRateSchedule) -> String {
        switch schedule {
        case .constant: "Keeps the rate steady after warmup."
        case .cosine: "Gradually lowers the rate after warmup."
        case .wsd: "Holds peak learning rate for 75% of post-warmup training, then cools down via cosine."
        case .cosineRestarts: "Two cosine decay cycles (1/3 + 2/3) with a warm restart."
        }
    }

    private var optimizerDescription: String {
        switch model.settings.training.optimizer {
        case .adamW: "Adaptive updates with decoupled weight decay."
        case .adam: "Adaptive updates with L2 regularization."
        case .sgd: "Momentum-based gradient descent."
        case .lion: "Sign-based updates with a smaller optimizer state."
        }
    }

    private func refreshPicker(_ title: String, selection: Binding<TrainingRefresh>) -> some View {
        Picker(title, selection: selection) {
            ForEach(TrainingRefresh.allCases) { Text($0.displayName).tag($0) }
        }.labelsHidden()
    }

    private func refreshDescription(_ refresh: TrainingRefresh, transform: Bool) -> String {
        let choices = transform ? "transforms" : "positions"
        let cadence = switch refresh {
        case .perSample: "Choose fresh \(choices) every time an image is used."
        case .perEpoch: "Choose \(choices) once per image each epoch."
        case .perRun: "Choose \(choices) once per image for this run."
        }
        return transform ? cadence : cadence + " All valid native pixel origins are eligible, including the image edges."
    }

    @ViewBuilder private func trainingSection<Content: View>(_ title: String, symbol: String, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            Label(title, systemImage: symbol).font(.subheadline.weight(.semibold))
            content().disabled(model.busy)
        }.padding(.top, 5)
        Divider()
    }

    private func row<Control: View>(_ title: String, detail: String, @ViewBuilder control: () -> Control) -> some View {
        GridRow(alignment: .top) {
            Text(title).font(.callout).frame(width: 150, alignment: .leading).padding(.top, 4)
            control().frame(width: 165, alignment: .leading).font(.callout)
            Text(detail).font(.caption).foregroundStyle(.secondary)
                .frame(minWidth: 130, maxWidth: .infinity, alignment: .leading)
                .fixedSize(horizontal: false, vertical: true).padding(.top, 4)
        }
    }

    private func numberRow(_ title: String, value: Binding<Int>, detail: String, identifier: String) -> some View {
        row(title, detail: detail) {
            TextField(title, value: value, format: .number).textFieldStyle(.roundedBorder)
                .accessibilityIdentifier(identifier)
        }
    }

    private func numberRow(_ title: String, value: Binding<Double>, detail: String, identifier: String) -> some View {
        row(title, detail: detail) {
            TextField(title, value: value, format: .number).textFieldStyle(.roundedBorder)
                .accessibilityIdentifier(identifier)
        }
    }
}

struct TrainingSourceSummary: View {
    let plan: TrainingDataPlan

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("\(countLabel(plan.sourceMaterialCount, singular: "source material folder", plural: "source material folders")) · \(countLabel(plan.sourceImageCount, singular: "image file", plural: "image files"))")
                .font(.callout.weight(.medium)).monospacedDigit()
                .accessibilityIdentifier("training.sourceCounts")
            Text("Will train \(countLabel(plan.trainingPairCount, singular: "pair", plural: "pairs")) from \(countLabel(plan.trainingMaterialCount, singular: "folder", plural: "folders")); validate \(countLabel(plan.validationPairCount, singular: "pair", plural: "pairs")) from \(countLabel(plan.validationMaterialCount, singular: "folder", plural: "folders")).")
                .font(.caption).monospacedDigit().fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("training.selectedCounts")
            Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 5) {
                GridRow {
                    Text("Original resolution")
                    Text("Usable pairs")
                    Text("Train")
                    Text("Validate")
                    Text("Visits / epoch")
                }.font(.caption.weight(.medium)).foregroundStyle(.secondary)
                ForEach(plan.resolutions) { resolution in
                    GridRow {
                        Text(resolution.displayName)
                        Text(resolution.eligiblePairCount.formatted())
                        Text(resolution.trainingPairCount.formatted())
                        Text(resolution.validationPairCount.formatted())
                        Text(resolution.visitsPerEpoch.formatted())
                    }.font(.caption).monospacedDigit()
                        .foregroundStyle(resolution.totalPairCount > 0 ? .primary : .secondary)
                        .accessibilityElement(children: .combine)
                        .accessibilityIdentifier("training.resolution.\(resolution.id)")
                }
            }
            if plan.excludedPairCount > 0 {
                Text("Resolution and exposure settings exclude \(plan.excludedPairCount.formatted()) usable pairs.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if plan.unavailableMaterialCount > 0 {
                Text("\(plan.unavailableMaterialCount.formatted()) folders have no selected pair for this map and crop size.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Text("Image files include diffuse inputs and maps. A usable pair needs both maps at matching dimensions, large enough for the training crop.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
    }

    private func countLabel(_ count: Int, singular: String, plural: String) -> String {
        "\(count.formatted()) \(count == 1 ? singular : plural)"
    }
}

enum TrainingModelPreset: String, CaseIterable, Identifiable {
    case compact, small, medium, large, extraLarge, huge, custom
    var id: String { rawValue }
    func width(network: TrainingNetwork) -> Int? {
        switch (network, self) {
        case (_, .custom): nil
        case (.pyramid, .compact), (.pyramidV2, .compact): 8
        case (.pyramid, .small), (.pyramidV2, .small): 19
        case (.pyramid, .medium), (.pyramidV2, .medium): 27
        case (.pyramid, .large), (.pyramidV2, .large): 38
        case (.pyramid, .extraLarge), (.pyramidV2, .extraLarge): 47
        case (.pyramid, .huge), (.pyramidV2, .huge): 55
        case (.residual, .compact), (.residualV2, .compact): 24
        case (.residual, .small), (.residualV2, .small): 84
        case (.residual, .medium), (.residualV2, .medium): 116
        case (.residual, .large), (.residualV2, .large): 164
        case (.residual, .extraLarge), (.residualV2, .extraLarge): 204
        case (.residual, .huge), (.residualV2, .huge): 236
        case (.compactNAF, .compact), (.compactNAFV2, .compact), (.compactNAFV2Shared, .compact): 8
        case (.compactNAF, .small), (.compactNAFV2, .small), (.compactNAFV2Shared, .small): 16
        case (.compactNAF, .medium): 22
        case (.compactNAFV2, .medium), (.compactNAFV2Shared, .medium): 24
        case (.compactNAF, .large), (.compactNAFV2, .large), (.compactNAFV2Shared, .large): 32
        case (.compactNAF, .extraLarge): 46
        case (.compactNAFV2, .extraLarge), (.compactNAFV2Shared, .extraLarge): 40
        case (.compactNAF, .huge): 64
        case (.compactNAFV2, .huge), (.compactNAFV2Shared, .huge): 48
        }
    }
    func label(map: MapRole, network: TrainingNetwork) -> String {
        guard let width = width(network: network) else { return "Custom" }
        let count = TrainingSettings(modelWidth: width, modelBlocks: network.blocks, modelArchitecture: network.rawValue).parameterCount(map: map)
        return count.formatted(.number.notation(.compactName)) + " parameters"
    }
}

struct TrainingOverviewPanel: View {
    @Bindable var model: FactoryModel

    var body: some View {
        FactoryPanel(model.isTraining ? "Running training settings" : "Next training run",
            subtitle: model.isTraining ? "Settings for the running training operation." :
                "Editable settings for your next start. Saved-run measurements are shown in the selected run's card.") {
            VStack(alignment: .leading, spacing: 6) {
                Text(model.selectedDataset?.name ?? "Choose a dataset").font(.headline)
                Text("\(model.selectedMap.displayName) model").font(.callout).foregroundStyle(.secondary)
            }
            Divider()
            if model.selectedDataset != nil {
                summary("Source folders", model.selectedDatasetSourceCounts.folders.formatted())
                summary("Image files", model.selectedDatasetSourceCounts.images.formatted())
            }
            summary("Parameters", model.effectiveTrainingSettings.parameterCount(map: model.selectedMap).formatted())
            summary("Optimizer", model.settings.training.optimizer.displayName)
            summary("Learning rate", model.settings.training.learningRate.formatted(.number.precision(.significantDigits(1...4))))
            summary("Effective batch", "Up to \(model.settings.training.effectiveBatchSize.formatted()) images")
            summary("Effective clipping", ModelVersionPresentation.clipping(model.effectiveTrainingSettings))
            if model.continuingTraining, let version = model.selectedTrainingVersion {
                Text("Continuing \(model.effectiveStartMode == .exportedModel ? "exported model" : "saved checkpoint") · \(ModelVersionPresentation.title(version))")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            if let plan = model.trainingPlan {
                Divider()
                summary("Resolution levels", model.effectiveTrainingSettings.sourceResolutionLevels == 0 ? "Match category (up to 8K)" : model.effectiveTrainingSettings.sourceResolutionLevels.formatted())
                summary("Training pairs", plan.trainingPairCount.formatted())
                summary("Validation pairs", plan.validationPairCount.formatted())
                summary("Training pair uses", plan.trainingSampleVisits.formatted())
                summary("Planned updates", plan.totalOptimizerUpdates.formatted())
                if model.settings.training.validationFraction > 0 && plan.validationPairCount == 0 {
                    Text("Validation needs at least two source materials.").font(.caption).foregroundStyle(.secondary)
                }
            }
            Text("Crop positions: new each epoch")
                .font(.caption).foregroundStyle(.secondary)
            if model.settings.training.flipCrops {
                Text("Flips: \(model.settings.training.augmentationRefresh.displayName.lowercased())")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if let issue = model.trainingOptionsIssue {
                Label(issue, systemImage: "exclamationmark.triangle").font(.caption).foregroundStyle(.orange)
                    .fixedSize(horizontal: false, vertical: true)
            }
            FactoryActionButton(title: "Train \(model.selectedMap.displayName) Model", symbol: "play.fill", prominent: true) { model.trainMap() }
                .disabled(!model.canTrain).accessibilityIdentifier("training.overviewStart")
        }
    }

    private func summary(_ title: String, _ value: String) -> some View {
        HStack(alignment: .firstTextBaseline) {
            Text(title).foregroundStyle(.secondary)
            Spacer()
            Text(value).monospacedDigit().multilineTextAlignment(.trailing)
        }.font(.callout)
    }
}

struct PackagePanel: View {
    @State private var pendingCleanup: PublishedCheckpointReview?
    @Bindable var model: FactoryModel

    var body: some View {
        FactoryPanel("Texture Loom package", subtitle: "One package for a custom Texture Studio build.") {
            VStack(alignment: .leading, spacing: 12) {
                labeledField("Model name", text: $model.settings.modelName, prompt: "Texture Loom")
                labeledField("Version", text: $model.settings.modelVersion, prompt: "1.0.0")
            }
            if !model.modelCoverage.isEmpty {
                Text("\(model.availableRequiredModelCount) of \(model.requiredModelCount) required models available · \(model.approvedAssignmentCount) chosen and approved")
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                if model.hasIncompleteCoverage {
                    Text("This export has partial coverage. Review missing products in Models or mark intentionally omitted products optional.")
                        .font(.caption).foregroundStyle(.orange).fixedSize(horizontal: false, vertical: true)
                }
                Button("Manage Models", systemImage: "checklist") { model.workspaceSection = .models }
                    .accessibilityIdentifier("package.manageModels")
            }
            HStack {
                Text("Included models").foregroundStyle(.secondary)
                Spacer()
                Text(model.activeMapVersions.count.formatted()).fontWeight(.semibold)
            }.font(.callout)
            ForEach(model.activeMapVersions) { version in
                Text("\(version.datasetName) · \(version.map.displayName) · \(ModelVersionPresentation.title(version))")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            diffuseModelsSummary
            FactoryActionButton(title: model.hasIncompleteCoverage ? "Export Partial Texture Loom" : "Export Texture Loom", symbol: "shippingbox", prominent: true) { model.exportPackage() }
                .disabled(model.busy || model.classifier == nil || (model.snapshot?.artifacts.filter { $0.kind == "map" }.isEmpty ?? true) ||
                          model.settings.modelName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || model.settings.modelVersion.isEmpty)
            if let package = model.exportedPackage {
                Button { model.reveal(package) } label: {
                    Label(package.lastPathComponent, systemImage: "checkmark.circle").font(.caption).lineLimit(2)
                }.buttonStyle(.plain).foregroundStyle(.green)
            }
            Divider()
            labeledField("Hugging Face repository", text: $model.settings.huggingFaceRepository, prompt: NativeHubPublisher.officialRepository)
            if !model.diffusePackageSelections.isEmpty {
                Toggle("Remove older diffuse checkpoints after a verified push",
                       isOn: $model.settings.automaticallyCleanPublishedCheckpoints)
                    .disabled(model.busy)
                Text(model.settings.automaticallyCleanPublishedCheckpoints
                     ? "Permanently removes older training states for each verified diffuse model in this push. Keeps the latest resumable checkpoint, exports, history, samples and sources. Hugging Face cannot restore older training states."
                     : "Keeps all training checkpoints. You can review them individually after the push.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            Button("Push Approved Models to HF", systemImage: "icloud.and.arrow.up") { model.publishApprovedModels() }
                .frame(maxWidth: .infinity).buttonStyle(.borderedProminent).controlSize(.large)
                .disabled(model.busy || (model.activeMapVersions.isEmpty && model.diffusePackageSelections.isEmpty && model.classifier == nil))
            publishedCleanup
            Button("Publish Exported Package", systemImage: "arrow.up.circle") { model.publishPackage() }
                .frame(maxWidth: .infinity).buttonStyle(.bordered).controlSize(.large)
                .disabled(model.busy || model.exportedPackage == nil || model.settings.huggingFaceRepository.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            if let url = model.publishedURL { Link("Open on Hugging Face", destination: url).font(.caption) }
        }
    }

    private var publishedCleanup: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Push includes \(model.activeMapVersions.filter(\.isApproved).count) of \(model.activeMapVersions.count) active maps with approval, the selected or approved classifier and selected diffuse exports.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            Button("Review Published Checkpoints", systemImage: "internaldrive") { model.reviewPublishedCheckpoints() }
                .disabled(model.busy || model.diffusePackageSelections.isEmpty)
            ForEach(model.publishedReviews.filter { $0.repository == model.hubRepository }) { review in
                Button("Free \(review.summary.formattedSize) · \(review.name) · \(review.id.prefix(8))…") {
                    pendingCleanup = review
                }.disabled(model.busy)
            }
            if let status = model.publishedReviewStatus {
                Text(status).font(.caption).fixedSize(horizontal: false, vertical: true)
            }
        }
        .alert("Remove older training checkpoints?", isPresented: Binding(
            get: { pendingCleanup != nil }, set: { if !$0 { pendingCleanup = nil } }
        ), presenting: pendingCleanup) { review in
            Button("Remove \(review.summary.checkpointCount) permanently", role: .destructive) {
                model.cleanupPublishedCheckpoints(review)
            }
            Button("Cancel", role: .cancel) {}
        } message: { review in
            Text("\(review.name) · \(review.id.prefix(8)) · \(review.summary.formattedSize)\n\nKeep the latest resumable checkpoint, exported model, history, samples and sources. Older training states cannot be recovered from Hugging Face. The export will be verified again against \(review.repository) at \(review.revision.prefix(8)).")
        }
    }

    @ViewBuilder private var diffuseModelsSummary: some View {
        if !model.diffusePackageSelections.isEmpty {
            Divider()
            HStack {
                Text("Included diffuse models").foregroundStyle(.secondary)
                Spacer()
                Text(model.diffusePackageSelections.count.formatted()).fontWeight(.semibold)
            }.font(.callout)
            ForEach(model.selectedDiffuseDatasetGroups) { group in
                diffuseGroupRow(group)
            }
        }
    }

    private func diffuseGroupRow(_ group: FactoryModel.SelectedDiffuseGroup) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(group.name).font(.caption.weight(.semibold))
            ForEach(group.selections) { choice in
                diffuseChoiceRow(choice)
            }
        }
        .padding(.vertical, 2)
    }

    private func diffuseChoiceRow(_ choice: DiffusePackageSelection) -> some View {
        let isAvailable = model.completedDiffuseVersions(datasetID: choice.datasetID).contains { $0.id == choice.runID }
        return VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 6) {
                Text(choice.name.isEmpty ? "Unnamed model" : choice.name)
                    .font(.caption.weight(.medium))
                    .foregroundStyle(isAvailable && !choice.name.isEmpty ? Color.primary : Color.orange)
                if !isAvailable {
                    Text("(missing)").font(.caption2).foregroundStyle(.red)
                }
            }
            if !choice.description.isEmpty {
                Text(choice.description)
                    .font(.caption2).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(.leading, 8)
    }

    private func labeledField(_ title: String, text: Binding<String>, prompt: String) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(title).font(.caption.weight(.medium)).foregroundStyle(.secondary)
            TextField(prompt, text: text).textFieldStyle(.roundedBorder).disabled(model.busy)
        }
    }
}

struct RunPanel: View {
    @Bindable var model: FactoryModel
    var classifier = false
    @State private var showLog = false
    @State private var showStaticDetails = false

    private var auditButtonTitle: String {
        if model.primaryBusy && model.canAuditActiveRun {
            return model.datasetAuditActive ? "Stop Dataset Audit" : "Record Dataset Audit"
        }
        return model.datasetAuditArmedForNextRun ? "Cancel Dataset Audit" : "Record Dataset Audit"
    }

    private var auditButtonSymbol: String {
        (model.datasetAuditActive || model.datasetAuditArmedForNextRun) ? "record.circle.fill" : "record.circle"
    }

    var body: some View {
        FactoryPanel("Run progress") {
            HStack(spacing: 14) {
                if model.primaryBusy { ProgressView().controlSize(.small) }
                Text(model.trainingProgress == nil || !model.isTraining ? model.activityTitle : "Training run")
                    .font(.callout).textSelection(.enabled)
                Spacer()
                if model.primaryBusy && !model.hasSaveableTrainingCheckpoint { Button("Stop") { model.cancel() }.accessibilityIdentifier("training.stop") }
            }
            if model.isTraining && model.trainingProgress != nil {
                HStack(spacing: 10) {
                    Button("Save Checkpoint", systemImage: "square.and.arrow.down") { model.saveCheckpoint() }
                        .accessibilityIdentifier("training.saveCheckpoint")
                        .disabled(model.checkpointRequestPending)
                    Button("Save & Stop", systemImage: "stop.fill") { model.saveAndStopTraining() }
                        .accessibilityIdentifier("training.saveAndStop")
                        .disabled(model.checkpointRequestPending || !model.hasSaveableTrainingCheckpoint)
                }
                Text("Saves the latest completed optimizer update, including optimizer state and epoch position.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            HStack(spacing: 10) {
                Button(auditButtonTitle, systemImage: auditButtonSymbol) { model.toggleDatasetAudit() }
                    .accessibilityIdentifier("training.datasetAudit")
                    .disabled(model.busy && !(model.primaryBusy && model.canAuditActiveRun))
                    .help("Save exact Float32 EXR training inputs/targets once per epoch in presentation order.")
                if let auditDir = model.lastDatasetAuditDirectory {
                    Button("Show Audit Folder", systemImage: "folder") { model.reveal(auditDir) }
                        .font(.caption)
                        .accessibilityIdentifier("training.revealDatasetAudit")
                }
            }
            if let auditStatus = model.datasetAuditStatus {
                Text(auditStatus)
                    .font(.caption)
                    .foregroundStyle(model.datasetAuditActive ? .green : .secondary)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("training.datasetAuditStatus")
            }
            if let status = model.checkpointStatus {
                Text(status).font(.caption).foregroundStyle(.secondary).textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("training.checkpointStatus")
            }
            if let directory = model.lastCheckpointDirectory {
                Button("Show Checkpoint in Finder", systemImage: "folder") { model.reveal(directory.appendingPathComponent("checkpoint.json")) }
                    .font(.caption).accessibilityIdentifier("training.revealCheckpoint")
            }
            if let progress = model.progress, model.trainingProgress == nil {
                ProgressView(value: progress).progressViewStyle(.linear)
            }
            let metrics = TrainingRunMetrics(events: model.measurementEvents + model.events)
            if let progress = model.trainingProgress {
                TrainingProgressView(progress: progress, isRunning: model.primaryBusy, metrics: metrics, showStaticSections: false)
            } else if metrics.hasLiveMetrics {
                VStack(alignment: .leading, spacing: 5) {
                    if let epoch = metrics.epoch {
                        metric("Epoch", epoch.formatted(), identifier: "epoch")
                    }
                    if let loss = metrics.trainingLoss {
                        metric("Training loss", loss.formatted(.number.precision(.significantDigits(5))), identifier: "trainingLoss")
                    }
                    if let stepLoss = metrics.stepLoss {
                        metric("Step loss", stepLoss.formatted(.number.precision(.significantDigits(5))), identifier: "stepLoss")
                    }
                    if let rolling = metrics.rollingLoss {
                        metric("Rolling loss", rolling.formatted(.number.precision(.significantDigits(5))), identifier: "rollingLoss")
                    }
                    if let valLoss = metrics.validationLoss {
                        metric("Validation loss", valLoss.formatted(.number.precision(.significantDigits(5))), identifier: "validationLoss")
                    }
                    if let rate = metrics.learningRate {
                        metric("Learning rate", rate.formatted(.number.precision(.significantDigits(1...4))), identifier: "learningRate")
                    }
                    if let update = metrics.update {
                        metric("Cycle count", "\(update.formatted())\(metrics.totalUpdates.map { " / " + $0.formatted() } ?? "")", identifier: "cycleCount")
                    }
                    if let norm = metrics.gradientNorm {
                        metric("Global gradient norm", ModelVersionPresentation.number(norm), identifier: "gradientNorm")
                    }
                    if let threshold = metrics.gradientClipThreshold {
                        metric("Current clipping cap", ModelVersionPresentation.number(threshold), identifier: "gradientClipThreshold")
                    }
                }
                .accessibilityElement(children: .contain)
                .accessibilityIdentifier("training.progress.liveMetrics")
            }
            if classifier, let epoch = model.events.last(where: { $0.type == "classifier_epoch" }) {
                Text(epoch.message).font(.callout.weight(.medium)).monospacedDigit()
            }
            if hasStaticDetails(metrics: metrics) {
                DisclosureGroup("Run info & static details", isExpanded: $showStaticDetails) {
                    VStack(alignment: .leading, spacing: 7) {
                        if let batch = metrics.effectiveBatchSize {
                            metric("Images per update", "Up to \(batch.formatted())", identifier: "effectiveBatchSize")
                        }
                        if let count = metrics.parameterCount {
                            metric("Parameters", count.formatted(), identifier: "parameterCount")
                        }
                        if let progress = model.trainingProgress, let priorSteps = progress.priorSteps, priorSteps > 0 {
                            Divider()
                            Text("Previous training included").font(.caption.weight(.semibold))
                            metric("Completed epochs", (progress.priorEpochs ?? 0).formatted(), identifier: "priorEpochs")
                            metric("Optimizer updates", priorSteps.formatted(), identifier: "priorSteps")
                            if let duration = progress.priorElapsedSeconds {
                                metric("Training elapsed", TrainingProgressPresentation.duration(duration), identifier: "priorElapsed")
                            }
                        }
                        if let timing = model.latestTrainingMeasurements?.cycleTiming ?? model.events.last(where: { $0.cycleTiming != nil })?.cycleTiming {
                            Divider()
                            metric("Image preparation", timing.preparationSeconds.formatted(.number.precision(.fractionLength(2))) + " s", identifier: "prepTime")
                            metric("Wait for images", timing.preparationWaitSeconds.formatted(.number.precision(.fractionLength(2))) + " s", identifier: "prepWaitTime")
                            metric("Training", timing.trainingSeconds.formatted(.number.precision(.fractionLength(2))) + " s", identifier: "trainTime")
                            metric("Model update", timing.optimizerSeconds.formatted(.number.precision(.fractionLength(2))) + " s", identifier: "optTime")
                        }
                        if !classifier, model.workspaceSection != .diffuseGenerator, model.workspaceSection != .missingMaps,
                           model.workspaceSection != .photoTraining,
                           model.effectiveTrainingSettings.scalarLoss == .logitCrossEntropyV2 && model.selectedMap != .normal {
                            Text("This cross-entropy objective includes target entropy: its minimum is usually above zero for grayscale maps. Compare checkpoints on the same image to judge detail.")
                                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                        }
                        if let progress = model.trainingProgress {
                            let presentation = TrainingProgressPresentation(progress: progress, isRunning: model.primaryBusy, now: progress.recordedAt)
                            if let note = presentation.estimateScopeNote, model.primaryBusy {
                                Text(note)
                                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                            }
                            if model.primaryBusy, progress.totalRemainingSeconds != nil {
                                Text("Time left is estimated; final export is measured separately.")
                                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                            }
                        }
                    }
                    .padding(.top, 6)
                }
                .accessibilityIdentifier("training.staticDetails")
            }
            if !model.events.isEmpty {
                DisclosureGroup("Run details", isExpanded: $showLog) {
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 7) {
                            ForEach(Array(model.events.enumerated()), id: \.offset) { _, event in
                                Text(event.message).font(.system(.caption, design: .monospaced)).textSelection(.enabled)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                            }
                        }.padding(.vertical, 8)
                    }.frame(height: 180)
                }
            }
        }
    }

    private func hasStaticDetails(metrics: TrainingRunMetrics) -> Bool {
        if metrics.effectiveBatchSize != nil || metrics.parameterCount != nil { return true }
        if let progress = model.trainingProgress, let priorSteps = progress.priorSteps, priorSteps > 0 { return true }
        if model.latestTrainingMeasurements?.cycleTiming != nil || model.events.contains(where: { $0.cycleTiming != nil }) { return true }
        if !classifier, model.workspaceSection != .diffuseGenerator, model.workspaceSection != .missingMaps,
           model.workspaceSection != .photoTraining,
           model.effectiveTrainingSettings.scalarLoss == .logitCrossEntropyV2 && model.selectedMap != .normal { return true }
        if let progress = model.trainingProgress, model.primaryBusy {
            let presentation = TrainingProgressPresentation(progress: progress, isRunning: true, now: progress.recordedAt)
            if presentation.estimateScopeNote != nil || progress.totalRemainingSeconds != nil { return true }
        }
        return false
    }

    private func metric(_ title: String, _ value: String, identifier: String? = nil) -> some View {
        let row = HStack {
            Text(title)
            Spacer(minLength: 8)
            Text(value).monospacedDigit()
        }.font(.caption).foregroundStyle(.secondary)
        return Group {
            if let identifier {
                row.accessibilityElement(children: .combine)
                    .accessibilityIdentifier("training.progress.\(identifier)")
            } else {
                row
            }
        }
    }
}

/// Status and checkpoint events keep the last reported measurements visible.
struct TrainingRunMetrics {
    let epoch: Int?
    let trainingLoss: Double?
    let stepLoss: Double?
    let rollingLoss: Double?
    let validationLoss: Double?
    let learningRate: Double?
    let update: Int?
    let totalUpdates: Int?
    let parameterCount: Int?
    let effectiveBatchSize: Int?
    let gradientNorm: Double?
    let gradientClipThreshold: Double?

    var hasLiveMetrics: Bool {
        epoch != nil || trainingLoss != nil || stepLoss != nil || rollingLoss != nil
            || validationLoss != nil || learningRate != nil || update != nil
            || gradientNorm != nil || gradientClipThreshold != nil
    }

    init(events: [TrainingEvent]) {
        epoch = events.last { $0.epoch != nil }?.epoch
        trainingLoss = events.last { $0.loss != nil }?.loss
        stepLoss = events.last { $0.stepLoss != nil }?.stepLoss
        rollingLoss = events.last { $0.rollingLoss != nil }?.rollingLoss
        validationLoss = events.last { $0.validationLoss != nil }?.validationLoss
        learningRate = events.last { $0.learningRate != nil }?.learningRate
        update = events.last { $0.update != nil }?.update
        totalUpdates = events.last { $0.totalUpdates != nil }?.totalUpdates
        parameterCount = events.last { $0.parameterCount != nil }?.parameterCount
        effectiveBatchSize = events.last { $0.effectiveBatchSize != nil }?.effectiveBatchSize
        gradientNorm = events.last { $0.gradientNorm != nil }?.gradientNorm
        gradientClipThreshold = events.last { $0.gradientClipThreshold != nil }?.gradientClipThreshold
    }
}
