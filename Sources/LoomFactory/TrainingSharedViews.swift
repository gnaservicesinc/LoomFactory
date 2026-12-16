import LoomCore
import LoomNative
import SwiftUI

enum CompactModelPreset: String, CaseIterable, Identifiable {
    case compact, small, medium, large, extraLarge, huge, custom
    var id: String { rawValue }

    var width: Int? {
        switch self {
        case .compact: 8
        case .small: 16
        case .medium: 24
        case .large: 32
        case .extraLarge: 40
        case .huge: 48
        case .custom: nil
        }
    }

    func label(parameterCountForWidth: (Int) -> Int) -> String {
        guard let width else { return "Custom" }
        let count = parameterCountForWidth(width)
        return count.formatted(.number.notation(.compactName)) + " parameters"
    }
}

func trainingCountLabel(_ count: Int, singular: String, plural: String) -> String {
    "\(count.formatted()) \(count == 1 ? singular : plural)"
}

struct TrainingFormSection<Content: View>: View {
    let title: String
    let symbol: String
    let disabled: Bool
    @ViewBuilder let content: () -> Content

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Label(title, systemImage: symbol).font(.subheadline.weight(.semibold))
            content().disabled(disabled)
        }.padding(.top, 5)
        Divider()
    }
}

struct TrainingGridRow<Control: View>: View {
    let title: String
    let detail: String
    @ViewBuilder let control: () -> Control

    var body: some View {
        GridRow(alignment: .top) {
            Text(title).font(.callout).frame(width: 150, alignment: .leading).padding(.top, 4)
            control().frame(width: 165, alignment: .leading).font(.callout)
            Text(detail).font(.caption).foregroundStyle(.secondary)
                .frame(minWidth: 130, maxWidth: .infinity, alignment: .leading)
                .fixedSize(horizontal: false, vertical: true).padding(.top, 4)
        }
    }
}

struct TrainingIntRow: View {
    let title: String
    @Binding var value: Int
    let detail: String
    let identifier: String

    var body: some View {
        TrainingGridRow(title: title, detail: detail) {
            TextField(title, value: $value, format: .number).textFieldStyle(.roundedBorder)
                .accessibilityIdentifier(identifier)
        }
    }
}

struct TrainingDoubleRow: View {
    let title: String
    @Binding var value: Double
    let detail: String
    let identifier: String

    var body: some View {
        TrainingGridRow(title: title, detail: detail) {
            TextField(title, value: $value, format: .number).textFieldStyle(.roundedBorder)
                .accessibilityIdentifier(identifier)
        }
    }
}

struct SourceResolutionBreakdownView: View {
    let sourceMaterialCount: Int
    let sourceImageCount: Int
    let trainingCount: Int
    let trainingMaterialCount: Int
    let validationCount: Int
    let validationMaterialCount: Int
    let excludedCount: Int
    let unavailableMaterialCount: Int
    let resolutions: [TrainingResolutionPlan]
    let itemSingular: String
    let itemPlural: String
    let footer: String
    let identifierPrefix: String

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("\(trainingCountLabel(sourceMaterialCount, singular: "source material folder", plural: "source material folders")) · \(trainingCountLabel(sourceImageCount, singular: "image file", plural: "image files"))")
                .font(.callout.weight(.medium)).monospacedDigit()
                .accessibilityIdentifier("\(identifierPrefix).sourceCounts")
            Text("Will train \(trainingCountLabel(trainingCount, singular: itemSingular, plural: itemPlural)) from \(trainingCountLabel(trainingMaterialCount, singular: "folder", plural: "folders")); validate \(trainingCountLabel(validationCount, singular: itemSingular, plural: itemPlural)) from \(trainingCountLabel(validationMaterialCount, singular: "folder", plural: "folders")).")
                .font(.caption).monospacedDigit().fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("\(identifierPrefix).selectedCounts")
            Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 5) {
                GridRow {
                    Text("Original resolution")
                    Text("Usable \(itemPlural)")
                    Text("Train")
                    Text("Validate")
                }.font(.caption.weight(.medium)).foregroundStyle(.secondary)
                ForEach(resolutions) { resolution in
                    GridRow {
                        Text(resolution.displayName)
                        Text(resolution.eligiblePairCount.formatted())
                        Text(resolution.trainingPairCount.formatted())
                        Text(resolution.validationPairCount.formatted())
                    }.font(.caption).monospacedDigit()
                        .foregroundStyle(resolution.totalPairCount > 0 ? .primary : .secondary)
                        .accessibilityElement(children: .combine)
                        .accessibilityIdentifier("\(identifierPrefix).resolution.\(resolution.id)")
                }
            }
            if excludedCount > 0 {
                Text("\(excludedCount.formatted()) usable \(excludedCount == 1 ? itemSingular : itemPlural) excluded by the resolution-level setting.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if unavailableMaterialCount > 0 {
                Text("\(unavailableMaterialCount.formatted()) folders have no selected \(itemSingular) for this crop size.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Text(footer)
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
    }
}

struct CompactModelArchitectureControls: View {
    @Binding var width: Int
    @State private var customArchitecture = false
    let identifierPrefix: String
    let parameterCountForWidth: (Int) -> Int

    private var presetBinding: Binding<CompactModelPreset> {
        Binding(get: {
            customArchitecture ? .custom : (CompactModelPreset.allCases.first { $0.width == width } ?? .custom)
        }, set: { preset in
            guard let selected = preset.width else { customArchitecture = true; return }
            customArchitecture = false
            width = selected
        })
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 11) {
            Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 11) {
                TrainingGridRow(title: "Network", detail: "Compact NAF v2.1 U-Net with shared upsampling and local spatial attention.") {
                    Text("Compact NAF v2.1").font(.callout.weight(.medium))
                }
                TrainingGridRow(title: "Model size", detail: "Larger models use more memory and take longer to train.") {
                    Picker("Model size", selection: presetBinding) {
                        ForEach(CompactModelPreset.allCases) { preset in
                            Text(preset.label(parameterCountForWidth: parameterCountForWidth)).tag(preset)
                        }
                    }.labelsHidden().accessibilityIdentifier("\(identifierPrefix).modelPreset")
                }
            }
            HStack(spacing: 8) {
                Image(systemName: "number.square").foregroundStyle(FactoryStyle.accent)
                Text("\(parameterCountForWidth(width).formatted()) trainable parameters")
                    .font(.callout.weight(.semibold)).monospacedDigit()
                Spacer()
                Text("\(width) channels · 10 blocks · 7 stages")
                    .font(.caption).foregroundStyle(.secondary)
            }.accessibilityElement(children: .combine).accessibilityIdentifier("\(identifierPrefix).parameterCount")
            DisclosureGroup("Custom architecture", isExpanded: $customArchitecture) {
                Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 11) {
                    TrainingIntRow(title: "Channel width", value: $width,
                                   detail: "8–256 channels. Custom sizes are supported.",
                                   identifier: "\(identifierPrefix).modelWidth")
                }.padding(.top, 8)
            }.font(.callout)
        }
    }
}

struct OptimizerAndBatchesControls: View {
    @Binding var optimizer: TrainingOptimizer
    @Binding var learningRate: Double
    @Binding var batchSize: Int
    @Binding var gradientAccumulationSteps: Int
    @Binding var gradientClipPolicy: TrainingGradientClipping
    @Binding var gradientClipNorm: Double
    @Binding var gradientClipWarmupStartNorm: Double
    @Binding var gradientClipWarmupUpdates: Int
    @Binding var weightDecay: Double
    @Binding var excludeNormAndBiasFromWeightDecay: Bool
    @Binding var beta1: Double
    @Binding var beta2: Double
    @Binding var momentum: Double
    @Binding var useEMA: Bool
    @Binding var emaDecay: Double
    @Binding var exportEMAWeights: Bool
    let identifierPrefix: String
    @State private var optimizerTuning = false

    private var optimizerDescription: String {
        switch optimizer {
        case .adamW: "Adaptive updates with decoupled weight decay."
        case .adam: "Adaptive updates with L2 regularization."
        case .sgd: "Momentum-based gradient descent."
        case .lion: "Sign-based updates with a smaller optimizer state."
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 11) {
            Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 11) {
                TrainingGridRow(title: "Optimizer", detail: optimizerDescription) {
                    Picker("Optimizer", selection: $optimizer) {
                        ForEach(TrainingOptimizer.allCases) { Text($0.displayName).tag($0) }
                    }.labelsHidden().accessibilityIdentifier("\(identifierPrefix).optimizer")
                }
                TrainingDoubleRow(title: "Learning rate", value: $learningRate,
                    detail: optimizer == .lion ? "For Lion, consider starting at 0.0001." : "The starting update size.",
                    identifier: "\(identifierPrefix).learningRate")
                TrainingIntRow(title: "Batch size", value: $batchSize,
                    detail: "Images processed together; raises memory use.",
                    identifier: "\(identifierPrefix).batchSize")
                TrainingIntRow(title: "Gradient accumulation", value: $gradientAccumulationSteps,
                    detail: "Batches per update. Each batch runs a forward and backward pass.",
                    identifier: "\(identifierPrefix).gradientAccumulation")
                TrainingGridRow(title: "Gradient clipping", detail: "Clips the global L2 norm after all accumulated gradients are averaged, before the optimizer update.") {
                    Picker("Gradient clipping", selection: $gradientClipPolicy) {
                        ForEach(TrainingGradientClipping.allCases) { Text($0.displayName).tag($0) }
                    }.labelsHidden().accessibilityIdentifier("\(identifierPrefix).gradientClipPolicy")
                }
                if gradientClipPolicy != .off {
                    TrainingDoubleRow(title: "Max norm", value: $gradientClipNorm,
                        detail: "Maximum global norm; warmup increases toward this cap. 0 disables clipping.",
                        identifier: "\(identifierPrefix).gradientClipNorm")
                    if gradientClipPolicy == .warmup && gradientClipNorm > 0 {
                        TrainingDoubleRow(title: "Initial max norm", value: $gradientClipWarmupStartNorm,
                            detail: "Smaller cap for the first update; must be at most Max norm.",
                            identifier: "\(identifierPrefix).gradientClipWarmupStartNorm")
                        TrainingIntRow(title: "Warmup updates", value: $gradientClipWarmupUpdates,
                            detail: "Optimizer updates until the cap reaches Max norm. Separate from learning-rate warmup.",
                            identifier: "\(identifierPrefix).gradientClipWarmupUpdates")
                    }
                }
            }
            if gradientClipPolicy != .off && gradientClipNorm == 0 {
                Label("Clipping off — Max norm is 0. This has the same behavior as choosing Off.", systemImage: "info.circle")
                    .font(.callout).foregroundStyle(.secondary)
            }
            DisclosureGroup("Optimizer tuning", isExpanded: $optimizerTuning) {
                Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 11) {
                    TrainingDoubleRow(title: "Weight decay", value: $weightDecay,
                        detail: "Regularization strength. 0 disables it.",
                        identifier: "\(identifierPrefix).weightDecay")
                    TrainingGridRow(title: "Selective weight decay", detail: "Exclude biases, normalization affines, residual branch scales and depthwise spatial filters from decay.") {
                        Toggle("Exclude biases, norms & depthwise from decay", isOn: $excludeNormAndBiasFromWeightDecay)
                            .labelsHidden().toggleStyle(.checkbox)
                            .accessibilityIdentifier("\(identifierPrefix).excludeNormAndBiasFromWeightDecay")
                    }
                    if optimizer == .sgd {
                        TrainingDoubleRow(title: "Momentum", value: $momentum,
                            detail: "Carry part of the previous update forward.",
                            identifier: "\(identifierPrefix).momentum")
                    } else {
                        TrainingDoubleRow(title: "Beta 1", value: $beta1,
                            detail: "First-moment decay.",
                            identifier: "\(identifierPrefix).beta1")
                        TrainingDoubleRow(title: "Beta 2", value: $beta2,
                            detail: optimizer == .lion ? "Momentum decay for Lion; 0.99 is a usual starting value." : "Second-moment decay.",
                            identifier: "\(identifierPrefix).beta2")
                    }
                    TrainingGridRow(title: "EMA weights", detail: "Maintain an exponential moving average of trained weights on GPU.") {
                        Toggle("Track exponential moving average (EMA)", isOn: $useEMA)
                            .labelsHidden().toggleStyle(.checkbox)
                            .accessibilityIdentifier("\(identifierPrefix).useEMA")
                    }
                    if useEMA {
                        TrainingDoubleRow(title: "EMA decay", value: $emaDecay,
                            detail: "Smoothing factor (0.5 to < 1.0), typically 0.995 or 0.999.",
                            identifier: "\(identifierPrefix).emaDecay")
                        TrainingGridRow(title: "Export & validate EMA", detail: "Validate and export the smoothed EMA weights instead of raw weights.") {
                            Toggle("Export & validate EMA weights", isOn: $exportEMAWeights)
                                .labelsHidden().toggleStyle(.checkbox)
                                .accessibilityIdentifier("\(identifierPrefix).exportEMAWeights")
                        }
                    }
                }.padding(.top, 8)
            }.font(.callout)
        }
    }
}

struct RunSettingsControls: View {
    @Binding var imageSize: Int
    @Binding var sourceResolutionLevels: Int
    @Binding var cacheImagesInMemory: Bool
    @Binding var imageCacheLimitMB: Int
    @Binding var epochs: Int
    @Binding var device: TrainingDevice
    @Binding var seed: Int
    let identifierPrefix: String

    var body: some View {
        Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 11) {
            TrainingGridRow(title: "Training dimensions", detail: "Native pixels; larger maps supply random crops.") {
                Picker("Training dimensions", selection: $imageSize) {
                    ForEach([1024, 2048, 4096], id: \.self) { value in
                        Text("\(value.formatted()) × \(value.formatted())").tag(value)
                    }
                }.labelsHidden().accessibilityIdentifier("\(identifierPrefix).imageSize")
            }
            TrainingGridRow(title: "Source resolution levels", detail: "Selects local native grids per material up to 16K. Training always takes native crops.") {
                Picker("Source resolution levels", selection: $sourceResolutionLevels) {
                    Text("1 (base)").tag(1)
                    Text("2 (up to 2×)").tag(2)
                    Text("3 (up to 4×)").tag(3)
                    Text("4 (up to 8×)").tag(4)
                    Text("5 (up to 16×, includes 16K)").tag(5)
                    Text("All local resolutions (1K–16K)").tag(0)
                }.labelsHidden().accessibilityIdentifier("\(identifierPrefix).sourceResolutionLevels")
            }
            TrainingGridRow(title: "Keep decoded images in RAM", detail: "Loads images as training needs them while workers prepare upcoming images. Older entries are evicted at the limit.") {
                Toggle("Keep decoded images in RAM", isOn: $cacheImagesInMemory)
                    .labelsHidden().toggleStyle(.checkbox)
                    .accessibilityIdentifier("\(identifierPrefix).cacheImagesInMemory")
            }
            if cacheImagesInMemory {
                TrainingIntRow(title: "Image cache limit (MiB)", value: $imageCacheLimitMB,
                    detail: "Maximum decoded source pixels kept in RAM. Leave enough headroom for Metal training memory.",
                    identifier: "\(identifierPrefix).imageCacheLimitMB")
            }
            TrainingIntRow(title: "Epochs", value: $epochs,
                detail: "One pass through the selected training items.",
                identifier: "\(identifierPrefix).epochs")
            TrainingGridRow(title: "Training device", detail: "Native MPSGraph training uses the Apple GPU.") {
                Picker("Training device", selection: $device) {
                    ForEach([TrainingDevice.automatic, .metal]) { Text($0.displayName).tag($0) }
                    if device == .cpu { Text("CPU (unavailable for native training)").tag(TrainingDevice.cpu) }
                }.labelsHidden().accessibilityIdentifier("\(identifierPrefix).device")
            }
            TrainingIntRow(title: "Random seed", value: $seed,
                detail: "-1 chooses a new system seed on every start. Run details record the seed actually used.",
                identifier: "\(identifierPrefix).seed")
        }
    }
}

struct CropsAndOrderControls: View {
    @Binding var cropsPerHighResImage: Int
    @Binding var shuffleEachEpoch: Bool
    @Binding var flipCrops: Bool
    @Binding var augmentationRefresh: TrainingRefresh
    let flipNote: String
    let identifierPrefix: String

    private func refreshDescription(_ refresh: TrainingRefresh) -> String {
        switch refresh {
        case .perSample: "Choose fresh transforms every time an image is used."
        case .perEpoch: "Choose transforms once per image each epoch."
        case .perRun: "Choose transforms once per image for this run."
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Each epoch uses new random native crops from larger sources without scaling or rotation. Sources matching the training dimensions use the whole image once per epoch.")
                .font(.caption).foregroundStyle(.secondary)
            Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 11) {
                TrainingIntRow(title: "Crops per larger image", value: $cropsPerHighResImage,
                    detail: "1K sources run once per epoch; 2K–16K sources draw this many distinct random crops per epoch.",
                    identifier: "\(identifierPrefix).cropsPerHighResImage")
            }
            Toggle("Randomize image order each epoch", isOn: $shuffleEachEpoch)
                .help("Off keeps the image order the same for every epoch.")
                .accessibilityIdentifier("\(identifierPrefix).shuffle")
            Toggle("Randomly flip crops", isOn: $flipCrops)
                .accessibilityIdentifier("\(identifierPrefix).flip")
            if flipCrops {
                Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 11) {
                    TrainingGridRow(title: "New flips", detail: refreshDescription(augmentationRefresh)) {
                        Picker("New flips", selection: $augmentationRefresh) {
                            ForEach(TrainingRefresh.allCases) { Text($0.displayName).tag($0) }
                        }.labelsHidden().accessibilityIdentifier("\(identifierPrefix).augmentationRefresh")
                    }
                }
                Text(flipNote)
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
        }.toggleStyle(.checkbox)
    }
}

struct LearningRateScheduleControls: View {
    @Binding var schedule: TrainingLearningRateSchedule
    @Binding var warmupEpochs: Int
    @Binding var warmupUpdates: Int
    @Binding var minimumLearningRateRatio: Double
    let identifierPrefix: String

    private func scheduleDescription(_ schedule: TrainingLearningRateSchedule) -> String {
        switch schedule {
        case .constant: "Keeps the rate steady after warmup."
        case .cosine: "Gradually lowers the rate after warmup."
        case .wsd: "Holds peak learning rate for 75% of post-warmup training, then cools down via cosine."
        case .cosineRestarts: "Two cosine decay cycles (1/3 + 2/3) with a warm restart."
        }
    }

    var body: some View {
        Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 11) {
            TrainingGridRow(title: "Schedule", detail: scheduleDescription(schedule)) {
                Picker("Learning-rate schedule", selection: $schedule) {
                    ForEach(TrainingLearningRateSchedule.allCases) { Text($0.displayName).tag($0) }
                }.labelsHidden().accessibilityIdentifier("\(identifierPrefix).learningRateSchedule")
            }
            TrainingIntRow(title: "Warmup epochs", value: $warmupEpochs,
                detail: "Start with smaller updates. 0 skips epoch warmup.",
                identifier: "\(identifierPrefix).warmupEpochs")
            TrainingIntRow(title: "Warmup updates", value: $warmupUpdates,
                detail: "Step-based linear warmup. Overrides Warmup epochs when greater than 0.",
                identifier: "\(identifierPrefix).warmupUpdates")
            if schedule != .constant {
                TrainingDoubleRow(title: "Final rate ratio", value: $minimumLearningRateRatio,
                    detail: "Fraction of the starting rate at the end; 0.05 means 5%.",
                    identifier: "\(identifierPrefix).minimumLearningRateRatio")
            }
        }
    }
}

struct ValidationAndCheckpointsControls: View {
    @Binding var validationFraction: Double
    @Binding var validationSeed: Int
    @Binding var validationCropsPerImage: Int
    @Binding var earlyStoppingPatience: Int
    @Binding var exportBestWeights: Bool
    @Binding var checkpointEveryEpochs: Int
    let validationCount: Int
    let itemPlural: String
    let identifierPrefix: String

    private var validationPercentBinding: Binding<Double> {
        Binding(get: { validationFraction * 100 }, set: { validationFraction = $0 / 100 })
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 11) {
                TrainingGridRow(title: "Validation holdout", detail: "Percent of material folders reserved for validation. 0 uses all \(itemPlural) for training.") {
                    HStack(spacing: 4) {
                        TextField("Validation holdout percent", value: validationPercentBinding, format: .number)
                            .textFieldStyle(.roundedBorder)
                            .accessibilityIdentifier("\(identifierPrefix).validationFraction")
                        Text("%").foregroundStyle(.secondary)
                    }
                }
                if validationFraction > 0 {
                    TrainingIntRow(title: "Validation seed", value: $validationSeed,
                        detail: "Keeps the same material folders in the holdout.",
                        identifier: "\(identifierPrefix).validationSeed")
                    TrainingIntRow(title: "Validation crops", value: $validationCropsPerImage,
                        detail: "1 uses center crop; > 1 evaluates deterministic spread crops on larger validation images.",
                        identifier: "\(identifierPrefix).validationCropsPerImage")
                }
                if validationFraction > 0 || earlyStoppingPatience > 0 {
                    TrainingIntRow(title: "Early stopping", value: $earlyStoppingPatience,
                        detail: validationFraction > 0
                            ? "Stop after N epochs without validation improvement. 0 keeps all epochs."
                            : "Set to 0 to train without validation, or enable a validation holdout.",
                        identifier: "\(identifierPrefix).earlyStopping")
                }
                TrainingIntRow(title: "Checkpoint every", value: $checkpointEveryEpochs,
                    detail: "Save weights every N epochs, and at the end.",
                    identifier: "\(identifierPrefix).checkpointEveryEpochs")
            }
            if validationFraction > 0 {
                Toggle("Export weights with the lowest validation loss", isOn: $exportBestWeights)
                    .toggleStyle(.checkbox)
                    .accessibilityIdentifier("\(identifierPrefix).exportBest")
                    .help("Off exports the final training weights. Lowest loss does not always produce the best visual output.")
            }
            if validationCount == 0 {
                Text("Without held-out validation, export uses the final weights.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
        }
    }
}

struct NextRunSummaryCard: View {
    let optimizer: TrainingOptimizer
    let batchSize: Int
    let accumulation: Int
    let epochs: Int
    let trainingCount: Int
    let trainingMaterials: Int
    let validationCount: Int
    let validationMaterials: Int
    let batchesPerEpoch: Int
    let optimizerStepsPerEpoch: Int
    let trainingSampleVisits: Int
    let validationSampleVisits: Int
    let totalBatches: Int
    let totalOptimizerUpdates: Int
    let validationFraction: Double
    let shuffleEachEpoch: Bool
    let flipCrops: Bool
    let augmentationRefresh: TrainingRefresh
    let itemSingular: String
    let itemPlural: String
    let identifierPrefix: String

    private var effectiveBatchDescription: String {
        let (total, overflow) = batchSize.multipliedReportingOverflow(by: accumulation)
        guard batchSize > 0, accumulation > 0, !overflow else { return "Check batch and accumulation settings" }
        return "batch \(batchSize) × \(accumulation) accumulation = up to \(trainingCountLabel(total, singular: "image", plural: "images")) per update"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Next training run").font(.subheadline.weight(.semibold))
            Text("\(optimizer.displayName) · \(effectiveBatchDescription)")
                .font(.callout).monospacedDigit()
            Text("\(trainingCountLabel(trainingCount, singular: "training \(itemSingular)", plural: "training \(itemPlural)")) in \(trainingCountLabel(trainingMaterials, singular: "material", plural: "materials")) · \(trainingCountLabel(validationCount, singular: "validation \(itemSingular)", plural: "validation \(itemPlural)")) in \(trainingCountLabel(validationMaterials, singular: "material", plural: "materials"))")
                .font(.caption).foregroundStyle(.secondary).monospacedDigit()
            Text("Per epoch: \(trainingCountLabel(batchesPerEpoch, singular: "batch", plural: "batches")) · \(trainingCountLabel(optimizerStepsPerEpoch, singular: "optimizer update", plural: "optimizer updates"))")
                .font(.caption).foregroundStyle(.secondary).monospacedDigit()
                .accessibilityIdentifier("\(identifierPrefix).perEpochWork")
            Text("Planned across \(epochs.formatted()) \(epochs == 1 ? "epoch" : "epochs"): \(trainingSampleVisits.formatted()) training uses · \(validationSampleVisits.formatted()) validation uses · \(totalBatches.formatted()) batches · \(totalOptimizerUpdates.formatted()) optimizer updates")
                .font(.caption).foregroundStyle(.secondary).monospacedDigit()
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("\(identifierPrefix).plannedWork")
            if validationFraction > 0 && validationCount == 0 {
                Text("This scope needs at least two source materials for a validation holdout. All available items will train.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Text("Crop positions: new each epoch · Image order: \(shuffleEachEpoch ? "reshuffled each epoch" : "same each epoch")")
                .font(.caption).foregroundStyle(.secondary)
            if flipCrops {
                Text("Flips: \(augmentationRefresh.displayName.lowercased())")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Text("Validation reserves whole material folders so their maps stay together.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }.padding(12).frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.primary.opacity(0.035), in: RoundedRectangle(cornerRadius: 9))
            .accessibilityIdentifier("\(identifierPrefix).summary")
    }
}
