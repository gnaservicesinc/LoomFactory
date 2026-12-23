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
    var showValidation = true

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("\(trainingCountLabel(sourceMaterialCount, singular: "source material folder", plural: "source material folders")) · \(trainingCountLabel(sourceImageCount, singular: "image file", plural: "image files"))")
                .font(.callout.weight(.medium)).monospacedDigit()
                .accessibilityIdentifier("\(identifierPrefix).sourceCounts")
            if showValidation {
                Text("Will train \(trainingCountLabel(trainingCount, singular: itemSingular, plural: itemPlural)) from \(trainingCountLabel(trainingMaterialCount, singular: "folder", plural: "folders")); validate \(trainingCountLabel(validationCount, singular: itemSingular, plural: itemPlural)) from \(trainingCountLabel(validationMaterialCount, singular: "folder", plural: "folders")).")
                    .font(.caption).monospacedDigit().fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("\(identifierPrefix).selectedCounts")
            } else {
                Text("Will train \(trainingCountLabel(trainingCount, singular: itemSingular, plural: itemPlural)) from \(trainingCountLabel(trainingMaterialCount, singular: "folder", plural: "folders")).")
                    .font(.caption).monospacedDigit().fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("\(identifierPrefix).selectedCounts")
            }
            Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 5) {
                GridRow {
                    Text("Original resolution")
                    Text("Usable \(itemPlural)")
                    Text(showValidation ? "Train" : "Selected")
                    if showValidation {
                        Text("Validate")
                    }
                    Text("Visits / epoch")
                }.font(.caption.weight(.medium)).foregroundStyle(.secondary)
                ForEach(resolutions) { resolution in
                    GridRow {
                        Text(resolution.displayName)
                        Text(resolution.eligiblePairCount.formatted())
                        Text(resolution.trainingPairCount.formatted())
                        if showValidation {
                            Text(resolution.validationPairCount.formatted())
                        }
                        Text(resolution.visitsPerEpoch.formatted())
                    }.font(.caption).monospacedDigit()
                        .foregroundStyle(resolution.totalPairCount > 0 ? .primary : .secondary)
                        .accessibilityElement(children: .combine)
                        .accessibilityIdentifier("\(identifierPrefix).resolution.\(resolution.id)")
                }
            }
            if excludedCount > 0 {
                Text("Resolution and exposure settings exclude \(excludedCount.formatted()) usable \(excludedCount == 1 ? itemSingular : itemPlural).")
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
    var locked = false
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
            }.disabled(locked)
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
                }.padding(.top, 8).disabled(locked)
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
    var supportsValidation = true
    var batchItemPlural = "images"
    @State private var optimizerTuning = false

    private var optimizerDescription: String {
        switch optimizer {
        case .adamW: "Adaptive updates with decoupled weight decay."
        case .adam: "Adaptive updates with L2 regularization."
        case .sgd: "Momentum-based gradient descent."
        case .lion: "Sign-based updates with a smaller optimizer state."
        }
    }

    private var capitalizedBatchItems: String {
        guard let first = batchItemPlural.first else { return "Images" }
        return String(first).uppercased() + batchItemPlural.dropFirst()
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
                    detail: "\(capitalizedBatchItems) processed together; raises memory use.",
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
                        TrainingGridRow(
                            title: supportsValidation ? "Export & validate EMA" : "Export EMA weights",
                            detail: supportsValidation
                                ? "Validate and export the smoothed EMA weights instead of raw weights."
                                : "Export the smoothed EMA weights instead of raw weights.") {
                            Toggle(supportsValidation ? "Export & validate EMA weights" : "Export EMA weights", isOn: $exportEMAWeights)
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
    var seedTitle = "Random seed"
    var seedDetail = "-1 chooses a new system seed on every start, with a fresh optimizer and image order. Set a fixed seed to resume compatible checkpoint optimizer state."
    var onPrepareSources: (() -> Void)? = nil
    var prepareSourcesDisabled = false
    var prepareSourcesDetail = "Check and download missing Poly Haven originals, then refresh category counts."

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
            if let onPrepareSources {
                TrainingGridRow(title: "Prepare source images", detail: prepareSourcesDetail) {
                    Button("Check & Download") { onPrepareSources() }
                        .disabled(prepareSourcesDisabled)
                        .accessibilityIdentifier("\(identifierPrefix).prepareSources")
                }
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
            TrainingIntRow(title: seedTitle, value: $seed,
                detail: seedDetail,
                identifier: "\(identifierPrefix).seed")
        }
    }
}

struct PerResolutionVisitsControls: View {
    let resolutions: [TrainingResolutionPlan]
    let imageSize: Int
    let defaultHighResVisits: Int
    @Binding var visitsPerResolution: [String: Int]
    let identifierPrefix: String

    private var entries: [(id: String, title: String, pairCount: Int, defaultVisits: Int)] {
        var result = resolutions
            .filter { $0.trainingPairCount > 0 || visitsPerResolution[$0.id] != nil }
            .map { res in
                let isNative = res.width <= imageSize && res.height <= imageSize
                let suffix = res.width == imageSize && res.height == imageSize ? " (native)" : ""
                return (
                    id: res.id,
                    title: res.displayName + suffix,
                    pairCount: res.trainingPairCount,
                    defaultVisits: isNative ? 1 : max(1, defaultHighResVisits)
                )
            }
        let known = Set(result.map(\.id))
        for key in visitsPerResolution.keys.sorted() where !known.contains(key) {
            result.append((id: key, title: key, pairCount: 0, defaultVisits: 1))
        }
        return result
    }

    var body: some View {
        let rows = entries
        if !rows.isEmpty {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text("Exposures per epoch by resolution")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                    Spacer()
                    if !visitsPerResolution.isEmpty {
                        Button("Reset to defaults") {
                            visitsPerResolution = [:]
                        }
                        .font(.caption)
                        .buttonStyle(.link)
                        .accessibilityIdentifier("\(identifierPrefix).resetResolutionVisits")
                    }
                }
                Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 8) {
                    ForEach(rows, id: \.id) { entry in
                        let current = visitsPerResolution[entry.id] ?? entry.defaultVisits
                        let detailText: String = {
                            if current == 0 { return "Skipped (0 visits per epoch)" }
                            if entry.pairCount > 0 {
                                return "\(entry.pairCount.formatted()) × \(current.formatted()) = \((entry.pairCount * current).formatted()) visits/epoch"
                            }
                            return "Custom exposure count (0–64)"
                        }()
                        TrainingGridRow(title: entry.title, detail: detailText) {
                            TextField(entry.title, value: Binding(
                                get: { visitsPerResolution[entry.id] ?? entry.defaultVisits },
                                set: { visitsPerResolution[entry.id] = $0 }
                            ), format: .number)
                            .textFieldStyle(.roundedBorder)
                            .accessibilityIdentifier("\(identifierPrefix).visits.\(entry.id)")
                        }
                    }
                }
            }
            .padding(.top, 2)
        }
    }
}

struct CropsAndOrderControls: View {
    @Binding var cropsPerHighResImage: Int
    @Binding var visitsPerResolution: [String: Int]
    let resolutions: [TrainingResolutionPlan]
    let imageSize: Int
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
            Text("Each epoch uses new random native crops from larger sources without scaling or rotation. Set how many times each resolution appears per epoch below (0 skips a resolution).")
                .font(.caption).foregroundStyle(.secondary)
            Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 11) {
                TrainingIntRow(title: "Crops per larger image", value: $cropsPerHighResImage,
                    detail: "Default exposures per epoch for resolutions larger than Training dimensions when no resolution-specific count is set.",
                    identifier: "\(identifierPrefix).cropsPerHighResImage")
            }
            PerResolutionVisitsControls(
                resolutions: resolutions,
                imageSize: imageSize,
                defaultHighResVisits: cropsPerHighResImage,
                visitsPerResolution: $visitsPerResolution,
                identifierPrefix: identifierPrefix
            )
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

struct CheckpointsOnlyControls: View {
    @Binding var checkpointEveryEpochs: Int
    let identifierPrefix: String

    var body: some View {
        Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 11) {
            TrainingIntRow(title: "Checkpoint every", value: $checkpointEveryEpochs,
                detail: "Save latest weights to disk every N epochs, after the first update, and at completion.",
                identifier: "\(identifierPrefix).checkpointEveryEpochs")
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
                TrainingGridRow(title: "Validation holdout", detail: "Percent of material folders reserved to evaluate missing-map accuracy on unseen materials. 0 uses all \(itemPlural) for training.") {
                    HStack(spacing: 4) {
                        TextField("Validation holdout percent", value: validationPercentBinding, format: .number)
                            .textFieldStyle(.roundedBorder)
                            .accessibilityIdentifier("\(identifierPrefix).validationFraction")
                        Text("%").foregroundStyle(.secondary)
                    }
                }
                if validationFraction > 0 {
                    TrainingIntRow(title: "Validation seed", value: $validationSeed,
                        detail: "Keeps the same material folders and missing-map masks in the holdout.",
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
                    detail: "Save latest weights to disk every N epochs and at completion.",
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
    var showValidation = true
    var batchItemSingular = "image"
    var batchItemPlural = "images"

    private var effectiveBatchDescription: String {
        let (total, overflow) = batchSize.multipliedReportingOverflow(by: accumulation)
        guard batchSize > 0, accumulation > 0, !overflow else { return "Check batch and accumulation settings" }
        return "batch \(batchSize) × \(accumulation) accumulation = up to \(trainingCountLabel(total, singular: batchItemSingular, plural: batchItemPlural)) per update"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Next training run").font(.subheadline.weight(.semibold))
            Text("\(optimizer.displayName) · \(effectiveBatchDescription)")
                .font(.callout).monospacedDigit()
            if showValidation {
                Text("\(trainingCountLabel(trainingCount, singular: "training \(itemSingular)", plural: "training \(itemPlural)")) in \(trainingCountLabel(trainingMaterials, singular: "material", plural: "materials")) · \(trainingCountLabel(validationCount, singular: "validation \(itemSingular)", plural: "validation \(itemPlural)")) in \(trainingCountLabel(validationMaterials, singular: "material", plural: "materials"))")
                    .font(.caption).foregroundStyle(.secondary).monospacedDigit()
            } else {
                Text("\(trainingCountLabel(trainingCount, singular: "training \(itemSingular)", plural: "training \(itemPlural)")) in \(trainingCountLabel(trainingMaterials, singular: "material", plural: "materials"))")
                    .font(.caption).foregroundStyle(.secondary).monospacedDigit()
            }
            Text("Per epoch: \(trainingCountLabel(batchesPerEpoch, singular: "batch", plural: "batches")) · \(trainingCountLabel(optimizerStepsPerEpoch, singular: "optimizer update", plural: "optimizer updates"))")
                .font(.caption).foregroundStyle(.secondary).monospacedDigit()
                .accessibilityIdentifier("\(identifierPrefix).perEpochWork")
            if showValidation {
                Text("Planned across \(epochs.formatted()) \(epochs == 1 ? "epoch" : "epochs"): \(trainingSampleVisits.formatted()) training uses · \(validationSampleVisits.formatted()) validation uses · \(totalBatches.formatted()) batches · \(totalOptimizerUpdates.formatted()) optimizer updates")
                    .font(.caption).foregroundStyle(.secondary).monospacedDigit()
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("\(identifierPrefix).plannedWork")
            } else {
                Text("Planned across \(epochs.formatted()) \(epochs == 1 ? "epoch" : "epochs"): \(trainingSampleVisits.formatted()) training uses · \(totalBatches.formatted()) batches · \(totalOptimizerUpdates.formatted()) optimizer updates")
                    .font(.caption).foregroundStyle(.secondary).monospacedDigit()
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("\(identifierPrefix).plannedWork")
            }
            if showValidation, validationFraction > 0 && validationCount == 0 {
                Text("This scope needs at least two source materials for a validation holdout. All available items will train.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Text("Crop positions: new each epoch · Image order: \(shuffleEachEpoch ? "reshuffled each epoch" : "same each epoch")")
                .font(.caption).foregroundStyle(.secondary)
            if flipCrops {
                Text("Flips: \(augmentationRefresh.displayName.lowercased())")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if showValidation {
                Text("Validation reserves whole material folders so their maps stay together.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
        }.padding(12).frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.primary.opacity(0.035), in: RoundedRectangle(cornerRadius: 9))
            .accessibilityIdentifier("\(identifierPrefix).summary")
    }
}

struct ExperimentalStartAndLabelControls: View {
    @Binding var startMode: FactoryTrainingStartMode
    @Binding var selectedVersionID: String
    @Binding var runLabel: String
    let continuableVersions: [(id: String, title: String)]
    let emptyChoiceText: String
    let namePrompt: String
    let freshHelp: String
    let identifierPrefix: String
    let onRestoreSettings: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 11) {
            Picker("Start this run", selection: $startMode) {
                ForEach(FactoryTrainingStartMode.allCases) { Text($0.displayName).tag($0) }
            }.accessibilityIdentifier("\(identifierPrefix).startMode")

            if startMode != .fresh {
                Picker("Saved version", selection: $selectedVersionID) {
                    if continuableVersions.isEmpty { Text(emptyChoiceText).tag("") }
                    ForEach(continuableVersions, id: \.id) { entry in
                        Text(entry.title).tag(entry.id)
                    }
                }.accessibilityIdentifier("\(identifierPrefix).continueVersion")

                Text(startMode == .exportedModel
                     ? "Starts from the exported weights of this version with a fresh optimizer using the settings below."
                     : "Restores saved weights and compatible optimizer state when fixed seed and settings match; unfinished checkpoints resume their saved epoch position.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)

                HStack {
                    Text("Saved settings are loaded. Edit crop size and training controls below; channel width must match the selected weights.")
                    Spacer()
                    Button("Restore saved settings", action: onRestoreSettings)
                        .accessibilityIdentifier("\(identifierPrefix).restoreSavedSettings")
                }
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            } else {
                Text(freshHelp)
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }

            VStack(alignment: .leading, spacing: 5) {
                Text("Model / checkpoint name").font(.caption.weight(.medium)).foregroundStyle(.secondary)
                TextField(namePrompt, text: $runLabel)
                    .textFieldStyle(.roundedBorder)
                    .accessibilityIdentifier("\(identifierPrefix).runLabel")
            }
        }
    }
}

struct ExperimentalSavedRunSummary: Identifiable {
    let id: String
    let directory: URL
    let label: String
    let notes: String
    let status: String
    let createdAt: Date
    let epochsCompleted: Int
    let updatesCompleted: Int
    let settingsSummary: String
    let hasModel: Bool
    let hasCheckpoint: Bool
    let checkpointRevisions: [ExperimentalCheckpointRevision]
    let history: [ExperimentalEpochMetric]
    let lineage: TrainingLineage?
    let showValidation: Bool

    var title: String {
        let clean = label.trimmingCharacters(in: .whitespacesAndNewlines)
        let name = clean.isEmpty ? "Run \(id.prefix(8))" : clean
        return "\(name) · \(id.prefix(8)) · \(updatesCompleted.formatted()) updates · \(createdAt.formatted(date: .abbreviated, time: .shortened))"
    }
}

struct ExperimentalSavedRunsSection: View {
    let runs: [ExperimentalSavedRunSummary]
    @Binding var managedRunID: String
    let reviewLocked: Bool
    let busy: Bool
    let identifierPrefix: String
    let onSaveMetadata: (String, String, String) -> Void
    let onLoadModel: (String) -> Void
    let onLoadCheckpoint: (String) -> Void
    let onSelectForInference: (String) -> Void
    let onExportCheckpoint: (String, String?, Bool) -> Void
    let onReveal: (URL) -> Void
    let onDelete: (String) -> Void

    private var managed: ExperimentalSavedRunSummary? {
        runs.first { $0.id == managedRunID } ?? runs.first
    }

    var body: some View {
        if !runs.isEmpty {
            VStack(alignment: .leading, spacing: 10) {
                Text("Saved checkpoints and models").font(.subheadline.weight(.semibold))
                Text("Select a saved run to rename, add notes, use a checkpoint, load saved weights, or delete it.")
                    .font(.caption).foregroundStyle(.secondary)
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 3) {
                        ForEach(runs) { item in
                            Button {
                                managedRunID = item.id
                            } label: {
                                HStack {
                                    Image(systemName: item.hasModel ? "cube" : "square.stack.3d.up")
                                    Text(item.title).lineLimit(1)
                                    Spacer()
                                    Text(item.status.replacingOccurrences(of: "_", with: " ").capitalized)
                                        .font(.caption).foregroundStyle(.secondary)
                                    if managed?.id == item.id { Image(systemName: "checkmark") }
                                }
                                .padding(7)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .background(managed?.id == item.id ? FactoryStyle.accent.opacity(0.12) : Color.clear,
                                            in: RoundedRectangle(cornerRadius: 6))
                            }
                            .buttonStyle(.plain)
                            .accessibilityIdentifier("\(identifierPrefix).checkpoint.select.\(item.id)")
                        }
                    }
                }.frame(height: min(140, CGFloat(runs.count) * 34))

                if let item = managed {
                    ExperimentalSavedRunCard(
                        item: item,
                        reviewLocked: reviewLocked,
                        busy: busy,
                        identifierPrefix: identifierPrefix,
                        onSaveMetadata: { name, notes in onSaveMetadata(item.id, name, notes) },
                        onLoadModel: { onLoadModel(item.id) },
                        onLoadCheckpoint: { onLoadCheckpoint(item.id) },
                        onSelectForInference: { onSelectForInference(item.id) },
                        onExportCheckpoint: { ckptID, best in onExportCheckpoint(item.id, ckptID, best) },
                        onReveal: { onReveal(item.directory) },
                        onDelete: { onDelete(item.id) }
                    ).id(item.id)
                }
            }.padding(.vertical, 8)
            Divider()
        }
    }
}

private struct ExperimentalSavedRunCard: View {
    let item: ExperimentalSavedRunSummary
    let reviewLocked: Bool
    let busy: Bool
    let identifierPrefix: String
    let onSaveMetadata: (String, String) -> Void
    let onLoadModel: () -> Void
    let onLoadCheckpoint: () -> Void
    let onSelectForInference: () -> Void
    let onExportCheckpoint: (String?, Bool) -> Void
    let onReveal: () -> Void
    let onDelete: () -> Void

    @State private var name: String
    @State private var notes: String
    @State private var selectedCheckpointID: String

    init(item: ExperimentalSavedRunSummary, reviewLocked: Bool, busy: Bool, identifierPrefix: String,
         onSaveMetadata: @escaping (String, String) -> Void,
         onLoadModel: @escaping () -> Void,
         onLoadCheckpoint: @escaping () -> Void,
         onSelectForInference: @escaping () -> Void,
         onExportCheckpoint: @escaping (String?, Bool) -> Void,
         onReveal: @escaping () -> Void,
         onDelete: @escaping () -> Void) {
        self.item = item
        self.reviewLocked = reviewLocked
        self.busy = busy
        self.identifierPrefix = identifierPrefix
        self.onSaveMetadata = onSaveMetadata
        self.onLoadModel = onLoadModel
        self.onLoadCheckpoint = onLoadCheckpoint
        self.onSelectForInference = onSelectForInference
        self.onExportCheckpoint = onExportCheckpoint
        self.onReveal = onReveal
        self.onDelete = onDelete
        _name = State(initialValue: item.label.isEmpty ? "Run \(item.id.prefix(8))" : item.label)
        _notes = State(initialValue: item.notes)
        _selectedCheckpointID = State(initialValue: item.checkpointRevisions.first?.revisionID ?? "")
    }

    private var metadataChanged: Bool {
        let initialName = item.label.isEmpty ? "Run \(item.id.prefix(8))" : item.label
        return name != initialName || notes != item.notes
    }

    private var selectedCheckpoint: ExperimentalCheckpointRevision? {
        item.checkpointRevisions.first { ($0.revisionID ?? "") == selectedCheckpointID }
            ?? item.checkpointRevisions.first
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 9) {
            VStack(alignment: .leading, spacing: 4) {
                Text("Saved run").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                Text(item.title).font(.callout.weight(.semibold)).textSelection(.enabled)
                Text("\(item.status.replacingOccurrences(of: "_", with: " ").capitalized) · \(item.epochsCompleted.formatted()) completed epochs · \(item.updatesCompleted.formatted()) updates")
                    .font(.caption).foregroundStyle(.secondary)
            }

            Text(item.settingsSummary).font(.caption).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            VStack(alignment: .leading, spacing: 7) {
                HStack(spacing: 12) {
                    Text("Name").font(.caption).foregroundStyle(.secondary).frame(width: 40, alignment: .leading)
                    TextField("Model / checkpoint name", text: $name)
                        .textFieldStyle(.roundedBorder)
                        .accessibilityIdentifier("\(identifierPrefix).version.name.\(item.id)")
                    Button("Save name & notes") {
                        onSaveMetadata(name, notes)
                    }
                    .disabled(reviewLocked || !metadataChanged || name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    .accessibilityIdentifier("\(identifierPrefix).version.saveMetadata.\(item.id)")
                }
                HStack(alignment: .top, spacing: 12) {
                    Text("Notes").font(.caption).foregroundStyle(.secondary).frame(width: 40, alignment: .leading).padding(.top, 5)
                    TextField("Settings, observations, or what to try next", text: $notes, axis: .vertical)
                        .lineLimit(1...4).textFieldStyle(.roundedBorder)
                        .accessibilityIdentifier("\(identifierPrefix).version.notes.\(item.id)")
                }
            }
            .onChange(of: item.label) { name = item.label.isEmpty ? "Run \(item.id.prefix(8))" : item.label }
            .onChange(of: item.notes) { notes = item.notes }
            .disabled(reviewLocked)

            if let metric = item.history.last(where: { $0.loss != nil || $0.validationLoss != nil }) {
                HStack(spacing: 14) {
                    Text("Epoch \(metric.epoch)")
                    if let loss = metric.loss { Text("Training loss \(ModelVersionPresentation.number(loss))") }
                    if item.showValidation, let val = metric.validationLoss {
                        Text("Validation loss \(ModelVersionPresentation.number(val))")
                    }
                }.font(.caption).monospacedDigit().foregroundStyle(.secondary)
                if let norm = metric.meanGradientNorm {
                    Text("Mean global norm \(ModelVersionPresentation.number(norm))\(metric.peakGradientNorm.map { " · peak " + ModelVersionPresentation.number($0) } ?? "")")
                        .font(.caption).monospacedDigit().foregroundStyle(.secondary)
                }
                if let clipped = metric.clippedUpdates {
                    Text("Epoch \(metric.epoch): \(clipped)\(metric.optimizerUpdates.map { " of " + $0.formatted() } ?? "") updates clipped\(metric.gradientClipThreshold.map { " · applied cap " + ModelVersionPresentation.number($0) } ?? "")")
                        .font(.caption).monospacedDigit().foregroundStyle(.secondary)
                }
            }

            if let lineage = item.lineage {
                Text("Continued \(lineage.source == .model ? "exported model" : "checkpoint") from run \(lineage.parentRunID.prefix(8))")
                    .font(.caption).foregroundStyle(.secondary)
            }

            HStack(spacing: 9) {
                if item.hasModel || item.hasCheckpoint {
                    Button("Use for inference", action: onSelectForInference)
                        .accessibilityIdentifier("\(identifierPrefix).version.selectInference.\(item.id)")
                }
                if item.hasModel {
                    Button("Load exported model", action: onLoadModel).disabled(busy)
                        .accessibilityIdentifier("\(identifierPrefix).version.continueModel.\(item.id)")
                }
                if item.hasCheckpoint {
                    Button("Load checkpoint", action: onLoadCheckpoint).disabled(busy)
                        .accessibilityIdentifier("\(identifierPrefix).version.continueCheckpoint.\(item.id)")
                }
                Spacer(minLength: 0)
                Button("Show folder", action: onReveal)
                    .accessibilityIdentifier("\(identifierPrefix).version.reveal.\(item.id)")
                Button("Delete run…", role: .destructive, action: onDelete).disabled(busy)
                    .accessibilityIdentifier("\(identifierPrefix).version.delete.\(item.id)")
            }.controlSize(.small)

            if !item.checkpointRevisions.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    if item.checkpointRevisions.count > 1 {
                        Picker("Checkpoint revision", selection: $selectedCheckpointID) {
                            ForEach(item.checkpointRevisions) { rev in
                                Text("Epoch \(rev.totalEpochsCompleted) · Update \(rev.totalUpdatesCompleted) · \(rev.status.replacingOccurrences(of: "_", with: " "))")
                                    .tag(rev.revisionID ?? "")
                            }
                        }
                        .font(.caption)
                        .accessibilityIdentifier("\(identifierPrefix).version.checkpointPicker.\(item.id)")
                    }
                    HStack(spacing: 9) {
                        Button("Use checkpoint as model", systemImage: "checkmark.circle") {
                            onExportCheckpoint(selectedCheckpoint?.revisionID, false)
                        }
                        .disabled(busy || (selectedCheckpoint?.totalUpdatesCompleted ?? 0) <= 0)
                        .help("Exports this saved checkpoint as a standalone model, preserving the original run.")
                        .accessibilityIdentifier("\(identifierPrefix).version.useCheckpoint.\(item.id)")

                        if item.showValidation, selectedCheckpoint?.hasBestWeights == true {
                            Button("Use best validation weights") {
                                onExportCheckpoint(selectedCheckpoint?.revisionID, true)
                            }
                            .disabled(busy)
                            .accessibilityIdentifier("\(identifierPrefix).version.useBestCheckpoint.\(item.id)")
                        }
                    }.controlSize(.small)
                }
            }

            if !item.history.isEmpty {
                DisclosureGroup("Epoch history") {
                    Grid(alignment: .leading, horizontalSpacing: 20, verticalSpacing: 5) {
                        GridRow {
                            Text("Epoch")
                            Text("Training loss")
                            if item.showValidation { Text("Validation loss") }
                            Text("Learning rate")
                        }.foregroundStyle(.secondary)
                        ForEach(Array(item.history.enumerated()), id: \.offset) { _, metric in
                            GridRow {
                                Text(metric.epoch.formatted())
                                Text(metric.loss.map(ModelVersionPresentation.number) ?? "—")
                                if item.showValidation {
                                    Text(metric.validationLoss.map(ModelVersionPresentation.number) ?? "—")
                                }
                                Text(metric.learningRate.map(ModelVersionPresentation.number) ?? "—")
                            }
                        }
                    }
                    .font(.caption).monospacedDigit()
                    .padding(.top, 7)
                }.font(.caption)
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.primary.opacity(0.035), in: RoundedRectangle(cornerRadius: 9))
        .accessibilityIdentifier("\(identifierPrefix).version.\(item.id)")
    }
}

struct ExperimentalRunDeletionControl: View {
    let runCount: Int
    let nounSingular: String
    let nounPlural: String
    let busy: Bool
    let identifierPrefix: String
    let onDeleteAll: () -> Void

    var body: some View {
        if runCount > 0 {
            HStack {
                Text("\(runCount.formatted()) saved \(runCount == 1 ? nounSingular : nounPlural) in this source folder")
                    .font(.caption).foregroundStyle(.secondary)
                Spacer()
                Button("Delete all runs…", role: .destructive, action: onDeleteAll)
                    .disabled(busy)
                    .accessibilityIdentifier("\(identifierPrefix).deleteAllRuns")
            }.controlSize(.small)
        }
    }
}

struct ExperimentalWeightSourcePicker: View {
    let hasModel: Bool
    let checkpoints: [ExperimentalCheckpointRevision]
    @Binding var weightSource: TrainingWeightSource?
    @Binding var checkpointID: String?
    let identifierPrefix: String

    private var availableSources: [TrainingWeightSource] {
        (hasModel ? [.model] : []) + (checkpoints.isEmpty ? [] : [.checkpoint])
    }

    private var effectiveSource: TrainingWeightSource? {
        if let weightSource, availableSources.contains(weightSource) { return weightSource }
        return availableSources.first
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            if availableSources.count > 1 {
                Picker("Weights", selection: Binding(
                    get: { effectiveSource ?? .model },
                    set: { weightSource = $0 }
                )) {
                    Text("Exported model").tag(TrainingWeightSource.model)
                    Text("Saved checkpoint").tag(TrainingWeightSource.checkpoint)
                }
                .accessibilityIdentifier("\(identifierPrefix).weightSource")
            } else if effectiveSource == .checkpoint {
                Text("Using saved checkpoint (this run was stopped before final export).")
                    .font(.caption).foregroundStyle(.secondary)
            }

            if effectiveSource == .checkpoint && checkpoints.count > 1 {
                Picker("Checkpoint", selection: Binding(
                    get: { checkpointID ?? checkpoints.first?.revisionID ?? "" },
                    set: { checkpointID = $0.isEmpty ? nil : $0 }
                )) {
                    ForEach(checkpoints) { rev in
                        Text("Epoch \(rev.totalEpochsCompleted) · Update \(rev.totalUpdatesCompleted) · \(rev.status.replacingOccurrences(of: "_", with: " "))")
                            .tag(rev.revisionID ?? "")
                    }
                }
                .font(.caption)
                .accessibilityIdentifier("\(identifierPrefix).checkpointRevision")
            }
        }
    }
}
