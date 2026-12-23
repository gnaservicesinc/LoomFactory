import Foundation
import LoomNative

public enum DiffuseGeneratorArchitectureMode: String, Codable, CaseIterable, Sendable, Identifiable {
    case singleStep = "single-step"
    case cascaded = "cascaded"
    case legacyCompact = "legacy-compact-v1"

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .singleStep: "Single-step native Flow v2"
        case .cascaded: "Cascaded Flow v2 (256 base → 1024 refiner)"
        case .legacyCompact: "Legacy Flow v1 (Compact NAF)"
        }
    }

    public var shortName: String {
        switch self {
        case .singleStep: "Single-step Flow v2"
        case .cascaded: "Cascaded Flow v2"
        case .legacyCompact: "Legacy Flow v1 (Compact NAF)"
        }
    }

    public static var selectableCases: [Self] {
        [.singleStep, .cascaded, .legacyCompact]
    }
}

public enum DiffuseGeneratorFlowVersion: String, Codable, CaseIterable, Sendable, Identifiable {
    case v2 = "v2"
    case v21 = "v2.1"
    case v22 = "v2.2"
    case v23 = "v2.3"
    case v24 = "v2.4"

    public var id: String { rawValue }
    public static let latest: Self = .v24
    public static var selectableCases: [Self] { [.v24, .v23] }

    public var displayName: String {
        switch self {
        case .v2: "Flow U-Net v2.0 (Legacy)"
        case .v21: "Flow U-Net v2.1 (Legacy)"
        case .v22: "Flow U-Net v2.2 (Legacy)"
        case .v23: "Flow U-Net v2.3"
        case .v24: "Flow U-Net v2.4 (Latest)"
        }
    }

    public var shortName: String {
        switch self {
        case .v2: "Flow v2.0"
        case .v21: "Flow v2.1"
        case .v22: "Flow v2.2"
        case .v23: "Flow v2.3"
        case .v24: "Flow v2.4"
        }
    }

    public var summaryDescription: String {
        switch self {
        case .v2: "Patched U-Net with bottleneck self-attention."
        case .v21: "Patched U-Net with x1-to-velocity prediction and variance-scaled residuals."
        case .v22: "Full-res native U-Net with direct velocity prediction."
        case .v23: "EDM preconditioning, AxialContext row/column consensus, and tail-balanced schedule."
        case .v24: "EDM preconditioning, circular 1×7/7×1 directional strips, toroidal RoPE axial & bottleneck attention, circular 3×3 downsampling, and structural edge loss."
        }
    }

    public init?(recordedArchitecture identifier: String?) {
        guard let identifier, let version = NativeFlowNetwork.spec(for: identifier)?.version else { return nil }
        switch version {
        case .v2: self = .v2
        case .v21: self = .v21
        case .v22: self = .v22
        case .v23: self = .v23
        case .v24: self = .v24
        }
    }

    func baseOrSingleStepIdentifier(cascaded: Bool, targetMode: DiffuseGeneratorTargetMode) -> String {
        switch (self, cascaded, targetMode) {
        case (.v2, false, .diffuseOnly): NativeArchitecture.diffuseFlowUNetV2Identifier
        case (.v2, false, .jointPBR): NativeArchitecture.pbrFlowUNetV2Identifier
        case (.v2, true, .diffuseOnly): NativeArchitecture.diffuseCascadeBaseV2Identifier
        case (.v2, true, .jointPBR): NativeArchitecture.pbrCascadeBaseV2Identifier
        case (.v21, false, .diffuseOnly): NativeArchitecture.diffuseFlowUNetV21Identifier
        case (.v21, false, .jointPBR): NativeArchitecture.pbrFlowUNetV21Identifier
        case (.v21, true, .diffuseOnly): NativeArchitecture.diffuseCascadeBaseV21Identifier
        case (.v21, true, .jointPBR): NativeArchitecture.pbrCascadeBaseV21Identifier
        case (.v22, false, .diffuseOnly): NativeArchitecture.diffuseFlowUNetV22Identifier
        case (.v22, false, .jointPBR): NativeArchitecture.pbrFlowUNetV22Identifier
        case (.v22, true, .diffuseOnly): NativeArchitecture.diffuseCascadeBaseV22Identifier
        case (.v22, true, .jointPBR): NativeArchitecture.pbrCascadeBaseV22Identifier
        case (.v23, false, .diffuseOnly): NativeArchitecture.diffuseFlowUNetV23Identifier
        case (.v23, false, .jointPBR): NativeArchitecture.pbrFlowUNetV23Identifier
        case (.v23, true, .diffuseOnly): NativeArchitecture.diffuseCascadeBaseV23Identifier
        case (.v23, true, .jointPBR): NativeArchitecture.pbrCascadeBaseV23Identifier
        case (.v24, false, .diffuseOnly): NativeArchitecture.diffuseFlowUNetV24Identifier
        case (.v24, false, .jointPBR): NativeArchitecture.pbrFlowUNetV24Identifier
        case (.v24, true, .diffuseOnly): NativeArchitecture.diffuseCascadeBaseV24Identifier
        case (.v24, true, .jointPBR): NativeArchitecture.pbrCascadeBaseV24Identifier
        }
    }

    func refinerIdentifier(targetMode: DiffuseGeneratorTargetMode) -> String {
        switch (self, targetMode) {
        case (.v2, .diffuseOnly): NativeArchitecture.diffuseCascadeRefinerV2Identifier
        case (.v2, .jointPBR): NativeArchitecture.pbrCascadeRefinerV2Identifier
        case (.v21, .diffuseOnly): NativeArchitecture.diffuseCascadeRefinerV21Identifier
        case (.v21, .jointPBR): NativeArchitecture.pbrCascadeRefinerV21Identifier
        case (.v22, .diffuseOnly): NativeArchitecture.diffuseCascadeRefinerV22Identifier
        case (.v22, .jointPBR): NativeArchitecture.pbrCascadeRefinerV22Identifier
        case (.v23, .diffuseOnly): NativeArchitecture.diffuseCascadeRefinerV23Identifier
        case (.v23, .jointPBR): NativeArchitecture.pbrCascadeRefinerV23Identifier
        case (.v24, .diffuseOnly): NativeArchitecture.diffuseCascadeRefinerV24Identifier
        case (.v24, .jointPBR): NativeArchitecture.pbrCascadeRefinerV24Identifier
        }
    }
}

public enum DiffuseGeneratorTargetMode: String, Codable, CaseIterable, Sendable, Identifiable {
    case diffuseOnly = "diffuse-only"
    case jointPBR = "joint-pbr"

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .diffuseOnly: "Diffuse only (RGB)"
        case .jointPBR: "Joint PBR (Diffuse + Normal + Roughness + Height)"
        }
    }

    public var shortName: String {
        switch self {
        case .diffuseOnly: "Diffuse only"
        case .jointPBR: "Joint PBR"
        }
    }

    public var dataChannels: Int {
        self == .jointPBR ? 8 : 3
    }
}

public struct DiffuseGeneratorSettings: Codable, Equatable, Sendable {
    public var architectureMode: DiffuseGeneratorArchitectureMode = .singleStep
    public var flowVersion: DiffuseGeneratorFlowVersion = .latest
    public var targetMode: DiffuseGeneratorTargetMode = .diffuseOnly
    public var imageSize = 1024
    /// One selects each material's smallest usable grid; two through five also
    /// allow grids up to 2x, 4x, 8x and 16x that size. Zero keeps all local grids.
    public var sourceResolutionLevels = 0
    public var cropsPerHighResImage = 1
    public var visitsPerResolution: [String: Int] = [:]
    public var epochs = 10
    public var refinerEpochs = 50
    public var batchSize = 1
    public var gradientAccumulationSteps = 16
    public var width = 48
    public var refinerWidth = 32
    public var blocks = 1
    public var optimizer: TrainingOptimizer = .adamW
    public var learningRate = 0.0002
    public var weightDecay = 0.0
    public var excludeNormAndBiasFromWeightDecay = false
    public var beta1 = 0.9
    public var beta2 = 0.999
    public var momentum = 0.9
    public var gradientClipPolicy: TrainingGradientClipping = .fixed
    public var gradientClipNorm = 1.0
    public var gradientClipWarmupStartNorm = 0.25
    public var gradientClipWarmupUpdates = 100
    public var learningRateSchedule: TrainingLearningRateSchedule = .cosine
    public var warmupEpochs = 0
    public var warmupUpdates = 100
    public var minimumLearningRateRatio = 0.05
    public var shuffleEachEpoch = true
    public var flipCrops = true
    public var circularRoll = true
    public var augmentationRefresh: TrainingRefresh = .perEpoch
    public var device: TrainingDevice = .automatic
    public var checkpointEveryEpochs = 1
    public var useEMA = true
    public var emaDecay = 0.995
    public var exportEMAWeights = true
    public var exportLinearEXR = true
    public var cacheImagesInMemory = true
    public var imageCacheLimitMB = TrainingSettings.recommendedImageCacheLimitMB
    public var seed = -1

    public var isRecommendedFlowConfiguration: Bool {
        architectureMode != .legacyCompact && circularRoll && weightDecay <= 0.02 && gradientClipPolicy != .off
    }

    /// Recommends Flow U-Net v2 training hyperparameters tailored to the
    /// chosen architecture mode and dataset size while keeping existing data
    /// preferences (image size, crops, cache, device, seed) intact.
    public static func recommendedFlowPreset(
        architectureMode: DiffuseGeneratorArchitectureMode,
        targetMode: DiffuseGeneratorTargetMode,
        visitsPerEpoch: Int,
        base: DiffuseGeneratorSettings = DiffuseGeneratorSettings()
    ) -> DiffuseGeneratorSettings {
        var result = base
        result.architectureMode = architectureMode == .legacyCompact ? .singleStep : architectureMode
        if !DiffuseGeneratorFlowVersion.selectableCases.contains(result.flowVersion) {
            result.flowVersion = .latest
        }
        result.targetMode = targetMode
        result.width = 64
        result.refinerWidth = 64
        result.blocks = 1
        result.batchSize = 1
        let safeVisits = max(1, visitsPerEpoch)
        result.gradientAccumulationSteps = max(1, min(8, visitsPerEpoch > 0 ? visitsPerEpoch : 8))
        let stepsPerEpoch = max(1, result.optimizerStepsPerEpoch(pairCount: safeVisits))
        if result.architectureMode == .cascaded {
            result.epochs = max(100, min(600, 1_000 / stepsPerEpoch))
            result.refinerEpochs = max(100, min(600, 1_000 / stepsPerEpoch))
        } else {
            result.epochs = max(100, min(1_000, 2_000 / stepsPerEpoch))
        }
        result.optimizer = .adamW
        result.learningRate = 0.0002
        result.weightDecay = 0.01
        result.excludeNormAndBiasFromWeightDecay = true
        result.beta1 = 0.9
        result.beta2 = 0.999
        result.gradientClipPolicy = .fixed
        result.gradientClipNorm = 1.0
        result.learningRateSchedule = .cosine
        result.warmupEpochs = 0
        result.warmupUpdates = 50
        result.minimumLearningRateRatio = 0.05
        result.shuffleEachEpoch = true
        result.flipCrops = true
        result.circularRoll = true
        result.augmentationRefresh = .perEpoch
        result.useEMA = true
        result.emaDecay = 0.995
        result.exportEMAWeights = true
        return result
    }

    /// Non-blocking configuration advisories for common Flow U-Net v2 pitfalls
    /// such as disabled circular roll, excessive weight decay, or unclipped
    /// unaccumulated constant-LR updates.
    public func flowConfigurationWarnings(visitsPerEpoch: Int) -> [String] {
        guard architectureMode != .legacyCompact else { return [] }
        var warnings: [String] = []
        if !circularRoll {
            warnings.append("Circular roll is off: tiling phase shifts are disabled, reducing effective diversity on small seamless sets.")
        }
        if weightDecay > 0.02 {
            warnings.append("Weight decay above 0.02 shrinks weights on small datasets and washes out contrast (0.01 with norm & bias excluded is recommended).")
        }
        if gradientClipPolicy == .off {
            warnings.append("Gradient clipping is off: high-resolution Flow training can spike; Fixed clipping (1.0) is recommended.")
        }
        if effectiveBatchSize == 1 && visitsPerEpoch > 1 {
            warnings.append("Effective batch size is 1: single-sample updates are noisy and skip Stage 1 fused batching (4–8 accumulation steps recommended).")
        }
        let stepsPerEpoch = optimizerStepsPerEpoch(pairCount: max(1, visitsPerEpoch))
        if learningRateSchedule == .constant && stepsPerEpoch * epochs >= 200 {
            warnings.append("Constant learning rate prevents fine-detail settling late in long runs; Cosine decay with warmup is recommended.")
        }
        return warnings
    }

    public init() {}

    /// Seeds Diffuse Generator defaults from data/hardware preferences on the
    /// Training tab while keeping diffusion-safe Flow v2 hyperparameters
    /// (EMA, gradient clipping, accumulation, cosine schedule) intact.
    public static func seeded(from training: TrainingSettings) -> DiffuseGeneratorSettings {
        var result = DiffuseGeneratorSettings()
        result.imageSize = [1024, 2048, 4096].contains(training.imageSize) ? training.imageSize : 1024
        result.sourceResolutionLevels = training.sourceResolutionLevels == 5 ? 5 : 0
        result.cropsPerHighResImage = training.cropsPerHighResImage
        result.visitsPerResolution = training.visitsPerResolution
        result.epochs = training.epochs
        result.shuffleEachEpoch = training.shuffleEachEpoch
        result.flipCrops = training.flipCrops
        result.augmentationRefresh = training.augmentationRefresh
        result.device = training.device
        result.cacheImagesInMemory = training.cacheImagesInMemory
        result.imageCacheLimitMB = training.imageCacheLimitMB
        result.checkpointEveryEpochs = training.checkpointEveryEpochs
        result.seed = training.seed
        return result
    }

    public var effectiveBatchSize: Int {
        guard (1...64).contains(batchSize), (1...1024).contains(gradientAccumulationSteps) else { return 0 }
        return batchSize * gradientAccumulationSteps
    }

    public var totalPlannedEpochs: Int {
        architectureMode == .cascaded ? epochs + refinerEpochs : epochs
    }

    public var baseSize: Int {
        architectureMode == .cascaded ? imageSize / 4 : imageSize
    }

    public func batchesPerEpoch(pairCount: Int) -> Int {
        guard pairCount > 0, (1...64).contains(batchSize) else { return 0 }
        return (pairCount - 1) / batchSize + 1
    }

    public func optimizerStepsPerEpoch(pairCount: Int) -> Int {
        guard pairCount > 0, effectiveBatchSize > 0 else { return 0 }
        return (pairCount - 1) / effectiveBatchSize + 1
    }

    public var flowVersionTag: String {
        architectureMode == .legacyCompact ? "Flow v1" : flowVersion.shortName
    }

    public var architectureSummaryLabel: String {
        switch architectureMode {
        case .singleStep: "Single-step \(flowVersion.shortName)"
        case .cascaded: "Cascaded \(flowVersion.shortName)"
        case .legacyCompact: "Legacy Flow v1 (Compact NAF)"
        }
    }

    public func normalized(forRecordedArchitecture recordedArchitecture: String?) -> DiffuseGeneratorSettings {
        var copy = self
        if recordedArchitecture == NativeArchitecture.diffuseFlowIdentifier {
            copy.architectureMode = .legacyCompact
            copy.targetMode = .diffuseOnly
        } else if let recordedVersion = DiffuseGeneratorFlowVersion(recordedArchitecture: recordedArchitecture) {
            copy.flowVersion = recordedVersion
        }
        return copy
    }

    public func baseParameterCount() -> Int {
        (try? primaryArchitecture.parameterCount) ?? 0
    }

    public func refinerParameterCount() -> Int {
        (try? refinerArchitecture?.parameterCount) ?? 0
    }

    public func parameterCount() -> Int {
        baseParameterCount() + refinerParameterCount()
    }

    enum CodingKeys: String, CodingKey {
        case architectureMode, flowVersion, targetMode
        case imageSize, sourceResolutionLevels, cropsPerHighResImage, visitsPerResolution, epochs, refinerEpochs
        case batchSize, gradientAccumulationSteps
        case width, refinerWidth, blocks
        case optimizer, learningRate, weightDecay, excludeNormAndBiasFromWeightDecay
        case beta1, beta2, momentum
        case gradientClipPolicy, gradientClipNorm, gradientClipWarmupStartNorm, gradientClipWarmupUpdates
        case learningRateSchedule, warmupEpochs, warmupUpdates, minimumLearningRateRatio
        case shuffleEachEpoch, flipCrops, circularRoll, augmentationRefresh
        case device, checkpointEveryEpochs
        case useEMA, emaDecay, exportEMAWeights, exportLinearEXR
        case cacheImagesInMemory, imageCacheLimitMB, seed
    }

    private enum LegacyCodingKeys: String, CodingKey {
        case cropSize, samplesPerMaterial, flipHorizontal
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let legacy = try decoder.container(keyedBy: LegacyCodingKeys.self)
        let d = DiffuseGeneratorSettings()
        architectureMode = try c.decodeIfPresent(DiffuseGeneratorArchitectureMode.self, forKey: .architectureMode)
            ?? d.architectureMode
        flowVersion = try c.decodeIfPresent(DiffuseGeneratorFlowVersion.self, forKey: .flowVersion)
            ?? d.flowVersion
        targetMode = try c.decodeIfPresent(DiffuseGeneratorTargetMode.self, forKey: .targetMode)
            ?? d.targetMode
        imageSize = try c.decodeIfPresent(Int.self, forKey: .imageSize)
            ?? legacy.decodeIfPresent(Int.self, forKey: .cropSize)
            ?? d.imageSize
        sourceResolutionLevels = try c.decodeIfPresent(Int.self, forKey: .sourceResolutionLevels)
            ?? d.sourceResolutionLevels
        if let crops = try c.decodeIfPresent(Int.self, forKey: .cropsPerHighResImage) {
            cropsPerHighResImage = crops
        } else if let samples = try legacy.decodeIfPresent(Int.self, forKey: .samplesPerMaterial) {
            cropsPerHighResImage = min(16, max(1, samples))
        } else {
            cropsPerHighResImage = d.cropsPerHighResImage
        }
        visitsPerResolution = try c.decodeIfPresent([String: Int].self, forKey: .visitsPerResolution) ?? [:]
        epochs = try c.decodeIfPresent(Int.self, forKey: .epochs) ?? d.epochs
        refinerEpochs = try c.decodeIfPresent(Int.self, forKey: .refinerEpochs) ?? d.refinerEpochs
        batchSize = try c.decodeIfPresent(Int.self, forKey: .batchSize) ?? d.batchSize
        gradientAccumulationSteps = try c.decodeIfPresent(Int.self, forKey: .gradientAccumulationSteps) ?? d.gradientAccumulationSteps
        width = try c.decodeIfPresent(Int.self, forKey: .width) ?? d.width
        refinerWidth = try c.decodeIfPresent(Int.self, forKey: .refinerWidth) ?? d.refinerWidth
        blocks = try c.decodeIfPresent(Int.self, forKey: .blocks) ?? d.blocks
        optimizer = try c.decodeIfPresent(TrainingOptimizer.self, forKey: .optimizer) ?? d.optimizer
        learningRate = try c.decodeIfPresent(Double.self, forKey: .learningRate) ?? d.learningRate
        weightDecay = try c.decodeIfPresent(Double.self, forKey: .weightDecay) ?? d.weightDecay
        excludeNormAndBiasFromWeightDecay = try c.decodeIfPresent(Bool.self, forKey: .excludeNormAndBiasFromWeightDecay) ?? d.excludeNormAndBiasFromWeightDecay
        beta1 = try c.decodeIfPresent(Double.self, forKey: .beta1) ?? d.beta1
        beta2 = try c.decodeIfPresent(Double.self, forKey: .beta2) ?? (optimizer == .lion ? 0.99 : d.beta2)
        momentum = try c.decodeIfPresent(Double.self, forKey: .momentum) ?? d.momentum
        gradientClipPolicy = try c.decodeIfPresent(TrainingGradientClipping.self, forKey: .gradientClipPolicy) ?? d.gradientClipPolicy
        gradientClipNorm = try c.decodeIfPresent(Double.self, forKey: .gradientClipNorm) ?? d.gradientClipNorm
        gradientClipWarmupStartNorm = try c.decodeIfPresent(Double.self, forKey: .gradientClipWarmupStartNorm) ?? d.gradientClipWarmupStartNorm
        gradientClipWarmupUpdates = try c.decodeIfPresent(Int.self, forKey: .gradientClipWarmupUpdates) ?? d.gradientClipWarmupUpdates
        learningRateSchedule = try c.decodeIfPresent(TrainingLearningRateSchedule.self, forKey: .learningRateSchedule) ?? d.learningRateSchedule
        warmupEpochs = try c.decodeIfPresent(Int.self, forKey: .warmupEpochs) ?? d.warmupEpochs
        warmupUpdates = try c.decodeIfPresent(Int.self, forKey: .warmupUpdates) ?? d.warmupUpdates
        minimumLearningRateRatio = try c.decodeIfPresent(Double.self, forKey: .minimumLearningRateRatio) ?? d.minimumLearningRateRatio
        shuffleEachEpoch = try c.decodeIfPresent(Bool.self, forKey: .shuffleEachEpoch) ?? d.shuffleEachEpoch
        flipCrops = try c.decodeIfPresent(Bool.self, forKey: .flipCrops)
            ?? legacy.decodeIfPresent(Bool.self, forKey: .flipHorizontal)
            ?? d.flipCrops
        circularRoll = try c.decodeIfPresent(Bool.self, forKey: .circularRoll) ?? d.circularRoll
        augmentationRefresh = try c.decodeIfPresent(TrainingRefresh.self, forKey: .augmentationRefresh) ?? d.augmentationRefresh
        device = try c.decodeIfPresent(TrainingDevice.self, forKey: .device) ?? d.device
        checkpointEveryEpochs = try c.decodeIfPresent(Int.self, forKey: .checkpointEveryEpochs) ?? d.checkpointEveryEpochs
        useEMA = try c.decodeIfPresent(Bool.self, forKey: .useEMA) ?? d.useEMA
        emaDecay = try c.decodeIfPresent(Double.self, forKey: .emaDecay) ?? d.emaDecay
        exportEMAWeights = try c.decodeIfPresent(Bool.self, forKey: .exportEMAWeights) ?? d.exportEMAWeights
        exportLinearEXR = try c.decodeIfPresent(Bool.self, forKey: .exportLinearEXR) ?? d.exportLinearEXR
        cacheImagesInMemory = try c.decodeIfPresent(Bool.self, forKey: .cacheImagesInMemory) ?? d.cacheImagesInMemory
        imageCacheLimitMB = try c.decodeIfPresent(Int.self, forKey: .imageCacheLimitMB) ?? d.imageCacheLimitMB
        seed = try c.decodeIfPresent(Int.self, forKey: .seed) ?? d.seed
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(architectureMode, forKey: .architectureMode)
        try c.encode(flowVersion, forKey: .flowVersion)
        try c.encode(targetMode, forKey: .targetMode)
        try c.encode(imageSize, forKey: .imageSize)
        try c.encode(sourceResolutionLevels, forKey: .sourceResolutionLevels)
        try c.encode(cropsPerHighResImage, forKey: .cropsPerHighResImage)
        try c.encode(visitsPerResolution, forKey: .visitsPerResolution)
        try c.encode(epochs, forKey: .epochs)
        try c.encode(refinerEpochs, forKey: .refinerEpochs)
        try c.encode(batchSize, forKey: .batchSize)
        try c.encode(gradientAccumulationSteps, forKey: .gradientAccumulationSteps)
        try c.encode(width, forKey: .width)
        try c.encode(refinerWidth, forKey: .refinerWidth)
        try c.encode(blocks, forKey: .blocks)
        try c.encode(optimizer, forKey: .optimizer)
        try c.encode(learningRate, forKey: .learningRate)
        try c.encode(weightDecay, forKey: .weightDecay)
        try c.encode(excludeNormAndBiasFromWeightDecay, forKey: .excludeNormAndBiasFromWeightDecay)
        try c.encode(beta1, forKey: .beta1)
        try c.encode(beta2, forKey: .beta2)
        try c.encode(momentum, forKey: .momentum)
        try c.encode(gradientClipPolicy, forKey: .gradientClipPolicy)
        try c.encode(gradientClipNorm, forKey: .gradientClipNorm)
        try c.encode(gradientClipWarmupStartNorm, forKey: .gradientClipWarmupStartNorm)
        try c.encode(gradientClipWarmupUpdates, forKey: .gradientClipWarmupUpdates)
        try c.encode(learningRateSchedule, forKey: .learningRateSchedule)
        try c.encode(warmupEpochs, forKey: .warmupEpochs)
        try c.encode(warmupUpdates, forKey: .warmupUpdates)
        try c.encode(minimumLearningRateRatio, forKey: .minimumLearningRateRatio)
        try c.encode(shuffleEachEpoch, forKey: .shuffleEachEpoch)
        try c.encode(flipCrops, forKey: .flipCrops)
        try c.encode(circularRoll, forKey: .circularRoll)
        try c.encode(augmentationRefresh, forKey: .augmentationRefresh)
        try c.encode(device, forKey: .device)
        try c.encode(checkpointEveryEpochs, forKey: .checkpointEveryEpochs)
        try c.encode(useEMA, forKey: .useEMA)
        try c.encode(emaDecay, forKey: .emaDecay)
        try c.encode(exportEMAWeights, forKey: .exportEMAWeights)
        try c.encode(exportLinearEXR, forKey: .exportLinearEXR)
        try c.encode(cacheImagesInMemory, forKey: .cacheImagesInMemory)
        try c.encode(imageCacheLimitMB, forKey: .imageCacheLimitMB)
        try c.encode(seed, forKey: .seed)
    }

    public var validationIssue: String? {
        switch architectureMode {
        case .legacyCompact:
            if targetMode != .diffuseOnly {
                return "Legacy Flow v1 (Compact NAF) supports Diffuse only (RGB). Choose Single-step or Cascaded Flow v2 for Joint PBR."
            }
            if !(32...8192).contains(imageSize) || imageSize % 8 != 0 {
                return "Training dimensions must be between 32 and 8,192 pixels and multiples of 8."
            }
            if !(8...256).contains(width) || blocks != 1 {
                return "Channels must be 8–256 for Legacy Flow v1 (Compact NAF)."
            }
        case .singleStep:
            if !(64...8192).contains(imageSize) || imageSize % 64 != 0 {
                return "Training dimensions must be between 64 and 8,192 pixels and multiples of 64 for Single-step Flow v2."
            }
            if !(8...256).contains(width) || !width.isMultiple(of: 8) || blocks != 1 {
                return "Channels must be 8–256 as a multiple of 8 for Flow U-Net v2."
            }
        case .cascaded:
            if !(128...8192).contains(imageSize) || imageSize % 64 != 0 {
                return "Training dimensions must be between 128 and 8,192 pixels and multiples of 64 for Cascaded Flow v2."
            }
            if !(8...256).contains(width) || !width.isMultiple(of: 8) || blocks != 1 {
                return "Base channels must be 8–256 as a multiple of 8 for Flow U-Net v2."
            }
            if !(8...256).contains(refinerWidth) || !refinerWidth.isMultiple(of: 8) {
                return "Refiner channels must be 8–256 as a multiple of 8 for Flow U-Net v2."
            }
            if !(1...100_000).contains(refinerEpochs) {
                return "Refiner epochs must be between 1 and 100,000."
            }
        }
        if !(0...5).contains(sourceResolutionLevels) {
            return "Source resolution levels must be one to five, or all available."
        }
        if !(1...16).contains(cropsPerHighResImage) {
            return "Crops per larger image must be between 1 and 16."
        }
        if visitsPerResolution.values.contains(where: { !(0...64).contains($0) }) {
            return "Visits per epoch for each resolution must be between 0 and 64."
        }
        if !(1...100_000).contains(epochs) {
            return "Epochs must be between 1 and 100,000."
        }
        if !(1...64).contains(batchSize) {
            return "Batch size must be between 1 and 64."
        }
        if !(1...1024).contains(gradientAccumulationSteps) {
            return "Gradient accumulation must be between 1 and 1,024 batches."
        }
        if !learningRate.isFinite || !(0 < learningRate && learningRate <= 1) {
            return "Learning rate must be greater than zero and at most one."
        }
        if gradientClipPolicy != .off {
            if !gradientClipNorm.isFinite || !(0...1000).contains(gradientClipNorm) {
                return "Gradient clipping must be between zero and 1,000. Zero disables clipping."
            }
            if gradientClipPolicy == .warmup && gradientClipNorm > 0 {
                if !gradientClipWarmupStartNorm.isFinite || gradientClipWarmupStartNorm <= 0 || gradientClipWarmupStartNorm > gradientClipNorm {
                    return "Initial gradient norm must be positive and at most the final maximum norm."
                }
                if !(1...1_000_000).contains(gradientClipWarmupUpdates) {
                    return "Clipping warmup must use one to 1,000,000 optimizer updates."
                }
            }
        }
        if !weightDecay.isFinite || !(0...10).contains(weightDecay) {
            return "Weight decay must be between zero and 10."
        }
        if !beta1.isFinite || !beta2.isFinite || !momentum.isFinite {
            return "Optimizer coefficients must be finite numbers."
        }
        if optimizer != .sgd && (!(0..<1).contains(beta1) || !(0..<1).contains(beta2)) {
            return "Optimizer betas must be between zero and one, excluding one."
        }
        if optimizer == .sgd && !(0...1).contains(momentum) {
            return "Momentum must be between zero and one."
        }
        if warmupEpochs < 0 || warmupEpochs >= epochs {
            return "Warmup must be shorter than the training run. Zero disables warmup."
        }
        if architectureMode == .cascaded && warmupEpochs >= refinerEpochs {
            return "Warmup epochs must be shorter than both Base and Refiner epochs. Zero disables epoch warmup."
        }
        if !(0...1_000_000).contains(warmupUpdates) {
            return "Learning-rate warmup updates must be between 0 and 1,000,000."
        }
        if !minimumLearningRateRatio.isFinite || !(0...1).contains(minimumLearningRateRatio) {
            return "Minimum learning-rate ratio must be between zero and one."
        }
        if useEMA && (!emaDecay.isFinite || emaDecay < 0.5 || emaDecay >= 1.0) {
            return "EMA decay must be at least 0.5 and less than 1.0."
        }
        if !(1...100_000).contains(checkpointEveryEpochs) {
            return "Checkpoint frequency must be between one and 100,000 epochs."
        }
        if cacheImagesInMemory && (imageCacheLimitMB < 1 || imageCacheLimitMB > Int.max / (1024 * 1024)) {
            return "Image cache limit must be a positive number of MiB."
        }
        if !(-1...Int(Int32.max)).contains(seed) {
            return "Training seed must be -1 for a new system seed, or zero to 2,147,483,647."
        }
        return nil
    }

    var primaryArchitecture: NativeArchitecture {
        get throws { try primaryArchitecture(recordedIdentifier: nil) }
    }

    func primaryArchitecture(recordedIdentifier: String?) throws -> NativeArchitecture {
        if let issue = validationIssue { throw LoomError(issue) }
        let product: NativeModelProduct
        let defaultIdentifier: String
        switch (architectureMode, targetMode) {
        case (.legacyCompact, _):
            product = .diffuseGenerator
            defaultIdentifier = NativeArchitecture.diffuseFlowIdentifier
        case (.singleStep, .diffuseOnly):
            product = .diffuseFlowV2
            defaultIdentifier = flowVersion.baseOrSingleStepIdentifier(cascaded: false, targetMode: .diffuseOnly)
        case (.singleStep, .jointPBR):
            product = .pbrFlowV2
            defaultIdentifier = flowVersion.baseOrSingleStepIdentifier(cascaded: false, targetMode: .jointPBR)
        case (.cascaded, .diffuseOnly):
            product = .diffuseFlowV2
            defaultIdentifier = flowVersion.baseOrSingleStepIdentifier(cascaded: true, targetMode: .diffuseOnly)
        case (.cascaded, .jointPBR):
            product = .pbrFlowV2
            defaultIdentifier = flowVersion.baseOrSingleStepIdentifier(cascaded: true, targetMode: .jointPBR)
        }
        return try NativeArchitecture(mapKind: product.rawValue, width: width, blocks: blocks,
                                      identifier: recordedIdentifier ?? defaultIdentifier)
    }

    var refinerArchitecture: NativeArchitecture? {
        get throws { try refinerArchitecture(recordedIdentifier: nil) }
    }

    func refinerArchitecture(recordedIdentifier: String?) throws -> NativeArchitecture? {
        if let issue = validationIssue { throw LoomError(issue) }
        guard architectureMode == .cascaded else { return nil }
        let product: NativeModelProduct = targetMode == .jointPBR ? .pbrCascadeRefinerV2 : .diffuseCascadeRefinerV2
        let defaultIdentifier = flowVersion.refinerIdentifier(targetMode: targetMode)
        return try NativeArchitecture(mapKind: product.rawValue, width: refinerWidth, blocks: blocks,
                                      identifier: recordedIdentifier ?? defaultIdentifier)
    }

    static func matchingRefinerIdentifier(forBaseIdentifier baseID: String?, targetMode: DiffuseGeneratorTargetMode) -> String? {
        switch (baseID, targetMode) {
        case (NativeArchitecture.diffuseCascadeBaseV2Identifier, .diffuseOnly):
            NativeArchitecture.diffuseCascadeRefinerV2Identifier
        case (NativeArchitecture.pbrCascadeBaseV2Identifier, .jointPBR):
            NativeArchitecture.pbrCascadeRefinerV2Identifier
        case (NativeArchitecture.diffuseCascadeBaseV21Identifier, .diffuseOnly):
            NativeArchitecture.diffuseCascadeRefinerV21Identifier
        case (NativeArchitecture.pbrCascadeBaseV21Identifier, .jointPBR):
            NativeArchitecture.pbrCascadeRefinerV21Identifier
        case (NativeArchitecture.diffuseCascadeBaseV22Identifier, .diffuseOnly):
            NativeArchitecture.diffuseCascadeRefinerV22Identifier
        case (NativeArchitecture.pbrCascadeBaseV22Identifier, .jointPBR):
            NativeArchitecture.pbrCascadeRefinerV22Identifier
        case (NativeArchitecture.diffuseCascadeBaseV23Identifier, .diffuseOnly):
            NativeArchitecture.diffuseCascadeRefinerV23Identifier
        case (NativeArchitecture.pbrCascadeBaseV23Identifier, .jointPBR):
            NativeArchitecture.pbrCascadeRefinerV23Identifier
        case (NativeArchitecture.diffuseCascadeBaseV24Identifier, .diffuseOnly):
            NativeArchitecture.diffuseCascadeRefinerV24Identifier
        case (NativeArchitecture.pbrCascadeBaseV24Identifier, .jointPBR):
            NativeArchitecture.pbrCascadeRefinerV24Identifier
        default:
            nil
        }
    }

    static func matchingBaseIdentifier(forRefinerIdentifier refinerID: String?, targetMode: DiffuseGeneratorTargetMode) -> String? {
        switch (refinerID, targetMode) {
        case (NativeArchitecture.diffuseCascadeRefinerV2Identifier, .diffuseOnly):
            NativeArchitecture.diffuseCascadeBaseV2Identifier
        case (NativeArchitecture.pbrCascadeRefinerV2Identifier, .jointPBR):
            NativeArchitecture.pbrCascadeBaseV2Identifier
        case (NativeArchitecture.diffuseCascadeRefinerV21Identifier, .diffuseOnly):
            NativeArchitecture.diffuseCascadeBaseV21Identifier
        case (NativeArchitecture.pbrCascadeRefinerV21Identifier, .jointPBR):
            NativeArchitecture.pbrCascadeBaseV21Identifier
        case (NativeArchitecture.diffuseCascadeRefinerV22Identifier, .diffuseOnly):
            NativeArchitecture.diffuseCascadeBaseV22Identifier
        case (NativeArchitecture.pbrCascadeRefinerV22Identifier, .jointPBR):
            NativeArchitecture.pbrCascadeBaseV22Identifier
        case (NativeArchitecture.diffuseCascadeRefinerV23Identifier, .diffuseOnly):
            NativeArchitecture.diffuseCascadeBaseV23Identifier
        case (NativeArchitecture.pbrCascadeRefinerV23Identifier, .jointPBR):
            NativeArchitecture.pbrCascadeBaseV23Identifier
        case (NativeArchitecture.diffuseCascadeRefinerV24Identifier, .diffuseOnly):
            NativeArchitecture.diffuseCascadeBaseV24Identifier
        case (NativeArchitecture.pbrCascadeRefinerV24Identifier, .jointPBR):
            NativeArchitecture.pbrCascadeBaseV24Identifier
        default:
            nil
        }
    }

    var architecture: NativeArchitecture {
        get throws { try primaryArchitecture }
    }
}

public struct DiffuseGeneratorSample: Sendable, Equatable {
    public let folder: URL
    public let file: URL
    public let imageID: String
    public let category: String
    public let categoryID: String
    public let width: Int
    public let height: Int
    public let normalFile: URL?
    public let roughnessFile: URL?
    public let depthFile: URL?
    public let normalConvention: String?
    public let normalImageID: String?
    public let roughnessImageID: String?
    public let depthImageID: String?

    public init(folder: URL, file: URL, imageID: String, category: String, categoryID: String,
                width: Int, height: Int,
                normalFile: URL? = nil, roughnessFile: URL? = nil, depthFile: URL? = nil,
                normalConvention: String? = nil, normalImageID: String? = nil,
                roughnessImageID: String? = nil, depthImageID: String? = nil) {
        self.folder = folder
        self.file = file
        self.imageID = imageID
        self.category = category
        self.categoryID = categoryID
        self.width = width
        self.height = height
        self.normalFile = normalFile
        self.roughnessFile = roughnessFile
        self.depthFile = depthFile
        self.normalConvention = normalConvention
        self.normalImageID = normalImageID
        self.roughnessImageID = roughnessImageID
        self.depthImageID = depthImageID
    }

    public var allFiles: [URL] {
        [file, normalFile, roughnessFile, depthFile].compactMap { $0 }
    }

    fileprivate var proofEntry: (label: String, urls: [URL]) {
        ("\(imageID)|\(width)x\(height)", allFiles)
    }

    /// Check the same physical maps used to prepare the batch. A review may
    /// update notes, but a new pairing or normal convention changes the target.
    func verifyTrainingTags(jointPBR: Bool) throws {
        func read(_ url: URL?, id: String?, role: MapRole) throws -> ImageMetadata {
            guard let url, let id, let tag = try ImageMetadataStore.read(url),
                  tag.id == id, tag.role == role,
                  tag.category.map(ImageMetadataStore.categoryID) == categoryID,
                  tag.ignored != true, !(tag.excludedTrainers ?? []).contains(.diffuseGenerator) else {
                throw LoomError("A training source or tag changed. Refresh and train again.")
            }
            return tag
        }
        let diffuse = try read(file, id: imageID, role: .diffuse)
        guard jointPBR else { return }
        let normal = try read(normalFile, id: normalImageID, role: .normal)
        let roughness = try read(roughnessFile, id: roughnessImageID, role: .roughness)
        let depth = try read(depthFile, id: depthImageID, role: .depth)
        guard [normal, roughness, depth].allSatisfy({ $0.pairingKey == diffuse.pairingKey }),
              normal.normalConvention?.lowercased() != "directx" else {
            throw LoomError("The PBR pairing or normal convention changed for \(file.lastPathComponent). Refresh and train again.")
        }
    }
}

public struct DiffuseGeneratorPlan: Sendable, Equatable {
    /// All current files tagged into this category, including ignored and non-diffuse files.
    public let categoryImageCount: Int
    public let sourceMaterialCount: Int
    public let ignoredSourceImageCount: Int
    public let eligibleCount: Int
    public let eligibleMaterialCount: Int
    public let trainingCount: Int
    public var totalSampleCount: Int { trainingCount }
    public var excludedCount: Int { eligibleCount - trainingCount }
    public let trainingMaterialCount: Int
    public var unavailableMaterialCount: Int { sourceMaterialCount - trainingMaterialCount }
    /// Total distinct selected material folders.
    public var materialCount: Int { trainingMaterialCount }
    /// Total selected diffuse maps or aligned 4-map sets.
    public var sourceImageCount: Int { trainingCount }
    public var visitsPerEpoch: Int { epochTrainingVisits }
    public let epochTrainingVisits: Int
    public let trainingSampleVisits: Int
    public let batchesPerEpoch: Int
    public let totalBatches: Int
    public let optimizerStepsPerEpoch: Int
    public let totalOptimizerUpdates: Int
    public let resolutions: [TrainingResolutionPlan]
    public let training: [DiffuseGeneratorSample]
    public var samples: [DiffuseGeneratorSample] { training }

    static func visitsPerEpoch(for sample: DiffuseGeneratorSample, imageSize: Int, highResMultiplier: Int,
                               visitsPerResolution: [String: Int] = [:]) -> Int {
        TrainingSelectionMath.visitsPerEpoch(width: sample.width, height: sample.height,
                                             imageSize: imageSize, highResMultiplier: highResMultiplier,
                                             visitsPerResolution: visitsPerResolution)
    }

    public static func plan(images: [SourceImage], datasetID: String, settings: DiffuseGeneratorSettings) -> Self {
        guard !datasetID.isEmpty else {
            return DiffuseGeneratorPlan(categoryImageCount: 0, sourceMaterialCount: 0, ignoredSourceImageCount: 0,
                eligibleCount: 0, eligibleMaterialCount: 0, trainingCount: 0,
                trainingMaterialCount: 0, epochTrainingVisits: 0, trainingSampleVisits: 0,
                batchesPerEpoch: 0, totalBatches: 0, optimizerStepsPerEpoch: 0, totalOptimizerUpdates: 0,
                resolutions: [], training: [])
        }
        let categoryImages = images.filter {
            guard !$0.excludedTrainers.contains(.diffuseGenerator),
                  let cat = $0.category?.trimmingCharacters(in: .whitespacesAndNewlines), !cat.isEmpty else { return false }
            return ImageMetadataStore.categoryID(cat) == datasetID
        }
        let uniqueSources = Dictionary(grouping: categoryImages) { $0.url.standardizedFileURL }.values.compactMap(\.first)
        let sourceImageTotal = uniqueSources.count
        let sourceMaterials = Set(uniqueSources.map { $0.url.deletingLastPathComponent().standardizedFileURL }).count
        let ignoredCount = uniqueSources.filter(\.ignored).count

        let eligible: [DiffuseGeneratorSample]
        switch settings.targetMode {
        case .diffuseOnly:
            eligible = uniqueSources
                .filter { !$0.ignored && $0.role == .diffuse && $0.width >= settings.imageSize && $0.height >= settings.imageSize }
                .sorted { $0.url.path < $1.url.path }
                .map { image in
                    DiffuseGeneratorSample(folder: image.url.deletingLastPathComponent().standardizedFileURL,
                        file: image.url, imageID: image.id, category: image.category ?? "",
                        categoryID: datasetID, width: image.width, height: image.height)
                }
        case .jointPBR:
            eligible = MissingMapsQuadruple.eligible(from: uniqueSources, imageSize: settings.imageSize).map { quad in
                DiffuseGeneratorSample(folder: quad.folder, file: quad.diffuse.url, imageID: quad.diffuse.id,
                    category: quad.category, categoryID: datasetID, width: quad.width, height: quad.height,
                    normalFile: quad.normal.url, roughnessFile: quad.roughness.url, depthFile: quad.depth.url,
                    normalConvention: quad.normal.normalConvention,
                    normalImageID: quad.normal.id, roughnessImageID: quad.roughness.id, depthImageID: quad.depth.id)
            }
        }
        let eligibleMaterials = Set(eligible.map(\.folder)).count
        let selected = TrainingSelectionMath.selectSourceResolutions(items: eligible,
            levels: settings.sourceResolutionLevels, folder: \.folder, dimensions: { ($0.width, $0.height) })
            .filter {
                visitsPerEpoch(for: $0, imageSize: settings.imageSize, highResMultiplier: settings.cropsPerHighResImage,
                               visitsPerResolution: settings.visitsPerResolution) > 0
            }
        let selectedMaterials = Set(selected.map(\.folder)).count
        let trainVisits = selected.reduce(0) {
            $0 + visitsPerEpoch(for: $1, imageSize: settings.imageSize, highResMultiplier: settings.cropsPerHighResImage,
                                visitsPerResolution: settings.visitsPerResolution)
        }
        let batches = settings.batchesPerEpoch(pairCount: trainVisits)
        let steps = settings.optimizerStepsPerEpoch(pairCount: trainVisits)
        let totalEpochs = settings.totalPlannedEpochs
        let resolutionRows = TrainingSelectionMath.resolutionBreakdown(sourceImages: uniqueSources,
            eligible: eligible, training: selected, validation: [],
            imageSize: settings.imageSize, highResMultiplier: settings.cropsPerHighResImage,
            visitsPerResolution: settings.visitsPerResolution,
            dimensions: { ($0.width, $0.height) })
        return DiffuseGeneratorPlan(categoryImageCount: sourceImageTotal, sourceMaterialCount: sourceMaterials,
            ignoredSourceImageCount: ignoredCount, eligibleCount: eligible.count, eligibleMaterialCount: eligibleMaterials,
            trainingCount: selected.count, trainingMaterialCount: selectedMaterials,
            epochTrainingVisits: trainVisits,
            trainingSampleVisits: TrainingSelectionMath.plannedVisits(trainVisits, epochs: totalEpochs),
            batchesPerEpoch: batches, totalBatches: TrainingSelectionMath.plannedVisits(batches, epochs: totalEpochs),
            optimizerStepsPerEpoch: steps, totalOptimizerUpdates: TrainingSelectionMath.plannedVisits(steps, epochs: totalEpochs),
            resolutions: resolutionRows, training: selected)
    }
}

public struct DiffuseGeneratorRun: Codable, Identifiable, Sendable, Equatable {
    public let id: String
    public let projectID: String
    public let datasetID: String
    public let category: String
    public let settings: DiffuseGeneratorSettings
    public let createdAt: Date
    public let materialCount: Int
    public var sourceImageCount: Int? = nil
    public let updates: Int
    public let loss: Double
    public let weightsSHA256: String
    public let coreMLSHA256: String
    public let architecture: String
    public let product: String
    public let sampler: String
    public var requestedSeed: Int? = nil
    public var label: String? = nil
    public var lineage: TrainingLineage? = nil
    public var epochsCompleted: Int? = nil
    public var priorEpochs: Int? = nil
    public var priorUpdates: Int? = nil
    public var baseWeightsSHA256: String? = nil
    public var baseCoreMLSHA256: String? = nil
    public var baseArchitecture: String? = nil
    public var baseProduct: String? = nil
    public var architectureMode: DiffuseGeneratorArchitectureMode? = nil
    public var targetMode: DiffuseGeneratorTargetMode? = nil

    static let validProducts: Set<String> = [
        NativeModelProduct.diffuseGenerator.rawValue,
        NativeModelProduct.diffuseFlowV2.rawValue,
        NativeModelProduct.diffuseCascadeRefinerV2.rawValue,
        NativeModelProduct.pbrFlowV2.rawValue,
        NativeModelProduct.pbrCascadeRefinerV2.rawValue
    ]

    static let validArchitectures: Set<String> = [
        NativeArchitecture.diffuseFlowIdentifier,
        NativeArchitecture.diffuseFlowUNetV2Identifier,
        NativeArchitecture.diffuseCascadeBaseV2Identifier,
        NativeArchitecture.diffuseCascadeRefinerV2Identifier,
        NativeArchitecture.pbrFlowUNetV2Identifier,
        NativeArchitecture.pbrCascadeBaseV2Identifier,
        NativeArchitecture.pbrCascadeRefinerV2Identifier,
        NativeArchitecture.diffuseFlowUNetV21Identifier,
        NativeArchitecture.diffuseCascadeBaseV21Identifier,
        NativeArchitecture.diffuseCascadeRefinerV21Identifier,
        NativeArchitecture.pbrFlowUNetV21Identifier,
        NativeArchitecture.pbrCascadeBaseV21Identifier,
        NativeArchitecture.pbrCascadeRefinerV21Identifier,
        NativeArchitecture.diffuseFlowUNetV22Identifier,
        NativeArchitecture.diffuseCascadeBaseV22Identifier,
        NativeArchitecture.diffuseCascadeRefinerV22Identifier,
        NativeArchitecture.pbrFlowUNetV22Identifier,
        NativeArchitecture.pbrCascadeBaseV22Identifier,
        NativeArchitecture.pbrCascadeRefinerV22Identifier,
        NativeArchitecture.diffuseFlowUNetV23Identifier,
        NativeArchitecture.diffuseCascadeBaseV23Identifier,
        NativeArchitecture.diffuseCascadeRefinerV23Identifier,
        NativeArchitecture.pbrFlowUNetV23Identifier,
        NativeArchitecture.pbrCascadeBaseV23Identifier,
        NativeArchitecture.pbrCascadeRefinerV23Identifier,
        NativeArchitecture.diffuseFlowUNetV24Identifier,
        NativeArchitecture.diffuseCascadeBaseV24Identifier,
        NativeArchitecture.diffuseCascadeRefinerV24Identifier,
        NativeArchitecture.pbrFlowUNetV24Identifier,
        NativeArchitecture.pbrCascadeBaseV24Identifier,
        NativeArchitecture.pbrCascadeRefinerV24Identifier
    ]

    static let validSamplers: Set<String> = [
        DiffuseFlow.identifier,
        DiffuseFlowV2.identifier,
        DiffuseFlowV2.v21Identifier,
        DiffuseFlowV2.v22Identifier,
        DiffuseFlowV2.v23Identifier,
        DiffuseFlowV2.v24Identifier
    ]

    public var resolvedArchitectureMode: DiffuseGeneratorArchitectureMode {
        if let architectureMode { return architectureMode }
        if architecture == NativeArchitecture.diffuseFlowIdentifier { return .legacyCompact }
        if architecture == NativeArchitecture.diffuseCascadeRefinerV2Identifier
            || architecture == NativeArchitecture.diffuseCascadeRefinerV21Identifier
            || architecture == NativeArchitecture.diffuseCascadeRefinerV22Identifier
            || architecture == NativeArchitecture.diffuseCascadeRefinerV23Identifier
            || architecture == NativeArchitecture.diffuseCascadeRefinerV24Identifier
            || architecture == NativeArchitecture.pbrCascadeRefinerV2Identifier
            || architecture == NativeArchitecture.pbrCascadeRefinerV21Identifier
            || architecture == NativeArchitecture.pbrCascadeRefinerV22Identifier
            || architecture == NativeArchitecture.pbrCascadeRefinerV23Identifier
            || architecture == NativeArchitecture.pbrCascadeRefinerV24Identifier
            || baseArchitecture != nil {
            return .cascaded
        }
        return .singleStep
    }

    public var resolvedTargetMode: DiffuseGeneratorTargetMode {
        if let targetMode { return targetMode }
        if NativeModelProduct(rawValue: product)?.isPBRGenerator == true { return .jointPBR }
        return .diffuseOnly
    }

    public var normalizedSettings: DiffuseGeneratorSettings {
        var s = settings.normalized(forRecordedArchitecture: architecture)
        s.architectureMode = resolvedArchitectureMode
        s.targetMode = resolvedTargetMode
        return s
    }

    public static func saved(in project: ProjectSnapshot) -> [Self] {
        let folder = project.sourceURL.appendingPathComponent(".loom-factory/diffuse-generators")
        let entries = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
        return entries.compactMap { entry -> Self? in
            guard let run = try? load(from: entry, projectID: project.projectID) else { return nil }
            return run
        }.sorted { $0.createdAt > $1.createdAt }
    }

    static func load(from folder: URL, projectID: String) throws -> Self {
        let file = folder.appendingPathComponent("generator.json")
        try ManagedArtifactFiles.regularUnlinked(file)
        var run = try JSONDecoder().decode(Self.self, from: Data(contentsOf: file))
        let normalized = run.normalizedSettings
        guard run.id == folder.lastPathComponent, UUID(uuidString: run.id) != nil,
              run.projectID == projectID,
              validProducts.contains(run.product),
              validArchitectures.contains(run.architecture),
              validSamplers.contains(run.sampler),
              run.updates > 0, normalized.seed >= 0, normalized.validationIssue == nil,
              run.datasetID == ImageMetadataStore.categoryID(run.category) else {
            throw LoomError("Choose a compatible diffuse generator trained in this project.")
        }
        let expectedMainWidth = run.resolvedArchitectureMode == .cascaded ? normalized.refinerWidth : normalized.width
        _ = try NativeArchitecture(mapKind: run.product, width: expectedMainWidth,
                                   blocks: normalized.blocks, identifier: run.architecture)
        if run.resolvedArchitectureMode == .cascaded {
            guard let baseArch = run.baseArchitecture,
                  let baseProd = run.baseProduct,
                  let baseSHA = run.baseWeightsSHA256, !baseSHA.isEmpty,
                  let baseCoreMLSHA = run.baseCoreMLSHA256, !baseCoreMLSHA.isEmpty else {
                throw LoomError("The cascaded generator is missing its Stage 1 base model contract.")
            }
            _ = try NativeArchitecture(mapKind: baseProd, width: normalized.width,
                                       blocks: normalized.blocks, identifier: baseArch)
        }
        run = DiffuseGeneratorRun(
            id: run.id, projectID: run.projectID, datasetID: run.datasetID, category: run.category,
            settings: normalized, createdAt: run.createdAt, materialCount: run.materialCount,
            sourceImageCount: run.sourceImageCount, updates: run.updates, loss: run.loss,
            weightsSHA256: run.weightsSHA256, coreMLSHA256: run.coreMLSHA256,
            architecture: run.architecture, product: run.product, sampler: run.sampler,
            requestedSeed: run.requestedSeed, label: run.label, lineage: run.lineage,
            epochsCompleted: run.epochsCompleted, priorEpochs: run.priorEpochs, priorUpdates: run.priorUpdates,
            baseWeightsSHA256: run.baseWeightsSHA256, baseCoreMLSHA256: run.baseCoreMLSHA256,
            baseArchitecture: run.baseArchitecture, baseProduct: run.baseProduct,
            architectureMode: run.architectureMode, targetMode: run.targetMode
        )
        return run
    }
}

public struct DiffuseGeneratorVersion: Identifiable, Sendable, Equatable {
    public let id: String
    public let directory: URL
    public let datasetID: String
    public let category: String
    public let status: String
    public let createdAt: Date
    public let label: String
    public let notes: String
    public let settings: DiffuseGeneratorSettings
    public let requestedSeed: Int?
    public let materialCount: Int
    public let sourceImageCount: Int?
    public let inheritedEpochs: Int
    public let inheritedUpdates: Int
    public let epochsCompleted: Int
    public let updatesCompleted: Int
    public let loss: Double?
    public let run: DiffuseGeneratorRun?
    public let checkpoint: ExperimentalCheckpointRevision?
    public let checkpointVersions: [ExperimentalCheckpointRevision]
    public let history: [ExperimentalEpochMetric]
    public let lineage: TrainingLineage?

    public var totalEpochsCompleted: Int { epochsCompleted + inheritedEpochs }
    public var totalUpdatesCompleted: Int {
        max(run?.updates ?? 0, checkpoint?.totalUpdatesCompleted ?? (updatesCompleted + inheritedUpdates))
    }
    public var canGenerate: Bool { run != nil || checkpoint != nil }
    public var canContinueCheckpoint: Bool { checkpoint != nil }
    public var canContinueModel: Bool { run != nil }

    public static func saved(in project: ProjectSnapshot, activeRunID: String? = nil) -> [Self] {
        saved(projectFolder: project.sourceURL.appendingPathComponent(".loom-factory", isDirectory: true),
              projectID: project.projectID, activeRunID: activeRunID)
    }

    static func saved(projectFolder: URL, projectID: String, activeRunID: String? = nil) -> [Self] {
        let folder = ExperimentalRunFiles.root(projectFolder: projectFolder, subdirectory: ExperimentalRunFiles.diffuseSubdirectory)
        guard FileManager.default.fileExists(atPath: folder.path),
              let entries = try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil) else {
            return []
        }
        let displayMetadata = (try? ExperimentalRunFiles.loadDisplayMetadata(
            projectFolder: projectFolder, subdirectory: ExperimentalRunFiles.diffuseSubdirectory, projectID: projectID
        )) ?? ExperimentalDisplayMetadata(projectID: projectID)

        return entries.compactMap { entry -> Self? in
            guard (try? ExperimentalRunFiles.ownedRun(entry, projectFolder: projectFolder,
                                                      subdirectory: ExperimentalRunFiles.diffuseSubdirectory)) != nil,
                  UUID(uuidString: entry.lastPathComponent) != nil else { return nil }
            let runID = entry.lastPathComponent
            let run = try? DiffuseGeneratorRun.load(from: entry, projectID: projectID)
            let checkpointVersions = ExperimentalRunFiles.loadCheckpointRevisions(
                in: entry, projectID: projectID,
                expectedProducts: DiffuseGeneratorRun.validProducts,
                expectedArchitectures: DiffuseGeneratorRun.validArchitectures
            )
            let latestCheckpoint = checkpointVersions.first
            let runMeta = ExperimentalRunFiles.loadRunMetadata(
                DiffuseGeneratorSettings.self, in: entry, projectID: projectID,
                expectedProducts: DiffuseGeneratorRun.validProducts
            )
            guard run != nil || latestCheckpoint != nil || runMeta != nil else { return nil }

            let latestCheckpointJSON = try? ExperimentalRunFiles.checkpointDescriptor(
                in: entry, projectID: projectID,
                expectedProducts: DiffuseGeneratorRun.validProducts,
                expectedArchitectures: DiffuseGeneratorRun.validArchitectures
            )
            let progressJSON = TrainingRunFiles.optionalJSON(entry.appendingPathComponent("progress.json"))
            let requestJSON = TrainingRunFiles.optionalJSON(entry.appendingPathComponent("request.json"))
            let settingsFile = ExperimentalRunFiles.decodeSettings(
                DiffuseGeneratorSettings.self,
                from: (try? Data(contentsOf: entry.appendingPathComponent("settings.json")))
                    .flatMap { try? JSONSerialization.jsonObject(with: $0) }
            )
            let recordedArchitecture = run?.architecture
                ?? latestCheckpointJSON?["architecture"] as? String
                ?? requestJSON?["architecture"] as? String
                ?? (runMeta?.product == NativeModelProduct.diffuseGenerator.rawValue ? NativeArchitecture.diffuseFlowIdentifier : nil)
            guard let rawSettings = run?.settings
                ?? ExperimentalRunFiles.decodeSettings(DiffuseGeneratorSettings.self, from: latestCheckpointJSON?["settings"])
                ?? runMeta?.settings
                ?? settingsFile else { return nil }
            let resolvedSettings = rawSettings.normalized(forRecordedArchitecture: recordedArchitecture)

            let datasetID = run?.datasetID ?? latestCheckpointJSON?["dataset_id"] as? String ?? runMeta?.datasetID ?? requestJSON?["dataset_id"] as? String
            let category = run?.category ?? latestCheckpointJSON?["dataset_name"] as? String ?? runMeta?.category ?? requestJSON?["display_name"] as? String
            guard let datasetID, let category,
                  datasetID == ImageMetadataStore.categoryID(category) else { return nil }

            let combined = ExperimentalRunFiles.combineHistory(progress: progressJSON, checkpoint: latestCheckpointJSON, runDetails: nil)
            let inheritedEpochs = run?.priorEpochs ?? combined.priorEpochs
            let inheritedUpdates = run?.priorUpdates ?? combined.priorUpdates
            let localEpochs = run?.epochsCompleted ?? latestCheckpoint?.epochsCompleted ?? combined.rows.filter { $0.epoch > inheritedEpochs }.count
            let localUpdates = progressJSON?["updates"] as? Int
                ?? latestCheckpoint?.updatesCompleted
                ?? max(0, (run?.updates ?? 0) - inheritedUpdates)
            let recordedStatus = run != nil
                ? "completed"
                : (progressJSON?["status"] as? String ?? latestCheckpoint?.status ?? runMeta?.status ?? "interrupted")
            let status = ["running", "training"].contains(recordedStatus) && activeRunID != runID
                ? "inactive in this window" : recordedStatus
            let createdAt = run?.createdAt
                ?? runMeta?.createdAt
                ?? latestCheckpoint?.savedAt
                ?? (try? entry.resourceValues(forKeys: [.creationDateKey]).creationDate)
                ?? .distantPast
            let display = displayMetadata.versions.first { $0.runID == runID }
            let defaultLabel = run?.label ?? runMeta?.label ?? (requestJSON?["run_label"] as? String ?? "")
            let lineage = run?.lineage ?? runMeta?.lineage
            let requestedSeed = run?.requestedSeed
                ?? runMeta?.requestedSeed
                ?? (latestCheckpointJSON?["requested_seed"] as? Int)
                ?? (requestJSON?["requested_seed"] as? Int)
            let materialCount = run?.materialCount
                ?? (latestCheckpointJSON?["material_count"] as? Int)
                ?? (requestJSON?["material_count"] as? Int)
                ?? 0
            let sourceImageCount = run?.sourceImageCount
                ?? (latestCheckpointJSON?["source_image_count"] as? Int)
                ?? (requestJSON?["source_image_count"] as? Int)
            let loss = run?.loss ?? latestCheckpoint?.loss ?? combined.rows.last?.loss

            return DiffuseGeneratorVersion(
                id: runID,
                directory: entry,
                datasetID: datasetID,
                category: category,
                status: status,
                createdAt: createdAt,
                label: display?.name ?? defaultLabel,
                notes: display?.notes ?? "",
                settings: resolvedSettings,
                requestedSeed: requestedSeed,
                materialCount: materialCount,
                sourceImageCount: sourceImageCount,
                inheritedEpochs: inheritedEpochs,
                inheritedUpdates: inheritedUpdates,
                epochsCompleted: localEpochs,
                updatesCompleted: localUpdates,
                loss: loss,
                run: run,
                checkpoint: latestCheckpoint,
                checkpointVersions: checkpointVersions,
                history: combined.rows,
                lineage: lineage
            )
        }.sorted { $0.createdAt > $1.createdAt }
    }
}

public struct DiffuseGenerationResult: Sendable, Equatable {
    public let runID: String
    public let outputDirectory: URL
    public let diffusePNG: URL
    public let diffuseLinearEXR: URL?
    public let normalEXR: URL?
    public let normalPreviewPNG: URL?
    public let roughnessEXR: URL?
    public let roughnessPreviewPNG: URL?
    public let heightEXR: URL?
    public let heightPreviewPNG: URL?
    public let width: Int
    public let height: Int
    public let seed: Int
    public let isBaseStagePreview: Bool
}

/// Legacy rectified flow matching on Compact NAF v2.1 U-Net (kept intact for v1 compatibility).
enum DiffuseFlow {
    static let identifier = "rectified-flow-heun-v1"

    static func gaussianNoise(count: Int, random: inout FactoryRandom) -> [Float] {
        var result = [Float](repeating: 0, count: count)
        var i = 0
        while i < count {
            let u1 = max(1e-7, Float(random.next() >> 40) / 16_777_216)
            let u2 = Float(random.next() >> 40) / 16_777_216
            let radius = sqrt(-2 * log(u1))
            let angle = 2 * Float.pi * u2
            result[i] = radius * cos(angle)
            if i + 1 < count { result[i + 1] = radius * sin(angle) }
            i += 2
        }
        return result
    }

    static func logitNormalTime(random: inout FactoryRandom) -> Float {
        let u1 = max(1e-7, Float(random.next() >> 40) / 16_777_216)
        let u2 = Float(random.next() >> 40) / 16_777_216
        let z = sqrt(-2 * log(u1)) * cos(2 * Float.pi * u2)
        return max(0.001, min(0.999, 1 / (1 + exp(-z))))
    }

    static func trainingPair(_ sample: DiffuseGeneratorSample, crop: NativeCropTransform, cache: NativeImageCache,
                             random: inout FactoryRandom, cancellation: NativeCancellation) throws -> ([Float], [Float]) {
        let pureCrop = NativeCropTransform(x: crop.x, y: crop.y, size: crop.size)
        let image = try NativeImages.readRGBCrop(from: sample.file, crop: pureCrop, imageCache: cache, cancellation: cancellation)
        let side = crop.size
        let area = side * side
        let time = logitNormalTime(random: &random)
        let noise = gaussianNoise(count: 3 * area, random: &random)
        var input = [Float](repeating: time, count: 4 * area)
        var target = [Float](repeating: 0, count: 3 * area)
        for y in 0..<side {
            let srcY = crop.verticalFlip ? (side - 1 - y) : y
            for x in 0..<side {
                let srcX = crop.horizontalFlip ? (side - 1 - x) : x
                let srcPixel = srcY * side + srcX
                let dstPixel = y * side + x
                for channel in 0..<3 {
                    let offset = channel * area + dstPixel
                    let clean = image.values[srcPixel * 3 + channel] * 2 - 1
                    let x0 = noise[offset]
                    input[offset] = x0 + time * (clean - x0)
                    target[offset] = clean - x0
                }
            }
        }
        return (input, target)
    }

    static func generate(session: NativeTrainingSession, seed: Int, side: Int, steps: Int,
                         cancellation: NativeCancellation, progress: @Sendable (TrainingEvent) -> Void) throws -> [Float] {
        var random = FactoryRandom(seed: UInt64(seed))
        let area = side * side
        var x = gaussianNoise(count: 3 * area, random: &random)
        var input = [Float](repeating: 0, count: 4 * area)
        for i in 0..<steps {
            try cancellation.check()
            let t0 = Float(i) / Float(steps)
            let t1 = Float(i + 1) / Float(steps)
            let dt = t1 - t0
            for pixel in 0..<(3 * area) { input[pixel] = x[pixel] }
            for pixel in (3 * area)..<(4 * area) { input[pixel] = t0 }
            let v0 = try session.predict(input: input, batchSize: 1, height: side, width: side)
            guard v0.allSatisfy(\.isFinite) else { throw LoomError("Diffuse generation produced a non-finite velocity.") }
            var xEuler = [Float](repeating: 0, count: 3 * area)
            for pixel in 0..<(3 * area) { xEuler[pixel] = x[pixel] + dt * v0[pixel] }
            if i + 1 < steps {
                for pixel in 0..<(3 * area) { input[pixel] = xEuler[pixel] }
                for pixel in (3 * area)..<(4 * area) { input[pixel] = t1 }
                let v1 = try session.predict(input: input, batchSize: 1, height: side, width: side)
                guard v1.allSatisfy(\.isFinite) else { throw LoomError("Diffuse generation produced a non-finite velocity.") }
                for pixel in 0..<(3 * area) { x[pixel] += 0.5 * dt * (v0[pixel] + v1[pixel]) }
            } else {
                x = xEuler
            }
            progress(.init(type: "step", message: "Generating diffuse · step \(i + 1) of \(steps)",
                           progress: Double(i + 1) / Double(steps), update: i + 1, totalUpdates: steps))
        }
        return x.map { min(1, max(0, 0.5 * ($0 + 1))) }
    }
}

/// Flow U-Net v2 rectified-flow matching engine: resolution-shifted time,
/// stratified batch timestep scheduling, toroidal circular roll, exact 4x
/// box-average downsampling + circular bilinear upsampling, and sRGB EOTF.
enum DiffuseFlowV2 {
    static let identifier = "rectified-flow-heun-v2"
    static let v21Identifier = "rectified-flow-heun-v2.1"
    static let v22Identifier = "rectified-flow-heun-v2.2"
    static let v23Identifier = "rectified-flow-heun-v2.3"
    static let v24Identifier = "rectified-flow-heun-v2.4"

    enum ScheduleVersion: Sendable, Equatable {
        case v2
        case v21
        case v22
        case v23
        case v24
    }

    static func scheduleVersion(for architecture: NativeArchitecture) -> ScheduleVersion {
        if architecture.isFlowV24 { return .v24 }
        if architecture.isFlowV23 { return .v23 }
        if architecture.isFlowV22 { return .v22 }
        if architecture.isFlowV21 { return .v21 }
        return .v2
    }

    static func samplerIdentifier(for architecture: NativeArchitecture) -> String {
        if architecture.isFlowV24 { return v24Identifier }
        if architecture.isFlowV23 { return v23Identifier }
        if architecture.isFlowV22 { return v22Identifier }
        if architecture.isFlowV21 { return v21Identifier }
        if architecture.isFlowV2 { return identifier }
        return DiffuseFlow.identifier
    }

    static func shiftAlpha(side: Int, isRefiner: Bool, isCascadeBase: Bool = false, version: ScheduleVersion = .v2) -> Float {
        switch version {
        case .v2:
            if isRefiner {
                return Float(max(1.0, min(3.0, Double(side) / 512.0)))
            }
            return Float(max(1.0, min(6.0, 3.0 * sqrt(Double(side) / 256.0))))
        case .v21:
            if isRefiner {
                return Float(max(1.0, min(2.5, Double(side) / 512.0)))
            }
            if isCascadeBase {
                return Float(max(1.0, min(3.0, 2.5 * sqrt(Double(side) / 256.0))))
            }
            return Float(max(1.0, min(3.5, 3.0 * sqrt(Double(side) / 1024.0))))
        case .v22:
            if isRefiner {
                return Float(max(1.0, min(2.0, 1.5 * sqrt(Double(side) / 1024.0))))
            }
            if isCascadeBase {
                return Float(max(1.0, min(2.0, 1.5 * sqrt(Double(side) / 256.0))))
            }
            return Float(max(1.0, min(2.5, 2.0 * sqrt(Double(side) / 1024.0))))
        case .v23, .v24:
            if isRefiner {
                return Float(max(1.0, min(1.5, 1.25 * sqrt(Double(side) / 1024.0))))
            }
            if isCascadeBase {
                return Float(max(1.0, min(2.0, 1.5 * sqrt(Double(side) / 256.0))))
            }
            return Float(max(1.5, min(2.5, 2.0 * sqrt(Double(side) / 1024.0))))
        }
    }

    static func shiftedTime(u: Float, alpha: Float) -> Float {
        let clamped = max(0, min(1, u))
        return clamped / (clamped + alpha * (1 - clamped))
    }

    /// Acklam's rational approximation to the standard normal inverse CDF (max error ~5e-9).
    static func inverseNormalCDF(_ p: Double) -> Double {
        let a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
                 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
        let b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
                 6.680131188771972e+01, -1.328068155288572e+01]
        let c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                 -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
        let d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
        let pLow = 0.02425
        let pHigh = 1.0 - pLow
        let prob = max(1e-12, min(1.0 - 1e-12, p))
        if prob < pLow {
            let q = sqrt(-2.0 * log(prob))
            let num = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
            let den = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
            return num / den
        }
        if prob <= pHigh {
            let q = prob - 0.5
            let r = q * q
            let num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
            let den = ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
            return num / den
        }
        let q = sqrt(-2.0 * log(1.0 - prob))
        let num = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        let den = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        return -(num / den)
    }

    /// Tail-balanced Flow v2.3 timestep mapping: allocates 10% linearly to
    /// low-SNR layout inception `[0.001, 0.15]`, 80% to resolution-shifted
    /// logit-normal, and 10% linearly to high-SNR crisp sharpening `[0.85, maxTime]`.
    static func tailBalancedShiftedTime(fraction: Double, alpha: Float, maxTime: Float) -> Float {
        let clampedMax = max(0.001, min(0.999, maxTime))
        let f = max(0.0, min(1.0 - 1e-12, fraction))
        if f < 0.10 {
            let local = Float(f / 0.10)
            return max(0.001, min(clampedMax, 0.001 + local * (0.15 - 0.001)))
        }
        if f >= 0.90 {
            let local = Float((f - 0.90) / 0.10)
            return max(0.001, min(clampedMax, 0.85 + local * max(0.001, clampedMax - 0.85)))
        }
        let coreP = max(1e-6, min(1.0 - 1e-6, (f - 0.10) / 0.80))
        let z = inverseNormalCDF(coreP)
        let u = max(0.001, min(0.999, Float(1.0 / (1.0 + exp(-z)))))
        return max(0.001, min(clampedMax, shiftedTime(u: u, alpha: alpha)))
    }

    static func stratifiedWindowTimes(count: Int, alpha: Float, seed: UInt64,
                                      maxTime: Float = 0.999, useLogitNormal: Bool = false,
                                      useTailBalanced: Bool = false) -> [Float] {
        guard count > 0 else { return [] }
        var rng = FactoryRandom(seed: seed ^ 0x9e3779b97f4a7c15)
        var times = [Float](repeating: 0, count: count)
        let clampedMax = max(0.001, min(0.999, maxTime))
        if useTailBalanced {
            for k in 0..<count {
                let jitter = Float(rng.next() >> 40) / 16_777_216
                let frac = (Double(k) + Double(jitter)) / Double(count)
                times[k] = tailBalancedShiftedTime(fraction: frac, alpha: alpha, maxTime: clampedMax)
            }
            times.shuffle(using: &rng)
            return times
        }
        if useLogitNormal {
            for k in 0..<count {
                let jitter = Float(rng.next() >> 40) / 16_777_216
                let p = max(1e-6, min(1.0 - 1e-6, (Double(k) + Double(jitter)) / Double(count)))
                let z = inverseNormalCDF(p)
                let u = max(0.001, min(0.999, Float(1.0 / (1.0 + exp(-z)))))
                times[k] = max(0.001, min(clampedMax, shiftedTime(u: u, alpha: alpha)))
            }
            times.shuffle(using: &rng)
            return times
        }
        let uMax: Float
        if clampedMax >= 0.999 {
            uMax = 0.999
        } else {
            uMax = min(0.999, (alpha * clampedMax) / max(1e-6, 1.0 - clampedMax + alpha * clampedMax))
        }
        let uSpan = max(0, uMax - 0.001)
        for k in 0..<count {
            let jitter = Float(rng.next() >> 40) / 16_777_216
            let frac = (Float(k) + jitter) / Float(count)
            let u = clampedMax >= 0.999
                ? max(0.001, min(0.999, frac))
                : max(0.001, min(uMax, 0.001 + frac * uSpan))
            times[k] = max(0.001, min(clampedMax, shiftedTime(u: u, alpha: alpha)))
        }
        times.shuffle(using: &rng)
        return times
    }

    static func samplingGrid(steps: Int, alpha: Float, version: ScheduleVersion, velocityDenomMin: Float = 0.05) -> [Float] {
        guard steps > 0 else { return [0, 1] }
        var grid = [Float](repeating: 0, count: steps + 1)
        grid[0] = 0
        grid[steps] = 1
        if steps > 1 {
            let tMax = max(0.001, min(0.999, 1.0 - velocityDenomMin))
            let uMax = (alpha * tMax) / max(1e-6, 1.0 - tMax + alpha * tMax)
            let rawLastU = Float(steps - 1) / Float(steps)
            let scaleToUMax = (version == .v21) && rawLastU > uMax
            for i in 1..<steps {
                let u = scaleToUMax
                    ? (Float(i) / Float(steps - 1)) * uMax
                    : Float(i) / Float(steps)
                let t = shiftedTime(u: u, alpha: alpha)
                grid[i] = (version == .v21) ? min(tMax, t) : t
            }
        }
        return grid
    }

    static func sRGBToLinear(_ value: Float) -> Float {
        let v = min(1, max(0, value))
        return v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4)
    }

    static func downsample4x(nchw: [Float], channels: Int, size: Int) -> [Float] {
        let outSize = size / 4
        let inArea = size * size
        let outArea = outSize * outSize
        var out = [Float](repeating: 0, count: channels * outArea)
        for c in 0..<channels {
            let cIn = c * inArea
            let cOut = c * outArea
            for oy in 0..<outSize {
                let sy = oy * 4
                for ox in 0..<outSize {
                    let sx = ox * 4
                    var sum: Float = 0
                    for dy in 0..<4 {
                        let rowBase = cIn + (sy + dy) * size + sx
                        sum += nchw[rowBase] + nchw[rowBase + 1] + nchw[rowBase + 2] + nchw[rowBase + 3]
                    }
                    out[cOut + oy * outSize + ox] = sum * 0.0625
                }
            }
        }
        return out
    }

    static func upsampleBilinearCircular4x(nchw: [Float], channels: Int, baseSize: Int) -> [Float] {
        let outSize = baseSize * 4
        let inArea = baseSize * baseSize
        let outArea = outSize * outSize
        var out = [Float](repeating: 0, count: channels * outArea)
        var y0Arr = [Int](repeating: 0, count: outSize)
        var y1Arr = [Int](repeating: 0, count: outSize)
        var fyArr = [Float](repeating: 0, count: outSize)
        for i in 0..<outSize {
            let src = (Float(i) + 0.5) * 0.25 - 0.5
            let i0 = Int(floor(src))
            fyArr[i] = src - Float(i0)
            let w0 = ((i0 % baseSize) + baseSize) % baseSize
            y0Arr[i] = w0
            y1Arr[i] = (w0 + 1) % baseSize
        }
        for c in 0..<channels {
            let cIn = c * inArea
            let cOut = c * outArea
            for oy in 0..<outSize {
                let y0 = y0Arr[oy], y1 = y1Arr[oy], fy = fyArr[oy]
                let row0 = cIn + y0 * baseSize
                let row1 = cIn + y1 * baseSize
                let dstRow = cOut + oy * outSize
                for ox in 0..<outSize {
                    let x0 = y0Arr[ox], x1 = y1Arr[ox], fx = fyArr[ox]
                    let v00 = nchw[row0 + x0], v01 = nchw[row0 + x1]
                    let v10 = nchw[row1 + x0], v11 = nchw[row1 + x1]
                    let top = v00 + fx * (v01 - v00)
                    let bot = v10 + fx * (v11 - v10)
                    out[dstRow + ox] = top + fy * (bot - top)
                }
            }
        }
        return out
    }

    /// Circular 3×3 binomial blur (`[1, 2, 1]/4` separable kernel) blended at
    /// `blend` in `[0, 1]` to simulate soft Stage 1 outputs for Stage 2 refiner
    /// sharpening without losing seam continuity.
    static func circularBlur3x3(nchw: [Float], channels: Int, size: Int, blend: Float) -> [Float] {
        let b = max(0, min(1, blend))
        guard size > 0, b > 0 else { return nchw }
        let area = size * size
        var out = nchw
        let inv = 1 - b
        for c in 0..<channels {
            let cBase = c * area
            for y in 0..<size {
                let ym = (y + size - 1) % size
                let yp = (y + 1) % size
                let rM = cBase + ym * size
                let r0 = cBase + y * size
                let rP = cBase + yp * size
                for x in 0..<size {
                    let xm = (x + size - 1) % size
                    let xp = (x + 1) % size
                    let corners = nchw[rM + xm] + nchw[rM + xp] + nchw[rP + xm] + nchw[rP + xp]
                    let edges = nchw[rM + x] + nchw[rP + x] + nchw[r0 + xm] + nchw[r0 + xp]
                    let center = nchw[r0 + x]
                    let blurred = 0.25 * center + 0.125 * edges + 0.0625 * corners
                    out[r0 + x] = inv * center + b * blurred
                }
            }
        }
        return out
    }

    static func loadCleanSignedCrop(_ sample: DiffuseGeneratorSample, crop: NativeCropTransform,
                                    targetMode: DiffuseGeneratorTargetMode, circularRoll: Bool,
                                    cache: NativeImageCache, rollSeed: UInt64,
                                    cancellation: NativeCancellation) throws -> [Float] {
        let side = crop.size
        let area = side * side
        var rollRng = FactoryRandom(seed: rollSeed ^ 0x517cc1b727220a95)
        let rollX = (circularRoll && sample.width == side) ? Int(rollRng.next() % UInt64(side)) : 0
        let rollY = (circularRoll && sample.height == side) ? Int(rollRng.next() % UInt64(side)) : 0

        switch targetMode {
        case .diffuseOnly:
            let pureCrop = NativeCropTransform(x: crop.x, y: crop.y, size: side)
            let image = try NativeImages.readRGBCrop(from: sample.file, crop: pureCrop, imageCache: cache, cancellation: cancellation)
            var clean = [Float](repeating: 0, count: 3 * area)
            for y in 0..<side {
                if y % 64 == 0 { try cancellation.check() }
                let rolledY = (y + rollY) % side
                let srcY = crop.verticalFlip ? (side - 1 - rolledY) : rolledY
                for x in 0..<side {
                    let rolledX = (x + rollX) % side
                    let srcX = crop.horizontalFlip ? (side - 1 - rolledX) : rolledX
                    let srcPixel = srcY * side + srcX
                    let dstPixel = y * side + x
                    for c in 0..<3 {
                        clean[c * area + dstPixel] = image.values[srcPixel * 3 + c] * 2 - 1
                    }
                }
            }
            return clean

        case .jointPBR:
            guard let normalURL = sample.normalFile,
                  let roughnessURL = sample.roughnessFile,
                  let depthURL = sample.depthFile else {
                throw LoomError("Aligned normal, roughness, and depth maps are required for Joint PBR training.")
            }
            let orientedCrop = NativeCropTransform(x: crop.x, y: crop.y, size: side,
                                                   horizontalFlip: crop.horizontalFlip, verticalFlip: crop.verticalFlip)
            let normPair = try NativeImages.pair(inputURL: sample.file, targetURL: normalURL, transform: orientedCrop,
                mapKind: "normal", normalConvention: sample.normalConvention ?? "OpenGL",
                cancellation: cancellation, imageCache: cache)
            let roughPair = try NativeImages.pair(inputURL: sample.file, targetURL: roughnessURL, transform: orientedCrop,
                mapKind: "roughness", cancellation: cancellation, imageCache: cache)
            let depthPair = try NativeImages.pair(inputURL: sample.file, targetURL: depthURL, transform: orientedCrop,
                mapKind: "depth", cancellation: cancellation, imageCache: cache)

            let diff = normPair.input.values
            let norm = normPair.target.values
            let rough = roughPair.target.values
            let depth = depthPair.target.values

            var clean = [Float](repeating: 0, count: 8 * area)
            for y in 0..<side {
                if y % 64 == 0 { try cancellation.check() }
                let srcY = (y + rollY) % side
                for x in 0..<side {
                    let srcX = (x + rollX) % side
                    let srcIdx = srcY * side + srcX
                    let dstIdx = y * side + x
                    clean[0 * area + dstIdx] = diff[0 * area + srcIdx] * 2 - 1
                    clean[1 * area + dstIdx] = diff[1 * area + srcIdx] * 2 - 1
                    clean[2 * area + dstIdx] = diff[2 * area + srcIdx] * 2 - 1
                    clean[3 * area + dstIdx] = norm[0 * area + srcIdx] * 2 - 1
                    clean[4 * area + dstIdx] = norm[1 * area + srcIdx] * 2 - 1
                    clean[5 * area + dstIdx] = norm[2 * area + srcIdx] * 2 - 1
                    clean[6 * area + dstIdx] = rough[srcIdx] * 2 - 1
                    clean[7 * area + dstIdx] = depth[srcIdx] * 2 - 1
                }
            }
            return clean
        }
    }

    static func trainingPair(_ sample: DiffuseGeneratorSample, crop: NativeCropTransform,
                             targetMode: DiffuseGeneratorTargetMode, isCascadeBase: Bool, isRefiner: Bool,
                             circularRoll: Bool, time: Float, cache: NativeImageCache,
                             random: inout FactoryRandom, cancellation: NativeCancellation,
                             blurConditioning: Bool = false) throws -> ([Float], [Float]) {
        let rollSeed = random.next()
        let fullClean = try loadCleanSignedCrop(sample, crop: crop, targetMode: targetMode, circularRoll: circularRoll,
                                                cache: cache, rollSeed: rollSeed, cancellation: cancellation)
        let channels = targetMode.dataChannels
        let fullSide = crop.size
        let outSide = isCascadeBase ? (fullSide / 4) : fullSide
        let outArea = outSide * outSide
        let clean: [Float] = isCascadeBase
            ? downsample4x(nchw: fullClean, channels: channels, size: fullSide)
            : fullClean

        let condUp: [Float]?
        if isRefiner {
            let baseSide = fullSide / 4
            var condBase = downsample4x(nchw: fullClean, channels: channels, size: fullSide)
            if blurConditioning {
                let blurProb = Float(random.next() >> 40) / 16_777_216
                if blurProb < 0.5 {
                    let blurBlend = 0.15 + 0.60 * (Float(random.next() >> 40) / 16_777_216)
                    condBase = circularBlur3x3(nchw: condBase, channels: channels, size: baseSide, blend: blurBlend)
                }
            }
            let sigma = 0.04 * (Float(random.next() >> 40) / 16_777_216)
            if sigma > 0 {
                let condEps = DiffuseFlow.gaussianNoise(count: condBase.count, random: &random)
                for idx in condBase.indices {
                    condBase[idx] = max(-1, min(1, condBase[idx] + sigma * condEps[idx]))
                }
            }
            condUp = upsampleBilinearCircular4x(nchw: condBase, channels: channels, baseSize: baseSide)
        } else {
            condUp = nil
        }

        let noise = DiffuseFlow.gaussianNoise(count: channels * outArea, random: &random)
        let inChannels = channels + (isRefiner ? channels : 0) + 1
        var input = [Float](repeating: time, count: inChannels * outArea)
        var target = [Float](repeating: 0, count: channels * outArea)
        for idx in 0..<(channels * outArea) {
            let x0 = noise[idx]
            let x1 = clean[idx]
            input[idx] = x0 + time * (x1 - x0)
            target[idx] = x1 - x0
        }
        if let condUp {
            let condStart = channels * outArea
            for idx in 0..<(channels * outArea) {
                input[condStart + idx] = condUp[idx]
            }
        }
        return (input, target)
    }

    static func generateSigned(session: NativeTrainingSession, seed: Int, side: Int, steps: Int,
                               dataChannels: Int, conditioning: [Float]?, isRefiner: Bool,
                               isCascadeBase: Bool = false, version: ScheduleVersion = .v2,
                               velocityDenomMin: Float = 0.05,
                               useEMA: Bool = false,
                               progressPrefix: String, progressRange: ClosedRange<Double> = 0...1,
                               cancellation: NativeCancellation,
                               progress: @Sendable (TrainingEvent) -> Void) throws -> [Float] {
        var random = FactoryRandom(seed: UInt64(seed))
        let area = side * side
        let condChannels = conditioning != nil ? dataChannels : 0
        if let conditioning {
            precondition(conditioning.count == dataChannels * area)
        }
        let inChannels = dataChannels + condChannels + 1
        var x = DiffuseFlow.gaussianNoise(count: dataChannels * area, random: &random)
        var input = [Float](repeating: 0, count: inChannels * area)
        if let conditioning {
            let condOffset = dataChannels * area
            for idx in 0..<(dataChannels * area) { input[condOffset + idx] = conditioning[idx] }
        }
        let timeOffset = (dataChannels + condChannels) * area
        let alpha = shiftAlpha(side: side, isRefiner: isRefiner, isCascadeBase: isCascadeBase, version: version)
        let grid = samplingGrid(steps: steps, alpha: alpha, version: version, velocityDenomMin: velocityDenomMin)
        let span = progressRange.upperBound - progressRange.lowerBound

        for i in 0..<steps {
            try cancellation.check()
            let t0 = grid[i]
            let t1 = grid[i + 1]
            let dt = t1 - t0
            for pixel in 0..<(dataChannels * area) { input[pixel] = x[pixel] }
            for pixel in timeOffset..<(timeOffset + area) { input[pixel] = t0 }
            let v0 = try session.predict(input: input, batchSize: 1, height: side, width: side, useEMA: useEMA)
            guard v0.allSatisfy(\.isFinite) else { throw LoomError("Flow v2 generation produced a non-finite velocity.") }
            var xEuler = [Float](repeating: 0, count: dataChannels * area)
            for pixel in 0..<(dataChannels * area) { xEuler[pixel] = x[pixel] + dt * v0[pixel] }
            if i + 1 < steps {
                for pixel in 0..<(dataChannels * area) { input[pixel] = xEuler[pixel] }
                for pixel in timeOffset..<(timeOffset + area) { input[pixel] = t1 }
                let v1 = try session.predict(input: input, batchSize: 1, height: side, width: side, useEMA: useEMA)
                guard v1.allSatisfy(\.isFinite) else { throw LoomError("Flow v2 generation produced a non-finite velocity.") }
                for pixel in 0..<(dataChannels * area) { x[pixel] += 0.5 * dt * (v0[pixel] + v1[pixel]) }
            } else {
                x = xEuler
            }
            let frac = progressRange.lowerBound + span * (Double(i + 1) / Double(steps))
            progress(.init(type: "step", message: "\(progressPrefix) · step \(i + 1) of \(steps)",
                           progress: frac, update: i + 1, totalUpdates: steps))
        }
        return x
    }
}

/// A checkpoint's moments, EMA and bias-correction counter belong to one network.
/// A continued cascade may already have trained refiner weights while the base
/// is still running. Keep that starting state once per run for base-stage saves.
private struct DiffuseStageState: Sendable {
    var weights: [String: NativeTensor]?
    var optimizer: [String: NativeTensor]?
    var ema: [String: NativeTensor]?
    var updates = 0

    struct PendingRefiner: Codable, Sendable {
        let weights: String
        let optimizer: String?
        let ema: String?
        let updates: Int
    }

    func savePendingRefiner(in folder: URL) throws -> PendingRefiner? {
        guard let weights else { return nil }
        func save(_ tensors: [String: NativeTensor], _ name: String) throws -> String {
            let url = folder.appendingPathComponent("initial-refiner-" + name + ".safetensors")
            try NativeWeights.write(tensors, to: url)
            return try NativeFileHash.sha256(url)
        }
        return try PendingRefiner(weights: save(weights, "weights"),
            optimizer: optimizer.map { try save($0, "optimizer") },
            ema: ema.map { try save($0, "ema") }, updates: updates)
    }

    static func pendingRefiner(from record: Any, in folder: URL, restoreOptimizer: Bool, useEMA: Bool) throws -> Self {
        let saved = try JSONDecoder().decode(PendingRefiner.self, from: JSONSerialization.data(withJSONObject: record))
        func load(_ name: String, _ hash: String) throws -> [String: NativeTensor] {
            let url = try TrainingRunFiles.containedFile("initial-refiner-" + name + ".safetensors", directory: folder)
            guard try NativeFileHash.sha256(url) == hash else {
                throw LoomError("The saved starting state for the Stage 2 refiner changed. Choose another checkpoint.")
            }
            return try NativeWeights.read(from: url)
        }
        var state = Self(weights: try load("weights", saved.weights))
        if restoreOptimizer, let hash = saved.optimizer {
            state.optimizer = try load("optimizer", hash)
            state.updates = saved.updates
            if useEMA, let ema = saved.ema { state.ema = try load("ema", ema) }
        }
        return state
    }
}

private struct DiffuseVisit: Sendable {
    let sampleIndex: Int
    let repeatIndex: Int
    let repeatsPerEpoch: Int

    func slotID(for samples: [DiffuseGeneratorSample]) -> String {
        let id = samples[sampleIndex].imageID
        return repeatsPerEpoch > 1 ? "\(id)#\(repeatIndex)" : id
    }
}

private struct DiffusePreparedBatchItem: Sendable {
    let sample: DiffuseGeneratorSample
    let crop: NativeCropTransform
    let seed: UInt64
    let stratifiedTime: Float
}

private struct DiffusePreparedBatch: Sendable {
    let input: [Float]
    let target: [Float]
    let count: Int
    let names: String
    let sampleIndices: [Int]
    let items: [DiffusePreparedBatchItem]
    let offset: Int
    let preparationSeconds: Double

    static func prepareLegacy(items: [DiffusePreparedBatchItem], sampleIndices: [Int], offset: Int, imageSize: Int,
                              cache: NativeImageCache, cancellation: NativeCancellation) throws -> Self {
        let start = ProcessInfo.processInfo.systemUptime
        let area = imageSize * imageSize
        var input = [Float](), target = [Float]()
        input.reserveCapacity(items.count * 4 * area)
        target.reserveCapacity(items.count * 3 * area)
        for item in items {
            try cancellation.check()
            var random = FactoryRandom(seed: item.seed)
            let pair = try DiffuseFlow.trainingPair(item.sample, crop: item.crop, cache: cache,
                                                    random: &random, cancellation: cancellation)
            input.append(contentsOf: pair.0)
            target.append(contentsOf: pair.1)
        }
        let names = items.map { $0.sample.folder.lastPathComponent + " / " + $0.sample.file.lastPathComponent }
            .joined(separator: ", ")
        return DiffusePreparedBatch(input: input, target: target, count: items.count,
            names: names, sampleIndices: sampleIndices, items: items, offset: offset,
            preparationSeconds: ProcessInfo.processInfo.systemUptime - start)
    }

    static func prepareFlowV2(items: [DiffusePreparedBatchItem], sampleIndices: [Int], offset: Int,
                              targetMode: DiffuseGeneratorTargetMode, isCascadeBase: Bool, isRefiner: Bool,
                              circularRoll: Bool, blurConditioning: Bool = false, targetSize: Int,
                              inputChannels: Int, outputChannels: Int,
                              cache: NativeImageCache, cancellation: NativeCancellation) throws -> Self {
        let start = ProcessInfo.processInfo.systemUptime
        let area = targetSize * targetSize
        var input = [Float](), target = [Float]()
        input.reserveCapacity(items.count * inputChannels * area)
        target.reserveCapacity(items.count * outputChannels * area)
        for item in items {
            try cancellation.check()
            var random = FactoryRandom(seed: item.seed)
            let pair = try DiffuseFlowV2.trainingPair(item.sample, crop: item.crop,
                targetMode: targetMode, isCascadeBase: isCascadeBase, isRefiner: isRefiner,
                circularRoll: circularRoll, time: item.stratifiedTime,
                cache: cache, random: &random, cancellation: cancellation,
                blurConditioning: blurConditioning)
            input.append(contentsOf: pair.0)
            target.append(contentsOf: pair.1)
        }
        let names = items.map { $0.sample.folder.lastPathComponent + " / " + $0.sample.file.lastPathComponent }
            .joined(separator: ", ")
        return DiffusePreparedBatch(input: input, target: target, count: items.count,
            names: names, sampleIndices: sampleIndices, items: items, offset: offset,
            preparationSeconds: ProcessInfo.processInfo.systemUptime - start)
    }
}

extension LoomProject {
    public func diffuseGeneratorVersions(datasetID: String? = nil) throws -> [DiffuseGeneratorVersion] {
        let versions = DiffuseGeneratorVersion.saved(projectFolder: projectFolder, projectID: document.id, activeRunID: activeTrainingRunID)
        return datasetID.map { id in versions.filter { $0.datasetID == id } } ?? versions
    }

    public func updateDiffuseGeneratorMetadata(runID: String, name: String, notes: String) throws {
        guard !operationActive || activeTrainingControl != nil || modelTestActive else {
            throw LoomError("Finish or stop the current operation before editing a saved diffuse generator.")
        }
        let cleanName = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanName.isEmpty else { throw LoomError("Give this diffuse generator or checkpoint a name.") }
        guard try diffuseGeneratorVersions().contains(where: { $0.id == runID }) else {
            throw LoomError("Choose a saved diffuse generator belonging to this source project.")
        }
        var metadata = try ExperimentalRunFiles.loadDisplayMetadata(
            projectFolder: projectFolder, subdirectory: ExperimentalRunFiles.diffuseSubdirectory, projectID: document.id
        )
        metadata.versions.removeAll { $0.runID == runID }
        metadata.versions.append(.init(runID: runID, name: cleanName, notes: notes))
        try ExperimentalRunFiles.saveDisplayMetadata(
            metadata, projectFolder: projectFolder, subdirectory: ExperimentalRunFiles.diffuseSubdirectory
        )
    }

    public func deleteAllDiffuseGeneratorRuns() throws -> TrainingRunDeletion {
        try deleteDiffuseGeneratorRuns(runIDs: diffuseGeneratorVersions().map(\.id))
    }

    public func deleteDiffuseGeneratorRuns(runIDs: [String]) throws -> TrainingRunDeletion {
        try deleteDiffuseGeneratorRuns(runIDs: runIDs, moveToTrash: { folder in
            var trashed: NSURL?
            try FileManager.default.trashItem(at: folder, resultingItemURL: &trashed)
            return trashed as URL?
        })
    }

    func deleteDiffuseGeneratorRuns(runIDs: [String], moveToTrash: @Sendable (URL) throws -> URL?) throws -> TrainingRunDeletion {
        try ExperimentalRunFiles.deleteRuns(
            runIDs: runIDs,
            projectFolder: projectFolder,
            projectID: document.id,
            subdirectory: ExperimentalRunFiles.diffuseSubdirectory,
            expectedProducts: DiffuseGeneratorRun.validProducts,
            completedFilename: "generator.json",
            operationActive: operationActive,
            hasActiveTraining: activeTraining != nil,
            processRunning: activeProcess?.isRunning == true,
            moveToTrash: moveToTrash
        )
    }

    @discardableResult
    public func exportDiffuseGeneratorCheckpoint(runID: String, checkpointID: String? = nil,
                                                 progress: @escaping @Sendable (TrainingEvent) -> Void = { _ in }) async throws -> DiffuseGeneratorRun {
        let lease = try TrainingQueueLease.requireAvailable(projectFolder: projectFolder)
        defer { withExtendedLifetime(lease) {} }
        guard !operationActive else {
            throw LoomError("Finish or stop the current project operation before exporting a saved checkpoint.")
        }
        let original = try ExperimentalRunFiles.runDirectory(
            runID, projectFolder: projectFolder, subdirectory: ExperimentalRunFiles.diffuseSubdirectory
        )
        let descriptor = try ExperimentalRunFiles.checkpointDescriptor(
            in: original, projectID: document.id,
            expectedProducts: DiffuseGeneratorRun.validProducts,
            expectedArchitectures: DiffuseGeneratorRun.validArchitectures,
            checkpointID: checkpointID
        )
        let localUpdates = descriptor["updates"] as? Int ?? 0
        let priorUpdates = descriptor["prior_updates"] as? Int ?? 0
        let totalUpdates = localUpdates + priorUpdates
        guard totalUpdates > 0 else {
            throw LoomError("This checkpoint has no completed training updates to use as a model.")
        }
        let recordedArch = descriptor["architecture"] as? String
        guard let decodedSettings = ExperimentalRunFiles.decodeSettings(DiffuseGeneratorSettings.self, from: descriptor["settings"]),
              let datasetID = descriptor["dataset_id"] as? String,
              let category = descriptor["dataset_name"] as? String,
              datasetID == ImageMetadataStore.categoryID(category) else {
            throw LoomError("This checkpoint has incomplete diffuse generator settings.")
        }
        let settings = decodedSettings.normalized(forRecordedArchitecture: recordedArch)
        let stage = descriptor["stage"] as? String
        let isCascaded = settings.architectureMode == .cascaded
        if isCascaded && stage != "refiner" {
            throw LoomError("Stage 1 base checkpoints cannot be exported as a standalone cascaded generator until Stage 2 refiner training starts. You can generate Stage 1 base previews directly from this checkpoint.")
        }

        let recordedBaseArch = descriptor["base_architecture"] as? String
        let primaryArch = try settings.primaryArchitecture(
            recordedIdentifier: isCascaded
                ? (recordedBaseArch ?? DiffuseGeneratorSettings.matchingBaseIdentifier(forRefinerIdentifier: recordedArch, targetMode: settings.targetMode))
                : recordedArch
        )
        let refinerArch = try settings.refinerArchitecture(recordedIdentifier: isCascaded ? recordedArch : nil)
        let exportedArchitecture = refinerArch ?? primaryArch
        let useEMA = settings.useEMA && settings.exportEMAWeights
        let selected = try ExperimentalRunFiles.selectWeights(from: original, descriptor: descriptor, useEMAWeights: useEMA)

        var verifiedBaseSource: (weights: URL, weightsSHA: String, coreML: URL, coreMLSHA: String)? = nil
        if isCascaded {
            guard let baseWeightsPath = descriptor["base_weights_path"] as? String,
                  let baseWeightsSHA = descriptor["base_weights_sha256"] as? String,
                  let baseCoreMLPath = descriptor["base_coreml_path"] as? String,
                  let baseCoreMLSHA = descriptor["base_coreml_sha256"] as? String else {
                throw LoomError("This cascaded checkpoint is missing its Stage 1 base model files.")
            }
            let baseWURL = try TrainingRunFiles.containedFile(baseWeightsPath, directory: original)
            let baseCURL = try TrainingRunFiles.containedFile(baseCoreMLPath, directory: original)
            guard try NativeFileHash.sha256(baseWURL) == baseWeightsSHA,
                  try NativeFileHash.sha256(baseCURL) == baseCoreMLSHA else {
                throw LoomError("The Stage 1 base model files changed before checkpoint export.")
            }
            verifiedBaseSource = (baseWURL, baseWeightsSHA, baseCURL, baseCoreMLSHA)
        }

        let cancellation = NativeCancellation()
        operationActive = true
        activeTraining = cancellation
        defer { operationActive = false; activeTraining = nil }

        let parentVersions = try diffuseGeneratorVersions(datasetID: datasetID)
        let parentLabel = parentVersions.first(where: { $0.id == runID }).flatMap {
            let clean = $0.label.trimmingCharacters(in: .whitespacesAndNewlines)
            return clean.isEmpty ? $0.category : clean
        } ?? category
        let localEpochs = descriptor["epochs_completed"] as? Int ?? 0
        let priorEpochs = descriptor["prior_epochs"] as? Int ?? 0
        let exportLabel = "\(parentLabel) · checkpoint epoch \(priorEpochs + localEpochs) · update \(totalUpdates)"

        let projectFolderURL = projectFolder
        let projectID = document.id
        let descriptorData = try JSONSerialization.data(withJSONObject: descriptor)
        let baseInfo = verifiedBaseSource
        return try await withTaskCancellationHandler {
            try Task.checkCancellation()
            return try await Task.detached(priority: .userInitiated) {
                try cancellation.check()
                let descriptor = (try? JSONSerialization.jsonObject(with: descriptorData) as? [String: Any]) ?? [:]
                let newID = UUID().uuidString.lowercased()
                let destination = ExperimentalRunFiles.root(
                    projectFolder: projectFolderURL, subdirectory: ExperimentalRunFiles.diffuseSubdirectory
                ).appendingPathComponent(newID, isDirectory: true)
                let staging = projectFolderURL.appendingPathComponent("checkpoint-exports/" + newID, isDirectory: true)
                try FileManager.default.createDirectory(at: staging, withIntermediateDirectories: true)
                defer { try? FileManager.default.removeItem(at: staging) }

                let weightsURL = staging.appendingPathComponent("weights.safetensors")
                let coreMLURL = staging.appendingPathComponent("generator.mlmodel")
                try FileManager.default.copyItem(at: selected.url, to: weightsURL)
                guard try NativeFileHash.sha256(weightsURL) == selected.sha256 else {
                    throw LoomError("The selected checkpoint weights changed before export.")
                }
                if let baseInfo {
                    try FileManager.default.copyItem(at: baseInfo.weights, to: staging.appendingPathComponent("base-weights.safetensors"))
                    try FileManager.default.copyItem(at: baseInfo.coreML, to: staging.appendingPathComponent("base.mlmodel"))
                }
                let tensors = try NativeWeights.read(from: weightsURL)
                progress(.init(type: "status", message: "Exporting diffuse generator checkpoint as a model…"))
                let exportSize = exportedArchitecture.isFlowV2 ? settings.imageSize : max(1024, settings.imageSize)
                let compiled = try NativeCoreML.export(
                    weights: tensors, architecture: exportedArchitecture,
                    imageSize: exportSize, to: coreMLURL
                )
                try? FileManager.default.removeItem(at: compiled)
                try cancellation.check()

                let weightsSHA = try NativeFileHash.sha256(weightsURL)
                let coreMLSHA = try NativeFileHash.sha256(coreMLURL)
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                try encoder.encode(settings).write(to: staging.appendingPathComponent("settings.json"), options: .atomic)

                let lineage = TrainingLineage(parentRunID: runID, source: .checkpoint, weightsSHA256: selected.sha256)
                let createdAt = Date()
                let requestedSeed = descriptor["requested_seed"] as? Int
                let runMetadata = ExperimentalRunMetadataFile(
                    projectID: projectID, runID: newID, product: exportedArchitecture.mapKind,
                    datasetID: datasetID, category: category, label: exportLabel,
                    createdAt: createdAt, settings: settings, requestedSeed: requestedSeed,
                    lineage: lineage, status: "completed"
                )
                try ExperimentalRunFiles.writeRunMetadata(runMetadata, to: staging)

                let history = descriptor["history"] as? [[String: Any]] ?? []
                let loss = (history.last?["loss"] as? Double) ?? (descriptor["latest_loss"] as? Double) ?? 0
                let materialCount = descriptor["material_count"] as? Int ?? 0
                let sourceImageCount = descriptor["source_image_count"] as? Int
                var progressSummary: [String: Any] = [
                    "status": "completed",
                    "updates": localUpdates,
                    "epochs_completed": localEpochs,
                    "history": history,
                    "prior_epochs": priorEpochs,
                    "prior_updates": priorUpdates
                ]
                if let priorHistory = descriptor["prior_history"] { progressSummary["prior_history"] = priorHistory }
                if let priorImages = descriptor["prior_images"] { progressSummary["prior_images"] = priorImages }
                if let priorDuration = descriptor["prior_duration_seconds"] { progressSummary["prior_duration_seconds"] = priorDuration }
                if let elapsed = descriptor["elapsed_seconds"] { progressSummary["elapsed_seconds"] = elapsed }
                if let images = descriptor["completed_images"] { progressSummary["completed_images"] = images }
                try ExperimentalRunFiles.writeJSON(progressSummary, to: staging.appendingPathComponent("progress.json"))

                try ExperimentalRunFiles.writeJSON([
                    "schema": "loom-factory-diffuse-checkpoint-export-v1",
                    "project_id": projectID,
                    "product": exportedArchitecture.mapKind,
                    "dataset_id": datasetID,
                    "display_name": category,
                    "run_id": newID,
                    "run_label": exportLabel,
                    "samples": [],
                    "lineage": [
                        "parent_run_id": runID,
                        "source": TrainingWeightSource.checkpoint.rawValue,
                        "weights_sha256": selected.sha256
                    ]
                ], to: staging.appendingPathComponent("request.json"))

                let samplerID = DiffuseFlowV2.samplerIdentifier(for: exportedArchitecture)
                let run = DiffuseGeneratorRun(
                    id: newID, projectID: projectID, datasetID: datasetID, category: category,
                    settings: settings, createdAt: createdAt, materialCount: materialCount,
                    sourceImageCount: sourceImageCount, updates: totalUpdates, loss: loss,
                    weightsSHA256: weightsSHA, coreMLSHA256: coreMLSHA,
                    architecture: exportedArchitecture.identifier, product: exportedArchitecture.mapKind,
                    sampler: samplerID, requestedSeed: requestedSeed,
                    label: exportLabel, lineage: lineage,
                    epochsCompleted: localEpochs, priorEpochs: priorEpochs, priorUpdates: priorUpdates,
                    baseWeightsSHA256: baseInfo?.weightsSHA,
                    baseCoreMLSHA256: baseInfo?.coreMLSHA,
                    baseArchitecture: isCascaded ? primaryArch.identifier : nil,
                    baseProduct: isCascaded ? primaryArch.mapKind : nil,
                    architectureMode: settings.architectureMode,
                    targetMode: settings.targetMode
                )
                try encoder.encode(run).write(to: staging.appendingPathComponent("generator.json"), options: .atomic)
                try cancellation.check()
                try FileManager.default.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
                try FileManager.default.moveItem(at: staging, to: destination)
                progress(.init(type: "completed", message: "Checkpoint saved as a standalone diffuse generator", progress: 1))
                return run
            }.value
        } onCancel: { cancellation.cancel() }
    }

    public func trainDiffuseGenerator(datasetID: String, settings requested: DiffuseGeneratorSettings,
                                      start: TrainingStart = .fresh, runLabel: String = "",
                                      auditOnStart: Bool = false,
                                      progress: @escaping @Sendable (TrainingEvent) -> Void) async throws -> DiffuseGeneratorRun {
        guard !operationActive else { throw LoomError("Finish the current operation before training a diffuse generator.") }
        let lease = try TrainingQueueLease.requireAvailable(projectFolder: projectFolder)
        defer { withExtendedLifetime(lease) {} }

        let runID = UUID().uuidString.lowercased()
        let folder = projectFolder.appendingPathComponent("diffuse-generators/" + runID, isDirectory: true)
        let token = NativeCancellation()
        let control = TrainingRunControl(runID: runID, lease: lease,
            auditRoot: folder.appendingPathComponent("dataset-audits", isDirectory: true),
            auditOnStart: auditOnStart)
        activeTraining = token
        activeTrainingControl = control
        operationActive = true
        defer {
            control.finish()
            activeTrainingControl = nil
            activeTraining = nil
            operationActive = modelTestActive
        }

        let initialSnapshot = try snapshot()
        guard !initialSnapshot.closedCategories.contains(where: { $0.id == datasetID }) else {
            throw LoomError("Reopen this category from Models before training a diffuse generator.")
        }

        var resolved = requested
        let requestedSeed = requested.seed
        var primaryState = DiffuseStageState()
        var refinerState = DiffuseStageState()
        var preparedLineage: TrainingLineage? = nil
        var sourceDescriptor: [String: Any]? = nil
        var sourceKind: TrainingWeightSource? = nil
        var sourceRunID: String? = nil
        var sourceDescriptorSettings: [String: Any]? = nil
        var sourceCheckpointDescriptor: [String: Any]? = nil
        var verifiedBaseBundle: (weightsURL: URL, weightsSHA: String, coreMLURL: URL, coreMLSHA: String)? = nil
        var recordedPrimaryArch: String? = nil
        var recordedRefinerArch: String? = nil

        switch start {
        case .fresh:
            break
        case .model(let parentID):
            let parentFolder = try ExperimentalRunFiles.runDirectory(
                parentID, projectFolder: projectFolder, subdirectory: ExperimentalRunFiles.diffuseSubdirectory
            )
            let parentRun = try DiffuseGeneratorRun.load(from: parentFolder, projectID: document.id)
            guard parentRun.datasetID == datasetID else {
                throw LoomError("The selected diffuse generator belongs to a different category.")
            }
            let file = parentFolder.appendingPathComponent("weights.safetensors")
            try ManagedArtifactFiles.regularUnlinked(file)
            let hash = try NativeFileHash.sha256(file)
            guard hash == parentRun.weightsSHA256 else {
                throw LoomError("The selected diffuse generator weights checksum changed.")
            }
            let parentSettings = parentRun.normalizedSettings
            resolved.architectureMode = parentSettings.architectureMode
            resolved.flowVersion = parentSettings.flowVersion
            resolved.targetMode = parentSettings.targetMode
            resolved.width = parentSettings.width
            resolved.refinerWidth = parentSettings.refinerWidth
            resolved.blocks = parentSettings.blocks
            if parentSettings.architectureMode == .cascaded {
                guard let baseSHA = parentRun.baseWeightsSHA256 else {
                    throw LoomError("The selected cascaded generator is missing its Stage 1 base weights checksum.")
                }
                let baseFile = parentFolder.appendingPathComponent("base-weights.safetensors")
                try ManagedArtifactFiles.regularUnlinked(baseFile)
                guard try NativeFileHash.sha256(baseFile) == baseSHA else {
                    throw LoomError("The selected cascaded generator Stage 1 weights checksum changed.")
                }
                primaryState.weights = try NativeWeights.read(from: baseFile)
                refinerState.weights = try NativeWeights.read(from: file)
                recordedPrimaryArch = parentRun.baseArchitecture
                    ?? DiffuseGeneratorSettings.matchingBaseIdentifier(forRefinerIdentifier: parentRun.architecture, targetMode: parentSettings.targetMode)
                recordedRefinerArch = parentRun.architecture
            } else {
                primaryState.weights = try NativeWeights.read(from: file)
                recordedPrimaryArch = parentRun.architecture
            }
            preparedLineage = TrainingLineage(parentRunID: parentID, source: .model, weightsSHA256: hash)
            sourceKind = .model
            sourceRunID = parentID
            let parentProgress = TrainingRunFiles.optionalJSON(parentFolder.appendingPathComponent("progress.json"))
            var trainingDict: [String: Any] = [
                "epochs": parentProgress?["epochs_completed"] as? Int ?? parentRun.epochsCompleted ?? parentSettings.totalPlannedEpochs,
                "updates": parentProgress?["updates"] as? Int ?? max(0, parentRun.updates - (parentRun.priorUpdates ?? 0)),
                "training_sample_count": parentRun.sourceImageCount ?? 0,
                "history": parentProgress?["history"] as? [[String: Any]] ?? []
            ]
            if let priorHistory = parentProgress?["prior_history"] { trainingDict["prior_history"] = priorHistory }
            if let priorEpochs = parentProgress?["prior_epochs"] ?? parentRun.priorEpochs { trainingDict["prior_epochs"] = priorEpochs }
            if let priorUpdates = parentProgress?["prior_updates"] ?? parentRun.priorUpdates { trainingDict["prior_updates"] = priorUpdates }
            if let priorImages = parentProgress?["prior_images"] { trainingDict["prior_images"] = priorImages }
            if let priorDuration = parentProgress?["prior_duration_seconds"] { trainingDict["prior_duration_seconds"] = priorDuration }
            if let elapsed = parentProgress?["elapsed_seconds"] { trainingDict["elapsed_seconds"] = elapsed }
            if let completedImages = parentProgress?["completed_images"] { trainingDict["completed_images"] = completedImages }
            sourceDescriptor = ["training": trainingDict]

        case .checkpoint(let parentID):
            let parentFolder = try ExperimentalRunFiles.runDirectory(
                parentID, projectFolder: projectFolder, subdirectory: ExperimentalRunFiles.diffuseSubdirectory
            )
            let descriptor = try ExperimentalRunFiles.checkpointDescriptor(
                in: parentFolder, projectID: document.id,
                expectedProducts: DiffuseGeneratorRun.validProducts,
                expectedArchitectures: DiffuseGeneratorRun.validArchitectures
            )
            let recordedArch = descriptor["architecture"] as? String
            guard descriptor["dataset_id"] as? String == datasetID,
                  let decodedSettings = ExperimentalRunFiles.decodeSettings(DiffuseGeneratorSettings.self, from: descriptor["settings"]) else {
                throw LoomError("The selected checkpoint does not match this diffuse generator category.")
            }
            let savedSettings = decodedSettings.normalized(forRecordedArchitecture: recordedArch)
            guard let weightsPath = descriptor["weights_path"] as? String,
                  let weightsSHA = descriptor["weights_sha256"] as? String else {
                throw LoomError("The selected checkpoint is missing its saved weights checksum.")
            }
            let weightsFile = try TrainingRunFiles.containedFile(weightsPath, directory: parentFolder)
            let actualHash = try NativeFileHash.sha256(weightsFile)
            guard actualHash == weightsSHA else {
                throw LoomError("The saved checkpoint weights checksum changed. Choose another version.")
            }
            resolved.architectureMode = savedSettings.architectureMode
            resolved.flowVersion = savedSettings.flowVersion
            resolved.targetMode = savedSettings.targetMode
            resolved.width = savedSettings.width
            resolved.refinerWidth = savedSettings.refinerWidth
            resolved.blocks = savedSettings.blocks

            let checkpointStage = descriptor["stage"] as? String
            if savedSettings.architectureMode == .cascaded && checkpointStage == "refiner" {
                guard let baseWeightsPath = descriptor["base_weights_path"] as? String,
                      let baseWeightsSHA = descriptor["base_weights_sha256"] as? String,
                      let baseCoreMLPath = descriptor["base_coreml_path"] as? String,
                      let baseCoreMLSHA = descriptor["base_coreml_sha256"] as? String else {
                    throw LoomError("The saved Stage 2 checkpoint is missing its Stage 1 base model files.")
                }
                let baseWURL = try TrainingRunFiles.containedFile(baseWeightsPath, directory: parentFolder)
                let baseCURL = try TrainingRunFiles.containedFile(baseCoreMLPath, directory: parentFolder)
                guard try NativeFileHash.sha256(baseWURL) == baseWeightsSHA,
                      try NativeFileHash.sha256(baseCURL) == baseCoreMLSHA else {
                    throw LoomError("The saved Stage 1 base model files changed. Choose another version.")
                }
                verifiedBaseBundle = (baseWURL, baseWeightsSHA, baseCURL, baseCoreMLSHA)
                primaryState.weights = try NativeWeights.read(from: baseWURL)
                refinerState.weights = try NativeWeights.read(from: weightsFile)
                recordedPrimaryArch = (descriptor["base_architecture"] as? String)
                    ?? DiffuseGeneratorSettings.matchingBaseIdentifier(forRefinerIdentifier: recordedArch, targetMode: savedSettings.targetMode)
                recordedRefinerArch = recordedArch
            } else if savedSettings.architectureMode == .cascaded {
                primaryState.weights = try NativeWeights.read(from: weightsFile)
                recordedPrimaryArch = recordedArch
                recordedRefinerArch = DiffuseGeneratorSettings.matchingRefinerIdentifier(
                    forBaseIdentifier: recordedArch, targetMode: savedSettings.targetMode
                )
            } else {
                primaryState.weights = try NativeWeights.read(from: weightsFile)
                recordedPrimaryArch = recordedArch
            }

            preparedLineage = TrainingLineage(parentRunID: parentID, source: .checkpoint, weightsSHA256: actualHash)
            sourceKind = .checkpoint
            sourceRunID = parentID
            sourceDescriptor = descriptor
            sourceDescriptorSettings = descriptor["settings"] as? [String: Any]
            sourceCheckpointDescriptor = descriptor

            if requestedSeed != -1,
               var savedJSON = sourceDescriptorSettings,
               let optPath = descriptor["optimizer_path"] as? String,
               let optSHA = descriptor["optimizer_sha256"] as? String {
                if recordedArch == NativeArchitecture.diffuseFlowIdentifier {
                    savedJSON["architectureMode"] = DiffuseGeneratorArchitectureMode.legacyCompact.rawValue
                    savedJSON["targetMode"] = DiffuseGeneratorTargetMode.diffuseOnly.rawValue
                }
                if savedJSON["flowVersion"] == nil {
                    savedJSON["flowVersion"] = savedSettings.flowVersion.rawValue
                }
                let optimizerKeys = [
                    "architectureMode", "flowVersion", "targetMode", "width", "refinerWidth", "circularRoll",
                    "optimizer", "weightDecay", "excludeNormAndBiasFromWeightDecay",
                    "beta1", "beta2", "momentum", "seed", "imageSize"
                ]
                var tempSettings = resolved
                if tempSettings.seed == -1 { tempSettings.seed = 0 }
                let currentJSON = try ExperimentalRunFiles.encodeDictionary(tempSettings)
                if ExperimentalRunFiles.settingsCompatible(savedJSON, current: currentJSON, keys: optimizerKeys) {
                    let optFile = try TrainingRunFiles.containedFile(optPath, directory: parentFolder)
                    guard try NativeFileHash.sha256(optFile) == optSHA,
                          let count = descriptor["optimizer_updates"] as? Int, count >= 0 else {
                        throw LoomError("The saved checkpoint's optimizer state or checksum is invalid. Choose another saved version.")
                    }
                    var state = verifiedBaseBundle == nil ? primaryState : refinerState
                    state.optimizer = try NativeWeights.read(from: optFile)
                    state.updates = count
                    if tempSettings.useEMA,
                       let emaPath = descriptor["ema_weights_path"] as? String,
                       let emaSHA = descriptor["ema_weights_sha256"] as? String {
                        let emaFile = try TrainingRunFiles.containedFile(emaPath, directory: parentFolder)
                        guard try NativeFileHash.sha256(emaFile) == emaSHA else {
                            throw LoomError("The saved EMA weights checksum is invalid. Choose another saved version.")
                        }
                        state.ema = try NativeWeights.read(from: emaFile)
                    }
                    if verifiedBaseBundle == nil { primaryState = state } else { refinerState = state }
                }
            }
            if checkpointStage == "base", let record = descriptor["pending_refiner"] {
                refinerState = try DiffuseStageState.pendingRefiner(from: record, in: parentFolder,
                    restoreOptimizer: primaryState.optimizer != nil, useEMA: resolved.useEMA)
            }
        }

        if resolved.seed == -1 { resolved.seed = Int.random(in: 0...Int(Int32.max)) }
        let settings = resolved
        let primaryArch = try settings.primaryArchitecture(recordedIdentifier: recordedPrimaryArch)
        let refinerArch = try settings.refinerArchitecture(recordedIdentifier: recordedRefinerArch)
        let finalArch = refinerArch ?? primaryArch
        let settingsDict = try ExperimentalRunFiles.encodeDictionary(settings)

        func discoverPlan() throws -> DiffuseGeneratorPlan {
            DiffuseGeneratorPlan.plan(images: try scanImages(), datasetID: datasetID, settings: settings)
        }
        let plan = DiffuseGeneratorPlan.plan(images: initialSnapshot.images, datasetID: datasetID, settings: settings)
        if plan.eligibleCount > 0 && plan.epochTrainingVisits == 0 {
            throw LoomError("At least one training resolution must have 1 or more visits per epoch.")
        }
        guard !plan.training.isEmpty, let category = plan.training.first?.category else {
            let needed = settings.targetMode == .jointPBR ? "aligned 4-map PBR sets" : "tagged diffuse maps"
            throw LoomError("Choose a category with \(needed) at least \(settings.imageSize) × \(settings.imageSize).")
        }

        let trainingSamples = plan.training
        var initialStamps: [URL: FileStamp] = [:]
        for sample in trainingSamples {
            for file in sample.allFiles {
                guard let stamp = FileStamp.stat(file.path) else { throw LoomError("A training source file disappeared.") }
                initialStamps[file] = stamp
            }
        }
        let stamps = initialStamps
        let epochTemplate: [DiffuseVisit] = trainingSamples.indices.flatMap { sampleIndex in
            let repeats = DiffuseGeneratorPlan.visitsPerEpoch(for: trainingSamples[sampleIndex], imageSize: settings.imageSize,
                                                              highResMultiplier: settings.cropsPerHighResImage,
                                                              visitsPerResolution: settings.visitsPerResolution)
            return (0..<repeats).map { DiffuseVisit(sampleIndex: sampleIndex, repeatIndex: $0, repeatsPerEpoch: repeats) }
        }
        let proofEntries = trainingSamples.map(\.proofEntry)
        let proofs = try NativeSourceProofStore(urls: trainingSamples.flatMap(\.allFiles), cancellation: token)

        var restoredCursor: ExperimentalCheckpointCursor? = nil
        var restoredDescriptor: [String: Any]? = nil
        if primaryState.optimizer != nil || refinerState.optimizer != nil,
           let descriptor = sourceCheckpointDescriptor,
           descriptor["status"] as? String != "completed",
           var savedJSON = sourceDescriptorSettings {
            if descriptor["architecture"] as? String == NativeArchitecture.diffuseFlowIdentifier {
                savedJSON["architectureMode"] = DiffuseGeneratorArchitectureMode.legacyCompact.rawValue
                savedJSON["targetMode"] = DiffuseGeneratorTargetMode.diffuseOnly.rawValue
            }
            if savedJSON["flowVersion"] == nil {
                savedJSON["flowVersion"] = (DiffuseGeneratorFlowVersion(recordedArchitecture: descriptor["architecture"] as? String) ?? settings.flowVersion).rawValue
            }
            if ExperimentalRunFiles.settingsCompatible(savedJSON, current: settingsDict),
               let cursorObj = descriptor["resume_cursor"] {
                var cursor = try JSONDecoder().decode(
                    ExperimentalCheckpointCursor.self,
                    from: JSONSerialization.data(withJSONObject: cursorObj)
                )
                let expectedFingerprint = try proofs.fingerprint(entries: proofEntries, cancellation: token)
                if cursor.sourceFingerprint != expectedFingerprint {
                    // Older Flow checkpoints hashed zero-visit sources too. Verify
                    // that entire original set before migrating the cursor.
                    var legacy = settings
                    legacy.visitsPerResolution = [:]
                    let oldSamples = DiffuseGeneratorPlan.plan(images: initialSnapshot.images, datasetID: datasetID,
                                                               settings: legacy).training
                    guard oldSamples.count > trainingSamples.count,
                          try NativeSourceProofStore(urls: oldSamples.flatMap(\.allFiles), cancellation: token)
                            .fingerprint(entries: oldSamples.map(\.proofEntry), cancellation: token) == cursor.sourceFingerprint else {
                        throw LoomError("The source maps changed since this checkpoint. Continue exported model weights or start with random seed −1.")
                    }
                    cursor.sourceFingerprint = expectedFingerprint
                }
                let effectiveBatch = settings.effectiveBatchSize
                let stepsPerEpoch = plan.optimizerStepsPerEpoch
                let validSlots = Set(epochTemplate.map { $0.slotID(for: trainingSamples) })
                let isRefinerResume = (cursor.stage == "refiner") && (settings.architectureMode == .cascaded)
                let stageEpochs = isRefinerResume ? settings.refinerEpochs : settings.epochs
                let expectedPriorEpochs = isRefinerResume ? settings.epochs : 0
                let expectedPriorUpdates = isRefinerResume ? (settings.epochs * stepsPerEpoch) : 0
                guard cursor.stage == descriptor["stage"] as? String,
                      isRefinerResume == (verifiedBaseBundle != nil),
                      cursor.epoch >= 0, cursor.epoch <= stageEpochs,
                      cursor.order.isEmpty || cursor.epoch < stageEpochs,
                      cursor.nextWindow >= 0, cursor.nextWindow <= epochTemplate.count,
                      (cursor.order.isEmpty && cursor.nextWindow == 0)
                        || (cursor.order.count == epochTemplate.count && Set(cursor.order) == validSlots),
                      cursor.crops.count == cursor.order.count,
                      cursor.sampleSeeds.count == cursor.order.count,
                      cursor.processedCount == cursor.nextWindow,
                      cursor.nextWindow == epochTemplate.count || cursor.nextWindow % effectiveBatch == 0,
                      let completed = descriptor["updates"] as? Int, completed > 0,
                      let rows = descriptor["history"] as? [[String: Any]], rows.count == expectedPriorEpochs + cursor.epoch,
                      cursor.epochUpdates == (cursor.nextWindow + effectiveBatch - 1) / effectiveBatch,
                      completed == expectedPriorUpdates + cursor.epoch * stepsPerEpoch + cursor.epochUpdates else {
                    throw LoomError("This checkpoint's epoch position is incompatible with the requested training run. Use matching epoch counts or continue exported model weights.")
                }
                restoredCursor = cursor
                restoredDescriptor = descriptor
            }
        }

        let cleanLabel = runLabel.trimmingCharacters(in: .whitespacesAndNewlines)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        if auditOnStart {
            let auditDir = try control.startDatasetAudit()
            progress(.init(type: "dataset_audit", message: "Dataset audit recording EXRs to \(auditDir.lastPathComponent)"))
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(settings).write(to: folder.appendingPathComponent("settings.json"), options: .atomic)
        let weights = folder.appendingPathComponent("weights.safetensors")
        let coreML = folder.appendingPathComponent("generator.mlmodel")
        let baseWeightsURL = folder.appendingPathComponent("base-weights.safetensors")
        let baseCoreMLURL = folder.appendingPathComponent("base.mlmodel")

        var runMetadata = ExperimentalRunMetadataFile(
            projectID: document.id, runID: runID, product: finalArch.mapKind,
            datasetID: datasetID, category: category, label: cleanLabel,
            createdAt: .now, settings: settings, requestedSeed: requestedSeed,
            lineage: preparedLineage, status: "running"
        )
        try ExperimentalRunFiles.writeRunMetadata(runMetadata, to: folder)

        var versionJSON: [String: Any] = ["run_id": runID, "run_label": cleanLabel]
        if let preparedLineage {
            versionJSON["lineage"] = [
                "parent_run_id": preparedLineage.parentRunID,
                "source": preparedLineage.source.rawValue,
                "weights_sha256": preparedLineage.weightsSHA256
            ]
        }

        var inherited = TrainingContinuationHistory()
        if let sourceDescriptor, let sourceKind, let sourceRunID {
            inherited = TrainingContinuationHistory(
                descriptor: sourceDescriptor, source: sourceKind,
                runID: sourceRunID, resumingCursor: restoredCursor != nil,
                trainingImages: sourceDescriptor["source_image_count"] as? Int ?? 0
            )
        }

        var requestJSON: [String: Any] = [
            "schema": "loom-factory-diffuse-generator-v1",
            "project_id": document.id,
            "product": finalArch.mapKind,
            "architecture": finalArch.identifier,
            "dataset_id": datasetID,
            "display_name": category,
            "material_count": plan.materialCount,
            "source_image_count": plan.sourceImageCount,
            "requested_seed": requestedSeed,
            "settings": settingsDict,
            "samples": trainingSamples.map { sample in
                var entry: [String: Any] = ["id": sample.imageID, "file": sample.file.path]
                if let normalFile = sample.normalFile { entry["normal_file"] = normalFile.path }
                if let roughnessFile = sample.roughnessFile { entry["roughness_file"] = roughnessFile.path }
                if let depthFile = sample.depthFile { entry["depth_file"] = depthFile.path }
                return entry
            }
        ]
        if let refinerArch {
            requestJSON["base_product"] = primaryArch.mapKind
            requestJSON["base_architecture"] = primaryArch.identifier
            requestJSON["refiner_architecture"] = refinerArch.identifier
        }
        requestJSON.merge(versionJSON) { _, new in new }
        try ExperimentalRunFiles.writeJSON(requestJSON, to: folder.appendingPathComponent("request.json"))

        let projectID = document.id
        let immutableStamps = stamps
        let immutableProofs = proofs
        let initialPrimary = primaryState
        let initialRefiner = refinerState
        let immutableCursor = restoredCursor
        let immutableBaseBundle = verifiedBaseBundle
        let restoredUpdatesCount = restoredDescriptor?["updates"] as? Int ?? 0
        let restoredEpochElapsedSeconds = restoredDescriptor?["epoch_elapsed_seconds"] as? Double ?? 0
        let restoredHistoryData = try JSONSerialization.data(withJSONObject: restoredDescriptor?["history"] as? [[String: Any]] ?? [])
        let immutableInherited = try SendableContinuationSnapshot(inherited)
        let settingsDictData = try JSONSerialization.data(withJSONObject: settingsDict)
        let versionJSONData = try JSONSerialization.data(withJSONObject: versionJSON)

        let result: (updates: Int, loss: Double, epochs: Int, baseWeightsSHA: String?, baseCoreMLSHA: String?)
        do {
            result = try await withTaskCancellationHandler {
                try await Task.detached(priority: .userInitiated) {
                    try token.check()
                    let settingsDict = (try? JSONSerialization.jsonObject(with: settingsDictData) as? [String: Any]) ?? [:]
                    let versionDict = (try? JSONSerialization.jsonObject(with: versionJSONData) as? [String: Any]) ?? [:]
                    let inheritedSummary = immutableInherited.decodeSummary()
                    let restoredLocalHistory = (try? JSONSerialization.jsonObject(with: restoredHistoryData) as? [[String: Any]]) ?? []
                    func clock() -> Double { ProcessInfo.processInfo.systemUptime }
                    let logURL = folder.appendingPathComponent("training.log")
                    FileManager.default.createFile(atPath: logURL.path, contents: nil)
                    let log = try FileHandle(forWritingTo: logURL)
                    defer { try? log.close() }
                    let timestampFormatter = ISO8601DateFormatter()
                    let eventEncoder = JSONEncoder()
                    var logBytesWritten: UInt64 = 0

                    let isCascaded = settings.architectureMode == .cascaded
                    let isLegacy = settings.architectureMode == .legacyCompact
                    let totalRunEpochs = settings.totalPlannedEpochs
                    let stepsPerEpoch = plan.optimizerStepsPerEpoch
                    let totalRunUpdates = totalRunEpochs * stepsPerEpoch
                    let effectiveBatch = settings.effectiveBatchSize
                    let useEMAWeights = settings.useEMA && settings.exportEMAWeights
                    let totalParamCount = primaryArch.parameterCount + (refinerArch?.parameterCount ?? 0)

                    let cache = NativeImageCache(policy: settings.cacheImagesInMemory
                        ? .bounded(byteLimit: settings.imageCacheLimitMB * 1024 * 1024) : .stream)
                    defer { cache.clear(); NativeImages.clearDecodedPixelCache() }

                    var tracker = TrainingProgressTracker(totalEpochs: totalRunEpochs,
                        trainingImages: epochTemplate.count, validationImages: 0,
                        stepsPerEpoch: stepsPerEpoch, checkpointEveryEpochs: settings.checkpointEveryEpochs,
                        startSeconds: clock())

                    let resumingRefiner = isCascaded && immutableCursor?.stage == "refiner"
                    let pendingRefiner = resumingRefiner ? nil : try initialRefiner.savePendingRefiner(in: folder)
                    var update = immutableCursor != nil ? restoredUpdatesCount : 0
                    var history: [[String: Any]] = immutableCursor != nil ? restoredLocalHistory : []
                    var lastLoss = (history.last?["loss"] as? Double) ?? 0.0
                    var fingerprint = immutableCursor?.sourceFingerprint

                    let initialCompletedImages: Int = {
                        guard let c = immutableCursor else { return 0 }
                        let baseImages = resumingRefiner ? settings.epochs * epochTemplate.count : 0
                        return baseImages + c.epoch * epochTemplate.count + c.processedCount
                    }()
                    let initialEpochIdx: Int = {
                        guard let c = immutableCursor else { return 0 }
                        let baseEpochs = resumingRefiner ? settings.epochs : 0
                        return baseEpochs + c.epoch + (c.order.isEmpty ? 0 : 1)
                    }()

                    tracker.restore(
                        epoch: initialEpochIdx,
                        stepInEpoch: immutableCursor?.epochUpdates ?? 0,
                        completedSteps: update,
                        completedImages: initialCompletedImages,
                        elapsedSeconds: immutableInherited.restoredRunElapsedSeconds,
                        priorEpochs: immutableInherited.epochs,
                        priorSteps: immutableInherited.updates,
                        priorImages: immutableInherited.images,
                        priorElapsedSeconds: immutableInherited.elapsedSeconds,
                        now: clock()
                    )

                    func emit(_ event: TrainingEvent, inheritedOffsets: Bool = true) {
                        autoreleasepool {
                            let snap = tracker.snapshot(now: clock())
                            let priorEpochs = inheritedOffsets ? immutableInherited.epochs : 0
                            let priorUpdates = inheritedOffsets ? immutableInherited.updates : 0
                            let merged = TrainingEvent(type: event.type, message: event.message,
                                progress: event.progress.map { $0 == 1 ? 1 : (snap.totalSteps > 0 ? Double(snap.completedSteps) / Double(snap.totalSteps) : $0) },
                                epoch: event.epoch.map { $0 + priorEpochs }, loss: event.loss, validationLoss: nil,
                                learningRate: event.learningRate, stepLoss: event.stepLoss ?? snap.stepLoss,
                                rollingLoss: event.rollingLoss ?? snap.rollingLoss,
                                update: event.update.map { $0 + priorUpdates },
                                totalUpdates: event.totalUpdates.map { $0 + priorUpdates },
                                parameterCount: event.parameterCount ?? totalParamCount,
                                effectiveBatchSize: event.effectiveBatchSize ?? effectiveBatch,
                                gradientNorm: event.gradientNorm, gradientClipThreshold: event.gradientClipThreshold,
                                trainingProgress: snap, cycleTiming: event.cycleTiming)
                            progress(merged)

                            var row: [String: Any] = ["event": merged.type, "message": merged.message, "backend": "swift-mpsgraph-metal"]
                            if let v = merged.progress { row["progress"] = v }
                            if let v = merged.epoch { row["epoch"] = v }
                            if let v = merged.loss { row["loss"] = v }
                            if let v = merged.stepLoss { row["step_loss"] = v }
                            if let v = merged.rollingLoss { row["rolling_loss"] = v }
                            if let v = merged.update { row["update"] = v }
                            if let v = merged.totalUpdates { row["total_updates"] = v }
                            if let v = merged.learningRate { row["learning_rate"] = v }
                            if let v = merged.parameterCount { row["parameter_count"] = v }
                            if let v = merged.effectiveBatchSize { row["effective_batch_size"] = v }
                            if let v = merged.gradientNorm { row["gradient_norm"] = v }
                            if let v = merged.gradientClipThreshold { row["gradient_clip_threshold"] = v }
                            if let tp = merged.trainingProgress,
                               let data = try? eventEncoder.encode(tp),
                               let obj = try? JSONSerialization.jsonObject(with: data) {
                                row["training_progress"] = obj
                            }
                            row["timestamp"] = timestampFormatter.string(from: Date())
                            if var data = try? JSONSerialization.data(withJSONObject: row, options: [.sortedKeys]) {
                                data.append(10)
                                try? log.write(contentsOf: data)
                                logBytesWritten += UInt64(data.count)
                            }
                        }
                    }

                    let restoredRows = immutableInherited.decodeRows() + history.map { row in
                        var cumulative = row
                        cumulative["epoch"] = (row["epoch"] as? Int ?? 0) + immutableInherited.epochs
                        if let count = row["update"] as? Int { cumulative["update"] = count + immutableInherited.updates }
                        return cumulative
                    }
                    for previous in restoredRows {
                        let epochNum = previous["epoch"] as? Int ?? 0
                        let epochLoss = previous["loss"] as? Double
                        emit(.init(type: "restored_epoch",
                                   message: "Previous training · epoch \(epochNum)\(epochLoss.map { " · loss \($0)" } ?? "")",
                                   epoch: epochNum, loss: epochLoss,
                                   learningRate: previous["learning_rate"] as? Double,
                                   update: previous["update"] as? Int,
                                   gradientNorm: previous["mean_gradient_norm"] as? Double,
                                   gradientClipThreshold: previous["gradient_clip_threshold"] as? Double),
                             inheritedOffsets: false)
                    }

                    let itemNoun = settings.targetMode == .jointPBR ? "aligned PBR sets" : "diffuse maps"
                    emit(.init(type: "start",
                        message: "\(category) · \(settings.architectureSummaryLabel) · \(plan.trainingMaterialCount) materials · \(plan.trainingCount) \(itemNoun) · \(epochTemplate.count) crops/epoch · \(stepsPerEpoch) updates/epoch · seed \(settings.seed)",
                        progress: totalRunUpdates > 0 ? Double(update) / Double(totalRunUpdates) : 0,
                        update: update, totalUpdates: totalRunUpdates,
                        parameterCount: totalParamCount, effectiveBatchSize: effectiveBatch))

                    func verifySample(_ sample: DiffuseGeneratorSample) throws {
                        for file in sample.allFiles {
                            guard let expected = immutableStamps[file],
                                  let current = FileStamp.stat(file.path), current.sameContent(as: expected) else {
                                throw LoomError("A training source or tag changed. Refresh and train again.")
                            }
                            try immutableProofs.check(file)
                        }
                        try sample.verifyTrainingTags(jointPBR: settings.targetMode == .jointPBR)
                    }

                    func writeProgress(_ status: String) throws {
                        let measured = tracker.snapshot(now: clock())
                        var value: [String: Any] = [
                            "status": status,
                            "history": history,
                            "updates": update,
                            "epochs_completed": history.count,
                            "completed_images": measured.completedImages - immutableInherited.images,
                            "elapsed_seconds": measured.elapsedSeconds - immutableInherited.elapsedSeconds,
                            "total_epochs": immutableInherited.epochs + history.count,
                            "total_updates": immutableInherited.updates + update,
                            "total_duration_seconds": measured.elapsedSeconds
                        ]
                        value.merge(inheritedSummary) { _, new in new }
                        try ExperimentalRunFiles.writeJSON(value, to: folder.appendingPathComponent("progress.json"))
                    }

                    func runStage(
                        architecture: NativeArchitecture,
                        stageName: String?,
                        isCascadeBase: Bool,
                        isRefiner: Bool,
                        stageEpochs: Int,
                        epochOffset: Int,
                        targetOutputSize: Int,
                        initial: DiffuseStageState,
                        restoringCursor: ExperimentalCheckpointCursor?,
                        seedOffset: Int,
                        baseWeightsSHA: String?,
                        baseCoreMLSHA: String?
                    ) throws -> [String: NativeTensor] {
                        let scalarLoss: NativeScalarLoss = architecture.isFlowV2 ? .flowVelocityMSEV2 : .linearDetailV1
                        let options = try NativeTrainingOptions(optimizer: settings.optimizer.rawValue,
                            weightDecay: settings.weightDecay, beta1: settings.beta1, beta2: settings.beta2,
                            momentum: settings.momentum, gradientClipNorm: settings.gradientClipNorm,
                            gradientClipPolicy: settings.gradientClipPolicy.rawValue,
                            gradientClipWarmupStartNorm: settings.gradientClipWarmupStartNorm,
                            gradientClipWarmupUpdates: settings.gradientClipWarmupUpdates,
                            scalarLoss: scalarLoss,
                            excludeNormAndBiasFromWeightDecay: settings.excludeNormAndBiasFromWeightDecay,
                            emaDecay: settings.useEMA ? settings.emaDecay : 0)
                        let session = try NativeTrainingSession(architecture: architecture, options: options,
                            seed: UInt64(settings.seed), weights: initial.weights,
                            optimizerState: initial.optimizer, initialUpdateCount: initial.updates,
                            device: settings.device.rawValue, cancellation: token, emaWeights: initial.ema)

                        let fuseBaseWindow = isCascadeBase && targetOutputSize <= 512
                            && settings.batchSize == 1 && settings.gradientAccumulationSteps > 1
                            && effectiveBatch <= 8
                        let stageBatchSize = fuseBaseWindow ? effectiveBatch : settings.batchSize
                        let sampleBytes = max(1, stageBatchSize * targetOutputSize * targetOutputSize
                                              * (architecture.product.inputChannels + architecture.outputChannels) * 4)
                        let prepDepth = min(12, max(2, (256 * 1024 * 1024) / sampleBytes))
                        let preparation = NativePreparationPipeline<DiffusePreparedBatch>(cancellation: token, capacity: prepDepth)
                        defer { preparation.close() }

                        let stageTotalUpdates = stageEpochs * stepsPerEpoch
                        // Adam and EMA keep their lifetime counters. Only an exact cursor
                        // continues the learning-rate schedule within this stage.
                        var stageUpdate = (restoringCursor?.epoch ?? 0) * stepsPerEpoch
                            + (restoringCursor?.epochUpdates ?? 0)
                        var augmentation = restoringCursor?.augmentation ?? NativeAugmentationPlan(
                            seed: settings.seed, cropRefresh: "per_epoch",
                            augmentationRefresh: settings.augmentationRefresh.rawValue
                        )
                        if restoringCursor == nil && (immutableInherited.epochs + seedOffset) > 0 {
                            augmentation.setContinuationEpochOffset(immutableInherited.epochs + seedOffset)
                        }
                        var random = FactoryRandom(seed: UInt64(settings.seed), priorEpochs: immutableInherited.epochs + seedOffset)
                        if let savedState = restoringCursor?.randomState { random.state = savedState }
                        var cursor = restoringCursor
                        let flowVersion = DiffuseFlowV2.scheduleVersion(for: architecture)
                        let alpha = DiffuseFlowV2.shiftAlpha(
                            side: targetOutputSize, isRefiner: isRefiner,
                            isCascadeBase: isCascadeBase, version: flowVersion
                        )
                        let maxFlowTime: Float = flowVersion == .v21
                            ? max(0.001, 1.0 - (architecture.flowSpec?.velocityDenomMin ?? 0.05))
                            : 0.999
                        let useLogitNormalTime = flowVersion == .v22
                        let useTailBalancedTime = (flowVersion == .v23 || flowVersion == .v24)
                        let blurConditioning = isRefiner && (flowVersion == .v23 || flowVersion == .v24)

                        func selectedStageWeights() throws -> [String: NativeTensor] {
                            if useEMAWeights, let ema = try session.emaWeights() { return ema }
                            return try session.weights()
                        }

                        func checkpoint(_ status: String, epochComplete: Bool = true) throws {
                            // Completed base steps cannot qualify an untrained refiner.
                            guard stageUpdate > 0 else { return }
                            try autoreleasepool {
                                let ckptStart = clock()
                                if fingerprint == nil {
                                    if status == "saved_stopped" {
                                        fingerprint = try immutableProofs.fingerprint(entries: proofEntries, cancellation: token)
                                    } else {
                                        fingerprint = immutableProofs.fingerprintIfComplete(entries: proofEntries)
                                    }
                                }
                                if let fingerprint { cursor?.sourceFingerprint = fingerprint }
                                tracker.begin(stage: .checkpointing,
                                              index: epochComplete && !history.isEmpty ? epochTemplate.count : nil,
                                              now: ckptStart)
                                emit(.init(type: "status",
                                           message: "Saving checkpoint at total update \(immutableInherited.updates + update)…",
                                           update: update, totalUpdates: totalRunUpdates))
                                var descriptor: [String: Any] = [
                                    "schema": "loom-factory-checkpoint-v1",
                                    "status": status,
                                    "project_id": projectID,
                                    "dataset_id": datasetID,
                                    "dataset_name": category,
                                    "kind": "experimental",
                                    "product": architecture.mapKind,
                                    "architecture": architecture.identifier,
                                    "architecture_config": architecture.descriptor,
                                    "settings": settingsDict,
                                    "requested_seed": requestedSeed,
                                    "material_count": plan.materialCount,
                                    "source_image_count": plan.sourceImageCount,
                                    "epochs_completed": history.count,
                                    "updates": update,
                                    "history": history,
                                    "optimizer_updates": session.updateCount,
                                    "backend": "swift-mpsgraph-metal",
                                    "saved_at": timestampFormatter.string(from: Date())
                                ]
                                if let stageName { descriptor["stage"] = stageName }
                                if isCascadeBase, let pendingRefiner {
                                    descriptor["pending_refiner"] = try ExperimentalRunFiles.encodeDictionary(pendingRefiner)
                                }
                                if isRefiner, let baseWeightsSHA, let baseCoreMLSHA {
                                    descriptor["base_weights_path"] = "base-weights.safetensors"
                                    descriptor["base_weights_sha256"] = baseWeightsSHA
                                    descriptor["base_coreml_path"] = "base.mlmodel"
                                    descriptor["base_coreml_sha256"] = baseCoreMLSHA
                                    descriptor["base_architecture"] = primaryArch.identifier
                                    descriptor["base_product"] = primaryArch.mapKind
                                }
                                if lastLoss > 0 || !history.isEmpty {
                                    descriptor["latest_loss"] = history.last?["loss"] as? Double ?? lastLoss
                                }
                                descriptor.merge(inheritedSummary) { _, new in new }
                                descriptor.merge(versionDict) { _, new in new }
                                let measured = tracker.snapshot(now: clock())
                                descriptor["completed_images"] = measured.completedImages - immutableInherited.images
                                descriptor["elapsed_seconds"] = measured.elapsedSeconds - immutableInherited.elapsedSeconds
                                descriptor["epoch_elapsed_seconds"] = measured.epochElapsedSeconds
                                if let cursor, fingerprint != nil {
                                    descriptor["resume_cursor"] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(cursor))
                                }
                                try TrainingCheckpointFiles.write(
                                    weights: session.weights(),
                                    optimizer: session.optimizerState(),
                                    bestWeights: nil,
                                    emaWeights: try session.emaWeights(),
                                    descriptor: descriptor,
                                    directory: folder
                                )
                                tracker.checkpointCompleted(durationSeconds: clock() - ckptStart, epochComplete: epochComplete, now: clock())
                                emit(.init(type: "checkpoint",
                                           message: "Checkpoint saved at total update \(immutableInherited.updates + update)",
                                           epoch: history.count, update: update, totalUpdates: totalRunUpdates))
                            }
                        }

                        func automaticCheckpoint(_ status: String, epochComplete: Bool = true) {
                            do { try checkpoint(status, epochComplete: epochComplete) }
                            catch {
                                emit(.init(type: "warning",
                                           message: "Automatic checkpoint failed; training continues. \(error.localizedDescription)",
                                           update: update, totalUpdates: totalRunUpdates))
                            }
                        }

                        func serviceCheckpointRequest() throws {
                            guard stageUpdate > 0 else { return }
                            guard let stop = control.beginRequest() else {
                                control.servicePendingTest()
                                return
                            }
                            emit(.init(type: "checkpoint_saving",
                                       message: stop ? "Saving latest checkpoint before stopping…" : "Saving requested checkpoint…",
                                       update: update, totalUpdates: totalRunUpdates))
                            do {
                                try checkpoint(stop ? "saved_stopped" : "training", epochComplete: false)
                                if stop { try writeProgress("saved_stopped") }
                            } catch {
                                control.complete(.failure(error))
                                emit(.init(type: "checkpoint_failed",
                                           message: "Checkpoint was not saved; training continues. \(error.localizedDescription)",
                                           update: update, totalUpdates: totalRunUpdates))
                                return
                            }
                            control.complete(.success(.init(runDirectory: folder, completedUpdates: update + immutableInherited.updates, stopped: stop)))
                            emit(.init(type: "checkpoint_saved",
                                       message: "Checkpoint saved at total update \(immutableInherited.updates + update)\(stop ? "; stopping training" : "; training continues")",
                                       update: update, totalUpdates: totalRunUpdates))
                            if stop {
                                token.cancel()
                                throw TrainingSavedStop(runID: runID)
                            }
                        }

                        do {
                            let startEpoch = restoringCursor?.epoch ?? 0
                            for stageEpoch in startEpoch..<stageEpochs {
                                try token.check()
                                let displayEpoch = epochOffset + stageEpoch + 1
                                tracker.beginEpoch(epoch: displayEpoch, now: clock())
                                let restoring = cursor?.epoch == stageEpoch && cursor?.order.isEmpty == false ? cursor : nil
                                if let restoring {
                                    tracker.restoreEpochPosition(
                                        stepInEpoch: restoring.epochUpdates,
                                        imageIndex: restoring.processedCount,
                                        elapsedSeconds: restoredEpochElapsedSeconds
                                    )
                                }
                                var order = epochTemplate
                                if let restoring {
                                    let visitsBySlot = Dictionary(uniqueKeysWithValues: order.map { ($0.slotID(for: trainingSamples), $0) })
                                    order = restoring.order.compactMap { visitsBySlot[$0] }
                                    guard order.count == epochTemplate.count else {
                                        throw LoomError("Diffuse training sources no longer match the saved checkpoint order.")
                                    }
                                } else if settings.shuffleEachEpoch {
                                    order.shuffle(using: &random)
                                }
                                let firstWindow = restoring?.nextWindow ?? 0
                                var epochCrops = restoring?.crops ?? []
                                var epochSampleSeeds = restoring?.sampleSeeds ?? []
                                if restoring == nil {
                                    for visit in order {
                                        let sample = trainingSamples[visit.sampleIndex]
                                        let crop = try augmentation.transform(
                                            sampleID: sample.imageID, epoch: stageEpoch,
                                            width: sample.width, height: sample.height, size: settings.imageSize,
                                            flip: settings.flipCrops, rotate: false,
                                            repeatIndex: visit.repeatIndex, repeatsPerEpoch: visit.repeatsPerEpoch
                                        )
                                        let itemSeed = random.next()
                                        epochCrops.append(crop)
                                        epochSampleSeeds.append(itemSeed)
                                    }
                                }

                                var pendingBatches: [([DiffusePreparedBatchItem], [Int], Int)] = []
                                for window in stride(from: firstWindow, to: order.count, by: effectiveBatch) {
                                    let end = min(window + effectiveBatch, order.count)
                                    let windowCount = end - window
                                    let windowTimes = DiffuseFlowV2.stratifiedWindowTimes(
                                        count: windowCount, alpha: alpha, seed: epochSampleSeeds[window],
                                        maxTime: maxFlowTime, useLogitNormal: useLogitNormalTime,
                                        useTailBalanced: useTailBalancedTime
                                    )
                                    for offset in stride(from: window, to: end, by: stageBatchSize) {
                                        let sliceEnd = min(offset + stageBatchSize, end)
                                        let items: [DiffusePreparedBatchItem] = (offset..<sliceEnd).map { globalIdx in
                                            let visit = order[globalIdx]
                                            return DiffusePreparedBatchItem(
                                                sample: trainingSamples[visit.sampleIndex],
                                                crop: epochCrops[globalIdx],
                                                seed: epochSampleSeeds[globalIdx],
                                                stratifiedTime: windowTimes[globalIdx - window]
                                            )
                                        }
                                        pendingBatches.append((items, order[offset..<sliceEnd].map(\.sampleIndex), offset))
                                    }
                                }

                                var epochLossSum = (restoring?.epochLoss ?? 0) * Double(restoring?.processedCount ?? 0)
                                var processedCount = restoring?.processedCount ?? 0
                                var epochUpdates = restoring?.epochUpdates ?? 0
                                var clippedUpdates = restoring?.clippedUpdates ?? 0
                                var normSum = restoring?.gradientNormSum ?? 0
                                var peakNorm = restoring?.peakGradientNorm ?? 0
                                var lastRate = NativeTrainingOptions.learningRate(
                                    base: settings.learningRate,
                                    step: firstWindow >= order.count && stageUpdate > 0 ? max(0, stageUpdate - 1) : stageUpdate,
                                    totalSteps: stageTotalUpdates, stepsPerEpoch: stepsPerEpoch,
                                    warmupEpochs: settings.warmupEpochs, schedule: settings.learningRateSchedule.rawValue,
                                    minimumRatio: settings.minimumLearningRateRatio, warmupUpdates: settings.warmupUpdates
                                )

                                func updateCursor(nextWindow: Int) {
                                    cursor = ExperimentalCheckpointCursor(
                                        epoch: stageEpoch,
                                        nextWindow: nextWindow,
                                        order: order.map { $0.slotID(for: trainingSamples) },
                                        crops: epochCrops,
                                        sampleSeeds: epochSampleSeeds,
                                        epochLoss: processedCount > 0 ? epochLossSum / Double(processedCount) : 0,
                                        processedCount: processedCount,
                                        epochUpdates: epochUpdates,
                                        clippedUpdates: clippedUpdates,
                                        gradientNormSum: normSum,
                                        peakGradientNorm: peakNorm,
                                        augmentation: augmentation,
                                        randomState: random.state,
                                        sourceFingerprint: fingerprint ?? "",
                                        stage: stageName
                                    )
                                }
                                updateCursor(nextWindow: firstWindow)
                                try serviceCheckpointRequest()

                                var nextPrepIndex = 0
                                func submitNextIfAvailable() throws {
                                    guard nextPrepIndex < pendingBatches.count else { return }
                                    let entry = pendingBatches[nextPrepIndex]
                                    nextPrepIndex += 1
                                    let items = entry.0, indices = entry.1, offset = entry.2
                                    let cropSize = settings.imageSize
                                    let targetMode = settings.targetMode
                                    let circularRoll = settings.circularRoll
                                    let inCh = architecture.product.inputChannels
                                    let outCh = architecture.outputChannels
                                    try preparation.submit { workerCancel in
                                        for item in items {
                                            for file in item.sample.allFiles {
                                                try immutableProofs.ensure(file, cancellation: workerCancel)
                                            }
                                        }
                                        if isLegacy {
                                            return try DiffusePreparedBatch.prepareLegacy(
                                                items: items, sampleIndices: indices, offset: offset,
                                                imageSize: cropSize, cache: cache, cancellation: workerCancel
                                            )
                                        }
                                        return try DiffusePreparedBatch.prepareFlowV2(
                                            items: items, sampleIndices: indices, offset: offset,
                                            targetMode: targetMode, isCascadeBase: isCascadeBase, isRefiner: isRefiner,
                                            circularRoll: circularRoll, blurConditioning: blurConditioning,
                                            targetSize: targetOutputSize,
                                            inputChannels: inCh, outputChannels: outCh,
                                            cache: cache, cancellation: workerCancel
                                        )
                                    }
                                }
                                for _ in 0..<min(prepDepth, pendingBatches.count) { try submitNextIfAvailable() }

                                for window in stride(from: firstWindow, to: order.count, by: effectiveBatch) {
                                    let cycleStart = clock()
                                    var prepSeconds = 0.0, waitSeconds = 0.0, trainSeconds = 0.0, optSeconds = 0.0
                                    try token.check()
                                    let end = min(window + effectiveBatch, order.count)
                                    let rate = NativeTrainingOptions.learningRate(base: settings.learningRate,
                                        step: stageUpdate, totalSteps: stageTotalUpdates, stepsPerEpoch: stepsPerEpoch,
                                        warmupEpochs: settings.warmupEpochs, schedule: settings.learningRateSchedule.rawValue,
                                        minimumRatio: settings.minimumLearningRateRatio, warmupUpdates: settings.warmupUpdates)
                                    lastRate = rate
                                    let stepLoss: Double
                                    let norm: Double
                                    let completedImagesBase = (epochOffset + stageEpoch) * order.count

                                    if settings.gradientAccumulationSteps == 1 || fuseBaseWindow {
                                        tracker.begin(stage: .preparingImage, index: window + 1,
                                            completedImages: completedImagesBase + processedCount, now: clock())
                                        let wStart = clock()
                                        let prepared = try preparation.take()
                                        waitSeconds += clock() - wStart
                                        prepSeconds += prepared.preparationSeconds
                                        try submitNextIfAvailable()
                                        for idx in prepared.sampleIndices { try verifySample(trainingSamples[idx]) }
                                        tracker.begin(stage: .training, image: prepared.names,
                                            index: min(window + prepared.count, order.count), now: clock())
                                        if let auditSession = control.activeDatasetAuditDirectory() {
                                            try DatasetAuditWriter.recordDiffuseBatch(
                                                sessionDir: auditSession,
                                                epoch: immutableInherited.epochs + displayEpoch,
                                                stage: stageName,
                                                startOrder: prepared.offset + 1,
                                                samples: prepared.items.map(\.sample),
                                                crops: prepared.items.map(\.crop),
                                                times: prepared.items.map(\.stratifiedTime),
                                                targetMode: settings.targetMode,
                                                isRefiner: isRefiner,
                                                size: targetOutputSize,
                                                inputChannels: architecture.product.inputChannels,
                                                outputChannels: architecture.outputChannels,
                                                input: prepared.input,
                                                target: prepared.target,
                                                cancellation: token
                                            )
                                        }
                                        let tStart = clock()
                                        let stepResult = try session.trainStep(input: prepared.input, target: prepared.target,
                                            batchSize: prepared.count, height: targetOutputSize, width: targetOutputSize,
                                            learningRate: rate)
                                        trainSeconds += clock() - tStart
                                        guard stepResult.loss.isFinite, stepResult.gradientNorm.isFinite else {
                                            throw LoomError("Diffuse generator produced a non-finite loss or gradient norm.")
                                        }
                                        epochLossSum += stepResult.loss * Double(prepared.count)
                                        processedCount += prepared.count
                                        stepLoss = stepResult.loss
                                        norm = stepResult.gradientNorm
                                        update += 1
                                        stageUpdate += 1
                                    } else {
                                        session.resetAccumulatedGradients()
                                        var windowLossSum = 0.0, windowCount = 0
                                        var windowNames: [String] = []
                                        for offset in stride(from: window, to: end, by: settings.batchSize) {
                                            tracker.begin(stage: .preparingImage, index: offset + 1,
                                                completedImages: completedImagesBase + processedCount, now: clock())
                                            let wStart = clock()
                                            let prepared = try preparation.take()
                                            waitSeconds += clock() - wStart
                                            prepSeconds += prepared.preparationSeconds
                                            try submitNextIfAvailable()
                                            for idx in prepared.sampleIndices { try verifySample(trainingSamples[idx]) }
                                            windowNames.append(prepared.names)
                                            tracker.begin(stage: .training, image: prepared.names,
                                                index: min(offset + prepared.count, order.count), now: clock())
                                            if let auditSession = control.activeDatasetAuditDirectory() {
                                                try DatasetAuditWriter.recordDiffuseBatch(
                                                    sessionDir: auditSession,
                                                    epoch: immutableInherited.epochs + displayEpoch,
                                                    stage: stageName,
                                                    startOrder: prepared.offset + 1,
                                                    samples: prepared.items.map(\.sample),
                                                    crops: prepared.items.map(\.crop),
                                                    times: prepared.items.map(\.stratifiedTime),
                                                    targetMode: settings.targetMode,
                                                    isRefiner: isRefiner,
                                                    size: targetOutputSize,
                                                    inputChannels: architecture.product.inputChannels,
                                                    outputChannels: architecture.outputChannels,
                                                    input: prepared.input,
                                                    target: prepared.target,
                                                    cancellation: token
                                                )
                                            }
                                            let tStart = clock()
                                            let loss = try session.train(input: prepared.input, target: prepared.target,
                                                batchSize: prepared.count, height: targetOutputSize, width: targetOutputSize,
                                                weight: Float(prepared.count) / Float(end - window))
                                            trainSeconds += clock() - tStart
                                            guard loss.isFinite else { throw LoomError("Diffuse generator produced a non-finite loss.") }
                                            epochLossSum += Double(loss) * Double(prepared.count)
                                            processedCount += prepared.count
                                            windowLossSum += Double(loss) * Double(prepared.count)
                                            windowCount += prepared.count
                                        }
                                        try token.check()
                                        tracker.begin(stage: .optimizing, image: windowNames.joined(separator: ", "), now: clock())
                                        let oStart = clock()
                                        norm = try session.applyGradients(learningRate: rate)
                                        update += 1
                                        stageUpdate += 1
                                        optSeconds = clock() - oStart
                                        guard norm.isFinite else { throw LoomError("Diffuse generator produced a non-finite gradient norm.") }
                                        stepLoss = windowCount > 0 ? windowLossSum / Double(windowCount) : 0
                                    }

                                    let cap = options.gradientClipThreshold(updateCount: max(0, session.updateCount - 1))
                                    epochUpdates += 1
                                    normSum += norm
                                    peakNorm = max(peakNorm, norm)
                                    if cap > 0 && norm > cap { clippedUpdates += 1 }
                                    updateCursor(nextWindow: end)
                                    let cycleSeconds = clock() - cycleStart
                                    tracker.completeStep(stepInEpoch: epochUpdates, completedSteps: update,
                                        completedImages: completedImagesBase + processedCount, cycleSeconds: cycleSeconds,
                                        now: clock(), stepLoss: stepLoss, gradientNorm: norm,
                                        gpuSeconds: trainSeconds + optSeconds, waitSeconds: waitSeconds)
                                    let stageTag = stageName.map { $0 == "base" ? "Stage 1 Base · " : "Stage 2 Refiner · " } ?? ""
                                    emit(.init(type: "progress",
                                        message: "\(stageTag)Epoch \(immutableInherited.epochs + displayEpoch) of \(immutableInherited.epochs + totalRunEpochs) · step \(immutableInherited.updates + update) of \(immutableInherited.updates + totalRunUpdates) · \(totalRunUpdates - update) steps left",
                                        progress: Double(update) / Double(totalRunUpdates), epoch: displayEpoch,
                                        loss: epochLossSum / Double(max(1, processedCount)),
                                        learningRate: rate, stepLoss: stepLoss,
                                        update: update, totalUpdates: totalRunUpdates,
                                        gradientNorm: norm, gradientClipThreshold: cap,
                                        cycleTiming: TrainingCycleTiming(preparationSeconds: prepSeconds,
                                            preparationWaitSeconds: waitSeconds, trainingSeconds: trainSeconds,
                                            optimizerSeconds: optSeconds, totalSeconds: cycleSeconds)))
                                    if update == 1 && !control.hasPendingRequest {
                                        automaticCheckpoint("training", epochComplete: false)
                                    }
                                    try serviceCheckpointRequest()
                                }

                                lastLoss = epochLossSum / Double(max(1, processedCount))
                                var record: [String: Any] = [
                                    "epoch": displayEpoch,
                                    "loss": lastLoss,
                                    "learning_rate": lastRate,
                                    "update": update,
                                    "mean_gradient_norm": normSum / Double(max(1, epochUpdates)),
                                    "peak_gradient_norm": peakNorm,
                                    "clipped_updates": clippedUpdates,
                                    "optimizer_updates": epochUpdates,
                                    "gradient_clip_threshold": options.gradientClipThreshold(updateCount: max(0, session.updateCount - 1))
                                ]
                                if let stageName { record["stage"] = stageName }
                                history.append(record)
                                cursor = ExperimentalCheckpointCursor(
                                    epoch: stageEpoch + 1,
                                    nextWindow: 0,
                                    order: [],
                                    crops: [],
                                    sampleSeeds: [],
                                    epochLoss: 0,
                                    processedCount: 0,
                                    epochUpdates: 0,
                                    clippedUpdates: 0,
                                    gradientNormSum: 0,
                                    peakGradientNorm: 0,
                                    augmentation: augmentation,
                                    randomState: random.state,
                                    sourceFingerprint: fingerprint ?? "",
                                    stage: stageName
                                )
                                if (stageEpoch + 1) % settings.checkpointEveryEpochs == 0 || stageEpoch + 1 == stageEpochs {
                                    automaticCheckpoint("training", epochComplete: true)
                                }
                                if logBytesWritten > TrainingLogCompactor.activeRunByteLimit {
                                    logBytesWritten = TrainingLogCompactor.compactInPlace(
                                        log, at: logURL, preservingCompletedSteps: immutableInherited.updates + update
                                    )
                                }
                                let metricLabel = if architecture.flowSpec?.usesStructuralEdgeLoss == true {
                                    "EDM velocity and structural loss"
                                } else if architecture.flowSpec?.usesEDMPreconditioning == true {
                                    "EDM-weighted velocity MSE"
                                } else {
                                    isLegacy ? "velocity structure error" : "velocity MSE"
                                }
                                emit(.init(type: "epoch",
                                    message: "Epoch \(immutableInherited.epochs + displayEpoch) · \(metricLabel) \(lastLoss)",
                                    epoch: displayEpoch, loss: lastLoss,
                                    update: update, totalUpdates: totalRunUpdates))
                                try serviceCheckpointRequest()
                                try writeProgress("training")
                            }
                            try serviceCheckpointRequest()
                            if stageName == nil || isRefiner {
                                func verifySources(_ phase: String) throws {
                                    tracker.begin(stage: .verifyingSources, now: clock())
                                    emit(.init(type: "status", message: "Verifying original training maps \(phase) export…"))
                                    for sample in trainingSamples {
                                        try token.check()
                                        try serviceCheckpointRequest()
                                        try verifySample(sample)
                                    }
                                    try immutableProofs.verifyAll(cancellation: token) { _ in try serviceCheckpointRequest() }
                                    try serviceCheckpointRequest()
                                    try token.check()
                                }
                                try verifySources("before")
                                tracker.begin(stage: .exporting, now: clock())
                                let finalWeights = try selectedStageWeights()
                                try NativeWeights.write(finalWeights, to: weights, metadata: [
                                    "architecture": architecture.identifier, "dataset": datasetID,
                                    "updates": String(update + immutableInherited.updates), "seed": String(settings.seed)])
                                let exportSize = architecture.isFlowV2 ? targetOutputSize : max(1024, targetOutputSize)
                                let compiled = try NativeCoreML.export(weights: finalWeights, architecture: architecture,
                                    imageSize: exportSize, to: coreML)
                                try? FileManager.default.removeItem(at: compiled)
                                try verifySources("after")
                                automaticCheckpoint("completed", epochComplete: true)
                                try writeProgress("completed")
                                tracker.begin(stage: .completed, now: clock())
                            }
                            return try selectedStageWeights()
                        } catch is TrainingSavedStop {
                            preparation.close()
                            try? writeProgress("saved_stopped")
                            tracker.begin(stage: .stopped, now: clock())
                            emit(.init(type: "saved_stopped",
                                       message: "Training stopped after saving checkpoint at total update \(immutableInherited.updates + update)",
                                       update: update, totalUpdates: totalRunUpdates))
                            throw TrainingSavedStop(runID: runID)
                        } catch is CancellationError {
                            preparation.close()
                            if update > 0 { try? checkpoint("cancelled", epochComplete: false) }
                            try? writeProgress("cancelled")
                            tracker.begin(stage: .stopped, now: clock())
                            emit(.init(type: "stopped", message: "Diffuse generator training stopped",
                                       update: update, totalUpdates: totalRunUpdates))
                            throw CancellationError()
                        }
                    }

                    var baseWeightsSHA: String? = nil
                    var baseCoreMLSHA: String? = nil
                    if isCascaded {
                        let baseSize = settings.baseSize
                        if resumingRefiner, let bundle = immutableBaseBundle {
                            try FileManager.default.copyItem(at: bundle.weightsURL, to: baseWeightsURL)
                            try FileManager.default.copyItem(at: bundle.coreMLURL, to: baseCoreMLURL)
                            baseWeightsSHA = bundle.weightsSHA
                            baseCoreMLSHA = bundle.coreMLSHA
                        } else {
                            let stage1Weights = try runStage(
                                architecture: primaryArch,
                                stageName: "base",
                                isCascadeBase: true,
                                isRefiner: false,
                                stageEpochs: settings.epochs,
                                epochOffset: 0,
                                targetOutputSize: baseSize,
                                initial: initialPrimary,
                                restoringCursor: immutableCursor,
                                seedOffset: 0,
                                baseWeightsSHA: nil,
                                baseCoreMLSHA: nil
                            )
                            emit(.init(type: "status", message: "Exporting Stage 1 base model before starting Stage 2 refiner…",
                                       update: update, totalUpdates: totalRunUpdates))
                            try NativeWeights.write(stage1Weights, to: baseWeightsURL, metadata: [
                                "architecture": primaryArch.identifier, "dataset": datasetID,
                                "updates": String(update + immutableInherited.updates), "seed": String(settings.seed)])
                            let compiledBase = try NativeCoreML.export(weights: stage1Weights, architecture: primaryArch,
                                                                       imageSize: baseSize, to: baseCoreMLURL)
                            try? FileManager.default.removeItem(at: compiledBase)
                            baseWeightsSHA = try NativeFileHash.sha256(baseWeightsURL)
                            baseCoreMLSHA = try NativeFileHash.sha256(baseCoreMLURL)
                        }

                        _ = try runStage(
                            architecture: refinerArch!,
                            stageName: "refiner",
                            isCascadeBase: false,
                            isRefiner: true,
                            stageEpochs: settings.refinerEpochs,
                            epochOffset: settings.epochs,
                            targetOutputSize: settings.imageSize,
                            initial: initialRefiner,
                            restoringCursor: resumingRefiner ? immutableCursor : nil,
                            seedOffset: settings.epochs,
                            baseWeightsSHA: baseWeightsSHA,
                            baseCoreMLSHA: baseCoreMLSHA
                        )
                    } else {
                        _ = try runStage(
                            architecture: primaryArch,
                            stageName: nil,
                            isCascadeBase: false,
                            isRefiner: false,
                            stageEpochs: settings.epochs,
                            epochOffset: 0,
                            targetOutputSize: settings.imageSize,
                            initial: initialPrimary,
                            restoringCursor: immutableCursor,
                            seedOffset: 0,
                            baseWeightsSHA: nil,
                            baseCoreMLSHA: nil
                        )
                    }

                    if logBytesWritten > UInt64(TrainingLogCompactor.retainedByteLimit) {
                        logBytesWritten = TrainingLogCompactor.compactInPlace(
                            log, at: logURL, preservingCompletedSteps: immutableInherited.updates + update
                        )
                    }
                    return (update, lastLoss, history.count, baseWeightsSHA, baseCoreMLSHA)
                }.value
            } onCancel: { token.cancel() }

            try token.check()
            let currentPlan = try discoverPlan()
            guard currentPlan.samples == trainingSamples,
                  stamps.allSatisfy({ FileStamp.stat($0.key.path)?.sameContent(as: $0.value) == true }) else {
                throw LoomError("Diffuse generator membership changed during training. Refresh and train again.")
            }
            let samplerID = DiffuseFlowV2.samplerIdentifier(for: finalArch)
            let run = DiffuseGeneratorRun(id: runID, projectID: document.id, datasetID: datasetID, category: category,
                settings: settings, createdAt: runMetadata.createdAt, materialCount: plan.materialCount,
                sourceImageCount: plan.sourceImageCount, updates: result.updates + inherited.updates, loss: result.loss,
                weightsSHA256: try NativeFileHash.sha256(weights), coreMLSHA256: try NativeFileHash.sha256(coreML),
                architecture: finalArch.identifier, product: finalArch.mapKind, sampler: samplerID,
                requestedSeed: requestedSeed, label: cleanLabel, lineage: preparedLineage,
                epochsCompleted: result.epochs, priorEpochs: inherited.epochs, priorUpdates: inherited.updates,
                baseWeightsSHA256: result.baseWeightsSHA, baseCoreMLSHA256: result.baseCoreMLSHA,
                baseArchitecture: refinerArch != nil ? primaryArch.identifier : nil,
                baseProduct: refinerArch != nil ? primaryArch.mapKind : nil,
                architectureMode: settings.architectureMode, targetMode: settings.targetMode)
            try Task.checkCancellation()
            try encoder.encode(run).write(to: folder.appendingPathComponent("generator.json"), options: .atomic)
            runMetadata.status = "completed"
            try? ExperimentalRunFiles.writeRunMetadata(runMetadata, to: folder)
            progress(.init(type: "summary", message: "Saved \(category) \(settings.architectureMode.shortName) generator · \(run.updates) updates", progress: 1))
            return run
        } catch {
            runMetadata.status = error is TrainingSavedStop ? "saved_stopped" : error is CancellationError ? "cancelled" : "failed"
            try? ExperimentalRunFiles.writeRunMetadata(runMetadata, to: folder)
            throw error
        }
    }

    public func generateDiffuse(runID: String, source: TrainingWeightSource = .model,
                                checkpointID: String? = nil,
                                seed: Int, size: Int, steps: Int,
                                progress: @escaping @Sendable (TrainingEvent) -> Void) async throws -> URL {
        let result = try await generateMaterial(runID: runID, source: source, checkpointID: checkpointID,
                                                seed: seed, size: size, steps: steps,
                                                exportLinearEXR: true, progress: progress)
        return result.diffusePNG
    }

    public func generateMaterial(runID: String, source: TrainingWeightSource = .model,
                                 checkpointID: String? = nil,
                                 seed: Int, size: Int, steps: Int,
                                 exportLinearEXR: Bool = true,
                                 progress: @escaping @Sendable (TrainingEvent) -> Void) async throws -> DiffuseGenerationResult {
        guard UUID(uuidString: runID) != nil, seed >= -1,
              [1024, 2048].contains(size), (2...128).contains(steps) else {
            throw LoomError("Choose a saved generator, 1K or 2K, 2–128 steps and a seed of −1 or greater.")
        }
        let test = try beginModelTest()
        defer { endModelTest(test) }
        let folder = try ExperimentalRunFiles.runDirectory(
            runID, projectFolder: projectFolder, subdirectory: ExperimentalRunFiles.diffuseSubdirectory
        )
        let selectedWeightsURL: URL
        let baseWeightsURL: URL?
        let settings: DiffuseGeneratorSettings
        let category: String
        let stage: String?
        let recordedPrimaryArch: String?
        let recordedRefinerArch: String?

        switch source {
        case .model:
            let run = try DiffuseGeneratorRun.load(from: folder, projectID: document.id)
            let weights = folder.appendingPathComponent("weights.safetensors")
            let model = folder.appendingPathComponent("generator.mlmodel")
            try ManagedArtifactFiles.regularUnlinked(weights)
            try ManagedArtifactFiles.regularUnlinked(model)
            guard try NativeFileHash.sha256(weights) == run.weightsSHA256,
                  try NativeFileHash.sha256(model) == run.coreMLSHA256 else {
                throw LoomError("The selected diffuse generator files have changed.")
            }
            if run.resolvedArchitectureMode == .cascaded {
                guard let baseWSHA = run.baseWeightsSHA256, let baseCSHA = run.baseCoreMLSHA256 else {
                    throw LoomError("The cascaded generator is missing its Stage 1 base model checksums.")
                }
                let baseW = folder.appendingPathComponent("base-weights.safetensors")
                let baseC = folder.appendingPathComponent("base.mlmodel")
                try ManagedArtifactFiles.regularUnlinked(baseW)
                try ManagedArtifactFiles.regularUnlinked(baseC)
                guard try NativeFileHash.sha256(baseW) == baseWSHA,
                      try NativeFileHash.sha256(baseC) == baseCSHA else {
                    throw LoomError("The Stage 1 base model files have changed.")
                }
                baseWeightsURL = baseW
                stage = "refiner"
                recordedPrimaryArch = run.baseArchitecture
                    ?? DiffuseGeneratorSettings.matchingBaseIdentifier(forRefinerIdentifier: run.architecture, targetMode: run.resolvedTargetMode)
                recordedRefinerArch = run.architecture
            } else {
                baseWeightsURL = nil
                stage = nil
                recordedPrimaryArch = run.architecture
                recordedRefinerArch = nil
            }
            selectedWeightsURL = weights
            settings = run.normalizedSettings
            category = run.category
        case .checkpoint:
            let descriptor = try ExperimentalRunFiles.checkpointDescriptor(
                in: folder, projectID: document.id,
                expectedProducts: DiffuseGeneratorRun.validProducts,
                expectedArchitectures: DiffuseGeneratorRun.validArchitectures,
                checkpointID: checkpointID
            )
            let recordedArch = descriptor["architecture"] as? String
            guard let decodedSettings = ExperimentalRunFiles.decodeSettings(DiffuseGeneratorSettings.self, from: descriptor["settings"]),
                  let name = descriptor["dataset_name"] as? String else {
                throw LoomError("The selected diffuse generator checkpoint is incomplete.")
            }
            let normalizedSettings = decodedSettings.normalized(forRecordedArchitecture: recordedArch)
            let chosen = try ExperimentalRunFiles.selectWeights(
                from: folder, descriptor: descriptor,
                useEMAWeights: normalizedSettings.useEMA && normalizedSettings.exportEMAWeights
            )
            let ckptStage = descriptor["stage"] as? String
            if normalizedSettings.architectureMode == .cascaded && ckptStage == "refiner" {
                guard let baseWeightsPath = descriptor["base_weights_path"] as? String,
                      let baseWeightsSHA = descriptor["base_weights_sha256"] as? String else {
                    throw LoomError("The Stage 2 checkpoint is missing its Stage 1 base model reference.")
                }
                let baseW = try TrainingRunFiles.containedFile(baseWeightsPath, directory: folder)
                guard try NativeFileHash.sha256(baseW) == baseWeightsSHA else {
                    throw LoomError("The Stage 1 base model checksum changed.")
                }
                baseWeightsURL = baseW
                recordedPrimaryArch = (descriptor["base_architecture"] as? String)
                    ?? DiffuseGeneratorSettings.matchingBaseIdentifier(forRefinerIdentifier: recordedArch, targetMode: normalizedSettings.targetMode)
                recordedRefinerArch = recordedArch
            } else if normalizedSettings.architectureMode == .cascaded {
                baseWeightsURL = nil
                recordedPrimaryArch = recordedArch
                recordedRefinerArch = DiffuseGeneratorSettings.matchingRefinerIdentifier(
                    forBaseIdentifier: recordedArch, targetMode: normalizedSettings.targetMode
                )
            } else {
                baseWeightsURL = nil
                recordedPrimaryArch = recordedArch
                recordedRefinerArch = nil
            }
            selectedWeightsURL = chosen.url
            settings = normalizedSettings
            category = name
            stage = ckptStage
        }

        let number = seed == -1 ? Int.random(in: 0...Int(Int32.max)) : seed
        let samplesRoot = folder.appendingPathComponent("samples", isDirectory: true)
        try FileManager.default.createDirectory(at: samplesRoot, withIntermediateDirectories: true)
        let tag = UUID().uuidString.prefix(6)

        let primaryArch = try settings.primaryArchitecture(recordedIdentifier: recordedPrimaryArch)
        let refinerArch = try settings.refinerArchitecture(recordedIdentifier: recordedRefinerArch)
        let isBasePreview = settings.architectureMode == .cascaded && stage != "refiner"
        let outSide = isBasePreview ? (size / 4) : size
        let cancellation = test.cancellation
        let isJointPBR = settings.targetMode == .jointPBR

        let outputDirectory: URL
        let diffusePNG: URL
        let diffuseEXR: URL?
        let normalEXR: URL?
        let normalPreviewPNG: URL?
        let roughnessEXR: URL?
        let roughnessPreviewPNG: URL?
        let heightEXR: URL?
        let heightPreviewPNG: URL?

        if isJointPBR {
            let bundleName = "pbr-\(outSide)-\(steps)-\(number)-\(tag)"
            outputDirectory = samplesRoot.appendingPathComponent(bundleName, isDirectory: true)
            try FileManager.default.createDirectory(at: outputDirectory, withIntermediateDirectories: true)
            diffusePNG = outputDirectory.appendingPathComponent("diffuse.png")
            diffuseEXR = exportLinearEXR ? outputDirectory.appendingPathComponent("diffuse-linear.exr") : nil
            normalEXR = outputDirectory.appendingPathComponent("normal.exr")
            normalPreviewPNG = outputDirectory.appendingPathComponent("normal-preview.png")
            roughnessEXR = outputDirectory.appendingPathComponent("roughness.exr")
            roughnessPreviewPNG = outputDirectory.appendingPathComponent("roughness-preview.png")
            heightEXR = outputDirectory.appendingPathComponent("height.exr")
            heightPreviewPNG = outputDirectory.appendingPathComponent("height-preview.png")
        } else {
            outputDirectory = samplesRoot
            diffusePNG = samplesRoot.appendingPathComponent("diffuse-\(outSide)-\(steps)-\(number)-\(tag).png")
            diffuseEXR = exportLinearEXR ? samplesRoot.appendingPathComponent("diffuse-\(outSide)-\(steps)-\(number)-\(tag)-linear.exr") : nil
            normalEXR = nil; normalPreviewPNG = nil
            roughnessEXR = nil; roughnessPreviewPNG = nil
            heightEXR = nil; heightPreviewPNG = nil
        }

        try await test.run {
            let generatedChannels: [Float]
            if settings.architectureMode == .legacyCompact {
                let session = try NativeTrainingSession(architecture: primaryArch,
                    options: NativeTrainingOptions(scalarLoss: .linearDetailV1), seed: 0,
                    weights: NativeWeights.read(from: selectedWeightsURL), cancellation: cancellation)
                let unitRGB = try DiffuseFlow.generate(session: session, seed: number, side: size, steps: steps,
                                                       cancellation: cancellation, progress: progress)
                generatedChannels = unitRGB.map { $0 * 2 - 1 }
            } else if settings.architectureMode == .singleStep {
                let options = try NativeTrainingOptions(scalarLoss: .flowVelocityMSEV2)
                let session = try NativeTrainingSession(architecture: primaryArch, options: options, seed: 0,
                    weights: NativeWeights.read(from: selectedWeightsURL), cancellation: cancellation)
                generatedChannels = try DiffuseFlowV2.generateSigned(
                    session: session, seed: number, side: size, steps: steps,
                    dataChannels: settings.targetMode.dataChannels, conditioning: nil, isRefiner: false,
                    isCascadeBase: false, version: DiffuseFlowV2.scheduleVersion(for: primaryArch),
                    velocityDenomMin: primaryArch.flowSpec?.velocityDenomMin ?? 0.05,
                    progressPrefix: isJointPBR ? "Generating PBR" : "Generating diffuse",
                    cancellation: cancellation, progress: progress)
            } else if isBasePreview {
                let options = try NativeTrainingOptions(scalarLoss: .flowVelocityMSEV2)
                let baseSession = try NativeTrainingSession(architecture: primaryArch, options: options, seed: 0,
                    weights: NativeWeights.read(from: selectedWeightsURL), cancellation: cancellation)
                generatedChannels = try DiffuseFlowV2.generateSigned(
                    session: baseSession, seed: number, side: outSide, steps: steps,
                    dataChannels: settings.targetMode.dataChannels, conditioning: nil, isRefiner: false,
                    isCascadeBase: true, version: DiffuseFlowV2.scheduleVersion(for: primaryArch),
                    velocityDenomMin: primaryArch.flowSpec?.velocityDenomMin ?? 0.05,
                    progressPrefix: "Generating Stage 1 base preview",
                    cancellation: cancellation, progress: progress)
            } else {
                guard let baseWeightsURL, let refinerArch else {
                    throw LoomError("Cascaded generation requires both Stage 1 base and Stage 2 refiner models.")
                }
                let options = try NativeTrainingOptions(scalarLoss: .flowVelocityMSEV2)
                let baseSession = try NativeTrainingSession(architecture: primaryArch, options: options, seed: 0,
                    weights: NativeWeights.read(from: baseWeightsURL), cancellation: cancellation)
                let baseSide = size / 4
                let rawBaseSigned = try DiffuseFlowV2.generateSigned(
                    session: baseSession, seed: number, side: baseSide, steps: steps,
                    dataChannels: settings.targetMode.dataChannels, conditioning: nil, isRefiner: false,
                    isCascadeBase: true, version: DiffuseFlowV2.scheduleVersion(for: primaryArch),
                    velocityDenomMin: primaryArch.flowSpec?.velocityDenomMin ?? 0.05,
                    progressPrefix: "Stage 1 base", progressRange: 0.0...0.45,
                    cancellation: cancellation, progress: progress)
                let baseSigned = (primaryArch.isFlowV23 || primaryArch.isFlowV24)
                    ? rawBaseSigned.map { min(1, max(-1, $0)) }
                    : rawBaseSigned
                let condUp = DiffuseFlowV2.upsampleBilinearCircular4x(
                    nchw: baseSigned, channels: settings.targetMode.dataChannels, baseSize: baseSide
                )
                let refinerSession = try NativeTrainingSession(architecture: refinerArch, options: options, seed: 0,
                    weights: NativeWeights.read(from: selectedWeightsURL), cancellation: cancellation)
                let refinerSeed = Int(truncatingIfNeeded: UInt64(bitPattern: Int64(number)) ^ 0xa0761d6478bd642f) & Int(Int32.max)
                generatedChannels = try DiffuseFlowV2.generateSigned(
                    session: refinerSession, seed: refinerSeed, side: size, steps: steps,
                    dataChannels: settings.targetMode.dataChannels, conditioning: condUp, isRefiner: true,
                    isCascadeBase: false, version: DiffuseFlowV2.scheduleVersion(for: refinerArch),
                    velocityDenomMin: refinerArch.flowSpec?.velocityDenomMin ?? 0.05,
                    progressPrefix: "Stage 2 refiner", progressRange: 0.45...1.0,
                    cancellation: cancellation, progress: progress)
            }

            try cancellation.check()
            let area = outSide * outSide
            let diffuseSRGB = (0..<(3 * area)).map { min(1, max(0, 0.5 * (generatedChannels[$0] + 1))) }
            try ModelTestImage.writePNG(diffuseSRGB, channels: 3, width: outSide, height: outSide, to: diffusePNG, cancellation: cancellation)
            if let diffuseEXR {
                let diffuseLinear = diffuseSRGB.map(DiffuseFlowV2.sRGBToLinear)
                try NativeFloatEXR.write(diffuseLinear, channels: 3, width: outSide, height: outSide, to: diffuseEXR, cancellation: cancellation)
            }
            if isJointPBR {
                var normalUnit = [Float](repeating: 0, count: 3 * area)
                for p in 0..<area {
                    let nx = generatedChannels[3 * area + p]
                    let ny = generatedChannels[4 * area + p]
                    let nz = generatedChannels[5 * area + p]
                    let length = max(sqrt(nx * nx + ny * ny + nz * nz), 1e-6)
                    normalUnit[p] = nx / length * 0.5 + 0.5
                    normalUnit[area + p] = ny / length * 0.5 + 0.5
                    normalUnit[2 * area + p] = nz / length * 0.5 + 0.5
                }
                if let normalEXR, let normalPreviewPNG {
                    try NativeFloatEXR.write(normalUnit, channels: 3, width: outSide, height: outSide, to: normalEXR, cancellation: cancellation)
                    try ModelTestImage.writePNG(normalUnit, channels: 3, width: outSide, height: outSide, to: normalPreviewPNG, clampPreview: true, cancellation: cancellation)
                }
                if let roughnessEXR, let roughnessPreviewPNG {
                    let rough = (0..<area).map { min(1, max(0, 0.5 * (generatedChannels[6 * area + $0] + 1))) }
                    try NativeFloatEXR.write(rough, channels: 1, width: outSide, height: outSide, to: roughnessEXR, cancellation: cancellation)
                    try ModelTestImage.writePNG(rough, channels: 1, width: outSide, height: outSide, to: roughnessPreviewPNG, cancellation: cancellation)
                }
                if let heightEXR, let heightPreviewPNG {
                    let height = (0..<area).map { min(1, max(0, 0.5 * (generatedChannels[7 * area + $0] + 1))) }
                    try NativeFloatEXR.write(height, channels: 1, width: outSide, height: outSide, to: heightEXR, cancellation: cancellation)
                    try ModelTestImage.writePNG(height, channels: 1, width: outSide, height: outSide, to: heightPreviewPNG, cancellation: cancellation)
                }
            }
        }

        let summaryKind = isJointPBR ? "PBR bundle" : (exportLinearEXR ? "16-bit PNG + 32-bit EXR" : "16-bit PNG")
        let previewNote = isBasePreview ? " (Stage 1 base preview)" : ""
        progress(.init(type: "summary", message: "Saved \(category) · seed \(number) · \(outSide) × \(outSide) · \(summaryKind)\(previewNote)", progress: 1))
        return DiffuseGenerationResult(
            runID: runID,
            outputDirectory: outputDirectory,
            diffusePNG: diffusePNG,
            diffuseLinearEXR: diffuseEXR,
            normalEXR: normalEXR,
            normalPreviewPNG: normalPreviewPNG,
            roughnessEXR: roughnessEXR,
            roughnessPreviewPNG: roughnessPreviewPNG,
            heightEXR: heightEXR,
            heightPreviewPNG: heightPreviewPNG,
            width: outSide,
            height: outSide,
            seed: number,
            isBaseStagePreview: isBasePreview
        )
    }
}
