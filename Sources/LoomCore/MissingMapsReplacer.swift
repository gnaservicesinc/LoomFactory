import CryptoKit
import Foundation
import LoomNative

public enum MissingMapsTrainingMode: String, Codable, CaseIterable, Sendable, Identifiable {
    case anyMissing = "any-missing"
    case missingOne = "missing-one"
    case missingOneOrTwo = "missing-one-or-two"
    case geometryToDiffuse = "geometry-to-diffuse"

    public var id: String { rawValue }
    public var displayName: String {
        switch self {
        case .anyMissing: "Any 1, 2, or 3 missing maps"
        case .missingOne: "Any 1 missing map"
        case .missingOneOrTwo: "Any 1 or 2 missing maps"
        case .geometryToDiffuse: "Normal + Roughness + Height → Diffuse"
        }
    }
}

public struct MissingMapsSettings: Codable, Equatable, Sendable {
    public var imageSize = 1024
    /// One selects each material's smallest aligned 4-map grid; two through
    /// five also allow grids up to 2x, 4x, 8x and 16x that size. Zero keeps
    /// all aligned local grids.
    public var sourceResolutionLevels = 0
    public var cropsPerHighResImage = 1
    public var epochs = 10
    public var batchSize = 1
    public var gradientAccumulationSteps = 1
    public var width = 32
    public var mode: MissingMapsTrainingMode = .anyMissing
    public var optimizer: TrainingOptimizer = .adamW
    public var learningRate = 0.0001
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
    public var warmupUpdates = 0
    public var minimumLearningRateRatio = 0.05
    public var shuffleEachEpoch = true
    public var flipCrops = true
    public var augmentationRefresh: TrainingRefresh = .perEpoch
    public var device: TrainingDevice = .automatic
    public var validationFraction = 0.0
    public var validationSeed = 42
    public var validationCropsPerImage = 1
    public var earlyStoppingPatience = 0
    public var exportBestWeights = false
    public var checkpointEveryEpochs = 1
    public var useEMA = true
    public var emaDecay = 0.995
    public var exportEMAWeights = true
    public var cacheImagesInMemory = true
    public var imageCacheLimitMB = TrainingSettings.recommendedImageCacheLimitMB
    public var seed = -1

    public init() {}

    /// Seeds Missing Maps defaults from the project's Training tab settings,
    /// preserving all local resolution levels (unless 16K/level 5 is explicitly selected)
    /// and disabling validation holdout so all category sets train out of the box.
    public static func seeded(from training: TrainingSettings) -> MissingMapsSettings {
        var result = MissingMapsSettings()
        result.imageSize = [1024, 2048, 4096].contains(training.imageSize) ? training.imageSize : 1024
        result.sourceResolutionLevels = training.sourceResolutionLevels == 5 ? 5 : 0
        result.cropsPerHighResImage = training.cropsPerHighResImage
        result.epochs = training.epochs
        result.batchSize = training.batchSize
        result.gradientAccumulationSteps = training.gradientAccumulationSteps
        result.shuffleEachEpoch = training.shuffleEachEpoch
        result.flipCrops = training.flipCrops
        result.augmentationRefresh = training.augmentationRefresh
        result.device = training.device
        result.cacheImagesInMemory = training.cacheImagesInMemory
        result.imageCacheLimitMB = training.imageCacheLimitMB
        result.checkpointEveryEpochs = training.checkpointEveryEpochs
        result.seed = training.seed
        if training.isCompactArchitecture {
            result.width = training.modelWidth
            result.optimizer = training.optimizer
            result.learningRate = training.learningRate
            result.learningRateSchedule = training.learningRateSchedule
            result.warmupEpochs = training.warmupEpochs
            result.warmupUpdates = training.warmupUpdates
            result.minimumLearningRateRatio = training.minimumLearningRateRatio
            result.weightDecay = training.weightDecay
            result.excludeNormAndBiasFromWeightDecay = training.excludeNormAndBiasFromWeightDecay
            result.beta1 = training.beta1
            result.beta2 = training.beta2
            result.momentum = training.momentum
            result.gradientClipPolicy = training.gradientClipPolicy
            result.gradientClipNorm = training.gradientClipNorm
            result.gradientClipWarmupStartNorm = training.gradientClipWarmupStartNorm
            result.gradientClipWarmupUpdates = training.gradientClipWarmupUpdates
            result.useEMA = training.useEMA
            result.emaDecay = training.emaDecay
            result.exportEMAWeights = training.exportEMAWeights
        }
        result.validationFraction = 0
        result.earlyStoppingPatience = 0
        result.exportBestWeights = false
        return result
    }

    public var effectiveBatchSize: Int {
        guard (1...64).contains(batchSize), (1...1024).contains(gradientAccumulationSteps) else { return 0 }
        return batchSize * gradientAccumulationSteps
    }

    public func batchesPerEpoch(pairCount: Int) -> Int {
        guard pairCount > 0, (1...64).contains(batchSize) else { return 0 }
        return (pairCount - 1) / batchSize + 1
    }

    public func optimizerStepsPerEpoch(pairCount: Int) -> Int {
        guard pairCount > 0, effectiveBatchSize > 0 else { return 0 }
        return (pairCount - 1) / effectiveBatchSize + 1
    }

    public func parameterCount() -> Int {
        guard (8...256).contains(width) else { return 0 }
        return (try? NativeArchitecture(mapKind: NativeModelProduct.missingMapsReplacer.rawValue,
            width: width, blocks: 1, identifier: NativeArchitecture.missingMapsCompactIdentifier).parameterCount) ?? 0
    }

    enum CodingKeys: String, CodingKey {
        case imageSize, sourceResolutionLevels, cropsPerHighResImage, epochs, batchSize, gradientAccumulationSteps
        case width, mode, optimizer, learningRate, weightDecay, excludeNormAndBiasFromWeightDecay
        case beta1, beta2, momentum, gradientClipPolicy, gradientClipNorm, gradientClipWarmupStartNorm, gradientClipWarmupUpdates
        case learningRateSchedule, warmupEpochs, warmupUpdates, minimumLearningRateRatio
        case shuffleEachEpoch, flipCrops, augmentationRefresh, device
        case validationFraction, validationSeed, validationCropsPerImage, earlyStoppingPatience, exportBestWeights, checkpointEveryEpochs
        case useEMA, emaDecay, exportEMAWeights, cacheImagesInMemory, imageCacheLimitMB, seed
    }

    private enum LegacyCodingKeys: String, CodingKey {
        case cropSize, samplesPerMaterial
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let legacy = try decoder.container(keyedBy: LegacyCodingKeys.self)
        let d = MissingMapsSettings()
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
        epochs = try c.decodeIfPresent(Int.self, forKey: .epochs) ?? d.epochs
        batchSize = try c.decodeIfPresent(Int.self, forKey: .batchSize) ?? d.batchSize
        gradientAccumulationSteps = try c.decodeIfPresent(Int.self, forKey: .gradientAccumulationSteps) ?? d.gradientAccumulationSteps
        width = try c.decodeIfPresent(Int.self, forKey: .width) ?? d.width
        mode = try c.decodeIfPresent(MissingMapsTrainingMode.self, forKey: .mode) ?? d.mode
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
        flipCrops = try c.decodeIfPresent(Bool.self, forKey: .flipCrops) ?? d.flipCrops
        augmentationRefresh = try c.decodeIfPresent(TrainingRefresh.self, forKey: .augmentationRefresh) ?? d.augmentationRefresh
        device = try c.decodeIfPresent(TrainingDevice.self, forKey: .device) ?? d.device
        validationFraction = try c.decodeIfPresent(Double.self, forKey: .validationFraction) ?? d.validationFraction
        validationSeed = try c.decodeIfPresent(Int.self, forKey: .validationSeed) ?? d.validationSeed
        validationCropsPerImage = try c.decodeIfPresent(Int.self, forKey: .validationCropsPerImage) ?? d.validationCropsPerImage
        earlyStoppingPatience = try c.decodeIfPresent(Int.self, forKey: .earlyStoppingPatience) ?? d.earlyStoppingPatience
        exportBestWeights = try c.decodeIfPresent(Bool.self, forKey: .exportBestWeights) ?? d.exportBestWeights
        checkpointEveryEpochs = try c.decodeIfPresent(Int.self, forKey: .checkpointEveryEpochs) ?? d.checkpointEveryEpochs
        useEMA = try c.decodeIfPresent(Bool.self, forKey: .useEMA) ?? d.useEMA
        emaDecay = try c.decodeIfPresent(Double.self, forKey: .emaDecay) ?? d.emaDecay
        exportEMAWeights = try c.decodeIfPresent(Bool.self, forKey: .exportEMAWeights) ?? d.exportEMAWeights
        cacheImagesInMemory = try c.decodeIfPresent(Bool.self, forKey: .cacheImagesInMemory) ?? d.cacheImagesInMemory
        imageCacheLimitMB = try c.decodeIfPresent(Int.self, forKey: .imageCacheLimitMB) ?? d.imageCacheLimitMB
        seed = try c.decodeIfPresent(Int.self, forKey: .seed) ?? d.seed
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(imageSize, forKey: .imageSize)
        try c.encode(sourceResolutionLevels, forKey: .sourceResolutionLevels)
        try c.encode(cropsPerHighResImage, forKey: .cropsPerHighResImage)
        try c.encode(epochs, forKey: .epochs)
        try c.encode(batchSize, forKey: .batchSize)
        try c.encode(gradientAccumulationSteps, forKey: .gradientAccumulationSteps)
        try c.encode(width, forKey: .width)
        try c.encode(mode, forKey: .mode)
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
        try c.encode(augmentationRefresh, forKey: .augmentationRefresh)
        try c.encode(device, forKey: .device)
        try c.encode(validationFraction, forKey: .validationFraction)
        try c.encode(validationSeed, forKey: .validationSeed)
        try c.encode(validationCropsPerImage, forKey: .validationCropsPerImage)
        try c.encode(earlyStoppingPatience, forKey: .earlyStoppingPatience)
        try c.encode(exportBestWeights, forKey: .exportBestWeights)
        try c.encode(checkpointEveryEpochs, forKey: .checkpointEveryEpochs)
        try c.encode(useEMA, forKey: .useEMA)
        try c.encode(emaDecay, forKey: .emaDecay)
        try c.encode(exportEMAWeights, forKey: .exportEMAWeights)
        try c.encode(cacheImagesInMemory, forKey: .cacheImagesInMemory)
        try c.encode(imageCacheLimitMB, forKey: .imageCacheLimitMB)
        try c.encode(seed, forKey: .seed)
    }

    public var validationIssue: String? {
        if !(32...8192).contains(imageSize) || imageSize % 8 != 0 {
            return "Training dimensions must be between 32 and 8,192 pixels and multiples of 8."
        }
        if !(0...5).contains(sourceResolutionLevels) {
            return "Source resolution levels must be one to five, or all available."
        }
        if !(1...16).contains(cropsPerHighResImage) {
            return "Crops per larger image must be between 1 and 16."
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
        if !(8...256).contains(width) {
            return "Channels must be 8–256 for Compact NAF v2.1."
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
        if !(0...1_000_000).contains(warmupUpdates) {
            return "Learning-rate warmup updates must be between 0 and 1,000,000."
        }
        if !minimumLearningRateRatio.isFinite || !(0...1).contains(minimumLearningRateRatio) {
            return "Minimum learning-rate ratio must be between zero and one."
        }
        if useEMA && (!emaDecay.isFinite || emaDecay < 0.5 || emaDecay >= 1.0) {
            return "EMA decay must be at least 0.5 and less than 1.0."
        }
        if !(1...9).contains(validationCropsPerImage) {
            return "Validation crops per larger image must be between 1 and 9."
        }
        if !validationFraction.isFinite || !(0...0.5).contains(validationFraction) {
            return "Validation must use between zero and 50% of the material folders."
        }
        if earlyStoppingPatience < 0 || earlyStoppingPatience > 100_000 {
            return "Early stopping patience must be zero to 100,000 epochs."
        }
        if earlyStoppingPatience > 0 && validationFraction == 0 {
            return "Enable held-out validation to use early stopping."
        }
        if !(1...100_000).contains(checkpointEveryEpochs) {
            return "Checkpoint frequency must be between one and 100,000 epochs."
        }
        if cacheImagesInMemory && (imageCacheLimitMB < 1 || imageCacheLimitMB > Int.max / (1024 * 1024)) {
            return "Image cache limit must be a positive number of MiB."
        }
        if !(-1...Int(Int32.max)).contains(seed) {
            return "Random seed must be -1 for a new system seed, or zero to 2,147,483,647."
        }
        if !(0...Int(Int32.max)).contains(validationSeed) {
            return "Validation seed must be between zero and 2,147,483,647."
        }
        return nil
    }

    var architecture: NativeArchitecture {
        get throws {
            if let issue = validationIssue { throw LoomError(issue) }
            return try NativeArchitecture(mapKind: NativeModelProduct.missingMapsReplacer.rawValue,
                                          width: width, blocks: 1,
                                          identifier: NativeArchitecture.missingMapsCompactIdentifier)
        }
    }
}

public struct MissingMapsQuadruple: Sendable, Equatable {
    public let folder: URL
    public let pairingKey: String
    public let category: String
    public let categoryID: String
    public let diffuse: SourceImage
    public let normal: SourceImage
    public let roughness: SourceImage
    public let depth: SourceImage

    public var width: Int { diffuse.width }
    public var height: Int { diffuse.height }

    static func eligible(from scopedImages: [SourceImage], imageSize: Int) -> [MissingMapsQuadruple] {
        let active = scopedImages.filter { !$0.ignored }
        let byCategoryAndFolder = Dictionary(grouping: active) { image -> String in
            let catID = image.category.map(ImageMetadataStore.categoryID) ?? ""
            let folder = image.url.deletingLastPathComponent().standardizedFileURL.path
            return "\(catID)|\(folder)"
        }
        var result: [MissingMapsQuadruple] = []
        for groupKey in byCategoryAndFolder.keys.sorted() {
            let members = byCategoryAndFolder[groupKey]!
            let folder = members[0].url.deletingLastPathComponent().standardizedFileURL
            guard let firstCat = members.compactMap(\.category).first(where: { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }) else {
                continue
            }
            let id = ImageMetadataStore.categoryID(firstCat)
            let byPair = Dictionary(grouping: members, by: \.pairingKey)
            for key in byPair.keys.sorted() {
                let group = byPair[key]!
                let diffs = group.filter { $0.role == .diffuse && $0.width >= imageSize && $0.height >= imageSize }
                    .sorted { $0.url.path < $1.url.path }
                for diff in diffs {
                    let norms = group.filter {
                        $0.role == .normal && $0.normalConvention?.lowercased() != "directx"
                            && $0.width == diff.width && $0.height == diff.height
                    }
                    let roughs = group.filter { $0.role == .roughness && $0.width == diff.width && $0.height == diff.height }
                    let depths = group.filter { $0.role == .depth && $0.width == diff.width && $0.height == diff.height }
                    guard norms.count == 1, roughs.count == 1, depths.count == 1 else { continue }
                    result.append(MissingMapsQuadruple(folder: folder, pairingKey: key,
                        category: diff.category ?? firstCat, categoryID: id,
                        diffuse: diff, normal: norms[0], roughness: roughs[0], depth: depths[0]))
                }
            }
        }
        return result.sorted { $0.diffuse.url.path < $1.diffuse.url.path }
    }
}

public struct MissingMapsPlan: Sendable, Equatable {
    public let categoryImageCount: Int
    public let sourceMaterialCount: Int
    public let ignoredSourceImageCount: Int
    public let eligibleCount: Int
    public let eligibleMaterialCount: Int
    public let trainingCount: Int
    public let validationCount: Int
    public var totalSampleCount: Int { trainingCount + validationCount }
    public var excludedCount: Int { eligibleCount - totalSampleCount }
    public let trainingMaterialCount: Int
    public let validationMaterialCount: Int
    public var unavailableMaterialCount: Int { sourceMaterialCount - trainingMaterialCount - validationMaterialCount }
    public var materialCount: Int { trainingMaterialCount + validationMaterialCount }
    public var sourceSetCount: Int { totalSampleCount }
    public var visitsPerEpoch: Int { epochTrainingVisits }
    public let epochTrainingVisits: Int
    public let epochValidationVisits: Int
    public let trainingSampleVisits: Int
    public let validationSampleVisits: Int
    public let batchesPerEpoch: Int
    public let totalBatches: Int
    public let optimizerStepsPerEpoch: Int
    public let totalOptimizerUpdates: Int
    public let resolutions: [TrainingResolutionPlan]
    public let training: [MissingMapsQuadruple]
    public let validation: [MissingMapsQuadruple]
    public var quadruples: [MissingMapsQuadruple] { training + validation }

    static func visitsPerEpoch(for item: MissingMapsQuadruple, imageSize: Int, highResMultiplier: Int) -> Int {
        TrainingSelectionMath.visitsPerEpoch(width: item.width, height: item.height,
                                             imageSize: imageSize, highResMultiplier: highResMultiplier)
    }

    public static func plan(images: [SourceImage], datasetID: String, settings: MissingMapsSettings,
                            sourceFolder: URL? = nil) -> Self {
        let scoped = images.filter { image in
            guard let cat = image.category?.trimmingCharacters(in: .whitespacesAndNewlines), !cat.isEmpty else {
                return false
            }
            return datasetID.isEmpty || ImageMetadataStore.categoryID(cat) == datasetID
        }
        let uniqueSources = Dictionary(grouping: scoped) { $0.url.standardizedFileURL }.values.compactMap(\.first)
        let sourceImageTotal = uniqueSources.count
        let sourceMaterials = Set(uniqueSources.map { $0.url.deletingLastPathComponent().standardizedFileURL }).count
        let ignoredCount = uniqueSources.filter(\.ignored).count

        let eligible = MissingMapsQuadruple.eligible(from: uniqueSources, imageSize: settings.imageSize)
        let eligibleMaterials = Set(eligible.map(\.folder)).count
        let selected = TrainingSelectionMath.selectSourceResolutions(items: eligible,
            levels: settings.sourceResolutionLevels, folder: \.folder, dimensions: { ($0.width, $0.height) })
        let split = TrainingSelectionMath.splitByMaterialFolder(items: selected, sourceFolder: sourceFolder,
            validationFraction: settings.validationFraction, validationSeed: settings.validationSeed, folder: \.folder)
        let trainVisits = split.training.reduce(0) {
            $0 + visitsPerEpoch(for: $1, imageSize: settings.imageSize, highResMultiplier: settings.cropsPerHighResImage)
        }
        let valVisits = split.validation.reduce(0) {
            $0 + visitsPerEpoch(for: $1, imageSize: settings.imageSize, highResMultiplier: settings.validationCropsPerImage)
        }
        let batches = settings.batchesPerEpoch(pairCount: trainVisits)
        let steps = settings.optimizerStepsPerEpoch(pairCount: trainVisits)
        let resolutionRows = TrainingSelectionMath.resolutionBreakdown(sourceImages: uniqueSources,
            eligible: eligible, training: split.training, validation: split.validation,
            dimensions: { ($0.width, $0.height) })
        return MissingMapsPlan(categoryImageCount: sourceImageTotal, sourceMaterialCount: sourceMaterials,
            ignoredSourceImageCount: ignoredCount, eligibleCount: eligible.count, eligibleMaterialCount: eligibleMaterials,
            trainingCount: split.training.count, validationCount: split.validation.count,
            trainingMaterialCount: split.trainingMaterials, validationMaterialCount: split.validationMaterials,
            epochTrainingVisits: trainVisits, epochValidationVisits: valVisits,
            trainingSampleVisits: TrainingSelectionMath.plannedVisits(trainVisits, epochs: settings.epochs),
            validationSampleVisits: TrainingSelectionMath.plannedVisits(valVisits, epochs: settings.epochs),
            batchesPerEpoch: batches, totalBatches: TrainingSelectionMath.plannedVisits(batches, epochs: settings.epochs),
            optimizerStepsPerEpoch: steps, totalOptimizerUpdates: TrainingSelectionMath.plannedVisits(steps, epochs: settings.epochs),
            resolutions: resolutionRows, training: split.training, validation: split.validation)
    }
}

public struct MissingMapsRun: Codable, Identifiable, Sendable, Equatable {
    public let id: String
    public let projectID: String
    public let datasetID: String
    public let category: String
    public let settings: MissingMapsSettings
    public let createdAt: Date
    public let materialCount: Int
    public var sourceImageCount: Int? = nil
    public let updates: Int
    public let loss: Double
    public var validationLoss: Double? = nil
    public let weightsSHA256: String
    public let coreMLSHA256: String
    public let architecture: String
    public let product: String
    public var requestedSeed: Int? = nil

    public static func saved(in project: ProjectSnapshot) -> [Self] {
        let folder = project.sourceURL.appendingPathComponent(".loom-factory/missing-map-replacers")
        let entries = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
        return entries.compactMap { entry -> Self? in
            guard let run = try? load(from: entry, projectID: project.projectID) else { return nil }
            return run
        }.sorted { $0.createdAt > $1.createdAt }
    }

    static func load(from folder: URL, projectID: String) throws -> Self {
        let file = folder.appendingPathComponent("replacer.json")
        try ManagedArtifactFiles.regularUnlinked(file)
        let run = try JSONDecoder().decode(Self.self, from: Data(contentsOf: file))
        let validCategory = run.datasetID.isEmpty ? run.category == "All categories"
            : run.datasetID == ImageMetadataStore.categoryID(run.category)
        guard run.id == folder.lastPathComponent, UUID(uuidString: run.id) != nil,
              run.projectID == projectID, run.product == NativeModelProduct.missingMapsReplacer.rawValue,
              run.architecture == NativeArchitecture.missingMapsCompactIdentifier,
              run.updates > 0, run.settings.seed >= 0, run.settings.validationIssue == nil,
              validCategory else {
            throw LoomError("Choose a compatible missing-maps model trained in this project.")
        }
        return run
    }
}

public struct MissingMapsResult: Sendable, Equatable {
    public let outputDirectory: URL
    public let generatedFiles: [MapRole: URL]
    public let previewFiles: [MapRole: URL]
    public let width: Int
    public let height: Int
}

enum MissingMapsFlow {
    /// Four-bit presence mask: bit 0 = diffuse, bit 1 = normal, bit 2 = roughness, bit 3 = depth.
    /// Value 1 means the map IS present; 0 means missing.
    static let allOneMissing = [0b1110, 0b1101, 0b1011, 0b0111]
    static let allTwoMissing = [0b1100, 0b1010, 0b1001, 0b0110, 0b0101, 0b0011]
    static let allThreeMissing = [0b1000, 0b0100, 0b0010, 0b0001]

    static func samplePresenceMask(mode: MissingMapsTrainingMode, random: inout FactoryRandom) -> Int {
        switch mode {
        case .geometryToDiffuse:
            return 0b1110
        case .missingOne:
            return allOneMissing[Int.random(in: 0..<allOneMissing.count, using: &random)]
        case .missingOneOrTwo:
            let pool = allOneMissing + allTwoMissing
            return pool[Int.random(in: 0..<pool.count, using: &random)]
        case .anyMissing:
            let pool = allOneMissing + allTwoMissing + allThreeMissing
            return pool[Int.random(in: 0..<pool.count, using: &random)]
        }
    }

    static func deterministicValidationSeed(validationSeed: Int, item: MissingMapsQuadruple,
                                            crop: NativeCropTransform, mode: MissingMapsTrainingMode) -> UInt64 {
        let digest = SHA256.hash(data: Data("\(validationSeed)|missing-val|\(item.diffuse.imageIDValue)|\(crop.x)|\(crop.y)|\(crop.size)|\(mode.rawValue)".utf8))
        return digest.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
    }

    static func trainingPair(_ sample: MissingMapsQuadruple, crop: NativeCropTransform, mode: MissingMapsTrainingMode,
                             cache: NativeImageCache, random: inout FactoryRandom,
                             cancellation: NativeCancellation) throws -> ([Float], [Float]) {
        let normPair = try NativeImages.pair(inputURL: sample.diffuse.url, targetURL: sample.normal.url,
            transform: crop, mapKind: "normal", normalConvention: sample.normal.normalConvention ?? "OpenGL",
            cancellation: cancellation, imageCache: cache)
        let roughPair = try NativeImages.pair(inputURL: sample.diffuse.url, targetURL: sample.roughness.url,
            transform: crop, mapKind: "roughness", cancellation: cancellation, imageCache: cache)
        let depthPair = try NativeImages.pair(inputURL: sample.diffuse.url, targetURL: sample.depth.url,
            transform: crop, mapKind: "depth", cancellation: cancellation, imageCache: cache)

        let diffuse = normPair.input.values
        let normal = normPair.target.values
        let roughness = roughPair.target.values
        let depth = depthPair.target.values
        let area = crop.size * crop.size
        let mask = samplePresenceMask(mode: mode, random: &random)
        let hasDiffuse = (mask & 0b0001) != 0
        let hasNormal = (mask & 0b0010) != 0
        let hasRoughness = (mask & 0b0100) != 0
        let hasDepth = (mask & 0b1000) != 0

        var input = [Float](repeating: 0, count: 12 * area)
        var target = [Float](repeating: 0, count: 8 * area)
        for i in 0..<(3 * area) { target[i] = diffuse[i] }
        for i in 0..<(3 * area) { target[3 * area + i] = normal[i] }
        for i in 0..<area { target[6 * area + i] = roughness[i] }
        for i in 0..<area { target[7 * area + i] = depth[i] }

        if hasDiffuse {
            for i in 0..<(3 * area) { input[i] = diffuse[i] }
            for i in 0..<area { input[8 * area + i] = 1 }
        } else {
            for i in 0..<(3 * area) { input[i] = 0.5 }
        }
        if hasNormal {
            for i in 0..<(3 * area) { input[3 * area + i] = normal[i] }
            for i in 0..<area { input[9 * area + i] = 1 }
        } else {
            for i in 0..<(2 * area) { input[3 * area + i] = 0.5 }
            for i in (2 * area)..<(3 * area) { input[3 * area + i] = 1.0 }
        }
        if hasRoughness {
            for i in 0..<area { input[6 * area + i] = roughness[i] }
            for i in 0..<area { input[10 * area + i] = 1 }
        } else {
            for i in 0..<area { input[6 * area + i] = 0.5 }
        }
        if hasDepth {
            for i in 0..<area { input[7 * area + i] = depth[i] }
            for i in 0..<area { input[11 * area + i] = 1 }
        } else {
            for i in 0..<area { input[7 * area + i] = 0.5 }
        }
        return (input, target)
    }
}

private extension SourceImage {
    var imageIDValue: String { id }
}

private struct MissingMapsVisit: Sendable {
    let quadrupleIndex: Int
    let repeatIndex: Int
    let repeatsPerEpoch: Int
}

private struct MissingMapsPreparedBatchItem: Sendable {
    let item: MissingMapsQuadruple
    let crop: NativeCropTransform
    let seed: UInt64
}

private struct MissingMapsPreparedBatch: Sendable {
    let input: [Float]
    let target: [Float]
    let count: Int
    let names: String
    let quadrupleIndices: [Int]
    let preparationSeconds: Double

    static func prepare(items: [MissingMapsPreparedBatchItem], quadrupleIndices: [Int], imageSize: Int,
                        mode: MissingMapsTrainingMode, cache: NativeImageCache,
                        cancellation: NativeCancellation) throws -> Self {
        let start = ProcessInfo.processInfo.systemUptime
        let area = imageSize * imageSize
        var input = [Float](), target = [Float]()
        input.reserveCapacity(items.count * 12 * area)
        target.reserveCapacity(items.count * 8 * area)
        for entry in items {
            try cancellation.check()
            var random = FactoryRandom(seed: entry.seed)
            let pair = try MissingMapsFlow.trainingPair(entry.item, crop: entry.crop, mode: mode,
                                                        cache: cache, random: &random, cancellation: cancellation)
            input.append(contentsOf: pair.0)
            target.append(contentsOf: pair.1)
        }
        let names = items.map { $0.item.folder.lastPathComponent + " / " + $0.item.diffuse.url.lastPathComponent }
            .joined(separator: ", ")
        return MissingMapsPreparedBatch(input: input, target: target, count: items.count,
            names: names, quadrupleIndices: quadrupleIndices,
            preparationSeconds: ProcessInfo.processInfo.systemUptime - start)
    }
}

private struct MissingMapsValidationVisit: Sendable {
    let item: MissingMapsQuadruple
    let crop: NativeCropTransform
    let seed: UInt64
}

extension LoomProject {
    public func trainMissingMapsReplacer(datasetID: String, settings requested: MissingMapsSettings,
                                         progress: @escaping @Sendable (TrainingEvent) -> Void) async throws -> MissingMapsRun {
        guard !operationActive else { throw LoomError("Finish the current operation before training a missing-maps model.") }
        let lease = try TrainingQueueLease.requireAvailable(projectFolder: projectFolder)
        defer { withExtendedLifetime(lease) {} }
        let token = NativeCancellation()
        activeTraining = token
        operationActive = true
        defer { activeTraining = nil; operationActive = false }

        let initialSnapshot = try snapshot()
        if !datasetID.isEmpty, initialSnapshot.closedCategories.contains(where: { $0.id == datasetID }) {
            throw LoomError("Reopen this category from Models before training a missing-maps model.")
        }

        var resolved = requested
        if resolved.seed == -1 { resolved.seed = Int.random(in: 0...Int(Int32.max)) }
        let settings = resolved
        let architecture = try settings.architecture

        let rootURL = sourceFolder
        func discoverPlan() throws -> MissingMapsPlan {
            MissingMapsPlan.plan(images: try scanImages(), datasetID: datasetID,
                                 settings: settings, sourceFolder: rootURL)
        }
        let plan = MissingMapsPlan.plan(images: initialSnapshot.images, datasetID: datasetID,
                                        settings: settings, sourceFolder: rootURL)
        let trainingItems = plan.training
        let validationItems = plan.validation
        guard !trainingItems.isEmpty else {
            throw LoomError("No aligned 4-map material sets (diffuse, OpenGL normal, roughness and depth) at least \(settings.imageSize) × \(settings.imageSize) were found.")
        }
        if settings.earlyStoppingPatience > 0 && validationItems.isEmpty {
            throw LoomError("Early stopping needs held-out sets from another material folder. Disable early stopping or add another aligned material folder.")
        }
        let source = plan.quadruples
        let categoryName = datasetID.isEmpty ? "All categories" : trainingItems[0].category
        var initialStamps: [URL: FileStamp] = [:]
        for item in source {
            for image in [item.diffuse, item.normal, item.roughness, item.depth] {
                guard let stamp = FileStamp.stat(image.url.path) else {
                    throw LoomError("A training image disappeared: \(image.url.lastPathComponent).")
                }
                initialStamps[image.url] = stamp
            }
        }
        let stamps = initialStamps
        let epochTemplate: [MissingMapsVisit] = trainingItems.indices.flatMap { idx in
            let repeats = MissingMapsPlan.visitsPerEpoch(for: trainingItems[idx], imageSize: settings.imageSize,
                                                         highResMultiplier: settings.cropsPerHighResImage)
            return (0..<repeats).map { MissingMapsVisit(quadrupleIndex: idx, repeatIndex: $0, repeatsPerEpoch: repeats) }
        }
        let validationVisits: [MissingMapsValidationVisit] = validationItems.flatMap { item in
            factoryValidationCrops(width: item.width, height: item.height,
                size: settings.imageSize, count: settings.validationCropsPerImage).map { crop in
                MissingMapsValidationVisit(item: item, crop: crop,
                    seed: MissingMapsFlow.deterministicValidationSeed(validationSeed: settings.validationSeed,
                                                                        item: item, crop: crop, mode: settings.mode))
            }
        }
        let runID = UUID().uuidString.lowercased()
        let folder = projectFolder.appendingPathComponent("missing-map-replacers/" + runID, isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(settings).write(to: folder.appendingPathComponent("settings.json"), options: .atomic)
        let weights = folder.appendingPathComponent("weights.safetensors")
        let bestWeightsURL = folder.appendingPathComponent("best.safetensors")
        let coreML = folder.appendingPathComponent("replacer.mlmodel")

        let result = try await withTaskCancellationHandler {
            try await Task.detached(priority: .userInitiated) {
                try token.check()
                func clock() -> Double { ProcessInfo.processInfo.systemUptime }
                let options = try NativeTrainingOptions(optimizer: settings.optimizer.rawValue,
                    weightDecay: settings.weightDecay, beta1: settings.beta1, beta2: settings.beta2,
                    momentum: settings.momentum, gradientClipNorm: settings.gradientClipNorm,
                    gradientClipPolicy: settings.gradientClipPolicy.rawValue,
                    gradientClipWarmupStartNorm: settings.gradientClipWarmupStartNorm,
                    gradientClipWarmupUpdates: settings.gradientClipWarmupUpdates,
                    scalarLoss: .linearDetailV1,
                    excludeNormAndBiasFromWeightDecay: settings.excludeNormAndBiasFromWeightDecay,
                    emaDecay: settings.useEMA ? settings.emaDecay : 0)
                let session = try NativeTrainingSession(architecture: architecture, options: options,
                    seed: UInt64(settings.seed), device: settings.device.rawValue, cancellation: token)
                let cache = NativeImageCache(policy: settings.cacheImagesInMemory
                    ? .bounded(byteLimit: settings.imageCacheLimitMB * 1024 * 1024) : .stream)
                let cropBytesPerBatch = max(1, settings.batchSize * settings.imageSize * settings.imageSize * 80)
                let prepDepth = min(16, max(2, (256 * 1024 * 1024) / cropBytesPerBatch))
                let preparation = NativePreparationPipeline<MissingMapsPreparedBatch>(cancellation: token, capacity: prepDepth)
                defer { preparation.close(); cache.clear(); NativeImages.clearDecodedPixelCache() }

                var random = FactoryRandom(seed: UInt64(settings.seed))
                var augmentation = NativeAugmentationPlan(seed: settings.seed, cropRefresh: "per_epoch",
                                                          augmentationRefresh: settings.augmentationRefresh.rawValue)
                let stepsPerEpoch = plan.optimizerStepsPerEpoch
                let total = plan.totalOptimizerUpdates
                let paramCount = settings.parameterCount()
                let effectiveBatch = settings.effectiveBatchSize
                let useEMAWeights = settings.useEMA && settings.exportEMAWeights
                var tracker = TrainingProgressTracker(totalEpochs: settings.epochs,
                    trainingImages: epochTemplate.count, validationImages: validationVisits.count,
                    stepsPerEpoch: stepsPerEpoch, checkpointEveryEpochs: settings.checkpointEveryEpochs,
                    startSeconds: clock())
                var lastLoss = 0.0
                var bestLoss: Double?
                var bestWeights: [String: NativeTensor]?
                var staleEpochs = 0
                var lastValidationLoss: Double?

                func emit(_ event: TrainingEvent) {
                    let snap = tracker.snapshot(now: clock())
                    let merged = TrainingEvent(type: event.type, message: event.message,
                        progress: event.progress.map { $0 == 1 ? 1 : (snap.totalSteps > 0 ? Double(snap.completedSteps) / Double(snap.totalSteps) : $0) },
                        epoch: event.epoch, loss: event.loss, validationLoss: event.validationLoss,
                        learningRate: event.learningRate, stepLoss: event.stepLoss ?? snap.stepLoss,
                        rollingLoss: event.rollingLoss ?? snap.rollingLoss,
                        update: event.update, totalUpdates: event.totalUpdates,
                        parameterCount: event.parameterCount ?? paramCount,
                        effectiveBatchSize: event.effectiveBatchSize ?? effectiveBatch,
                        gradientNorm: event.gradientNorm, gradientClipThreshold: event.gradientClipThreshold,
                        trainingProgress: snap, cycleTiming: event.cycleTiming)
                    progress(merged)
                }

                emit(.init(type: "start",
                    message: "\(categoryName) · \(plan.trainingMaterialCount) materials · \(plan.trainingCount) aligned 4-map sets · \(epochTemplate.count) crops/epoch · \(stepsPerEpoch) updates/epoch · seed \(settings.seed)",
                    progress: 0, update: 0, totalUpdates: total,
                    parameterCount: paramCount, effectiveBatchSize: effectiveBatch))

                func verifyItem(_ item: MissingMapsQuadruple) throws {
                    for (image, role) in [(item.diffuse, MapRole.diffuse), (item.normal, .normal),
                                          (item.roughness, .roughness), (item.depth, .depth)] {
                        guard let current = FileStamp.stat(image.url.path),
                              let expected = stamps[image.url], current.sameContent(as: expected),
                              let tag = try ImageMetadataStore.read(image.url), tag.id == image.id,
                              tag.pairingKey == item.pairingKey, tag.ignored != true, tag.role == role,
                              tag.category.map(ImageMetadataStore.categoryID) == item.categoryID else {
                            throw LoomError("A training image or tag changed. Refresh and train again.")
                        }
                    }
                }
                func selectedWeights() throws -> [String: NativeTensor] {
                    if useEMAWeights, let ema = try session.emaWeights() { return ema }
                    return try session.weights()
                }
                func checkpoint() throws {
                    try NativeWeights.write(try selectedWeights(), to: weights, metadata: [
                        "architecture": architecture.identifier, "dataset": datasetID,
                        "updates": String(session.updateCount), "seed": String(settings.seed)])
                }

                do {
                    for epoch in 0..<settings.epochs {
                        try token.check()
                        tracker.beginEpoch(epoch: epoch + 1, now: clock())
                        let order = settings.shuffleEachEpoch ? epochTemplate.shuffled(using: &random) : epochTemplate
                        var pendingBatches: [([MissingMapsPreparedBatchItem], [Int], Int)] = []
                        for window in stride(from: 0, to: order.count, by: effectiveBatch) {
                            let end = min(window + effectiveBatch, order.count)
                            for offset in stride(from: window, to: end, by: settings.batchSize) {
                                let sliceEnd = min(offset + settings.batchSize, end)
                                let slice = Array(order[offset..<sliceEnd])
                                let items: [MissingMapsPreparedBatchItem] = try slice.map { visit in
                                    let item = trainingItems[visit.quadrupleIndex]
                                    let crop = try augmentation.transform(sampleID: item.diffuse.id, epoch: epoch,
                                        width: item.width, height: item.height, size: settings.imageSize,
                                        flip: settings.flipCrops, rotate: false,
                                        repeatIndex: visit.repeatIndex, repeatsPerEpoch: visit.repeatsPerEpoch)
                                    return MissingMapsPreparedBatchItem(item: item, crop: crop, seed: random.next())
                                }
                                pendingBatches.append((items, slice.map(\.quadrupleIndex), offset))
                            }
                        }

                        var nextPrepIndex = 0
                        func submitNextIfAvailable() throws {
                            guard nextPrepIndex < pendingBatches.count else { return }
                            let entry = pendingBatches[nextPrepIndex]
                            nextPrepIndex += 1
                            let items = entry.0, indices = entry.1
                            let imageSize = settings.imageSize, mode = settings.mode
                            try preparation.submit { workerCancel in
                                try MissingMapsPreparedBatch.prepare(items: items, quadrupleIndices: indices,
                                    imageSize: imageSize, mode: mode, cache: cache, cancellation: workerCancel)
                            }
                        }
                        for _ in 0..<min(prepDepth, pendingBatches.count) { try submitNextIfAvailable() }

                        var epochLoss = 0.0
                        var processedCount = 0
                        for window in stride(from: 0, to: order.count, by: effectiveBatch) {
                            let cycleStart = clock()
                            var prepSeconds = 0.0, waitSeconds = 0.0, trainSeconds = 0.0, optSeconds = 0.0
                            try token.check()
                            let end = min(window + effectiveBatch, order.count)
                            let rate = NativeTrainingOptions.learningRate(base: settings.learningRate,
                                step: session.updateCount, totalSteps: total, stepsPerEpoch: stepsPerEpoch,
                                warmupEpochs: settings.warmupEpochs, schedule: settings.learningRateSchedule.rawValue,
                                minimumRatio: settings.minimumLearningRateRatio, warmupUpdates: settings.warmupUpdates)
                            let stepLoss: Double
                            let norm: Double

                            if settings.gradientAccumulationSteps == 1 {
                                tracker.begin(stage: .preparingImage, index: window + 1,
                                    completedImages: epoch * order.count + processedCount, now: clock())
                                let wStart = clock()
                                let prepared = try preparation.take()
                                waitSeconds += clock() - wStart
                                prepSeconds += prepared.preparationSeconds
                                try submitNextIfAvailable()
                                for idx in prepared.quadrupleIndices { try verifyItem(trainingItems[idx]) }
                                tracker.begin(stage: .training, image: prepared.names,
                                    index: min(window + prepared.count, order.count), now: clock())
                                let tStart = clock()
                                let stepResult = try session.trainStep(input: prepared.input, target: prepared.target,
                                    batchSize: prepared.count, height: settings.imageSize, width: settings.imageSize,
                                    learningRate: rate)
                                trainSeconds += clock() - tStart
                                guard stepResult.loss.isFinite, stepResult.gradientNorm.isFinite else {
                                    throw LoomError("Missing-maps training produced a non-finite loss or gradient norm.")
                                }
                                epochLoss += stepResult.loss * Double(prepared.count)
                                processedCount += prepared.count
                                stepLoss = stepResult.loss
                                norm = stepResult.gradientNorm
                            } else {
                                session.resetAccumulatedGradients()
                                var windowLossSum = 0.0, windowCount = 0
                                var windowNames: [String] = []
                                for offset in stride(from: window, to: end, by: settings.batchSize) {
                                    tracker.begin(stage: .preparingImage, index: offset + 1,
                                        completedImages: epoch * order.count + processedCount, now: clock())
                                    let wStart = clock()
                                    let prepared = try preparation.take()
                                    waitSeconds += clock() - wStart
                                    prepSeconds += prepared.preparationSeconds
                                    try submitNextIfAvailable()
                                    for idx in prepared.quadrupleIndices { try verifyItem(trainingItems[idx]) }
                                    windowNames.append(prepared.names)
                                    tracker.begin(stage: .training, image: prepared.names,
                                        index: min(offset + prepared.count, order.count), now: clock())
                                    let tStart = clock()
                                    let loss = try session.train(input: prepared.input, target: prepared.target,
                                        batchSize: prepared.count, height: settings.imageSize, width: settings.imageSize,
                                        weight: Float(prepared.count) / Float(end - window))
                                    trainSeconds += clock() - tStart
                                    guard loss.isFinite else { throw LoomError("Missing-maps training produced a non-finite loss.") }
                                    epochLoss += Double(loss) * Double(prepared.count)
                                    processedCount += prepared.count
                                    windowLossSum += Double(loss) * Double(prepared.count)
                                    windowCount += prepared.count
                                }
                                try token.check()
                                tracker.begin(stage: .optimizing, image: windowNames.joined(separator: ", "), now: clock())
                                let oStart = clock()
                                norm = try session.applyGradients(learningRate: rate)
                                optSeconds = clock() - oStart
                                guard norm.isFinite else { throw LoomError("Missing-maps training produced a non-finite gradient norm.") }
                                stepLoss = windowCount > 0 ? windowLossSum / Double(windowCount) : 0
                            }

                            let cap = options.gradientClipThreshold(updateCount: max(0, session.updateCount - 1))
                            let cycleSeconds = clock() - cycleStart
                            let epochStepsDone = window / effectiveBatch + 1
                            tracker.completeStep(stepInEpoch: epochStepsDone, completedSteps: session.updateCount,
                                completedImages: epoch * order.count + processedCount, cycleSeconds: cycleSeconds,
                                now: clock(), stepLoss: stepLoss, gradientNorm: norm,
                                gpuSeconds: trainSeconds + optSeconds, waitSeconds: waitSeconds)
                            emit(.init(type: "progress",
                                message: "Epoch \(epoch + 1) of \(settings.epochs) · step \(session.updateCount) of \(total) · \(total - session.updateCount) steps left",
                                progress: Double(session.updateCount) / Double(total), epoch: epoch + 1,
                                loss: epochLoss / Double(max(1, processedCount)),
                                learningRate: rate, stepLoss: stepLoss,
                                update: session.updateCount, totalUpdates: total,
                                gradientNorm: norm, gradientClipThreshold: cap,
                                cycleTiming: TrainingCycleTiming(preparationSeconds: prepSeconds,
                                    preparationWaitSeconds: waitSeconds, trainingSeconds: trainSeconds,
                                    optimizerSeconds: optSeconds, totalSeconds: cycleSeconds)))
                            if session.updateCount == 1 {
                                let ckptStart = clock()
                                tracker.begin(stage: .checkpointing, index: nil, now: ckptStart)
                                try? checkpoint()
                                tracker.checkpointCompleted(durationSeconds: clock() - ckptStart, epochComplete: false, now: clock())
                            }
                        }

                        lastLoss = epochLoss / Double(max(1, processedCount))
                        var validationLoss: Double?
                        if !validationVisits.isEmpty {
                            let valStart = clock()
                            tracker.begin(stage: .validating, index: 0, now: clock())
                            var valSum = 0.0
                            for (vIdx, vVisit) in validationVisits.enumerated() {
                                try token.check()
                                try verifyItem(vVisit.item)
                                tracker.begin(stage: .validating, image: vVisit.item.diffuse.url.lastPathComponent, index: vIdx + 1, now: clock())
                                var vRand = FactoryRandom(seed: vVisit.seed)
                                let vLoss = try autoreleasepool {
                                    let pair = try MissingMapsFlow.trainingPair(vVisit.item, crop: vVisit.crop,
                                        mode: settings.mode, cache: cache, random: &vRand, cancellation: token)
                                    return try session.evaluate(input: pair.0, target: pair.1, batchSize: 1,
                                        height: settings.imageSize, width: settings.imageSize, useEMA: useEMAWeights)
                                }
                                guard vLoss.isFinite else { throw LoomError("Missing-maps validation produced a non-finite loss.") }
                                valSum += vLoss
                            }
                            validationLoss = valSum / Double(validationVisits.count)
                            lastValidationLoss = validationLoss
                            tracker.completeValidation(durationSeconds: clock() - valStart, now: clock())
                            if let vLoss = validationLoss {
                                if bestLoss == nil || vLoss < bestLoss! {
                                    bestLoss = vLoss
                                    staleEpochs = 0
                                    bestWeights = try selectedWeights()
                                    if let bestWeights {
                                        try NativeWeights.write(bestWeights, to: bestWeightsURL, metadata: [
                                            "architecture": architecture.identifier, "dataset": datasetID,
                                            "updates": String(session.updateCount), "seed": String(settings.seed)])
                                    }
                                } else {
                                    staleEpochs += 1
                                }
                            }
                        }

                        let stopEarly = settings.earlyStoppingPatience > 0 && staleEpochs >= settings.earlyStoppingPatience
                        if (epoch + 1) % settings.checkpointEveryEpochs == 0 || epoch + 1 == settings.epochs || stopEarly {
                            let ckptStart = clock()
                            tracker.begin(stage: .checkpointing, index: order.count, now: ckptStart)
                            try checkpoint()
                            tracker.checkpointCompleted(durationSeconds: clock() - ckptStart, epochComplete: true, now: clock())
                        }
                        emit(.init(type: "epoch",
                            message: "Epoch \(epoch + 1) · missing-map error \(lastLoss)\(validationLoss.map { " · val \($0)" } ?? "")",
                            epoch: epoch + 1, loss: lastLoss, validationLoss: validationLoss,
                            update: session.updateCount, totalUpdates: total))
                        if stopEarly { break }
                    }
                } catch is CancellationError {
                    preparation.close()
                    if session.updateCount > 0 { try? checkpoint() }
                    tracker.begin(stage: .stopped, now: clock())
                    emit(.init(type: "stopped", message: "Missing-maps training stopped", update: session.updateCount, totalUpdates: total))
                    throw CancellationError()
                }
                preparation.close()
                try token.check()
                tracker.begin(stage: .exporting, now: clock())
                let finalWeights: [String: NativeTensor]
                if settings.exportBestWeights, let bestWeights {
                    finalWeights = bestWeights
                } else {
                    finalWeights = try selectedWeights()
                }
                try NativeWeights.write(finalWeights, to: weights, metadata: [
                    "architecture": architecture.identifier, "dataset": datasetID,
                    "updates": String(session.updateCount), "seed": String(settings.seed)])
                let compiled = try NativeCoreML.export(weights: finalWeights, architecture: architecture,
                    imageSize: max(1024, settings.imageSize), to: coreML)
                try? FileManager.default.removeItem(at: compiled)
                tracker.begin(stage: .completed, now: clock())
                return (session.updateCount, lastLoss, lastValidationLoss)
            }.value
        } onCancel: { token.cancel() }

        try token.check()
        let currentPlan = try discoverPlan()
        guard currentPlan.quadruples == source,
              stamps.allSatisfy({ FileStamp.stat($0.key.path)?.sameContent(as: $0.value) == true }) else {
            throw LoomError("Missing-maps training sources changed during training. Refresh and train again.")
        }
        let run = MissingMapsRun(id: runID, projectID: document.id, datasetID: datasetID, category: categoryName,
            settings: settings, createdAt: .now, materialCount: plan.materialCount, sourceImageCount: plan.sourceSetCount,
            updates: result.0, loss: result.1, validationLoss: result.2,
            weightsSHA256: try NativeFileHash.sha256(weights), coreMLSHA256: try NativeFileHash.sha256(coreML),
            architecture: architecture.identifier, product: architecture.mapKind, requestedSeed: requested.seed)
        try Task.checkCancellation()
        try encoder.encode(run).write(to: folder.appendingPathComponent("replacer.json"), options: .atomic)
        progress(.init(type: "summary", message: "Saved \(categoryName) missing-maps model · \(result.0) updates", progress: 1))
        return run
    }

    public func replaceMissingMaps(runID: String, diffuse: URL?, normal: URL?, roughness: URL?, depth: URL?,
                                   progress: @escaping @Sendable (TrainingEvent) -> Void) async throws -> MissingMapsResult {
        guard !operationActive, UUID(uuidString: runID) != nil else {
            throw LoomError("Finish the current operation and choose a saved missing-maps model.")
        }
        let suppliedCount = [diffuse, normal, roughness, depth].compactMap { $0 }.count
        guard suppliedCount >= 1 else { throw LoomError("Supply at least one existing material map.") }
        guard suppliedCount < 4 else { throw LoomError("Leave at least one map empty so the model knows what to generate.") }

        let lease = try TrainingQueueLease.requireAvailable(projectFolder: projectFolder)
        defer { withExtendedLifetime(lease) {} }
        let token = NativeCancellation()
        activeTraining = token
        operationActive = true
        defer { activeTraining = nil; operationActive = false }

        let folder = projectFolder.appendingPathComponent("missing-map-replacers/" + runID)
        let run = try MissingMapsRun.load(from: folder, projectID: document.id)
        let weights = folder.appendingPathComponent("weights.safetensors")
        let coreML = folder.appendingPathComponent("replacer.mlmodel")
        try ManagedArtifactFiles.regularUnlinked(weights)
        try ManagedArtifactFiles.regularUnlinked(coreML)
        guard try NativeFileHash.sha256(weights) == run.weightsSHA256,
              try NativeFileHash.sha256(coreML) == run.coreMLSHA256 else {
            throw LoomError("The selected missing-maps model files have changed.")
        }

        let output = folder.appendingPathComponent("outputs/" + UUID().uuidString.lowercased(), isDirectory: true)
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)

        return try await withTaskCancellationHandler {
            try await Task.detached(priority: .userInitiated) {
                try token.check()
                progress(.init(type: "status", message: "Reading supplied native maps…", progress: 0.1))
                let diffImage = try diffuse.map { try NativeImages.readRGB(from: $0, cancellation: token) }
                let normConv = normal.flatMap { (try? ImageMetadataStore.read($0))?.normalConvention } ?? "OpenGL"
                let normImage = try normal.map { try NativeImages.readTarget(from: $0, mapKind: "normal", normalConvention: normConv, cancellation: token) }
                let roughImage = try roughness.map { try NativeImages.readTarget(from: $0, mapKind: "roughness", cancellation: token) }
                let depthImage = try depth.map { try NativeImages.readTarget(from: $0, mapKind: "depth", cancellation: token) }

                let present = [diffImage, normImage, roughImage, depthImage].compactMap { $0 }
                let width = present[0].width, height = present[0].height
                guard present.allSatisfy({ $0.width == width && $0.height == height }) else {
                    throw LoomError("All supplied maps must have the exact same pixel dimensions.")
                }
                guard width >= 32, height >= 32, width <= 16384, height <= 16384, width % 8 == 0, height % 8 == 0 else {
                    throw LoomError("Supplied maps must be at least 32 pixels on each side, at most 16,384, and multiples of 8.")
                }

                let area = width * height
                var input = [Float](repeating: 0, count: 12 * area)
                if let diffImage {
                    for p in 0..<area {
                        for c in 0..<3 { input[c * area + p] = diffImage.values[p * 3 + c] }
                        input[8 * area + p] = 1
                    }
                } else {
                    for i in 0..<(3 * area) { input[i] = 0.5 }
                }
                if let normImage {
                    for p in 0..<area {
                        for c in 0..<3 { input[(3 + c) * area + p] = normImage.values[p * 3 + c] }
                        input[9 * area + p] = 1
                    }
                } else {
                    for i in 0..<(2 * area) { input[3 * area + i] = 0.5 }
                    for i in (2 * area)..<(3 * area) { input[3 * area + i] = 1.0 }
                }
                if let roughImage {
                    for p in 0..<area { input[6 * area + p] = roughImage.values[p]; input[10 * area + p] = 1 }
                } else {
                    for i in 0..<area { input[6 * area + i] = 0.5 }
                }
                if let depthImage {
                    for p in 0..<area { input[7 * area + p] = depthImage.values[p]; input[11 * area + p] = 1 }
                } else {
                    for i in 0..<area { input[7 * area + i] = 0.5 }
                }

                try token.check()
                progress(.init(type: "status", message: "Generating missing maps at \(width) × \(height)…", progress: 0.4))
                let session = try NativeTrainingSession(architecture: run.settings.architecture,
                    options: NativeTrainingOptions(scalarLoss: .linearDetailV1), seed: 0,
                    weights: NativeWeights.read(from: weights), cancellation: token)
                let predicted = try session.predict(input: input, batchSize: 1, height: height, width: width)
                guard predicted.count == 8 * area, predicted.allSatisfy(\.isFinite) else {
                    throw LoomError("Missing-maps generation produced invalid pixels.")
                }

                var generated: [MapRole: URL] = [:]
                var previews: [MapRole: URL] = [:]

                if diffuse == nil {
                    let slice = Array(predicted[0..<(3 * area)])
                    let file = output.appendingPathComponent("diffuse.png")
                    try ModelTestImage.writePNG(slice, channels: 3, width: width, height: height, to: file, clampPreview: true, cancellation: token)
                    generated[.diffuse] = file
                    previews[.diffuse] = file
                }
                if normal == nil {
                    var slice = [Float](repeating: 0, count: 3 * area)
                    for p in 0..<area {
                        let nx = predicted[3 * area + p] * 2 - 1
                        let ny = predicted[4 * area + p] * 2 - 1
                        let nz = predicted[5 * area + p] * 2 - 1
                        let length = max(sqrt(nx * nx + ny * ny + nz * nz), 1e-6)
                        slice[p] = nx / length * 0.5 + 0.5
                        slice[area + p] = ny / length * 0.5 + 0.5
                        slice[2 * area + p] = nz / length * 0.5 + 0.5
                    }
                    let exr = output.appendingPathComponent("normal.exr")
                    let png = output.appendingPathComponent("normal-preview.png")
                    try NativeFloatEXR.write(slice, channels: 3, width: width, height: height, to: exr, cancellation: token)
                    try ModelTestImage.writePNG(slice, channels: 3, width: width, height: height, to: png, clampPreview: true, cancellation: token)
                    generated[.normal] = exr
                    previews[.normal] = png
                }
                if roughness == nil {
                    let slice = Array(predicted[(6 * area)..<(7 * area)])
                    let exr = output.appendingPathComponent("roughness.exr")
                    let png = output.appendingPathComponent("roughness-preview.png")
                    try NativeFloatEXR.write(slice, channels: 1, width: width, height: height, to: exr, cancellation: token)
                    try ModelTestImage.writePNG(slice, channels: 1, width: width, height: height, to: png, clampPreview: true, cancellation: token)
                    generated[.roughness] = exr
                    previews[.roughness] = png
                }
                if depth == nil {
                    let slice = Array(predicted[(7 * area)..<(8 * area)])
                    let exr = output.appendingPathComponent("height.exr")
                    let png = output.appendingPathComponent("height-preview.png")
                    try NativeFloatEXR.write(slice, channels: 1, width: width, height: height, to: exr, cancellation: token)
                    try ModelTestImage.writePNG(slice, channels: 1, width: width, height: height, to: png, clampPreview: true, cancellation: token)
                    generated[.depth] = exr
                    previews[.depth] = png
                }

                progress(.init(type: "summary", message: "Generated \(generated.count) missing map(s) at \(width) × \(height)", progress: 1))
                return MissingMapsResult(outputDirectory: output, generatedFiles: generated, previewFiles: previews, width: width, height: height)
            }.value
        } onCancel: { token.cancel() }
    }
}
