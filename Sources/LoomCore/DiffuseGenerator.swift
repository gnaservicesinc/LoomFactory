import CryptoKit
import Foundation
import LoomNative

public struct DiffuseGeneratorSettings: Codable, Equatable, Sendable {
    public var imageSize = 1024
    /// One selects each material's smallest usable diffuse grid; two through
    /// five also allow grids up to 2x, 4x, 8x and 16x that size. Zero keeps
    /// all local source grids.
    public var sourceResolutionLevels = 0
    public var cropsPerHighResImage = 1
    public var epochs = 10
    public var batchSize = 1
    public var gradientAccumulationSteps = 1
    public var width = 32
    public var blocks = 1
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

    /// Seeds Diffuse Generator defaults from the project's Training tab settings,
    /// preserving all local resolution levels (unless 16K/level 5 is explicitly selected)
    /// and disabling validation holdout so all category images train out of the box.
    public static func seeded(from training: TrainingSettings) -> DiffuseGeneratorSettings {
        var result = DiffuseGeneratorSettings()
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
        guard (8...256).contains(width), blocks == 1 else { return 0 }
        return (try? NativeArchitecture(mapKind: NativeModelProduct.diffuseGenerator.rawValue,
            width: width, blocks: blocks, identifier: NativeArchitecture.diffuseFlowIdentifier).parameterCount) ?? 0
    }

    enum CodingKeys: String, CodingKey {
        case imageSize, sourceResolutionLevels, cropsPerHighResImage, epochs, batchSize, gradientAccumulationSteps
        case width, blocks, optimizer, learningRate, weightDecay, excludeNormAndBiasFromWeightDecay
        case beta1, beta2, momentum, gradientClipPolicy, gradientClipNorm, gradientClipWarmupStartNorm, gradientClipWarmupUpdates
        case learningRateSchedule, warmupEpochs, warmupUpdates, minimumLearningRateRatio
        case shuffleEachEpoch, flipCrops, augmentationRefresh, device
        case validationFraction, validationSeed, validationCropsPerImage, earlyStoppingPatience, exportBestWeights, checkpointEveryEpochs
        case useEMA, emaDecay, exportEMAWeights, cacheImagesInMemory, imageCacheLimitMB, seed
    }

    private enum LegacyCodingKeys: String, CodingKey {
        case cropSize, samplesPerMaterial, flipHorizontal
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let legacy = try decoder.container(keyedBy: LegacyCodingKeys.self)
        let d = DiffuseGeneratorSettings()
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
        if !(8...256).contains(width) || blocks != 1 {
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
            return try NativeArchitecture(mapKind: NativeModelProduct.diffuseGenerator.rawValue, width: width,
                                          blocks: blocks, identifier: NativeArchitecture.diffuseFlowIdentifier)
        }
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
}

public struct DiffuseGeneratorPlan: Sendable, Equatable {
    /// All current files tagged into this category, including ignored and non-diffuse files.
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
    /// Total distinct selected material folders (training + validation).
    public var materialCount: Int { trainingMaterialCount + validationMaterialCount }
    /// Total selected diffuse source images (training + validation).
    public var sourceImageCount: Int { totalSampleCount }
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
    public let training: [DiffuseGeneratorSample]
    public let validation: [DiffuseGeneratorSample]
    public var samples: [DiffuseGeneratorSample] { training + validation }

    static func visitsPerEpoch(for sample: DiffuseGeneratorSample, imageSize: Int, highResMultiplier: Int) -> Int {
        TrainingSelectionMath.visitsPerEpoch(width: sample.width, height: sample.height,
                                             imageSize: imageSize, highResMultiplier: highResMultiplier)
    }

    public static func plan(images: [SourceImage], datasetID: String, settings: DiffuseGeneratorSettings,
                            sourceFolder: URL? = nil) -> Self {
        guard !datasetID.isEmpty else {
            return DiffuseGeneratorPlan(categoryImageCount: 0, sourceMaterialCount: 0, ignoredSourceImageCount: 0,
                eligibleCount: 0, eligibleMaterialCount: 0, trainingCount: 0, validationCount: 0,
                trainingMaterialCount: 0, validationMaterialCount: 0,
                epochTrainingVisits: 0, epochValidationVisits: 0,
                trainingSampleVisits: 0, validationSampleVisits: 0,
                batchesPerEpoch: 0, totalBatches: 0, optimizerStepsPerEpoch: 0, totalOptimizerUpdates: 0,
                resolutions: [], training: [], validation: [])
        }
        let categoryImages = images.filter {
            guard let cat = $0.category?.trimmingCharacters(in: .whitespacesAndNewlines), !cat.isEmpty else { return false }
            return ImageMetadataStore.categoryID(cat) == datasetID
        }
        let uniqueSources = Dictionary(grouping: categoryImages) { $0.url.standardizedFileURL }.values.compactMap(\.first)
        let sourceImageTotal = uniqueSources.count
        let sourceMaterials = Set(uniqueSources.map { $0.url.deletingLastPathComponent().standardizedFileURL }).count
        let ignoredCount = uniqueSources.filter(\.ignored).count

        let eligible: [DiffuseGeneratorSample] = uniqueSources
            .filter { !$0.ignored && $0.role == .diffuse && $0.width >= settings.imageSize && $0.height >= settings.imageSize }
            .sorted { $0.url.path < $1.url.path }
            .map { image in
                DiffuseGeneratorSample(folder: image.url.deletingLastPathComponent().standardizedFileURL,
                    file: image.url, imageID: image.id, category: image.category ?? "",
                    categoryID: datasetID, width: image.width, height: image.height)
            }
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
        return DiffuseGeneratorPlan(categoryImageCount: sourceImageTotal, sourceMaterialCount: sourceMaterials,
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
    public var validationLoss: Double? = nil
    public let weightsSHA256: String
    public let coreMLSHA256: String
    public let architecture: String
    public let product: String
    public let sampler: String
    public var requestedSeed: Int? = nil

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
        let run = try JSONDecoder().decode(Self.self, from: Data(contentsOf: file))
        guard run.id == folder.lastPathComponent, UUID(uuidString: run.id) != nil,
              run.projectID == projectID, run.product == NativeModelProduct.diffuseGenerator.rawValue,
              run.architecture == NativeArchitecture.diffuseFlowIdentifier, run.sampler == DiffuseFlow.identifier,
              run.updates > 0, run.settings.seed >= 0, run.settings.validationIssue == nil,
              run.datasetID == ImageMetadataStore.categoryID(run.category) else {
            throw LoomError("Choose a compatible diffuse generator trained in this project.")
        }
        return run
    }
}

/// Rectified flow matching on Compact NAF v2.1 U-Net:
/// x_0 ~ N(0, I), x_1 = 2 * rgb - 1 in [-1, 1], x_t = (1 - t) * x_0 + t * x_1.
/// The fourth input plane encodes t. The network predicts velocity v = x_1 - x_0
/// and integrates from t = 0 to t = 1 with a 2nd-order Heun ODE solver.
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

    static func deterministicValidationSeed(validationSeed: Int, sampleID: String, crop: NativeCropTransform) -> UInt64 {
        let digest = SHA256.hash(data: Data("\(validationSeed)|diffuse-val|\(sampleID)|\(crop.x)|\(crop.y)|\(crop.size)".utf8))
        return digest.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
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

private struct DiffuseVisit: Sendable {
    let sampleIndex: Int
    let repeatIndex: Int
    let repeatsPerEpoch: Int
}

private struct DiffusePreparedBatchItem: Sendable {
    let sample: DiffuseGeneratorSample
    let crop: NativeCropTransform
    let seed: UInt64
}

private struct DiffusePreparedBatch: Sendable {
    let input: [Float]
    let target: [Float]
    let count: Int
    let names: String
    let sampleIndices: [Int]
    let preparationSeconds: Double

    static func prepare(items: [DiffusePreparedBatchItem], sampleIndices: [Int], imageSize: Int,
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
            names: names, sampleIndices: sampleIndices,
            preparationSeconds: ProcessInfo.processInfo.systemUptime - start)
    }
}

private struct DiffuseValidationVisit: Sendable {
    let sample: DiffuseGeneratorSample
    let crop: NativeCropTransform
    let seed: UInt64
}

extension LoomProject {
    public func trainDiffuseGenerator(datasetID: String, settings requested: DiffuseGeneratorSettings,
                                      progress: @escaping @Sendable (TrainingEvent) -> Void) async throws -> DiffuseGeneratorRun {
        guard !operationActive else { throw LoomError("Finish the current operation before training a diffuse generator.") }
        let lease = try TrainingQueueLease.requireAvailable(projectFolder: projectFolder)
        defer { withExtendedLifetime(lease) {} }
        let token = NativeCancellation()
        activeTraining = token
        operationActive = true
        defer { activeTraining = nil; operationActive = false }

        let initialSnapshot = try snapshot()
        guard !initialSnapshot.closedCategories.contains(where: { $0.id == datasetID }) else {
            throw LoomError("Reopen this category from Models before training a diffuse generator.")
        }

        var resolved = requested
        if resolved.seed == -1 { resolved.seed = Int.random(in: 0...Int(Int32.max)) }
        let settings = resolved
        let architecture = try settings.architecture

        let rootURL = sourceFolder
        func discoverPlan() throws -> DiffuseGeneratorPlan {
            DiffuseGeneratorPlan.plan(images: try scanImages(), datasetID: datasetID,
                                      settings: settings, sourceFolder: rootURL)
        }
        let plan = DiffuseGeneratorPlan.plan(images: initialSnapshot.images, datasetID: datasetID,
                                             settings: settings, sourceFolder: rootURL)
        guard !plan.training.isEmpty, let category = plan.training.first?.category else {
            throw LoomError("Choose a category with tagged diffuse maps at least \(settings.imageSize) × \(settings.imageSize).")
        }
        if settings.earlyStoppingPatience > 0 && plan.validation.isEmpty {
            throw LoomError("Early stopping needs held-out pairs from another material folder. Disable early stopping or add another tagged material folder.")
        }

        let source = plan.samples
        var initialStamps: [URL: FileStamp] = [:]
        for sample in source {
            guard let stamp = FileStamp.stat(sample.file.path) else { throw LoomError("A diffuse training source disappeared.") }
            initialStamps[sample.file] = stamp
        }
        let stamps = initialStamps
        let trainingSamples = plan.training
        let validationSamples = plan.validation
        let epochTemplate: [DiffuseVisit] = trainingSamples.indices.flatMap { sampleIndex in
            let repeats = DiffuseGeneratorPlan.visitsPerEpoch(for: trainingSamples[sampleIndex], imageSize: settings.imageSize,
                                                              highResMultiplier: settings.cropsPerHighResImage)
            return (0..<repeats).map { DiffuseVisit(sampleIndex: sampleIndex, repeatIndex: $0, repeatsPerEpoch: repeats) }
        }
        let validationVisits: [DiffuseValidationVisit] = validationSamples.flatMap { sample in
            factoryValidationCrops(width: sample.width, height: sample.height,
                size: settings.imageSize, count: settings.validationCropsPerImage).map { crop in
                DiffuseValidationVisit(sample: sample, crop: crop,
                    seed: DiffuseFlow.deterministicValidationSeed(validationSeed: settings.validationSeed,
                                                                   sampleID: sample.imageID, crop: crop))
            }
        }

        let runID = UUID().uuidString.lowercased()
        let folder = projectFolder.appendingPathComponent("diffuse-generators/" + runID, isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(settings).write(to: folder.appendingPathComponent("settings.json"), options: .atomic)
        let weights = folder.appendingPathComponent("weights.safetensors")
        let bestWeightsURL = folder.appendingPathComponent("best.safetensors")
        let coreML = folder.appendingPathComponent("generator.mlmodel")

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
                let cropBytesPerBatch = max(1, settings.batchSize * settings.imageSize * settings.imageSize * 28)
                let prepDepth = min(16, max(2, (256 * 1024 * 1024) / cropBytesPerBatch))
                let preparation = NativePreparationPipeline<DiffusePreparedBatch>(cancellation: token, capacity: prepDepth)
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
                    message: "\(category) · \(plan.trainingMaterialCount) materials · \(plan.trainingCount) diffuse maps · \(epochTemplate.count) crops/epoch · \(stepsPerEpoch) updates/epoch · seed \(settings.seed)",
                    progress: 0, update: 0, totalUpdates: total,
                    parameterCount: paramCount, effectiveBatchSize: effectiveBatch))

                func verifySample(_ sample: DiffuseGeneratorSample) throws {
                    guard let expected = stamps[sample.file],
                          let current = FileStamp.stat(sample.file.path), current.sameContent(as: expected),
                          let tag = try ImageMetadataStore.read(sample.file), tag.id == sample.imageID,
                          tag.category.map(ImageMetadataStore.categoryID) == datasetID,
                          tag.ignored != true, tag.role == .diffuse else {
                        throw LoomError("A diffuse source or tag changed. Refresh and train again.")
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
                        var pendingBatches: [([DiffusePreparedBatchItem], [Int], Int)] = []
                        for window in stride(from: 0, to: order.count, by: effectiveBatch) {
                            let end = min(window + effectiveBatch, order.count)
                            for offset in stride(from: window, to: end, by: settings.batchSize) {
                                let sliceEnd = min(offset + settings.batchSize, end)
                                let slice = Array(order[offset..<sliceEnd])
                                let items: [DiffusePreparedBatchItem] = try slice.map { visit in
                                    let sample = trainingSamples[visit.sampleIndex]
                                    let crop = try augmentation.transform(sampleID: sample.imageID, epoch: epoch,
                                        width: sample.width, height: sample.height, size: settings.imageSize,
                                        flip: settings.flipCrops, rotate: false,
                                        repeatIndex: visit.repeatIndex, repeatsPerEpoch: visit.repeatsPerEpoch)
                                    return DiffusePreparedBatchItem(sample: sample, crop: crop, seed: random.next())
                                }
                                pendingBatches.append((items, slice.map(\.sampleIndex), offset))
                            }
                        }

                        var nextPrepIndex = 0
                        func submitNextIfAvailable() throws {
                            guard nextPrepIndex < pendingBatches.count else { return }
                            let entry = pendingBatches[nextPrepIndex]
                            nextPrepIndex += 1
                            let items = entry.0, indices = entry.1, imageSize = settings.imageSize
                            try preparation.submit { workerCancel in
                                try DiffusePreparedBatch.prepare(items: items, sampleIndices: indices,
                                    imageSize: imageSize, cache: cache, cancellation: workerCancel)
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
                                for idx in prepared.sampleIndices { try verifySample(trainingSamples[idx]) }
                                tracker.begin(stage: .training, image: prepared.names,
                                    index: min(window + prepared.count, order.count), now: clock())
                                let tStart = clock()
                                let stepResult = try session.trainStep(input: prepared.input, target: prepared.target,
                                    batchSize: prepared.count, height: settings.imageSize, width: settings.imageSize,
                                    learningRate: rate)
                                trainSeconds += clock() - tStart
                                guard stepResult.loss.isFinite, stepResult.gradientNorm.isFinite else {
                                    throw LoomError("Diffuse generator produced a non-finite loss or gradient norm.")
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
                                    for idx in prepared.sampleIndices { try verifySample(trainingSamples[idx]) }
                                    windowNames.append(prepared.names)
                                    tracker.begin(stage: .training, image: prepared.names,
                                        index: min(offset + prepared.count, order.count), now: clock())
                                    let tStart = clock()
                                    let loss = try session.train(input: prepared.input, target: prepared.target,
                                        batchSize: prepared.count, height: settings.imageSize, width: settings.imageSize,
                                        weight: Float(prepared.count) / Float(end - window))
                                    trainSeconds += clock() - tStart
                                    guard loss.isFinite else { throw LoomError("Diffuse generator produced a non-finite loss.") }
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
                                guard norm.isFinite else { throw LoomError("Diffuse generator produced a non-finite gradient norm.") }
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
                                try verifySample(vVisit.sample)
                                tracker.begin(stage: .validating, image: vVisit.sample.file.lastPathComponent, index: vIdx + 1, now: clock())
                                var vRand = FactoryRandom(seed: vVisit.seed)
                                let vLoss = try autoreleasepool {
                                    let pair = try DiffuseFlow.trainingPair(vVisit.sample, crop: vVisit.crop,
                                        cache: cache, random: &vRand, cancellation: token)
                                    return try session.evaluate(input: pair.0, target: pair.1, batchSize: 1,
                                        height: settings.imageSize, width: settings.imageSize, useEMA: useEMAWeights)
                                }
                                guard vLoss.isFinite else { throw LoomError("Diffuse validation produced a non-finite loss.") }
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
                            message: "Epoch \(epoch + 1) · velocity structure error \(lastLoss)\(validationLoss.map { " · val \($0)" } ?? "")",
                            epoch: epoch + 1, loss: lastLoss, validationLoss: validationLoss,
                            update: session.updateCount, totalUpdates: total))
                        if stopEarly { break }
                    }
                } catch is CancellationError {
                    preparation.close()
                    if session.updateCount > 0 { try? checkpoint() }
                    tracker.begin(stage: .stopped, now: clock())
                    emit(.init(type: "stopped", message: "Diffuse generator training stopped", update: session.updateCount, totalUpdates: total))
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
        guard currentPlan.samples == source, stamps.allSatisfy({ FileStamp.stat($0.key.path)?.sameContent(as: $0.value) == true }) else {
            throw LoomError("Diffuse generator membership changed during training. Refresh and train again.")
        }
        let run = DiffuseGeneratorRun(id: runID, projectID: document.id, datasetID: datasetID, category: category,
            settings: settings, createdAt: .now, materialCount: plan.materialCount, sourceImageCount: plan.sourceImageCount,
            updates: result.0, loss: result.1, validationLoss: result.2,
            weightsSHA256: try NativeFileHash.sha256(weights), coreMLSHA256: try NativeFileHash.sha256(coreML),
            architecture: architecture.identifier, product: architecture.mapKind, sampler: DiffuseFlow.identifier,
            requestedSeed: requested.seed)
        try Task.checkCancellation()
        try encoder.encode(run).write(to: folder.appendingPathComponent("generator.json"), options: .atomic)
        progress(.init(type: "summary", message: "Saved \(category) diffuse generator · \(result.0) updates", progress: 1))
        return run
    }

    public func generateDiffuse(runID: String, seed: Int, size: Int, steps: Int,
                                progress: @escaping @Sendable (TrainingEvent) -> Void) async throws -> URL {
        guard !operationActive, UUID(uuidString: runID) != nil, seed >= -1,
              [1024, 2048].contains(size), (2...128).contains(steps) else {
            throw LoomError("Choose a saved generator, 1K or 2K, 2–128 steps and a seed of −1 or greater.")
        }
        let lease = try TrainingQueueLease.requireAvailable(projectFolder: projectFolder)
        defer { withExtendedLifetime(lease) {} }
        let token = NativeCancellation()
        activeTraining = token
        operationActive = true
        defer { activeTraining = nil; operationActive = false }
        let folder = projectFolder.appendingPathComponent("diffuse-generators/" + runID)
        let run = try DiffuseGeneratorRun.load(from: folder, projectID: document.id)
        let weights = folder.appendingPathComponent("weights.safetensors")
        let model = folder.appendingPathComponent("generator.mlmodel")
        try ManagedArtifactFiles.regularUnlinked(weights)
        try ManagedArtifactFiles.regularUnlinked(model)
        guard try NativeFileHash.sha256(weights) == run.weightsSHA256, try NativeFileHash.sha256(model) == run.coreMLSHA256 else {
            throw LoomError("The selected diffuse generator files have changed.")
        }
        let number = seed == -1 ? Int.random(in: 0...Int(Int32.max)) : seed
        let output = folder.appendingPathComponent("samples", isDirectory: true)
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        let file = output.appendingPathComponent("diffuse-\(size)-\(steps)-\(number)-\(UUID().uuidString.prefix(6)).png")
        try await withTaskCancellationHandler {
            try await Task.detached(priority: .userInitiated) {
                let session = try NativeTrainingSession(architecture: run.settings.architecture,
                    options: NativeTrainingOptions(scalarLoss: .linearDetailV1), seed: 0,
                    weights: NativeWeights.read(from: weights), cancellation: token)
                let rgb = try DiffuseFlow.generate(session: session, seed: number, side: size, steps: steps, cancellation: token, progress: progress)
                try token.check()
                try ModelTestImage.writePNG(rgb, channels: 3, width: size, height: size, to: file, cancellation: token)
            }.value
        } onCancel: { token.cancel() }
        progress(.init(type: "summary", message: "Saved \(run.category) · seed \(number) · \(size) × \(size) · 16-bit PNG", progress: 1))
        return file
    }
}
